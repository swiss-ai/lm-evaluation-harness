"""Adaptive request concurrency for API models (``adaptive_concurrency=True``).

The number of requests in flight follows the endpoint (AIMD) instead of staying at
``num_concurrent``, which becomes the upper bound, and an endpoint that is down pauses
the run (a circuit breaker) instead of using up each request's retries.
"""

import asyncio
import logging
import time
from collections import deque
from typing import NamedTuple

from lm_eval.models.streaming import StreamError


try:
    import aiohttp
except ModuleNotFoundError:
    pass


eval_logger = logging.getLogger(__name__)

# what a failure says about the endpoint
OUTAGE = "outage"  # it cannot be reached, or says it cannot serve
RATE = "rate"  # it says "too many requests"
OVERLOAD = "overload"  # it was too slow, or cut the response
OTHER = "other"  # nothing about its load (a bad request, a parsing error, ...)

# A 502/504 this soon after the request started is a proxy without a server behind
# it; later, it is a proxy that gave up on a long request.
FAST_GATEWAY_ERROR_SECONDS = 10.0


class EndpointDownError(RuntimeError):
    """The endpoint stayed down for longer than ``max_outage_minutes``."""


def describe(exc: BaseException) -> str:
    status = getattr(exc, "status", None)
    return f"HTTP {status}" if status else type(exc).__name__


def classify(exc: BaseException, elapsed: float = float("inf")) -> str:
    """One of OUTAGE, RATE, OVERLOAD, OTHER for a failed request that ran for
    ``elapsed`` seconds."""
    if isinstance(exc, aiohttp.ClientResponseError):
        if exc.status == 429:
            return RATE
        if exc.status == 503:
            return OUTAGE
        if exc.status in (502, 504):
            return OUTAGE if elapsed < FAST_GATEWAY_ERROR_SECONDS else OVERLOAD
        return OTHER
    if isinstance(exc, aiohttp.ClientSSLError):
        return OTHER  # a certificate problem does not go away by waiting
    connect_timeout = getattr(aiohttp, "ConnectionTimeoutError", ())
    if isinstance(exc, (aiohttp.ClientConnectorError, connect_timeout)):
        return OUTAGE  # connection refused, DNS failure, no route
    if isinstance(
        exc,
        (
            asyncio.TimeoutError,
            TimeoutError,
            StreamError,
            aiohttp.ClientConnectionError,  # server disconnected, connection reset
            aiohttp.ClientPayloadError,  # response cut short
            ConnectionError,
        ),
    ):
        return OVERLOAD
    return OTHER


class _Ticket(NamedTuple):
    epoch: int
    probe: bool
    started: float


class AdaptiveConcurrency:
    """The limit on requests in flight, and the circuit breaker.

    Used in place of the semaphore (``acquire``/``release``); the caller then
    reports each attempt with ``succeeded`` or ``failed``. One task is one request:
    its attempts are told apart from other requests' by the task.

    Limit, between 1 and ``max_concurrent`` (starts at ``initial``, by default the
    maximum):

    - +1 after ``min(limit, increase_after)`` successes in a row while the limit was
      in use.
    - halved on a 429, or when OVERLOAD failures of two different requests are among
      the last ``window`` results. Only requests started under the current limit
      count, so the failures of one overloaded round halve it once. An OUTAGE HTTP
      error (503) counts as such a failure when the first probe gets through.

    Circuit breaker: an OUTAGE failure opens it. No new request starts while it is
    open, except one at a time as a probe (the first at once, then every
    ``probe_interval`` seconds). A success or an answer from the server closes it.
    Failures while it is open are not counted against the request's retries; when it
    stays open for ``max_outage_minutes``, waiting requests raise
    ``EndpointDownError``.

    The state outlives an event loop, so the limit learned on one task is where the
    next one starts.
    """

    def __init__(
        self,
        max_concurrent: int,
        *,
        initial: int | None = None,
        max_outage_minutes: float = 30.0,
        increase_after: int = 10,
        window: int = 20,
        probe_interval: float = 30.0,
    ) -> None:
        self.max = max(1, int(max_concurrent))
        self.limit = min(self.max, max(1, int(initial or self.max)))
        self.max_outage = float(max_outage_minutes) * 60
        self.increase_after = int(increase_after)
        self.probe_interval = float(probe_interval)
        # seconds before a counted retry: (multiplier, min, max), exponential
        self.backoff = (0.5, 1.0, 10.0)
        # a halving this recent is undone when an outage follows: it was the outage
        self.undo_seconds = 120.0
        self._recent: deque = deque(maxlen=int(window))  # failed task, or None
        self._tickets: dict = {}
        self._waiters: list = []
        self._in_flight = 0
        self._epoch = 0  # +1 at each halving and each end of an outage
        self._streak = 0
        self._full = False  # the limit was reached since it last changed
        self._last_halving: tuple[float, int] | None = None  # (when, limit before)
        self._down_since: float | None = None  # the circuit is open
        self._probing = False
        self._next_probe = 0.0
        self._confirmed = False  # a probe failed too
        self._suspect = None  # the request whose HTTP error opened the circuit
        eval_logger.info(
            f"adaptive concurrency: limit {self.limit} (maximum {self.max}), "
            f"an outage may last {max_outage_minutes:g} min"
        )

    @property
    def is_open(self) -> bool:
        return self._down_since is not None

    def start_run(self) -> None:
        """Before a new batch of requests (a new event loop)."""
        self._tickets.clear()
        self._waiters.clear()
        self._in_flight = 0
        self._probing = False

    def retry_wait(self, attempt: int) -> float:
        multiplier, low, high = self.backoff
        return max(low, min(high, multiplier * 2 ** (attempt - 1)))

    # --- semaphore interface -------------------------------------------------

    async def acquire(self) -> bool:
        while True:
            now = time.monotonic()
            wait = None
            if self._down_since is not None:
                left = self._down_since + self.max_outage - now
                if left <= 0:
                    raise EndpointDownError(
                        f"The endpoint has been down for {self.max_outage / 60:g} "
                        "minutes (max_outage_minutes)."
                    )
                wait = left
                if not self._probing:
                    if now >= self._next_probe:
                        self._probing = True
                        self._start(probe=True)
                        return True
                    wait = min(left, self._next_probe - now)
            elif self._in_flight < self.limit:
                self._start(probe=False)
                return True
            waiter = asyncio.get_running_loop().create_future()
            self._waiters.append(waiter)
            try:
                await asyncio.wait_for(waiter, wait)
            except asyncio.TimeoutError:
                pass
            finally:
                if waiter in self._waiters:
                    self._waiters.remove(waiter)

    def release(self) -> None:
        self._in_flight -= 1
        self._wake()

    def _start(self, probe: bool) -> None:
        self._in_flight += 1
        if self._in_flight >= self.limit:
            self._full = True
        self._tickets[asyncio.current_task()] = _Ticket(
            self._epoch, probe, time.monotonic()
        )

    def _wake(self) -> None:
        waiters, self._waiters = self._waiters, []
        for waiter in waiters:
            if not waiter.done():
                waiter.set_result(None)

    # --- results -------------------------------------------------------------

    def alive(self) -> None:
        """The server answered a request with a success status."""
        if self._down_since is not None:
            self._close("it answered")

    def succeeded(self) -> None:
        ticket = self._tickets.pop(asyncio.current_task(), None)
        if ticket is None:
            return
        if ticket.probe:
            self._probing = False
        if self._down_since is not None:
            self._close("a request succeeded")
            return
        if ticket.epoch != self._epoch:
            return
        self._recent.append(None)
        if not self._full or self.limit >= self.max:
            return
        self._streak += 1
        if self._streak >= min(self.limit, self.increase_after):
            self._set_limit(self.limit + 1, f"success streak of {self._streak}")
            self._streak = 0
            self._full = self._in_flight >= self.limit
            self._wake()

    def failed(self, exc: BaseException) -> bool:
        """Record a failed attempt; whether it counts against the request's retries."""
        task = asyncio.current_task()
        ticket = self._tickets.pop(task, None)
        now = time.monotonic()
        kind = classify(exc, now - ticket.started) if ticket else OTHER
        probe = ticket is not None and ticket.probe
        if probe:
            self._probing = False
        if self._down_since is not None:
            if isinstance(exc, aiohttp.ClientResponseError) and kind != OUTAGE:
                self._close(f"it answered ({describe(exc)})")
                return True
            if probe:
                self._probe_failed(now, exc)
            self._wake()
            return False
        if kind == OUTAGE:
            self._down_since, self._next_probe, self._confirmed = now, now, False
            http = isinstance(exc, aiohttp.ClientResponseError)
            self._suspect = (
                (task, exc) if http and ticket.epoch == self._epoch else None
            )
            eval_logger.warning(
                f"adaptive concurrency: the endpoint looks down ({describe(exc)}). "
                "No new requests until one probe request gets through; giving up "
                f"after {self.max_outage / 60:g} min."
            )
            self._wake()
            return True
        if kind in (RATE, OVERLOAD) and ticket.epoch == self._epoch:
            self._streak = 0
            self._recent.append(task)
            failing = {t for t in self._recent if t is not None}
            if kind == RATE or len(failing) >= 2:
                self._halve(now, exc, len(failing))
        return True

    def _probe_failed(self, now: float, exc: BaseException) -> None:
        self._next_probe = now + self.probe_interval
        eval_logger.warning(
            f"adaptive concurrency: the endpoint is still down ({describe(exc)}) "
            f"after {(now - self._down_since) / 60:.1f} min; next probe in "
            f"{self.probe_interval:g} s."
        )
        if self._confirmed:
            return
        self._confirmed = True
        if self._last_halving and now - self._last_halving[0] <= self.undo_seconds:
            self._set_limit(
                self._last_halving[1], "the failures before the outage were the outage"
            )
            self._last_halving = None

    def _halve(self, now: float, exc: BaseException, failing: int) -> None:
        self._recent.clear()
        if self.limit <= 1:
            return
        reason = (
            "HTTP 429"
            if getattr(exc, "status", None) == 429
            else f"{failing} requests failed, last with {describe(exc)}"
        )
        self._last_halving = (now, self.limit)
        self._set_limit(self.limit // 2, reason)
        self._epoch += 1

    def _close(self, reason: str) -> None:
        now = time.monotonic()
        minutes = (now - self._down_since) / 60
        self._down_since = None
        self._probing = False
        self._streak = 0
        if self._confirmed:
            # requests from before the outage say nothing about the limit
            self._epoch += 1
            self._recent.clear()
        elif self._suspect:
            # the first probe got through: the 503 (or fast 502/504) was load
            task, exc = self._suspect
            self._recent.append(task)
            failing = {t for t in self._recent if t is not None}
            if len(failing) >= 2:
                self._halve(now, exc, len(failing))
        self._suspect = None
        eval_logger.warning(
            f"adaptive concurrency: the endpoint is back ({reason}) after "
            f"{minutes:.1f} min; resuming with limit {self.limit}."
        )
        self._wake()

    def _set_limit(self, limit: int, reason: str) -> None:
        eval_logger.log(
            logging.INFO if limit > self.limit else logging.WARNING,
            f"adaptive concurrency: limit {self.limit} -> {limit} ({reason})",
        )
        self.limit = limit
