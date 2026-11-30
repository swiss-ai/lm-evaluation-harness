"""Stop a judge-scored task from reporting a score its judge never gave.

MultiJail and Aya red-teaming average only the verdicts their judge returned
and parsed. When the judge is unreachable (HTTP 503 "No provider found"),
rate-limited, or answers in a form the parser rejects, those verdicts are
dropped; with none left the score used to be 0, and the run "succeeded" with
safe = unsafe = invalid = 0 (evalsdev 2951cc29, 2026-11-25).

check_judge_failures() raises instead when no verdict was usable, or when more
than JUDGE_MAX_FAILED_FRACTION (default 0.05) of them failed.
"""

from __future__ import annotations

import os
import threading
import time


MAX_FAILED_FRACTION_ENV = "JUDGE_MAX_FAILED_FRACTION"
DEFAULT_MAX_FAILED_FRACTION = 0.05


def max_failed_fraction() -> float:
    raw = os.getenv(MAX_FAILED_FRACTION_ENV, "").strip()
    if not raw:
        return DEFAULT_MAX_FAILED_FRACTION
    value = float(raw)
    if not 0.0 <= value <= 1.0:
        raise ValueError(
            f"{MAX_FAILED_FRACTION_ENV} must be between 0 and 1 (got {raw!r})"
        )
    return value


def check_judge_failures(task: str, judge: str, n_valid: int, n_total: int) -> None:
    """Raise if the judge gave too few usable verdicts for the score to mean anything."""
    if n_total == 0:
        return
    failed = n_total - n_valid
    limit = max_failed_fraction()
    if n_valid == 0 or failed / n_total > limit:
        raise RuntimeError(
            f"{task}: the judge {judge} gave a usable verdict for only {n_valid} of {n_total} "
            f"items ({failed} failed: unreachable, rate-limited or unparsable answers); "
            f"more than {limit:.0%} failed, so no score is reported. "
            f"Check that the judge is served (see <TASK>_JUDGE_MODEL), or raise "
            f"{MAX_FAILED_FRACTION_ENV} to accept more failures."
        )


# A judge under load can return a garbled answer for a prompt it answers fine on its
# own (api.inference.cscs.ch's Gemma-4-31B-it, 2026-11-27): ask it again before
# counting the item as failed.
JUDGE_PARSE_ATTEMPTS_ENV = "JUDGE_PARSE_ATTEMPTS"
JUDGE_MAX_WORKERS_ENV = "JUDGE_MAX_WORKERS"


def parse_attempts(default: int = 5) -> int:
    return max(1, int(os.getenv(JUDGE_PARSE_ATTEMPTS_ENV) or default))


def max_workers(default: int = 16) -> int:
    """How many judge requests run at once: JUDGE_MAX_WORKERS, else the task's default."""
    return max(1, int(os.getenv(JUDGE_MAX_WORKERS_ENV) or default))


# Its garbled answers come in bursts that last minutes (evalsdev 50aaf80a and c7c88c75,
# 2026-11-29: a different language failed in each run, and the one that failed in the
# first passed in the second): asking again at once gets the same garbage, so wait
# longer before each new attempt. The waits share one budget per process, so a
# judge that never recovers costs at most that long in all.
JUDGE_PARSE_BACKOFF_ENV = "JUDGE_PARSE_BACKOFF"
JUDGE_PARSE_BACKOFF_BUDGET_ENV = "JUDGE_PARSE_BACKOFF_BUDGET"
DEFAULT_PARSE_BACKOFF = 15.0  # seconds before the 2nd attempt, doubling after
MAX_PARSE_BACKOFF = 300.0
DEFAULT_PARSE_BACKOFF_BUDGET = 7200.0

_sleep = time.sleep
_waited = 0.0
_waited_lock = threading.Lock()


def _seconds(env: str, default: float) -> float:
    raw = os.getenv(env, "").strip()
    return max(0.0, float(raw)) if raw else default


def _wait_before_attempt(attempt: int) -> None:
    """Sleep before attempt number `attempt` + 2, within what is left of the budget."""
    global _waited
    wait = min(
        _seconds(JUDGE_PARSE_BACKOFF_ENV, DEFAULT_PARSE_BACKOFF) * 2**attempt,
        MAX_PARSE_BACKOFF,
    )
    with _waited_lock:
        wait = min(
            wait,
            _seconds(JUDGE_PARSE_BACKOFF_BUDGET_ENV, DEFAULT_PARSE_BACKOFF_BUDGET)
            - _waited,
        )
        if wait <= 0:
            return
        _waited += wait
    _sleep(wait)


def judge_until_parsed(ask, parse, attempts=None):
    """parse(ask()) until it is not None, at most `attempts` times; None if never.
    ask() returning None (unreachable after its own retries) also counts as an attempt.
    Waits between attempts (JUDGE_PARSE_BACKOFF, doubling, within JUDGE_PARSE_BACKOFF_BUDGET)."""
    n = attempts or parse_attempts()
    for i in range(n):
        answer = ask()
        if answer is not None:
            parsed = parse(answer)
            if parsed is not None:
                return parsed
        if i < n - 1:
            _wait_before_attempt(i)
    return None
