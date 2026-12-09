import asyncio
import logging
import re
import socket
from collections import Counter

import pytest


pytest.importorskip("aiohttp")

import aiohttp
from aiohttp import web

from lm_eval.models import adaptive_concurrency
from lm_eval.models.adaptive_concurrency import (
    OTHER,
    OUTAGE,
    OVERLOAD,
    RATE,
    EndpointDownError,
    classify,
)
from lm_eval.models.openai_completions import LocalCompletionsAPI
from lm_eval.models.streaming import StreamError


OK = {"choices": [{"index": 0, "text": "ok", "finish_reason": "stop"}]}


def http_error(status):
    return aiohttp.ClientResponseError(None, (), status=status, message="x")


def refused():
    return aiohttp.ClientConnectorError(None, OSError(61, "Connection refused"))


def make_model(url="http://127.0.0.1:1/v1/completions", **kwargs):
    kwargs = {"num_concurrent": 4, "adaptive_concurrency": True, **kwargs}
    model = LocalCompletionsAPI(
        base_url=url, model="m", tokenizer_backend=None, **kwargs
    )
    if model._adaptive is not None:
        model._adaptive.backoff = (0, 0, 0)  # no pause between retries
        model._adaptive.probe_interval = 0.05
    return model


def run(model, n):
    prompts = [f"p{i}" for i in range(n)]
    return asyncio.run(
        model.get_batched_requests(
            prompts, [None] * n, generate=True, gen_kwargs={"until": []}
        )
    )


def script(model, monkeypatch, outcome, duration=0.01):
    """Replace the HTTP request: ``outcome(prompt, attempt)`` is an exception to
    raise or None to answer. Returns the attempts per prompt and the peak number of
    requests in flight."""
    attempts, state = Counter(), {"now": 0, "peak": 0}

    async def fake_apost(session, payload):
        prompt = payload["prompt"]
        attempts[prompt] += 1
        state["now"] += 1
        state["peak"] = max(state["peak"], state["now"])
        try:
            await asyncio.sleep(duration)
            error = outcome(prompt, attempts[prompt])
            if error is not None:
                raise error
            return OK
        finally:
            state["now"] -= 1

    monkeypatch.setattr(model, "_apost", fake_apost)
    return attempts, state


def limit_changes(caplog):
    return re.findall(r"limit (\d+ -> \d+)", caplog.text)


@pytest.fixture(autouse=True)
def _logs(caplog, monkeypatch):
    caplog.set_level(logging.INFO)
    # test requests fail within milliseconds: none is a "fast" 502/504
    monkeypatch.setattr(adaptive_concurrency, "FAST_GATEWAY_ERROR_SECONDS", 0)


def test_off_by_default_and_needs_concurrency():
    assert make_model(adaptive_concurrency=False)._adaptive is None
    assert make_model(num_concurrent=1)._adaptive is None
    assert make_model(num_concurrent=8)._adaptive.limit == 8
    assert make_model(num_concurrent=8, initial_concurrent=2)._adaptive.limit == 2


def test_failures_are_classified(monkeypatch):
    monkeypatch.setattr(adaptive_concurrency, "FAST_GATEWAY_ERROR_SECONDS", 10)
    assert classify(http_error(429)) == RATE
    assert classify(http_error(503)) == OUTAGE
    assert classify(refused()) == OUTAGE
    # a proxy that gave up on a long request, against one with no server behind it
    assert classify(http_error(502), elapsed=600) == OVERLOAD
    assert classify(http_error(504), elapsed=600) == OVERLOAD
    assert classify(http_error(502), elapsed=0.2) == OUTAGE
    assert classify(asyncio.TimeoutError()) == OVERLOAD
    assert classify(StreamError("cut")) == OVERLOAD
    assert classify(aiohttp.ServerDisconnectedError()) == OVERLOAD
    assert classify(http_error(400)) == OTHER
    assert classify(ValueError("parse")) == OTHER


def test_limit_grows_with_successes_up_to_num_concurrent(monkeypatch, caplog):
    model = make_model(num_concurrent=3, initial_concurrent=1)
    _, state = script(model, monkeypatch, lambda prompt, attempt: None)
    assert len(run(model, 12)) == 12
    assert limit_changes(caplog) == ["1 -> 2", "2 -> 3"]
    assert state["peak"] == 3
    # the next batch (another task of the run) starts where this one ended
    run(model, 3)
    assert model._adaptive.limit == 3


def test_an_overloaded_round_halves_the_limit_once(monkeypatch, caplog):
    model = make_model(num_concurrent=8, max_retries=2)
    # all eight requests of the first round time out at the proxy
    attempts, _ = script(
        model, monkeypatch, lambda p, attempt: http_error(504) if attempt == 1 else None
    )
    assert len(run(model, 8)) == 8
    assert limit_changes(caplog)[0] == "8 -> 4"
    assert not [c for c in limit_changes(caplog)[1:] if c in ("4 -> 2", "2 -> 1")]
    assert set(attempts.values()) == {2}


@pytest.mark.parametrize(
    "error", [http_error(504), asyncio.TimeoutError(), StreamError("cut")]
)
def test_one_request_that_keeps_failing_does_not_lower_the_limit(
    monkeypatch, caplog, error
):
    model = make_model(num_concurrent=4, max_retries=3)
    attempts, _ = script(
        model,
        monkeypatch,
        lambda p, attempt: error if p == "p0" and attempt < 3 else None,
    )
    assert len(run(model, 12)) == 12
    assert attempts["p0"] == 3
    assert limit_changes(caplog) == []
    assert model._adaptive.limit == 4


def test_a_429_halves_the_limit_at_once(monkeypatch, caplog):
    model = make_model(num_concurrent=4, max_retries=3)
    script(
        model,
        monkeypatch,
        lambda p, attempt: http_error(429) if p == "p0" and attempt == 1 else None,
    )
    run(model, 4)
    assert limit_changes(caplog)[0] == "4 -> 2"


def test_failures_still_use_up_max_retries(monkeypatch):
    model = make_model(num_concurrent=2, max_retries=3)
    attempts, _ = script(
        model, monkeypatch, lambda p, attempt: http_error(400) if p == "p1" else None
    )
    with pytest.raises(aiohttp.ClientResponseError):
        run(model, 3)
    assert attempts["p1"] == 3
    assert model._adaptive.limit == 2


def test_outage_pauses_requests_and_does_not_use_up_retries(monkeypatch, caplog):
    """The endpoint refuses connections for a while: far more failures than
    max_retries, one probe at a time, and every request is answered in the end."""
    model = make_model(num_concurrent=4, max_retries=2)
    down = {"left": 12}

    def outcome(prompt, attempt):
        if down["left"] > 0:
            down["left"] -= 1
            return refused()
        return None

    attempts, _ = script(model, monkeypatch, outcome)
    assert len(run(model, 8)) == 8
    assert max(attempts.values()) > 2
    assert "looks down" in caplog.text and "is back" in caplog.text
    assert limit_changes(caplog) == []
    assert model._adaptive.limit == 4
    assert not model._adaptive.is_open


def test_only_one_probe_runs_while_the_endpoint_is_down(monkeypatch):
    model = make_model(num_concurrent=4, max_retries=2)
    down = {"left": 6, "in_flight_while_down": []}
    in_flight = {"now": 0}

    async def fake_apost(session, payload):
        in_flight["now"] += 1
        try:
            if model._adaptive.is_open:
                down["in_flight_while_down"].append(in_flight["now"])
            await asyncio.sleep(0)
            if down["left"] > 0:
                down["left"] -= 1
                raise refused()
            return OK
        finally:
            in_flight["now"] -= 1

    monkeypatch.setattr(model, "_apost", fake_apost)
    assert len(run(model, 6)) == 6
    # Four requests fail together and two probes fail; the third probe gets through.
    # The first probe starts while the last of the four are still failing.
    assert len(down["in_flight_while_down"]) == 3
    assert down["in_flight_while_down"][1:] == [1, 1]


def test_outage_longer_than_max_outage_minutes_ends_the_run(monkeypatch, caplog):
    model = make_model(num_concurrent=3, max_retries=2, max_outage_minutes=0.005)
    attempts, _ = script(model, monkeypatch, lambda p, attempt: refused())
    with pytest.raises(EndpointDownError, match="max_outage_minutes"):
        run(model, 5)
    assert sum(attempts.values()) > 3  # the probes went on for the 0.3 s
    assert "still down" in caplog.text


def test_a_cut_round_followed_by_an_outage_keeps_the_limit(monkeypatch, caplog):
    """A restart cuts the running responses, then refuses connections: the halving
    the cut responses caused is taken back."""
    model = make_model(num_concurrent=4, max_retries=3)
    refusals = {"left": 3}

    def outcome(prompt, attempt):
        if attempt == 1:
            return StreamError("cut")
        if refusals["left"] > 0:
            refusals["left"] -= 1
            return refused()
        return None

    script(model, monkeypatch, outcome)
    assert len(run(model, 4)) == 4
    assert limit_changes(caplog) == ["4 -> 2", "2 -> 4"]


def test_a_503_answered_by_the_first_probe_counts_as_load(monkeypatch, caplog):
    model = make_model(num_concurrent=4, max_retries=3)
    script(
        model,
        monkeypatch,
        lambda p, attempt: (
            http_error(503) if p in ("p0", "p5") and attempt == 1 else None
        ),
    )
    assert len(run(model, 12)) == 12
    assert "4 -> 2" in limit_changes(caplog)
    assert "still down" not in caplog.text


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_run_survives_a_server_that_starts_late():
    """Over HTTP: nothing listens at first (connection refused), then the server
    comes up answering 503 for a moment, then serves."""
    port = free_port()
    seen = Counter()

    async def handler(request):
        seen["requests"] += 1
        if seen["requests"] <= 2:
            return web.json_response({"error": "no provider"}, status=503)
        return web.json_response(OK)

    async def main():
        model = make_model(
            f"http://127.0.0.1:{port}/v1/completions", num_concurrent=3, max_retries=2
        )
        prompts = [f"p{i}" for i in range(6)]
        job = asyncio.create_task(
            model.get_batched_requests(
                prompts, [None] * 6, generate=True, gen_kwargs={"until": []}
            )
        )
        await asyncio.sleep(0.3)
        assert model._adaptive.is_open and not job.done()
        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port).start()
        try:
            return model, await asyncio.wait_for(job, 10)
        finally:
            await runner.cleanup()

    model, results = asyncio.run(main())
    assert [list(map(str, r)) for r in results] == [["ok"]] * 6
    assert seen["requests"] == 8  # two 503 probes, then the six requests
    assert model._adaptive.limit == 3 and not model._adaptive.is_open
