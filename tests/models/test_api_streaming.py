import asyncio
import json

import pytest


pytest.importorskip("aiohttp")

from aiohttp import ClientSession, ClientTimeout, web

from lm_eval.models.openai_completions import LocalCompletionsAPI
from lm_eval.models.streaming import StreamAssembler, StreamError


def sse(*chunks, done=True) -> bytes:
    events = [f"data: {json.dumps(c, ensure_ascii=False)}\n\n" for c in chunks]
    return "".join([": ping\n\n", *events, "data: [DONE]\n\n" * done]).encode()


def chat(delta, finish_reason=None, index=0):
    return {
        "choices": [{"index": index, "delta": delta, "finish_reason": finish_reason}]
    }


def assemble(body: bytes, size: int = 7) -> dict:
    assembler = StreamAssembler()
    for start in range(0, len(body), size):
        assembler.feed(body[start : start + size])
    return assembler.result()


def test_chat_stream_is_reassembled():
    usage = {"choices": [], "usage": {"completion_tokens": 3}}
    out = assemble(
        sse(
            chat({"role": "assistant", "content": ""}),
            chat({"reasoning": "hm "}),
            chat({"reasoning": "ok"}),
            chat({"content": "Zür"}),
            chat({"content": "ich"}, "stop"),
            usage,
        ),
        size=1,  # splits lines and multi-byte characters
    )
    assert out["choices"][0]["message"] == {
        "role": "assistant",
        "content": "Zürich",
        "reasoning": "hm ok",
    }
    assert out["choices"][0]["finish_reason"] == "stop"
    assert out["usage"] == {"completion_tokens": 3}


def test_tool_calls_are_joined():
    first = {"index": 0, "id": "a", "type": "function", "function": {"name": "f"}}
    pieces = [{"index": 0, "function": {"arguments": a}} for a in ('{"x":', "1}")]
    out = assemble(
        sse(
            chat({"tool_calls": [first]}),
            *(chat({"tool_calls": [p]}) for p in pieces),
            chat({}, "tool_calls"),
        )
    )
    message = out["choices"][0]["message"]
    assert message["content"] is None
    assert message["tool_calls"] == [
        {
            "id": "a",
            "type": "function",
            "function": {"name": "f", "arguments": '{"x":1}'},
        }
    ]


def test_completion_text_and_token_ids_are_joined_per_choice():
    def piece(index, text, ids, finish=None, **extra):
        choice = {"index": index, "text": text, "token_ids": ids, **extra}
        return {"choices": [{**choice, "finish_reason": finish}]}

    out = assemble(
        sse(
            piece(1, "c", [3], prompt_token_ids=[9]),
            piece(0, "a", [1], prompt_token_ids=[9]),
            piece(0, "b", [2], "stop", stop_reason=7),
            piece(1, "d", [4], "length"),
        )
    )
    first, second = out["choices"]
    assert (first["text"], first["token_ids"], first["stop_reason"]) == (
        "ab",
        [1, 2],
        7,
    )
    assert first["prompt_token_ids"] == [9]
    assert (second["text"], second["finish_reason"]) == ("cd", "length")


@pytest.mark.parametrize(
    "body",
    [
        sse(chat({"content": "half"}), done=False),
        sse(chat({"content": "half"})),
        sse({"error": {"message": "engine died"}}),
    ],
)
def test_unfinished_or_failed_stream_raises(body):
    with pytest.raises(StreamError):
        assemble(body)


@pytest.mark.parametrize("concurrent", [False, True])
def test_generation_longer_than_timeout_succeeds(concurrent):
    """Both transports stream; `timeout` bounds the silence, not the whole answer."""
    seen = []

    async def handler(request):
        seen.append(await request.json())
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for i in range(4):
            await asyncio.sleep(0.4)
            finish = "stop" if i == 3 else None
            choice = {"index": 0, "text": str(i), "finish_reason": finish}
            await response.write(sse({"choices": [choice]}, done=False))
        await response.write(b"data: [DONE]\n\n")
        return response

    async def run():
        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = runner.addresses[0][1]
        model = LocalCompletionsAPI(
            base_url=f"http://127.0.0.1:{port}/v1/completions",
            model="m",
            tokenizer_backend=None,
            stream=True,
            timeout=1,
        )
        try:
            if not concurrent:
                return await asyncio.to_thread(model._post, {"prompt": "p"})
            async with ClientSession(timeout=ClientTimeout(total=1)) as session:
                return await model._apost(session, {"prompt": "p"})
        finally:
            await runner.cleanup()

    out = asyncio.run(run())
    assert out["choices"][0]["text"] == "0123"
    assert seen[0]["stream"] is True


def test_loglikelihood_logprobs_and_default_are_not_streamed():
    kwargs = {"model": "m", "tokenizer_backend": None}
    assert not LocalCompletionsAPI(**kwargs)._streams({})
    streaming = LocalCompletionsAPI(stream=True, **kwargs)
    assert not streaming._streams({"echo": True})
    assert not streaming._streams({"logprobs": True})
    assert not streaming._streams({"logprobs": 0})
    assert streaming._streams({"logprobs": False})


@pytest.mark.parametrize("concurrent", [False, True])
def test_extra_headers_are_sent_next_to_the_authorization(concurrent, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    seen = []

    async def handler(request):
        seen.append(request.headers)
        return web.json_response({"choices": [{"index": 0, "text": "ok"}]})

    async def run():
        app = web.Application()
        app.router.add_post("/v1/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        model = LocalCompletionsAPI(
            base_url=f"http://127.0.0.1:{runner.addresses[0][1]}/v1/completions",
            model="m",
            tokenizer_backend=None,
            extra_headers={"X-Request-Timeout": 3600},
        )
        try:
            if not concurrent:
                return await asyncio.to_thread(model._post, {"prompt": "p"})
            async with ClientSession() as session:
                return await model._apost(session, {"prompt": "p"})
        finally:
            await runner.cleanup()

    asyncio.run(run())
    assert seen[0]["X-Request-Timeout"] == "3600"
    assert seen[0]["Authorization"] == "Bearer key"
