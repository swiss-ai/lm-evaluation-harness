import asyncio
import json

import pytest

from lm_eval.models.api_models import _can_stream, _read_event_stream


class FakeResponse:
    def __init__(self, events, done=True):
        lines = [f"data: {json.dumps(e)}\n" for e in events]
        if done:
            lines.append("data: [DONE]\n")
        self.content = self._iter(lines)

    @staticmethod
    async def _iter(lines):
        for line in lines:
            yield line.encode()
            yield b"\n"


def read(events, done=True):
    return asyncio.run(_read_event_stream(FakeResponse(events, done)))


def chunk(delta=None, finish=None, index=0, **extra):
    return {
        "choices": [{"index": index, "delta": delta or {}, "finish_reason": finish}],
        **extra,
    }


def test_text_and_reasoning_are_joined():
    out = read(
        [
            chunk({"role": "assistant", "content": ""}),
            chunk({"reasoning": "think "}),
            chunk({"reasoning": "more"}),
            chunk({"content": "an"}),
            chunk({"content": "swer"}, finish="stop"),
            {"choices": [], "usage": {"completion_tokens": 5}},
        ]
    )
    message = out["choices"][0]["message"]
    assert message["content"] == "answer"
    assert message["reasoning"] == "think more"
    assert out["choices"][0]["finish_reason"] == "stop"
    assert out["usage"] == {"completion_tokens": 5}


def test_tool_call_fragments_are_merged_by_index():
    out = read(
        [
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "get", "arguments": ""},
                        }
                    ]
                }
            ),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"a":'}}]}),
            chunk({"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}),
            chunk(
                {
                    "tool_calls": [
                        {
                            "index": 1,
                            "id": "c2",
                            "function": {"name": "put", "arguments": "{}"},
                        }
                    ]
                }
            ),
            chunk(finish="tool_calls"),
        ]
    )
    message = out["choices"][0]["message"]
    assert message["content"] is None
    assert [c["function"] for c in message["tool_calls"]] == [
        {"name": "get", "arguments": '{"a":1}'},
        {"name": "put", "arguments": "{}"},
    ]
    assert message["tool_calls"][0]["id"] == "c1"


def test_completions_text_and_several_choices():
    out = read(
        [
            {"choices": [{"index": 1, "text": "b", "finish_reason": None}]},
            {"choices": [{"index": 0, "text": "a", "finish_reason": None}]},
            {
                "choices": [
                    {"index": 0, "text": "!", "finish_reason": "length"},
                    {"index": 1, "text": "", "finish_reason": "stop"},
                ]
            },
        ]
    )
    assert [(c["text"], c["finish_reason"]) for c in out["choices"]] == [
        ("a!", "length"),
        ("b", "stop"),
    ]


@pytest.mark.parametrize(
    "events,done",
    [
        ([chunk({"content": "cut"})], True),  # no finish_reason
        ([chunk({"content": "cut"}, finish="stop")], False),  # no [DONE]
        ([{"error": {"message": "boom"}}], True),
        ([], True),
    ],
)
def test_incomplete_or_failed_stream_raises(events, done):
    with pytest.raises(ConnectionError):
        read(events, done)


def test_only_generation_requests_stream():
    assert _can_stream({"messages": [], "max_tokens": 8})
    assert not _can_stream({"prompt": "x", "echo": True, "logprobs": 1})
