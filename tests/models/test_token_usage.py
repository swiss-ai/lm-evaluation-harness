"""Tests for per-response token usage extraction and fallback in API models."""

from lm_eval.models.api_models import (
    Generation,
    _merge_usage,
    parse_token_usage,
    token_usage_info,
    with_finish_reasons,
)


THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


class _DummyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return text.split()


def test_parse_token_usage_single_choice_with_reasoning():
    output = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"content": "42", "reasoning": "6 * 7 = 42"},
            }
        ],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 35,
            "total_tokens": 135,
            "completion_tokens_details": {"reasoning_tokens": 25},
        },
    }
    assert parse_token_usage(output) == [
        {
            "input_tokens": 100,
            "output_tokens": 35,
            "total_tokens": 135,
            "thinking_tokens": 25,
        }
    ]


def test_parse_token_usage_ignores_silent_zero_when_reasoning_text_present():
    # vLLM parsers that don't override count_reasoning_tokens return 0 even when
    # message.reasoning is populated; drop the bogus 0 so the fallback can measure it.
    output = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"content": "42", "reasoning": "step by step"},
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 10,
            "total_tokens": 30,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }
    assert parse_token_usage(output) == [
        {"input_tokens": 20, "output_tokens": 10, "total_tokens": 30}
    ]


def test_parse_token_usage_keeps_zero_when_no_reasoning_text():
    output = {
        "choices": [
            {
                "index": 0,
                "finish_reason": "stop",
                "message": {"content": "42"},
            }
        ],
        "usage": {
            "prompt_tokens": 20,
            "completion_tokens": 5,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }
    assert parse_token_usage(output) == [
        {
            "input_tokens": 20,
            "output_tokens": 5,
            "total_tokens": 25,
            "thinking_tokens": 0,
        }
    ]


def test_parse_token_usage_skips_multi_choice_response():
    output = {
        "choices": [
            {"index": 0, "finish_reason": "stop", "text": "a"},
            {"index": 1, "finish_reason": "stop", "text": "b"},
        ],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
    }
    assert parse_token_usage(output) == [None, None]


def test_with_finish_reasons_attaches_usage_and_merge_usage_sums_phases():
    out1 = {
        "choices": [{"index": 0, "finish_reason": "stop", "text": "<think>a</think>"}],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 6,
            "total_tokens": 16,
            "completion_tokens_details": {"reasoning_tokens": 6},
        },
    }
    out2 = {
        "choices": [{"index": 0, "finish_reason": "stop", "text": "answer"}],
        "usage": {
            "prompt_tokens": 18,
            "completion_tokens": 4,
            "total_tokens": 22,
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }
    g1 = with_finish_reasons(["<think>a</think>"], out1)[0]
    g2 = with_finish_reasons(["answer"], out2)[0]
    assert g1.usage == {
        "input_tokens": 10,
        "output_tokens": 6,
        "total_tokens": 16,
        "thinking_tokens": 6,
    }
    assert _merge_usage(g1.usage, g2.usage) == {
        "input_tokens": 28,
        "output_tokens": 10,
        "total_tokens": 38,
        "thinking_tokens": 6,
    }


def test_token_usage_info_prefers_server_and_sets_response_length_tokens():
    gen = Generation("<think>a b</think> c")
    gen.finish_reason = "stop"
    gen.usage = {
        "input_tokens": 50,
        "output_tokens": 12,
        "total_tokens": 62,
        "thinking_tokens": 9,
    }
    info = token_usage_info(
        gen,
        length_info={"thinking_length_tokens": 3},
        think_start_token=THINK_OPEN,
        think_end_token=THINK_CLOSE,
        tokenizer=_DummyTokenizer(),
    )
    assert info == {
        "input_tokens": 50,
        "output_tokens": 12,
        "total_tokens": 62,
        "thinking_tokens": 9,
        "response_length_tokens": 12,
    }


def test_token_usage_info_fallback_truncated_mid_thought():
    gen = Generation("<think>still thinking when budget ran out")
    gen.finish_reason = "length"
    gen.usage = {"input_tokens": 100, "output_tokens": 32768, "total_tokens": 32868}
    info = token_usage_info(
        gen,
        length_info={},
        think_start_token=THINK_OPEN,
        think_end_token=THINK_CLOSE,
        track_thinking_metrics=True,
        tokenizer=_DummyTokenizer(),
    )
    assert info["thinking_tokens"] == 32768
    assert info["output_tokens"] == 32768
    assert info["total_tokens"] == 32868


def test_token_usage_info_fallback_tokenizer_and_non_thinking():
    # Malformed (missing open) but closed: still measured via tokenizer fallback.
    gen = Generation("reasoning words </think> final")
    gen.finish_reason = "stop"
    gen.usage = {"input_tokens": 10, "output_tokens": 8, "total_tokens": 18}
    info = token_usage_info(
        gen,
        length_info={},
        think_start_token=THINK_OPEN,
        think_end_token=THINK_CLOSE,
        track_thinking_metrics=True,
        tokenizer=_DummyTokenizer(),
    )
    assert info["thinking_tokens"] == 3  # ["reasoning", "words", "</think>"]

    # Non-thinking run without server reasoning_tokens: thinking_tokens omitted.
    plain = Generation("just an answer")
    plain.finish_reason = "stop"
    plain.usage = {"input_tokens": 10, "output_tokens": 3, "total_tokens": 13}
    plain_info = token_usage_info(plain, length_info={})
    assert "thinking_tokens" not in plain_info
    assert plain_info["output_tokens"] == 3
    assert plain_info["total_tokens"] == 13
