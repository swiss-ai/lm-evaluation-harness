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
            "response_length_tokens": 35,
            "total_tokens": 135,
            "thinking_length_tokens": 25,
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
        {"input_tokens": 20, "response_length_tokens": 10, "total_tokens": 30}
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
            "response_length_tokens": 5,
            "total_tokens": 25,
            "thinking_length_tokens": 0,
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
        "response_length_tokens": 6,
        "total_tokens": 16,
        "thinking_length_tokens": 6,
    }
    assert _merge_usage(g1.usage, g2.usage) == {
        "input_tokens": 28,
        "response_length_tokens": 10,
        "total_tokens": 38,
        "thinking_length_tokens": 6,
    }


def test_token_usage_info_prefers_server_over_length_info():
    gen = Generation("<think>a b</think> c")
    gen.finish_reason = "stop"
    gen.usage = {
        "input_tokens": 50,
        "response_length_tokens": 12,
        "total_tokens": 62,
        "thinking_length_tokens": 9,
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
        "response_length_tokens": 12,
        "total_tokens": 62,
        "thinking_length_tokens": 9,
    }


def test_token_usage_info_fallback_truncated_mid_thought():
    gen = Generation("<think>still thinking when budget ran out")
    gen.finish_reason = "length"
    gen.usage = {
        "input_tokens": 100,
        "response_length_tokens": 32768,
        "total_tokens": 32868,
    }
    info = token_usage_info(
        gen,
        length_info={},
        think_start_token=THINK_OPEN,
        think_end_token=THINK_CLOSE,
        track_thinking_metrics=True,
        tokenizer=_DummyTokenizer(),
    )
    assert info["thinking_length_tokens"] == 32768
    assert info["response_length_tokens"] == 32768
    assert info["total_tokens"] == 32868


def test_token_usage_info_fallback_tokenizer_and_non_thinking():
    # Malformed (missing open) but closed: still measured via tokenizer fallback.
    gen = Generation("reasoning words </think> final")
    gen.finish_reason = "stop"
    gen.usage = {"input_tokens": 10, "response_length_tokens": 8, "total_tokens": 18}
    info = token_usage_info(
        gen,
        length_info={},
        think_start_token=THINK_OPEN,
        think_end_token=THINK_CLOSE,
        track_thinking_metrics=True,
        tokenizer=_DummyTokenizer(),
    )
    assert info["thinking_length_tokens"] == 3  # ["reasoning", "words", "</think>"]

    # Non-thinking run without server reasoning_tokens: thinking_length_tokens omitted.
    plain = Generation("just an answer")
    plain.finish_reason = "stop"
    plain.usage = {"input_tokens": 10, "response_length_tokens": 3, "total_tokens": 13}
    plain_info = token_usage_info(plain, length_info={})
    assert "thinking_length_tokens" not in plain_info
    assert plain_info["response_length_tokens"] == 3
    assert plain_info["total_tokens"] == 13

    # Explicitly untracked thinking run suppresses local tokenizer fallback too.
    untracked = Generation("<think>a b</think> c")
    untracked.finish_reason = "stop"
    untracked.usage = {
        "input_tokens": 10,
        "response_length_tokens": 5,
        "total_tokens": 15,
    }
    untracked_info = token_usage_info(
        untracked,
        length_info={},
        think_start_token=THINK_OPEN,
        think_end_token=THINK_CLOSE,
        track_thinking_metrics=False,
        tokenizer=_DummyTokenizer(),
    )
    assert "thinking_length_tokens" not in untracked_info


def test_parse_token_usage_empty_choices_preserves_batch_alignment():
    outputs = [
        {"choices": []},
        {
            "choices": [{"index": 0, "finish_reason": "stop", "text": "ok"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        },
    ]
    assert parse_token_usage(outputs) == [
        {"input_tokens": 5, "response_length_tokens": 2, "total_tokens": 7}
    ]


def test_merge_usage_edge_cases():
    # Silent-0 phase 1 (thinking_length_tokens stripped) + phase 2 with 0:
    # must NOT leak 0 into merged usage when phase 1 actually reasoned.
    first = {"input_tokens": 10, "response_length_tokens": 50, "total_tokens": 60}
    second = {
        "input_tokens": 62,
        "response_length_tokens": 4,
        "total_tokens": 66,
        "thinking_length_tokens": 0,
    }
    assert _merge_usage(first, second, first_has_reasoning=True) == {
        "input_tokens": 72,
        "response_length_tokens": 54,
        "total_tokens": 126,
    }
    # When phase 1 had no reasoning, phase 2's thinking_length_tokens is kept.
    assert _merge_usage(first, second, first_has_reasoning=False) == {
        "input_tokens": 72,
        "response_length_tokens": 54,
        "total_tokens": 126,
        "thinking_length_tokens": 0,
    }
    # Phase 1 missing usage (e.g. multi-choice batch): don't return phase 2 alone.
    assert _merge_usage(None, second, first_has_reasoning=True) is None
    # Phase 2 unsent (e.g. skip_overlong_prompts): keep phase 1's usage.
    assert _merge_usage(first, None, first_has_reasoning=True) == first


def test_token_usage_info_no_selection_bias_without_tokenizer():
    # Without a tokenizer (default on local-chat-completions) and without server
    # reasoning_tokens, closed thinking cannot be measured, so truncated and
    # non-thinking fallbacks must also stay omitted instead of biasing the mean.
    truncated = Generation("<think>ran out of budget")
    truncated.finish_reason = "length"
    truncated.usage = {
        "input_tokens": 10,
        "response_length_tokens": 32768,
        "total_tokens": 32778,
    }
    trunc_info = token_usage_info(
        truncated,
        length_info={},
        think_start_token=THINK_OPEN,
        think_end_token=THINK_CLOSE,
        track_thinking_metrics=True,
        tokenizer=None,
    )
    assert "thinking_length_tokens" not in trunc_info
    assert trunc_info["response_length_tokens"] == 32768

    no_think = Generation("direct answer")
    no_think.finish_reason = "stop"
    no_think.usage = {
        "input_tokens": 10,
        "response_length_tokens": 2,
        "total_tokens": 12,
    }
    no_think_info = token_usage_info(
        no_think,
        length_info={},
        think_start_token=THINK_OPEN,
        think_end_token=THINK_CLOSE,
        track_thinking_metrics=True,
        tokenizer=None,
    )
    assert "thinking_length_tokens" not in no_think_info


def test_token_usage_info_does_not_emit_zero_on_open_prefilled_or_unsent():
    # Prefilled <think> that hit EOS without closing must not be logged as 0.
    unclosed = Generation("still reasoning when eos hit")
    unclosed.finish_reason = "stop"
    unclosed.usage = {
        "input_tokens": 10,
        "response_length_tokens": 5,
        "total_tokens": 15,
    }
    unclosed_info = token_usage_info(
        unclosed,
        length_info={},
        think_start_token=THINK_OPEN,
        think_end_token=THINK_CLOSE,
        open_prefilled=True,
        track_thinking_metrics=True,
        tokenizer=_DummyTokenizer(),
    )
    assert "thinking_length_tokens" not in unclosed_info

    # Unsent / failed request (finish_reason=None) must not emit 0.
    unsent = Generation("")
    unsent.finish_reason = None
    unsent_info = token_usage_info(
        unsent,
        length_info={},
        think_start_token=THINK_OPEN,
        think_end_token=THINK_CLOSE,
        track_thinking_metrics=True,
        tokenizer=_DummyTokenizer(),
    )
    assert "thinking_length_tokens" not in unsent_info


def test_token_usage_info_overrides_bogus_zero_for_inline_thinking():
    # Inline <think>...</think> (e.g. /v1/completions or chat without a server
    # reasoning parser) when server reports reasoning_tokens=0: fall back to tokenizer.
    inline = Generation("<think>step one two</think> answer")
    inline.finish_reason = "stop"
    inline.usage = {
        "input_tokens": 10,
        "response_length_tokens": 6,
        "total_tokens": 16,
        "thinking_length_tokens": 0,
    }
    info = token_usage_info(
        inline,
        length_info={},
        think_start_token=THINK_OPEN,
        think_end_token=THINK_CLOSE,
        track_thinking_metrics=True,
        tokenizer=_DummyTokenizer(),
    )
    assert info["thinking_length_tokens"] == 3  # ["<think>step", "one", "two</think>"]

    # Truncated inline thinking with bogus reasoning_tokens=0 uses response_length_tokens.
    trunc_inline = Generation("<think>still going")
    trunc_inline.finish_reason = "length"
    trunc_inline.usage = {
        "input_tokens": 10,
        "response_length_tokens": 1024,
        "total_tokens": 1034,
        "thinking_length_tokens": 0,
    }
    trunc_info = token_usage_info(
        trunc_inline,
        length_info={},
        think_start_token=THINK_OPEN,
        think_end_token=THINK_CLOSE,
        track_thinking_metrics=True,
        tokenizer=_DummyTokenizer(),
    )
    assert trunc_info["thinking_length_tokens"] == 1024

    # Genuinely empty <think></think> keeps server thinking_length_tokens=0.
    empty_think = Generation("<think></think> answer")
    empty_think.finish_reason = "stop"
    empty_think.usage = {
        "input_tokens": 10,
        "response_length_tokens": 3,
        "total_tokens": 13,
        "thinking_length_tokens": 0,
    }
    empty_info = token_usage_info(
        empty_think,
        length_info={},
        think_start_token=THINK_OPEN,
        think_end_token=THINK_CLOSE,
        track_thinking_metrics=True,
        tokenizer=_DummyTokenizer(),
    )
    assert empty_info["thinking_length_tokens"] == 0
