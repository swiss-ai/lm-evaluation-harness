import pytest

from lm_eval.models.utils import (
    build_length_info,
    check_system_boilerplate,
    compute_generation_length_info,
    compute_thinking_format_info,
    detect_open_prefilled,
    detect_think_end_token,
    detect_think_start_token,
    get_template_special_tokens,
    maybe_truncate,
    normalize_gen_kwargs,
    postprocess_generated_text,
    resolve_think_tokens,
    resolve_track_thinking_metrics,
    strip_system_boilerplate_from_template,
    template_declares_reasoning,
    truncate_before_stops,
    truncate_tokens,
)


class TestTruncateTokens:
    def test_left(self):
        tokens = [1, 2, 3, 4, 5]
        assert truncate_tokens(tokens, 3, side="left") == [3, 4, 5]

    def test_right(self):
        tokens = [1, 2, 3, 4, 5]
        assert truncate_tokens(tokens, 3, side="right") == [1, 2, 3]

    def test_middle(self):
        tokens = [1, 2, 3, 4, 5]
        # max_length=3: left_length=1, right_length=2 -> [1] + [4, 5]
        assert truncate_tokens(tokens, 3, side="middle") == [1, 4, 5]

    def test_middle_even(self):
        tokens = [1, 2, 3, 4, 5, 6]
        # max_length=4: left_length=2, right_length=2 -> [1, 2] + [5, 6]
        assert truncate_tokens(tokens, 4, side="middle") == [1, 2, 5, 6]

    def test_no_truncation_needed(self):
        tokens = [1, 2, 3]
        assert truncate_tokens(tokens, 5, side="left") == [1, 2, 3]

    def test_unknown_strategy(self):
        with pytest.raises(ValueError) as execinfo:
            truncate_tokens([1, 2, 3], 2, side="unknown")  # type: ignore
        assert "Unknown truncation side" in str(execinfo.value)


class TestMaybeTruncate:
    """Tests for maybe_truncate with different truncation strategies."""

    # Case 1: Everything fits
    def test_case1_no_truncation(self):
        tokens = [1, 2, 3, 4, 5]
        result_tokens, result_gen = maybe_truncate(
            tokens, max_gen_toks=5, max_model_len=10
        )
        assert result_tokens == [1, 2, 3, 4, 5]
        assert result_gen == 5

    def test_case1_no_truncation_with_adjust(self):
        tokens = [1, 2, 3, 4, 5]
        result_tokens, result_gen = maybe_truncate(
            tokens, max_gen_toks=5, max_model_len=10, shrink_gen_toks=True
        )
        assert result_tokens == [1, 2, 3, 4, 5]
        assert result_gen == 5

    # Case 2: shrink_gen_toks=False — truncate prompt to max_len - max_gen_toks, keep max_gen_toks
    def test_case2_truncate_prompt_no_adjust(self):
        tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        result_tokens, result_gen = maybe_truncate(
            tokens, max_gen_toks=5, max_model_len=6, shrink_gen_toks=False
        )
        # Left-truncates prompt to max_len - max_gen_toks = 1, keeps max_gen_toks=5
        assert result_tokens == [10]
        assert result_gen == 5

    def test_case2_no_adjust_is_default(self):
        tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        result_tokens, result_gen = maybe_truncate(
            tokens, max_gen_toks=5, max_model_len=6
        )
        assert result_tokens == [10]
        assert result_gen == 5

    def test_case2_prompt_fits_but_gen_too_large_no_adjust(self):
        tokens = [1, 2, 3, 4, 5, 6, 7, 8]
        result_tokens, result_gen = maybe_truncate(
            tokens, max_gen_toks=3, max_model_len=8, shrink_gen_toks=False
        )
        # Prompt (8) + gen (3) > max_len (8), truncate prompt to 8 - 3 = 5
        assert result_tokens == [4, 5, 6, 7, 8]
        assert result_gen == 3

    # Case 3: adjust_gen_toks=True — reduce gen toks if prompt fits
    def test_case3_reduce_gen_toks(self):
        tokens = [1, 2, 3, 4, 5]
        result_tokens, result_gen = maybe_truncate(
            tokens, max_gen_toks=10, max_model_len=8, shrink_gen_toks=True
        )
        assert result_tokens == [1, 2, 3, 4, 5]
        assert result_gen == 3

    # Case 4: adjust_gen_toks=True — truncate prompt with strategy
    def test_case4_truncate_left(self):
        tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        result_tokens, result_gen = maybe_truncate(
            tokens,
            max_gen_toks=5,
            max_model_len=6,
            min_gen_toks=2,
            side="left",
            shrink_gen_toks=True,
        )
        assert result_tokens == [7, 8, 9, 10]
        assert result_gen == 2

    def test_case4_truncate_right(self):
        tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        result_tokens, result_gen = maybe_truncate(
            tokens,
            max_gen_toks=5,
            max_model_len=6,
            min_gen_toks=2,
            side="right",
            shrink_gen_toks=True,
        )
        assert result_tokens == [1, 2, 3, 4]
        assert result_gen == 2

    def test_case4_truncate_middle(self):
        tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        result_tokens, result_gen = maybe_truncate(
            tokens,
            max_gen_toks=5,
            max_model_len=6,
            min_gen_toks=2,
            side="middle",
            shrink_gen_toks=True,
        )
        # max_ctx_len=4: left=2, right=2 -> [1, 2] + [9, 10]
        assert result_tokens == [1, 2, 9, 10]
        assert result_gen == 2

    def test_case4_default_strategy_is_left(self):
        tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        result_tokens, result_gen = maybe_truncate(
            tokens,
            max_gen_toks=5,
            max_model_len=6,
            min_gen_toks=2,
            shrink_gen_toks=True,
        )
        assert result_tokens == [7, 8, 9, 10]
        assert result_gen == 2

    def test_min_gen_toks_zero_reduces_to_zero(self):
        # Prompt exactly fills context window, gen toks reduced to 0
        tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        result_tokens, result_gen = maybe_truncate(
            tokens,
            max_gen_toks=5,
            max_model_len=10,
            min_gen_toks=0,
            shrink_gen_toks=True,
        )
        assert result_tokens == [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        assert result_gen == 0

    def test_min_gen_toks_zero_truncates_prompt(self):
        # Prompt exceeds max_len, but min_gen_toks=0 means all space goes to prompt
        tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        result_tokens, result_gen = maybe_truncate(
            tokens,
            max_gen_toks=5,
            max_model_len=8,
            min_gen_toks=0,
            shrink_gen_toks=True,
        )
        # max_ctx_len = 8 - 0 = 8, left-truncate to 8
        assert result_tokens == [3, 4, 5, 6, 7, 8, 9, 10]
        assert result_gen == 0

    def test_raises_when_max_len_too_small(self):
        tokens = [1, 2, 3, 4, 5]
        with pytest.raises(ValueError):
            maybe_truncate(
                tokens,
                max_gen_toks=5,
                max_model_len=2,
                min_gen_toks=3,
                shrink_gen_toks=True,
            )


class TestNormalizeGenKwargs:
    """Tests for normalize_gen_kwargs utility function."""

    # --- until normalization ---

    def test_until_string_converted_to_list(self):
        result = normalize_gen_kwargs({"until": "stop"})
        assert result["until"] == ["stop"]

    def test_until_list_passed_through(self):
        result = normalize_gen_kwargs({"until": ["stop1", "stop2"]})
        assert result["until"] == ["stop1", "stop2"]

    def test_until_missing_defaults_to_empty_list(self):
        result = normalize_gen_kwargs({})
        assert result["until"] == []

    # --- max token aliases ---

    def test_max_gen_toks_used_directly(self):
        result = normalize_gen_kwargs({"max_gen_toks": 100})
        assert result["max_gen_toks"] == 100

    def test_max_new_tokens_converted(self):
        result = normalize_gen_kwargs({"max_new_tokens": 150})
        assert result["max_gen_toks"] == 150

    def test_max_tokens_converted(self):
        result = normalize_gen_kwargs({"max_tokens": 200})
        assert result["max_gen_toks"] == 200

    def test_max_completion_tokens_converted(self):
        result = normalize_gen_kwargs({"max_completion_tokens": 250})
        assert result["max_gen_toks"] == 250

    def test_default_max_gen_toks_when_none_provided(self):
        result = normalize_gen_kwargs({})
        assert result["max_gen_toks"] == 256

    def test_custom_default_max_gen_toks(self):
        result = normalize_gen_kwargs({}, default_max_gen_toks=512)
        assert result["max_gen_toks"] == 512

    def test_max_token_priority_max_gen_toks_first(self):
        result = normalize_gen_kwargs(
            {
                "max_gen_toks": 100,
                "max_new_tokens": 200,
                "max_tokens": 300,
            }
        )
        assert result["max_gen_toks"] == 100

    def test_max_token_priority_max_new_tokens_second(self):
        result = normalize_gen_kwargs(
            {
                "max_new_tokens": 200,
                "max_tokens": 300,
                "max_completion_tokens": 400,
            }
        )
        assert result["max_gen_toks"] == 200

    def test_max_token_priority_max_tokens_third(self):
        result = normalize_gen_kwargs(
            {
                "max_tokens": 300,
                "max_completion_tokens": 400,
            }
        )
        assert result["max_gen_toks"] == 300

    # --- do_sample and temperature interaction ---

    def test_do_sample_none_temperature_zero_sets_do_sample_false(self):
        result = normalize_gen_kwargs({"temperature": 0.0})
        assert result["do_sample"] is False

    def test_do_sample_none_temperature_positive_sets_do_sample_true(self):
        result = normalize_gen_kwargs({"temperature": 0.7})
        assert result["do_sample"] is True

    def test_do_sample_false_sets_temperature_zero(self):
        result = normalize_gen_kwargs({"do_sample": False})
        assert result["temperature"] == 0.0

    def test_do_sample_false_temperature_positive_forces_temperature_zero(self):
        result = normalize_gen_kwargs({"do_sample": False, "temperature": 0.8})
        assert result["temperature"] == 0.0

    def test_do_sample_true_temperature_positive_preserved(self):
        result = normalize_gen_kwargs({"do_sample": True, "temperature": 0.9})
        assert result["do_sample"] is True
        assert result["temperature"] == 0.9

    def test_do_sample_true_temperature_zero_preserved(self):
        result = normalize_gen_kwargs({"do_sample": True, "temperature": 0.0})
        assert result["do_sample"] is True
        assert result["temperature"] == 0.0

    # --- other behaviors ---

    def test_extra_kwargs_passed_through(self):
        result = normalize_gen_kwargs(
            {
                "top_p": 0.95,
                "top_k": 50,
                "repetition_penalty": 1.1,
            }
        )
        assert result["top_p"] == 0.95  # type: ignore
        assert result["top_k"] == 50  # type: ignore
        assert result["repetition_penalty"] == 1.1  # type: ignore

    def test_original_dict_not_mutated(self):
        original = {"until": "stop", "max_gen_toks": 100, "temperature": 0.5}
        original_copy = original.copy()
        normalize_gen_kwargs(original)
        assert original == original_copy


def _render_fn(header, *, drop_system=False):
    """Build a render_fn that emits ``header`` before the system content.

    Mimics a chat template: the system content lands right after ``header``.
    If ``drop_system`` the system message is folded away (marker disappears).
    """

    def fn(messages):
        sys = next((m for m in messages if m["role"] == "system"), None)
        if sys is None or drop_system:
            return "<|bos|><|eot|>user\nHi<|eot|>"
        return header + sys["content"] + "<|eot|>user\nHi<|eot|>"

    return fn


# Structural special-token sets for the various template families.
_LLAMA = ["<|bos|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot|>"]
_CHATML = ["<|im_start|>", "<|im_end|>", "<|eot|>"]
_COMMANDR = ["<|bos|>", "<|SYSTEM_TOKEN|>", "<|END_OF_TURN_TOKEN|>", "<|eot|>"]


class TestCheckSystemBoilerplate:
    """The probe must pass clean templates and raise on injected text, across
    special-token and plain-text families (system prompt must be authoritative).
    """

    @pytest.mark.parametrize(
        "header,special_tokens",
        [
            # multi-token strip + literal role-word removal (Llama)
            ("<|bos|><|start_header_id|>system<|end_header_id|>\n\n", _LLAMA),
            # role word lives *inside* a special token, so no literal label
            # remains after the token strip (Command-R)
            ("<|bos|><|SYSTEM_TOKEN|>", _COMMANDR),
            # plain-text family (no special tokens, role-word removal fires)
            ("### System:\n", []),
        ],
    )
    def test_clean_templates_pass(self, header, special_tokens):
        # should not raise
        check_system_boilerplate(_render_fn(header), special_tokens=special_tokens)

    @pytest.mark.parametrize(
        "header,special_tokens",
        [
            # Llama 3.x date boilerplate
            (
                (
                    "<|bos|><|start_header_id|>system<|end_header_id|>\n\n"
                    "Cutting Knowledge Date: December 2023\n"
                    "Today Date: 26 Jul 2024\n\n"
                ),
                _LLAMA,
            ),
            # plain-text preamble
            ("### System:\nYou are a helpful assistant.\n", []),
            # injection where the role word lives inside a special token
            ("<|bos|><|SYSTEM_TOKEN|>Hard-coded preamble\n", _COMMANDR),
            # injection placed *before* the role declaration
            (
                "<|bos|>Sneaky preamble.<|start_header_id|>system<|end_header_id|>\n\n",
                _LLAMA,
            ),
        ],
    )
    def test_injected_templates_raise(self, header, special_tokens):
        with pytest.raises(RuntimeError, match="not authoritative"):
            check_system_boilerplate(_render_fn(header), special_tokens=special_tokens)

    def test_fail_open_when_render_errors(self):
        def boom(messages):
            raise ValueError("no system role")

        # must not propagate — can't assess, so silently passes
        check_system_boilerplate(boom, special_tokens=[])

    def test_fail_open_when_marker_dropped(self):
        # template folds the system message away → marker absent → can't assess
        check_system_boilerplate(
            _render_fn("<|im_start|>system\n", drop_system=True),
            special_tokens=_CHATML,
        )

    def test_purely_numeric_injection_passes(self):
        # documented limitation: only alphabetic chars are treated as injection
        check_system_boilerplate(
            _render_fn("<|im_start|>system\n2024-12-01\n"), special_tokens=_CHATML
        )

    def test_error_message_contains_injected_text(self):
        with pytest.raises(RuntimeError) as exc:
            check_system_boilerplate(
                _render_fn("<|im_start|>system\nLeaked preamble\n"),
                special_tokens=_CHATML,
            )
        assert "Leaked preamble" in str(exc.value)

    def test_special_tokens_stripped_longest_first(self):
        # When a shorter token is a prefix of a longer one, stripping
        # shortest-first would leave the longer token's tail ("X|>") as
        # alphabetic debris and false-raise. Longest-first removes the whole
        # token cleanly. This pins the `sorted(..., reverse=True)` ordering.
        header = "<|HDRX|>system\n"
        check_system_boilerplate(
            _render_fn(header), special_tokens=["<|HDR", "<|HDRX|>"]
        )


class TestGetTemplateSpecialTokens:
    def test_union_of_special_and_added(self):
        class Tok:
            all_special_tokens = ("<s>", "</s>")

            def get_added_vocab(self):
                return {"<|start_header_id|>": 1, "</s>": 2}

        assert get_template_special_tokens(Tok()) == {
            "<s>",
            "</s>",
            "<|start_header_id|>",
        }

    def test_missing_get_added_vocab_is_tolerated(self):
        class Tok:
            all_special_tokens = ("<s>",)

        assert get_template_special_tokens(Tok()) == {"<s>"}

    def test_get_added_vocab_error_is_tolerated(self):
        class Tok:
            all_special_tokens = ("<s>",)

            def get_added_vocab(self):
                raise RuntimeError("unsupported tokenizer")

        assert get_template_special_tokens(Tok()) == {"<s>"}


class TestStripSystemBoilerplate:
    LLAMA_TEMPLATE = (
        '{{- bos_token }}{{- "<|start_header_id|>system<|end_header_id|>\\n\\n" }}'
        "{%- if not date_string is defined %}\n"
        '    {%- set date_string = "26 Jul 2024" %}\n'
        "{%- endif %}\n"
        '{{- "Cutting Knowledge Date: December 2023\\n" }}'
        '{{- "Today Date: " + date_string + "\\n\\n" }}'
        "{{- system_message }}"
    )

    def test_strips_llama_boilerplate(self):
        cleaned = strip_system_boilerplate_from_template(self.LLAMA_TEMPLATE)
        assert cleaned is not None
        assert "Cutting Knowledge Date" not in cleaned
        assert "Today Date" not in cleaned
        assert "date_string is defined" not in cleaned
        # legitimate parts survive
        assert "system_message" in cleaned
        assert "<|start_header_id|>system<|end_header_id|>" in cleaned

    # Llama 3.2+ nests if/else/endif inside the date_string block; the
    # nesting-depth scanner must find the *outer* endif (a naive non-greedy
    # regex would stop at the inner one and leave a dangling tag).
    NESTED_TEMPLATE = (
        '{{- "<|start_header_id|>system<|end_header_id|>\\n\\n" }}'
        "{%- if not date_string is defined %}\n"
        "    {%- if tools is defined %}\n"
        '        {%- set date_string = "26 Jul 2024" %}\n'
        "    {%- else %}\n"
        '        {%- set date_string = "26 Jul 2024" %}\n'
        "    {%- endif %}\n"
        "{%- endif %}\n"
        '{{- "Cutting Knowledge Date: December 2023\\n" }}'
        '{{- "Today Date: " + date_string + "\\n\\n" }}'
        "{{- system_message }}"
    )

    def test_strips_nested_date_block(self):
        cleaned = strip_system_boilerplate_from_template(self.NESTED_TEMPLATE)
        assert cleaned is not None
        # the whole outer block (including the nested if) is removed
        assert "date_string is defined" not in cleaned
        assert "tools is defined" not in cleaned
        assert "Cutting Knowledge" not in cleaned
        assert "system_message" in cleaned
        # no dangling Jinja tag left behind
        assert cleaned.count("{%- if") == cleaned.count("{%- endif")

    def test_clean_template_returns_none(self):
        clean = '{{- "<|im_start|>system\\n" + system_message }}'
        assert strip_system_boilerplate_from_template(clean) is None

    def test_none_input_returns_none(self):
        assert strip_system_boilerplate_from_template(None) is None


SIMPLE_TPL = "{% set inner_token = '<think>' %}{% set outer_token = '</think>' %}"
SPECIAL_TPL = (
    "{% set inner_token = '<|inner_prefix|>' %}"
    "{% set outer_token = '<|inner_suffix|>' %}"
)
PLAIN_TPL = "hello {{ messages }}"

# Bound to names (not passed as string literals) so the *_token kwargs don't trip
# ruff's flake8-bandit S106 hardcoded-password false positive.
OPEN_T = "<think>"
CLOSE_T = "</think>"


class TestDetectThinkTokens:
    def test_detect_start_and_end(self):
        assert detect_think_start_token(SIMPLE_TPL) == "<think>"
        assert detect_think_end_token(SIMPLE_TPL) == "</think>"

    def test_detect_special_token_forms(self):
        assert detect_think_start_token(SPECIAL_TPL) == "<|inner_prefix|>"
        assert detect_think_end_token(SPECIAL_TPL) == "<|inner_suffix|>"

    def test_last_assignment_wins(self):
        tpl = "{% set inner_token = '<a>' %}{% set inner_token = '<b>' %}"
        assert detect_think_start_token(tpl) == "<b>"

    def test_none_when_absent_or_empty(self):
        assert detect_think_start_token(PLAIN_TPL) is None
        assert detect_think_end_token(PLAIN_TPL) is None
        assert detect_think_start_token(None) is None

    def test_template_declares_reasoning(self):
        assert template_declares_reasoning(SIMPLE_TPL) is True
        assert template_declares_reasoning("{% set outer_token = '</t>' %}") is True
        assert template_declares_reasoning(PLAIN_TPL) is False
        assert template_declares_reasoning(None) is False

    def test_word_boundary_avoids_false_positive(self):
        # identifiers merely ending in inner_token/outer_token must not match
        assert template_declares_reasoning("{% set winner_token = x %}") is False
        assert template_declares_reasoning("{% set router_token = y %}") is False
        assert detect_think_start_token("{% set winner_token = '<w>' %}") is None
        assert detect_think_end_token("{% set router_token = '<r>' %}") is None


class TestComputeThinkingFormatInfo:
    def test_prefill_normal(self):
        # prefill template: the open is injected by the generation prompt (open_prefilled),
        # the model emits only the close.
        info = compute_thinking_format_info(
            "reasoning</think>answer",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            open_prefilled=True,
        )
        assert info == {
            "thinking_format_has_open": 1,
            "thinking_format_has_close": 1,
            "thinking_format_correct": 1,
        }

    def test_non_prefill_open_generated_by_model(self):
        info = compute_thinking_format_info(
            "<think>reasoning</think>answer",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            open_prefilled=False,
        )
        assert info["thinking_format_has_open"] == 1
        assert info["thinking_format_has_close"] == 1
        assert info["thinking_format_correct"] == 1

    def test_prefill_missing_close(self):
        info = compute_thinking_format_info(
            "reasoning with no close",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            open_prefilled=True,
        )
        assert info["thinking_format_has_open"] == 1
        assert info["thinking_format_has_close"] == 0
        assert info["thinking_format_correct"] == 0

    def test_non_prefill_open_no_close(self):
        info = compute_thinking_format_info(
            "<think>still reasoning",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            open_prefilled=False,
        )
        assert info["thinking_format_has_open"] == 1
        assert info["thinking_format_has_close"] == 0
        assert info["thinking_format_correct"] == 0

    def test_non_prefill_bare_close_not_correct(self):
        # Multi-turn correctness: a non-prefill turn that emits ONLY a close (open not
        # this turn) must read has_open=0, correct=0 — the history is never consulted,
        # so a prior turn's leaked open cannot inflate the signal.
        info = compute_thinking_format_info(
            "here is the answer</think>done",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            open_prefilled=False,
        )
        assert info["thinking_format_has_open"] == 0
        assert info["thinking_format_has_close"] == 1
        assert info["thinking_format_correct"] == 0

    def test_reversed_order_not_correct(self):
        # close before open in the generation -> malformed
        info = compute_thinking_format_info(
            "</think>stuff<think>",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            open_prefilled=False,
        )
        assert info["thinking_format_correct"] == 0

    def test_reopen_after_close_with_prefilled_open_not_correct(self):
        # prefilled open, model closes then re-opens -> malformed.
        info = compute_thinking_format_info(
            "reasoning</think>answer<think>oops",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            open_prefilled=True,
        )
        assert info["thinking_format_has_open"] == 1
        assert info["thinking_format_has_close"] == 1
        assert info["thinking_format_correct"] == 0

    def test_multiple_closes_reopen_detected_from_first_close(self):
        # close, reopen, close again -> the reopen between the two closes must still
        # be caught (probe from the FIRST close, not the last).
        info = compute_thinking_format_info(
            "<think>a</think>b<think>c</think>d",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            open_prefilled=False,
        )
        assert info["thinking_format_has_close"] == 1
        assert info["thinking_format_correct"] == 0

    def test_multiple_closes_without_reopen_is_correct(self):
        # one open, a stray extra close, no second open -> still well-formed.
        info = compute_thinking_format_info(
            "<think>a</think>b</think>c",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            open_prefilled=False,
        )
        assert info["thinking_format_correct"] == 1

    def test_close_only_model_correct_equals_has_close(self):
        # No open token known (close-only model): correct reduces to has_close, and
        # has_open is not emitted.
        closed = compute_thinking_format_info(
            "reasoning</think>answer", think_end_token=CLOSE_T
        )
        assert closed == {
            "thinking_format_has_close": 1,
            "thinking_format_correct": 1,
        }
        not_closed = compute_thinking_format_info(
            "reasoning, never closed", think_end_token=CLOSE_T
        )
        assert not_closed == {
            "thinking_format_has_close": 0,
            "thinking_format_correct": 0,
        }

    def test_no_tokens_known_returns_empty(self):
        assert compute_thinking_format_info("hi") == {}

    def test_never_raises_on_bad_input(self):
        # non-str generation should be swallowed, returning {}
        assert compute_thinking_format_info(None) == {}


class TestComputeGenerationLengthInfo:
    def test_response_length_basic(self):
        info = compute_generation_length_info(
            "one two three", token_ids=[1, 2, 3], input_tokens=10
        )
        assert info["response_length_words"] == 3
        assert info["response_length_chars"] == len("one two three")
        assert info["response_length_tokens"] == 3
        assert info["input_tokens"] == 10
        assert info["total_tokens"] == 13
        assert "output_tokens" not in info
        assert "thinking_length_chars" not in info

    def test_no_close_omits_thinking_span(self):
        info = compute_generation_length_info("no close here", think_end_token=CLOSE_T)
        assert "thinking_length_chars" not in info

    def test_thinking_span_uses_last_close(self):
        # the strip keeps text after the LAST close, so the thinking span must too.
        raw = "<think>a</think>b</think>c"
        info = compute_generation_length_info(raw, think_end_token=CLOSE_T)
        expected = "<think>a</think>b</think>"  # up to and including the last close
        assert info["thinking_length_chars"] == len(expected)
        assert info["response_length_chars"] == len(raw)
        assert info["thinking_length_chars"] <= info["response_length_chars"]

    def test_thinking_span_measured_without_open_token(self):
        # multi-turn: a turn may CLOSE a block whose open was prefilled/earlier. The
        # helper sees only THIS turn's text and measures start..last-close regardless
        # of whether an open token is present (length is close-driven, open-agnostic).
        gen = "continued reasoning</think>final answer"
        info = compute_generation_length_info(gen, think_end_token=CLOSE_T)
        expected_think = "continued reasoning</think>"
        assert info["thinking_length_chars"] == len(expected_think)
        assert info["thinking_length_chars"] <= info["response_length_chars"]

    def test_open_without_close_omits_thinking_span(self):
        # A turn with no close has no boundary, so no thinking_length is recorded
        # (and it is simply absent from the aggregate, not zero-filled).
        gen = "<think>still reasoning, no close"
        info = compute_generation_length_info(gen, think_end_token=CLOSE_T)
        assert "thinking_length_chars" not in info
        assert info["response_length_chars"] == len(gen)

    def test_thinking_text_is_the_reasoning_up_to_the_last_close(self):
        raw = "<think>a</think>b</think>c"
        info = compute_generation_length_info(
            raw, think_end_token=CLOSE_T, include_thinking_text=True
        )
        assert info["thinking_text"] == "<think>a</think>b</think>"

    def test_thinking_text_kept_when_the_format_check_says_malformed(self):
        # measure_thinking=False (e.g. the open was prefilled by the template and is not
        # in the text): the lengths stay off, the text is still there to read.
        info = compute_generation_length_info(
            "reasoning</think>answer",
            think_end_token=CLOSE_T,
            measure_thinking=False,
            include_thinking_text=True,
        )
        assert info["thinking_text"] == "reasoning</think>"
        assert "thinking_length_chars" not in info

    def test_thinking_text_is_opt_in(self):
        info = compute_generation_length_info("r</think>a", think_end_token=CLOSE_T)
        assert "thinking_text" not in info

    def test_no_close_has_no_thinking_text(self):
        for raw in ("<think>no close", "plain answer"):
            info = compute_generation_length_info(
                raw, think_end_token=CLOSE_T, include_thinking_text=True
            )
            assert "thinking_text" not in info

    def test_measure_thinking_false_suppresses_span(self):
        # The backend passes measure_thinking only for well-formed responses; when
        # False, the thinking span is not recorded even though a close is present.
        info = compute_generation_length_info(
            "r</think>a", think_end_token=CLOSE_T, measure_thinking=False
        )
        assert "thinking_length_chars" not in info
        assert info["response_length_chars"] == len("r</think>a")


class TestDetectOpenPrefilled:
    def test_prefill_template_detected(self):
        render = lambda h, add_generation_prompt=True: "<|user|>x<|assistant|><think>"
        assert detect_open_prefilled(render, OPEN_T) is True

    def test_non_prefill_template_not_detected(self):
        render = lambda h, add_generation_prompt=True: "<|user|>x<|assistant|>"
        assert detect_open_prefilled(render, OPEN_T) is False

    def test_no_open_token_is_false(self):
        render = lambda h, add_generation_prompt=True: "<think>"
        assert detect_open_prefilled(render, None) is False

    def test_render_failure_is_false(self):
        def render(h, add_generation_prompt=True):
            raise RuntimeError("boom")

        assert detect_open_prefilled(render, OPEN_T) is False


class TestBuildLengthInfo:
    """Shared string-close builder (vllm/sglang/hf): format-first, so the thinking
    span is recorded only for well-formed responses.
    """

    def test_well_formed_records_thinking(self):
        info = build_length_info(
            "<think>reason</think>ans",
            token_ids=[1, 2, 3],
            input_tokens=7,
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            open_prefilled=False,
            track_thinking_metrics=True,
        )
        assert info["thinking_format_correct"] == 1
        assert info["response_length_tokens"] == 3
        assert info["input_tokens"] == 7
        assert info["total_tokens"] == 10
        assert "output_tokens" not in info
        assert "thinking_length_chars" in info
        assert info["thinking_length_chars"] <= info["response_length_chars"]

    def test_unconditional_thinking_length_tokens_across_cases(self):
        class _Tok:
            def encode(self, text, add_special_tokens=False):
                return text.split()

        tok = _Tok()
        # Malformed (missing open) but closed: all units (words/chars/tokens) measured.
        malformed = build_length_info(
            "step one </think> ans",
            token_ids=[1, 2, 3, 4],
            input_tokens=5,
            finish_reason="stop",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            tokenizer=tok,
            open_prefilled=False,
            track_thinking_metrics=True,
        )
        assert malformed["thinking_format_correct"] == 0
        assert malformed["thinking_length_chars"] == len("step one </think>")
        assert malformed["thinking_length_words"] == 3
        assert malformed["thinking_length_tokens"] == 3  # ["step", "one", "</think>"]
        assert malformed["response_length_tokens"] == 4
        assert malformed["total_tokens"] == 9

        # Truncated mid-thought: counts full response across all units.
        truncated = build_length_info(
            "<think>still thinking",
            token_ids=[1, 2, 3, 4, 5],
            input_tokens=10,
            finish_reason="length",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            tokenizer=tok,
            open_prefilled=False,
            track_thinking_metrics=True,
        )
        assert truncated["thinking_format_correct"] == 0
        assert truncated["thinking_length_chars"] == len("<think>still thinking")
        assert truncated["thinking_length_words"] == 2
        assert truncated["thinking_length_tokens"] == 5
        assert truncated["response_length_tokens"] == 5
        assert truncated["total_tokens"] == 15

        # Non-thinking response (stopped cleanly without opening): 0 across all units.
        no_think = build_length_info(
            "direct answer",
            token_ids=[1, 2],
            input_tokens=6,
            finish_reason="stop",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            tokenizer=tok,
            open_prefilled=False,
            track_thinking_metrics=True,
        )
        assert no_think["thinking_format_correct"] == 0
        assert no_think["thinking_length_chars"] == 0
        assert no_think["thinking_length_words"] == 0
        assert no_think["thinking_length_tokens"] == 0

        # Without tokenizer: tokens omitted (no selection bias), words/chars still measured.
        no_tok = build_length_info(
            "<think>still thinking",
            token_ids=[1, 2, 3],
            finish_reason="length",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            tokenizer=None,
            open_prefilled=False,
            track_thinking_metrics=True,
        )
        assert "thinking_length_tokens" not in no_tok
        assert no_tok["thinking_length_chars"] == len("<think>still thinking")

    def test_malformed_omits_thinking_but_keeps_response(self):
        # open but no close -> correct=0 -> no thinking_length, response still measured.
        info = build_length_info(
            "<think>reason with no close",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            open_prefilled=False,
            track_thinking_metrics=True,
        )
        assert info["thinking_format_correct"] == 0
        assert "thinking_length_chars" not in info
        assert info["response_length_chars"] == len("<think>reason with no close")

    def test_prefilled_open_records_thinking(self):
        # non-prefill would read has_open=0 here; open_prefilled=True makes it well-formed.
        info = build_length_info(
            "reason</think>ans",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            open_prefilled=True,
            track_thinking_metrics=True,
        )
        assert info["thinking_format_has_open"] == 1
        assert info["thinking_format_correct"] == 1
        assert "thinking_length_chars" in info

    def test_untracked_emits_only_response_length(self):
        info = build_length_info(
            "<think>reason</think>ans",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            track_thinking_metrics=False,
        )
        assert not any(k.startswith("thinking_") for k in info)
        assert info["response_length_chars"] == len("<think>reason</think>ans")

    def test_tracked_keeps_reasoning_text_and_lengths_when_malformed_closed(self):
        # no open in the text and none prefilled -> correct=0, but thinking_length_*
        # and thinking_text are still measured unconditionally up to the close.
        info = build_length_info(
            "reason</think>ans",
            think_start_token=OPEN_T,
            think_end_token=CLOSE_T,
            open_prefilled=False,
            track_thinking_metrics=True,
        )
        assert info["thinking_format_correct"] == 0
        assert info["thinking_length_chars"] == len("reason</think>")
        assert info["thinking_text"] == "reason</think>"

    def test_absent_open_degrades_to_close_only(self):
        # The close alone is enough to track: `correct` reduces to `has_close`, the
        # thinking span is still measured, and `has_open` is simply not emitted.
        info = build_length_info(
            "reason</think>ans",
            think_start_token=None,
            think_end_token=CLOSE_T,
            track_thinking_metrics=True,
        )
        assert "thinking_format_has_open" not in info
        assert info["thinking_format_has_close"] == 1
        assert info["thinking_format_correct"] == 1
        assert info["thinking_length_chars"] == len("reason</think>")

    def test_absent_close_emits_no_correct_and_no_span(self):
        # Defensive: `track_thinking_metrics` never turns on without a close (the backend
        # gates on it), but if it did, nothing may be mis-attributed — no `correct`, no
        # thinking span, and `response_length_*` still recorded.
        info = build_length_info(
            "<think>reason with no close",
            think_start_token=OPEN_T,
            think_end_token=None,
            track_thinking_metrics=True,
        )
        assert info["thinking_format_has_open"] == 1
        assert "thinking_format_has_close" not in info
        assert "thinking_format_correct" not in info
        assert not any(k.startswith("thinking_length_") for k in info)
        assert info["response_length_chars"] == len("<think>reason with no close")

    def test_both_tokens_absent_emits_only_response_length(self):
        info = build_length_info(
            "just an answer",
            think_start_token=None,
            think_end_token=None,
            track_thinking_metrics=True,
        )
        assert not any(k.startswith("thinking_") for k in info)
        assert info["response_length_chars"] == len("just an answer")


class TestResolveThinkTokens:
    """The 2nd arg is `autodetect`, NOT `enable_thinking`: template scanning is gated on
    the dedicated flag, so the reasoning mode never decides whether the strip is armed.
    """

    def test_auto_detect(self):
        assert resolve_think_tokens(SIMPLE_TPL, True, None, None) == (
            "<think>",
            "</think>",
        )

    def test_forced_args_skip_detection(self):
        # forced values win even on a plain template
        assert resolve_think_tokens(PLAIN_TPL, True, "<s>", "</s>") == ("<s>", "</s>")

    def test_no_raise_for_plain_template(self):
        assert resolve_think_tokens(PLAIN_TPL, True, None, None) == (None, None)

    def test_autodetect_off_suppresses_fail_loud(self):
        # the new escape hatch: autodetect=False never scans the template, so an
        # unparsable close cannot raise (works on every backend, incl. sglang).
        tpl = "{% set inner_token = x %}{% set outer_token = y %}"  # unparsable values
        assert resolve_think_tokens(tpl, False, None, None) == (None, None)

    def test_fail_loud_when_close_undetectable(self):
        tpl = "{% set inner_token = x %}{% set outer_token = y %}"  # declares but no quotes
        with pytest.raises(ValueError, match="close"):
            resolve_think_tokens(tpl, True, None, None)

    def test_fail_loud_message_names_the_escape_hatches(self):
        tpl = "{% set inner_token = x %}{% set outer_token = y %}"
        with pytest.raises(ValueError) as exc:
            resolve_think_tokens(tpl, True, None, None)
        msg = str(exc.value)
        assert "think_end_token=" in msg
        assert "autodetect_think_tokens=false" in msg
        # the old, now-nonexistent escape must not be advertised
        assert "enable_thinking" not in msg

    def test_missing_open_only_warns_not_raises(self):
        # close is parseable, open is not: the strip/length work, so don't abort —
        # only the (non-fatal) format open metric is dropped.
        tpl = "{% set inner_token = x %}{% set outer_token = '</think>' %}"
        assert resolve_think_tokens(tpl, True, None, None) == (None, "</think>")

    def test_open_without_close_returns_open_and_no_close(self):
        # An open alone cannot arm the strip or any thinking metric (all key off the
        # close). Resolution still surfaces the open; the caller must not crash.
        assert resolve_think_tokens(PLAIN_TPL, True, OPEN_T, None) == (OPEN_T, None)
        assert resolve_think_tokens(PLAIN_TPL, False, OPEN_T, None) == (OPEN_T, None)

    def test_forcing_suppresses_fail_loud(self):
        tpl = "{% set inner_token = x %}{% set outer_token = y %}"
        assert resolve_think_tokens(tpl, True, "<s>", "</s>") == ("<s>", "</s>")

    def test_forced_close_suppresses_fail_loud(self):
        # an explicit close (e.g. HF int decoded to a string) avoids the close raise
        tpl = "{% set inner_token = x %}{% set outer_token = y %}"
        assert resolve_think_tokens(tpl, True, None, "</think>") == (None, "</think>")

    def test_autodetect_off_skips_detection_even_when_parseable(self):
        # autodetect=False must NOT read a perfectly parseable reasoning template:
        # no close -> no strip and no thinking metrics.
        assert resolve_think_tokens(SIMPLE_TPL, False, None, None) == (None, None)

    def test_autodetect_off_still_honors_explicit_tokens(self):
        # explicit > flag: a forced close is a deliberate strip request.
        assert resolve_think_tokens(SIMPLE_TPL, False, None, "</x>") == (None, "</x>")
        assert resolve_think_tokens(SIMPLE_TPL, False, "<s>", "</s>") == ("<s>", "</s>")

    def test_thinking_mode_does_not_gate_detection(self):
        # The decoupling lock: there is no `enable_thinking` lever left in this helper.
        # Whatever the reasoning mode, autodetect=True detects and autodetect=False does not.
        assert resolve_think_tokens(SIMPLE_TPL, True, None, None) == (OPEN_T, CLOSE_T)
        assert resolve_think_tokens(SIMPLE_TPL, False, None, None) == (None, None)


class TestResolveTrackThinkingMetrics:
    """Tracking derives from the CLOSE token alone. None = derive; True/False = force.
    A missing open is fine (close-only style); a missing close disables everything.
    """

    def test_derived_from_close_token(self):
        assert resolve_track_thinking_metrics(None, CLOSE_T) is True

    def test_derived_requires_close_token(self):
        assert resolve_track_thinking_metrics(None, None) is False

    def test_derived_ignores_absence_of_thinking_flag(self):
        # Decoupling lock: `enable_thinking` is not a lever here, so a close token alone
        # is sufficient to track regardless of the model's reasoning mode.
        import inspect

        assert (
            "enable_thinking"
            not in inspect.signature(resolve_track_thinking_metrics).parameters
        )

    def test_force_off(self):
        assert resolve_track_thinking_metrics(False, CLOSE_T) is False

    def test_force_on(self):
        assert resolve_track_thinking_metrics(True, CLOSE_T) is True

    def test_force_on_without_close_token_warns_and_stays_off(self):
        # has_close / the thinking span are undefined without a close -> cannot track
        assert resolve_track_thinking_metrics(True, None) is False

    def test_open_only_still_cannot_track(self):
        # An open token is irrelevant here: only the close is passed, and without it
        # tracking stays off even when forced.
        assert resolve_track_thinking_metrics(None, None) is False
        assert resolve_track_thinking_metrics(True, None) is False

    def test_returns_plain_bool(self):
        # promoted flags must stay ints/bools, never a truthy string
        assert resolve_track_thinking_metrics(1, CLOSE_T) is True
        assert resolve_track_thinking_metrics(0, CLOSE_T) is False

    def test_int_token_id_zero_is_a_known_close(self):
        # `0` is a valid token id; a plain truthiness test would silently disable
        # tracking for it. "Known" means not None and not the empty string.
        assert resolve_track_thinking_metrics(None, 0) is True
        assert resolve_track_thinking_metrics(False, 0) is False
        assert resolve_track_thinking_metrics(None, 42) is True
        # ...while an empty close is still "unknown"
        assert resolve_track_thinking_metrics(None, "") is False
        assert resolve_track_thinking_metrics(True, "") is False


class TestTruncateBeforeStops:
    def test_truncates_at_earliest_stop(self):
        assert truncate_before_stops("answer\n\nmore", ["\n\n"]) == "answer"

    def test_earliest_of_multiple_stops_wins(self):
        # order-independent: cut at whichever stop occurs first in the text
        assert truncate_before_stops("aXbYc", ["Y", "X"]) == "a"
        assert truncate_before_stops("aXbYc", ["X", "Y"]) == "a"

    def test_no_stop_present_is_identity(self):
        assert truncate_before_stops("clean answer", ["\n\n"]) == "clean answer"

    def test_empty_and_none_stops_are_identity(self):
        assert truncate_before_stops("text", []) == "text"
        assert truncate_before_stops("text", None) == "text"
        assert truncate_before_stops("text", "") == "text"

    def test_string_stop_accepted(self):
        assert truncate_before_stops("a<stop>b", "<stop>") == "a"

    def test_empty_term_ignored(self):
        # a '' stop term (e.g. seq2seq eos decoding to '') must not truncate to ''
        assert truncate_before_stops("hello", ["", "\n"]) == "hello"

    def test_matches_postprocess_stop_phase(self):
        # truncate_before_stops must reproduce exactly the stop-truncation half of
        # postprocess_generated_text (no thinking strip) — the boundary HF length
        # measurement relies on to match the scored text.
        text = "reasoning</think>the answer\n\noverflow"
        assert truncate_before_stops(text, ["\n\n"]) == postprocess_generated_text(
            text, ["\n\n"], None
        )


def test_postprocess_strips_the_reasoning_before_applying_the_stops():
    # a task stop inside the reasoning must not cut the answer off
    generation = (
        "<think>Analyze. Question: x\n\ny</think>\n\nThe answer is 18.\nQuestion: next"
    )
    assert (
        postprocess_generated_text(generation, ["Question:", "\n\n"], "</think>")
        == "The answer is 18.\n"
    )
    # no close: the stops apply to the whole text, as before
    assert (
        postprocess_generated_text("18\nQuestion: next", ["Question:"], "</think>")
        == "18\n"
    )


HUMANEVAL_STOPS = [
    "\nclass",
    "\nif",
    "\nprint",
    "\n```",
    "\n```\n\n",
    "<|eot_id|>",
    "</s>",
]


class TestCapStopSequences:
    def test_humaneval_fits_in_four_without_losing_text_stops(self):
        from lm_eval.models.utils import cap_stop_sequences

        assert cap_stop_sequences(list(HUMANEVAL_STOPS), 4) == [
            "\nclass",
            "\nif",
            "\nprint",
            "\n```",
        ]

    def test_untouched_when_it_fits_or_disabled(self):
        from lm_eval.models.utils import cap_stop_sequences

        assert cap_stop_sequences(list(HUMANEVAL_STOPS), 10) == HUMANEVAL_STOPS
        assert cap_stop_sequences(list(HUMANEVAL_STOPS), 0) == HUMANEVAL_STOPS
        assert cap_stop_sequences(list(HUMANEVAL_STOPS), None) == HUMANEVAL_STOPS

    def test_eos_dropped_before_text_stops(self):
        from lm_eval.models.utils import cap_stop_sequences

        got = cap_stop_sequences(["a", "b", "c", "d", "END"], 4, eos="END")
        assert got == ["a", "b", "c", "d"]

    def test_text_stops_cut_last_with_warning(self, caplog):
        from lm_eval.models.utils import cap_stop_sequences

        with caplog.at_level("WARNING"):
            got = cap_stop_sequences(["a", "b", "c", "d", "e", "f"], 4)
        assert got == ["a", "b", "c", "d"]
        assert "['e', 'f']" in caplog.text

    def test_local_completions_payload(self):
        from lm_eval.models.openai_completions import LocalCompletionsAPI

        for cap, n in ((4, 4), (0, 8)):
            api = LocalCompletionsAPI(
                base_url="http://x/v1/completions",
                model="m",
                tokenizer_backend=None,
                max_stop_sequences=cap,
            )
            payload = api._create_payload(
                "p",
                generate=True,
                gen_kwargs={"until": list(HUMANEVAL_STOPS)},
                eos="<eos>",
            )
            assert len(payload["stop"]) == n
