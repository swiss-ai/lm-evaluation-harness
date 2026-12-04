"""local-chat-completions: what a reasoning that never closed answers, and replaying it."""

import json
from unittest.mock import patch

import pytest

from lm_eval.api.instance import Instance
from lm_eval.api.multi_turn import MultiTurnState
from lm_eval.api.task import ConfigurableTask
from lm_eval.models.openai_completions import TOOL_CALLS_MARKER, LocalChatCompletion


URL = "http://localhost:1/v1/chat/completions"
THINK = {"think_start_token": "<think>", "think_end_token": "</think>"}


def chat(**kwargs) -> LocalChatCompletion:
    return LocalChatCompletion(
        base_url=URL, model="m", tokenizer_backend=None, **THINK, **kwargs
    )


def test_unfinished_reasoning_is_kept_by_default_and_can_answer_empty():
    cut = "<think>the answer is 4"
    assert chat()._after_reasoning(cut, []) == cut
    assert chat(unfinished_reasoning="empty")._after_reasoning(cut, []) == ""
    closed = "<think>hm</think>4"
    assert chat(unfinished_reasoning="empty")._after_reasoning(closed, []) == "4"
    # an answer without any reasoning field is an answer
    assert chat(unfinished_reasoning="empty")._after_reasoning("4", []) == "4"


def test_replayed_reasoning_returns_with_its_answer_in_a_multi_turn_history():
    lm = chat(replay_reasoning=True)
    answer = lm._after_reasoning("<think>two and two</think>4", [])
    assert answer == "4"
    state = MultiTurnState(doc={}, chat_template=lm.apply_chat_template)
    task = ConfigurableTask.__new__(ConfigurableTask)
    task.should_stop = lambda *args: False
    task.next_user_turn = lambda doc, history, turn: "next"
    task.multiturn_next_request(state)
    task.multiturn_consume_response(state, answer)
    prompt, _ = task.multiturn_next_request(state)
    assert json.loads(prompt.prompt)[1] == {
        "role": "assistant",
        "content": "4",
        "reasoning": "two and two",
    }


def test_without_replay_the_history_holds_the_answer_only():
    lm = chat()
    answer = lm._after_reasoning("<think>two and two</think>4", [])
    prompt = lm.apply_chat_template([{"role": "assistant", "content": answer}])
    assert json.loads(prompt.prompt) == [{"role": "assistant", "content": "4"}]


@pytest.mark.parametrize(
    "kwargs", [{"replay_reasoning": True}, {"unfinished_reasoning": "empty"}]
)
def test_both_need_the_think_tokens(kwargs):
    with pytest.raises(ValueError, match="think_start_token"):
        LocalChatCompletion(base_url=URL, model="m", tokenizer_backend=None, **kwargs)


def test_chat_trims_stop_sequences_like_completions():
    payload = chat()._create_payload(
        [{"role": "user", "content": "q"}],
        generate=True,
        gen_kwargs={"until": ["a", "bb", "c", "d", "xa"]},
    )
    assert payload["stop"] == ["a", "bb", "c", "d"]


def test_tool_calls_without_content_add_no_text_before_the_marker():
    calls = [{"function": {"name": "f", "arguments": "{}"}}]
    text = chat()._message_text(
        {"content": None, "reasoning": "r", "tool_calls": calls}
    )
    assert text == f"<think>r</think>{TOOL_CALLS_MARKER}{json.dumps(calls)}"


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_history_reasoning_counts_towards_the_prompt(field):
    class Words:
        def encode(self, text, add_special_tokens=False):
            return text.split()

    lm = chat()
    lm.tokenizer = Words()
    message = {"role": "assistant", "content": "four", field: "two and two"}
    assert lm._chat_message_tokens(message) == 8 + 1 + 3


@pytest.mark.parametrize("special", [True, False])
def test_chat_keeps_special_tokens_when_the_markers_are_special(special):
    lm = chat()
    lm.keep_special_tokens = special  # as derived from the tokenizer
    payload = lm._create_payload(
        [{"role": "user", "content": "q"}], generate=True, gen_kwargs={}
    )
    assert payload.get("skip_special_tokens") is (False if special else None)


class WordTokenizer:
    chat_template = None
    eos_token = "</s>"  # noqa: S105

    def encode(self, text, **kwargs):
        return text.split()


@pytest.mark.parametrize("concurrent", [1, 2])
def test_a_prompt_that_fills_the_context_is_not_sent_and_flagged(concurrent):
    lm = chat(
        max_length=200,
        clamp_gen_toks=True,
        skip_overlong_prompts=True,
        unfinished_reasoning="empty",
        num_concurrent=concurrent,
    )
    lm.tokenizer, lm.tokenizer_backend = WordTokenizer(), "huggingface"
    instances = [
        Instance(
            request_type="generate_until",
            doc={},
            arguments=(
                lm.apply_chat_template([{"role": "user", "content": content}]),
                {"until": []},
            ),
            idx=0,
        )
        for content in ("short", "long " * 300)
    ]
    sent = []

    def respond(payload):
        sent.append(payload["messages"][0]["content"])
        return {"choices": [{"index": 0, "message": {"content": "4"}}]}

    async def arespond(session, payload):
        return respond(payload)

    with patch.object(lm, "_post", respond), patch.object(lm, "_apost", arespond):
        result = lm.generate_until(instances)

    assert result == ["4", ""]
    assert sent == ["short"]
    flags = [i.length_info[0]["generation_prompt_too_long"] for i in instances]
    assert flags == [0, 1]
