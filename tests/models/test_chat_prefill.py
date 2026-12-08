"""local-chat-completions: a task's gen_prefix continues after the reasoning, in a second request."""

import json
import logging
from functools import partial
from unittest.mock import patch

import dill
import pytest
import requests

from lm_eval.api.instance import Instance
from lm_eval.models.api_models import JsonChatStr, PrefixedChat
from lm_eval.models.openai_completions import LocalChatCompletion


URL = "http://localhost:1/v1/chat/completions"
THINK = {"think_start_token": "<think>", "think_end_token": "</think>"}
QUESTION = {"role": "user", "content": "Q?"}
PREFIX = {"role": "assistant", "content": "The best answer is"}


def chat(**kwargs) -> LocalChatCompletion:
    return LocalChatCompletion(
        base_url=URL, model="m", tokenizer_backend=None, **{**THINK, **kwargs}
    )


def prefixed_instance(model):
    prompt = model.apply_chat_template([QUESTION, PREFIX], add_generation_prompt=False)
    return Instance(
        request_type="generate_until",
        doc={},
        arguments=(prompt, {"until": ["."], "max_gen_toks": 100}),
        idx=0,
    )


def response(content=None, reasoning=None, finish="stop"):
    message = {"role": "assistant", "content": content}
    if reasoning is not None:
        message["reasoning"] = reasoning
    return {"choices": [{"index": 0, "message": message, "finish_reason": finish}]}


def run(model, *replies):
    """generate_until against a server that gives ``replies`` in turn: the answers
    and the payloads sent."""
    replies = iter(replies)
    sent = []

    def model_call(messages, generate=True, gen_kwargs=None, **_):
        payload = model._create_payload(
            model.create_message(messages), generate=True, gen_kwargs=dict(gen_kwargs)
        )
        sent.append(payload)
        return next(replies)

    with (
        patch.object(model, "model_call", side_effect=model_call),
        patch.object(model, "_replays_inline", return_value=False),
    ):
        return model.generate_until([prefixed_instance(model)]), sent


def test_the_request_is_still_the_whole_conversation_to_anything_else():
    prompt = chat().apply_chat_template([QUESTION, PREFIX], add_generation_prompt=False)
    assert isinstance(prompt, PrefixedChat)
    assert isinstance(prompt, JsonChatStr)
    assert json.loads(prompt.prompt) == [QUESTION, PREFIX]
    assert json.loads(prompt.head.prompt) == [QUESTION]


@pytest.mark.parametrize(
    "continuation",
    [
        # what vLLM's parser returns for text after a close it never saw
        response(reasoning=" B."),
        response(content=" B."),
    ],
)
def test_the_prefix_follows_the_reasoning_in_a_second_request(continuation):
    model = chat()
    result, sent = run(model, response("Whatever.", reasoning="it is B"), continuation)
    first, second = sent
    assert first["messages"] == [QUESTION]
    assert "continue_final_message" not in first
    assert second["messages"] == [QUESTION, {**PREFIX, "reasoning": "it is B"}]
    assert second["continue_final_message"] is True
    assert second["add_generation_prompt"] is False
    assert second["max_tokens"] == model.after_think_max_gen_toks
    # the prefix is not part of the generation; the reasoning is stripped for scoring
    assert [answer.strip() for answer in result] == ["B"]


def test_a_reply_without_reasoning_gets_the_prefix_up_front():
    result, sent = run(chat(), response("Whatever."), response(content=" B."))
    assert sent[1]["messages"] == [QUESTION, PREFIX]
    assert [answer.strip() for answer in result] == ["B"]


def test_reasoning_cut_off_by_the_budget_is_kept_without_a_second_request():
    result, sent = run(chat(), response(reasoning="it is", finish="length"))
    assert len(sent) == 1
    assert result[0].startswith("<think>it is")


def test_the_continuation_keeps_the_reasoning_in_the_logged_generation():
    model = chat()
    with patch.object(model, "_after_reasoning", side_effect=lambda text, _: text):
        result, _ = run(
            model, response("Whatever.", reasoning="it is B"), response(content=" B.")
        )
    assert result == ["<think>it is B</think> B."]


@pytest.mark.parametrize(
    "kwargs", [{"after_think_prefix": False}, {"think_end_token": None}]
)
def test_the_prefix_stays_up_front_when_it_cannot_follow_a_reasoning(kwargs):
    prompt = chat(**kwargs).apply_chat_template(
        [QUESTION, PREFIX], add_generation_prompt=False
    )
    assert type(prompt) is JsonChatStr


def test_a_conversation_without_a_prefix_is_a_plain_request():
    prompt = chat().apply_chat_template([QUESTION])
    assert type(prompt) is JsonChatStr


def test_the_request_survives_the_request_cache():
    prompt = prefixed_instance(chat()).args[0]
    cached = dill.loads(dill.dumps(prompt))  # noqa: S301
    assert cached == prompt
    assert cached.head == prompt.head
    assert cached.after_think("<think>hm</think>") == prompt.after_think(
        "<think>hm</think>"
    )


def render(messages, drops_reasoning=False, continue_final=True):
    """What a server renders: a Qwen3-style template."""
    text = ""
    for message in messages:
        if message["role"] == "assistant":
            reasoning = "" if drops_reasoning else message.get("reasoning", "")
            text += f"<assistant><think>\n{reasoning}\n</think>\n\n{message['content']}"
        else:
            text += f"<{message['role']}>{message['content']}"
    return text + ("" if continue_final else "<assistant>")


def render_text_only(messages, continue_final=True, cut_reasoning=False):
    """A template that writes a message's text and nothing of its ``reasoning``
    (as Apertus 1.5's); with ``cut_reasoning`` it also drops the reasoning in the
    text (as DeepSeek-R1's)."""
    text = ""
    for message in messages:
        content = message["content"]
        if cut_reasoning and message["role"] == "assistant":
            content = content.split("</think>")[-1]
        text += f"<{message['role']}>{content}"
    return text + ("" if continue_final else "<assistant>")


def test_a_template_that_trims_the_prefix_is_accepted():
    """GLM's template renders the reasoning and strips the message's content."""
    model = chat()
    prompt = model.apply_chat_template(
        [QUESTION, {"role": "assistant", "content": "Step by step.\n"}],
        add_generation_prompt=False,
    )

    def post(payload, url=None):
        if url.endswith("/tokenize"):
            trimmed = [
                {**m, "content": m["content"].strip()} for m in payload["messages"]
            ]
            return {"tokens": render(trimmed)}
        return {"prompt": payload["tokens"]}

    with patch.object(model, "_post", side_effect=post):
        assert model._replays_inline(prompt) is False


def render_own_tokens(messages, continue_final=True, drops_reasoning=False):
    """A server whose format closes the reasoning in tokens of its own (as the
    Apertus 2 plugin): the client's think tokens appear nowhere in it."""
    text = ""
    for message in messages:
        if message["role"] == "assistant":
            reasoning = "" if drops_reasoning else message.get("reasoning", "")
            text += f"<|out|>think<|hdr|>{reasoning}<|/out|>"
            text += f"<|out|>reply<|hdr|>{message['content']}"
        else:
            text += f"<{message['role']}>{message['content']}"
    return text


@pytest.mark.parametrize(
    "replay_reasoning, drops_reasoning, accepted",
    [(True, False, True), (True, True, False), (False, False, False)],
)
def test_a_server_that_closes_the_reasoning_in_its_own_tokens(
    replay_reasoning, drops_reasoning, accepted
):
    model = chat(replay_reasoning=replay_reasoning)
    prompt = prefixed_instance(model).args[0]
    template = partial(render_own_tokens, drops_reasoning=drops_reasoning)
    patched, _ = server(model, template)
    with patched:
        if accepted:
            assert model._replays_inline(prompt) is False
        else:
            with pytest.raises(RuntimeError, match="neither"):
                model._replays_inline(prompt)


def server(model, template=render, fail=None):
    """Patch the model's POSTs to a /tokenize and /detokenize with ``template``."""
    calls = []

    def post(payload, url=None):
        calls.append(url)
        if fail:
            raise fail
        if url.endswith("/tokenize"):
            continue_final = payload["continue_final_message"]
            assert payload["add_generation_prompt"] is not continue_final
            return {
                "tokens": template(payload["messages"], continue_final=continue_final)
            }
        return {"prompt": payload["tokens"]}

    return patch.object(model, "_post", side_effect=post), calls


def second_pass(model):
    prompt = prefixed_instance(model).args[0]
    texts = ["<think>it is B</think>Whatever."]
    replies = iter([response(content=" B.")])
    with patch.object(model, "model_call", side_effect=lambda **_: next(replies)):
        return model._continue_after_think(texts, [prompt], [{"max_gen_toks": 100}])


def test_the_server_is_asked_once_how_it_renders_the_reasoning():
    model = chat()
    patched, calls = server(model)
    with patched:
        second_pass(model)
        second_pass(model)
    assert calls == [
        "http://localhost:1/tokenize",
        "http://localhost:1/detokenize",
    ]


def test_a_template_that_drops_the_reasoning_is_refused():
    model = chat()
    patched, _ = server(model, partial(render_text_only, cut_reasoning=True))
    with patched, pytest.raises(RuntimeError, match="neither"):
        second_pass(model)


def test_a_template_that_keeps_only_the_text_gets_the_reasoning_in_it():
    model = chat()
    prompt = prefixed_instance(model).args[0]
    patched, _ = server(model, render_text_only)
    sent = []

    def model_call(messages, **_):
        sent.append(model.create_message(messages))
        return response(content=" B.")

    with patched, patch.object(model, "model_call", side_effect=model_call):
        result = model._continue_after_think(
            ["<think>it is B</think>Whatever."], [prompt], [{"max_gen_toks": 100}]
        )
    assert sent == [
        [
            QUESTION,
            {**PREFIX, "content": "<think>it is B</think>The best answer is"},
        ]
    ]
    assert result == ["<think>it is B</think> B."]


def http_error(status):
    reply = requests.Response()
    reply.status_code = status
    return requests.HTTPError(str(status), response=reply)


def flaky(error, failing):
    """``render_text_only``, raising ``error`` on the renders numbered in ``failing``."""
    count = 0

    def template(messages, continue_final=True):
        nonlocal count
        count += 1
        if count in failing:
            raise error
        return render_text_only(messages, continue_final=continue_final)

    return template


# the renders: the field form, the text form, the generation prompt
@pytest.mark.parametrize("failing", [1, 2, 3])
@pytest.mark.parametrize(
    "error", [requests.ReadTimeout(), requests.ConnectionError(), http_error(503)]
)
def test_a_render_that_fails_once_is_sent_again(error, failing):
    model = chat()
    patched, _ = server(model, flaky(error, {failing}))
    with patched, patch("tenacity.nap.time.sleep"):
        assert model._replays_inline(prefixed_instance(model).args[0]) is True


@pytest.mark.parametrize("first_failing", [1, 2, 3])
def test_a_server_that_keeps_failing_decides_nothing(first_failing):
    model = chat()
    patched, _ = server(
        model, flaky(http_error(503), range(first_failing, first_failing + 100))
    )
    with (
        patched,
        patch("tenacity.nap.time.sleep"),
        pytest.raises(requests.HTTPError),
    ):
        model._replays_inline(prefixed_instance(model).args[0])
    assert model._inline_replay is None


def test_a_template_whose_cut_makes_the_server_refuse_is_refused():
    """vLLM answers 400 to a continued message the template cut (DeepSeek-R1's)."""

    def template(messages, continue_final=True):
        if continue_final and "</think>" in messages[-1]["content"]:
            raise http_error(400)
        return render_text_only(messages, continue_final=continue_final)

    model = chat()
    patched, _ = server(model, template)
    with patched, pytest.raises(RuntimeError, match="neither"):
        second_pass(model)


def test_the_text_is_not_used_without_an_open_token():
    model = chat(think_start_token=None)
    patched, _ = server(model, render_text_only)
    with patched, pytest.raises(RuntimeError, match="neither"):
        model._replays_inline(prefixed_instance(model).args[0])


class ClientTemplate:
    chat_template = "yes"

    def apply_chat_template(self, messages, continue_final_message, **_):
        return render_text_only(messages, continue_final=continue_final_message)


def test_without_tokenize_the_client_template_decides():
    model = chat()
    model.tokenizer_backend, model.tokenizer = "huggingface", ClientTemplate()
    patched, _ = server(model, fail=OSError("404"))
    with patched:
        assert model._replays_inline(prefixed_instance(model).args[0]) is True


def test_a_server_that_cannot_render_is_not_checked(caplog):
    model = chat()
    patched, _ = server(model, fail=OSError("404"))
    with patched, caplog.at_level(logging.WARNING):
        assert second_pass(model) == ["<think>it is B</think> B."]
    assert "not checked" in caplog.text


def test_concurrent_requests_continue_each_reasoning_after_its_own_prefix():
    model = chat(num_concurrent=2)
    questions = ["Q1?", "Q2?"]
    instances = [
        Instance(
            request_type="generate_until",
            doc={},
            arguments=(
                model.apply_chat_template(
                    [{"role": "user", "content": q}, PREFIX],
                    add_generation_prompt=False,
                ),
                {"until": ["."], "max_gen_toks": 100},
            ),
            idx=i,
        )
        for i, q in enumerate(questions)
    ]

    async def post(session, payload):
        last = payload["messages"][-1]
        asked = payload["messages"][0]["content"]
        if last["role"] == "assistant":  # the second request: its own reasoning
            assert last["reasoning"] == f"reasoning of {asked}"
            return response(reasoning=f" {asked[:2]}.")
        return response("Whatever.", reasoning=f"reasoning of {asked}")

    with (
        patch.object(model, "_apost", side_effect=post),
        patch.object(model, "_replays_inline", return_value=False),
    ):
        result = model.generate_until(instances)
    assert [answer.strip() for answer in result] == ["Q1", "Q2"]


@pytest.mark.parametrize("differing", [False, True])
@pytest.mark.parametrize("num_concurrent", [1, 8])
def test_each_second_request_keeps_its_own_generation_settings(
    num_concurrent, differing
):
    """The requests go out in chunks: each second request still takes its seed and
    temperature, and its answer its stop, from its own request."""
    model = chat(num_concurrent=num_concurrent)
    questions = ["Q0", "Q1 long", "Q2 much longer"]
    instances = [
        Instance(
            request_type="generate_until",
            doc={},
            arguments=(
                model.apply_chat_template(
                    [{"role": "user", "content": q}, PREFIX],
                    add_generation_prompt=False,
                ),
                {
                    "until": [f"END{i}" if differing else "END"],
                    "temperature": 0.5 + (i / 10 if differing else 0),
                    "max_gen_toks": 100,
                },
            ),
            idx=i,
        )
        for i, q in enumerate(questions)
    ]
    firsts, seconds = {}, {}

    def reply(payload):
        asked = payload["messages"][0]["content"]
        settings = payload["seed"], payload["temperature"]
        if payload["messages"][-1]["role"] == "assistant":
            seconds[asked] = settings
            i = questions.index(asked)
            end = f"END{i}" if differing else "END"
            return response(content=f" {asked}{end} more")
        firsts[asked] = settings
        return response("Whatever.", reasoning="thought")

    async def areply(session, payload):
        return reply(payload)

    with (
        patch.object(model, "_post", side_effect=reply),
        patch.object(model, "_apost", side_effect=areply),
        patch.object(model, "_replays_inline", return_value=False),
    ):
        result = model.generate_until(instances)

    assert len({seed for seed, _ in firsts.values()}) == 3
    assert seconds == firsts
    assert [answer.strip() for answer in result] == questions


@pytest.mark.parametrize("num_concurrent", [1, 8])
def test_a_seed_of_none_stays_none_after_the_reasoning(num_concurrent):
    model = chat(num_concurrent=num_concurrent)
    instance = Instance(
        request_type="generate_until",
        doc={},
        arguments=(
            prefixed_instance(model).args[0],
            {"until": [], "temperature": 0.7, "seed": None},
        ),
        idx=0,
    )
    seeds = []

    def reply(payload):
        seeds.append(payload["seed"])
        if payload["messages"][-1]["role"] == "assistant":
            return response(content=" B.")
        return response("Whatever.", reasoning="thought")

    async def areply(session, payload):
        return reply(payload)

    with (
        patch.object(model, "_post", side_effect=reply),
        patch.object(model, "_apost", side_effect=areply),
        patch.object(model, "_replays_inline", return_value=False),
    ):
        model.generate_until([instance])

    assert seeds == [None, None]


class ContentTemplate:
    """A client tokenizer whose template reads ``reasoning_content`` (as Qwen3's),
    one token per word."""

    chat_template = "yes"
    eos_token = bos_token = None
    all_special_tokens = ()

    def apply_chat_template(self, messages, **_):
        return " ".join(
            f"{m.get('reasoning_content', '')} {m['content']}" for m in messages
        )

    def encode(self, text, add_special_tokens=False):
        return text.split()


def test_replayed_reasoning_counts_towards_the_context():
    model = chat()
    model.tokenizer_backend, model.tokenizer = "huggingface", ContentTemplate()
    messages = [QUESTION, {**PREFIX, "reasoning": "word " * 100}]
    assert model._prompt_token_count(messages) > 100


def test_a_second_request_too_long_to_send_is_flagged():
    model = chat(skip_overlong_prompts=True, clamp_gen_toks=True, max_length=300)
    model.tokenizer_backend, model.tokenizer = "huggingface", ContentTemplate()
    instance = prefixed_instance(model)
    sent = []

    def post(payload, url=None):
        sent.append(payload)
        return response("Whatever.", reasoning="word " * 400)

    with (
        patch.object(model, "_post", side_effect=post),
        patch.object(model, "_replays_inline", return_value=False),
    ):
        result = model.generate_until([instance])
    assert len(sent) == 1  # the second request was not sent
    assert result == [""]
    assert instance.length_info[0]["generation_prompt_too_long"] == 1


def test_the_server_is_not_checked_when_nothing_was_reasoned():
    model = chat()
    prompt = prefixed_instance(model).args[0]
    with (
        patch.object(model, "_replays_inline") as check,
        patch.object(model, "model_call", return_value=response(content=" B.")),
    ):
        model._continue_after_think(["Whatever."], [prompt], [{"max_gen_toks": 100}])
    check.assert_not_called()


def test_reasoning_in_the_continuation_is_not_part_of_the_answer():
    result, _ = run(chat(), response("Whatever."), response(" B.", reasoning="maybe A"))
    assert [answer.strip() for answer in result] == ["B"]
