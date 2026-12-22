"""apertus2-completions: client-side Apertus 2 rendering and parsing.

A synthetic tokenizer (controls at IDs 0-5, BOS 8) keeps the tests offline and
proves that no control ID is hard-coded; set APERTUS2_TOKENIZER to the real
Apertus_2_instruct directory to run the real-artifact checks too.
"""

import json
import os
import sys
from dataclasses import replace
from unittest.mock import patch

import pytest


if sys.version_info < (3, 12):
    pytest.skip("apertus-common needs Python >= 3.12", allow_module_level=True)
lib = pytest.importorskip("apertus_common")

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from lm_eval.api.instance import Instance
from lm_eval.api.task import ConfigurableTask
from lm_eval.evaluator import evaluate
from lm_eval.models.apertus2 import _REQUEST as REQUEST, Apertus2Completions
from lm_eval.models.api_models import JsonChatStr, rollout_seed
from lm_eval.models.openai_completions import TOOL_CALLS_MARKER


PREFIX = "The best answer is"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
]
CALL_HISTORY = [
    {"role": "user", "content": "Weather in Bern?"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": "apertus_0",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city":"Bern"}'},
            }
        ],
    },
    {"role": "tool", "tool_call_id": "apertus_0", "content": "sunny"},
]
QUESTION = [{"role": "user", "content": "Q?"}]
PREFILLED = [*QUESTION, {"role": "assistant", "content": PREFIX}]


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    path = tmp_path_factory.mktemp("apertus2_tokenizer")
    controls = ["<|in|>", "<|/in|>", "<|out|>", "<|/out|>", "<|hdr|>", "<|wait|>"]
    specials = [*controls, "<|pad|>", "<|other|>", "<s>"]
    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {token: index for index, token in enumerate([*specials, *alphabet])}
    tokenizer = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
        add_prefix_space=False, use_regex=False
    )
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(
        [AddedToken(token, normalized=False, special=True) for token in specials]
    )
    roles = {
        "input_start_token": "<|in|>",
        "input_end_token": "<|/in|>",
        "output_start_token": "<|out|>",
        "output_end_token": "<|/out|>",
        "header_end_token": "<|hdr|>",
        "wait_token": "<|wait|>",
    }
    PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        extra_special_tokens=roles,
        pad_token="<|pad|>",  # noqa: S106
        bos_token="<s>",  # noqa: S106
        clean_up_tokenization_spaces=False,
    ).save_pretrained(path)
    return str(path)


@pytest.fixture(params=["synthetic", "real"])
def artifact(request, synthetic):
    if request.param == "synthetic":
        return synthetic
    real = os.environ.get("APERTUS2_TOKENIZER")
    if not real:
        pytest.skip("set APERTUS2_TOKENIZER for real-artifact checks")
    return real


def make(artifact, **kwargs):
    kwargs.setdefault("tokenizer", artifact)
    return Apertus2Completions(
        base_url="http://test/v1/completions", model="m", **kwargs
    )


def chat_request(messages, task="task", doc=0, episode=0, **gen_kwargs):
    # Like the evaluator: a multi-turn episode's requests carry it as repeat index.
    return Instance(
        request_type="generate_until",
        doc={},
        arguments=(JsonChatStr(json.dumps(messages)), {"until": [], **gen_kwargs}),
        idx=0,
        metadata=(task, doc, 1),
        episode=episode,
        repeat_index=episode,
    )


def seed(repeat, doc=0, base=1234):
    """The seed of a `chat_request` request's attempt."""
    return rollout_seed(base, repeat, ("task", doc, 0))


def attempts(request, count):
    """A single-turn document's repeats: copies sharing the context object."""
    return [
        replace(request, repeat_index=index, length_info=[]) for index in range(count)
    ]


def native(enc, *items):
    return enc.encode_items(list(items))


def completion(enc, ids, *, stop=None, length=False, with_ids=True, prompt_ids=None):
    """A vLLM completion: the stop token is in token_ids, not in text."""
    choice = {
        "index": 0,
        "text": enc.decode_text(list(ids)),
        "finish_reason": "length" if length else "stop",
        "stop_reason": stop,
    }
    if with_ids:
        choice["token_ids"] = list(ids) + ([stop] if stop is not None else [])
    if prompt_ids is not None:
        choice["prompt_token_ids"] = prompt_ids
    return {"choices": [choice]}


def answer(enc, *items, **kwargs):
    """A finished turn ending at the wait token."""
    return completion(enc, native(enc, *items), stop=enc.controls.wait, **kwargs)


def phase_one(enc, think="B fits.", with_ids=True):
    """After-think phase one, stopped at the think's close."""
    ids = native(enc, lib.Think(payload=think))[:-1]
    return completion(enc, ids, stop=enc.controls.output_end, with_ids=with_ids)


def server_len(artifact, prompt):
    server = PreTrainedTokenizerFast.from_pretrained(artifact)
    return len(server(prompt, add_special_tokens=False).input_ids)


def run(model, instances, responses):
    """Generate with a fake server answering each POST from ``responses`` (a
    response, an exception to raise, or a function of the payload)."""
    sent = []
    replies = iter(responses)

    def post(payload):
        sent.append(payload)
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply(payload) if callable(reply) else reply

    async def apost(session, payload):
        return post(payload)

    with (
        patch.object(model, "_post", side_effect=post),
        patch.object(model, "_apost", side_effect=apost),
    ):
        result = model.generate_until(instances)
    return result, sent


# Setup


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"tokenizer": None}, "needs tokenizer"),
        ({"tokenizer_backend": "huggingface"}, "tokenizer_backend"),
        ({"think_end_token": "</think>"}, "think_start_token"),
        ({"prefill": "drop"}, "prefill"),
        ({"chat_template_args": {"enable_thinking": False}}, "cannot be disabled"),
        ({"chat_template_args": {"foo": 1}}, "unsupported chat_template_args"),
        ({"reasoning_effort": "extreme"}, "extreme"),
        ({"answer_frame": "think"}, "answer_frame"),
    ],
)
def test_setup_rejects_invalid_configuration(synthetic, kwargs, match):
    with pytest.raises(ValueError, match=match):
        make(synthetic, **kwargs)


# Request path


def test_prompt_matches_native_encoding(artifact):
    model = make(
        artifact,
        mask_special_tokens=True,
        reasoning_effort="low",
        chat_template_args={"reasoning_effort": "high"},
    )
    messages = [
        {"role": "system", "content": "Answer the math question."},
        {"role": "user", "content": "Question: 2+2?\nAnswer:"},
        {"role": "assistant", "content": "The answer is 4."},
        {"role": "user", "content": "Question: 3+3?\nAnswer:"},
    ]
    payload = model._create_payload(
        messages, gen_kwargs={"until": ["Question:"], "max_gen_toks": 64, "top_p": 0.9}
    )
    request = payload.pop(REQUEST)
    expected = lib.from_openai(
        messages,
        reasoning_effort="low",
        policy=lib.MappingPolicy(merge_system_messages=True),
    ).value
    enc = model.encoding
    assert payload["prompt"] == model._bos_text + lib.render_str(expected)
    assert request.prompt_ids == enc.encode_conversation(expected)
    assert payload["max_tokens"] == 64 and payload["top_p"] == 0.9
    assert payload["stop_token_ids"] == [enc.controls.wait]
    assert payload["skip_special_tokens"] is False
    assert payload["add_special_tokens"] is False
    assert payload["return_token_ids"] is True
    assert set(payload["logit_bias"]) == {
        str(i) for i in enc.generation_constraints.forbidden_token_ids
    }
    assert "until" not in payload
    assert request.until == ["Question:"]


def test_server_tokenizes_the_prompt_to_native_ids():
    real = os.environ.get("APERTUS2_TOKENIZER")
    if not real:
        pytest.skip("set APERTUS2_TOKENIZER for real-artifact checks")
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Café ☕ 東京 \n  spaced  "},
        {"role": "assistant", "content": "Fine."},
        {"role": "user", "content": "Q?"},
        {"role": "assistant", "content": PREFIX},
    ]
    for prefill in ("after_think", "empty_think"):
        payload = make(real, prefill=prefill)._create_payload(messages, gen_kwargs={})
        server = PreTrainedTokenizerFast.from_pretrained(real)
        server_ids = server(payload["prompt"], add_special_tokens=False).input_ids
        assert server_ids == payload[REQUEST].prompt_ids


@pytest.mark.parametrize("num_concurrent", [1, 2])
def test_unmappable_requests_are_skipped_per_sample(synthetic, num_concurrent):
    model = make(synthetic, num_concurrent=num_concurrent)
    bad_tool = chat_request([{"role": "tool", "tool_call_id": "x", "content": "x"}])
    bad_prefix = chat_request(
        [*QUESTION, {"role": "assistant", "content": [{"type": "image"}]}]
    )
    with (
        patch.object(model, "_post") as post,
        patch.object(model, "_apost") as apost,
    ):
        result = model.generate_until([bad_tool, bad_prefix])
    assert result == ["", ""]
    assert not post.called and not apost.called
    for instance in (bad_tool, bad_prefix):
        assert instance.length_info[0]["generation_request_failed"] == 1
        assert instance.length_info[0]["generation_parse_failed"] == 0
        assert instance.length_info[0]["apertus2_prompt"] == ""


def test_vllm_style_history_is_normalized(synthetic):
    call = {**CALL_HISTORY[1]["tool_calls"][0], "id": "apertus_3"}
    history = [
        {"role": "user", "content": "Weather?", "name": "alice"},
        {
            "role": "assistant",
            "content": "",
            "reasoning": "Need the tool.",
            "refusal": None,
            "tool_calls": [call],
        },
        {**CALL_HISTORY[2], "tool_call_id": "apertus_3"},
    ]
    payload = make(synthetic)._create_payload(
        history, gen_kwargs={"tools": json.dumps(TOOLS)}
    )
    prompt = payload["prompt"]
    assert "<|out|>think<|hdr|>Need the tool.<|/out|>" in prompt
    assert '<|out|>call{"name":"get_weather","counter":3}' in prompt
    assert '<|in|>result{"name":"get_weather","counter":3}' in prompt
    assert payload[REQUEST].info["generation_request_failed"] == 0


def test_budget_is_clamped_or_skipped(synthetic):
    model = make(synthetic, max_model_len=80)
    clamped = chat_request(QUESTION, max_gen_toks=1000)
    _, sent = run(model, [clamped], [answer(model.encoding, lib.Reply(payload="A"))])
    assert server_len(synthetic, sent[0]["prompt"]) + sent[0]["max_tokens"] == 80
    assert clamped.length_info[0]["generation_budget_clamped"] == 1
    skipped = chat_request(QUESTION)
    result, sent = run(make(synthetic, max_model_len=5), [skipped], [])
    assert result == [""] and sent == []
    assert skipped.length_info[0]["generation_prompt_too_long"] == 1


def test_configuration_errors_fail_before_requests(synthetic):
    with pytest.raises(TypeError, match="apply_chat_template"):
        make(synthetic).generate_until(
            [Instance("generate_until", {}, ("plain text", {"until": []}), 0)]
        )
    with pytest.raises(ValueError, match="prefill=reject"):
        make(synthetic, prefill="reject").generate_until([chat_request(PREFILLED)])
    literal = chat_request([{"role": "user", "content": "say <|wait|>"}])
    with pytest.raises(ValueError, match="literal_special_tokens"):
        make(synthetic, literal_special_tokens="reject").generate_until([literal])


def test_literal_special_tokens_are_counted(synthetic):
    model = make(synthetic, literal_special_tokens="reject")
    enc = model.encoding
    # Assistant turns may hold model output, so reject only counts them.
    history = [
        {"role": "user", "content": "Q?"},
        {"role": "assistant", "content": "I wrote <|wait|>"},
        {"role": "user", "content": "Again?"},
    ]
    instance = chat_request(history)
    run(model, [instance], [answer(enc, lib.Reply(payload="ok"))])
    assert instance.length_info[0]["generation_literal_special_tokens"] == 1


# Response path


def test_reply_after_thinking_with_until_and_metrics(synthetic):
    model = make(synthetic)
    enc = model.encoding
    think = "48/2 = 24. Question: unrelated"
    instance = chat_request(QUESTION, until=["Question:"])
    reply = answer(
        enc,
        lib.Think(payload=think),
        lib.Reply(payload="The answer is 72.\n\nQuestion: next"),
    )
    result, sent = run(model, [instance], [reply])
    assert result == ["The answer is 72.\n\n"]
    assert REQUEST not in sent[0]
    json.dumps(sent[0])  # the sent payload is plain JSON
    info = instance.length_info[0]
    assert info["thinking_format_correct"] == 1
    assert info["generation_truncated"] == 0
    assert info["thinking_length_chars"] == len(think)
    assert info["response_length_words"] == 5 + 6
    assert info["apertus2_output"].startswith("<|out|>think<|hdr|>48/2")
    assert len(info["apertus2_prompt"]) == 16
    assert all(info[key] == 0 for key in info if key.startswith("generation_"))


def test_prompt_mismatch_reveals_a_wrong_server_tokenizer(synthetic):
    model = make(synthetic)
    enc = model.encoding
    good, bad = chat_request(QUESTION), chat_request(QUESTION)
    ids = model._create_payload(QUESTION, gen_kwargs={})[REQUEST].prompt_ids
    responses = [
        answer(enc, lib.Reply(payload="A"), prompt_ids=ids),
        answer(enc, lib.Reply(payload="A"), prompt_ids=ids[:-1]),
    ]
    unchecked = chat_request(QUESTION)
    responses.append(answer(enc, lib.Reply(payload="A")))
    run(model, [good, bad, unchecked], responses)
    assert good.length_info[0]["generation_prompt_mismatch"] == 0
    assert bad.length_info[0]["generation_prompt_mismatch"] == 1
    assert "generation_prompt_mismatch" not in unchecked.length_info[0]


def test_output_cut_inside_thinking_scores_empty(synthetic):
    model = make(synthetic)
    enc = model.encoding
    instance = chat_request(QUESTION)
    ids = native(enc, lib.Think(payload="still thinking", open=True))
    result, _ = run(model, [instance], [completion(enc, ids, length=True)])
    assert result == [""]
    info = instance.length_info[0]
    assert info["generation_think_truncated"] == 1
    assert info["generation_truncated"] == 1
    assert info["thinking_format_has_close"] == 0


def test_output_cut_inside_reply_mid_utf8_character(artifact):
    model = make(artifact)
    enc = model.encoding
    ids = native(
        enc, lib.Think(payload="t"), lib.Reply(payload="The answer is 72", open=True)
    )
    ids += enc.encode_text(" 🚀")[:-1]
    instance = chat_request(QUESTION)
    result, _ = run(model, [instance], [completion(enc, ids, length=True)])
    assert result[0].rstrip() == "The answer is 72"
    assert instance.length_info[0]["generation_parse_failed"] == 0


def test_trailing_eos_and_bad_responses(synthetic):
    model = make(synthetic)
    enc = model.encoding
    other = enc.token_to_id("<|other|>")
    good = completion(enc, native(enc, lib.Reply(payload="A")), stop=other)
    responses = [
        good,
        {"choices": [{"index": 0, "text": "<|out|>reply<|out|>"}]},
        {"choices": [{"index": 0, "token_ids": [10**9], "finish_reason": "stop"}]},
        {"choices": [{"index": 0, "token_ids": [[1]], "finish_reason": "stop"}]},
        {"choices": [{"index": 0, "finish_reason": "stop"}]},
        {"object": "error"},
        None,
    ]
    instances = [chat_request(QUESTION) for _ in responses]
    result, _ = run(model, instances, responses)
    assert result == ["A", "", "", "", "", "", ""]
    failed = [i.length_info[0]["generation_parse_failed"] for i in instances]
    assert failed == [0, 1, 1, 1, 1, 1, 1]


def test_thinking_lengths_recorded_unconditionally_on_parse_failure(synthetic):
    model = make(synthetic)
    enc = model.encoding
    instance = chat_request(QUESTION)
    ids = native(enc, lib.Think(payload="t"), lib.Reply(payload="A"))
    ids += [enc.controls.output_start, enc.controls.output_start]
    result, _ = run(model, [instance], [completion(enc, ids, stop=enc.controls.wait)])
    assert result == ["A"]  # messages completed before the error are kept
    info = instance.length_info[0]
    assert info["generation_parse_failed"] == 1
    assert info["thinking_format_correct"] == 0
    assert info["thinking_length_chars"] == len("t")
    assert info["thinking_length_words"] == 1


def _split_tool_calls(text):
    content, marker, payload = (text or "").partition(TOOL_CALLS_MARKER)
    return content, json.loads(payload) if marker else []


def test_tool_calls_follow_the_marker(synthetic):
    model = make(synthetic)
    enc = model.encoding
    call = lib.Call(name="get_weather", counter=0, payload='{"city":"Bern"}')
    with_tools = chat_request(QUESTION, tools=json.dumps(TOOLS))
    without = chat_request(QUESTION)
    reply = answer(enc, lib.Think(payload="t"), call)
    result, _ = run(model, [with_tools, without], [reply, reply])
    content, calls = _split_tool_calls(result[0])
    assert content == "" and calls[0]["id"] == "apertus_0"
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Bern"}
    assert result[1] == ""
    assert without.length_info[0]["generation_unexpected_call"] == 1


def test_open_reused_and_unknown_items_are_dropped(synthetic):
    model = make(synthetic)
    enc = model.encoding
    tools = json.dumps(TOOLS)
    reused, open_call = (chat_request(CALL_HISTORY, tools=tools) for _ in range(2))
    odd = chat_request(QUESTION)
    responses = [
        answer(enc, lib.Call(name="get_weather", counter=0, payload="{}")),
        completion(
            enc,
            native(
                enc,
                lib.Reply(payload="ok"),
                lib.Call(name="get_weather", counter=1, payload='{"ci', open=True),
            ),
            length=True,
        ),
        answer(
            enc,
            lib.Claim(payload="4"),
            lib.UnknownOutput(output_type="memo", payload="x"),
            lib.Reply(payload="4"),
        ),
    ]
    result, _ = run(model, [reused, open_call, odd], responses)
    assert result == ["", "ok", "4"]
    assert reused.length_info[0]["generation_call_counter_reused"] == 1
    assert odd.length_info[0]["generation_has_claim"] == 1
    assert odd.length_info[0]["generation_unknown_output"] == 1


def test_claim_frame_is_the_answer_when_asked(synthetic):
    model = make(synthetic, answer_frame="claim")
    enc = model.encoding
    claimed, unclaimed, cut = (chat_request(QUESTION) for _ in range(3))
    responses = [
        answer(
            enc,
            lib.Think(payload="48/2 = 24."),
            lib.Claim(payload="72"),
            lib.Reply(payload="The answer is 72."),
        ),
        answer(enc, lib.Think(payload="48/2 = 24."), lib.Reply(payload="72")),
        completion(
            enc,
            native(
                enc,
                lib.Think(payload="48/2 = 24."),
                lib.Claim(payload="72"),
                lib.Reply(payload="The answer", open=True),
            ),
            length=True,
        ),
    ]
    result, _ = run(model, [claimed, unclaimed, cut], responses)
    # As the RL math reward: the claim, nothing without one or after a cut.
    assert result == ["72", "", ""]
    assert claimed.length_info[0]["generation_has_claim"] == 1
    assert unclaimed.length_info[0]["generation_has_claim"] == 0
    assert claimed.length_info[0]["response_length_words"] == 3 + 4


def test_reply_frame_is_the_default(synthetic):
    model = make(synthetic)
    enc = model.encoding
    reply = answer(
        enc,
        lib.Think(payload="t"),
        lib.Claim(payload="72"),
        lib.Reply(payload="The answer is 72."),
    )
    result, _ = run(model, [chat_request(QUESTION)], [reply])
    assert result == ["The answer is 72."]


# Prefill


@pytest.mark.parametrize("with_ids", [True, False])
def test_after_think_prefill_continues_the_reply(synthetic, with_ids):
    model = make(synthetic, return_token_ids=with_ids)
    enc = model.encoding
    instance = chat_request(PREFILLED, until=["."], max_gen_toks=200)
    first = phase_one(enc, with_ids=with_ids)
    first["usage"] = {"completion_tokens": 150}
    second = enc.encode_text(" B.") + [enc.controls.output_end]
    responses = [
        first,
        completion(enc, second, stop=enc.controls.wait, with_ids=with_ids),
    ]
    result, sent = run(model, [instance], responses)
    assert result == [" B"]
    assert sent[0]["prompt"].endswith("<|in|>user<|hdr|>Q?<|/in|>")
    assert sent[0]["stop_token_ids"] == [enc.controls.output_end, enc.controls.wait]
    assert sent[1]["stop_token_ids"] == [enc.controls.wait]
    assert sent[1]["prompt"].endswith(
        f"<|out|>think<|hdr|>B fits.<|/out|><|out|>reply<|hdr|>{PREFIX}"
    )
    assert sent[1]["seed"] != sent[0]["seed"]  # no replay of the think's noise
    if with_ids:  # phase two stays within phase one's prompt + budget
        total = server_len(synthetic, sent[0]["prompt"]) + 200
        assert server_len(synthetic, sent[1]["prompt"]) + sent[1]["max_tokens"] == total
    else:  # without token IDs, the reported usage counts phase one's tokens
        assert sent[1]["max_tokens"] == 200 - 150
    info = instance.length_info[0]
    assert info["generation_prefill_skipped"] == 0
    assert info["thinking_format_correct"] == 1
    assert info["response_length_chars"] == len("B fits.") + len(" B.")


@pytest.mark.parametrize("with_ids", [True, False])
def test_after_think_prefill_skipped_cut_or_out_of_budget(synthetic, with_ids):
    model = make(synthetic)
    enc = model.encoding
    skipped, cut, malformed = (chat_request(PREFILLED) for _ in range(3))
    used = len(phase_one(enc)["choices"][0]["token_ids"])
    exhausted = chat_request(PREFILLED, max_gen_toks=used)
    responses = [
        completion(
            enc,
            native(enc, lib.Reply(payload="D"))[:-1],
            stop=enc.controls.output_end,
            with_ids=with_ids,
        ),
        completion(
            enc,
            native(enc, lib.Think(payload="t", open=True)),
            length=True,
            with_ids=with_ids,
        ),
        phase_one(enc, with_ids=with_ids),
        {},
        phase_one(enc, with_ids=with_ids),
    ]
    result, sent = run(model, [skipped, cut, malformed, exhausted], responses)
    assert result == ["D", "", "", ""] and len(sent) == 5
    assert skipped.length_info[0]["generation_prefill_skipped"] == 1
    assert malformed.length_info[0]["generation_parse_failed"] == 1
    assert cut.length_info[0]["generation_think_truncated"] == 1
    # The budget ran out after a closed think: truncated, but not in thinking.
    info = exhausted.length_info[0]
    assert info["generation_truncated"] == 1
    assert info["generation_think_truncated"] == 0
    assert info["thinking_format_has_close"] == 1


def test_failed_phase_two_retries_the_generation(synthetic):
    model = make(synthetic, max_retries=2)
    enc = model.encoding
    second = completion(
        enc, enc.encode_text(" C") + [enc.controls.output_end], stop=enc.controls.wait
    )
    responses = [phase_one(enc), ConnectionError("lost"), phase_one(enc), second]
    with patch("tenacity.nap.time.sleep"):
        result, sent = run(model, [chat_request(PREFILLED)], responses)
    assert result == [" C"] and len(sent) == 4


def test_empty_think_prefill_keeps_code_indentation(synthetic):
    model = make(synthetic, prefill="empty_think")
    enc = model.encoding
    prompt = "def f(x):\n"
    prefix = f"Here is the completed function:\n```python\n{prompt}\n"
    instance = chat_request(
        [*QUESTION, {"role": "assistant", "content": prefix}], until=["\n```"]
    )
    ids = enc.encode_text("    return x + 1\n```\nDone.") + [enc.controls.output_end]
    result, sent = run(
        model, [instance], [completion(enc, ids, stop=enc.controls.wait)]
    )
    assert len(sent) == 1 and result == ["    return x + 1"]
    assert sent[0]["prompt"].endswith(
        f"<|/in|><|out|>think<|hdr|><|/out|><|out|>reply<|hdr|>{prefix}"
    )
    assert sent[0]["stop_token_ids"] == [enc.controls.wait]
    assert instance.length_info[0]["thinking_format_has_open"] == 0


def test_async_path_runs_both_prefill_phases(synthetic):
    model = make(synthetic, num_concurrent=2)
    enc = model.encoding
    second = completion(
        enc, enc.encode_text(" C") + [enc.controls.output_end], stop=enc.controls.wait
    )
    replies = iter([phase_one(enc), second])
    sent = []

    async def fake_post(session, payload):
        sent.append(payload)
        return next(replies)

    with patch.object(model, "_apost", side_effect=fake_post):
        assert model.generate_until([chat_request(PREFILLED)]) == [" C"]
    assert len(sent) == 2 and all(REQUEST not in p for p in sent)


# Multi-turn reasoning replay


def test_earlier_reasoning_is_replayed(synthetic):
    model = make(synthetic)
    enc = model.encoding
    tools = json.dumps(TOOLS)
    call = lib.Call(name="get_weather", counter=0, payload='{"city":"Bern"}')
    first = [lib.Think(payload="Need <|wait|> weather."), lib.Think(payload=""), call]
    second = [lib.Think(payload="It is sunny."), lib.Reply(payload="Sunny.\n")]
    turn0 = chat_request(QUESTION, tools=tools)
    result, sent0 = run(model, [turn0], [answer(enc, *first)])
    # A tool-calling task's history: content and calls split at the marker.
    content, calls = _split_tool_calls(result[0])
    history = [
        *QUESTION,
        {"role": "assistant", "content": content, "tool_calls": calls},
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": "sunny"},
    ]
    turn1 = chat_request(history, tools=tools)
    result, sent1 = run(model, [turn1], [answer(enc, *second)])
    history += [{"role": "assistant", "content": result[0]}, *QUESTION]
    turn2 = chat_request(history, tools=tools)
    _, sent2 = run(model, [turn2], [answer(enc, lib.Reply(payload="Bye."))])
    # Each prompt continues the previous one exactly, thinks included.
    for before, items, after in ((sent0, first, sent1), (sent1, second, sent2)):
        output = enc.decode_text(native(enc, *items) + [enc.controls.wait])
        assert after[0]["prompt"].startswith(before[0]["prompt"] + output)
    infos = [turn.length_info[0] for turn in (turn0, turn1, turn2)]
    assert "generation_reasoning_replayed" not in infos[0]
    assert [info["generation_reasoning_replayed"] for info in infos[1:]] == [2, 3]
    assert all(info["generation_reasoning_unmatched"] == 0 for info in infos[1:])
    # Replayed thinks count towards literal special-token text like the content.
    assert all(info["generation_literal_special_tokens"] == 1 for info in infos[1:])


@pytest.mark.parametrize("with_ids", [True, False])
@pytest.mark.parametrize("completed", [None, "", "Finished reasoning."])
def test_cut_think_is_not_replayed(synthetic, with_ids, completed):
    model = make(synthetic)
    enc = model.encoding
    items = [] if completed is None else [lib.Think(payload=completed)]
    cut = native(enc, *items, lib.Think(payload="unfinished", open=True))
    system = {"role": "system", "content": "Be brief."}
    first = chat_request([system, *QUESTION])
    result, _ = run(
        model, [first], [completion(enc, cut, length=True, with_ids=with_ids)]
    )
    assert result == [""]
    info = first.length_info[0]
    assert info["generation_think_truncated"] == 1
    assert info["generation_truncated"] == 1
    assert info["generation_parse_failed"] == info["generation_map_failed"] == 0
    assert info["response_length_chars"] == len(completed or "") + len("unfinished")
    assert info["apertus2_output"].endswith("unfinished")
    # Tasks may rebuild their system message between turns.
    other_system = {**system, "content": "Be very brief."}
    history = [other_system, *QUESTION, {"role": "assistant", "content": ""}, *QUESTION]
    second = chat_request(history)
    _, sent = run(model, [second], [answer(enc, lib.Reply(payload="A"))])
    assert "unfinished" not in sent[0]["prompt"]
    assert second.length_info[0]["generation_reasoning_replayed"] == int(
        completed is not None
    )
    assert second.length_info[0]["generation_reasoning_unmatched"] == 0
    if completed is not None:
        assert f"<|out|>think<|hdr|>{completed}<|/out|><|wait|>" in sent[0]["prompt"]


@pytest.mark.parametrize("with_ids", [True, False])
def test_partial_reply_keeps_completed_thinking_for_replay(synthetic, with_ids):
    model = make(synthetic)
    enc = model.encoding
    first = chat_request(QUESTION)
    ids = native(
        enc, lib.Think(payload="finished"), lib.Reply(payload="partial", open=True)
    )
    result, _ = run(
        model, [first], [completion(enc, ids, length=True, with_ids=with_ids)]
    )
    assert result == ["partial"]
    assert first.length_info[0]["generation_truncated"] == 1
    assert first.length_info[0]["generation_think_truncated"] == 0
    second = chat_request(
        [*QUESTION, {"role": "assistant", "content": result[0]}, *QUESTION]
    )
    _, sent = run(model, [second], [answer(enc, lib.Reply(payload="A"))])
    assert (
        "<|out|>think<|hdr|>finished<|/out|><|out|>reply<|hdr|>partial<|/out|>"
        in sent[0]["prompt"]
    )
    assert second.length_info[0]["generation_reasoning_replayed"] == 1


@pytest.mark.parametrize("with_ids", [True, False])
@pytest.mark.parametrize("include_close", [True, False])
def test_confirmed_output_close_is_replayed(synthetic, with_ids, include_close):
    model = make(synthetic)
    enc = model.encoding
    ids = native(enc, lib.Think(payload="finished"))
    if not include_close:
        ids = ids[:-1]
    response = completion(enc, ids, with_ids=with_ids)
    response["choices"][0]["stop_reason"] = enc.controls.output_end
    first = chat_request(QUESTION)
    result, _ = run(model, [first], [response])
    assert result == [""]
    info = first.length_info[0]
    assert info["generation_think_truncated"] == info["generation_parse_failed"] == 0
    assert info["thinking_format_has_close"] == 1
    assert info["apertus2_output"] == enc.decode_text(ids)
    second = chat_request([*QUESTION, {"role": "assistant", "content": ""}, *QUESTION])
    _, sent = run(model, [second], [answer(enc, lib.Reply(payload="A"))])
    assert "<|out|>think<|hdr|>finished<|/out|><|wait|>" in sent[0]["prompt"]


@pytest.mark.parametrize("with_ids", [True, False])
@pytest.mark.parametrize(
    "reason, stop",
    [("length", "output_end"), ("stop", "wait"), ("stop", None), (None, "output_end")],
)
def test_unconfirmed_close_does_not_start_prefill_continuation(
    synthetic, with_ids, reason, stop
):
    model = make(synthetic)
    enc = model.encoding
    response = completion(
        enc, native(enc, lib.Think(payload="unfinished", open=True)), with_ids=with_ids
    )
    response["choices"][0].update(
        finish_reason=reason, stop_reason=getattr(enc.controls, stop) if stop else None
    )
    first = chat_request(PREFILLED)
    result, sent = run(model, [first], [response])
    assert result == [""] and len(sent) == 1
    assert first.length_info[0]["generation_think_truncated"] == 1


@pytest.mark.parametrize("with_ids", [True, False])
@pytest.mark.parametrize("completed_first", [False, True])
def test_confirmed_close_does_not_repair_malformed_header(
    synthetic, with_ids, completed_first
):
    model = make(synthetic)
    enc = model.encoding
    ids = [enc.controls.output_start, *enc.encode_text("think")]
    if completed_first:
        ids = native(enc, lib.Think(payload="finished")) + ids
    response = completion(enc, ids, stop=enc.controls.output_end, with_ids=with_ids)
    first = chat_request(PREFILLED)
    result, sent = run(model, [first], [response])
    assert result == [""] and len(sent) == 1
    assert first.length_info[0]["generation_parse_failed"] == 1


def test_confirmed_close_rejects_incomplete_utf8(synthetic):
    model = make(synthetic)
    enc = model.encoding
    ids = native(enc, lib.Think(payload="", open=True)) + enc.encode_text("🚀")[:-1]
    response = completion(enc, ids)
    response["choices"][0]["stop_reason"] = enc.controls.output_end
    first = chat_request(PREFILLED)
    result, sent = run(model, [first], [response])
    assert result == [""] and len(sent) == 1
    assert first.length_info[0]["generation_parse_failed"] == 1


@pytest.mark.parametrize("stored, replayed", [(" A\n", True), ("B", False)])
def test_answer_matches_up_to_whitespace(synthetic, stored, replayed):
    model = make(synthetic)
    enc = model.encoding
    run(
        model,
        [chat_request(QUESTION)],
        [answer(enc, lib.Think(payload="t"), lib.Reply(payload="A"))],
    )
    turn1 = chat_request(
        [*QUESTION, {"role": "assistant", "content": stored}, *QUESTION]
    )
    _, sent = run(model, [turn1], [answer(enc, lib.Reply(payload="C"))])
    assert ("think<|hdr|>t<|/out|>" in sent[0]["prompt"]) is replayed
    info = turn1.length_info[0]
    assert info["generation_reasoning_replayed"] == int(replayed)
    assert info["generation_reasoning_unmatched"] == int(not replayed)


def test_replay_can_be_disabled(synthetic):
    model = make(synthetic, replay_reasoning=False)
    enc = model.encoding
    run(
        model,
        [chat_request(QUESTION)],
        [answer(enc, lib.Think(payload="t"), lib.Reply(payload="A"))],
    )
    turn1 = chat_request([*QUESTION, {"role": "assistant", "content": "A"}, *QUESTION])
    _, sent = run(model, [turn1], [answer(enc, lib.Reply(payload="C"))])
    assert "think<|hdr|>t<|/out|>" not in sent[0]["prompt"]
    assert "generation_reasoning_replayed" not in turn1.length_info[0]


@pytest.mark.parametrize("num_concurrent", [1, 2])
def test_reasoning_memory_is_scoped(synthetic, num_concurrent):
    # Conversations with the same history and answer keep their own thinks, e.g.
    # docs that share their first turn with other docs.
    model = make(synthetic, num_concurrent=num_concurrent)
    enc = model.encoding
    names = {
        ("base", 0): "get_weather",
        ("base", 1): "get_time",
        ("miss_func", 0): "get_date",
    }
    prompts = []

    def tool(name):
        return {**TOOLS[0], "function": {**TOOLS[0]["function"], "name": name}}

    def server(payload):
        prompts.append(payload["prompt"])
        think = next(name for name in names.values() if name in payload["prompt"])
        return answer(enc, lib.Think(payload=think), lib.Reply(payload="A"))

    async def server_async(session, payload):
        return server(payload)

    def turn(messages):
        prompts.clear()
        requests = [
            chat_request(messages, task, doc, tools=json.dumps([tool(name)]))
            for (task, doc), name in names.items()
        ]
        with (
            patch.object(model, "_post", side_effect=server),
            patch.object(model, "_apost", side_effect=server_async),
        ):
            model.generate_until(requests)
        return list(prompts)

    turn(QUESTION)
    follow = turn([*QUESTION, {"role": "assistant", "content": "A"}, *QUESTION])
    assert len(follow) == 3
    for prompt in follow:
        think = next(name for name in names.values() if name in prompt)
        assert f"<|out|>think<|hdr|>{think}<|/out|><|out|>reply<|hdr|>A" in prompt


@pytest.mark.parametrize("num_concurrent", [1, 2])
@pytest.mark.parametrize("temperature", [0, 0.8])
def test_repeats_sample_with_their_own_seed(synthetic, num_concurrent, temperature):
    # A seeded server returns one sample for all of a document's repeats (pass@k,
    # maj@k) unless each has its own seed, and documents sharing a seed lean the
    # same way: single-turn repeats share one context object, multi-turn episodes
    # have one each, and a retry keeps its seed.
    model = make(synthetic, num_concurrent=num_concurrent)
    seeds, failed = [], []

    def server(payload):
        if payload["seed"] == seed(1) and not failed:
            failed.append(payload["seed"])
            raise ConnectionError("transient")
        seeds.append(payload["seed"])
        return answer(model.encoding, lib.Reply(payload="A"))

    async def server_async(session, payload):
        return server(payload)

    repeated = chat_request(QUESTION, temperature=temperature)
    episodes = [
        chat_request(QUESTION, doc=1, episode=k, temperature=temperature)
        for k in range(2)
    ]
    with (
        patch.object(model, "_post", side_effect=server),
        patch.object(model, "_apost", side_effect=server_async),
    ):
        model.generate_until(
            attempts(repeated, 3) + episodes + [chat_request(QUESTION, doc=2)]
        )
    assert failed
    expected = [seed(0), seed(1), seed(2), seed(0, 1), seed(1, 1), seed(0, 2)]
    assert sorted(seeds) == sorted(expected)
    assert len(set(seeds)) == 6


@pytest.mark.parametrize("shared", [False, True])
def test_episodes_keep_their_own_reasoning(synthetic, shared):
    # Multi-turn repeats of a document sample their own thinks; equal answers
    # must not let one episode's think replace another's, even when a task sends
    # one context object from every episode.
    model = make(synthetic)

    def server(payload):
        think = lib.Think(payload=f"think {payload['seed']}")
        return answer(model.encoding, think, lib.Reply(payload="A"))

    def turn(messages):
        requests = [chat_request(messages, episode=k) for k in range(2)]
        if shared:
            requests[1].arguments = requests[0].arguments
        _, sent = run(model, requests, [server] * 2)
        return sent

    first = turn(QUESTION)
    assert sorted(payload["seed"] for payload in first) == sorted([seed(0), seed(1)])
    follow = turn([*QUESTION, {"role": "assistant", "content": "A"}, *QUESTION])
    for payload in follow:
        assert f"think<|hdr|>think {payload['seed']}<|/out|>" in payload["prompt"]


@pytest.mark.parametrize("num_concurrent", [1, 2])
@pytest.mark.parametrize("temperature", [0, 0.8])
def test_task_seed_is_the_base_and_none_is_unseeded(
    synthetic, num_concurrent, temperature
):
    model = make(synthetic, num_concurrent=num_concurrent)
    enc = model.encoding
    seeded = chat_request(QUESTION, seed=7, temperature=temperature)
    _, sent = run(model, attempts(seeded, 2), [answer(enc, lib.Reply(payload="A"))] * 2)
    assert sorted(p["seed"] for p in sent) == sorted([seed(0, base=7), seed(1, base=7)])
    reply = enc.encode_text(" B.") + [enc.controls.output_end]
    unseeded = chat_request(PREFILLED, until=["."], seed=None, temperature=temperature)
    responses = [phase_one(enc), completion(enc, reply, stop=enc.controls.wait)]
    result, sent = run(model, [unseeded], responses)
    assert result == [" B"]  # the after_think continuation ran
    assert [payload["seed"] for payload in sent] == [None, None]


def test_documents_and_replies_get_their_own_seeds(synthetic):
    # Documents of one repeat must not share a seed, and neither may the replies
    # sampled after their thinks.
    model = make(synthetic)
    enc = model.encoding

    def server(payload):
        if enc.controls.output_end in payload["stop_token_ids"]:
            return phase_one(enc)
        reply = enc.encode_text(" B.") + [enc.controls.output_end]
        return completion(enc, reply, stop=enc.controls.wait)

    requests = [
        chat_request(PREFILLED, doc=doc, until=["."], temperature=0.8)
        for doc in range(3)
    ]
    result, sent = run(model, requests, [server] * 6)
    assert result == [" B"] * 3
    thinks = [p["seed"] for p in sent if enc.controls.output_end in p["stop_token_ids"]]
    replies = [p["seed"] for p in sent if p["seed"] not in thinks]
    assert sorted(thinks) == sorted(seed(0, doc) for doc in range(3))
    assert len(set(replies)) == 3


# End to end with in-memory tasks


class _Docs(list):
    @property
    def features(self):
        return {key: None for key in self[0]}


class _PrefillTask(ConfigurableTask):
    """arc_challenge_chat-like: system description, few-shot, answer prefill."""

    def download(self, *args, **kwargs):
        docs = [
            {"question": "2+2? A. 4 B. 5", "answer": "A"},
            {"question": "3+3? A. 5 B. 6", "answer": "B"},
            {"question": "1+1? A. 2 B. 3", "answer": "A"},
        ]
        self.dataset = {"train": _Docs(docs[:1]), "test": _Docs(docs[1:])}

    def process_results(self, doc, results):
        return {"acc": int(results[0].strip() == doc["answer"])}


def _prefill_task():
    return _PrefillTask(
        config={
            "task": "toy_prefill",
            "output_type": "generate_until",
            "training_split": "train",
            "test_split": "test",
            "fewshot_split": "train",
            "description": "Choose the right letter.",
            "doc_to_text": "{{question}}",
            "doc_to_target": "{{answer}}",
            "gen_prefix": PREFIX,
            "num_fewshot": 1,
            "generation_kwargs": {"until": ["."], "max_gen_toks": 300},
            "metadata": {"version": 1},
        }
    )


def test_evaluate_prefill_task_end_to_end(synthetic):
    model = make(synthetic)
    enc = model.encoding

    def server(payload):
        if enc.controls.output_end in payload["stop_token_ids"]:
            return phase_one(enc)
        letter = "B" if "3+3?" in payload["prompt"] else "A"
        ids = enc.encode_text(f" {letter}.") + [enc.controls.output_end]
        return completion(enc, ids, stop=enc.controls.wait)

    with patch.object(model, "_post", side_effect=server) as post:
        results = evaluate(
            lm=model,
            task_dict={"toy_prefill": _prefill_task()},
            limit=2,
            bootstrap_iters=0,
            log_samples=True,
            apply_chat_template=True,
            fewshot_as_multiturn=True,
        )
    metrics = results["results"]["toy_prefill"]
    assert metrics["acc,none"] == 1.0
    assert metrics["generation_parse_failed,none"] == 0
    assert metrics["thinking_format_correct,none"] == 1
    assert post.call_count == 4
    prompt = post.call_args_list[0].args[0]["prompt"]
    assert '"behavior":"Choose the right letter."' in prompt
    assert f"<|out|>reply<|hdr|>{PREFIX} A<|/out|><|wait|>" in prompt
    sample = results["samples"]["toy_prefill"][0]
    assert sample["length_info"][0][-1]["apertus2_prefill_mode"] == "after_think"


def test_explicit_attempt_identity_survives_reordering(synthetic):
    model = make(synthetic)
    requests = [chat_request(QUESTION, seed=7, temperature=0.8) for _ in range(3)]
    for request, index in zip(requests, [2, 0, 1], strict=True):
        request.repeat_index = index
    _, sent = run(model, requests, [answer(model.encoding, lib.Reply(payload="A"))] * 3)
    assert [p["seed"] for p in sent] == [seed(i, base=7) for i in (2, 0, 1)]


def test_token_usage_single_phase_truncated_and_bad_responses(synthetic):
    model = make(synthetic)
    enc = model.encoding

    # Normal think + reply: all token usage fields populated.
    think = lib.Think(payload="step by step")
    normal = chat_request(QUESTION)
    normal_resp = answer(enc, think, lib.Reply(payload="42"))
    # Truncated mid-thought: thinking_length_{tokens,words,chars} all recorded unconditionally.
    open_think = lib.Think(payload="still thinking", open=True)
    truncated = chat_request(QUESTION)
    trunc_resp = completion(enc, native(enc, open_think), length=True)
    # Reply only (no thinking): thinking_length_{tokens,words,chars} == 0.
    no_think = chat_request(QUESTION)
    no_think_resp = answer(enc, lib.Reply(payload="direct"))
    # Error / malformed responses without token_ids or usage: no fabricated usage.
    err_req = chat_request(QUESTION)
    empty_choice_req = chat_request(QUESTION)
    bad_ids_req = chat_request(QUESTION)

    run(
        model,
        [normal, truncated, no_think, err_req, empty_choice_req, bad_ids_req],
        [
            normal_resp,
            trunc_resp,
            no_think_resp,
            {"object": "error"},
            {"choices": [{"index": 0, "finish_reason": "stop"}]},
            {"choices": [{"index": 0, "token_ids": [[1]], "finish_reason": "stop"}]},
        ],
    )

    n_info = normal.length_info[0]
    expected_think = len(enc.encode_items([think]))
    assert n_info["response_length_tokens"] == len(
        normal_resp["choices"][0]["token_ids"]
    )
    assert "output_tokens" not in n_info
    assert (
        n_info["total_tokens"]
        == n_info["input_tokens"] + n_info["response_length_tokens"]
    )
    assert n_info["thinking_length_tokens"] == expected_think
    assert "thinking_tokens" not in n_info

    t_info = truncated.length_info[0]
    assert t_info["thinking_length_tokens"] == len(enc.encode_items([open_think]))
    assert t_info["thinking_length_chars"] == len("still thinking")
    assert t_info["thinking_length_words"] == 2
    assert t_info["response_length_tokens"] == len(
        trunc_resp["choices"][0]["token_ids"]
    )

    assert no_think.length_info[0]["thinking_length_tokens"] == 0
    assert no_think.length_info[0]["thinking_length_chars"] == 0
    assert no_think.length_info[0]["thinking_length_words"] == 0

    for bad_req in (err_req, empty_choice_req, bad_ids_req):
        bad_info = bad_req.length_info[0]
        assert "response_length_tokens" not in bad_info
        assert "total_tokens" not in bad_info
        assert "thinking_length_tokens" not in bad_info


def test_token_usage_sums_after_think_phases(synthetic):
    model = make(synthetic)
    enc = model.encoding
    p1 = phase_one(enc, think="check options")
    p2_ids = enc.encode_text(" A.") + [enc.controls.output_end]
    p2 = completion(enc, p2_ids, stop=enc.controls.wait)
    req = chat_request(PREFILLED, until=["."])
    result, sent = run(model, [req], [p1, p2])
    assert result == [" A"] and len(sent) == 2
    info = req.length_info[0]
    expected_out = len(p1["choices"][0]["token_ids"]) + len(
        p2["choices"][0]["token_ids"]
    )
    assert info["response_length_tokens"] == expected_out
    assert "output_tokens" not in info
    assert info["total_tokens"] == info["input_tokens"] + expected_out
    assert info["thinking_length_tokens"] == len(
        enc.encode_items([lib.Think(payload="check options")])
    )
