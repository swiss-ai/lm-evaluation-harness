"""bos_by_client: the server is told not to add special tokens, so the BOS the model gets is
exactly the one the client wrote (API models that send text prompts)."""

from unittest.mock import patch

import pytest


pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from lm_eval.api.instance import Instance
from lm_eval.models.openai_completions import LocalCompletionsAPI


WORDS = ["<s>", "<unk>", "The", "capital", "of", "France", "is", "Paris", "[T]", "hi"]


def _tokenizer(tmp_path, name, adds_bos: bool, with_template: bool):
    tok = Tokenizer(
        models.WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="<unk>")  # noqa: S106
    )
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    if adds_bos:
        tok.post_processor = processors.TemplateProcessing(
            single="<s> $A", special_tokens=[("<s>", 0)]
        )
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>",  # noqa: S106
        unk_token="<unk>",  # noqa: S106
    )
    if with_template:
        # a chat template that writes the BOS itself (Apertus, Llama, Gemma 3, Mistral)
        fast.chat_template = (
            "{{ bos_token }}[T] {% for m in messages %}{{ m['content'] }}{% endfor %}"
        )
    path = tmp_path / name
    fast.save_pretrained(path)
    return str(path)


def _model(path, tokenized_requests=False, **kwargs):
    return LocalCompletionsAPI(
        model="m",
        base_url="http://x/v1/completions",
        tokenizer_backend="huggingface",
        tokenizer=path,
        tokenized_requests=tokenized_requests,
        **kwargs,
    )


def _server_bos(path, text, add_special_tokens):
    """BOS tokens the server's tokenizer (the same files) leaves in front of the text."""
    fast = PreTrainedTokenizerFast.from_pretrained(path)
    ids = fast(text, add_special_tokens=add_special_tokens).input_ids
    n = 0
    for i in ids:
        if i != fast.bos_token_id:
            break
        n += 1
    return n


def _server_ids(path, payload):
    """The ids the model gets: token ids as sent, text as the server tokenizes it."""
    prompt = payload["prompt"]
    if isinstance(prompt, list):
        prompt = prompt[0]
    if isinstance(prompt, int):
        return payload["prompt"]
    if isinstance(prompt, list):
        return prompt
    fast = PreTrainedTokenizerFast.from_pretrained(path)
    special = payload.get("add_special_tokens", True)
    return fast(prompt, add_special_tokens=special).input_ids


def _loglik_text(model, context, continuation):
    context_enc, continuation_enc = model._encode_pair(context, continuation)
    inputs, _, _ = model.batch_loglikelihood_requests(
        [[(None, context_enc, continuation_enc)]]
    )
    return model.decode_batch(inputs)[0]


def test_payloads_tell_the_server_not_to_add_special_tokens(tmp_path):
    path = _tokenizer(tmp_path, "adds", adds_bos=True, with_template=False)
    on, off = _model(path, bos_by_client=True), _model(path)
    assert on._create_payload("p", generate=False)["add_special_tokens"] is False
    assert (
        on._create_payload("p", generate=True, gen_kwargs={})["add_special_tokens"]
        is False
    )
    assert "add_special_tokens" not in off._create_payload("p", generate=False)
    assert "add_special_tokens" not in off._create_payload(
        "p", generate=True, gen_kwargs={}
    )


def test_a_tokenizer_that_adds_bos_itself_counts_as_add_bos_token(tmp_path):
    adds = _tokenizer(tmp_path, "adds", adds_bos=True, with_template=False)
    never = _tokenizer(tmp_path, "never", adds_bos=False, with_template=False)
    assert _model(adds, bos_by_client=True).add_bos_token is True
    assert _model(never, bos_by_client=True).add_bos_token is False
    assert _model(adds).add_bos_token is False  # unchanged without the option


@pytest.mark.parametrize("adds_bos", [True, False])
def test_no_template_one_bos_reaches_the_server_when_asked_for(tmp_path, adds_bos):
    path = _tokenizer(tmp_path, "t", adds_bos=adds_bos, with_template=False)
    # --bos: forced on, also for a tokenizer that adds BOS itself: no double any more
    model = _model(path, bos_by_client=True, add_bos_token=True)
    loglik = _loglik_text(model, "The capital of France is", " Paris")
    generation = model._with_bos_text("The capital of France is")
    assert _server_bos(path, loglik, add_special_tokens=False) == 1
    assert _server_bos(path, generation, add_special_tokens=False) == 1


def test_no_template_a_tokenizer_that_never_adds_bos_gets_none_unless_asked(tmp_path):
    path = _tokenizer(tmp_path, "never", adds_bos=False, with_template=False)
    model = _model(path, bos_by_client=True)
    assert (
        _server_bos(
            path, _loglik_text(model, "The capital", " Paris"), add_special_tokens=False
        )
        == 0
    )


def test_a_tokenizer_that_adds_bos_still_delivers_one_without_the_server(tmp_path):
    # before: the server added it; now the client writes it
    path = _tokenizer(tmp_path, "adds", adds_bos=True, with_template=False)
    model = _model(path, bos_by_client=True)  # add_bos_token resolves to True
    loglik = _loglik_text(model, "The capital of France is", " Paris")
    generation = model._with_bos_text("The capital of France is")
    assert _server_bos(path, loglik, add_special_tokens=False) == 1
    assert _server_bos(path, generation, add_special_tokens=False) == 1


@pytest.mark.parametrize("adds_bos", [True, False])
def test_template_that_writes_bos_reaches_the_server_once(tmp_path, adds_bos):
    path = _tokenizer(tmp_path, "t", adds_bos=adds_bos, with_template=True)
    model = _model(path, bos_by_client=True)
    rendered = model.apply_chat_template([{"role": "user", "content": "hi"}])
    assert rendered.startswith("<s>")
    loglik = _loglik_text(model, rendered, " Paris")
    generation = model._with_bos_text(rendered)
    assert _server_bos(path, loglik, add_special_tokens=False) == 1
    assert _server_bos(path, generation, add_special_tokens=False) == 1


@pytest.mark.parametrize("add_bos_token", [False, True])
@pytest.mark.parametrize("adds_bos", [True, False])
@pytest.mark.parametrize("bos_by_client", [False, True])
@pytest.mark.parametrize("tokenized_requests", [False, True])
def test_a_chat_prompt_reaches_the_model_with_one_bos(
    tmp_path, tokenized_requests, bos_by_client, adds_bos, add_bos_token
):
    path = _tokenizer(tmp_path, "t", adds_bos=adds_bos, with_template=True)
    model = _model(
        path,
        tokenized_requests=tokenized_requests,
        bos_by_client=bos_by_client,
        add_bos_token=add_bos_token,
    )
    rendered = model.apply_chat_template([{"role": "user", "content": "hi"}])
    sent = []

    def reply(payload, url=None):
        sent.append(payload)
        choice = {"index": 0, "text": "Paris", "finish_reason": "stop"}
        # one token per word, as the server would echo them
        prompt = payload["prompt"]
        if payload.get("echo"):
            ids = prompt if tokenized_requests else _server_ids(path, payload)
            ids = ids[0] if isinstance(ids[0], list) else ids
            choice["logprobs"] = {
                "token_logprobs": [-1.0] * len(ids),
                "tokens": ["x"] * len(ids),
                "top_logprobs": [{"x": -1.0}] * len(ids),
            }
        return {"choices": [choice]}

    with patch.object(model, "_post", side_effect=reply):
        model.generate_until(
            [
                Instance(
                    request_type="generate_until",
                    doc={},
                    arguments=(rendered, {"until": [], "max_gen_toks": 10}),
                    idx=0,
                )
            ]
        )
        model.loglikelihood(
            [
                Instance(
                    request_type="loglikelihood",
                    doc={},
                    arguments=(rendered, " Paris"),
                    idx=0,
                )
            ]
        )

    assert len(sent) == 2
    bos = model.tokenizer.bos_token_id
    for payload in sent:
        ids = _server_ids(path, payload)
        assert ids.count(bos) == 1
        assert ids[0] == bos


@pytest.mark.parametrize("num_concurrent", [1, 2])
@pytest.mark.parametrize("bos_by_client", [True, False])
@pytest.mark.parametrize("adds_bos", [True, False])
def test_token_requests_before_and_after_the_reasoning_carry_one_bos(
    tmp_path, adds_bos, bos_by_client, num_concurrent
):
    path = _tokenizer(tmp_path, "t", adds_bos=adds_bos, with_template=True)
    model = _model(
        path,
        tokenized_requests=True,
        bos_by_client=bos_by_client,
        num_concurrent=num_concurrent,
        think_end_token="</think>",  # noqa: S106
    )
    prompt = model.apply_chat_template(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "is"}],
        add_generation_prompt=False,
    )
    instance = Instance(
        request_type="generate_until",
        doc={},
        arguments=(prompt, {"until": [], "max_gen_toks": 10}),
        idx=0,
    )
    sent, replies = [], iter(["Paris </think>", " Paris"])

    def reply(payload):
        # one prompt per request, as a list of token ids
        ids = payload["prompt"]
        sent.append(ids[0] if isinstance(ids[0], list) else ids)
        text = next(replies)
        return {"choices": [{"index": 0, "text": text, "finish_reason": "stop"}]}

    async def areply(session, payload):
        return reply(payload)

    with (
        patch.object(model, "_post", side_effect=reply),
        patch.object(model, "_apost", side_effect=areply),
    ):
        model.generate_until([instance])

    bos = model.tokenizer.bos_token_id
    assert len(sent) == 2
    assert [ids.count(bos) for ids in sent] == [1, 1]
    assert [ids[0] for ids in sent] == [bos, bos]


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("num_concurrent", [1, 2])
def test_token_requests_after_the_reasoning_are_clamped_to_the_context(
    tmp_path, num_concurrent, batch_size
):
    path = _tokenizer(tmp_path, "t", adds_bos=True, with_template=True)
    model = _model(
        path,
        tokenized_requests=True,
        num_concurrent=num_concurrent,
        batch_size=batch_size,
        clamp_gen_toks=True,
        max_length=2048,
        think_end_token="</think>",  # noqa: S106
    )
    prompt = model.apply_chat_template(
        [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "is"}],
        add_generation_prompt=False,
    )
    instances = [
        Instance(
            request_type="generate_until",
            doc={},
            arguments=(prompt, {"until": [], "max_gen_toks": 10}),
            idx=i,
        )
        for i in range(batch_size)  # one batch
    ]
    second = []

    def reply(payload):
        prompts = payload["prompt"]
        prompts = prompts if isinstance(prompts[0], list) else [prompts]
        first = payload["max_tokens"] == 10
        if not first:
            second.append(payload["max_tokens"])
        text = "Paris </think>" if first else " Paris"
        return {
            "choices": [
                {"index": i, "text": text, "finish_reason": "stop"}
                for i in range(len(prompts))
            ]
        }

    async def areply(session, payload):
        return reply(payload)

    with (
        patch.object(model, "_post", side_effect=reply),
        patch.object(model, "_apost", side_effect=areply),
    ):
        model.generate_until(instances)

    # after_think_max_gen_toks (4096) does not fit a context of 2048
    assert second
    assert all(0 < max_tokens < 2048 for max_tokens in second)


@pytest.mark.parametrize("add_bos_token", [False, True])
@pytest.mark.parametrize("adds_bos", [True, False])
@pytest.mark.parametrize("bos_by_client", [False, True])
@pytest.mark.parametrize("tokenized_requests", [False, True])
def test_a_rolling_window_has_one_bos_and_scores_the_document(
    tmp_path, tokenized_requests, bos_by_client, adds_bos, add_bos_token
):
    path = _tokenizer(tmp_path, "t", adds_bos=adds_bos, with_template=False)
    model = _model(
        path,
        tokenized_requests=tokenized_requests,
        bos_by_client=bos_by_client,
        add_bos_token=add_bos_token,
    )
    sent = []

    def reply(payload, url=None):
        ids = _server_ids(path, payload)
        sent.append(ids)
        # echoed as a server does: no logprob for the first token, one generated
        logprobs = [None] + [-1.0] * len(ids)
        choice = {
            "index": 0,
            "logprobs": {
                "token_logprobs": logprobs,
                "top_logprobs": [None] + [{"x": -1.0}] * len(ids),
            },
        }
        return {"choices": [choice]}

    instance = Instance(
        request_type="loglikelihood_rolling",
        doc={},
        arguments=("The capital of France",),
        idx=0,
    )
    with patch.object(model, "_post", side_effect=reply):
        scores = model.loglikelihood_rolling([instance])

    # kept as before (test_rolling_unchanged_when_the_tokenizer_adds_bos_itself):
    # here the document's own BOS follows the prefix one, and is scored
    twice = adds_bos and add_bos_token and not bos_by_client
    bos = model.tokenizer.bos_token_id
    assert [(ids.count(bos), ids[0]) for ids in sent] == [(2 if twice else 1, bos)]
    assert scores == [-5.0 if twice else -4.0]  # the four words, each once


@pytest.mark.parametrize("num_concurrent", [1, 2])
def test_a_token_request_that_fits_keeps_its_budget(tmp_path, num_concurrent):
    path = _tokenizer(tmp_path, "t", adds_bos=True, with_template=True)
    model = _model(
        path,
        tokenized_requests=True,
        num_concurrent=num_concurrent,
        clamp_gen_toks=True,
        max_length=200,
    )
    # longer than the context: left-truncated to leave room for the answer
    prompt = model.apply_chat_template([{"role": "user", "content": "hi " * 300}])
    sent = []

    def reply(payload):
        sent.append(payload)
        return {"choices": [{"index": 0, "text": "Paris", "finish_reason": "stop"}]}

    async def areply(session, payload):
        return reply(payload)

    instance = Instance(
        request_type="generate_until",
        doc={},
        arguments=(prompt, {"until": [], "max_gen_toks": 64}),
        idx=0,
    )
    with (
        patch.object(model, "_post", side_effect=reply),
        patch.object(model, "_apost", side_effect=areply),
    ):
        model.generate_until([instance])

    assert [payload["max_tokens"] for payload in sent] == [64]


def test_a_text_prompt_leaves_behind_only_the_bos_the_server_adds(tmp_path):
    # as real tokenizers decode two of them, with nothing in between; taking both
    # would send fewer tokens than were counted (a rolling window then fails)
    path = _tokenizer(tmp_path, "t", adds_bos=True, with_template=False)
    assert _model(path)._without_server_bos("<s><s>The") == "<s>The"
