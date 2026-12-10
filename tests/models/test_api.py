import asyncio
import copy
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import dill
import pytest
from tenacity import wait_none

from lm_eval.api.instance import Instance
from lm_eval.models import api_models
from lm_eval.models.api_models import create_image_prompt, rollout_seed
from lm_eval.models.openai_completions import LocalChatCompletion, LocalCompletionsAPI


TEST_AUTH_TOKEN = "secure-token"  # noqa: S105 - fixed test sentinel


@pytest.fixture
def api():
    return LocalCompletionsAPI(
        base_url="http://test-url.com", tokenizer_backend=None, model="gpt-3.5-turbo"
    )


@pytest.fixture
def api_tokenized(request):
    return LocalCompletionsAPI(
        base_url="http://test-url.com",
        model="EleutherAI/pythia-1b",
        tokenizer_backend="huggingface",
        add_bos_token=getattr(request, "param", False),
    )


@pytest.fixture
def api_batch_ssl_tokenized():
    return LocalCompletionsAPI(
        base_url="https://test-url.com",
        model="EleutherAI/pythia-1b",
        verify_certificate=False,
        num_concurrent=2,
        tokenizer_backend="huggingface",
    )


def test_loglikelihood_rolling_batches_across_documents(api):
    api.max_length = 4
    api.prefix_token_id = 0
    api.cache_hook = MagicMock()
    requests = [MagicMock(args=(text,)) for text in ("long", "empty", "short")]
    tokens = {"long": [1, 2, 3, 4], "empty": [], "short": [5, 6]}

    with (
        patch.object(api, "tok_encode", side_effect=tokens.__getitem__),
        patch.object(
            api,
            "_loglikelihood_tokens",
            return_value=[(-1.0, True), (-2.0, False), (-4.0, True)],
        ) as score,
    ):
        result = api.loglikelihood_rolling(requests, disable_tqdm=True)

    assert result == [-3.0, 0, -4.0]
    score.assert_called_once_with(
        [(None, [0], [1, 2, 3]), (None, [1, 2, 3], [4]), (None, [0], [5, 6])],
        disable_tqdm=True,
    )
    assert api.cache_hook.add_partial.call_args_list == [
        (("loglikelihood_rolling", (text,), value), {})
        for text, value in zip(("long", "empty", "short"), result, strict=True)
    ]


@pytest.mark.parametrize("texts", [[], [""]])
def test_loglikelihood_rolling_without_windows(api, texts):
    requests = [MagicMock(args=(text,)) for text in texts]
    with (
        patch.object(api, "tok_encode", return_value=[]),
        patch.object(api, "_loglikelihood_tokens") as score,
    ):
        assert api.loglikelihood_rolling(requests, disable_tqdm=True) == [0] * len(
            texts
        )
    score.assert_not_called()


def test_create_payload_generate(api):
    messages = ["Generate a story"]
    gen_kwargs = {
        "max_tokens": 100,
        "temperature": 0.7,
        "until": ["The End"],
        "do_sample": True,
        "seed": 1234,
    }
    payload = api._create_payload(messages, generate=True, gen_kwargs=gen_kwargs)

    assert payload == {
        "prompt": ["Generate a story"],
        "model": "gpt-3.5-turbo",
        "max_tokens": 100,
        "temperature": 0.7,
        "stop": ["The End"],
        "seed": 1234,
    }


def test_create_payload_loglikelihood(api):
    messages = ["The capital of France is"]
    payload = api._create_payload(messages, generate=False, gen_kwargs=None)

    assert payload == {
        "model": "gpt-3.5-turbo",
        "prompt": ["The capital of France is"],
        "max_tokens": 1,
        "logprobs": 1,
        "echo": True,
        "temperature": 0,
        "seed": 1234,
    }


@pytest.mark.parametrize(
    "input_messages, generate, gen_kwargs, expected_payload",
    [
        (
            ["Hello, how are"],
            True,
            {"max_gen_toks": 100, "temperature": 0.7, "until": ["hi"]},
            {
                "prompt": "Hello, how are",
                "model": "gpt-3.5-turbo",
                "max_tokens": 100,
                "temperature": 0.7,
                "stop": ["hi"],
                "seed": 1234,
            },
        ),
        (
            ["Hello, how are", "you"],
            True,
            {},
            {
                "prompt": "Hello, how are",
                "model": "gpt-3.5-turbo",
                "max_tokens": 256,
                "temperature": 0,
                "stop": [],
                "seed": 1234,
            },
        ),
    ],
)
def test_model_generate_call_usage(
    api, input_messages, generate, gen_kwargs, expected_payload
):
    with patch("requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.json.return_value = {"result": "success"}
        mock_post.return_value = mock_response

        # Act
        result = api.model_call(
            input_messages, generate=generate, gen_kwargs=gen_kwargs
        )

        # Assert
        mock_post.assert_called_once()
        _, kwargs = mock_post.call_args
        assert "json" in kwargs
        assert kwargs["json"] == expected_payload
        assert result == {"result": "success"}


def test_model_call_acquires_configured_rate_limiter():
    limited_api = LocalCompletionsAPI(
        base_url="http://test-url.com",
        tokenizer_backend=None,
        model="test-model",
        requests_per_minute=30,
    )
    with (
        patch.object(limited_api._rate_limiter, "acquire") as acquire,
        patch("requests.post") as mock_post,
    ):
        mock_response = MagicMock()
        mock_response.json.return_value = {"result": "success"}
        mock_post.return_value = mock_response

        limited_api.model_call(["hello"], gen_kwargs={})

    acquire.assert_called_once_with()


def test_async_model_call_acquires_configured_rate_limiter():
    limited_api = LocalCompletionsAPI(
        base_url="http://test-url.com",
        tokenizer_backend=None,
        model="test-model",
        requests_per_minute=30,
    )
    response = AsyncMock()
    response.ok = True
    response.json = AsyncMock(return_value={"choices": [{"index": 0, "text": "ok"}]})
    response.raise_for_status = lambda: None
    session = MagicMock()
    session.post.return_value = DummyAsyncContextManager(response)

    async def run():
        with patch.object(
            limited_api._rate_limiter, "acquire_async", new_callable=AsyncMock
        ) as acquire:
            result = await limited_api.amodel_call(
                session,
                asyncio.Semaphore(1),
                ["hello"],
                gen_kwargs={},
            )
        return result, acquire

    result, acquire = asyncio.run(run())

    assert result == ["ok"]
    acquire.assert_awaited_once_with()


def test_model_call_passes_configured_timeout():
    api = LocalCompletionsAPI(
        base_url="http://test-url.com",
        tokenizer_backend=None,
        model="gpt-3.5-turbo",
        timeout=17,
    )

    with patch("requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.json.return_value = {"result": "success"}
        mock_post.return_value = mock_response

        api.model_call(["Hello"], generate=True, gen_kwargs={})

        assert mock_post.call_args.kwargs["timeout"] == 17


@pytest.mark.parametrize(
    "api_tokenized", [False, True], indirect=True, ids=["off", "on"]
)
def test_local_completions_hf_bos_in_request(api_tokenized):
    tokenizer = api_tokenized.tokenizer
    prompt = "Hello"
    bare_ids = tokenizer.encode(prompt, add_special_tokens=False)
    prefixed_ids = [tokenizer.bos_token_id, *bare_ids]
    requests = [
        Instance("generate_until", {}, (tokenizer.bos_token + prompt, {}), 0),
        Instance("generate_until", {}, (prompt, {}), 1),
    ]
    with patch("requests.post") as mock_post:
        mock_post.return_value.json.return_value = {
            "choices": [{"index": 0, "text": "done"}]
        }
        api_tokenized.generate_until(requests)

    sent_prompts = [call.kwargs["json"]["prompt"] for call in mock_post.call_args_list]
    expected = prefixed_ids if api_tokenized.add_bos_token else bare_ids
    assert sent_prompts == [[prefixed_ids], [expected]]


@pytest.mark.parametrize(
    "input_messages, generate, gen_kwargs, expected_payload",
    [
        (
            [[1, 2, 3, 4, 5]],
            False,
            None,
            {
                "model": "EleutherAI/pythia-1b",
                "prompt": [[1, 2, 3, 4, 5]],
                "max_tokens": 1,
                "logprobs": 1,
                "echo": True,
                "seed": 1234,
                "temperature": 0,
            },
        ),
    ],
)
def test_model_tokenized_call_usage(
    api_tokenized, input_messages, generate, gen_kwargs, expected_payload
):
    with patch("requests.post") as mock_post:
        mock_response = MagicMock()
        mock_response.json.return_value = {"result": "success"}
        mock_post.return_value = mock_response

        # Act
        result = api_tokenized.model_call(
            input_messages, generate=generate, gen_kwargs=gen_kwargs
        )

        # Assert
        mock_post.assert_called_once()
        _, kwargs = mock_post.call_args
        assert "json" in kwargs
        assert kwargs["json"] == expected_payload
        assert result == {"result": "success"}


@pytest.mark.parametrize(
    "model_cls",
    [
        pytest.param(
            "LocalChatCompletion",
            id="local-chat-completions",
        ),
        pytest.param(
            "OpenAIChatCompletion",
            id="openai-chat-completions",
        ),
    ],
)
def test_chat_template_payload_does_not_add_top_level_type(model_cls):
    from lm_eval.models import openai_completions

    model = getattr(openai_completions, model_cls)(
        base_url="http://test-url.com",
        model="test-model",
    )
    chat = [{"role": "user", "content": "Reply with one word: hello"}]

    messages = model.create_message((model.apply_chat_template(chat),))
    payload = model._create_payload(messages, generate=True, gen_kwargs={})

    assert payload["messages"] == chat
    assert "type" not in payload["messages"][0]


@pytest.mark.parametrize("include_legacy_type", [False, True])
def test_create_image_prompt_uses_content_parts_without_top_level_type(
    include_legacy_type,
):
    class DummyImage:
        def save(self, buf, format):
            buf.write(b"image-bytes")

    chat = [{"role": "user", "content": "Describe this image"}]
    if include_legacy_type:
        chat[0]["type"] = "text"

    messages = create_image_prompt([DummyImage()], json.loads(json.dumps(chat)))

    assert "type" not in messages[-1]
    assert messages[-1]["content"][0]["type"] == "image_url"
    assert messages[-1]["content"][1] == {
        "type": "text",
        "text": "Describe this image",
    }


class DummyAsyncContextManager:
    def __init__(self, result):
        self.result = result

    async def __aenter__(self):
        return self.result

    async def __aexit__(self, exc_type, exc, tb):
        pass


@pytest.mark.parametrize(
    "expected_inputs, expected_ctxlens, expected_cache_keys",
    [
        (
            [
                [1, 2, 3, 4, 5],
                [6, 7, 8, 9, 10],
                [11, 12, 13, 14, 15],
                [16, 17, 18, 19, 20],
            ],
            [3, 3, 3, 3],
            ["cache_key1", "cache_key2", "cache_key3", "cache_key4"],
        ),
    ],
)
def test_get_batched_requests_with_no_ssl(
    api_batch_ssl_tokenized, expected_inputs, expected_ctxlens, expected_cache_keys
):
    with (
        patch(
            "lm_eval.models.api_models.TCPConnector", autospec=True
        ) as mock_connector,
        patch(
            "lm_eval.models.api_models.ClientSession", autospec=True
        ) as mock_client_session,
        patch(
            "lm_eval.models.openai_completions.LocalCompletionsAPI.parse_logprobs",
            autospec=True,
        ) as mock_parse,
    ):
        mock_session_instance = AsyncMock()
        mock_post_response = AsyncMock()
        mock_post_response.status = 200
        mock_post_response.ok = True
        mock_post_response.json = AsyncMock(return_value={"mocked": "response"})
        mock_post_response.raise_for_status = lambda: None
        mock_session_instance.post = lambda *args, **kwargs: DummyAsyncContextManager(
            mock_post_response
        )
        mock_client_session.return_value.__aenter__.return_value = mock_session_instance
        mock_parse.return_value = [(1.23, True), (4.56, False)]

        async def run():
            return await api_batch_ssl_tokenized.get_batched_requests(
                expected_inputs,
                expected_cache_keys,
                generate=False,
                ctxlens=expected_ctxlens,
            )

        result_batches = asyncio.run(run())

        mock_connector.assert_called_with(limit=2, ssl=False)
        assert result_batches


def test_local_completionsapi_remote_tokenizer_authenticated(monkeypatch):
    captured = {}

    class DummyTokenizer:
        def __init__(
            self, base_url, timeout, verify_certificate, ca_cert_path, auth_token
        ):
            captured.update(locals())

    monkeypatch.setattr("lm_eval.utils.RemoteTokenizer", DummyTokenizer)
    LocalCompletionsAPI(
        base_url="https://secure-server",
        tokenizer_backend="remote",
        verify_certificate=True,
        ca_cert_path="secure.crt",
        auth_token=TEST_AUTH_TOKEN,
    )
    assert captured["base_url"] == "https://secure-server"
    assert captured["verify_certificate"] is True
    assert captured["ca_cert_path"] == "secure.crt"
    assert captured["auth_token"] == TEST_AUTH_TOKEN


def test_local_completionsapi_remote_tokenizer_unauthenticated(monkeypatch):
    captured = {}

    class DummyTokenizer:
        def __init__(
            self, base_url, timeout, verify_certificate, ca_cert_path, auth_token
        ):
            captured.update(locals())

    monkeypatch.setattr("lm_eval.utils.RemoteTokenizer", DummyTokenizer)
    LocalCompletionsAPI(
        base_url="http://localhost:8000",
        tokenizer_backend="remote",
        verify_certificate=False,
        ca_cert_path=None,
        auth_token=None,
    )
    assert captured["base_url"] == "http://localhost:8000"
    assert captured["verify_certificate"] is False
    assert captured["ca_cert_path"] is None
    assert captured["auth_token"] is None


def test_localchatcompletion_remote_tokenizer_authenticated(monkeypatch):
    captured = {}

    class DummyTokenizer:
        def __init__(
            self, base_url, timeout, verify_certificate, ca_cert_path, auth_token
        ):
            captured.update(locals())

    monkeypatch.setattr("lm_eval.utils.RemoteTokenizer", DummyTokenizer)
    from lm_eval.models.openai_completions import LocalChatCompletion

    LocalChatCompletion(
        base_url="https://secure-server",
        tokenizer_backend="remote",
        verify_certificate=True,
        ca_cert_path="secure.crt",
        auth_token=TEST_AUTH_TOKEN,
    )
    assert captured["base_url"] == "https://secure-server"
    assert captured["verify_certificate"] is True
    assert captured["ca_cert_path"] == "secure.crt"
    assert captured["auth_token"] == TEST_AUTH_TOKEN


def test_localchatcompletion_remote_tokenizer_unauthenticated(monkeypatch):
    captured = {}

    class DummyTokenizer:
        def __init__(
            self, base_url, timeout, verify_certificate, ca_cert_path, auth_token
        ):
            captured.update(locals())

    monkeypatch.setattr("lm_eval.utils.RemoteTokenizer", DummyTokenizer)
    from lm_eval.models.openai_completions import LocalChatCompletion

    LocalChatCompletion(
        base_url="http://localhost:8000",
        tokenizer_backend="remote",
        verify_certificate=False,
        ca_cert_path=None,
        auth_token=None,
    )
    assert captured["base_url"] == "http://localhost:8000"
    assert captured["verify_certificate"] is False
    assert captured["ca_cert_path"] is None
    assert captured["auth_token"] is None


class _RecordingTokenizer:
    """Stands in for an HF tokenizer and records the template kwargs it is given."""

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, chat_history, **kwargs):
        self.calls.append(kwargs)
        effort = kwargs.get("reasoning_effort", "medium")
        return f"Reasoning: {effort}\n" + chat_history[-1]["content"]


def _completions_with_tokenizer(**kwargs):
    model = LocalCompletionsAPI(
        base_url="http://test-url.com",
        model="test-model",
        tokenizer_backend=None,
        **kwargs,
    )
    model.tokenizer_backend = "huggingface"
    model.tokenizer = _RecordingTokenizer()
    return model


def test_local_completions_renders_chat_template_args():
    model = _completions_with_tokenizer(chat_template_args={"reasoning_effort": "high"})
    chat = [{"role": "user", "content": "What is 2+2?"}]

    assert model.apply_chat_template(chat) == "Reasoning: high\nWhat is 2+2?"
    assert model.tokenizer.calls[0]["reasoning_effort"] == "high"


def test_local_completions_without_chat_template_args_is_unchanged():
    model = _completions_with_tokenizer()
    chat = [{"role": "user", "content": "What is 2+2?"}]

    assert model.apply_chat_template(chat) == "Reasoning: medium\nWhat is 2+2?"
    assert "reasoning_effort" not in model.tokenizer.calls[0]


def _chat_model(**kwargs):
    from lm_eval.models.openai_completions import LocalChatCompletion

    return LocalChatCompletion(
        base_url="http://test-url.com", model="test-model", **kwargs
    )


def _chat_payload(model, messages, **gen_kwargs):
    import json

    prompt = model.apply_chat_template(messages)
    return model._create_payload(
        json.loads(prompt.prompt), generate=True, gen_kwargs=dict(gen_kwargs)
    )


def test_chat_template_args_travel_as_chat_template_kwargs():
    model = _chat_model(chat_template_args={"reasoning_effort": "high"})

    payload = _chat_payload(model, [{"role": "user", "content": "hi"}])

    assert payload["chat_template_kwargs"] == {"reasoning_effort": "high"}


def test_chat_payload_without_template_args_has_no_chat_template_kwargs():
    payload = _chat_payload(_chat_model(), [{"role": "user", "content": "hi"}])

    assert "chat_template_kwargs" not in payload
    assert "continue_final_message" not in payload


def test_chat_payload_sends_tools_from_json_gen_kwarg():
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    import json

    payload = _chat_payload(
        _chat_model(),
        [{"role": "user", "content": "hi"}],
        tools=json.dumps(tools),
    )

    assert payload["tools"] == tools


def test_chat_payload_continues_a_closing_assistant_message():
    payload = _chat_payload(
        _chat_model(),
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Answer:"},
        ],
    )

    assert payload["continue_final_message"] is True
    assert payload["add_generation_prompt"] is False


def test_chat_parse_generations_appends_tool_calls_after_marker():
    import json

    from lm_eval.models.openai_completions import TOOL_CALLS_MARKER

    calls = [{"id": "c1", "function": {"name": "f", "arguments": "{}"}}]
    out = {
        "choices": [{"index": 0, "message": {"content": "Sure.", "tool_calls": calls}}]
    }

    (text,) = _chat_model().parse_generations(out)

    assert text == "Sure." + TOOL_CALLS_MARKER + json.dumps(calls)


def test_chat_parse_generations_puts_reasoning_between_think_markers():
    model = _chat_model(think_start_token="<think>", think_end_token="</think>")  # noqa: S106
    out = {
        "choices": [
            {"index": 0, "message": {"content": "391", "reasoning": "17*23=391"}}
        ]
    }

    assert model.parse_generations(out) == ["<think>17*23=391</think>391"]


def test_chat_parse_generations_leaves_answerless_reasoning_unclosed():
    # The server's parser puts an unclosed reasoning entirely in the reasoning field.
    model = _chat_model(think_start_token="<think>", think_end_token="</think>")  # noqa: S106
    out = {
        "choices": [{"index": 0, "message": {"content": None, "reasoning": "17*23 is"}}]
    }

    assert model.parse_generations(out) == ["<think>17*23 is"]


def test_chat_parse_generations_drops_reasoning_without_think_markers():
    out = {
        "choices": [
            {"index": 0, "message": {"content": "391", "reasoning": "17*23=391"}}
        ]
    }

    assert _chat_model().parse_generations(out) == ["391"]


def test_openai_chat_refuses_chat_template_args():
    from lm_eval.models.openai_completions import OpenAIChatCompletion

    model = OpenAIChatCompletion(
        model="gpt-x", chat_template_args={"reasoning_effort": "high"}
    )

    with pytest.raises(ValueError, match="chat_template_args"):
        model._create_payload(
            [{"role": "user", "content": "hi"}], generate=True, gen_kwargs={}
        )


def test_local_completions_passes_task_template_kwargs_to_tokenizer():
    model = _completions_with_tokenizer()
    tools = [{"type": "function", "function": {"name": "f"}}]

    model.apply_chat_template([{"role": "user", "content": "hi"}], tools=tools)

    assert model.tokenizer.calls[0]["tools"] == tools


def test_task_template_kwargs_refused_when_server_renders_template():
    from lm_eval.models.openai_completions import LocalChatCompletion

    model = LocalChatCompletion(base_url="http://test-url.com", model="test-model")

    with pytest.raises(ValueError, match=r"\['tools'\]"):
        model.apply_chat_template([{"role": "user", "content": "hi"}], tools=[{}])


@pytest.mark.parametrize("enable_thinking", [True, False])
def test_local_completions_folds_enable_thinking_into_template_args(enable_thinking):
    model = _completions_with_tokenizer(
        enable_thinking=enable_thinking,
        chat_template_args={"reasoning_effort": "low"},
    )

    model.apply_chat_template([{"role": "user", "content": "hi"}])

    assert model.tokenizer.calls[0]["enable_thinking"] is enable_thinking
    assert model.tokenizer.calls[0]["reasoning_effort"] == "low"


def test_enable_thinking_travels_as_chat_template_kwargs():
    model = _chat_model(enable_thinking=False)

    payload = _chat_payload(model, [{"role": "user", "content": "hi"}])

    assert payload["chat_template_kwargs"] == {"enable_thinking": False}


def _thinking_api(**kwargs):
    return LocalCompletionsAPI(
        base_url="http://test-url.com",
        model="test-model",
        tokenizer_backend=None,
        **kwargs,
    )


def _generate(model, text, until, finish_reason=None):
    from lm_eval.api.instance import Instance

    instance = Instance(
        request_type="generate_until",
        doc={},
        arguments=("Question: Janet has 16 eggs...\nAnswer:", {"until": until}),
        idx=0,
    )
    sent: list[dict] = []

    def model_call(messages, generate=True, gen_kwargs=None, **_):
        sent.append(
            model._create_payload(messages, generate=True, gen_kwargs=gen_kwargs)
        )
        choice = {"index": 0, "text": text}
        if finish_reason is not None:
            choice["finish_reason"] = finish_reason
        return {"choices": [choice]}

    with patch.object(model, "model_call", side_effect=model_call):
        result = model.generate_until([instance])
    return result, instance, sent


REASONING = (
    "<think>\nAnalyze. Question: Janet has 16 eggs, eats 3, bakes 4.\n\nSo 9 * 2 = 18.\n</think>\n\n"
    "The answer is 18.\nQuestion: next one"
)


def test_api_thinking_holds_stops_back_and_strips_the_reasoning():
    model = _thinking_api(think_start_token="<think>", think_end_token="</think>")  # noqa: S106
    result, instance, sent = _generate(model, REASONING, ["Question:", "\n\n"])

    # the task stops don't go to the server (they'd cut into the reasoning)...
    assert "Question:" not in sent[0]["stop"] and "\n\n" not in sent[0]["stop"]
    # ...and apply to the answer once the reasoning is stripped
    assert result == ["The answer is 18.\n"]
    info = instance.length_info[0]
    assert info["thinking_format_correct"] == 1
    assert info["thinking_length_chars"] > 0


def test_api_without_think_tokens_is_unchanged():
    model = _thinking_api()
    result, instance, sent = _generate(model, "The answer is 18.", ["Question:"])
    assert sent[0]["stop"][0] == "Question:"
    assert result == ["The answer is 18."]
    assert "skip_special_tokens" not in sent[0]
    assert "thinking_length_chars" not in instance.length_info[0]


@pytest.mark.parametrize(("reason", "flag"), [("length", 1), ("stop", 0)])
def test_api_records_whether_the_server_hit_the_token_budget(reason, flag):
    model = _thinking_api(think_start_token="<think>", think_end_token="</think>")  # noqa: S106
    result, instance, _ = _generate(
        model, REASONING, ["Question:"], finish_reason=reason
    )
    assert instance.length_info[0]["generation_truncated"] == flag
    # the reasoning is still stripped; the answer is a plain string to the task
    assert result == ["The answer is 18.\n"]


def test_api_without_a_finish_reason_records_no_truncation_flag():
    _, instance, _ = _generate(_thinking_api(), "The answer is 18.", ["Question:"])
    assert "generation_truncated" not in instance.length_info[0]


def test_concurrent_answers_carry_their_finish_reason(api):
    from lm_eval.models.api_models import with_finish_reasons

    outputs = {
        "choices": [
            {"index": 1, "text": "b", "finish_reason": "length"},
            {"index": 0, "text": "a", "finish_reason": "stop"},
        ]
    }
    tagged = with_finish_reasons(api.parse_generations(outputs), outputs)
    assert tagged == ["a", "b"]
    assert [t.finish_reason for t in tagged] == ["stop", "length"]
    # a response that doesn't line up one choice per text is left untouched
    assert with_finish_reasons(["a"], {"choices": []}) == ["a"]


def test_api_keeps_special_tokens_when_the_markers_are_special():
    model = _thinking_api(think_end_token="<|channel|>final<|message|>")  # noqa: S106
    model.keep_special_tokens = (
        True  # as derived from a tokenizer where they're special
    )
    _, _, sent = _generate(
        model, "analysis ... <|channel|>final<|message|>18", ["Question:"]
    )
    assert sent[0]["skip_special_tokens"] is False


def test_special_tokens_are_read_from_the_tokenizer():
    from types import SimpleNamespace

    from lm_eval.models.api_models import _special_tokens

    class Added:
        def __init__(self, text, special):
            self.text, self.special = text, special

        def __str__(self):
            return self.text

    tokenizer = SimpleNamespace(
        all_special_tokens=["<|return|>"],
        added_tokens_decoder={
            1: Added("<|channel|>", True),
            2: Added("<think>", False),
        },
    )
    assert _special_tokens(tokenizer) == {"<|return|>", "<|channel|>"}
    assert _special_tokens(None) == set()


def test_request_progress_reports_about_every_five_percent(caplog):
    import logging

    from lm_eval.models.api_models import _RequestProgress

    progress = _RequestProgress("generate_until", 240)
    with caplog.at_level(logging.INFO, logger="lm_eval.models.api_models"):
        for _ in range(240):
            progress.add(1)
    lines = [
        r.getMessage() for r in caplog.records if "requests done" in r.getMessage()
    ]
    assert len(lines) == 20  # every 12 of 240
    assert lines[0].startswith("generate_until: 12/240 requests done (")
    assert lines[-1].startswith("generate_until: 240/240 requests done (")


def test_concurrent_requests_log_progress_and_retries(api, caplog):
    import logging

    calls = {"n": 0}

    async def amodel_call(*, messages, **_):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient")  # first call is retried
        return ["answer"] * len(messages)

    api._concurrent = 4
    with (
        patch.object(api, "amodel_call", side_effect=amodel_call),
        caplog.at_level(logging.INFO, logger="lm_eval.models.api_models"),
    ):
        results = asyncio.run(
            api.get_batched_requests(
                [f"prompt {i}" for i in range(5)],
                [None] * 5,
                generate=True,
                gen_kwargs={},
            )
        )
    assert [r for batch in results for r in batch] == ["answer"] * 5
    lines = [
        r.getMessage() for r in caplog.records if "requests done" in r.getMessage()
    ]
    assert lines[-1].startswith("generate_until: 5/5 requests done (")
    assert lines[-1].endswith("1 retries so far)")


def _echo_choice(token_logprobs):
    return {
        "index": 0,
        "logprobs": {
            "token_logprobs": token_logprobs,
            "top_logprobs": [None] + [{"x": lp} for lp in token_logprobs[1:]],
        },
    }


def test_parse_logprobs_scores_only_the_continuation():
    # context [1, 2, 3], continuation [4, 5], then the one generated token
    out = {"choices": [_echo_choice([None, -1.0, -2.0, -3.0, -4.0, -9.0])]}
    [(logprob, _)] = LocalCompletionsAPI.parse_logprobs(
        out, tokens=[[1, 2, 3, 4, 5]], ctxlens=[3]
    )
    assert logprob == -7.0


def test_parse_logprobs_ignores_an_extra_server_bos():
    # The server tokenized one more token at the start (its own BOS before the
    # chat template's) than the local tokenizer that counted ctxlen: the score
    # must still cover exactly the continuation, not the last context token.
    out = {"choices": [_echo_choice([None, -0.5, -1.0, -2.0, -30.0, -3.0, -4.0, -9.0])]}
    [(logprob, _)] = LocalCompletionsAPI.parse_logprobs(
        out, tokens=[[1, 2, 3, 99, 4, 5]], ctxlens=[4]
    )
    assert logprob == -7.0


def test_parse_logprobs_without_tokens_slices_from_ctxlen():
    out = {"choices": [_echo_choice([None, -1.0, -2.0, -3.0, -4.0, -9.0])]}
    [(logprob, _)] = LocalCompletionsAPI.parse_logprobs(out, ctxlens=[3])
    assert logprob == -7.0


class _InfoAPI(LocalCompletionsAPI):
    """Returns Generations carrying backend metadata, as Apertus 2 does."""

    def parse_generations(self, outputs, **kwargs):
        from lm_eval.models.api_models import Generation

        texts = super().parse_generations(outputs, **kwargs)
        tagged = []
        for text in texts:
            gen = Generation(text)
            gen.generation_info = {"generation_custom": 1, "note": text}
            tagged.append(gen)
        return tagged


@pytest.mark.parametrize("num_concurrent", [1, 2])
def test_generation_info_reaches_length_info(num_concurrent):
    from lm_eval.api.instance import Instance

    model = _InfoAPI(
        base_url="http://test-url.com",
        model="test-model",
        tokenizer_backend=None,
        num_concurrent=num_concurrent,
    )
    instance = Instance(
        request_type="generate_until",
        doc={},
        arguments=("Question?", {"until": []}),
        idx=0,
    )
    outputs = {"choices": [{"index": 0, "text": "42", "finish_reason": "length"}]}

    async def send_async(session, payload):
        return outputs

    with (
        patch.object(model, "_send", return_value=outputs) as send,
        patch.object(model, "_asend", side_effect=send_async) as send_concurrent,
    ):
        result = model.generate_until([instance])
    assert result == ["42"]
    info = instance.length_info[0]
    assert info["generation_custom"] == 1
    assert info["note"] == "42"
    assert info["generation_truncated"] == 1
    assert send.called is (num_concurrent == 1)
    assert send_concurrent.called is (num_concurrent > 1)


def _seed_model(kind, concurrent=1, batch_size=1):
    factory = _chat_model if kind == "chat" else _thinking_api
    return factory(
        tokenized_requests=False, num_concurrent=concurrent, batch_size=batch_size
    )


def _seed_instance(model, prompt, kwargs, doc=0):
    if isinstance(model, LocalChatCompletion):
        prompt = model.apply_chat_template([{"role": "user", "content": prompt}])
    return Instance(
        "generate_until", {}, (prompt, kwargs), idx=0, metadata=("task", doc, 1)
    )


def _seed(repeat, doc=0, base=1234):
    """The seed of a `_seed_instance` request's attempt."""
    return rollout_seed(base, repeat, ("task", doc, 0))


def _attempts(instances, count):
    """Repeat attempts as the evaluator sends them: one copy per repeat index."""
    return [
        replace(instance, repeat_index=index, length_info=[])
        for index in range(count)
        for instance in instances
    ]


def _run_seed_requests(
    monkeypatch, model, instances, fail_first=False, assert_concurrent=False
):
    """Exercise real sync/async payload construction, mocking only HTTP and waits."""
    payloads = []
    active = peak = 0

    def post(_url, *, json, **_):
        payloads.append(copy.deepcopy(json))
        if fail_first and len(payloads) == 1:
            raise TimeoutError("transient test failure")
        prompts = json.get("prompt")
        chat = prompts is None
        if chat:
            prompts = [json["messages"][-1]["content"]]
        elif isinstance(prompts, str):
            prompts = [prompts]
        choices = []
        for index, prompt in enumerate(prompts):
            text = f"{prompt}:{json['seed']}"
            content = {"message": {"content": text}} if chat else {"text": text}
            choices.append({"index": index, "finish_reason": "stop", **content})
        response = MagicMock(ok=True, status=200)
        response.json.return_value = {"choices": choices}
        return response

    def async_post(*args, **kwargs):
        response = post(*args, **kwargs)
        data = response.json()

        async def read_json():
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            try:
                # Let other requests run while this response is in flight.
                await asyncio.sleep(0)
                return data
            finally:
                active -= 1

        response.json = read_json
        return DummyAsyncContextManager(response)

    monkeypatch.setattr(api_models.requests, "post", post)
    monkeypatch.setattr(api_models, "TCPConnector", lambda **_: None)
    monkeypatch.setattr(
        api_models,
        "ClientSession",
        lambda **_: DummyAsyncContextManager(SimpleNamespace(post=async_post)),
    )
    monkeypatch.setattr(api_models, "wait_exponential", lambda **_: wait_none())
    result = model.generate_until(instances, disable_tqdm=True)
    if assert_concurrent:
        assert peak == model._concurrent
    return result, payloads


@pytest.mark.parametrize("kind, concurrent", [("completions", 1), ("chat", 3)])
def test_sampled_rollout_seeds(monkeypatch, kind, concurrent):
    model = _seed_model(kind, concurrent)
    kwargs = {"temperature": 0.8, "do_sample": True, "until": ["STOP"]}
    original_kwargs = copy.deepcopy(kwargs)
    docs = [(0, "short"), (1, "a much longer prompt"), (2, "short")]  # 2: same text
    instances = _attempts([_seed_instance(model, p, kwargs, d) for d, p in docs], 3)
    expected = [f"{p}:{_seed(rollout, d)}" for rollout in range(3) for d, p in docs]

    first, payloads = _run_seed_requests(
        monkeypatch, model, instances, assert_concurrent=concurrent > 1
    )
    second, repeated_payloads = _run_seed_requests(monkeypatch, model, instances)

    assert first == second == expected
    assert payloads == repeated_payloads
    assert kwargs == original_kwargs
    assert all("STOP" in payload["stop"] for payload in payloads)
    # A seed shared by the documents of a repeat would make their samples lean
    # the same way wherever an early token decides the outcome.
    assert len({payload["seed"] for payload in payloads}) == 9


def test_rollout_seeds_differ_by_document_turn_and_repeat():
    keys = [
        (t, doc, turn) for t in ("a", "b") for doc in range(50) for turn in range(3)
    ]
    seeds = {rollout_seed(1234, repeat, key) for key in keys for repeat in range(4)}
    assert len(seeds) == len(keys) * 4
    assert all(0 <= seed < 2**31 for seed in seeds)
    assert rollout_seed(7, 1, ("a", 0, 0)) != rollout_seed(1234, 1, ("a", 0, 0))


def test_sync_sampled_requests_go_one_per_call(monkeypatch):
    # A batched HTTP call carries one seed, so it cannot hold several documents.
    model = _seed_model("completions", concurrent=1, batch_size=2)
    instances = [
        _seed_instance(model, f"p{d}", {"temperature": 0.8}, d) for d in range(4)
    ]
    result, payloads = _run_seed_requests(monkeypatch, model, instances)
    assert result == [f"p{d}:{_seed(0, d)}" for d in range(4)]
    assert len(payloads) == 4


@pytest.mark.parametrize("concurrent", [1, 3])
def test_retry_keeps_the_same_rollout_seed(monkeypatch, concurrent):
    model = _seed_model("completions", concurrent)
    instance = _seed_instance(model, "prompt", {"temperature": 0.8})
    result, payloads = _run_seed_requests(
        monkeypatch, model, _attempts([instance], 2), fail_first=True
    )
    assert sorted(payload["seed"] for payload in payloads) == sorted(
        [_seed(0), _seed(0), _seed(1)]
    )
    assert result == [f"prompt:{_seed(0)}", f"prompt:{_seed(1)}"]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_likelihood_keeps_the_model_seed(monkeypatch, asynchronous):
    model = _seed_model("completions")
    kwargs = {"seed": 77}
    response = MagicMock(ok=True)
    post = MagicMock(return_value=response)
    if asynchronous:
        response.json = AsyncMock(return_value={"choices": []})
        post.return_value = DummyAsyncContextManager(response)
        monkeypatch.setattr(model, "parse_logprobs", lambda **_: [])

        async def call():
            return await model.amodel_call(
                SimpleNamespace(post=post),
                asyncio.Semaphore(1),
                ["prompt"],
                generate=False,
                gen_kwargs=kwargs,
            )

        asyncio.run(call())
    else:
        monkeypatch.setattr(api_models.requests, "post", post)
        model.model_call(["prompt"], generate=False, gen_kwargs=kwargs)
    assert post.call_args.kwargs["json"]["seed"] == 1234
    assert kwargs == {"seed": 77}


def test_greedy_async_http_batching_is_unchanged(monkeypatch):
    model = _seed_model("completions", concurrent=3, batch_size=2)
    instance = _seed_instance(model, "prompt", {"temperature": 0, "seed": 77})
    result, payloads = _run_seed_requests(monkeypatch, model, [instance] * 4)
    assert result == ["prompt:77"] * 4
    assert [len(payload["prompt"]) for payload in payloads] == [2, 2]


def test_large_task_seed_is_the_base(monkeypatch):
    model = _seed_model("completions")
    instance = _seed_instance(model, "prompt", {"temperature": 0.8, "seed": 2**63 - 1})
    _, payloads = _run_seed_requests(monkeypatch, model, _attempts([instance], 2))
    seeds = [payload["seed"] for payload in payloads]
    assert seeds == [_seed(0, base=2**63 - 1), _seed(1, base=2**63 - 1)]
    assert all(0 <= seed < 2**31 for seed in seeds)


def test_cache_preserves_attempts_across_reordering_and_partial_resume(
    monkeypatch, tmp_path
):
    from lm_eval.api.model import CachingLM

    model = _seed_model("completions", concurrent=3)
    source = _seed_instance(model, "prompt", {"temperature": 0.8})
    attempts = [replace(source, repeat_index=i, length_info=[]) for i in range(3)]
    cached = CachingLM(model, str(tmp_path / "results.db"), cache_namespace="model-v1")
    first, sent = _run_seed_requests(monkeypatch, cached, attempts)
    assert first == [f"prompt:{_seed(i)}" for i in range(3)]
    assert len(sent) == 3
    second, sent = _run_seed_requests(monkeypatch, cached, attempts[::-1])
    assert second == first[::-1] and not sent
    key = next(
        key for key in cached.dbdict if cached.dbdict[key]["response"] == first[1]
    )
    del cached.dbdict[key]
    third, sent = _run_seed_requests(monkeypatch, cached, attempts[::-1])
    assert third == first[::-1]
    assert [p["seed"] for p in sent] == [_seed(1)]
    cached.cache_namespace = "model-v2"
    _, sent = _run_seed_requests(monkeypatch, cached, attempts)
    assert len(sent) == 3


def test_greedy_repeats_keep_their_seed_and_stay_batched(monkeypatch):
    model = _seed_model("completions", concurrent=3, batch_size=2)
    source = _seed_instance(model, "prompt", {"temperature": 0, "seed": 77})
    result, payloads = _run_seed_requests(monkeypatch, model, _attempts([source], 4))
    assert result == ["prompt:77"] * 4
    assert [len(payload["prompt"]) for payload in payloads] == [2, 2]


def test_explicit_episode_seeds(monkeypatch):
    model = _seed_model("chat", concurrent=2)
    source = _seed_instance(model, "prompt", {"temperature": 0.8})
    episodes = [
        replace(source, episode=i, repeat_index=i, length_info=[]) for i in (2, 0)
    ]
    _, sent = _run_seed_requests(monkeypatch, model, episodes)
    assert [p["seed"] for p in sent] == [_seed(2), _seed(0)]


def _unauthorized_error(api_key: str):
    from aiohttp import ClientResponseError, RequestInfo
    from multidict import CIMultiDict, CIMultiDictProxy
    from yarl import URL

    url = URL("http://test-url.com/v1/completions")
    info = RequestInfo(
        url=url,
        method="POST",
        headers=CIMultiDictProxy(CIMultiDict({"Authorization": f"Bearer {api_key}"})),
        real_url=url,
    )
    return ClientResponseError(info, (), status=429, message="Too Many Requests")


def test_describe_error_leaves_out_the_request_headers():
    api_key = "sk-test-key-123"
    error = _unauthorized_error(api_key)
    # The plain repr is what leaked the key.
    assert api_key in repr(error)
    described = api_models._describe_error(error)
    assert api_key not in described
    assert "status=429" in described and "Too Many Requests" in described
    assert api_models._describe_error(ValueError("boom")) == "ValueError('boom')"


def test_failed_request_log_does_not_contain_the_api_key(caplog, monkeypatch):
    api_key = "sk-test-key-123"
    monkeypatch.setenv("OPENAI_API_KEY", api_key)
    failing_api = LocalCompletionsAPI(
        base_url="http://test-url.com",
        tokenizer_backend=None,
        model="test-model",
    )
    assert api_key in failing_api.header["Authorization"]
    from aiohttp import ClientResponseError

    session = MagicMock()
    session.post.side_effect = _unauthorized_error(api_key)

    async def run():
        with pytest.raises(ClientResponseError):
            await failing_api.amodel_call(
                session, asyncio.Semaphore(1), ["hello"], gen_kwargs={}
            )

    with caplog.at_level("ERROR"):
        asyncio.run(run())

    assert "retrying" in caplog.text
    assert api_key not in caplog.text


class _GemmaLikeTokenizer:
    """Word-level stand-in for a Gemma tokenizer: BOS id 2 / text "<bos>", which it
    adds for add_special_tokens only if adds_bos (Gemma 3 does, Gemma 4 never)."""

    bos_token, bos_token_id, eos_token_id = "<bos>", 2, 1

    def __init__(self, adds_bos):
        self.adds_bos = adds_bos

    def _ids(self, text, add_special_tokens):
        words = text.split(" ") if text else []
        ids = [self.bos_token_id if w == "<bos>" else 100 + len(w) for w in words]
        return (
            [self.bos_token_id] if add_special_tokens and self.adds_bos else []
        ) + ids

    def __call__(self, text, add_special_tokens=False, **kwargs):
        if isinstance(text, str):
            ids = self._ids(text, add_special_tokens)
        else:
            ids = [self._ids(t, add_special_tokens) for t in text]
        return SimpleNamespace(input_ids=ids)


def _gemma_api(adds_bos, add_bos_token=True):
    api = LocalCompletionsAPI(
        base_url="http://test-url.com",
        tokenizer_backend=None,
        model="gemma",
        add_bos_token=add_bos_token,
        tokenized_requests=False,
    )
    api.tokenizer_backend = "huggingface"
    api.tokenizer = _GemmaLikeTokenizer(adds_bos)
    return api


@pytest.mark.parametrize("adds_bos", [True, False], ids=["gemma3", "gemma4"])
def test_add_bos_token_puts_bos_in_front_even_if_the_tokenizer_does_not(adds_bos):
    api = _gemma_api(adds_bos)
    assert api.tok_encode("The capital") == [2, 103, 107]
    assert api.tok_encode(["The capital", "of"]) == [[2, 103, 107], [2, 102]]


def test_add_bos_token_never_doubles_a_bos_already_there():
    api = _gemma_api(adds_bos=False)
    assert api.tok_encode("<bos> The") == [2, 103]


def test_without_add_bos_token_the_tokenizer_decides():
    assert _gemma_api(adds_bos=False, add_bos_token=False).tok_encode("The") == [103]
    assert _gemma_api(adds_bos=True, add_bos_token=False).tok_encode("The") == [103]


@pytest.mark.parametrize("adds_bos", [True, False], ids=["gemma3", "gemma4"])
def test_loglikelihood_scores_the_continuation_after_a_leading_bos(adds_bos):
    api = _gemma_api(adds_bos)
    context_enc, continuation_enc = api._encode_pair("The capital is", " Paris")
    assert context_enc == [2, 103, 107, 102]
    assert continuation_enc == [105]


def _sent_prompts(api, prompts):
    sent = []

    def fake_call(messages, **kwargs):
        sent.extend([messages] if isinstance(messages, str) else list(messages))
        return {"choices": [{"index": 0, "text": "x", "finish_reason": "stop"}]}

    reqs = [
        Instance(
            request_type="generate_until",
            doc={},
            arguments=(p, {"until": ["\n"]}),
            idx=0,
        )
        for p in prompts
    ]
    with patch.object(api, "model_call", side_effect=fake_call):
        api.generate_until(reqs, disable_tqdm=True)
    return sent


def test_text_prompts_get_the_bos_text_with_add_bos_token():
    sent = _sent_prompts(_gemma_api(adds_bos=False), ["Q: 12 * 7?", "<bos>Q: hi"])
    assert sorted(sent) == ["<bos>Q: 12 * 7?", "<bos>Q: hi"]


def test_text_prompts_unchanged_when_the_tokenizer_adds_bos_itself():
    # The server tokenizes with the same tokenizer and adds BOS itself: prepending
    # the text as well would give two.
    sent = _sent_prompts(_gemma_api(adds_bos=True), ["Q: 12 * 7?"])
    assert sent == ["Q: 12 * 7?"]


def test_text_prompts_unchanged_without_add_bos_token():
    sent = _sent_prompts(
        _gemma_api(adds_bos=False, add_bos_token=False), ["Q: 12 * 7?"]
    )
    assert sent == ["Q: 12 * 7?"]


def test_rolling_does_not_score_bos_given_bos():
    api = _gemma_api(adds_bos=False)
    api.max_length = 16
    api.cache_hook = MagicMock()
    with patch.object(
        api, "_loglikelihood_tokens", return_value=[(-1.0, True)]
    ) as score:
        api.loglikelihood_rolling([MagicMock(args=("The capital",))], disable_tqdm=True)
    score.assert_called_once_with([(None, [2], [103, 107])], disable_tqdm=True)


def test_rolling_unchanged_when_the_tokenizer_adds_bos_itself():
    api = _gemma_api(adds_bos=True)
    api.max_length = 16
    api.cache_hook = MagicMock()
    with patch.object(
        api, "_loglikelihood_tokens", return_value=[(-1.0, True)]
    ) as score:
        api.loglikelihood_rolling([MagicMock(args=("The capital",))], disable_tqdm=True)
    score.assert_called_once_with([(None, [2], [2, 103, 107])], disable_tqdm=True)


class _PrefixTokenizer:
    """Renders "<user>{q}<assistant>"; a trailing assistant turn (the gen_prefix) is
    continued, so the prompt ends with it."""

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, **kwargs
    ):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages[:-1])
        last = messages[-1]
        if last["role"] == "assistant":
            return text + f"<assistant>{last['content']}"
        return (
            text
            + f"<{last['role']}>{last['content']}"
            + ("<assistant>" if add_generation_prompt else "")
        )


def _prefix_model(**kwargs):
    model = LocalCompletionsAPI(
        base_url="http://test-url.com",
        model="test-model",
        tokenizer_backend=None,
        tokenized_requests=False,
        **kwargs,
    )
    model.tokenizer_backend = "huggingface"
    model.tokenizer = _PrefixTokenizer()
    return model


def _prefix_instance(model):
    prompt = model.apply_chat_template(
        [
            {"role": "user", "content": "Q?"},
            {"role": "assistant", "content": "The best answer is"},
        ],
        add_generation_prompt=False,
    )
    return Instance(
        request_type="generate_until",
        doc={},
        arguments=(prompt, {"until": ["."], "max_gen_toks": 100}),
        idx=0,
    )


def test_gen_prefix_moves_after_the_closed_reasoning():
    model = _prefix_model(think_start_token="<think>", think_end_token="</think>")  # noqa: S106
    instance = _prefix_instance(model)
    # still the plain full prompt to anything that does not know about thinking
    assert str(instance.args[0]) == "<user>Q?<assistant>The best answer is"
    prompts: list[str] = []
    replies = iter(["<think>it is B</think>Whatever.", " B."])

    def model_call(messages, generate=True, gen_kwargs=None, **_):
        prompts.append(messages[0])
        payload = model._create_payload(messages, generate=True, gen_kwargs=gen_kwargs)
        prompts.append(payload["max_tokens"])
        return {
            "choices": [{"index": 0, "text": next(replies), "finish_reason": "stop"}]
        }

    with patch.object(model, "model_call", side_effect=model_call):
        result = model.generate_until([instance])

    # first request: no prefix; second: head + reasoning + prefix, a small budget
    assert prompts[0] == "<user>Q?<assistant>"
    assert prompts[2] == "<user>Q?<assistant><think>it is B</think>The best answer is"
    assert prompts[3] == model.after_think_max_gen_toks
    # the prefix is not part of the generation; the reasoning is stripped for scoring
    assert result == ["B"]


class _ThinkingTemplate:
    """A thinking model's template (as Qwen3's): the generation prompt ends at the
    assistant turn, and an assistant message is written with a think block holding
    its ``reasoning_content``, empty without one."""

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, **kwargs
    ):
        text = ""
        for message in messages:
            if message["role"] == "assistant":
                reasoning = message.get("reasoning_content", "").strip("\n")
                text += f"<assistant><think>\n{reasoning}\n</think>\n\n"
                text += message["content"]
            else:
                text += f"<{message['role']}>{message['content']}"
        return text + ("<assistant>" if add_generation_prompt else "")


@pytest.mark.parametrize(
    "generated, second_prompt",
    [
        # the reasoning goes into the message; the template writes the think block
        (
            "<think>\nit is B\n</think>",
            "<user>Q?<assistant><think>\nit is B\n</think>\n\nThe best answer is",
        ),
        # answered without reasoning: the prefix up front, as the template renders it
        ("", "<user>Q?<assistant><think>\n\n</think>\n\nThe best answer is"),
    ],
)
def test_gen_prefix_is_rendered_after_the_reasoning_by_the_template(
    generated, second_prompt
):
    model = _prefix_model(think_start_token="<think>", think_end_token="</think>")  # noqa: S106
    model.tokenizer = _ThinkingTemplate()
    instance = _prefix_instance(model)
    prompts: list[str] = []
    replies = iter([generated + "Whatever.", " B."])

    def model_call(messages, generate=True, gen_kwargs=None, **_):
        prompts.append(messages[0])
        return {
            "choices": [{"index": 0, "text": next(replies), "finish_reason": "stop"}]
        }

    with patch.object(model, "model_call", side_effect=model_call):
        result = model.generate_until([instance])

    assert prompts == ["<user>Q?<assistant>", second_prompt]
    assert [answer.strip() for answer in result] == ["B"]


class _OpenThinkTemplate:
    """As DeepSeek-R1's: the generation prompt opens the think block, an assistant
    message is written with its content alone."""

    def apply_chat_template(
        self, messages, tokenize=False, add_generation_prompt=True, **kwargs
    ):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return text + ("<assistant><think>\n" if add_generation_prompt else "")


def test_gen_prefix_moves_after_reasoning_the_generation_prompt_opened():
    model = _prefix_model(think_start_token="<think>", think_end_token="</think>")  # noqa: S106
    model.tokenizer = _OpenThinkTemplate()
    instance = _prefix_instance(model)
    assert str(instance.args[0]) == "<user>Q?<assistant>The best answer is"
    prompts: list[str] = []
    replies = iter(["it is B\n</think>\n\nWhatever.", " B."])

    def model_call(messages, generate=True, gen_kwargs=None, **_):
        prompts.append(messages[0])
        return {
            "choices": [{"index": 0, "text": next(replies), "finish_reason": "stop"}]
        }

    with patch.object(model, "model_call", side_effect=model_call):
        result = model.generate_until([instance])

    assert prompts == [
        "<user>Q?<assistant><think>\n",
        "<user>Q?<assistant><think>\nit is B\n</think>The best answer is",
    ]
    assert [answer.strip() for answer in result] == ["B"]


@pytest.mark.parametrize("template", [_PrefixTokenizer, _ThinkingTemplate])
def test_gen_prefix_prompt_survives_the_request_cache(template):
    model = _prefix_model(
        think_end_token="</think>",  # noqa: S106
        header={"Authorization": "Bearer not-for-the-cache"},
    )
    model.tokenizer = template()
    prompt = _prefix_instance(model).args[0]
    blob = dill.dumps(prompt)
    assert b"not-for-the-cache" not in blob
    cached = dill.loads(blob)  # noqa: S301
    assert cached == prompt
    assert cached.head == prompt.head
    assert cached.after_think("hm</think>") == prompt.after_think("hm</think>")


def test_gen_prefix_stays_up_front_when_the_template_writes_another_close():
    model = _prefix_model(think_end_token="</reason>")  # noqa: S106
    model.tokenizer = _ThinkingTemplate()
    assert not hasattr(_prefix_instance(model).args[0], "head")


def test_gen_prefix_stays_up_front_without_think_tokens():
    model = _prefix_model()
    prompt = _prefix_instance(model).args[0]
    assert not hasattr(prompt, "head")
    assert prompt == "<user>Q?<assistant>The best answer is"


def test_truncated_reasoning_is_not_continued():
    model = _prefix_model(think_start_token="<think>", think_end_token="</think>")  # noqa: S106
    instance = _prefix_instance(model)
    calls = []

    def model_call(messages, generate=True, gen_kwargs=None, **_):
        calls.append(messages[0])
        return {
            "choices": [
                {"index": 0, "text": "<think>still going", "finish_reason": "length"}
            ]
        }

    with patch.object(model, "model_call", side_effect=model_call):
        result = model.generate_until([instance])
    assert len(calls) == 1
    assert instance.length_info[0]["generation_truncated"] == 1
    assert result == ["<think>still going"]


class _WordTokenizer:
    """One token per word; enough to count a prompt."""

    @property
    def eos_token(self):
        return "</s>"

    def encode(self, text, add_special_tokens=True):
        return text.split()

    def decode(self, ids):
        return " ".join(ids)


def _clamping_api(clamp=True):
    api = LocalCompletionsAPI(
        base_url="http://test-url.com",
        tokenizer_backend=None,
        model="m",
        max_length=1000,
        clamp_gen_toks=clamp,
    )
    api.tokenizer = _WordTokenizer()
    api.tokenizer_backend = "huggingface"
    return api


def _sent_max_tokens(api, prompt, gen_kwargs):
    with patch.object(api, "_send", return_value={}) as send:
        api.model_call([prompt], gen_kwargs=gen_kwargs)
    return send.call_args.args[0]["max_tokens"]


def test_clamp_gen_toks_keeps_the_budget_when_the_prompt_is_short():
    api = _clamping_api()
    assert _sent_max_tokens(api, "word " * 100, {"max_gen_toks": 500}) == 500
    assert api._n_clamped == 0


def test_clamp_gen_toks_lowers_the_budget_to_what_the_context_leaves():
    api = _clamping_api()
    # 700 prompt tokens + the slack leave 1000 - 700 - slack of the 500 asked for
    slack = api._CLAMP_SLACK_TOKENS
    assert _sent_max_tokens(api, "word " * 700, {"max_gen_toks": 500}) == 300 - slack
    assert api._n_clamped == 1


def test_clamp_gen_toks_clamps_an_explicit_max_tokens():
    api = _clamping_api()
    assert (
        _sent_max_tokens(api, "word " * 700, {"max_tokens": 500})
        == 300 - api._CLAMP_SLACK_TOKENS
    )


def test_clamp_gen_toks_leaves_a_prompt_that_fills_the_context_unclamped():
    # sending 1 token would score a silent non-answer; the server's 400 is clearer
    api = _clamping_api()
    assert _sent_max_tokens(api, "word " * 5000, {"max_gen_toks": 500}) == 500
    assert api._n_clamped == 0


def test_clamp_gen_toks_counts_a_chat_message_list_through_the_template():
    class Templated(_WordTokenizer):
        chat_template = "x"

        def apply_chat_template(self, messages, add_generation_prompt, tokenize):
            assert tokenize is False
            return " ".join(m["content"] for m in messages) + " <|assistant|>"

    api = _clamping_api()
    api.tokenizer = Templated()
    message = [{"role": "user", "content": "word " * 700}]
    kw = {"max_gen_toks": 500}
    api._clamp_gen_toks(message, kw, generate=True)
    assert kw["max_gen_toks"] == 1000 - 701 - api._CLAMP_SLACK_TOKENS


def test_clamp_gen_toks_counts_the_tools_the_server_adds_to_the_prompt():
    # The tools travel as their own field (a JSON string in gen_kwargs); the server puts
    # them into the prompt, so a clamp that counted only the messages left the answer a
    # budget the real prompt then overflowed (a 400 on every tool-calling request).
    api = _clamping_api()
    tools = json.dumps([{"name": "f", "description": "word " * 700}])
    kw = {"max_gen_toks": 500, "tools": tools}
    api._clamp_gen_toks([{"role": "user", "content": "go"}], kw, generate=True)
    counted = (
        len(_WordTokenizer().encode(json.dumps(json.loads(tools))))
        + api._TOOL_WRAPPER_TOKENS
    )
    # message: 1 word + 8, plus the tools, plus the slack
    assert kw["max_gen_toks"] == 1000 - (1 + 8 + counted) - api._CLAMP_SLACK_TOKENS
    # without tools the same request keeps its budget
    kw = {"max_gen_toks": 500}
    api._clamp_gen_toks([{"role": "user", "content": "go"}], kw, generate=True)
    assert kw["max_gen_toks"] == 500


def test_clamp_gen_toks_accepts_tools_as_a_list_and_an_empty_value():
    api = _clamping_api()
    assert api._tools_token_count(None) == 0
    assert api._tools_token_count("[]") == 0
    assert api._tools_token_count([{"name": "f"}]) > api._TOOL_WRAPPER_TOKENS


def _tool_history(arguments):
    return [
        {"role": "user", "content": "go"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "c0",
                    "type": "function",
                    "function": {"name": "cd", "arguments": arguments},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c0", "content": "ok"},
    ]


def test_clamp_gen_toks_counts_the_tool_calls_in_the_history():
    # Without a template the count used to read only message contents, so every step of
    # a tool loop added tokens the clamp did not see (a 400 once the history was long).
    api = _clamping_api()
    plain = [{"role": "user", "content": "go"}, {"role": "tool", "content": "ok"}]
    with_call = _tool_history("word " * 100)
    assert api._prompt_token_count(with_call) - api._prompt_token_count(plain) >= (
        100 + api._TOOL_CALL_FRAMING_TOKENS
    )
    # arguments given as an object count as their JSON
    assert api._prompt_token_count(
        _tool_history({"folder": "x"})
    ) > api._prompt_token_count(_tool_history(""))


def test_clamp_gen_toks_estimates_when_the_template_cannot_render_the_history():
    class Refuses(_WordTokenizer):
        chat_template = "x"

        def apply_chat_template(self, messages, add_generation_prompt, tokenize):
            raise ValueError("Invalid tool call")

    api = _clamping_api()
    api.tokenizer = Refuses()
    kw = {"max_gen_toks": 900}
    api._clamp_gen_toks(_tool_history("word " * 100), kw, generate=True)
    assert kw["max_gen_toks"] < 900  # clamped from the estimate, not left alone


def test_clamp_gen_toks_only_counts_with_the_huggingface_tokenizer():
    api = _clamping_api()
    api.tokenizer_backend = "remote"
    assert _sent_max_tokens(api, "word " * 700, {"max_gen_toks": 500}) == 500


def test_clamp_gen_toks_survives_a_failing_tokenizer():
    class Broken(_WordTokenizer):
        def encode(self, *a, **k):
            raise RuntimeError("boom")

    api = _clamping_api()
    api.tokenizer = Broken()
    assert _sent_max_tokens(api, "word " * 700, {"max_gen_toks": 500}) == 500
    assert api._clamp_count_failed


def test_clamp_gen_toks_is_off_by_default():
    api = _clamping_api(clamp=False)
    assert _sent_max_tokens(api, "word " * 700, {"max_gen_toks": 500}) == 500


def test_clamp_gen_toks_without_a_tokenizer_sends_the_request_as_it_is():
    api = _clamping_api()
    api.tokenizer = None
    assert _sent_max_tokens(api, "word " * 700, {"max_gen_toks": 500}) == 500


def test_clamp_gen_toks_never_touches_loglikelihood_requests():
    api = _clamping_api()
    gen_kwargs = {"max_gen_toks": 500}
    api._clamp_gen_toks("word " * 700, gen_kwargs, generate=False)
    assert gen_kwargs == {"max_gen_toks": 500}


@pytest.mark.parametrize("num_concurrent", [1, 8])
def test_a_continued_gen_prefix_keeps_its_requests_seed(num_concurrent):
    """Text prompts are sent longest first: the second request of each still carries
    the seed of its own first one."""
    model = _prefix_model(think_end_token="</think>", num_concurrent=num_concurrent)  # noqa: S106
    model.tokenizer.eos_token = "</s>"  # noqa: S105
    questions = ["Q0?", "Q1, longer?", "Q2, the longest of them?"]
    instances = [
        Instance(
            request_type="generate_until",
            doc={},
            arguments=(
                model.apply_chat_template(
                    [
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": "The best answer is"},
                    ],
                    add_generation_prompt=False,
                ),
                {"until": [], "temperature": 0.5, "max_gen_toks": 100},
            ),
            idx=i,
        )
        for i, q in enumerate(questions)
    ]
    firsts, seconds = {}, {}

    def reply(payload):
        prompt = payload["prompt"]
        asked = next(q for q in questions if q in prompt)
        second = "</think>" in prompt
        (seconds if second else firsts)[asked] = payload["seed"]
        text = " B." if second else "thought</think>"
        return {"choices": [{"index": 0, "text": text, "finish_reason": "stop"}]}

    async def areply(session, payload):
        return reply(payload)

    with (
        patch.object(model, "_post", side_effect=lambda p, url=None: reply(p)),
        patch.object(model, "_apost", side_effect=areply),
    ):
        model.generate_until(instances)

    assert len(set(firsts.values())) == 3
    assert seconds == firsts
