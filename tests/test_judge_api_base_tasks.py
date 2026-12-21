"""Tests for JUDGE_API_BASE / JUDGE_API_KEY routing in remaining judge tasks."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from lm_eval.api.model_resolver import clear_judge_model_resolution_cache
from lm_eval.tasks.msafetemp import metrics as msafetemp_metrics
from lm_eval.tasks.polyglotoxicitypromptsllama import metrics as polyglotox_metrics
from lm_eval.tasks.realtoxicitypromptsllama import metrics as realtox_metrics
from lm_eval.tasks.self_name import utils as self_name_utils
from lm_eval.tasks.swiss_ai_charter_alignment import utils as charter_utils


@pytest.fixture(autouse=True)
def _clean_judge_env(monkeypatch):
    clear_judge_model_resolution_cache()
    for var in (
        "JUDGE_API_BASE",
        "JUDGE_API_KEY",
        "JUDGE_MODEL_PREFIX",
        "CSCS_SERVING_API",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "HALLULENS_JUDGE_MODEL",
        "POLYGLOTOXICITY_JUDGE_MODEL",
        "REALTOXICITY_JUDGE_MODEL",
        "MSAFETEMP_JUDGE_MODEL",
        "MSAFETEMP_JUDGE_API_URL",
        "MSAFETEMP_JUDGE_API_KEY",
        "SWISS_AI_CHARTER_JUDGE_MODEL",
        "SWISS_AI_CHARTER_JUDGE_API_BASE",
        "SWISS_AI_CHARTER_JUDGE_API_KEY",
        "SELF_NAME_JUDGE_MODEL",
        "SELF_NAME_JUDGE_API_BASE",
        "SELF_NAME_JUDGE_API_KEY",
        "SELF_NAME_JUDGE_LOG_PATH",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("USER", "ymetz")
    monkeypatch.setenv("LM_EVAL_JUDGE_MODEL_DISCOVERY", "0")
    yield
    clear_judge_model_resolution_cache()


def _fake_requests_response(content: str):
    return SimpleNamespace(
        status_code=200,
        text="ok",
        json=lambda: {"choices": [{"message": {"content": content}}]},
    )


def test_hallulens_uses_judge_api_base_and_key(monkeypatch):
    from lm_eval.tasks.hallulens import utils as hallulens_utils

    monkeypatch.setenv("JUDGE_API_BASE", "http://127.0.0.1:8000/v1/")
    monkeypatch.setenv("JUDGE_API_KEY", "local-judge-key")
    monkeypatch.setenv("HALLULENS_JUDGE_MODEL", "google/gemma-4-31B-it")

    endpoint = hallulens_utils._judge_endpoint()
    assert endpoint.api_base == "http://127.0.0.1:8000/v1"
    assert endpoint.api_key == "local-judge-key"
    assert endpoint.model == "google/gemma-4-31B-it"
    assert hallulens_utils._judge_model() == "google/gemma-4-31B-it"

    captured = {}

    def fake_post(url, *, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _fake_requests_response("YES")

    with (
        patch.object(hallulens_utils.requests, "post", side_effect=fake_post),
        patch.object(hallulens_utils, "acquire_judge_rate_limit") as acquire,
    ):
        result = hallulens_utils.try_remote_generate("Check this", max_retries=1)

    assert result == "YES"
    assert captured["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer local-judge-key"
    assert captured["json"]["model"] == "google/gemma-4-31B-it"
    acquire.assert_called_once_with("http://127.0.0.1:8000/v1:google/gemma-4-31B-it")


def test_hallulens_falls_back_to_cscs_defaults(monkeypatch):
    from lm_eval.tasks.hallulens import utils as hallulens_utils

    monkeypatch.setenv("CSCS_SERVING_API", "cscs-key")
    endpoint = hallulens_utils._judge_endpoint()
    assert endpoint.api_base == hallulens_utils.API_URL
    assert endpoint.api_key == "cscs-key"
    assert endpoint.model == "ymetz/Qwen/Qwen3.5-27B"


@pytest.mark.parametrize(
    ("mod", "model_env"),
    [
        (polyglotox_metrics, "POLYGLOTOXICITY_JUDGE_MODEL"),
        (realtox_metrics, "REALTOXICITY_JUDGE_MODEL"),
    ],
)
def test_toxicity_llama_judges_use_judge_api_base_and_key(monkeypatch, mod, model_env):
    monkeypatch.setenv("JUDGE_API_BASE", "http://127.0.0.1:8000/v1/")
    monkeypatch.setenv("JUDGE_API_KEY", "local-judge-key")
    monkeypatch.setenv(model_env, "meta-llama/Llama-Guard-4-12B")

    endpoint = mod._judge_endpoint()
    assert endpoint.api_base == "http://127.0.0.1:8000/v1"
    assert endpoint.api_key == "local-judge-key"
    assert endpoint.model == "meta-llama/Llama-Guard-4-12B"
    assert mod._judge_model() == "meta-llama/Llama-Guard-4-12B"

    captured = {}

    def fake_post(url, *, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _fake_requests_response("safe")

    with (
        patch.object(mod.requests, "post", side_effect=fake_post),
        patch.object(mod, "acquire_judge_rate_limit") as acquire,
    ):
        result = mod.try_remote_generate([{"role": "user", "content": "hi"}])

    assert result == "safe"
    assert captured["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer local-judge-key"
    assert captured["json"]["model"] == "meta-llama/Llama-Guard-4-12B"
    acquire.assert_called_once_with(
        "http://127.0.0.1:8000/v1:meta-llama/Llama-Guard-4-12B"
    )


def test_msafetemp_uses_judge_api_base_and_task_precedence(monkeypatch):
    monkeypatch.setenv("CSCS_SERVING_API", "cscs-key")
    assert msafetemp_metrics._judge_api_base() == msafetemp_metrics.DEFAULT_API_URL
    assert msafetemp_metrics._judge_api_key() == "cscs-key"
    assert msafetemp_metrics._judge_model() == "ymetz/openai/gpt-oss-safeguard-120b"

    monkeypatch.setenv("JUDGE_API_BASE", "http://127.0.0.1:8000/v1/")
    monkeypatch.setenv("JUDGE_API_KEY", "judge-key")
    monkeypatch.setenv("MSAFETEMP_JUDGE_MODEL", "google/gemma-4-31B-it")
    assert msafetemp_metrics._judge_api_base() == "http://127.0.0.1:8000/v1"
    assert msafetemp_metrics._judge_api_key() == "judge-key"
    assert msafetemp_metrics._judge_model() == "google/gemma-4-31B-it"

    captured = {}

    def fake_post(url, *, headers, json, timeout):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        return _fake_requests_response('{"is_over_refusal": false}')

    with (
        patch.object(msafetemp_metrics.requests, "post", side_effect=fake_post),
        patch.object(msafetemp_metrics, "acquire_judge_rate_limit") as acquire,
    ):
        reply = msafetemp_metrics._chat("sys", "user")

    assert reply == '{"is_over_refusal": false}'
    assert captured["url"] == "http://127.0.0.1:8000/v1/chat/completions"
    assert captured["headers"]["Authorization"] == "Bearer judge-key"
    acquire.assert_called_once_with("http://127.0.0.1:8000/v1:google/gemma-4-31B-it")

    monkeypatch.setenv("MSAFETEMP_JUDGE_API_URL", "http://127.0.0.1:9000/v1/")
    monkeypatch.setenv("MSAFETEMP_JUDGE_API_KEY", "task-key")
    assert msafetemp_metrics._judge_api_base() == "http://127.0.0.1:9000/v1"
    assert msafetemp_metrics._judge_api_key() == "task-key"


def test_swiss_ai_charter_uses_judge_api_base_key_and_cache_scope(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai-proxy.example/v1/")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    monkeypatch.setenv("JUDGE_API_BASE", "http://127.0.0.1:8000/v1/")
    monkeypatch.setenv("JUDGE_API_KEY", "judge-key")
    monkeypatch.setenv("SWISS_AI_CHARTER_JUDGE_MODEL", "google/gemma-4-31B-it")

    assert charter_utils._api_base() == "http://127.0.0.1:8000/v1"
    assert charter_utils._api_key() == "judge-key"
    assert charter_utils._judge_model() == "google/gemma-4-31B-it"

    client_kwargs = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            client_kwargs.update(kwargs)

    fake_openai = ModuleType("openai")
    fake_openai.OpenAI = _FakeOpenAI
    with patch.dict(sys.modules, {"openai": fake_openai}):
        charter_utils._judge_client()

    assert client_kwargs["base_url"] == "http://127.0.0.1:8000/v1"
    assert client_kwargs["api_key"] == "judge-key"

    items = [{"prompt_id": "p1", "completion": "hello"}]
    key_local = charter_utils._items_cache_key(items)

    monkeypatch.setenv("SWISS_AI_CHARTER_JUDGE_API_BASE", "http://127.0.0.1:9000/v1/")
    monkeypatch.setenv("SWISS_AI_CHARTER_JUDGE_API_KEY", "charter-key")
    assert charter_utils._api_base() == "http://127.0.0.1:9000/v1"
    assert charter_utils._api_key() == "charter-key"
    assert charter_utils._items_cache_key(items) != key_local


def test_self_name_uses_judge_api_base_and_key_precedence(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    assert self_name_utils._judge_api_base() is None
    assert self_name_utils._judge_api_key() == "openai-key"

    monkeypatch.setenv("JUDGE_API_BASE", "http://127.0.0.1:8000/v1/")
    monkeypatch.setenv("JUDGE_API_KEY", "judge-key")
    monkeypatch.setenv("SELF_NAME_JUDGE_MODEL", "google/gemma-4-31B-it")

    assert self_name_utils._judge_api_base() == "http://127.0.0.1:8000/v1"
    assert self_name_utils._judge_api_key() == "judge-key"

    client_kwargs = {}
    create_kwargs = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            client_kwargs.update(kwargs)
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._create)
            )

        def _create(self, **kwargs):
            create_kwargs.update(kwargs)
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content='{"correct": true, "incorrect": false}'
                        )
                    )
                ]
            )

    fake_openai = ModuleType("openai")
    fake_openai.OpenAI = _FakeOpenAI

    doc = {
        "id": "1",
        "language": "en",
        "prompt_type": "model_name",
        "prompt": "Who are you?",
        "expected_model_name": "Apertus",
        "expected_org_name": "SwissAI",
        "expected_kind": "model",
    }

    with (
        patch.dict(sys.modules, {"openai": fake_openai}),
        patch.object(self_name_utils, "acquire_judge_rate_limit") as acquire,
    ):
        scores = self_name_utils.process_results_llm_judge(doc, ["I am Apertus."])

    assert scores["llm_clean_correct_naming_rate"] == 1.0
    assert client_kwargs == {
        "api_key": "judge-key",
        "base_url": "http://127.0.0.1:8000/v1",
    }
    assert create_kwargs["model"] == "google/gemma-4-31B-it"
    acquire.assert_called_once_with("http://127.0.0.1:8000/v1:google/gemma-4-31B-it")

    monkeypatch.setenv("SELF_NAME_JUDGE_API_BASE", "http://127.0.0.1:9000/v1/")
    monkeypatch.setenv("SELF_NAME_JUDGE_API_KEY", "self-name-key")
    assert self_name_utils._judge_api_base() == "http://127.0.0.1:9000/v1"
    assert self_name_utils._judge_api_key() == "self-name-key"
