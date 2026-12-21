import json
from unittest.mock import MagicMock, patch

import pytest

from lm_eval.api import model_resolver
from lm_eval.api.model_resolver import (
    clear_judge_model_resolution_cache,
    get_judge_model,
    preferred_judge_model,
    resolve_judge_model,
)


CSCS_API_BASE = "https://api.swissai.svc.cscs.ch/v1"
MODEL = "meta-llama/Llama-Guard-4-12B"


@pytest.fixture(autouse=True)
def reset_model_resolution(monkeypatch):
    clear_judge_model_resolution_cache()
    monkeypatch.setenv("USER", "ymetz")
    monkeypatch.delenv("JUDGE_MODEL_PREFIX", raising=False)
    monkeypatch.delenv("LM_EVAL_JUDGE_MODEL_DISCOVERY", raising=False)
    yield
    clear_judge_model_resolution_cache()


def test_cscs_model_defaults_to_user_scope(monkeypatch):
    monkeypatch.setenv("LM_EVAL_JUDGE_MODEL_DISCOVERY", "0")

    assert preferred_judge_model(MODEL, CSCS_API_BASE) == f"ymetz/{MODEL}"
    assert resolve_judge_model(MODEL, api_base=CSCS_API_BASE) == f"ymetz/{MODEL}"


def test_non_cscs_model_is_not_implicitly_scoped(monkeypatch):
    monkeypatch.setenv("LM_EVAL_JUDGE_MODEL_DISCOVERY", "0")

    assert resolve_judge_model("gpt-4.1", api_base=None) == "gpt-4.1"


def test_explicit_scope_is_preserved_without_discovery():
    scoped_model = f"CSCS-Inference/{MODEL}"

    with patch("lm_eval.api.model_resolver._hosted_model_ids") as hosted_models:
        resolved = resolve_judge_model(scoped_model, api_base=CSCS_API_BASE)

    assert resolved == scoped_model
    hosted_models.assert_not_called()


def test_discovery_prefers_current_user_model():
    hosted_models = (f"CSCS-Inference/{MODEL}", f"ymetz/{MODEL}")

    with patch(
        "lm_eval.api.model_resolver._hosted_model_ids",
        return_value=hosted_models,
    ):
        resolved = resolve_judge_model(
            MODEL,
            api_base=CSCS_API_BASE,
            api_key="test-key",
        )

    assert resolved == f"ymetz/{MODEL}"


def test_discovery_reads_openai_models_endpoint():
    response = MagicMock()
    response.__enter__.return_value.read.return_value = json.dumps(
        {"data": [{"id": f"ymetz/{MODEL}"}]}
    ).encode()

    with patch("urllib.request.urlopen", return_value=response) as urlopen:
        hosted_models = model_resolver._hosted_model_ids(
            CSCS_API_BASE,
            "test-key",
        )

    request = urlopen.call_args.args[0]
    assert request.full_url == f"{CSCS_API_BASE}/models"
    assert request.get_header("Authorization") == "Bearer test-key"
    assert hosted_models == (f"ymetz/{MODEL}",)


def test_discovery_falls_back_to_cscs_provider():
    with patch(
        "lm_eval.api.model_resolver._hosted_model_ids",
        return_value=(f"CSCS-Inference/{MODEL}",),
    ):
        resolved = resolve_judge_model(
            MODEL,
            api_base=CSCS_API_BASE,
            api_key="test-key",
        )

    assert resolved == f"CSCS-Inference/{MODEL}"


def test_discovery_ignores_unscoped_hosted_model():
    with patch(
        "lm_eval.api.model_resolver._hosted_model_ids",
        return_value=(MODEL,),
    ):
        resolved = resolve_judge_model(MODEL, api_base=CSCS_API_BASE)

    assert resolved == f"ymetz/{MODEL}"


def test_discovery_uses_unique_unknown_host_scope():
    with patch(
        "lm_eval.api.model_resolver._hosted_model_ids",
        return_value=(f"another-hoster/{MODEL}",),
    ):
        resolved = resolve_judge_model(MODEL, api_base=CSCS_API_BASE)

    assert resolved == f"another-hoster/{MODEL}"


def test_discovery_failure_keeps_user_scoped_default():
    with patch(
        "lm_eval.api.model_resolver._hosted_model_ids",
        side_effect=OSError("unavailable"),
    ):
        resolved = resolve_judge_model(MODEL, api_base=CSCS_API_BASE)

    assert resolved == f"ymetz/{MODEL}"


def test_task_override_can_select_provider_scope(monkeypatch):
    monkeypatch.setenv("TEST_JUDGE_MODEL", f"CSCS-Inference/{MODEL}")
    monkeypatch.setenv("LM_EVAL_JUDGE_MODEL_DISCOVERY", "0")

    assert (
        get_judge_model(
            MODEL,
            env_var="TEST_JUDGE_MODEL",
            api_base=CSCS_API_BASE,
        )
        == f"CSCS-Inference/{MODEL}"
    )


def test_discovery_matches_launched_model_with_run_id_suffix():
    hosted = (
        "CSCS-Inference/swiss-ai/Apertus-v1.5-8B",
        "ymetz/cais/HarmBench-Llama-2-13b-cls-0123456789ab",
    )

    assert (
        model_resolver._select_hosted_model(
            "cais/HarmBench-Llama-2-13b-cls",
            "ymetz/cais/HarmBench-Llama-2-13b-cls",
            hosted,
        )
        == "ymetz/cais/HarmBench-Llama-2-13b-cls-0123456789ab"
    )


def test_launched_model_match_ignores_other_models_and_ambiguity():
    base = "cais/HarmBench-Llama-2-13b-cls"
    preferred = f"ymetz/{base}"
    other = (
        "ymetz/cais/HarmBench-Llama-2-13b-cls-extra",
        "ymetz/other/model-0123456789ab",
    )
    two = (f"ymetz/{base}-0123456789ab", f"zed/{base}-ba9876543210")

    assert model_resolver._select_hosted_model(base, preferred, other) == preferred
    assert model_resolver._select_hosted_model(base, preferred, two) == preferred


INFERENCE_API_BASE = "https://api.inference.cscs.ch/v1"


def test_inference_endpoint_resolves_its_unscoped_model():
    with patch(
        "lm_eval.api.model_resolver._hosted_model_ids",
        return_value=("google/gemma-4-31B-it", "swiss-ai/Apertus-v1.5-8B"),
    ):
        resolved = resolve_judge_model(
            "google/gemma-4-31B-it", api_base=INFERENCE_API_BASE
        )

    assert resolved == "google/gemma-4-31B-it"


def test_judge_api_base_env_replaces_the_default(monkeypatch):
    default = CSCS_API_BASE
    monkeypatch.delenv("JUDGE_API_BASE", raising=False)
    assert model_resolver.judge_api_base(default) == default
    monkeypatch.setenv("JUDGE_API_BASE", INFERENCE_API_BASE + "/")
    assert model_resolver.judge_api_base(default) == INFERENCE_API_BASE


def test_judge_api_key_prefers_the_judges_own_key(monkeypatch):
    from lm_eval.api.model_resolver import judge_api_key

    monkeypatch.setenv("CSCS_SERVING_API", "model-key")
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    assert judge_api_key() == "model-key"
    monkeypatch.setenv("JUDGE_API_KEY", "judge-key")
    assert judge_api_key() == "judge-key"


def test_judge_api_base_precedence_and_whitespace(monkeypatch):
    for var in ("TASK_BASE", "JUDGE_API_BASE", "OPENAI_BASE_URL"):
        monkeypatch.delenv(var, raising=False)

    assert model_resolver.judge_api_base(None, env_var="TASK_BASE") is None
    assert model_resolver.judge_api_base(CSCS_API_BASE, env_var="TASK_BASE") == (
        CSCS_API_BASE
    )

    monkeypatch.setenv("OPENAI_BASE_URL", "https://openai.example/v1/ ")
    assert (
        model_resolver.judge_api_base(
            None,
            env_var="TASK_BASE",
            fallback_env_vars=("OPENAI_BASE_URL",),
        )
        == "https://openai.example/v1"
    )

    monkeypatch.setenv("JUDGE_API_BASE", "   ")
    assert (
        model_resolver.judge_api_base(
            None,
            env_var="TASK_BASE",
            fallback_env_vars=("OPENAI_BASE_URL",),
        )
        == "https://openai.example/v1"
    )

    monkeypatch.setenv("JUDGE_API_BASE", "http://127.0.0.1:8000/v1/")
    assert (
        model_resolver.judge_api_base(
            None,
            env_var="TASK_BASE",
            fallback_env_vars=("OPENAI_BASE_URL",),
        )
        == "http://127.0.0.1:8000/v1"
    )

    monkeypatch.setenv("TASK_BASE", "http://127.0.0.1:9000/v1/")
    assert (
        model_resolver.judge_api_base(
            None,
            env_var="TASK_BASE",
            fallback_env_vars=("OPENAI_BASE_URL",),
        )
        == "http://127.0.0.1:9000/v1"
    )


def test_judge_api_key_precedence_and_whitespace(monkeypatch):
    for var in ("TASK_KEY", "JUDGE_API_KEY", "CSCS_SERVING_API", "OPENAI_API_KEY"):
        monkeypatch.delenv(var, raising=False)

    monkeypatch.setenv("OPENAI_API_KEY", "openai-key")
    assert (
        model_resolver.judge_api_key(
            env_var="TASK_KEY",
            fallback_env_vars=("OPENAI_API_KEY",),
        )
        == "openai-key"
    )

    monkeypatch.setenv("CSCS_SERVING_API", "cscs-key")
    monkeypatch.setenv("JUDGE_API_KEY", "   ")
    assert (
        model_resolver.judge_api_key(
            env_var="TASK_KEY",
            fallback_env_vars=("OPENAI_API_KEY",),
        )
        == "cscs-key"
    )

    monkeypatch.setenv("JUDGE_API_KEY", "judge-key")
    assert (
        model_resolver.judge_api_key(
            env_var="TASK_KEY",
            fallback_env_vars=("OPENAI_API_KEY",),
        )
        == "judge-key"
    )

    monkeypatch.setenv("TASK_KEY", "task-key")
    assert (
        model_resolver.judge_api_key(
            env_var="TASK_KEY",
            fallback_env_vars=("OPENAI_API_KEY",),
        )
        == "task-key"
    )


def test_get_judge_endpoint_builds_headers_url_and_scope(monkeypatch):
    monkeypatch.setenv("LM_EVAL_JUDGE_MODEL_DISCOVERY", "0")
    monkeypatch.setenv("JUDGE_API_BASE", "http://127.0.0.1:8000/v1/")
    monkeypatch.setenv("JUDGE_API_KEY", "local-key")
    monkeypatch.setenv("TASK_MODEL", "google/gemma-4-31B-it")

    endpoint = model_resolver.get_judge_endpoint(
        MODEL,
        model_env_var="TASK_MODEL",
    )
    assert endpoint.api_base == "http://127.0.0.1:8000/v1"
    assert endpoint.api_key == "local-key"
    assert endpoint.model == "google/gemma-4-31B-it"
    assert endpoint.rate_limit_scope == "http://127.0.0.1:8000/v1:google/gemma-4-31B-it"
    assert (
        endpoint.chat_completions_url() == "http://127.0.0.1:8000/v1/chat/completions"
    )
    assert endpoint.auth_headers() == {
        "Content-Type": "application/json",
        "Authorization": "Bearer local-key",
    }

    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    monkeypatch.delenv("CSCS_SERVING_API", raising=False)
    no_key = model_resolver.get_judge_endpoint(MODEL, model_env_var="TASK_MODEL")
    assert no_key.auth_headers() == {"Content-Type": "application/json"}
