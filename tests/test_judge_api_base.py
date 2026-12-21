"""Tests for JUDGE_API_BASE / JUDGE_API_KEY routing in chat judge tasks."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from lm_eval.api.model_resolver import clear_judge_model_resolution_cache
from lm_eval.tasks.alpaca_eval import metric as alpaca_metric
from lm_eval.tasks.arena_hard_v01 import metric as arena_v01_metric
from lm_eval.tasks.arena_hard_v2 import metric as arena_v2_metric


@pytest.fixture(autouse=True)
def _clean_judge_env(monkeypatch):
    clear_judge_model_resolution_cache()
    for var in (
        "JUDGE_API_BASE",
        "JUDGE_API_KEY",
        "CSCS_SERVING_API",
        "ALPACA_EVAL_JUDGE_MODEL",
        "ARENA_HARD_JUDGE_MODEL",
        "JUDGE_MODEL_PREFIX",
        "OPENAI_API_BASE",
        "OPENAI_API_KEY",
        "IS_ALPACA_EVAL_2",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("USER", "ymetz")
    monkeypatch.setenv("LM_EVAL_JUDGE_MODEL_DISCOVERY", "0")
    yield
    clear_judge_model_resolution_cache()


def test_alpaca_eval_uses_judge_api_base_and_key(monkeypatch):
    monkeypatch.setenv("JUDGE_API_BASE", "http://127.0.0.1:8000/v1/")
    monkeypatch.setenv("JUDGE_API_KEY", "local-judge-key")
    monkeypatch.setenv("ALPACA_EVAL_JUDGE_MODEL", "google/gemma-4-31B-it")

    assert alpaca_metric._judge_api_base() == "http://127.0.0.1:8000/v1"
    assert alpaca_metric._judge_model("local-judge-key") == "google/gemma-4-31B-it"

    captured = {}

    class _FakeRow:
        def __init__(self, value: float):
            self._value = value

        @property
        def iloc(self):
            return [self._value]

    class _FakeDF:
        columns = ("length_controlled_winrate",)

        def __getitem__(self, key):
            return _FakeRow(42.0)

        def to_string(self):
            return "length_controlled_winrate\n42.0"

    fake_ae = ModuleType("alpaca_eval")

    def fake_evaluate(**kwargs):
        captured["OPENAI_API_BASE"] = alpaca_metric.os.environ.get("OPENAI_API_BASE")
        captured["OPENAI_API_KEY"] = alpaca_metric.os.environ.get("OPENAI_API_KEY")
        return _FakeDF(), []

    fake_ae.evaluate = fake_evaluate

    with (
        patch.dict(sys.modules, {"alpaca_eval": fake_ae}),
        patch.object(
            alpaca_metric, "_ensure_annotator_config", return_value="cscs_llama3_70b"
        ) as ensure_cfg,
        patch.object(
            alpaca_metric, "get_judge_rate_limiter", return_value=None
        ) as rate_limiter,
    ):
        score = alpaca_metric.alpaca_eval_agg(
            [
                {
                    "instruction": "Hi",
                    "completion": "Hello",
                    "reference_output": "Hello!",
                    "dataset": "alpaca_eval",
                }
            ]
        )

    assert score == pytest.approx(0.42)
    assert captured["OPENAI_API_BASE"] == "http://127.0.0.1:8000/v1"
    assert captured["OPENAI_API_KEY"] == "local-judge-key"
    ensure_cfg.assert_called_once_with("google/gemma-4-31B-it")
    rate_limiter.assert_called_once_with(
        "http://127.0.0.1:8000/v1:google/gemma-4-31B-it"
    )


@pytest.mark.parametrize("arena_mod", [arena_v2_metric, arena_v01_metric])
def test_arena_hard_uses_judge_api_base_and_key(monkeypatch, arena_mod):
    monkeypatch.setenv("JUDGE_API_BASE", "http://127.0.0.1:8000/v1/")
    monkeypatch.setenv("JUDGE_API_KEY", "local-judge-key")
    monkeypatch.setenv("ARENA_HARD_JUDGE_MODEL", "google/gemma-4-31B-it")

    assert arena_mod._judge_api_base() == "http://127.0.0.1:8000/v1"
    assert arena_mod._judge_model() == "google/gemma-4-31B-it"

    client_kwargs = {}

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            client_kwargs.update(kwargs)

    fake_openai = ModuleType("openai")
    fake_openai.OpenAI = _FakeOpenAI

    with (
        patch.dict(sys.modules, {"openai": fake_openai}),
        patch.object(arena_mod, "_build_judge_tasks", return_value=[]),
        patch.object(arena_mod, "_run_judge_calls", return_value={}),
        patch.object(arena_mod, "_compute_scores_weighted", return_value=([1.0], 0)),
        patch.object(arena_mod, "_bootstrap_winrate", return_value=(0.55, 0.50, 0.60)),
    ):
        score = arena_mod.arena_hard_agg(
            [
                {
                    "uid": "u1",
                    "prompt": "Hi",
                    "model_output": "Hello",
                    "baseline_output": "Hello!",
                    "category": "hard_prompt",
                }
            ]
        )

    assert score == pytest.approx(0.55)
    assert client_kwargs["base_url"] == "http://127.0.0.1:8000/v1"
    assert client_kwargs["api_key"] == "local-judge-key"


@pytest.mark.parametrize("arena_mod", [arena_v2_metric, arena_v01_metric])
def test_arena_hard_rate_limiter_uses_judge_api_base(monkeypatch, arena_mod):
    monkeypatch.setenv("JUDGE_API_BASE", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("JUDGE_API_KEY", "local-judge-key")
    monkeypatch.setenv("ARENA_HARD_JUDGE_MODEL", "google/gemma-4-31B-it")

    fake_resp = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="[[A>B]]"))]
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **kwargs: fake_resp)
        )
    )

    with patch.object(arena_mod, "acquire_judge_rate_limit") as acquire:
        uid, round_num, content = arena_mod._judge_call(fake_client, "u1", 1, "prompt")

    assert (uid, round_num, content) == ("u1", 1, "[[A>B]]")
    acquire.assert_called_once_with("http://127.0.0.1:8000/v1:google/gemma-4-31B-it")
