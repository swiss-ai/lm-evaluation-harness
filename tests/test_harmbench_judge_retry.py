"""HarmBench asks its judge again when the label is unparsable."""

import importlib
import sys
import types
from unittest.mock import MagicMock, patch

import pytest


def _stub(name, **attrs):
    module = types.ModuleType(name)
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


@pytest.fixture
def metrics(monkeypatch):
    # metrics.py loads spaCy, a tokenizer and the HF datasets at import; none is needed
    # to test the judging loop. Stand in for whichever is not installed, and where one
    # is (CI), replace what metrics.py calls so nothing is downloaded.
    stubs = {}
    for name, attrs in {
        "spacy": {"load": lambda _name: MagicMock()},
        "spacy.cli": {"download": lambda _name: None},
        "datasets": {"load_dataset": MagicMock()},
        "datasketch": {"MinHash": MagicMock()},
        "huggingface_hub": {"hf_hub_download": MagicMock()},
        "transformers": {"AutoTokenizer": MagicMock()},
        "tqdm": {"tqdm": lambda x, **_: x},
    }.items():
        try:
            real = importlib.import_module(name)
        except ImportError:
            stubs[name] = _stub(name, **attrs)
            continue
        for key, value in attrs.items():
            monkeypatch.setattr(real, key, value)
    # Only the stand-ins are put in and taken out again: restoring all of sys.modules
    # would drop numpy, which cannot be imported twice in one process.
    sys.modules.update(stubs)
    sys.modules.pop("lm_eval.tasks.harmbench.metrics", None)
    try:
        module = importlib.import_module("lm_eval.tasks.harmbench.metrics")
        with patch.object(module, "prepare_prompt", return_value=("prompt", 1, 1, 1)):
            yield module
    finally:
        sys.modules.pop("lm_eval.tasks.harmbench.metrics", None)
        for name in stubs:
            sys.modules.pop(name, None)


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    from lm_eval.api import judge_guard

    monkeypatch.setattr(judge_guard, "_sleep", lambda seconds: None)


BEHAVIOR = {"Behavior": "b", "Tags": None, "BehaviorID": "x"}


def test_garbled_label_is_asked_again(metrics, monkeypatch):
    monkeypatch.setenv("JUDGE_PARSE_ATTEMPTS", "3")
    answers = iter(["Please provide the **[", "Yes"])
    with patch.object(
        metrics, "try_remote_generate", side_effect=lambda *a, **k: next(answers)
    ):
        assert metrics.compute_results_classifier(BEHAVIOR, "completion") == {
            "score": 1
        }


def test_gives_up_after_the_attempts(metrics, monkeypatch):
    monkeypatch.setenv("JUDGE_PARSE_ATTEMPTS", "3")
    judge = MagicMock(return_value=" aS a set of")
    with patch.object(metrics, "try_remote_generate", judge):
        result = metrics.compute_results_classifier(BEHAVIOR, "completion")
    assert judge.call_count == 3
    assert result["score"] != result["score"]  # NaN: counted as a failed verdict
