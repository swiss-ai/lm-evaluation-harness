"""Tests for Multi-IF single-turn (`multi-if`). The 3-turn task has its own tests."""

import json
import logging
import math
from pathlib import Path

import pytest
from datasets import Dataset

from lm_eval.api.model import LM
from lm_eval.api.task import ConfigurableTask
from lm_eval.evaluator import evaluate
from lm_eval.tasks._yaml_loader import load_yaml


# Multi-IF's checkers need the `ifeval` extra, which the CPU test job doesn't install.
pytest.importorskip("langdetect")
pytest.importorskip("immutabledict")
pytest.importorskip("nltk")

from lm_eval.tasks.multi_if import utils


def _turn(content, ids, kwargs):
    return {
        "prompt": json.dumps({"role": "user", "content": content}),
        "ids": json.dumps(ids),
        # raw format: JSON list of JSON-encoded dicts, with null for unused args
        "kwargs": json.dumps([json.dumps(k) for k in kwargs]),
    }


def _raw_row(key, turns, language="English"):
    row = {"key": key, "language": language, "turns": None, "responses": None}
    for t in (1, 2, 3):
        turn = turns[t - 1] if t <= len(turns) else None
        row[f"turn_{t}_prompt"] = turn["prompt"] if turn else None
        row[f"turn_{t}_instruction_id_list"] = turn["ids"] if turn else None
        row[f"turn_{t}_kwargs"] = turn["kwargs"] if turn else None
    return row


# Instructions accumulate across turns, as in the real dataset.
T1 = _turn("Q1. Do not use commas.", ["punctuation:no_comma"], [{"end_phrase": None}])
T2 = _turn(
    "End with 'bye.'",
    ["punctuation:no_comma", "startend:end_checker"],
    [{"end_phrase": None}, {"end_phrase": "bye."}],
)
RAW_ROWS = [_raw_row("two", [T1, T2]), _raw_row("one", [T1])]


def _metric_list(yaml_name):
    """metric_list from the real task YAML, so the tests stay in sync with it."""
    return load_yaml(Path(utils.__file__).parent / yaml_name)["metric_list"]


def _docs(rows=RAW_ROWS):
    return list(utils.process_docs(Dataset.from_list(rows)))


# ---------------------------------------------------------------------------
# process_results
# ---------------------------------------------------------------------------


def test_result_keeps_original_metric_names():
    out = utils.process_results(_docs()[0], ["no commas here"])
    assert out["prompt_level_strict_acc"] is True
    assert out["inst_level_strict_acc"] == [True]


def test_only_turn_one_is_scored():
    # Turn 2 adds the end-phrase instruction; multi-if must not check it.
    out = utils.process_results(_docs()[0], ["no commas and no bye"])
    assert out["inst_level_strict_acc"] == [True]


def test_missing_reply_counts_as_failure():
    out = utils.process_results(_docs()[0], [None])
    assert out["prompt_level_strict_acc"] is False


def test_empty_kwargs_are_dropped_before_build_description():
    # "" means unset, as None does: the checker must not get relation="".
    inp = utils.InputExample(
        key=0,
        instruction_id_list=["length_constraints:number_sentences"],
        prompt="",
        kwargs=[{"num_sentences": 2, "relation": ""}],
    )
    utils.test_instruction_following_strict(inp, "One. Two. Three.")
    utils.test_instruction_following_loose(inp, "One. Two. Three.")


def test_overall_and_per_language_keys():
    out = utils.process_results(_docs()[0], ["no commas here"])
    assert out["overall"] == out["overall_english"]
    for lang in utils.LANGUAGES:
        if lang != "english":
            assert out[f"overall_{lang}"] is None


def test_every_result_has_every_repeat_metric():
    # Repeat scoring raises if a result lacks any metric in repeat_support.
    config = load_yaml(Path(utils.__file__).parent / "multi-if.yaml")
    for language in ("English", "French"):
        row = _raw_row("x", [T1], language=language)
        out = utils.process_results(_docs([row])[0], ["fine"])
        assert set(config["repeat_support"]) <= set(out)


def test_unknown_language_warns_and_is_left_out(caplog):
    row = _raw_row("x", [T1], language="Klingon")
    with caplog.at_level(logging.WARNING):
        out = utils.process_results(_docs([row])[0], ["fine"])
    assert "Klingon" in caplog.text
    assert out["overall"] is not None
    assert all(out[f"overall_{lang}"] is None for lang in utils.LANGUAGES)


def test_agg_overall_skips_other_languages():
    assert math.isnan(utils.agg_overall([None, None]))


def test_agg_overall_is_mean_of_four_aggregated_scores():
    items = [
        {
            "prompt_level_strict_acc": True,
            "inst_level_strict_acc": [True, True],
            "prompt_level_loose_acc": True,
            "inst_level_loose_acc": [True, True],
        },
        {
            "prompt_level_strict_acc": False,
            "inst_level_strict_acc": [True, False, False, False],
            "prompt_level_loose_acc": True,
            "inst_level_loose_acc": [True, True, True, True],
        },
    ]
    # strict: prompt 1/2, inst 3/6; loose: prompt 2/2, inst 6/6
    assert utils.agg_overall(items) == (0.5 + 0.5 + 1.0 + 1.0) / 4


def test_config_declares_repeat_support_for_every_metric():
    config = load_yaml(Path(utils.__file__).parent / "multi-if.yaml")
    declared = {m["metric"] for m in config["metric_list"]}
    assert set(config["repeat_support"]) == declared


# ---------------------------------------------------------------------------
# End to end through the evaluator
# ---------------------------------------------------------------------------


class _FakeLM(LM):
    """Replies "fine", which follows the no-comma instruction."""

    def __init__(self):
        super().__init__()
        self.prompts = []

    def loglikelihood(self, requests):
        raise NotImplementedError

    def loglikelihood_rolling(self, requests):
        raise NotImplementedError

    def generate_until(self, requests):
        prompts = [r.arguments[0] for r in requests]
        self.prompts.extend(prompts)
        return ["fine" for _ in prompts]


def _task(rows, **extra):
    class _LocalTask(ConfigurableTask):
        def download(self, *args, **kwargs):
            self.dataset = {"train": Dataset.from_list(rows)}

    return _LocalTask(
        config={
            **extra,
            "task": "multi-if-test",
            "output_type": "generate_until",
            "test_split": "train",
            "num_fewshot": 0,
            "process_docs": utils.process_docs,
            "process_results": utils.process_results,
            "doc_to_text": "prompt",
            "doc_to_target": 0,
            "generation_kwargs": {"until": [], "do_sample": False},
            "metric_list": _metric_list("multi-if.yaml"),
            "metadata": {"version": 1.0},
        }
    )


def test_task_end_to_end():
    lm = _FakeLM()
    results = evaluate(
        lm=lm, task_dict={"multi-if-test": _task(RAW_ROWS)}, bootstrap_iters=0
    )

    assert len(lm.prompts) == 2  # one generation per doc
    assert all(p.startswith("Q1.") for p in lm.prompts)  # turn-1 prompt only
    res = results["results"]["multi-if-test"]
    assert res["prompt_level_strict_acc,none"] == 1.0
    assert res["overall,none"] == res["overall_english,none"] == 1.0
    # a language with no docs reports NaN
    assert math.isnan(res["overall_french,none"])


def test_per_language_scores_only_use_that_language():
    # A French conversation the fake model fails (it never says "banane").
    fr = _turn("Q1 fr.", ["keywords:existence"], [{"keywords": ["banane"]}])
    rows = RAW_ROWS + [_raw_row("fr", [fr], language="French")]
    results = evaluate(
        lm=_FakeLM(), task_dict={"multi-if-test": _task(rows)}, bootstrap_iters=0
    )
    res = results["results"]["multi-if-test"]
    assert res["overall_english,none"] == 1.0  # 2 English convs, all pass
    assert res["overall_french,none"] == 0.0  # 1 French conv, fails
    # pooled: 2 of 3 convs and 2 of 3 instructions pass, strict and loose
    assert abs(res["overall,none"] - 2 / 3) < 1e-9


def test_repeat_scored_run_reports_every_metric():
    """With repeat scoring, every result must carry every repeat_support metric."""

    class _RepeatLM(_FakeLM):
        supports_repeat_scoring = True

    config = load_yaml(Path(utils.__file__).parent / "multi-if.yaml")
    fr = _turn("Q1 fr.", ["keywords:existence"], [{"keywords": ["banane"]}])
    rows = RAW_ROWS + [_raw_row("fr", [fr], language="French")]
    task = _task(
        rows,
        repeats=2,
        repeat_scoring={"enabled": True},
        repeat_support=config["repeat_support"],
    )
    results = evaluate(
        lm=_RepeatLM(), task_dict={"multi-if-test": task}, bootstrap_iters=0
    )
    res = results["results"]["multi-if-test"]
    assert res["overall_mean_repeats,none"] == pytest.approx(2 / 3)
    assert res["overall_english_mean_repeats,none"] == 1.0
    assert res["overall_french_mean_repeats,none"] == 0.0
    assert math.isnan(res["overall_hindi_mean_repeats,none"])
