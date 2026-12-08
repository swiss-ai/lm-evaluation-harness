import json
import math
from pathlib import Path

import pytest


pytest.importorskip("langdetect")

from lm_eval.tasks._yaml_loader import load_yaml
from lm_eval.tasks.multi_if_3turn import utils


TASK_DIR = Path(utils.__file__).parent


def _turn(instructions):
    """A turn whose instructions need no kwargs."""
    return {
        "prompt": "Write something.",
        "instruction_id_list": instructions,
        "kwargs": [json.dumps({}) for _ in instructions],
    }


def _doc(language, n_turns=3):
    turns = [_turn(["punctuation:no_comma"] * (n + 1)) for n in range(n_turns)]
    return {"key": 0, "language": language, "turns": turns}


GOOD, BAD = "no commas here", "a, b"


def _aggregate(results, metric):
    agg = utils.agg_overall if metric.startswith("overall") else utils.agg_turn_overall
    return agg([r[metric] for r in results])


def test_per_language_metrics_only_score_that_language():
    results = [
        utils.process_results(_doc("English"), [[GOOD, GOOD, GOOD]]),
        utils.process_results(_doc("French"), [[BAD, BAD, BAD]]),
    ]
    assert _aggregate(results, "turn1_overall") == 0.5
    assert _aggregate(results, "turn1_overall_english") == 1.0
    assert _aggregate(results, "turn1_overall_french") == 0.0
    assert _aggregate(results, "overall_english") == 1.0
    assert _aggregate(results, "overall_french") == 0.0
    assert math.isnan(_aggregate(results, "overall_hindi"))
    assert math.isnan(_aggregate(results, "turn2_overall_chinese"))


def test_per_language_turn_scores_differ_by_turn():
    results = [utils.process_results(_doc("Spanish"), [[GOOD, BAD, GOOD]])]
    assert _aggregate(results, "turn1_overall_spanish") == 1.0
    assert _aggregate(results, "turn2_overall_spanish") == 0.0
    assert _aggregate(results, "overall_spanish") == pytest.approx(2 / 3)


def test_per_language_skips_missing_third_turn():
    results = [
        utils.process_results(_doc("Italian", n_turns=2), [[GOOD, GOOD]]),
        utils.process_results(_doc("Italian"), [[BAD, BAD, BAD]]),
    ]
    assert _aggregate(results, "turn3_overall_italian") == 0.0
    assert _aggregate(results, "turn1_overall_italian") == 0.5


def test_every_doc_emits_every_metric():
    keys = set(utils.process_results(_doc("Russian"), [[GOOD, GOOD, GOOD]]))
    assert len(keys) == 4 + 4 * len(utils.LANGUAGES)
    other = set(utils.process_results(_doc("Hindi"), [[GOOD, GOOD, GOOD]]))
    assert keys == other


def test_config_declares_every_emitted_metric():
    for name in ("multi_if_3turn.yaml", "multi_if_3turn_half.yaml"):
        _check_config(load_yaml(TASK_DIR / name, resolve_func=False))


def _check_config(config):
    emitted = set(utils.process_results(_doc("Portuguese"), [[GOOD, GOOD, GOOD]]))
    declared = {m["metric"] for m in config["metric_list"]}
    assert declared == emitted
    assert set(config["repeat_support"]) == emitted
