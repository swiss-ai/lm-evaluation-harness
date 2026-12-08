"""Multi-IF, all three turns (facebookresearch/Multi-IF, metrics.py).

Each conversation is replayed turn by turn with the model's own earlier replies
fed back as assistant messages (task.MultiIF3TurnTask). Turn N's reply is
checked against turn N's instruction list, which in the dataset already
carries the instructions of the earlier turns. A turn with no prompt (56 rows
have no turn 3) is not generated and not scored, as upstream skips it.

Per turn, upstream's "overall" is the unweighted mean of four numbers pooled
over the conversations that have that turn: prompt-level strict, instruction-
level strict, prompt-level loose and instruction-level loose accuracy.
Upstream also reports it per language: turnN_overall_<language> and
overall_<language> are the same scores over that language's conversations.
The four accuracies are reported per turn as well (turnN_<accuracy>).
"""

from __future__ import annotations

import json
import math

from lm_eval.tasks.multi_if.utils import (
    InputExample,
    test_instruction_following_loose,
    test_instruction_following_strict,
)


TURNS = (1, 2, 3)
# The dataset's languages, lowercased for the metric names.
LANGUAGES = (
    "english",
    "french",
    "hindi",
    "portuguese",
    "spanish",
    "russian",
    "italian",
    "chinese",
)


# Per-turn metric name -> (score field, pooled over instructions).
ACCURACIES = {
    "prompt_level_strict_acc": ("prompt_strict", False),
    "inst_level_strict_acc": ("inst_strict", True),
    "prompt_level_loose_acc": ("prompt_loose", False),
    "inst_level_loose_acc": ("inst_loose", True),
}


def _missing(value) -> bool:
    return value is None or value == "None" or len(str(value)) == 0


def process_docs(dataset):
    def turn(doc, n):
        if _missing(doc[f"turn_{n}_prompt"]):
            return None
        return {
            "prompt": json.loads(doc[f"turn_{n}_prompt"])["content"],
            "instruction_id_list": json.loads(doc[f"turn_{n}_instruction_id_list"]),
            # Kept as JSON strings: Arrow would merge the per-instruction dicts
            # into one struct type across rows.
            "kwargs": list(json.loads(doc[f"turn_{n}_kwargs"])),
        }

    def to_doc(doc):
        turns = []
        for n in TURNS:
            t = turn(doc, n)
            if t is None:
                break  # a later turn without its predecessor can't be replayed
            turns.append(t)
        return {"key": doc["key"], "language": doc["language"], "turns": turns}

    return dataset.map(to_doc, remove_columns=dataset.column_names)


HALF_SEED = 1234


def process_docs_half(dataset):
    """A fixed half of each language (multi_if_3turn_half).

    The dataset is sorted by language, so --limit would drop whole languages.
    Each language's rows are shuffled with HALF_SEED and the first floor(n/2)
    kept, in dataset order, so the language mix is the full set's and every
    model gets the same conversations.
    """
    import random

    by_language = {}
    for index, language in enumerate(dataset["language"]):
        by_language.setdefault(language, []).append(index)
    keep = []
    for language in sorted(by_language):
        rows = by_language[language]
        rng = random.Random(f"{HALF_SEED}:{language}")
        keep.extend(rng.sample(rows, len(rows) // 2))
    return process_docs(dataset.select(sorted(keep)))


def _score_turn(spec, response):
    inp = InputExample(
        key=0,
        instruction_id_list=spec["instruction_id_list"],
        prompt=spec["prompt"],
        kwargs=[json.loads(kw) for kw in spec["kwargs"]],
    )
    strict = test_instruction_following_strict(inp, response)
    loose = test_instruction_following_loose(inp, response)
    return {
        "prompt_strict": bool(strict.follow_all_instructions),
        "prompt_loose": bool(loose.follow_all_instructions),
        "inst_strict": [bool(x) for x in strict.follow_instruction_list],
        "inst_loose": [bool(x) for x in loose.follow_instruction_list],
    }


def process_results(doc, results):
    # multi_turn_generate hands over [[reply_1, reply_2, ...]].
    if len(results) == 1 and isinstance(results[0], list):
        results = results[0]
    if isinstance(results, str):
        results = [results]
    scores = {}
    for n in TURNS:
        if n <= len(doc["turns"]):
            response = results[n - 1] if n - 1 < len(results) else ""
            scores[n] = _score_turn(doc["turns"][n - 1], response or "")
        else:
            scores[n] = None
    out = {f"turn{n}_overall": scores[n] for n in TURNS}
    for n in TURNS:
        for metric in ACCURACIES:
            out[f"turn{n}_{metric}"] = scores[n]
    out["overall"] = [scores[n] for n in TURNS]
    # Every doc emits every language's metrics, None outside its own language,
    # so each metric has one item per doc, as the turn metrics do; the
    # aggregations skip the Nones.
    language = doc["language"].lower()
    for lang in LANGUAGES:
        own = lang == language
        for n in TURNS:
            out[f"turn{n}_overall_{lang}"] = scores[n] if own else None
        out[f"overall_{lang}"] = [scores[n] if own else None for n in TURNS]
    return out


def _overall(items) -> float:
    """Upstream turn_N_all_languages_overall over the conversations that have turn N."""
    items = [i for i in items if i is not None]
    if not items:
        return math.nan
    inst_strict = [x for i in items for x in i["inst_strict"]]
    inst_loose = [x for i in items for x in i["inst_loose"]]
    parts = [
        sum(i["prompt_strict"] for i in items) / len(items),
        sum(inst_strict) / len(inst_strict) if inst_strict else math.nan,
        sum(i["prompt_loose"] for i in items) / len(items),
        sum(inst_loose) / len(inst_loose) if inst_loose else math.nan,
    ]
    return sum(parts) / len(parts)


def agg_turn_overall(items) -> float:
    return _overall(items)


def agg_overall(items) -> float:
    """Mean of the three turns' overall scores."""
    per_turn = [_overall([item[n - 1] for item in items]) for n in TURNS]
    per_turn = [s for s in per_turn if not math.isnan(s)]
    return sum(per_turn) / len(per_turn) if per_turn else math.nan


def _accuracy(items, metric) -> float:
    """One of the four accuracies over the conversations that have the turn."""
    field, per_instruction = ACCURACIES[metric]
    items = [i for i in items if i is not None]
    values = (
        [x for i in items for x in i[field]]
        if per_instruction
        else [i[field] for i in items]
    )
    return sum(values) / len(values) if values else math.nan


def agg_prompt_level_strict_acc(items) -> float:
    return _accuracy(items, "prompt_level_strict_acc")


def agg_inst_level_strict_acc(items) -> float:
    return _accuracy(items, "inst_level_strict_acc")


def agg_prompt_level_loose_acc(items) -> float:
    return _accuracy(items, "prompt_level_loose_acc")


def agg_inst_level_loose_acc(items) -> float:
    return _accuracy(items, "inst_level_loose_acc")
