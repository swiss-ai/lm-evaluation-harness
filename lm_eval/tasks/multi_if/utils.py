import dataclasses
import json
import logging
import math

from datasets import Dataset

from lm_eval.tasks.multi_if import instructions_registry


eval_logger = logging.getLogger(__name__)

# The dataset's languages, lowercased for the per-language metric names.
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
_warned_languages = set()


def doc_language(doc):
    """The doc's language as in LANGUAGES. Warns once for any other language:
    its conversations count in the pooled scores but in no per-language one."""
    language = doc["language"].lower()
    if language not in LANGUAGES and language not in _warned_languages:
        _warned_languages.add(language)
        eval_logger.warning(
            "Multi-IF: language %r is not one of %s; its conversations are "
            "left out of every per-language score.",
            doc["language"],
            ", ".join(LANGUAGES),
        )
    return language


@dataclasses.dataclass
class InputExample:
    key: int
    instruction_id_list: list[str]
    prompt: str
    kwargs: list[dict[str, str | int | None]]


@dataclasses.dataclass
class OutputExample:
    instruction_id_list: list[str]
    prompt: str
    response: str
    follow_all_instructions: bool
    follow_instruction_list: list[bool]


def test_instruction_following_strict(
    inp,
    response,
):
    """Tests response to see if instructions are followed."""
    instruction_list = inp.instruction_id_list
    is_following_list = []

    for index, instruction_id in enumerate(instruction_list):
        instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)

        # Remove None values from kwargs to avoid unexpected keyword argument errors in build_description method.
        kwargs = {k: v for k, v in inp.kwargs[index].items() if v}
        instruction.build_description(**kwargs)
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=inp.prompt)

        if response.strip() and instruction.check_following(response):
            is_following_list.append(True)
        else:
            is_following_list.append(False)

    return OutputExample(
        instruction_id_list=inp.instruction_id_list,
        prompt=inp.prompt,
        response=response,
        follow_all_instructions=all(is_following_list),
        follow_instruction_list=is_following_list,
    )


def test_instruction_following_loose(
    inp,
    response,
):
    """Tests response for an upper bound for following instructions."""
    r = response.split("\n")
    response_remove_first = "\n".join(r[1:]).strip()
    response_remove_last = "\n".join(r[:-1]).strip()
    response_remove_both = "\n".join(r[1:-1]).strip()
    revised_response = response.replace("*", "")
    revised_response_remove_first = response_remove_first.replace("*", "")
    revised_response_remove_last = response_remove_last.replace("*", "")
    revised_response_remove_both = response_remove_both.replace("*", "")
    all_responses = [
        response,
        revised_response,
        response_remove_first,
        response_remove_last,
        response_remove_both,
        revised_response_remove_first,
        revised_response_remove_last,
        revised_response_remove_both,
    ]
    instruction_list = inp.instruction_id_list
    is_following_list = []

    for index, instruction_id in enumerate(instruction_list):
        instruction_cls = instructions_registry.INSTRUCTION_DICT[instruction_id]
        instruction = instruction_cls(instruction_id)

        # Remove None values from kwargs to avoid unexpected keyword argument errors in build_description method.
        kwargs = {k: v for k, v in inp.kwargs[index].items() if v}
        instruction.build_description(**kwargs)
        args = instruction.get_instruction_args()
        if args and "prompt" in args:
            instruction.build_description(prompt=inp.prompt)

        is_following = False
        for r in all_responses:
            if r.strip() and instruction.check_following(r):
                is_following = True
                break

        is_following_list.append(is_following)

    return OutputExample(
        instruction_id_list=inp.instruction_id_list,
        prompt=inp.prompt,
        response=response,
        follow_all_instructions=all(is_following_list),
        follow_instruction_list=is_following_list,
    )


def process_docs(dataset):
    processed_dataset = []
    for doc in dataset:
        turn1 = json.loads(doc["turn_1_prompt"])
        kwargs = json.loads(doc["turn_1_kwargs"])
        json_kwargs = []
        for kwarg in kwargs:
            json_kwargs.append(json.loads(kwarg))
        processed_doc = {
            "key": doc["key"],
            "language": doc["language"],
            "instruction_id_list": json.loads(doc["turn_1_instruction_id_list"]),
            "prompt": turn1["content"],
            "kwargs": json_kwargs,
        }
        processed_dataset.append(processed_doc)
    return Dataset.from_generator(lambda: (doc for doc in processed_dataset))


def process_results(doc, results):
    inp = InputExample(
        key=doc["key"],
        instruction_id_list=doc["instruction_id_list"],
        prompt=doc["prompt"],
        kwargs=doc["kwargs"],
    )
    response = results[0] or ""

    out_strict = test_instruction_following_strict(inp, response)
    out_loose = test_instruction_following_loose(inp, response)

    scores = {
        "prompt_level_strict_acc": out_strict.follow_all_instructions,
        "inst_level_strict_acc": out_strict.follow_instruction_list,
        "prompt_level_loose_acc": out_loose.follow_all_instructions,
        "inst_level_loose_acc": out_loose.follow_instruction_list,
    }
    # `overall` carries the 4 raw scores; agg_overall averages them after
    # aggregation, as in the paper. Every doc returns every language's
    # `overall_<language>`, None outside its own language, so each metric has
    # one item per doc (as repeat scoring requires); agg_overall skips Nones.
    language = doc_language(doc)
    out = {**scores, "overall": scores}
    for lang in LANGUAGES:
        out[f"overall_{lang}"] = scores if lang == language else None
    return out


def agg_inst_level_acc(items):
    flat_items = [item for sublist in items for item in sublist]
    inst_level_acc = sum(flat_items) / len(flat_items)
    return inst_level_acc


def agg_overall(items):
    """Paper headline: mean of the 4 aggregated accuracies. NaN if no doc has
    the score (a language with no conversations in the run)."""
    items = [x for x in items if x is not None]
    if not items:
        return math.nan
    return (
        sum(x["prompt_level_strict_acc"] for x in items) / len(items)
        + agg_inst_level_acc([x["inst_level_strict_acc"] for x in items])
        + sum(x["prompt_level_loose_acc"] for x in items) / len(items)
        + agg_inst_level_acc([x["inst_level_loose_acc"] for x in items])
    ) / 4
