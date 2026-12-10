from pathlib import Path

import pytest

from lm_eval.tasks._yaml_loader import load_yaml


FLAN_HELD_IN_CONFIG = (
    Path(__file__).parents[1]
    / "lm_eval"
    / "tasks"
    / "benchmarks"
    / "flan"
    / "flan_held_in.yaml"
)


def test_rte_prompt_names_match_aliases():
    """Every RTE prompt has the unique task name implied by its alias."""
    config = load_yaml(FLAN_HELD_IN_CONFIG, resolve_func=False)
    rte_group = next(item for item in config["task"] if item.get("group") == "rte_flan")
    aliases = [item["task_alias"] for item in rte_group["task"]]
    task_names = [item["task"] for item in rte_group["task"]]

    assert aliases == [f"prompt-{index}" for index in range(9)]
    assert task_names == [f"rte_{alias}" for alias in aliases]


def test_inline_groups_define_dataset_and_reported_metric():
    """Each inline group names its dataset and aggregates a metric its tasks report.

    The member tasks are inline, so nothing else supplies a dataset, and the
    template makes them generation tasks that report exact_match, not acc.
    """
    config = load_yaml(FLAN_HELD_IN_CONFIG, resolve_func=False)
    for group in config["task"]:
        assert group.get("dataset_path"), group["group"]
        metrics = [m["metric"] for m in group["aggregate_metric_list"]]
        assert metrics == ["exact_match"], group["group"]


def test_inline_task_include_resolves_against_group_dir(tmp_path):
    from lm_eval.tasks._factory import _resolve_inline_include

    (tmp_path / "_template_yaml").write_text(
        "output_type: generate_until\ntest_split: null\n"
    )
    item = {"task": "t", "include": "_template_yaml", "test_split": "test"}
    cfg = _resolve_inline_include(item, tmp_path, "g")
    assert cfg == {"task": "t", "output_type": "generate_until", "test_split": "test"}
    assert "include" in item  # the caller's dict is left alone


def test_inline_task_include_without_group_file_is_an_error():
    from lm_eval.tasks._factory import _resolve_inline_include

    with pytest.raises(ValueError, match="no YAML file"):
        _resolve_inline_include({"task": "t", "include": "x.yaml"}, None, "g")
