import csv
import io
import zipfile

import datasets
import pytest

from lm_eval.filters.extraction import RegexFilter
from lm_eval.tasks import TaskManager
from lm_eval.tasks.llmjp.jemhopqa import utils as jemhopqa_utils
from lm_eval.tasks.llmjp.jgpqa import utils as jgpqa_utils
from lm_eval.tasks.llmjp.jmmlu import utils as jmmlu_utils


EXPECTED_TASKS = (
    "llmjp_jamcqa",
    "llmjp_jemhopqa",
    "llmjp_jgpqa_diamond",
    "llmjp_jgpqa_extended",
    "llmjp_jgpqa_main",
    "llmjp_jmmlu",
)


def test_llmjp_tasks_registered_in_index():
    tm = TaskManager()
    for name in EXPECTED_TASKS:
        assert name in tm.task_index, f"{name} missing from bundled task index"


@pytest.mark.parametrize(
    "text, expected",
    [
        ("<answer>ダイ・ハード</answer>", "ダイ・ハード"),
        ("思考過程...\n<answer>YES</answer>\n補足", "YES"),
        ("<answer>first</answer> <answer>second</answer>", "first"),
        ("<answer>line1\nline2</answer>", "line1\nline2"),
        ("タグなしの回答", "タグなしの回答"),
    ],
)
def test_jemhopqa_extract(text, expected):
    assert jemhopqa_utils._extract(text) == expected


@pytest.mark.parametrize(
    "pred, gold, expected",
    [
        ("ダイ・ハード", "ダイ・ハード", 1.0),
        ("", "", 1.0),
        ("回答", "", 0.0),
        ("", "回答", 0.0),
        ("foo, bar!", "Bar Foo", 1.0),
        ("瀬戸中央自動車道", "瀬戸自動車道", round(100 * 2 * 6 / (8 + 6)) / 100),
    ],
)
def test_jemhopqa_char_f1(pred, gold, expected):
    assert jemhopqa_utils._char_f1(pred, gold) == expected


def test_jemhopqa_process_results_nfkc_and_exact_match():
    doc = {"answer": "YES"}
    assert jemhopqa_utils.process_results(doc, ["<answer> ＹＥＳ </answer>"]) == {
        "char_f1": 1.0,
        "exact_match": 1.0,
    }
    res = jemhopqa_utils.process_results(
        {"answer": "ダイ・ハード"}, ["<answer>ダイハード</answer>"]
    )
    assert res["exact_match"] == 0.0
    assert 0.0 < res["char_f1"] < 1.0


def test_jmmlu_process_docs_normalises_line_endings_and_answer():
    ds = datasets.Dataset.from_list(
        [
            {
                "question": "行1\r\n行2\r行3",
                "A": "選択肢A\r\n",
                "B": "選択肢B\r",
                "C": "選択肢C",
                "D": "選択肢D",
                "answer": " B \r\n",
            }
        ]
    )
    processed = jmmlu_utils.jmmlu_process_docs(ds)
    row = processed[0]
    assert row["question"] == "行1\n行2\n行3"
    assert row["A"] == "選択肢A\n"
    assert row["B"] == "選択肢B\n"
    assert row["answer"] == "B"


def test_jgpqa_load_jgpqa_shuffles_and_filters(tmp_path, monkeypatch):
    zip_path = tmp_path / "dataset.zip"
    # Row 1: normal row
    # Row 2: exceeds 2048 only when curly braces are double-counted
    # Row 3: clearly exceeds 2048
    buf = io.StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=[
            "Question",
            "Correct Answer",
            "Incorrect Answer 1",
            "Incorrect Answer 2",
            "Incorrect Answer 3",
            "High-level domain",
            "Subdomain",
        ],
    )
    writer.writeheader()
    writer.writerow(
        {
            "Question": "  水の化学式は？ ",
            "Correct Answer": " H2O ",
            "Incorrect Answer 1": "CO2",
            "Incorrect Answer 2": "O2",
            "Incorrect Answer 3": "N2",
            "High-level domain": "Chemistry",
            "Subdomain": "General",
        }
    )
    # Build a row whose formatted text is <= 2048 chars, but > 2048 with `{`/`}` counted twice.
    brace_question = "{}" * 100 + "a" * 1750
    writer.writerow(
        {
            "Question": brace_question,
            "Correct Answer": "ans0",
            "Incorrect Answer 1": "ans1",
            "Incorrect Answer 2": "ans2",
            "Incorrect Answer 3": "ans3",
            "High-level domain": "Physics",
            "Subdomain": "Math",
        }
    )
    writer.writerow(
        {
            "Question": "x" * 2100,
            "Correct Answer": "c",
            "Incorrect Answer 1": "i1",
            "Incorrect Answer 2": "i2",
            "Incorrect Answer 3": "i3",
            "High-level domain": "Biology",
            "Subdomain": "Cells",
        }
    )

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("dataset/gpqa_diamond.csv", buf.getvalue().encode("utf-8"))

    seen_calls: list[tuple[str, bytes | None]] = []
    real_zipfile = zipfile.ZipFile

    class _PasswordCheckingZipFile(real_zipfile):
        def open(self, name, mode="r", pwd=None, **kwargs):
            seen_calls.append((name, pwd))
            return super().open(name, mode=mode, pwd=None, **kwargs)

    monkeypatch.setattr(
        datasets.DownloadManager, "download", lambda self, url: str(zip_path)
    )
    monkeypatch.setattr(jgpqa_utils.zipfile, "ZipFile", _PasswordCheckingZipFile)

    result = jgpqa_utils.load_jgpqa(subset="gpqa_diamond", version=1.0)
    assert seen_calls == [("dataset/gpqa_diamond.csv", jgpqa_utils._PASSWORD)]
    assert "test" in result
    ds = result["test"]
    assert len(ds) == 1
    row = ds[0]
    assert row["question"] == "水の化学式は？"
    assert row[row["answer"]] == "H2O"
    assert {row["A"], row["B"], row["C"], row["D"]} == {"H2O", "CO2", "O2", "N2"}
    assert row["domain"] == "Chemistry"
    assert row["subdomain"] == "General"


def test_first_line_regex_filter():
    filt = RegexFilter(regex_pattern=r"^\s*([^\n]*)")
    resps = [["  2\n補足テキスト"], ["\nA\n理由"], ["3"]]
    assert filt.apply(resps, [{}, {}, {}]) == [["2"], ["A"], ["3"]]
