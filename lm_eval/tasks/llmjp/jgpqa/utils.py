import csv
import io
import random
import zipfile

import datasets


_URL = "https://github.com/llm-jp/jgpqa/raw/main/dataset.zip"
_PASSWORD = b"deserted-untie-orchid"
_OPTION_COLUMNS = (
    "Correct Answer",
    "Incorrect Answer 1",
    "Incorrect Answer 2",
    "Incorrect Answer 3",
)
_MAX_CHARS = 2048


def load_jgpqa(subset: str, **kwargs) -> dict:
    """Return {"test": Dataset} for one subset: gpqa_diamond, gpqa_main or gpqa_extended.

    As in llm-jp-eval v2.1.3, the four options are shuffled with a fixed seed and
    questions longer than 2,048 characters are left out."""
    path = datasets.DownloadManager().download(_URL)
    with (
        zipfile.ZipFile(path) as archive,
        archive.open(f"dataset/{subset}.csv", pwd=_PASSWORD) as f,
    ):
        rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8", newline="")))

    rng = random.Random(42)
    docs = []
    for row in rows:
        question = str(row["Question"]).strip()
        options = [str(row[column]).strip() for column in _OPTION_COLUMNS]
        correct = options[0]
        rng.shuffle(options)
        text = f"質問: {question}\n選択肢: A.{options[0]}, B.{options[1]}, C.{options[2]}, D.{options[3]}"
        # llm-jp-eval measures the length with every curly brace counted twice.
        if len(text) + text.count("{") + text.count("}") > _MAX_CHARS:
            continue
        docs.append(
            {
                "question": question,
                "A": options[0],
                "B": options[1],
                "C": options[2],
                "D": options[3],
                "answer": "ABCD"[options.index(correct)],
                "domain": row.get("High-level domain", ""),
                "subdomain": row.get("Subdomain", ""),
            }
        )
    return {"test": datasets.Dataset.from_list(docs)}
