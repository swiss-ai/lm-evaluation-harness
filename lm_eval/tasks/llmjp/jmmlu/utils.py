import datasets


def jmmlu_process_docs(dataset: datasets.Dataset) -> datasets.Dataset:
    """Normalise line endings inside the CSV fields (some questions contain CRLF)."""

    def _fix(doc: dict) -> dict:
        for key in ("question", "A", "B", "C", "D"):
            doc[key] = str(doc[key]).replace("\r\n", "\n").replace("\r", "\n")
        doc["answer"] = str(doc["answer"]).strip()
        return doc

    return dataset.map(_fix)
