import re
import unicodedata


_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_LATIN1 = {i: None for i in range(128, 256)}
_NON_WORD = re.compile(r"\W")


def _extract(text: str) -> str:
    """Text inside the first <answer></answer> pair; the whole output when the tags are missing."""
    match = _ANSWER.search(text)
    return match.group(1) if match else text


def _tokens_sorted(text: str) -> str:
    text = _NON_WORD.sub(" ", text.translate(_LATIN1)).lower()
    return " ".join(sorted(text.split()))


def _char_f1(pred: str, gold: str) -> float:
    """Character-level similarity, 2 * LCS / (len(pred) + len(gold)), on lower-cased text
    with punctuation removed and tokens sorted, rounded to two decimals.
    Same value as fuzzywuzzy's token_sort_ratio / 100, which llm-jp-eval uses."""
    a, b = _tokens_sorted(pred), _tokens_sorted(gold)
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1]))
        prev = cur
    return round(100 * 2 * prev[-1] / (len(a) + len(b))) / 100


def process_results(doc: dict, results: list) -> dict:
    pred = unicodedata.normalize("NFKC", _extract(str(results[0]))).strip()
    gold = unicodedata.normalize("NFKC", str(doc["answer"]))
    return {"char_f1": _char_f1(pred, gold), "exact_match": float(pred == gold)}
