"""Task utilities for ``minif2f_lean4`` (corrected miniF2F on Lean v4.34.0 + Kimina).

Logs both ``strict`` metrics (patch 0012 extraction + hardened verification) and
``gym_compat`` metrics (legacy pre-0012 extraction + hardened verification) side
by side on the same model completions using the unbiased ``pass@k`` estimator.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

from .verifier import (
    SERVER_ERROR,
    KiminaVerifier,
    SampleVerdict,
    estimate_pass_at_k,
)


PASS_AT_KS = (1, 2, 4, 8, 16, 32)
DEFAULT_DATA_PATH = (
    Path(__file__).resolve().parent / "data" / "minif2f_corrected_v434.jsonl"
)

_VERIFIER_LOCK = threading.Lock()
_VERIFIER_INSTANCE: KiminaVerifier | None = None
_VERIFIER_KEY: tuple[str, str, float] | None = None
_LOG_LOCK = threading.Lock()


def load_dataset(**kwargs: Any):
    """Load the 486 Lean-v4.34-validated corrected miniF2F rows into valid/test splits."""
    import datasets

    data_path = Path(
        kwargs.get("data_path")
        or os.environ.get("MINIF2F_DATA_PATH")
        or DEFAULT_DATA_PATH
    )
    if not data_path.is_file():
        raise FileNotFoundError(f"miniF2F dataset not found: {data_path}")

    splits: dict[str, list[dict[str, Any]]] = {"valid": [], "test": []}
    with data_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            split = row["split"]
            if split not in splits:
                raise ValueError(f"Unexpected miniF2F split {split!r} in {data_path}")
            splits[split].append(row)

    return datasets.DatasetDict(
        {split: datasets.Dataset.from_list(rows) for split, rows in splits.items()}
    )


def doc_to_text(doc: dict[str, Any]) -> str:
    """Return the exact Method 1 user prompt (Lean 4 formal statement + informal doc-comment)."""
    return doc["prompt"]


def doc_to_target(doc: dict[str, Any]) -> str:
    return doc["name"]


def keep_all_samples(
    resps: list[list[str]], docs: list[dict[str, Any]]
) -> list[list[str]]:
    """Identity filter preserving all ``repeats`` generations for ``process_results``."""
    del docs
    return resps


def _flatten_results(results: list[Any]) -> list[str]:
    """Normalize ``results`` from ``lm_eval`` into a flat ``list[str]`` of samples."""
    if len(results) == 1 and isinstance(results[0], list):
        return [str(x) for x in results[0]]
    return [str(x) for x in results]


def _get_verifier() -> KiminaVerifier:
    global _VERIFIER_INSTANCE, _VERIFIER_KEY
    url = os.environ.get("KIMINA_URL", "").strip()
    api_key = os.environ.get("KIMINA_API_KEY", "")
    timeout = float(os.environ.get("MINIF2F_TIMEOUT", "120"))
    key = (url, api_key, timeout)
    with _VERIFIER_LOCK:
        if _VERIFIER_INSTANCE is None or key != _VERIFIER_KEY:
            _VERIFIER_INSTANCE = KiminaVerifier(
                url=url, api_key=api_key, timeout=timeout
            )
            _VERIFIER_KEY = key
        return _VERIFIER_INSTANCE


def _append_verdicts_log(
    doc: dict[str, Any], generations: list[str], verdicts: list[SampleVerdict]
) -> None:
    log_path = os.environ.get("MINIF2F_VERDICTS_LOG", "").strip()
    if not log_path:
        return
    path = Path(log_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOG_LOCK, path.open("a", encoding="utf-8") as fh:
        for idx, (gen, v) in enumerate(zip(generations, verdicts)):
            record = {
                "name": doc["name"],
                "split": doc["split"],
                "sample_idx": idx,
                "strict_passed": v.strict_passed,
                "strict_status": v.strict_status,
                "gym_compat_passed": v.gym_compat_passed,
                "gym_compat_status": v.gym_compat_status,
                "axioms": list(v.axioms),
                "forbidden_construct": v.forbidden_construct,
                "generation_chars": len(gen),
            }
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def compute_dual_metrics(verdicts: list[SampleVerdict]) -> dict[str, float]:
    """Compute unbiased ``pass@k`` and ``sample_success`` for strict and gym_compat."""
    n = len(verdicts)
    if n == 0:
        raise ValueError("process_results received zero completions")

    c_strict = sum(1 for v in verdicts if v.strict_passed)
    c_compat = sum(1 for v in verdicts if v.gym_compat_passed)

    c_server_error = sum(
        1
        for v in verdicts
        if v.strict_status.endswith(SERVER_ERROR)
        or v.gym_compat_status.endswith(SERVER_ERROR)
    )

    scores: dict[str, float] = {
        "sample_success": c_strict / n,
        "sample_success_gym_compat": c_compat / n,
        "sample_server_error": c_server_error / n,
    }
    for k in PASS_AT_KS:
        if k <= n:
            scores[f"pass_at_{k}"] = estimate_pass_at_k(n, c_strict, k)
            scores[f"pass_at_{k}_gym_compat"] = estimate_pass_at_k(n, c_compat, k)
    return scores


def process_results(doc: dict[str, Any], results: list[Any]) -> dict[str, float]:
    """Verify all repeats concurrently on Kimina and return strict + gym_compat metrics."""
    generations = _flatten_results(results)
    workers = int(os.environ.get("MINIF2F_VERIFY_WORKERS", "32"))
    verifier = _get_verifier()
    verdicts = verifier.verify_batch(doc, generations, max_workers=workers)
    _append_verdicts_log(doc, generations, verdicts)
    return compute_dual_metrics(verdicts)
