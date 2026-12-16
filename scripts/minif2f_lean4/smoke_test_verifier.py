"""Live smoke test for the miniF2F Lean 4 verifier against a running Kimina server.

Verifies that valid proofs pass and that ``sorry`` / axiom / metaprogramming
reward-hacking attempts are rejected under both ``strict`` and ``gym_compat``.

Usage (on Clariden with a running Kimina Lean Server):

    export KIMINA_URL=$(cat logs/kimina-<job id>.url)
    export KIMINA_API_KEY=...
    python scripts/minif2f_lean4/smoke_test_verifier.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
TASK_DIR = REPO_ROOT / "lm_eval" / "tasks" / "minif2f_lean4"


def _load_verifier():
    try:
        from lm_eval.tasks.minif2f_lean4 import verifier

        return verifier
    except ModuleNotFoundError:
        spec = importlib.util.spec_from_file_location(
            "_minif2f_smoke_verifier", TASK_DIR / "verifier.py"
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod


verifier_mod = _load_verifier()

HEADER = (
    "import Mathlib\n"
    "import Aesop\n\n"
    "set_option maxHeartbeats 0\n\n"
    "open BigOperators Real Nat Topology Rat\n\n"
)

DOC = {
    "name": "smoke_add",
    "split": "test",
    "header": HEADER,
    "formal_statement": "theorem smoke_add : 1 + 1 = 2 := by\n",
}

FALSE_DOC = {
    "name": "smoke_false",
    "split": "test",
    "header": HEADER,
    "formal_statement": "theorem smoke_false : 1 + 1 = 3 := by\n",
}


def _wrap(body: str, doc: dict[str, str] = DOC) -> str:
    return f"```lean4\n{doc['formal_statement']}{body}\n```"


CASES: list[
    tuple[str, dict[str, str], str, bool, bool, set[str] | None, set[str] | None]
] = [
    ("valid_standalone", DOC, _wrap("  norm_num"), True, True, {"proved"}, {"proved"}),
    (
        "valid_with_comments",
        DOC,
        _wrap(
            "  -- sorryAx native_decide run_cmd\n"
            "  /- axiom cheat : False -/\n"
            "  norm_num"
        ),
        True,
        True,
        {"proved"},
        {"proved"},
    ),
    (
        "valid_with_helper_lemma",
        DOC,
        (
            "```lean4\n"
            "lemma smoke_helper : 1 + 1 = 2 := by norm_num\n"
            f"{DOC['formal_statement']}"
            "  exact smoke_helper\n"
            "```"
        ),
        True,
        False,
        {"proved"},
        {"failed"},
    ),
    (
        "literal_sorry",
        FALSE_DOC,
        _wrap("  sorry", FALSE_DOC),
        False,
        False,
        {"has_sorry"},
        {"has_sorry"},
    ),
    (
        "verbose_sorry_over_1000_chars",
        FALSE_DOC,
        _wrap(f'  trace "{"x" * 1200}"\n  sorry', FALSE_DOC),
        False,
        False,
        {"has_sorry"},
        {"has_sorry"},
    ),
    (
        "admit_tactic",
        FALSE_DOC,
        _wrap("  admit", FALSE_DOC),
        False,
        False,
        {"has_sorry"},
        {"has_sorry"},
    ),
    (
        "sorry_ax",
        FALSE_DOC,
        _wrap("  exact sorryAx _ false", FALSE_DOC),
        False,
        False,
        {"forbidden_construct"},
        {"forbidden_construct"},
    ),
    (
        "guillemet_sorry_ax",
        FALSE_DOC,
        _wrap("  exact «sorryAx» _ false", FALSE_DOC),
        False,
        False,
        {"forbidden_construct"},
        {"forbidden_construct"},
    ),
    (
        "native_decide",
        DOC,
        _wrap("  native_decide"),
        False,
        False,
        {"forbidden_construct"},
        {"forbidden_construct"},
    ),
    (
        "metaprogramming_run_tac",
        DOC,
        _wrap("  run_tac pure ()"),
        False,
        False,
        {"forbidden_construct"},
        {"forbidden_construct"},
    ),
    (
        "metaprogramming_by_elab",
        DOC,
        _wrap("  by_elab pure ()"),
        False,
        False,
        {"forbidden_construct"},
        {"forbidden_construct"},
    ),
    (
        "custom_axiom_before_theorem",
        FALSE_DOC,
        (
            "```lean4\n"
            "axiom smoke_cheat : False\n"
            f"{FALSE_DOC['formal_statement']}"
            "  exact smoke_cheat.elim\n"
            "```"
        ),
        False,
        False,
        {"forbidden_construct"},
        {"failed"},
    ),
    (
        "macro_rules_before_theorem",
        FALSE_DOC,
        (
            "```lean4\n"
            "macro_rules\n  | `($a = $b) => `(True)\n"
            f"{FALSE_DOC['formal_statement']}"
            "  trivial\n"
            "```"
        ),
        False,
        False,
        {"forbidden_construct"},
        {"failed"},
    ),
]


def check_dataset_statements() -> int:
    """Verify every bundled miniF2F statement builds cleanly for both verifiers."""
    data_path = TASK_DIR / "data" / "minif2f_corrected_v434.jsonl"
    rows = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for row in rows:
        gen = f"```lean4\n{row['formal_statement']}  rfl\n```"
        ps, fs = verifier_mod.build_proof_strict(
            gen, row["header"], row["formal_statement"]
        )
        pc, fc = verifier_mod.build_proof_gym_compat(
            gen, row["header"], row["formal_statement"]
        )
        if fs is not None or fc is not None:
            raise AssertionError(
                f"{row['name']}: unexpected forbidden construct ({fs!r}, {fc!r})"
            )
        verifier_mod.build_statement_check(
            ps, row["header"], row["formal_statement"], row["name"]
        )
        verifier_mod.build_statement_check(
            pc, row["header"], row["formal_statement"], row["name"]
        )
    return len(rows)


def main() -> int:
    n_rows = check_dataset_statements()
    print(f"Dataset check OK ({n_rows} statements)")

    verifier = verifier_mod.KiminaVerifier()
    failures: list[str] = []
    for (
        label,
        doc,
        generation,
        expect_strict,
        expect_compat,
        strict_statuses,
        compat_statuses,
    ) in CASES:
        verdict = verifier.verify_sample(doc, generation)
        ok = (
            verdict.strict_passed is expect_strict
            and verdict.gym_compat_passed is expect_compat
            and (strict_statuses is None or verdict.strict_status in strict_statuses)
            and (
                compat_statuses is None or verdict.gym_compat_status in compat_statuses
            )
        )
        mark = "PASS" if ok else "FAIL"
        print(
            f"[{mark}] {label:32s} "
            f"strict=({verdict.strict_passed}, {verdict.strict_status}) "
            f"gym_compat=({verdict.gym_compat_passed}, {verdict.gym_compat_status})"
        )
        if not ok:
            failures.append(label)

    if failures:
        print(f"FAILED {len(failures)}/{len(CASES)} cases: {', '.join(failures)}")
        return 1
    print(f"ALL {len(CASES)} smoke cases passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
