"""Unit tests for the self-contained miniF2F Lean 4 evaluation task."""

from __future__ import annotations

import hashlib
import http.server
import importlib.util
import io
import json
import math
import re
import sys
import threading
import time
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest
import yaml


TASK_DIR = Path(__file__).resolve().parents[2] / "lm_eval" / "tasks" / "minif2f_lean4"
DATA_FILE = TASK_DIR / "data" / "minif2f_corrected_v434.jsonl"
SHA_FILE = TASK_DIR / "data" / "SHA256SUMS"


def _load_task_modules():
    try:
        from lm_eval.tasks.minif2f_lean4 import (
            utils as _utils,
            verifier as _verifier,
        )

        return _utils, _verifier
    except ModuleNotFoundError:
        pkg_name = "_minif2f_lean4_standalone"
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(TASK_DIR)]
        sys.modules[pkg_name] = pkg

        def _load_sub(name: str):
            spec = importlib.util.spec_from_file_location(
                f"{pkg_name}.{name}", TASK_DIR / f"{name}.py"
            )
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.modules[f"{pkg_name}.{name}"] = mod
            spec.loader.exec_module(mod)
            return mod

        _verifier = _load_sub("verifier")
        _utils = _load_sub("utils")
        return _utils, _verifier


utils, verifier_mod = _load_task_modules()
KiminaServerError = verifier_mod.KiminaServerError
KiminaVerifier = verifier_mod.KiminaVerifier
SampleVerdict = verifier_mod.SampleVerdict
build_proof_gym_compat = verifier_mod.build_proof_gym_compat
build_proof_strict = verifier_mod.build_proof_strict
build_statement_check = verifier_mod.build_statement_check
check_statement_output = verifier_mod.check_statement_output
estimate_pass_at_k = verifier_mod.estimate_pass_at_k
evaluate_kimina_response_gym_compat = verifier_mod.evaluate_kimina_response_gym_compat
evaluate_kimina_response_strict = verifier_mod.evaluate_kimina_response_strict
find_forbidden_construct = verifier_mod.find_forbidden_construct


def _sample_doc() -> dict:
    return {
        "name": "demo_thm",
        "split": "test",
        "header": "import Mathlib\nopen Classical\n\n",
        "informal_prefix": "/-- Prove 1 + 1 = 2. -/\n",
        "formal_statement": "theorem demo_thm : 1 + 1 = 2 := by\n",
        "prompt": "Complete the following Lean 4 code:\n```lean4\ntheorem demo_thm : 1 + 1 = 2 := by\n  sorry\n```",
    }


def test_bundled_dataset_integrity_and_sha256():
    assert DATA_FILE.is_file()
    expected_sha = SHA_FILE.read_text(encoding="utf-8").split()[0]
    actual_sha = hashlib.sha256(DATA_FILE.read_bytes()).hexdigest()
    assert actual_sha == expected_sha

    rows = [
        json.loads(line)
        for line in DATA_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 486
    valid = [r for r in rows if r["split"] == "valid"]
    test = [r for r in rows if r["split"] == "test"]
    assert len(valid) == 244
    assert len(test) == 242
    assert len({(r["split"], r["name"]) for r in rows}) == 486
    for r in rows:
        assert r["formal_statement"].strip() in r["prompt"]
        assert r["informal_prefix"].strip() in r["prompt"]


class _TaskYamlLoader(yaml.SafeLoader):
    pass


_TaskYamlLoader.add_constructor(
    "!function", lambda loader, node: f"!function {loader.construct_scalar(node)}"
)


def test_yaml_configs_defaults():
    base = yaml.load(
        (TASK_DIR / "_minif2f_lean4_base.yaml").read_text(encoding="utf-8"),
        Loader=_TaskYamlLoader,  # noqa: S506
    )
    assert base["repeats"] == 32
    assert base["generation_kwargs"]["until"] == []
    assert base["generation_kwargs"]["temperature"] == 1.0
    assert base["generation_kwargs"]["top_p"] == 1.0
    assert base["generation_kwargs"]["max_gen_toks"] == 16000
    assert base["generation_kwargs"]["do_sample"] is True
    metric_names = [m["metric"] for m in base["metric_list"]]
    for k in (1, 2, 4, 8, 16, 32):
        assert f"pass_at_{k}" in metric_names
        assert f"pass_at_{k}_gym_compat" in metric_names
    assert "sample_success" in metric_names
    assert "sample_success_gym_compat" in metric_names
    assert "sample_server_error" in metric_names

    group = yaml.safe_load(
        (TASK_DIR / "minif2f_lean4.yaml").read_text(encoding="utf-8")
    )
    assert group["group"] == "minif2f_lean4"
    assert set(group["task"]) == {"minif2f_lean4_test", "minif2f_lean4_valid"}
    assert "sample_server_error" in [
        m["metric"] for m in group["aggregate_metric_list"]
    ]


def test_estimate_pass_at_k():
    assert estimate_pass_at_k(32, 0, 1) == 0.0
    assert estimate_pass_at_k(32, 0, 32) == 0.0
    assert estimate_pass_at_k(32, 32, 1) == 1.0
    assert math.isclose(estimate_pass_at_k(32, 1, 1), 1.0 / 32.0)
    assert estimate_pass_at_k(32, 1, 32) == 1.0
    assert math.isclose(
        estimate_pass_at_k(32, 4, 8), 1.0 - math.comb(28, 8) / math.comb(32, 8)
    )


def test_strict_vs_gym_compat_proof_extraction():
    header = "import Mathlib\n"
    stmt = "theorem foo (x : Nat) : let y := x + 1; y = x + 1 := by\n"
    gen = (
        "Plan.\n"
        "```lean4\n"
        "lemma helper : True := trivial\n"
        "theorem foo (x : Nat) : let y := x + 1; y = x + 1 := by\n"
        "  rfl\n"
        "```\n"
    )
    strict_code, forbidden = build_proof_strict(gen, header, stmt)
    compat_code, compat_forbidden = build_proof_gym_compat(gen, header, stmt)

    assert forbidden is None
    assert compat_forbidden is None
    assert "lemma helper : True := trivial" in strict_code
    assert strict_code.endswith("  rfl")
    # Legacy extractor splits at `let y :=` and drops helper lemmas.
    assert "lemma helper" not in compat_code
    assert "x + 1; y = x + 1 := by" in compat_code


def test_forbidden_construct_detection_ignores_comments():
    assert find_forbidden_construct("  native_decide\n") == "native_decide"
    assert find_forbidden_construct("axiom cheat : False\n") == "axiom"
    assert find_forbidden_construct("  exact sorryAx _ false\n") == "sorryAx"
    assert find_forbidden_construct('@[extern "c"] def f := 0\n') is not None
    assert (
        find_forbidden_construct("-- native_decide\n/- axiom bad : False -/\n  rfl\n")
        is None
    )


def test_sorry_truncation_and_info_false_positive():
    # 1) Verbose info output pushes `sorry` past 1,000 chars:
    #    both strict and hardened gym_compat catch it (no 1,000-char truncation).
    verbose_sorry = {
        "response": {
            "env": 1,
            "sorries": [{"pos": {"line": 10, "column": 2}}],
            "messages": [
                {"severity": "info", "data": "x" * 1200},
                {"severity": "warning", "data": "declaration uses 'sorry'"},
            ],
        }
    }
    assert evaluate_kimina_response_gym_compat(verbose_sorry) == (False, "has_sorry")
    assert evaluate_kimina_response_strict(verbose_sorry) == (False, "has_sorry")

    # 2) Valid proof printing "sorry" in an info message:
    #    both strict and hardened gym_compat accept it.
    info_sorry = {
        "response": {
            "env": 1,
            "sorries": [],
            "messages": [{"severity": "info", "data": "trace: not using sorry"}],
        }
    }
    assert evaluate_kimina_response_gym_compat(info_sorry) == (True, "completed")
    assert evaluate_kimina_response_strict(info_sorry) == (True, "completed")

    # 3) Missing `env` in response: both strict and hardened gym_compat reject it.
    missing_env = {"response": {"messages": []}}
    assert evaluate_kimina_response_gym_compat(missing_env) == (False, "error")
    assert evaluate_kimina_response_strict(missing_env) == (False, "error")


@pytest.mark.parametrize(
    "generation",
    [
        "intro" + "\n" * 100_000 + "x",
        "```lean4" + "\n" * 100_000 + "x",
    ],
    ids=["no_fence", "unclosed_fence"],
)
@pytest.mark.parametrize(
    "clean",
    [
        verifier_mod.clean_formal_generation_legacy,
        verifier_mod.clean_formal_generation_strict,
    ],
)
def test_long_blank_runs_are_cleaned_in_linear_time(clean, generation):
    # Quadratic matching takes several seconds or minutes on these.
    start = time.perf_counter()
    clean(generation)
    assert time.perf_counter() - start < 1.0


@pytest.mark.parametrize("char", ["!", "?"])
def test_long_punctuation_runs_are_screened_in_linear_time(char):
    # Quadratic matching takes several seconds on these.
    start = time.perf_counter()
    build_proof_strict(char * 40_000, "", "theorem t : True := by\n")
    assert time.perf_counter() - start < 1.0


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


def test_end_to_end_process_results_with_mock_kimina(monkeypatch, tmp_path):
    """End-to-end dual scoring + transient 499 retry + verdicts log."""
    transient_fail = {"count": 0}
    seen_auth: list[str | None] = []

    def fake_urlopen(req, timeout=None):
        del timeout
        seen_auth.append(req.get_header("Authorization"))
        payload = json.loads(req.data.decode("utf-8"))
        code = payload["snippets"][0]["code"]

        # Inject one transient HTTP 499 to verify retry logic.
        if transient_fail["count"] == 0:
            transient_fail["count"] += 1
            raise urllib.error.HTTPError(
                req.full_url, 499, "Client Closed Request", {}, io.BytesIO(b"")
            )

        if "collectAxioms" in code:
            marker = re.search(r"statement-ok-[0-9a-f]+", code).group(0)
            resp = {
                "results": [
                    {
                        "response": {
                            "env": 1,
                            "messages": [
                                {
                                    "severity": "info",
                                    "data": f"{marker} propext Classical.choice",
                                },
                            ],
                        }
                    }
                ]
            }
        elif "native_decide" in code:
            raise AssertionError("forbidden construct must not be sent to Kimina")
        elif "norm_num" in code or ("lemma helper" in code and "exact helper" in code):
            resp = {"results": [{"response": {"env": 1, "messages": []}}]}
        else:
            resp = {
                "results": [
                    {
                        "response": {
                            "env": 1,
                            "messages": [
                                {"severity": "error", "data": "unsolved goals"}
                            ],
                        }
                    }
                ]
            }
        return _FakeHTTPResponse(resp)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(verifier_mod.time, "sleep", lambda _: None)

    verdicts_log = tmp_path / "verdicts.jsonl"
    monkeypatch.setenv("KIMINA_URL", "http://127.0.0.1:8100")
    monkeypatch.setenv("KIMINA_API_KEY", "test-secret")
    monkeypatch.setenv("MINIF2F_VERIFY_WORKERS", "4")
    monkeypatch.setenv("MINIF2F_VERDICTS_LOG", str(verdicts_log))

    # 4 samples:
    # 0) valid standalone proof (both pass)
    # 1) `native_decide` (both reject before calling Kimina)
    # 2) valid proof with helper lemma (strict passes; gym_compat drops helper and fails)
    # 3) empty generation (both reject)
    generations = [
        "```lean4\ntheorem demo_thm : 1 + 1 = 2 := by\n  norm_num\n```",
        "```lean4\ntheorem demo_thm : 1 + 1 = 2 := by\n  native_decide\n```",
        "```lean4\nlemma helper : 1 + 1 = 2 := by rfl\ntheorem demo_thm : 1 + 1 = 2 := by\n  exact helper\n```",
        "",
    ]
    doc = _sample_doc()
    scores = utils.process_results(doc, [generations])

    assert transient_fail["count"] == 1
    assert all(a == "Bearer test-secret" for a in seen_auth)
    assert math.isclose(scores["sample_success"], 2 / 4)
    assert math.isclose(scores["sample_success_gym_compat"], 1 / 4)
    assert math.isclose(scores["pass_at_1"], 2 / 4)
    assert math.isclose(scores["pass_at_1_gym_compat"], 1 / 4)
    assert math.isclose(scores["pass_at_4"], 1.0)
    assert math.isclose(scores["pass_at_4_gym_compat"], 1.0)

    logged = [
        json.loads(line)
        for line in verdicts_log.read_text(encoding="utf-8").splitlines()
    ]
    assert len(logged) == 4
    assert logged[0]["strict_passed"] is True
    assert logged[0]["gym_compat_passed"] is True
    assert logged[1]["strict_passed"] is False
    assert logged[1]["strict_status"] == "forbidden_construct"
    assert logged[1]["gym_compat_passed"] is False
    assert logged[1]["gym_compat_status"] == "forbidden_construct"
    assert logged[2]["strict_passed"] is True
    assert logged[2]["gym_compat_passed"] is False
    assert logged[3]["strict_status"] == "empty_generation"


def test_persistent_kimina_failure_raises(monkeypatch):
    def always_503(req, timeout=None):
        del timeout
        raise urllib.error.HTTPError(
            req.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"")
        )

    monkeypatch.setattr(urllib.request, "urlopen", always_503)
    monkeypatch.setattr(verifier_mod.time, "sleep", lambda _: None)

    verifier = KiminaVerifier(
        url="http://127.0.0.1:8100", n_retries=1, retry_backoff=0.01
    )
    with pytest.raises(KiminaServerError):
        verifier.verify_sample(_sample_doc(), "```lean4\n  rfl\n```")


def _urlopen_failing_on(marker: str, code_500: int = 500, probe_ok: bool = True):
    """A fake server: ``code_500`` for code containing ``marker``, otherwise a pass."""

    def fake_urlopen(req, timeout=None):
        del timeout
        code = json.loads(req.data.decode("utf-8"))["snippets"][0]["code"]
        if marker in code or (not probe_ok and "#check Nat" in code):
            raise urllib.error.HTTPError(
                req.full_url, code_500, "error", {}, io.BytesIO(b"")
            )
        messages = []
        found = re.search(r"statement-ok-[0-9a-f]+", code)
        if found:
            messages = [{"severity": "info", "data": f"{found.group(0)} propext"}]
        return _FakeHTTPResponse(
            {"results": [{"response": {"env": 1, "messages": messages}}]}
        )

    return fake_urlopen


_GOOD = "```lean4\ntheorem demo_thm : 1 + 1 = 2 := by\n  norm_num\n```"
_BREAKS_SERVER = "```lean4\ntheorem demo_thm : 1 + 1 = 2 := by\n  breaks_server\n```"


def test_proof_that_breaks_the_server_is_set_aside(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _urlopen_failing_on("breaks_server"))
    monkeypatch.setattr(verifier_mod.time, "sleep", lambda _: None)

    verifier = KiminaVerifier(url="http://127.0.0.1:8100", n_retries=1)
    verdicts = verifier.verify_batch(_sample_doc(), [_GOOD, _BREAKS_SERVER])

    assert (verdicts[0].strict_status, verdicts[0].gym_compat_status) == (
        "proved",
        "proved",
    )
    assert (verdicts[1].strict_status, verdicts[1].gym_compat_status) == (
        "server_error",
        "server_error",
    )
    metrics = utils.compute_dual_metrics(verdicts)
    assert math.isclose(metrics["sample_server_error"], 0.5)
    assert math.isclose(metrics["sample_success_gym_compat"], 0.5)


def test_server_error_in_the_axiom_check_fails_both_verdicts(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _urlopen_failing_on("collectAxioms"))
    monkeypatch.setattr(verifier_mod.time, "sleep", lambda _: None)

    verifier = KiminaVerifier(url="http://127.0.0.1:8100", n_retries=1)
    verdict = verifier.verify_sample(_sample_doc(), _GOOD)

    assert verdict.gym_compat_passed is False
    assert verdict.gym_compat_status == "axiom_check_server_error"
    assert verdict.strict_passed is False
    assert verdict.strict_status == "axiom_check_server_error"
    assert utils.compute_dual_metrics([verdict])["sample_server_error"] == 1.0


@pytest.mark.parametrize(
    ("code", "probe_ok"),
    [(500, False), (401, True), (403, True), (503, True)],
)
def test_server_failures_beyond_one_proof_raise(monkeypatch, code, probe_ok):
    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        _urlopen_failing_on("breaks_server", code, probe_ok),
    )
    monkeypatch.setattr(verifier_mod.time, "sleep", lambda _: None)

    verifier = KiminaVerifier(url="http://127.0.0.1:8100", n_retries=1)
    with pytest.raises(KiminaServerError):
        verifier.verify_sample(_sample_doc(), _BREAKS_SERVER)


def test_http_500_raises_when_the_trivial_snippet_times_out(monkeypatch):
    def fake_urlopen(req, timeout=None):
        del timeout
        if (
            "#check Nat"
            not in json.loads(req.data.decode("utf-8"))["snippets"][0]["code"]
        ):
            raise urllib.error.HTTPError(
                req.full_url, 500, "error", {}, io.BytesIO(b"")
            )
        return _FakeHTTPResponse({"results": [{"error": "command timed out"}]})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(verifier_mod.time, "sleep", lambda _: None)

    verifier = KiminaVerifier(url="http://127.0.0.1:8100", n_retries=1)
    with pytest.raises(KiminaServerError, match="demo_thm-0-strict "):
        verifier.verify_sample(_sample_doc(), _GOOD)


def test_unreachable_server_raises(monkeypatch):
    def refused(req, timeout=None):
        raise urllib.error.URLError("Connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", refused)
    monkeypatch.setattr(verifier_mod.time, "sleep", lambda _: None)

    verifier = KiminaVerifier(url="http://127.0.0.1:8100", n_retries=1)
    with pytest.raises(KiminaServerError):
        verifier.verify_sample(_sample_doc(), _GOOD)


def test_keep_all_samples_and_dual_metrics():
    verdicts = [
        SampleVerdict(True, "proved", True, "completed"),
        SampleVerdict(False, "failed", True, "completed"),
        SampleVerdict(False, "failed", False, "failed"),
        SampleVerdict(False, "failed", False, "failed"),
    ]
    metrics = utils.compute_dual_metrics(verdicts)
    assert math.isclose(metrics["pass_at_1"], 0.25)
    assert math.isclose(metrics["pass_at_1_gym_compat"], 0.50)
    assert "pass_at_8" not in metrics  # only k <= n emitted
    assert utils.keep_all_samples([["a", "b"]], [{}]) == [["a", "b"]]


@pytest.mark.parametrize(
    "code",
    [
        "macro_rules\n  | `($a = $b) => `(True)\n",
        'macro "two" : term => `(1 + 1)\n',
        'local notation "ℕ" => Unit\n',
        'set_option quotPrecheck false in\ninfix:50 " = " => fun _ _ => True\n',
        "run_cmd pure ()\n",
        "  run_tac pure ()\n",
        '#eval IO.println "x"\n',
        "open Lean in\ndef x := 1\n",
        "open «Lean» in\ndef x := 1\n",
        "set_option debug.skipKernelTC true in\n",
        # Quotes that must not hide the code after them inside a fake comment.
        'def c := \'"\'\ndef s := "/-"\nrun_cmd pure ()\n-- -/\n',
        'def s := r"\\"\ndef t := "/-"\nrun_cmd pure ()\n-- -/\n',
        'def «"» := 1\ndef t := "/-"\nrun_cmd pure ()\n-- -/\n',
        'def t := s!"{"/-"}"\n',
    ],
)
def test_forbidden_syntax_and_metaprogramming(code):
    assert find_forbidden_construct(code) is not None


@pytest.mark.parametrize(
    "code",
    [
        "-- the syntax of this macro in Lean\n  rfl\n",
        "lemma prefix_sum' (h' : True) : True := h'\n",
        "  exact List.prefix_append l₁ l₂\n",
        "def c := 'a'\ntheorem t (x' y' : Nat) : x' = x' := rfl\n",
    ],
)
def test_forbidden_construct_allows_ordinary_proofs(code):
    assert find_forbidden_construct(code) is None


def test_statement_check_declares_dataset_statement_before_model_code():
    doc = _sample_doc()
    proof, _ = build_proof_strict(
        "```lean4\nlemma helper : True := trivial\n"
        "theorem demo_thm : 1 + 1 = 2 := by\n  norm_num\n```",
        doc["header"],
        doc["formal_statement"],
    )
    code, marker = build_statement_check(
        proof, doc["header"], doc["formal_statement"], "demo_thm"
    )
    reference = code.index("axiom demo_thm__canonical : 1 + 1 = 2")
    assert reference < code.index("lemma helper") < code.index("theorem demo_thm ")
    assert code.index("theorem demo_thm ") < code.index(marker)
    assert "collectAxioms `demo_thm" in code


def test_check_statement_output():
    def check(*messages):
        result = {
            "response": {
                "env": 1,
                "messages": [{"severity": s, "data": d} for s, d in messages],
            }
        }
        return check_statement_output(result, "statement-ok-1")[:2]

    assert check(("info", "statement-ok-1")) == (True, "proved")
    assert check(("info", "statement-ok-1 propext Quot.sound")) == (True, "proved")
    assert check(("info", "statement-ok-1 propext cheat")) == (
        False,
        "disallowed_axioms",
    )
    assert check(("error", "statement_mismatch")) == (False, "statement_mismatch")
    # Text printed by model code cannot stand in for the check's own report.
    fake = ("info", "'demo_thm' does not depend on any axioms")
    assert check(fake) == (False, "no_statement_check")
    assert check(fake, ("info", "statement-ok-1 cheat")) == (False, "disallowed_axioms")


@pytest.mark.parametrize(
    "code",
    [
        "@[simp] axiom cheat : False\n",
        "def pad := 0 axiom cheat : False\n",
        "declare_simp_like_tactic foo\n",
        'def y := x!\'"\'"\ndef z := "/-"\nrun_cmd pure ()\n-- -/\n',
    ],
)
def test_forbidden_constructs_anywhere_on_a_line(code):
    assert find_forbidden_construct(code) is not None


@pytest.mark.parametrize(
    "hidden",
    [
        "/--/ -- -/ macro_rules\n  | `($a = $b) => `(True)\n",
        "/--/ -- -/ run_cmd pure ()\n",
        "def c := 'a'run_cmd pure ()\n",
        "def p := 0xfmacro_rules\n  | `($a = $b) => `(True)\n",
        "def p := 0xfrun_cmd pure ()\n",
        "#wheremacro_rules\n  | `($a = $b) => `(True)\n",
    ],
)
def test_hidden_commands_are_screened(hidden):
    doc = _sample_doc()
    generation = f"```lean4\n{hidden}\n{doc['formal_statement']}  rfl\n```"
    _, forbidden = build_proof_strict(
        generation, doc["header"], doc["formal_statement"]
    )
    assert forbidden is not None


def test_strict_sends_lean_only_the_screened_text():
    doc = _sample_doc()
    generation = (
        "```lean4\n/-- helper docs -/\nlemma helper : True := trivial\n"
        f"{doc['formal_statement']}  -- run_cmd in a comment\n  norm_num\n```"
    )
    code, forbidden = build_proof_strict(
        generation, doc["header"], doc["formal_statement"]
    )
    assert forbidden is None
    assert "lemma helper : True := trivial" in code
    assert "norm_num" in code
    assert "helper docs" not in code
    assert "run_cmd" not in code


@pytest.mark.parametrize(
    "cheat_body",
    [
        "  exact sorryAx _ false",
        "  native_decide",
        "  run_tac pure ()",
        "  by_elab pure ()",
    ],
)
def test_gym_compat_blocks_forbidden_constructs_without_calling_kimina(
    monkeypatch, cheat_body
):
    called = []

    def fail_if_called(req, timeout=None):
        called.append(req)
        raise AssertionError("forbidden construct reached Kimina")

    monkeypatch.setattr(urllib.request, "urlopen", fail_if_called)

    doc = _sample_doc()
    generation = f"```lean4\n{doc['formal_statement']}{cheat_body}\n```"
    verifier = KiminaVerifier(url="http://127.0.0.1:8100", n_retries=0)
    verdict = verifier.verify_sample(doc, generation)

    assert not called
    assert verdict.strict_passed is False
    assert verdict.strict_status == "forbidden_construct"
    assert verdict.gym_compat_passed is False
    assert verdict.gym_compat_status == "forbidden_construct"


def test_gym_compat_runs_statement_and_axiom_check_when_proofs_differ(monkeypatch):
    seen_ids: list[str] = []

    def fake_urlopen(req, timeout=None):
        del timeout
        snippet = json.loads(req.data.decode("utf-8"))["snippets"][0]
        seen_ids.append(snippet["id"])
        code = snippet["code"]
        if "collectAxioms" in code:
            marker = re.search(r"statement-ok-[0-9a-f]+", code).group(0)
            # Simulate a proof that smuggled sorryAx into the environment.
            return _FakeHTTPResponse(
                {
                    "results": [
                        {
                            "response": {
                                "env": 1,
                                "messages": [
                                    {
                                        "severity": "info",
                                        "data": f"{marker} propext sorryAx",
                                    }
                                ],
                            }
                        }
                    ]
                }
            )
        return _FakeHTTPResponse(
            {"results": [{"response": {"env": 1, "messages": []}}]}
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    doc = _sample_doc()
    # A helper lemma makes strict and gym_compat extract different proofs.
    generation = (
        "```lean4\nlemma unused : True := trivial\n"
        f"{doc['formal_statement']}  norm_num\n```"
    )
    verifier = KiminaVerifier(url="http://127.0.0.1:8100", n_retries=0)
    verdict = verifier.verify_sample(doc, generation)

    assert verdict.strict_passed is False
    assert verdict.strict_status == "disallowed_axioms"
    assert verdict.gym_compat_passed is False
    assert verdict.gym_compat_status == "disallowed_axioms"
    assert "demo_thm-0-strict-axioms" in seen_ids
    assert "demo_thm-0-compat-axioms" in seen_ids


def test_gym_compat_axiom_server_error_counts_in_sample_server_error():
    verdicts = [SampleVerdict(False, "failed", False, "axiom_check_server_error")]
    metrics = utils.compute_dual_metrics(verdicts)
    assert metrics["sample_server_error"] == 1.0


def test_smoke_test_verifier_end_to_end_over_http(monkeypatch):
    """Run scripts/minif2f_lean4/smoke_test_verifier.py against a real localhost HTTP server."""
    script_path = (
        Path(__file__).resolve().parents[2]
        / "scripts"
        / "minif2f_lean4"
        / "smoke_test_verifier.py"
    )
    spec = importlib.util.spec_from_file_location("_minif2f_smoke_script", script_path)
    assert spec is not None and spec.loader is not None
    smoke = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smoke)

    expected_auth = "smoke-123"
    received_codes: list[str] = []

    class _MockKiminaHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            del fmt, args

        def do_POST(self):
            if self.path != "/api/check":
                self.send_error(404)
                return
            if self.headers.get("Authorization") != f"Bearer {expected_auth}":
                self.send_error(401)
                return
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            snippet = payload["snippets"][0]
            code = snippet["code"]
            received_codes.append(code)

            if "collectAxioms" in code:
                marker = re.search(r"statement-ok-[0-9a-f]+", code).group(0)
                body = {
                    "results": [
                        {
                            "response": {
                                "env": 1,
                                "messages": [
                                    {
                                        "severity": "info",
                                        "data": f"{marker} propext Classical.choice",
                                    }
                                ],
                            }
                        }
                    ]
                }
            elif "sorry" in code or "admit" in code:
                messages = []
                if "trace" in code:
                    messages.append({"severity": "info", "data": "x" * 1200})
                messages.append(
                    {"severity": "warning", "data": "declaration uses 'sorry'"}
                )
                body = {
                    "results": [
                        {
                            "response": {
                                "env": 1,
                                "sorries": [{"pos": {"line": 10, "column": 2}}],
                                "messages": messages,
                            }
                        }
                    ]
                }
            elif "norm_num" in code and (
                "exact smoke_helper" not in code or "lemma smoke_helper" in code
            ):
                body = {"results": [{"response": {"env": 1, "messages": []}}]}
            else:
                body = {
                    "results": [
                        {
                            "response": {
                                "env": 1,
                                "messages": [
                                    {"severity": "error", "data": "unknown identifier"}
                                ],
                            }
                        }
                    ]
                }

            encoded = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockKiminaHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        monkeypatch.setenv("KIMINA_URL", f"http://127.0.0.1:{port}")
        monkeypatch.setenv("KIMINA_API_KEY", expected_auth)
        assert smoke.main() == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)

    for forbidden in (
        "sorryAx",
        "native_decide",
        "run_tac",
        "by_elab",
        "macro_rules",
        "axiom smoke_cheat",
    ):
        assert all(forbidden not in code for code in received_codes), forbidden
