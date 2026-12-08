"""Self-contained Lean 4 proof extraction and Kimina verification for miniF2F.

Supports two verdicts side by side on every model completion:

- ``strict`` (hardened benchmark score): applies NeMo-Gym patch 0012
  (untruncated ``sorry`` detection, missing-``env`` rejection, fixed proof
  extraction for ``let :=`` / helper lemmas / inline ``by`` / unclosed fences,
  forbidden construct screening for ``axiom`` / ``native_decide`` / ``sorryAx``
  / ``@[implemented_by]`` / ``@[extern]``) plus an axiom check
  requiring only ``propext``, ``Classical.choice``, and ``Quot.sound``.
  Model code may not extend Lean's syntax or run metaprograms, and the proved
  theorem must have the same type as the dataset statement elaborated before
  any model code.
- ``gym_compat`` (historical Method 1 parity): reproduces pre-0012 NeMo-Gym
  ``math_formal_lean`` (``app.py`` + ``kimina_lean_client.py`` with 1,000-char
  output truncation and no axiom/forbidden-construct check) for apples-to-apples
  comparison with historical GRPO runs (e.g. ``grpo200`` and Nov 18-19 ablations).
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import math
import os
import re
import secrets
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


eval_logger = logging.getLogger(__name__)

ALLOWED_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})
LEAN_FILE = "/lean4/my_project/Main.lean"
GYM_MAX_OUTPUT_CHARACTERS = 1000
RETRYABLE_HTTP_CODES = frozenset({408, 429, 499, 500, 502, 503, 504})
SERVER_ERROR = "server_error"

_FENCE_OPEN_RE = re.compile(r"^[ \t]*```[ \t]*([A-Za-z0-9_-]*)[ \t]*$")
_FENCE_CLOSE_RE = re.compile(r"^[ \t]*```[ \t]*$")
_LEAN_PROOF_HINT_RE = re.compile(r"\b(?:theorem|lemma|example)\b|:=")
_HEADER_BOILERPLATE_RE = re.compile(
    r"^\s*(?:import|open|set_option|universe|variable)\b"
)
_DECL_START_RE = re.compile(
    r"^\s*(?:(?:private|protected|noncomputable|unsafe)\s+)*"
    r"(theorem|example)\b(?:\s+([^\s:({\[]+))?"
)
_FORBIDDEN_PROOF_CONSTRUCT_RE = re.compile(
    r"axiom(?![\w'])"
    r"|native_decide(?!\w)"
    r"|sorryAx(?!\w)"
    r"|@\[[^\]]*\b(?:implemented_by|extern)\b",
    re.MULTILINE,
)
# Syntax extensions and metaprogramming. Either can change how later code is read
# or tamper with the checks that run after the model's code.
# No pattern may depend on what precedes a keyword: Lean can end a token right
# before it, as in ``0xfmacro_rules`` (the number ``0xf``, then a command).
_FORBIDDEN_META_RE = re.compile(
    r"(?:macro|macro_rules|notation|notation3|infix|infixl|infixr|prefix"
    r"|postfix|syntax|declare_syntax_cat|binder_predicate|elab|elab_rules|run_cmd"
    r"|run_tac|run_elab|run_meta|by_elab|initialize|builtin_initialize|simproc"
    r"|simproc_decl|dsimproc|dsimproc_decl|dbg_trace|declare_\w+|register_\w+)(?![\w'])"
    r"|Lean(?![\w'])"
    r"|#eval(?![\w'])"
    r"|debug\.skipKernelTC"
    # Interpolated strings can nest quotes, which would confuse comment stripping.
    r"|(?:s|m|f|println)!\s*\""
)
_CHAR_LITERAL_RE = re.compile(r"'(?:\\(?:x[0-9a-fA-F]{2}|u[0-9a-fA-F]{4}|.)|[^'\\\n])'")
_RAW_STRING_RE = re.compile(r'r(#*)".*?"\1', re.DOTALL)
_SORRY_WORD_RE = re.compile(r"\bsorry\b", re.IGNORECASE)
_SORRY_STRICT_RE = re.compile(r"\bsorry(?:Ax)?\b", re.IGNORECASE)


class KiminaServerError(RuntimeError):
    """Raised when the Kimina Lean Server cannot be reached or fails persistently."""


@dataclass(frozen=True)
class SampleVerdict:
    """Dual verification outcome for a single model generation."""

    strict_passed: bool
    strict_status: str
    gym_compat_passed: bool
    gym_compat_status: str
    axioms: tuple[str, ...] = ()
    forbidden_construct: str | None = None


# ---------------------------------------------------------------------------
# Unbiased pass@k estimator (Chen et al., 2021)
# ---------------------------------------------------------------------------


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k given ``c`` correct out of ``n`` samples."""
    if n <= 0 or k <= 0 or k > n:
        raise ValueError(f"Invalid pass@k arguments: n={n}, c={c}, k={k}")
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


# ---------------------------------------------------------------------------
# Legacy (pre-0012) NeMo-Gym proof extraction (gym_compat)
# ---------------------------------------------------------------------------


def _strip_outer_fences(text: str, flags: int = 0) -> str:
    """Drop a leading and a trailing code fence, in time linear in ``len(text)``.

    A model can write very long runs of blank space. A regex that lets whitespace
    precede the closing fence takes quadratic time on them, so don't use one here
    or in the code-block extractors.
    """
    text = re.sub(r"^\s*```(?:lean4|lean3|lean)?\s*", "", text, flags=flags)
    return text.rstrip().removesuffix("```").strip()


def _extract_code_block_legacy(
    text: str, languages: list[str] | None = None, extract_code_mode: str = "last"
) -> str:
    if languages is None:
        languages = [""]
    for language in languages:
        matches = re.findall(rf"```{language}(.*?)```", text, re.DOTALL)
        if matches:
            idx = 0 if extract_code_mode == "first" else -1
            return matches[idx].strip()
    return ""


def clean_formal_generation_legacy(
    generation: str,
    extract_code_mode: str = "last",
) -> str:
    languages = ["lean4", "lean3", "lean", ""]
    extracted = _extract_code_block_legacy(
        generation, languages, extract_code_mode=extract_code_mode
    )
    if extracted:
        return extracted
    return _strip_outer_fences(generation)


def extract_proof_only_legacy(lean_code: str) -> str:
    """Pre-0012 NeMo-Gym ``extract_proof_only``."""
    lines = lean_code.strip().splitlines()
    if not lines:
        return ""

    header_start_pattern = re.compile(r"^\s*(theorem|example)\b")
    header_start_idx = None
    for i, line in enumerate(lines):
        if header_start_pattern.match(line):
            header_start_idx = i
            break
    if header_start_idx is None:
        return lean_code.strip()

    header_end_idx = None
    for i in range(header_start_idx, len(lines)):
        if ":=" in lines[i]:
            header_end_idx = i
            break
    if header_end_idx is None:
        return lean_code.strip()

    _, after = lines[header_end_idx].split(":=", 1)
    proof_first_line = after.strip()
    if proof_first_line:
        proof_lines = [proof_first_line] + lines[header_end_idx + 1 :]
    else:
        proof_lines = lines[header_end_idx + 1 :]

    if proof_lines:
        first = proof_lines[0].lstrip()
        if first == "by":
            proof_lines = proof_lines[1:]
        elif first.startswith("by "):
            proof_lines[0] = first[3:]

    return "\n".join(proof_lines).rstrip()


def build_proof_gym_compat(generation: str, header: str, formal_statement: str) -> str:
    """Build a Lean 4 proof using exact pre-0012 NeMo-Gym logic."""
    cleaned = clean_formal_generation_legacy(generation)
    proof_part = extract_proof_only_legacy(cleaned)
    return header + formal_statement + proof_part


# ---------------------------------------------------------------------------
# Hardened (patch 0012) proof extraction & forbidden construct check (strict)
# ---------------------------------------------------------------------------


def _strip_lean_comments(code: str) -> str:
    """Replace Lean 4 ``--`` and nested ``/- ... -/`` comments with spaces."""
    out: list[str] = []
    n = len(code)
    i = 0
    block_depth = 0
    in_string = False
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
        elif in_string:
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(nxt)
                i += 2
            else:
                if ch == '"':
                    in_string = False
                i += 1
        else:
            literal = None
            after_ident = False
            # Only for the two characters that need it: walking back from every
            # character takes quadratic time on a long run of ``!`` or ``?``.
            if ch in "'r":
                j = i - 1
                while j >= 0 and code[j] in "!?":
                    j -= 1
                after_ident = j >= 0 and (code[j].isalnum() or code[j] in "_'")
            if ch == "'" and not after_ident:
                literal = _CHAR_LITERAL_RE.match(code, i)
            elif ch == "r" and not after_ident:
                literal = _RAW_STRING_RE.match(code, i)
            elif ch == "«":
                literal = re.compile(r"«[^»\n]*»").match(code, i)
            if literal:
                out.append(literal.group(0))
                i = literal.end()
            elif ch == "/" and nxt == "-":
                block_depth = 1
                width = 3 if code[i + 2 : i + 3] in ("-", "!") else 2
                out.append(" " * width)
                i += width
            elif ch == "-" and nxt == "-":
                while i < n and code[i] != "\n":
                    out.append(" ")
                    i += 1
            elif ch == '"':
                in_string = True
                out.append(ch)
                i += 1
            else:
                out.append(ch)
                i += 1
    return "".join(out)


def find_forbidden_construct(code: str) -> str | None:
    """Return the first forbidden construct outside Lean comments, if any."""
    return _match_forbidden(_strip_lean_comments(code))


def _match_forbidden(stripped: str) -> str | None:
    """Return the first forbidden construct in already comment-stripped code."""
    match = _FORBIDDEN_PROOF_CONSTRUCT_RE.search(stripped)
    if match is None:
        # «Lean» names the same thing as Lean.
        match = _FORBIDDEN_META_RE.search(stripped.replace("«", "").replace("»", ""))
    return match.group(0).strip() if match else None


def _extract_code_block_strict(
    text: str, languages: list[str] | None = None, extract_code_mode: str = "last"
) -> str:
    if languages is None:
        languages = [""]
    allowed = {lang.lower() for lang in languages}
    explicit_allowed = {lang for lang in allowed if lang}

    blocks: list[tuple[str, str]] = []
    in_block = False
    cur_lang = ""
    buf: list[str] = []

    for line in text.splitlines():
        if not in_block:
            m = _FENCE_OPEN_RE.match(line)
            if m:
                in_block = True
                cur_lang = m.group(1).lower()
                buf = []
        else:
            if _FENCE_CLOSE_RE.match(line):
                blocks.append((cur_lang, "\n".join(buf).strip()))
                in_block = False
                cur_lang = ""
                buf = []
            else:
                m_open = _FENCE_OPEN_RE.match(line)
                if m_open and m_open.group(1):
                    # Explicit-language fence inside an open block: previous fence was unclosed.
                    cur_lang = m_open.group(1).lower()
                    buf = []
                else:
                    buf.append(line)

    matching = [
        (idx, lang, body)
        for idx, (lang, body) in enumerate(blocks)
        if lang in allowed and body
    ]
    if matching:
        if extract_code_mode == "first":
            explicit = [b for b in matching if b[1] in explicit_allowed]
            return explicit[0][2] if explicit else matching[0][2]
        explicit = [b for b in matching if b[1] in explicit_allowed]
        if explicit:
            last_exp = explicit[-1]
            later_lean_bare = [
                b
                for b in matching
                if b[0] > last_exp[0]
                and b[1] == ""
                and _LEAN_PROOF_HINT_RE.search(b[2])
            ]
            return later_lean_bare[-1][2] if later_lean_bare else last_exp[2]
        return matching[-1][2]

    for language in languages:
        matches = re.findall(
            rf"```{re.escape(language)}(.*?)```",
            text,
            re.DOTALL | re.IGNORECASE,
        )
        if matches:
            idx = 0 if extract_code_mode == "first" else -1
            return matches[idx].strip()
    return ""


def clean_formal_generation_strict(
    generation: str,
    extract_code_mode: str = "last",
) -> str:
    languages = ["lean4", "lean3", "lean", ""]
    extracted = _extract_code_block_strict(
        generation, languages, extract_code_mode=extract_code_mode
    )
    if extracted:
        return extracted
    return _strip_outer_fences(generation, flags=re.IGNORECASE)


def _find_target_header_line(
    stripped_lines: list[str], formal_statement: str | None
) -> int | None:
    target_name: str | None = None
    if formal_statement:
        m = re.search(
            r"\b(?:theorem|lemma)\s+([^\s:({\[]+)",
            _strip_lean_comments(formal_statement),
        )
        if m:
            target_name = m.group(1)

    matches: list[tuple[int, str | None]] = []
    for i, sline in enumerate(stripped_lines):
        m = _DECL_START_RE.match(sline)
        if m:
            matches.append((i, m.group(2)))

    if not matches:
        return None
    if target_name is not None:
        named = [i for i, name in matches if name == target_name]
        if named:
            return named[-1]
    return matches[-1][0]


def _find_theorem_assign_offset(code_from_header: str) -> int | None:
    """Find ``:=`` terminating the theorem signature (ignoring brackets and ``let ... :=``)."""
    stripped = _strip_lean_comments(code_from_header)
    n = len(stripped)
    i = 0
    depth = 0
    in_let = False
    in_string = False
    open_brackets = "([{⟨"
    close_brackets = ")]}⟩"

    while i < n:
        ch = stripped[i]
        if in_string:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            i += 1
            continue
        if ch in open_brackets:
            depth += 1
            i += 1
            continue
        if ch in close_brackets:
            depth = max(0, depth - 1)
            i += 1
            continue

        if depth == 0:
            if (
                stripped[i : i + 3] == "let"
                and (
                    i == 0 or not (stripped[i - 1].isalnum() or stripped[i - 1] in "_'")
                )
                and (
                    i + 3 == n
                    or not (stripped[i + 3].isalnum() or stripped[i + 3] in "_'")
                )
            ):
                in_let = True
                i += 3
                continue
            if stripped[i : i + 2] == ":=":
                if in_let:
                    in_let = False
                    i += 2
                    continue
                return i
        i += 1
    return None


def _clean_helper_prefix(prefix_lines: list[str]) -> str:
    kept = [line for line in prefix_lines if not _HEADER_BOILERPLATE_RE.match(line)]
    text = "\n".join(kept).strip()
    return (text + "\n\n") if text else ""


def _strip_leading_by(proof_lines: list[str]) -> list[str]:
    if not proof_lines:
        return proof_lines
    first = proof_lines[0].lstrip()
    if first == "by":
        return proof_lines[1:]
    if first.startswith("by "):
        rest = first[3:]
        rest_lines = proof_lines[1:]
        next_indent = ""
        for line in rest_lines:
            if line.strip():
                next_indent = line[: len(line) - len(line.lstrip())]
                break
        return [next_indent + rest] + rest_lines
    return proof_lines


def split_helpers_and_proof(
    lean_code: str, formal_statement: str | None = None
) -> tuple[str, str]:
    """Split generated Lean code into ``(helper_declarations, proof_body)``."""
    code = lean_code.strip()
    if not code:
        return "", ""

    lines = code.splitlines()
    stripped_lines = _strip_lean_comments(code).splitlines()
    header_start_idx = _find_target_header_line(stripped_lines, formal_statement)
    if header_start_idx is None:
        return "", code

    helper_prefix = _clean_helper_prefix(lines[:header_start_idx])
    tail = "\n".join(lines[header_start_idx:])
    assign_offset = _find_theorem_assign_offset(tail)
    if assign_offset is None:
        return "", code

    after_assign = tail[assign_offset + 2 :]
    after_lines = after_assign.splitlines()
    if after_lines:
        proof_first_line = after_lines[0].strip()
        if proof_first_line:
            proof_lines = [proof_first_line] + after_lines[1:]
        else:
            proof_lines = after_lines[1:]
    else:
        proof_lines = []

    proof_lines = _strip_leading_by(proof_lines)
    return helper_prefix, "\n".join(proof_lines).rstrip()


def build_proof_strict(
    generation: str, header: str, formal_statement: str
) -> tuple[str, str | None]:
    """Build a Lean 4 proof with patch-0012 extraction and forbidden screening.

    Returns ``(full_proof_code, forbidden_construct_or_none)``.
    """
    # Lean receives the comment-stripped code, the same text that is screened below.
    # If stripping misreads something, Lean cannot see what the screen did not.
    cleaned = _strip_lean_comments(clean_formal_generation_strict(generation))
    helpers, proof_part = split_helpers_and_proof(
        cleaned, formal_statement=formal_statement or None
    )
    # Not stripped a second time: that could hide text which Lean will receive.
    forbidden = _match_forbidden(helpers + "\n" + proof_part)
    return header + helpers + formal_statement + proof_part, forbidden


# ---------------------------------------------------------------------------
# Kimina response evaluation (both gym_compat and strict)
# ---------------------------------------------------------------------------


def _truncate(text: str, limit: int) -> str:
    return text[:limit] + "<output cut>" if len(text) > limit else text


def evaluate_kimina_response_gym_compat(
    result: dict[str, Any], max_output_characters: int = GYM_MAX_OUTPUT_CHARACTERS
) -> tuple[bool, str]:
    """Pre-0012 NeMo-Gym verdict (``to_sandbox_output`` + ``determine_proof_status``)."""
    if result.get(SERVER_ERROR):
        return False, SERVER_ERROR
    error = result.get("error")
    if error:
        status = "timeout" if "timed out" in str(error) else "error"
        return False, status

    response = result.get("response") or {}
    if "message" in response:
        return False, "error"

    lines = []
    has_error = False
    for message in response.get("messages") or []:
        severity = message.get("severity", "info")
        has_error = has_error or severity == "error"
        pos = message.get("pos") or {}
        lines.append(
            f"{LEAN_FILE}:{pos.get('line', 0)}:{pos.get('column', 0)}: "
            f"{severity}: {message.get('data', '')}"
        )
    stdout = "\n".join(lines) + ("\n" if lines else "")
    if response.get("sorries") and "sorry" not in stdout:
        stdout += f"{LEAN_FILE}:0:0: warning: declaration uses 'sorry'\n"

    if has_error:
        return False, "failed"

    truncated = _truncate(stdout, max_output_characters).lower()
    if _SORRY_WORD_RE.search(truncated) is not None:
        return False, "has_sorry"
    return True, "completed"


def evaluate_kimina_response_strict(result: dict[str, Any]) -> tuple[bool, str]:
    """Patch-0012 hardened verdict on a Kimina ``ReplResponse`` (before statement and axiom check)."""
    if result.get(SERVER_ERROR):
        return False, SERVER_ERROR
    error = result.get("error")
    if error:
        status = "timeout" if "timed out" in str(error) else "error"
        return False, status

    response = result.get("response")
    if not isinstance(response, dict):
        return False, "error"
    if "message" in response or "env" not in response:
        return False, "error"

    has_error = False
    has_sorry_warning = False
    for message in response.get("messages") or []:
        severity = message.get("severity", "info")
        data = str(message.get("data", ""))
        if severity == "error":
            has_error = True
        elif severity == "warning" and _SORRY_STRICT_RE.search(data):
            has_sorry_warning = True

    if has_error:
        return False, "failed"
    if bool(response.get("sorries")) or has_sorry_warning:
        return False, "has_sorry"
    return True, "completed"


# ---------------------------------------------------------------------------
# Statement check: the proved theorem must be the dataset theorem
# ---------------------------------------------------------------------------


STATEMENT_MISMATCH = "statement_mismatch"


def build_statement_check(
    proof_code: str, header: str, formal_statement: str, theorem_name: str
) -> tuple[str, str]:
    """Wrap a strict proof so Lean compares its theorem with the dataset statement.

    The dataset statement is declared as an ``axiom`` between the header and the
    model's code, so nothing the model writes can affect how it is read. After
    the proof, Lean checks that both types are definitionally equal, then
    collects the theorem's axioms.

    Returns ``(code, marker)``. If the types match, Lean logs one message made of
    ``marker`` followed by the axiom names. The marker is random, so model code
    cannot print a matching message.
    """
    if not proof_code.startswith(header):
        raise ValueError(f"Proof for {theorem_name} does not start with the header")
    signature, found = re.subn(r":=\s*by\s*$", "", formal_statement)
    reference = f"{theorem_name}__canonical"
    signature, renamed = re.subn(
        rf"^theorem\s+{re.escape(theorem_name)}(?![\w'])",
        f"axiom {reference}",
        signature,
    )
    if not (found and renamed):
        raise ValueError(
            f"Expected 'theorem {theorem_name} ... := by', got {formal_statement!r}"
        )

    marker = f"statement-ok-{secrets.token_hex(8)}"
    check = f"""run_cmd _root_.Lean.Elab.Command.liftTermElabM do
  let env ← (_root_.Lean.MonadEnv.getEnv :
      _root_.Lean.Elab.Term.TermElabM _root_.Lean.Environment)
  match env.find? `{reference}, env.find? `{theorem_name} with
  | .some expected, .some proved =>
    unless ← _root_.Lean.Meta.isDefEq expected.type proved.type do
      throwError "{STATEMENT_MISMATCH}"
    let axioms ← _root_.Lean.collectAxioms `{theorem_name}
    _root_.Lean.logInfo
      (_root_.String.intercalate " " ("{marker}" :: axioms.toList.map (fun n => n.toString)))
  | _, _ => throwError "{STATEMENT_MISMATCH}: declaration not found"
"""
    code = (
        f"{header}{signature.rstrip()}\n\n{proof_code[len(header) :].rstrip()}\n\n"
        f"{check}"
    )
    return code, marker


def check_statement_output(
    result: dict[str, Any], marker: str
) -> tuple[bool, str, tuple[str, ...]]:
    """Verdict on a :func:`build_statement_check` response: statement and axioms."""
    response = result.get("response") or {}
    messages = response.get("messages") or []
    data = [(m.get("severity"), str(m.get("data", ""))) for m in messages]
    if any(sev == "error" and STATEMENT_MISMATCH in text for sev, text in data):
        return False, STATEMENT_MISMATCH, ()
    ok, status = evaluate_kimina_response_strict(result)
    if not ok:
        return False, f"axiom_check_{status}", ()
    for _, text in data:
        words = text.split()
        if words and words[0] == marker:
            axioms = tuple(words[1:])
            if set(axioms) <= ALLOWED_AXIOMS:
                return True, "proved", axioms
            return False, "disallowed_axioms", axioms
    return False, "no_statement_check", ()


# ---------------------------------------------------------------------------
# Kimina HTTP Client & Dual Verifier
# ---------------------------------------------------------------------------


class KiminaVerifier:
    """Thread-safe HTTP client for Kimina Lean Server supporting dual scoring."""

    def __init__(
        self,
        url: str | None = None,
        api_key: str | None = None,
        timeout: float = 120.0,
        n_retries: int = 3,
        retry_backoff: float = 2.0,
    ) -> None:
        resolved_url = (url or os.environ.get("KIMINA_URL") or "").strip().rstrip("/")
        if not resolved_url:
            raise KiminaServerError(
                "KIMINA_URL is not set. Start a Kimina Lean Server and export "
                "KIMINA_URL=http://<host>:<port> (and KIMINA_API_KEY if required)."
            )
        if not resolved_url.startswith(("http://", "https://")):
            raise KiminaServerError(
                f"KIMINA_URL must use http:// or https://, got {resolved_url!r}"
            )
        self.url = resolved_url
        self.api_key = (
            api_key if api_key is not None else os.environ.get("KIMINA_API_KEY", "")
        )
        self.timeout = float(timeout)
        self.n_retries = int(n_retries)
        self.retry_backoff = float(retry_backoff)

    def _post_check(self, code: str, snippet_id: str) -> dict[str, Any]:
        seconds = max(1, math.ceil(self.timeout))
        body = json.dumps(
            {
                "snippets": [{"id": snippet_id, "code": code}],
                "timeout": seconds,
                "reuse": True,
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        http_timeout = 2.0 * seconds + 180.0
        last_exc: Exception | None = None

        for attempt in range(self.n_retries + 1):
            req = urllib.request.Request(  # noqa: S310
                f"{self.url}/api/check", data=body, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=http_timeout) as resp:  # noqa: S310
                    payload = json.loads(resp.read().decode("utf-8"))
                results = payload.get("results") or []
                if not results:
                    raise KiminaServerError(
                        f"Kimina returned empty results for {snippet_id}"
                    )
                return results[0]
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code not in RETRYABLE_HTTP_CODES or attempt == self.n_retries:
                    break
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_exc = exc
                if attempt == self.n_retries:
                    break
            time.sleep(self.retry_backoff * (2**attempt))

        raise KiminaServerError(
            f"Kimina check failed for {snippet_id} at {self.url} after "
            f"{self.n_retries + 1} attempts: {last_exc}"
        ) from last_exc

    def _check_proof(self, code: str, snippet_id: str, header: str) -> dict[str, Any]:
        """Check model-written code, setting aside a request that alone breaks the server.

        A proof can make the server answer HTTP 500 on every attempt. If the
        server then still checks a trivial snippet, only this request is marked
        as a server error. Anything else raises: an unreachable server, a
        rejected key, other HTTP codes, or a server that fails that snippet too.
        """
        try:
            return self._post_check(code, snippet_id)
        except KiminaServerError as exc:
            cause = exc.__cause__
            if not (isinstance(cause, urllib.error.HTTPError) and cause.code == 500):
                raise
            probe = self._post_check(f"{header}#check Nat\n", f"{snippet_id}-probe")
            if not evaluate_kimina_response_strict(probe)[0]:
                raise
            eval_logger.warning(
                "%s. The server still checks other code: scoring %s as %s.",
                exc,
                snippet_id,
                SERVER_ERROR,
            )
            return {SERVER_ERROR: True}

    def verify_sample(
        self, doc: dict[str, Any], generation: str, sample_idx: int = 0
    ) -> SampleVerdict:
        """Verify one completion and return both ``strict`` and ``gym_compat`` verdicts."""
        name = doc["name"]
        header = doc["header"]
        formal_statement = doc["formal_statement"]

        if not generation or not generation.strip():
            return SampleVerdict(
                strict_passed=False,
                strict_status="empty_generation",
                gym_compat_passed=False,
                gym_compat_status="empty_generation",
            )

        proof_strict, forbidden = build_proof_strict(
            generation, header, formal_statement
        )
        proof_compat = build_proof_gym_compat(generation, header, formal_statement)

        # Evaluate gym_compat first or reuse a single Kimina call when proofs match.
        same_proof = proof_strict == proof_compat

        if forbidden is not None:
            strict_passed = False
            strict_status = "forbidden_construct"
            axioms: tuple[str, ...] = ()
            compat_result = self._check_proof(
                proof_compat, f"{name}-{sample_idx}-compat", header
            )
            gym_passed, gym_status = evaluate_kimina_response_gym_compat(compat_result)
            return SampleVerdict(
                strict_passed=strict_passed,
                strict_status=strict_status,
                gym_compat_passed=gym_passed,
                gym_compat_status=gym_status,
                axioms=axioms,
                forbidden_construct=forbidden,
            )

        strict_result = self._check_proof(
            proof_strict, f"{name}-{sample_idx}-strict", header
        )
        strict_ok, strict_status = evaluate_kimina_response_strict(strict_result)

        if same_proof:
            gym_passed, gym_status = evaluate_kimina_response_gym_compat(strict_result)
        else:
            compat_result = self._check_proof(
                proof_compat, f"{name}-{sample_idx}-compat", header
            )
            gym_passed, gym_status = evaluate_kimina_response_gym_compat(compat_result)

        axioms = ()
        if strict_ok:
            check_code, marker = build_statement_check(
                proof_strict, header, formal_statement, name
            )
            check_result = self._check_proof(
                check_code, f"{name}-{sample_idx}-axioms", header
            )
            strict_ok, strict_status, axioms = check_statement_output(
                check_result, marker
            )

        return SampleVerdict(
            strict_passed=strict_ok,
            strict_status=strict_status,
            gym_compat_passed=gym_passed,
            gym_compat_status=gym_status,
            axioms=axioms,
            forbidden_construct=None,
        )

    def verify_batch(
        self,
        doc: dict[str, Any],
        generations: list[str],
        max_workers: int = 32,
    ) -> list[SampleVerdict]:
        """Concurrently verify all ``generations`` for a single theorem."""
        if not generations:
            return []
        workers = max(1, min(max_workers, len(generations)))
        if workers == 1:
            return [
                self.verify_sample(doc, gen, idx) for idx, gen in enumerate(generations)
            ]
        verdicts: list[SampleVerdict | None] = [None] * len(generations)
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(self.verify_sample, doc, gen, idx): idx
                for idx, gen in enumerate(generations)
            }
            for fut in concurrent.futures.as_completed(futures):
                idx = futures[fut]
                verdicts[idx] = fut.result()
        return [v for v in verdicts if v is not None]
