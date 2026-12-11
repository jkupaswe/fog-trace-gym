#!/usr/bin/env python3
"""Zero-Leakage Inference-Time Code Sensors for Exp CL-02 (`y_public`, `y_fuzz`, `y_spec`).

ARCHITECTURAL INVARIANT (Enforced by Gate A1 AST & Signature Audit):
Every function in this file receives ONLY subsets of:
    `(prompt, entry_point, public_assert, candidate_code, blind_spec_asserts)`
No function, import, or identifier in this file ever references reference solutions
or hidden evaluation test inputs.
"""

from __future__ import annotations

import ast
import re
from typing import Any

from cl02_sandbox import run_sandbox_sensor_suite


# ---------------------------------------------------------------------------
# Prompt Templates (`0%` DSL Wrapper Tax — Direct Python Code Synthesis)
# ---------------------------------------------------------------------------


def build_code_initial_prompt(prompt: str, entry_point: str, public_assert: str) -> str:
    _ = public_assert  # `public_assert` is already embedded inside visible `prompt`
    return (
        f"{prompt.strip()}\n\n"
        f"Implement the Python 3 function `{entry_point}` to solve the task above "
        "(handle edge cases such as empty inputs, zeros, negatives, and duplicates cleanly). "
        "Output ONLY valid Python 3 code inside a single ```python ... ``` block with no top-level test assertions or print statements."
    )


def build_blind_spec_prompt(prompt: str, entry_point: str) -> str:
    """Blinded to `candidate_code`: takes ONLY `(prompt, entry_point)`."""
    return (
        f"{prompt.strip()}\n\n"
        f"Without writing the implementation of `{entry_point}`, write exactly 3 distinct Python `assert {entry_point}(...) == ...` "
        "statements testing edge cases (such as boundary values, empty/singleton inputs, ties, or negative/zero values) "
        "different from the example above. Output ONLY 3 `assert` lines, one per line."
    )


def build_code_repair_prompt(
    prompt: str,
    entry_point: str,
    candidate_code: str,
    clearing_diagnostics: list[str],
    is_reset_turn: bool = False,
) -> str:
    diag_text = "\n".join(f"- {d}" for d in clearing_diagnostics)
    trimmed_code = candidate_code.strip()
    if len(trimmed_code) > 1600:
        trimmed_code = trimmed_code[:1600] + "\n# ..."
    if is_reset_turn:
        return (
            f"{prompt.strip()}\n\n"
            f"Previous candidate implementation of `{entry_point}`:\n```python\n{trimmed_code}\n```\n\n"
            f"Automated runtime checks reported unresolved failures:\n{diag_text}\n\n"
            f"Re-think the algorithm and edge-case invariants for `{entry_point}` from scratch. "
            "Make sure the visible example still passes while fixing any real bug above, and output ONLY valid Python 3 code inside a single ```python ... ``` block."
        )
    return (
        f"{prompt.strip()}\n\n"
        f"Previous candidate implementation of `{entry_point}`:\n```python\n{trimmed_code}\n```\n\n"
        f"Automated runtime checks reported:\n{diag_text}\n\n"
        f"Carefully inspect `{entry_point}`. Fix any real syntax, logic, mutation, or boundary bug while keeping the visible example passing "
        "(if an automated edge-case assertion contradicts the problem statement, obey the problem statement). "
        "Output ONLY the complete corrected Python 3 code inside a single ```python ... ``` block."
    )


# ---------------------------------------------------------------------------
# Deterministic Markdown-Fence Python Extractor & Blinded Assert Parser
# ---------------------------------------------------------------------------


def _strip_top_level_asserts_and_prints(code: str) -> str:
    """If `code` parses cleanly, remove module-level `assert` and `print(...)` self-tests."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    lines = code.splitlines(keepends=True)
    drop_ranges: list[tuple[int, int]] = []
    for stmt in tree.body:
        is_top_assert = isinstance(stmt, ast.Assert)
        is_top_print = (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Call)
            and isinstance(stmt.value.func, ast.Name)
            and stmt.value.func.id == "print"
        )
        is_main_guard = (
            isinstance(stmt, ast.If)
            and isinstance(stmt.test, ast.Compare)
            and isinstance(stmt.test.left, ast.Name)
            and stmt.test.left.id == "__name__"
        )
        if is_top_assert or is_top_print or is_main_guard:
            start_ln = getattr(stmt, "lineno", None)
            end_ln = getattr(stmt, "end_lineno", start_ln)
            if start_ln is not None and end_ln is not None:
                drop_ranges.append((start_ln, end_ln))

    if not drop_ranges:
        return code

    drop_line_nums = {ln for s, e in drop_ranges for ln in range(s, e + 1)}
    kept = [line for idx, line in enumerate(lines, start=1) if idx not in drop_line_nums]
    cleaned = "".join(kept).strip()
    try:
        ast.parse(cleaned)
        return cleaned
    except SyntaxError:
        return code


def extract_python_code(candidate_code: str, entry_point: str) -> str:
    """Deterministically strip markdown fences and trailing self-test assertions/prints."""
    raw = str(candidate_code).strip()
    if not raw:
        return ""

    blocks = re.findall(r"```(?:python3|python|py)?\s*\n(.*?)```", raw, flags=re.DOTALL | re.IGNORECASE)
    picked = ""
    if blocks:
        for b in blocks:
            if re.search(rf"\bdef\s+{re.escape(entry_point)}\b", b) or re.search(
                rf"\b{re.escape(entry_point)}\s*=", b
            ):
                picked = b.strip()
                break
        if not picked:
            picked = max(blocks, key=len).strip()
    else:
        # Handle truncated unclosed ```python fence
        unclosed = re.match(r"^```(?:python3|python|py)?\s*\n(.*)$", raw, flags=re.DOTALL | re.IGNORECASE)
        if unclosed:
            picked = unclosed.group(1).strip()
        else:
            picked = raw

    picked = re.sub(r"```\s*$", "", picked).strip()
    return _strip_top_level_asserts_and_prints(picked)


def parse_blind_spec_asserts(
    raw_spec_output: str,
    entry_point: str,
    public_assert: str,
) -> list[str]:
    """Filter blinded `y_spec` output to up to 3 syntax-valid `assert entry_point(...)` lines distinct from `public_assert`."""
    pub_last_line = public_assert.strip().splitlines()[-1].strip()
    try:
        pub_dump = ast.dump(ast.parse(pub_last_line))
    except SyntaxError:
        pub_dump = ""

    # Prepend any import lines included in `public_assert` (e.g. `import math`) when running
    pub_imports = [
        ln.strip()
        for ln in public_assert.strip().splitlines()[:-1]
        if ln.strip().startswith(("import ", "from "))
    ]
    import_prefix = ("\n".join(pub_imports) + "\n") if pub_imports else ""

    cleaned_text = re.sub(r"```(?:python3|python|py)?", "", str(raw_spec_output), flags=re.IGNORECASE)
    cleaned_text = cleaned_text.replace("```", "")

    valid_asserts: list[str] = []
    seen_dumps: set[str] = {pub_dump} if pub_dump else set()

    for raw_ln in cleaned_text.splitlines():
        ln = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", raw_ln).strip()
        if not ln.startswith("assert "):
            continue
        try:
            tree = ast.parse(ln)
        except SyntaxError:
            continue
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
            continue
        has_ep_call = any(
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == entry_point
            for node in ast.walk(tree)
        )
        if not has_ep_call:
            continue
        d = ast.dump(tree)
        if d in seen_dumps:
            continue
        seen_dumps.add(d)
        valid_asserts.append(import_prefix + ln)
        if len(valid_asserts) >= 3:
            break

    return valid_asserts


# ---------------------------------------------------------------------------
# Safe AST Extraction of Public Example Call Arguments & Fuzz Probe Synthesis
# ---------------------------------------------------------------------------


def _eval_safe_literal_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        val = _eval_safe_literal_node(node.operand)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return -val if isinstance(node.op, ast.USub) else +val
        raise ValueError("Non-numeric unary operand")
    if isinstance(node, ast.Tuple):
        return tuple(_eval_safe_literal_node(e) for e in node.elts)
    if isinstance(node, ast.List):
        return [_eval_safe_literal_node(e) for e in node.elts]
    if isinstance(node, ast.Set):
        return {_eval_safe_literal_node(e) for e in node.elts}
    if isinstance(node, ast.Dict):
        return {
            _eval_safe_literal_node(k): _eval_safe_literal_node(v)
            for k, v in zip(node.keys, node.values)
            if k is not None
        }
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fname = node.func.id
        if fname in ("set", "tuple", "list", "frozenset") and len(node.args) <= 1 and not node.keywords:
            inner = _eval_safe_literal_node(node.args[0]) if node.args else ()
            return {"set": set, "tuple": tuple, "list": list, "frozenset": frozenset}[fname](inner)
    raise ValueError(f"Unsupported AST literal node: {type(node).__name__}")


def _to_safe_code_repr(val: Any) -> str:
    if isinstance(val, set):
        if not val:
            return "set()"
        return "set([" + ", ".join(_to_safe_code_repr(x) for x in _repr_sorted(val)) + "])"
    if isinstance(val, frozenset):
        return "frozenset([" + ", ".join(_to_safe_code_repr(x) for x in _repr_sorted(val)) + "])"
    if isinstance(val, tuple):
        if len(val) == 1:
            return f"({_to_safe_code_repr(val[0])},)"
        return "(" + ", ".join(_to_safe_code_repr(x) for x in val) + ")"
    if isinstance(val, list):
        return "[" + ", ".join(_to_safe_code_repr(x) for x in val) + "]"
    if isinstance(val, dict):
        items = ", ".join(f"{_to_safe_code_repr(k)}: {_to_safe_code_repr(v)}" for k, v in val.items())
        return "{" + items + "}"
    return repr(val)


def _repr_sorted(iterable: Any) -> list[Any]:
    return sorted(list(iterable), key=lambda x: (type(x).__name__, repr(x)))


def extract_public_call_args(public_assert: str, entry_point: str) -> tuple[bool, tuple[Any, ...]]:
    """Extract concrete positional argument tuple `public_args` from `public_assert` via AST."""
    try:
        tree = ast.parse(public_assert)
    except SyntaxError:
        return False, ()

    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == entry_point
            and not node.keywords
        ):
            try:
                args = tuple(_eval_safe_literal_node(a) for a in node.args)
                return True, args
            except Exception:
                continue
    return False, ()


def _single_value_mutations(v: Any) -> list[Any]:
    if isinstance(v, bool):
        return [not v]
    if isinstance(v, int):
        cands = [0, 1, -1, -v if v != 0 else 2, v + 1, v - 1, v * 2]
        return cands
    if isinstance(v, float):
        return [0.0, 1.0, -1.0, -v, v + 0.5, v * 2.0, 1e-6]
    if isinstance(v, str):
        out = ["", v[:1], v[::-1], v + v, "a", " "]
        if v.isalpha():
            out.append(v.swapcase())
        return out
    if isinstance(v, (list, tuple, set)):
        ctor = type(v)
        elems = list(v)
        out_c: list[Any] = [ctor()]
        if elems:
            out_c.append(ctor(elems[:1]))
            if not isinstance(v, set):
                out_c.append(ctor(elems[:1] * 2))
                out_c.append(ctor(elems[::-1]))
                out_c.append(ctor(elems + elems[:1]))
                try:
                    out_c.append(ctor(sorted(elems)))
                except TypeError:
                    pass
            if all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in elems):
                out_c.append(ctor([0 for _ in elems]))
                out_c.append(ctor([-x for x in elems]))
        return out_c
    if isinstance(v, dict):
        items = list(v.items())
        out_d: list[Any] = [{}]
        if items:
            out_d.append(dict(items[:1]))
        return out_d
    return []


def synthesize_fuzz_probes(public_assert: str, entry_point: str, target_max: int = 10) -> tuple[bool, str, list[str]]:
    """Deterministically synthesize `8–12` type-preserving boundary & metamorphic probe tuples."""
    ok, pub_args = extract_public_call_args(public_assert, entry_point)
    if not ok or len(pub_args) == 0:
        return False, "()", []

    pub_code = _to_safe_code_repr(pub_args)
    seen_codes: set[str] = {pub_code}
    probe_codes: list[str] = []

    per_arg_muts = [_single_value_mutations(v) for v in pub_args]

    # Round-robin across argument positions so multi-arg functions fuzz all arguments evenly
    max_depth = max((len(m) for m in per_arg_muts), default=0)
    for depth in range(max_depth):
        for arg_idx, mut_list in enumerate(per_arg_muts):
            if depth >= len(mut_list):
                continue
            cand_tuple = tuple(
                mut_list[depth] if j == arg_idx else pub_args[j]
                for j in range(len(pub_args))
            )
            c_repr = _to_safe_code_repr(cand_tuple)
            if c_repr not in seen_codes:
                seen_codes.add(c_repr)
                probe_codes.append(c_repr)
                if len(probe_codes) >= target_max:
                    return True, pub_code, probe_codes

    # Joint boundary combination (e.g. all args at first boundary value: `(0, 0)` or `([], [])`)
    if len(pub_args) >= 2 and all(len(m) > 0 for m in per_arg_muts):
        for d in range(min(3, min(len(m) for m in per_arg_muts))):
            joint = tuple(m[d] for m in per_arg_muts)
            c_repr = _to_safe_code_repr(joint)
            if c_repr not in seen_codes:
                seen_codes.add(c_repr)
                probe_codes.append(c_repr)
                if len(probe_codes) >= target_max:
                    break

    return True, pub_code, probe_codes


# ---------------------------------------------------------------------------
# Three Public Zero-Leakage Sensor Functions (`y_public`, `y_fuzz`, `y_spec`)
# ---------------------------------------------------------------------------


def evaluate_candidate_sensors(
    prompt: str,
    entry_point: str,
    public_assert: str,
    candidate_code: str,
    blind_spec_asserts: list[str],
) -> dict[str, Any]:
    """Run `y_public`, `y_fuzz`, and `y_spec` in one isolated `1.5s`, `768 MB` sandbox pass."""
    _ = prompt
    code_clean = extract_python_code(candidate_code, entry_point)
    if not code_clean:
        return {
            "clean_code": "",
            "public_fail": True,
            "public_diag": "[PUBLIC_FAIL] Empty Python code output.",
            "fuzz_fail": False,
            "fuzz_fail_frac": 0.0,
            "fuzz_n_probes": 0,
            "fuzz_n_failed": 0,
            "fuzz_diags": [],
            "spec_fail": False,
            "spec_fail_frac": 0.0,
            "spec_n_asserts": len(blind_spec_asserts),
            "spec_n_failed": 0,
            "spec_diags": [],
            "behavioral_sig": ("<EMPTY>",),
            "failure_signature": ("PUBLIC_EMPTY", (), ()),
        }

    try:
        ast.parse(code_clean)
    except SyntaxError as exc:
        diag = f"[PUBLIC_FAIL] SyntaxError at line {exc.lineno}: {exc.msg}"
        return {
            "clean_code": code_clean,
            "public_fail": True,
            "public_diag": diag,
            "fuzz_fail": False,
            "fuzz_fail_frac": 0.0,
            "fuzz_n_probes": 0,
            "fuzz_n_failed": 0,
            "fuzz_diags": [],
            "spec_fail": False,
            "spec_fail_frac": 0.0,
            "spec_n_asserts": len(blind_spec_asserts),
            "spec_n_failed": 0,
            "spec_diags": [],
            "behavioral_sig": (f"<SYNTAX_ERR:{exc.lineno}>",),
            "failure_signature": (f"SYNTAX:{exc.msg}", (), ()),
        }

    has_pub_args, pub_code, probe_codes = synthesize_fuzz_probes(
        public_assert=public_assert,
        entry_point=entry_point,
        target_max=10,
    )

    sbx = run_sandbox_sensor_suite(
        code=code_clean,
        entry_point=entry_point,
        public_assert=public_assert,
        has_public_args=has_pub_args,
        public_args_code=pub_code,
        probe_args_codes=probe_codes,
        spec_asserts=blind_spec_asserts,
        timeout_sec=1.5,
    )

    public_fail = bool(sbx.get("public_fail", True))
    pub_diag_raw = str(sbx.get("public_diag", "")).strip()
    public_diag = f"[PUBLIC_FAIL] {pub_diag_raw}" if (public_fail and pub_diag_raw) else ""

    fuzz_res = sbx.get("fuzz_results", [])
    n_probes = len(fuzz_res)
    failed_fuzz = [r["reason"] for r in fuzz_res if not r.get("ok", False)]
    n_fuzz_fail = len(failed_fuzz)
    fuzz_fail_frac = (n_fuzz_fail / float(n_probes)) if n_probes > 0 else 0.0
    fuzz_diags = [f"[FUZZ_FAIL] {msg}" for msg in failed_fuzz[:2]]

    spec_res = sbx.get("spec_results", [])
    n_specs = len(spec_res)
    failed_specs = [r["reason"] for r in spec_res if not r.get("ok", False)]
    failed_spec_stmts = tuple(r["assert_stmt"] for r in spec_res if not r.get("ok", False))
    n_spec_fail = len(failed_specs)
    spec_fail_frac = (n_spec_fail / float(n_specs)) if n_specs > 0 else 0.0
    spec_diags = [f"[SPEC_FAIL] {msg}" for msg in failed_specs[:2]]

    sig_tuple = tuple(str(x) for x in sbx.get("sig", ["<NO_SIG>"]))
    fuzz_sig = tuple(msg[:64] for msg in failed_fuzz)
    pub_sig = pub_diag_raw[:64] if public_fail else ""

    return {
        "clean_code": code_clean,
        "public_fail": public_fail,
        "public_diag": public_diag,
        "fuzz_fail": n_fuzz_fail > 0,
        "fuzz_fail_frac": round(fuzz_fail_frac, 6),
        "fuzz_n_probes": n_probes,
        "fuzz_n_failed": n_fuzz_fail,
        "fuzz_diags": fuzz_diags,
        "spec_fail": n_spec_fail > 0,
        "spec_fail_frac": round(spec_fail_frac, 6),
        "spec_n_asserts": n_specs,
        "spec_n_failed": n_spec_fail,
        "spec_diags": spec_diags,
        "behavioral_sig": sig_tuple,
        "failure_signature": (pub_sig, fuzz_sig, failed_spec_stmts),
    }


def y_public(prompt: str, entry_point: str, public_assert: str, candidate_code: str) -> dict[str, Any]:
    rep = evaluate_candidate_sensors(prompt, entry_point, public_assert, candidate_code, [])
    return {
        "public_fail": rep["public_fail"],
        "public_diag": rep["public_diag"],
        "clean_code": rep["clean_code"],
        "behavioral_sig": rep["behavioral_sig"],
    }


def y_fuzz(prompt: str, entry_point: str, public_assert: str, candidate_code: str) -> dict[str, Any]:
    rep = evaluate_candidate_sensors(prompt, entry_point, public_assert, candidate_code, [])
    return {
        "fuzz_fail": rep["fuzz_fail"],
        "fuzz_fail_frac": rep["fuzz_fail_frac"],
        "fuzz_n_probes": rep["fuzz_n_probes"],
        "fuzz_n_failed": rep["fuzz_n_failed"],
        "fuzz_diags": rep["fuzz_diags"],
        "behavioral_sig": rep["behavioral_sig"],
    }


def y_spec(
    prompt: str,
    entry_point: str,
    public_assert: str,
    candidate_code: str,
    blind_spec_asserts: list[str],
) -> dict[str, Any]:
    rep = evaluate_candidate_sensors(prompt, entry_point, public_assert, candidate_code, blind_spec_asserts)
    return {
        "spec_fail": rep["spec_fail"],
        "spec_fail_frac": rep["spec_fail_frac"],
        "spec_n_asserts": rep["spec_n_asserts"],
        "spec_n_failed": rep["spec_n_failed"],
        "spec_diags": rep["spec_diags"],
    }
