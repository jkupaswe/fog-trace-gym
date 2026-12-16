#!/usr/bin/env python3
"""5 Pre-Registered Multi-Agent & Solo Coordination Protocols for Exp SWARM-01.

Strictly zero-leakage module: accesses ONLY `public_task` fields and visible `y_ci` sandbox callbacks.
Contains ZERO references to held-out oracles or reference implementations.

Arms:
- `Arm 0_Solo_Seq`: Single-agent sequential full-class coder + `y_ci` Metropolis repair (`r <= 2`).
- `Arm 1_Prose_Swarm`: Conversational Coordinator -> `K` parallel prose+code Workers -> `y_ci` + LLM Peer Reviewer.
- `Arm 2_Paraphrase_Exec`: Coordinator `1-2` sentence `SPEC_BRIEF` paraphrases -> `K` parallel `Code-Only` Workers + `y_ci`.
- `Arm 3_SQLite_Verbatim`: `$0` AST `__init__` flange -> `sqlite3` WAL ledger (with verbatim docstrings) -> `K` parallel `Code-Only` Workers + SQL Metropolis trigger.
- `Arm 4_SQLite_ZeroProse`: Pure zero-prose `sqlite3` WAL ledger (`verbatim_docstring = NULL`, 100% AST docstring/comment stripped) -> `K` parallel `Code-Only` Workers + SQL Metropolis trigger.
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path
import re
import tempfile
from typing import Any, Callable

from swarm01_sandbox import (
    count_pure_code_ast_and_prose_tokens,
    extract_python_block,
    strip_all_docstrings_ast,
)
from swarm01_sqlite_ledger import (
    SQLiteSwarmLedger,
    compute_ci_energy,
    graft_methods_into_skeleton,
    is_init_unimplemented_stub,
)

ARM_NAMES = (
    "Arm_0_Solo_Seq",
    "Arm_1_Prose_Swarm",
    "Arm_2_Paraphrase_Exec",
    "Arm_3_SQLite_Verbatim",
    "Arm_4_SQLite_ZeroProse",
)

CODE_ONLY_SYSTEM_PROMPT = (
    "You are an expert Python software engineer. Output ONLY valid executable Python code. "
    "Do NOT output markdown prose, explanations, conversational filler, or docstrings."
)

PROSE_SWARM_SYSTEM_PROMPT = (
    "You are a collaborative software engineering agent working in a multi-agent team."
)


class SwarmDAGRecorder:
    """Critical-path (`T_crit_ms`), total compute (`Total_Compute_ms`), and token-bureaucracy ledger."""

    def __init__(self, tokenizer: Any = None) -> None:
        self.tokenizer = tokenizer
        self.t_crit_ms: float = 0.0
        self.total_compute_ms: float = 0.0
        self.total_prefill_tokens: int = 0
        self.total_gen_tokens: int = 0
        self.total_code_ast_tokens: int = 0
        self.total_non_ast_prose_tokens: int = 0
        self.llm_calls: int = 0
        self.ci_calls: int = 0
        self.events: list[dict[str, Any]] = []

    def _account_call(
        self,
        role: str,
        call_res: dict[str, Any],
        extracted_code: str,
        pure_prose_turn: bool = False,
    ) -> dict[str, Any]:
        p_tok = int(call_res.get("prompt_tokens", 0))
        raw_text = str(call_res.get("text", ""))
        if pure_prose_turn:
            g_tok, _, _ = count_pure_code_ast_and_prose_tokens(raw_text, "", self.tokenizer)
            c_tok = 0
            pr_tok = g_tok
        else:
            g_tok, c_tok, pr_tok = count_pure_code_ast_and_prose_tokens(
                raw_text, extracted_code, self.tokenizer
            )
        # Prefer exact generated token count from model runner when available
        if "gen_tokens" in call_res and int(call_res["gen_tokens"]) > 0:
            exact_g = int(call_res["gen_tokens"])
            if pure_prose_turn:
                g_tok, c_tok, pr_tok = exact_g, 0, exact_g
            else:
                g_tok = exact_g
                c_tok = min(g_tok, c_tok)
                pr_tok = max(0, g_tok - c_tok)

        turn_ms = float(call_res.get("turn_ms", 0.0))
        ttft_ms = float(call_res.get("ttft_ms", 0.0))
        decode_ms = float(call_res.get("decode_ms", 0.0))

        self.total_prefill_tokens += p_tok
        self.total_gen_tokens += g_tok
        self.total_code_ast_tokens += c_tok
        self.total_non_ast_prose_tokens += pr_tok
        self.llm_calls += 1

        return {
            "role": role,
            "prompt_tokens": p_tok,
            "gen_tokens": g_tok,
            "code_ast_tokens": c_tok,
            "non_ast_prose_tokens": pr_tok,
            "ttft_ms": round(ttft_ms, 3),
            "decode_ms": round(decode_ms, 3),
            "turn_ms": round(turn_ms, 3),
        }

    def record_sequential_turn(
        self,
        stage: str,
        role: str,
        call_res: dict[str, Any],
        extracted_code: str = "",
        pure_prose_turn: bool = False,
    ) -> dict[str, Any]:
        rec = self._account_call(role, call_res, extracted_code, pure_prose_turn=pure_prose_turn)
        self.t_crit_ms += rec["turn_ms"]
        self.total_compute_ms += rec["turn_ms"]
        self.events.append({"kind": "sequential_llm", "stage": stage, **rec})
        return rec

    def record_parallel_wave(
        self,
        stage: str,
        worker_items: list[tuple[str, dict[str, Any], str]],
    ) -> dict[str, Any]:
        """Record `k` concurrent worker calls: `T_crit += max(turn_ms)`, `Total_Compute += sum(turn_ms)`."""
        if not worker_items:
            return {"max_turn_ms": 0.0, "sum_turn_ms": 0.0, "n_workers": 0}
        recs: list[dict[str, Any]] = []
        for role, call_res, ext_code in worker_items:
            recs.append(self._account_call(role, call_res, ext_code, pure_prose_turn=False))
        max_ms = max(r["turn_ms"] for r in recs)
        sum_ms = sum(r["turn_ms"] for r in recs)
        self.t_crit_ms += max_ms
        self.total_compute_ms += sum_ms
        wave_info = {
            "kind": "parallel_worker_wave",
            "stage": stage,
            "n_workers": len(recs),
            "max_turn_ms": round(max_ms, 3),
            "sum_turn_ms": round(sum_ms, 3),
            "workers": recs,
        }
        self.events.append(wave_info)
        return wave_info

    def record_ci_eval(self, stage: str, ci_res: dict[str, Any], energy: float) -> None:
        exec_ms = float(ci_res.get("exec_ms", 0.0))
        self.t_crit_ms += exec_ms
        self.total_compute_ms += exec_ms
        self.ci_calls += 1
        self.events.append(
            {
                "kind": "ci_sandbox",
                "stage": stage,
                "exec_ms": round(exec_ms, 3),
                "ci_energy": energy,
                "passed_tests": int(ci_res.get("passed_tests", 0)),
                "total_tests": int(ci_res.get("total_tests", 0)),
            }
        )

    def summary(self) -> dict[str, Any]:
        bureaucracy = (
            self.total_non_ast_prose_tokens / float(self.total_gen_tokens)
            if self.total_gen_tokens > 0
            else 0.0
        )
        return {
            "t_crit_ms": round(self.t_crit_ms, 3),
            "total_compute_ms": round(self.total_compute_ms, 3),
            "total_prefill_tokens": self.total_prefill_tokens,
            "total_gen_tokens": self.total_gen_tokens,
            "total_code_ast_tokens": self.total_code_ast_tokens,
            "total_non_ast_prose_tokens": self.total_non_ast_prose_tokens,
            "bureaucracy_ratio": round(bureaucracy, 6),
            "llm_calls": self.llm_calls,
            "ci_calls": self.ci_calls,
            "dag_events": self.events,
        }


def _summarize_ci_errors(ci_res: dict[str, Any]) -> str:
    if not ci_res.get("syntax_ok", False) or not ci_res.get("import_ok", False):
        return str(ci_res.get("syntax_or_import_error", "SyntaxOrImportError"))
    lines: list[str] = []
    for tr in ci_res.get("per_test_results", []):
        if not tr.get("passed", False):
            lines.append(f"- {tr['test_class']}.{tr['test_name']}: {tr['error']}")
    return "\n".join(lines) if lines else "All visible smoke tests passed."


def _failing_methods_from_ci(
    method_to_tc: dict[str, str],
    parse_errors: dict[str, str],
    ci_res: dict[str, Any],
) -> tuple[list[str], dict[str, str]]:
    """Return `(failing_method_names, error_by_method)` from `y_ci` execution."""
    err_by_tc: dict[str, str] = {}
    for tr in ci_res.get("per_test_results", []):
        if not tr.get("passed", False) and tr.get("test_class") not in err_by_tc:
            err_by_tc[str(tr["test_class"])] = str(tr.get("error", "SmokeTestFailed"))
    per_cls = ci_res.get("per_class_passed", {})
    global_err = str(ci_res.get("syntax_or_import_error", "")).strip()

    failing: list[str] = []
    err_by_m: dict[str, str] = {}
    for m_name, tc_name in method_to_tc.items():
        if m_name in parse_errors:
            failing.append(m_name)
            err_by_m[m_name] = parse_errors[m_name]
        elif not ci_res.get("syntax_ok", False) or not ci_res.get("import_ok", False):
            failing.append(m_name)
            err_by_m[m_name] = global_err or "ModuleImportError"
        elif not bool(per_cls.get(tc_name, False)):
            failing.append(m_name)
            err_by_m[m_name] = err_by_tc.get(tc_name, global_err or "AssertionError")
    return failing, err_by_m


def _ensure_imports_prepended(code_str: str, import_statements: list[str]) -> str:
    missing = [imp.strip() for imp in import_statements if imp.strip() and imp.strip() not in code_str]
    if not missing:
        return code_str
    return "\n".join(missing) + "\n\n" + code_str


def _compute_within_loop_method_thrash(
    r0_ci_res: dict[str, Any],
    final_ci_res: dict[str, Any],
    method_to_tc: dict[str, str],
) -> tuple[int, int]:
    """Return `(n_r0_passing_methods_regressed, n_r0_passing_methods)` on visible `y_ci`."""
    r0_cls = r0_ci_res.get("per_class_passed", {})
    fin_cls = final_ci_res.get("per_class_passed", {})
    r0_pass = 0
    regressed = 0
    for _, tc in method_to_tc.items():
        if bool(r0_cls.get(tc, False)):
            r0_pass += 1
            if not bool(fin_cls.get(tc, False)):
                regressed += 1
    return regressed, r0_pass


# ==============================================================================
# ARM 0: Single-Agent Sequential Monolith (`Arm_0_Solo_Seq`)
# ==============================================================================
def run_arm0_solo_seq(
    public_task: dict[str, Any],
    llm_call_fn: Callable[[list[dict[str, str]], int], dict[str, Any]],
    ci_eval_fn: Callable[[str], dict[str, Any]],
    tokenizer: Any = None,
    max_repair_rounds: int = 2,
) -> dict[str, Any]:
    dag = SwarmDAGRecorder(tokenizer=tokenizer)
    k = int(public_task["num_methods"])
    cls_name = str(public_task["class_name"])
    skel = str(public_task["base_skeleton"])
    y_ci_src = str(public_task["y_ci_code"])
    imports = list(public_task.get("import_statements", []))
    m_to_tc = dict(public_task["method_to_test_class"])

    user_r0 = (
        f"Implement the complete Python class `{cls_name}` with all methods fully working.\n"
        f"Preserve all imports, `__init__` attributes, and method signatures.\n\n"
        f"CLASS SKELETON:\n```python\n{skel}\n```\n\n"
        f"VISIBLE SMOKE TESTS:\n```python\n{y_ci_src}\n```\n\n"
        f"Return ONLY the complete executable Python module."
    )
    res0 = llm_call_fn(
        [
            {"role": "system", "content": CODE_ONLY_SYSTEM_PROMPT},
            {"role": "user", "content": user_r0},
        ],
        896,
    )
    cand0 = extract_python_block(res0["text"])
    if cand0:
        cand0 = _ensure_imports_prepended(cand0, imports)
    else:
        cand0 = skel
    dag.record_sequential_turn("r0_solo_generate", "solo_coder", res0, extracted_code=cand0)

    ci0 = ci_eval_fn(cand0)
    e0 = compute_ci_energy(ci0, k)
    dag.record_ci_eval("r0_ci", ci0, e0)

    curr_code, curr_ci, curr_e = cand0, ci0, e0
    r0_ci = ci0
    metropolis_rejections = 0
    rounds_used = 0

    for r in range(1, max_repair_rounds + 1):
        if curr_e == 0.0:
            break
        rounds_used = r
        err_report = _summarize_ci_errors(curr_ci)
        user_rep = (
            f"Your implementation of `{cls_name}` failed visible smoke tests:\n"
            f"{err_report}\n\n"
            f"CURRENT IMPLEMENTATION:\n```python\n{curr_code}\n```\n\n"
            f"Fix the failing methods without breaking passing ones. Return ONLY the complete Python module."
        )
        res_r = llm_call_fn(
            [
                {"role": "system", "content": CODE_ONLY_SYSTEM_PROMPT},
                {"role": "user", "content": user_rep},
            ],
            896,
        )
        cand_r = extract_python_block(res_r["text"])
        if cand_r:
            cand_r = _ensure_imports_prepended(cand_r, imports)
        dag.record_sequential_turn(f"r{r}_solo_repair", "solo_coder", res_r, extracted_code=cand_r)

        ci_r = ci_eval_fn(cand_r or skel)
        e_r = compute_ci_energy(ci_r, k)
        dag.record_ci_eval(f"r{r}_ci", ci_r, e_r)

        if e_r < curr_e:
            curr_code, curr_ci, curr_e = cand_r, ci_r, e_r
        else:
            metropolis_rejections += 1

    thrash_num, thrash_den = _compute_within_loop_method_thrash(r0_ci, curr_ci, m_to_tc)
    return {
        "arm": "Arm_0_Solo_Seq",
        "task_id": public_task["task_id"],
        "final_code": curr_code,
        "final_ci_res": curr_ci,
        "r0_ci_energy": e0,
        "final_ci_energy": curr_e,
        "repair_rounds_used": rounds_used,
        "metropolis_rejections": metropolis_rejections,
        "reviewer_false_alarms": 0,
        "reviewer_checks": 0,
        "within_loop_method_thrash_num": thrash_num,
        "within_loop_method_thrash_den": thrash_den,
        "trace_artifacts": {"r0_raw_head": res0["text"][:900]},
        **dag.summary(),
    }


# ==============================================================================
# ARM 1: Conversational Prose Swarm + LLM Peer Reviewer (`Arm_1_Prose_Swarm`)
# ==============================================================================
_REVISE_METHODS_RE = re.compile(r"REVISE_METHODS\s*:\s*(.+)", re.IGNORECASE)


def _parse_peer_reviewer_verdict(
    review_text: str,
    valid_methods: list[str],
) -> tuple[bool, list[str]]:
    txt = review_text or ""
    approved = bool(re.search(r"VERDICT\s*:\s*APPROVED\b", txt, re.IGNORECASE))
    rev_methods: list[str] = []
    m = _REVISE_METHODS_RE.search(txt)
    if m:
        raw_list = m.group(1)
        for name in valid_methods:
            if re.search(rf"\b{re.escape(name)}\b", raw_list):
                rev_methods.append(name)
    if not approved and not rev_methods:
        for name in valid_methods:
            if re.search(rf"\b{re.escape(name)}\b", txt):
                rev_methods.append(name)
    return approved, rev_methods


def run_arm1_prose_swarm(
    public_task: dict[str, Any],
    llm_call_fn: Callable[[list[dict[str, str]], int], dict[str, Any]],
    ci_eval_fn: Callable[[str], dict[str, Any]],
    tokenizer: Any = None,
    max_repair_rounds: int = 2,
) -> dict[str, Any]:
    dag = SwarmDAGRecorder(tokenizer=tokenizer)
    k = int(public_task["num_methods"])
    cls_name = str(public_task["class_name"])
    skel = str(public_task["base_skeleton"])
    imports = list(public_task.get("import_statements", []))
    methods = list(public_task["methods"])
    method_names = [str(m["method_name"]) for m in methods]
    m_to_tc = dict(public_task["method_to_test_class"])

    # Stage 1: Coordinator natural-language architecture & per-method delegation memo
    coord_prompt = (
        f"You are the Lead Architect coordinating {k} developer agents to implement `{cls_name}`.\n"
        f"Write a concise shared-state architecture memo explaining the instance attributes in `__init__`, "
        f"cross-method dependencies, and natural-language implementation instructions for each method: "
        f"{', '.join(method_names)}. Do NOT write the full code yourself.\n\n"
        f"CLASS SKELETON:\n```python\n{skel}\n```"
    )
    coord_res = llm_call_fn(
        [
            {"role": "system", "content": PROSE_SWARM_SYSTEM_PROMPT},
            {"role": "user", "content": coord_prompt},
        ],
        640,
    )
    coord_memo = coord_res["text"]
    dag.record_sequential_turn(
        "r0_coordinator_memo", "coordinator_prose", coord_res, pure_prose_turn=True
    )

    # Extract concise class header (`imports` + `class` + `__init__`) for workers
    sk_tree = ast.parse(skel)
    sk_cls = next(n for n in sk_tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    init_node = next(
        (n for n in sk_cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__init__"),
        None,
    )
    init_src = ast.unparse(init_node) if init_node is not None else "def __init__(self): pass"
    all_sigs = "\n".join(str(m["typed_signature"]) for m in methods)

    # Stage 2: K parallel conversational workers (`r = 0`)
    worker_codes: dict[str, str] = {}
    worker_raw_r0: dict[str, str] = {}
    wave0_items: list[tuple[str, dict[str, Any], str]] = []
    for m in methods:
        m_name = str(m["method_name"])
        w_prompt = (
            f"You are Worker Agent `{m_name}` implementing `{cls_name}.{m_name}`.\n"
            f"IMPORTS: {', '.join(imports) if imports else 'standard library'}\n"
            f"CONSTRUCTOR:\n```python\n{init_src}\n```\n"
            f"CLASS METHOD SIGNATURES:\n{all_sigs}\n\n"
            f"LEAD ARCHITECT MEMO:\n{coord_memo}\n\n"
            f"TARGET METHOD `{m_name}`:\n{m['typed_signature']}\n"
            f"DOCSTRING:\n{m['verbatim_docstring']}\n"
            f"VISIBLE SMOKE TEST:\n```python\n{m['smoke_test_ast_src']}\n```\n\n"
            f"Briefly state your design assumptions (1-2 sentences) and provide your method inside a ```python``` block."
        )
        w_res = llm_call_fn(
            [
                {"role": "system", "content": PROSE_SWARM_SYSTEM_PROMPT},
                {"role": "user", "content": w_prompt},
            ],
            384,
        )
        ext = extract_python_block(w_res["text"])
        worker_codes[m_name] = ext
        worker_raw_r0[m_name] = w_res["text"]
        wave0_items.append((f"worker_{m_name}", w_res, ext))
    dag.record_parallel_wave("r0_workers", wave0_items)

    curr_code, parse_errs = graft_methods_into_skeleton(skel, cls_name, worker_codes, strip_docstrings=False)
    curr_ci = ci_eval_fn(curr_code)
    curr_e = compute_ci_energy(curr_ci, k)
    r0_ci = curr_ci
    r0_e = curr_e
    dag.record_ci_eval("r0_ci", curr_ci, curr_e)

    reviewer_false_alarms = 0
    reviewer_checks = 0
    last_review_text = ""
    rounds_used = 0

    for r in range(1, max_repair_rounds + 1):
        # LLM Peer-Reviewer Agent checks current assembled class + CI output
        ci_summary = _summarize_ci_errors(curr_ci)
        rev_prompt = (
            f"You are the Peer-Reviewer Agent auditing `{cls_name}`.\n"
            f"Inspect the assembled class for cross-method state mismatches, subtle edge-case bugs, "
            f"or smoke-test failures.\n\n"
            f"ASSEMBLED CLASS:\n```python\n{curr_code}\n```\n\n"
            f"VISIBLE SMOKE TEST OUTPUT:\n{ci_summary}\n\n"
            f"Write a short critique, then conclude on the final lines with EITHER:\n"
            f"VERDICT: APPROVED\n"
            f"OR:\n"
            f"VERDICT: REVISE\n"
            f"REVISE_METHODS: <comma-separated method names from {method_names}>"
        )
        rev_res = llm_call_fn(
            [
                {"role": "system", "content": PROSE_SWARM_SYSTEM_PROMPT},
                {"role": "user", "content": rev_prompt},
            ],
            448,
        )
        last_review_text = rev_res["text"]
        reviewer_checks += 1
        dag.record_sequential_turn(
            f"r{r - 1}_peer_reviewer", "peer_reviewer_prose", rev_res, pure_prose_turn=True
        )

        approved, rev_flagged = _parse_peer_reviewer_verdict(last_review_text, method_names)
        if curr_e == 0.0 and not approved:
            reviewer_false_alarms += 1

        # Fair early exit when CI passes AND Peer Reviewer approves
        if curr_e == 0.0 and approved:
            break

        ci_failing, err_by_m = _failing_methods_from_ci(m_to_tc, parse_errs, curr_ci)
        to_wake = list(dict.fromkeys(ci_failing + rev_flagged))
        if not to_wake:
            if curr_e == 0.0:
                break
            to_wake = list(method_names)

        rounds_used = r
        wave_r: list[tuple[str, dict[str, Any], str]] = []
        m_lookup = {str(m["method_name"]): m for m in methods}
        for m_name in to_wake:
            m_obj = m_lookup[m_name]
            ci_err_m = err_by_m.get(m_name, "Passed smoke test, flagged by Peer Reviewer.")
            rep_prompt = (
                f"You are Worker Agent `{m_name}` revising `{cls_name}.{m_name}` (Round {r}).\n"
                f"PREVIOUS CODE:\n```python\n{worker_codes.get(m_name, '')}\n```\n"
                f"SMOKE TEST STATUS: {ci_err_m}\n"
                f"PEER REVIEWER CRITIQUE:\n{last_review_text}\n\n"
                f"TARGET SIGNATURE: {m_obj['typed_signature']}\n"
                f"DOCSTRING:\n{m_obj['verbatim_docstring']}\n\n"
                f"Briefly note your fix (1 sentence) and output the updated method in a ```python``` block."
            )
            w_res = llm_call_fn(
                [
                    {"role": "system", "content": PROSE_SWARM_SYSTEM_PROMPT},
                    {"role": "user", "content": rep_prompt},
                ],
                384,
            )
            ext = extract_python_block(w_res["text"])
            if ext.strip():
                worker_codes[m_name] = ext
            wave_r.append((f"worker_{m_name}_r{r}", w_res, ext))
        dag.record_parallel_wave(f"r{r}_workers", wave_r)

        # Standard prose swarm directly commits revised team assembly (no SQLite Metropolis trigger!)
        curr_code, parse_errs = graft_methods_into_skeleton(
            skel, cls_name, worker_codes, strip_docstrings=False
        )
        curr_ci = ci_eval_fn(curr_code)
        curr_e = compute_ci_energy(curr_ci, k)
        dag.record_ci_eval(f"r{r}_ci", curr_ci, curr_e)

    thrash_num, thrash_den = _compute_within_loop_method_thrash(r0_ci, curr_ci, m_to_tc)
    return {
        "arm": "Arm_1_Prose_Swarm",
        "task_id": public_task["task_id"],
        "final_code": curr_code,
        "final_ci_res": curr_ci,
        "r0_ci_energy": r0_e,
        "final_ci_energy": curr_e,
        "repair_rounds_used": rounds_used,
        "metropolis_rejections": 0,
        "reviewer_false_alarms": reviewer_false_alarms,
        "reviewer_checks": reviewer_checks,
        "within_loop_method_thrash_num": thrash_num,
        "within_loop_method_thrash_den": thrash_den,
        "trace_artifacts": {
            "coordinator_memo": coord_memo[:1200],
            "peer_review_last": last_review_text[:1200],
            "sample_worker_r0": next(iter(worker_raw_r0.values()), "")[:600],
        },
        **dag.summary(),
    }


# ==============================================================================
# ARM 2: Coordinator Paraphrase + Code-Only Workers (`Arm_2_Paraphrase_Exec`)
# ==============================================================================
def _parse_spec_briefs(coord_text: str, method_names: list[str]) -> dict[str, str]:
    briefs: dict[str, str] = {}
    lines = (coord_text or "").splitlines()
    current_m: str | None = None
    buf: list[str] = []

    def _flush() -> None:
        if current_m is not None and buf:
            briefs[current_m] = " ".join(s.strip() for s in buf if s.strip())

    for ln in lines:
        s = ln.strip()
        if not s or s.startswith("```"):
            continue
        matched_m = None
        rest_txt = ""
        for m_name in method_names:
            pat = re.compile(
                rf"^(?:[-*]\s*)?(?:SPEC_BRIEF\s*\[\s*{re.escape(m_name)}\s*\]|`?{re.escape(m_name)}`?)\s*:\s*(.*)$",
                re.IGNORECASE,
            )
            mm = pat.match(s)
            if mm:
                matched_m = m_name
                rest_txt = mm.group(1).strip()
                break
        if matched_m is not None:
            _flush()
            current_m = matched_m
            buf = [rest_txt] if rest_txt else []
        elif current_m is not None:
            buf.append(s)
    _flush()

    for m_name in method_names:
        if not briefs.get(m_name):
            briefs[m_name] = f"Implement `{m_name}` consistent with class attributes and smoke test."
    return briefs


def run_arm2_paraphrase_exec(
    public_task: dict[str, Any],
    llm_call_fn: Callable[[list[dict[str, str]], int], dict[str, Any]],
    ci_eval_fn: Callable[[str], dict[str, Any]],
    tokenizer: Any = None,
    max_repair_rounds: int = 2,
) -> dict[str, Any]:
    dag = SwarmDAGRecorder(tokenizer=tokenizer)
    k = int(public_task["num_methods"])
    cls_name = str(public_task["class_name"])
    skel = str(public_task["base_skeleton"])
    imports = list(public_task.get("import_statements", []))
    methods = list(public_task["methods"])
    method_names = [str(m["method_name"]) for m in methods]
    m_to_tc = dict(public_task["method_to_test_class"])

    need_init = is_init_unimplemented_stub(skel, cls_name)
    init_clause = (
        "First output `__init__` inside a ```python``` block, then output "
        if need_init
        else "Output ONLY "
    )
    coord_prompt = (
        f"You are the Coordinator decomposing `{cls_name}` for {k} `Code-Only` worker agents.\n"
        f"{init_clause}one concise 1-2 sentence technical specification per method using exact lines:\n"
        + "\n".join(f"SPEC_BRIEF[{m}]: <1-2 sentence technical specification>" for m in method_names)
        + f"\nDo NOT write method code.\n\nCLASS SKELETON:\n```python\n{skel}\n```"
    )
    coord_res = llm_call_fn(
        [
            {"role": "system", "content": PROSE_SWARM_SYSTEM_PROMPT},
            {"role": "user", "content": coord_prompt},
        ],
        512,
    )
    init_ext = extract_python_block(coord_res["text"]) if need_init else ""
    dag.record_sequential_turn(
        "r0_coordinator_paraphrase",
        "coordinator_paraphrase",
        coord_res,
        extracted_code=init_ext,
        pure_prose_turn=(not need_init),
    )

    eff_skel = skel
    if need_init and init_ext:
        eff_skel, _ = graft_methods_into_skeleton(skel, cls_name, {"__init__": init_ext})

    spec_briefs = _parse_spec_briefs(coord_res["text"], method_names)

    # Extract pure-AST `__init__` (zero docstrings) + sibling signatures
    clean_tree = strip_all_docstrings_ast(ast.parse(eff_skel))
    sk_cls = next(n for n in clean_tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
    init_node = next(
        (n for n in sk_cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__init__"),
        None,
    )
    init_src = ast.unparse(init_node) if init_node is not None else "def __init__(self): pass"
    all_sigs = "\n".join(str(m["typed_signature"]) for m in methods)

    # Round 0: K parallel Code-Only workers receiving ONLY Coordinator's paraphrased SPEC_BRIEF[M_j]
    committed_codes: dict[str, str] = {}
    wave0_items: list[tuple[str, dict[str, Any], str]] = []
    for m in methods:
        m_name = str(m["method_name"])
        w_prompt = (
            f"Implement `{cls_name}.{m_name}`.\n"
            f"IMPORTS: {imports}\n"
            f"CONSTRUCTOR_AST:\n{init_src}\n"
            f"CLASS_SIGNATURES:\n{all_sigs}\n"
            f"COORDINATOR_SPEC_BRIEF: {spec_briefs[m_name]}\n"
            f"TARGET_SIGNATURE: {m['typed_signature']}\n"
            f"SMOKE_TEST_AST:\n{m['smoke_test_ast_src']}\n"
            f"Output ONLY the Python `def {m_name}(...)` implementation."
        )
        w_res = llm_call_fn(
            [
                {"role": "system", "content": CODE_ONLY_SYSTEM_PROMPT},
                {"role": "user", "content": w_prompt},
            ],
            320,
        )
        ext = extract_python_block(w_res["text"])
        committed_codes[m_name] = ext
        wave0_items.append((f"worker_{m_name}", w_res, ext))
    dag.record_parallel_wave("r0_workers", wave0_items)

    curr_code, curr_perrs = graft_methods_into_skeleton(
        eff_skel, cls_name, committed_codes, strip_docstrings=False
    )
    curr_ci = ci_eval_fn(curr_code)
    curr_e = compute_ci_energy(curr_ci, k)
    r0_ci = curr_ci
    r0_e = curr_e
    dag.record_ci_eval("r0_ci", curr_ci, curr_e)

    metropolis_rejections = 0
    rounds_used = 0
    m_lookup = {str(m["method_name"]): m for m in methods}

    for r in range(1, max_repair_rounds + 1):
        if curr_e == 0.0:
            break
        failing, err_by_m = _failing_methods_from_ci(m_to_tc, curr_perrs, curr_ci)
        if not failing:
            break
        rounds_used = r
        cand_codes = dict(committed_codes)
        wave_r: list[tuple[str, dict[str, Any], str]] = []
        for m_name in failing:
            m_obj = m_lookup[m_name]
            rep_prompt = (
                f"Fix failing method `{cls_name}.{m_name}`.\n"
                f"IMPORTS: {imports}\n"
                f"CONSTRUCTOR_AST:\n{init_src}\n"
                f"COORDINATOR_SPEC_BRIEF: {spec_briefs[m_name]}\n"
                f"TARGET_SIGNATURE: {m_obj['typed_signature']}\n"
                f"SMOKE_TEST_AST:\n{m_obj['smoke_test_ast_src']}\n"
                f"PREVIOUS_CODE:\n{committed_codes.get(m_name, '')}\n"
                f"CI_ERROR_TRACE: {err_by_m.get(m_name, 'SmokeTestFailed')}\n"
                f"Output ONLY the fixed Python `def {m_name}(...)` implementation."
            )
            w_res = llm_call_fn(
                [
                    {"role": "system", "content": CODE_ONLY_SYSTEM_PROMPT},
                    {"role": "user", "content": rep_prompt},
                ],
                320,
            )
            ext = extract_python_block(w_res["text"])
            if ext.strip():
                cand_codes[m_name] = ext
            wave_r.append((f"worker_{m_name}_r{r}", w_res, ext))
        dag.record_parallel_wave(f"r{r}_workers", wave_r)

        cand_assembled, cand_perrs = graft_methods_into_skeleton(
            eff_skel, cls_name, cand_codes, strip_docstrings=False
        )
        ci_r = ci_eval_fn(cand_assembled)
        e_r = compute_ci_energy(ci_r, k)
        dag.record_ci_eval(f"r{r}_ci", ci_r, e_r)

        if e_r < curr_e:
            committed_codes = cand_codes
            curr_code, curr_perrs, curr_ci, curr_e = cand_assembled, cand_perrs, ci_r, e_r
        else:
            metropolis_rejections += 1

    thrash_num, thrash_den = _compute_within_loop_method_thrash(r0_ci, curr_ci, m_to_tc)
    return {
        "arm": "Arm_2_Paraphrase_Exec",
        "task_id": public_task["task_id"],
        "final_code": curr_code,
        "final_ci_res": curr_ci,
        "r0_ci_energy": r0_e,
        "final_ci_energy": curr_e,
        "repair_rounds_used": rounds_used,
        "metropolis_rejections": metropolis_rejections,
        "reviewer_false_alarms": 0,
        "reviewer_checks": 0,
        "within_loop_method_thrash_num": thrash_num,
        "within_loop_method_thrash_den": thrash_den,
        "trace_artifacts": {"spec_briefs": spec_briefs, "coordinator_raw": coord_res["text"][:1000]},
        **dag.summary(),
    }


# ==============================================================================
# ARMS 3 & 4: Transactional `sqlite3` WAL Ledger (`Verbatim` vs `ZeroProse`)
# ==============================================================================
def _run_sqlite_ledger_arm(
    public_task: dict[str, Any],
    llm_call_fn: Callable[[list[dict[str, str]], int], dict[str, Any]],
    ci_eval_fn: Callable[[str], dict[str, Any]],
    zero_prose: bool,
    tokenizer: Any = None,
    max_repair_rounds: int = 2,
) -> dict[str, Any]:
    arm_name = "Arm_4_SQLite_ZeroProse" if zero_prose else "Arm_3_SQLite_Verbatim"
    dag = SwarmDAGRecorder(tokenizer=tokenizer)
    k = int(public_task["num_methods"])
    class_id = str(public_task["task_id"])
    cls_name = str(public_task["class_name"])
    imports = list(public_task.get("import_statements", []))
    m_to_tc = dict(public_task["method_to_test_class"])

    raw_skel = str(public_task["zero_prose_skeleton"] if zero_prose else public_task["base_skeleton"])
    eff_skel = raw_skel

    # Only synthesize `__init__` (`192` tok `Code-Only`) if constructor is an unimplemented stub
    if is_init_unimplemented_stub(eff_skel, cls_name):
        init_prompt = (
            f"Implement ONLY `def __init__` for `{cls_name}`.\n"
            f"SKELETON:\n{eff_skel}\n"
            f"Output ONLY `def __init__(...):`."
        )
        init_res = llm_call_fn(
            [
                {"role": "system", "content": CODE_ONLY_SYSTEM_PROMPT},
                {"role": "user", "content": init_prompt},
            ],
            192,
        )
        init_ext = extract_python_block(init_res["text"])
        dag.record_sequential_turn("r0_init_flange", "init_flange_coder", init_res, extracted_code=init_ext)
        if init_ext:
            eff_skel, _ = graft_methods_into_skeleton(
                eff_skel, cls_name, {"__init__": init_ext}, strip_docstrings=zero_prose
            )

    with tempfile.TemporaryDirectory(prefix=f"swarm01_sql_{class_id}_") as tmp_sql_dir:
        db_path = Path(tmp_sql_dir) / "swarm_ledger.sqlite3"
        ledger = SQLiteSwarmLedger(db_path=db_path, zero_prose=zero_prose)
        try:
            ledger.register_class_task(public_task, eff_skel)

            # Round 0: query all PENDING methods from SQLite and execute K parallel Code-Only workers
            pending_r0 = ledger.query_failing_methods(class_id)
            cand_codes_r0: dict[str, str] = {}
            sample_sql_prompts: dict[str, str] = {}
            wave0_items: list[tuple[str, dict[str, Any], str]] = []

            for m_name in pending_r0:
                sql_view, _ = ledger.render_worker_sql_view(class_id, cls_name, imports, m_name)
                w_user = (
                    f"{sql_view}\n"
                    f"OUTPUT_CONTRACT: Python `def {m_name}` implementation ONLY."
                )
                sample_sql_prompts[m_name] = w_user
                w_res = llm_call_fn(
                    [
                        {"role": "system", "content": CODE_ONLY_SYSTEM_PROMPT},
                        {"role": "user", "content": w_user},
                    ],
                    320,
                )
                ext = extract_python_block(w_res["text"])
                cand_codes_r0[m_name] = ext
                wave0_items.append((f"worker_{m_name}", w_res, ext))
            dag.record_parallel_wave("r0_workers", wave0_items)

            assembled0, perrs0 = graft_methods_into_skeleton(
                eff_skel, cls_name, cand_codes_r0, strip_docstrings=zero_prose
            )
            ci0 = ci_eval_fn(assembled0)
            e0 = compute_ci_energy(ci0, k)
            dag.record_ci_eval("r0_ci", ci0, e0)

            accepted0 = ledger.try_metropolis_commit(class_id, 0, assembled0, e0)
            ledger.update_method_outcomes_from_ci(
                class_id, m_to_tc, cand_codes_r0, perrs0, ci0, accepted_commit=accepted0
            )
            curr_ci = ci0
            r0_ci = ci0
            rounds_used = 0

            # Repair rounds r = 1..2: Innovation-gated (`nu_t != 0`) wakeup via SQLite `status != 'PASS'`
            for r in range(1, max_repair_rounds + 1):
                committed = ledger.get_committed_state(class_id)
                if float(committed["ci_energy"]) == 0.0:
                    break
                failing_methods = ledger.query_failing_methods(class_id)
                if not failing_methods:
                    break
                rounds_used = r

                base_codes = ledger.query_committed_method_codes(class_id)
                cand_codes_r = dict(base_codes)
                wave_r: list[tuple[str, dict[str, Any], str]] = []
                for m_name in failing_methods:
                    sql_view, _ = ledger.render_worker_sql_view(class_id, cls_name, imports, m_name)
                    w_user = (
                        f"{sql_view}\n"
                        f"OUTPUT_CONTRACT: Fixed Python `def {m_name}` implementation ONLY."
                    )
                    w_res = llm_call_fn(
                        [
                            {"role": "system", "content": CODE_ONLY_SYSTEM_PROMPT},
                            {"role": "user", "content": w_user},
                        ],
                        320,
                    )
                    ext = extract_python_block(w_res["text"])
                    if ext.strip():
                        cand_codes_r[m_name] = ext
                    wave_r.append((f"worker_{m_name}_r{r}", w_res, ext))
                dag.record_parallel_wave(f"r{r}_workers", wave_r)

                assembled_r, perrs_r = graft_methods_into_skeleton(
                    eff_skel, cls_name, cand_codes_r, strip_docstrings=zero_prose
                )
                ci_r = ci_eval_fn(assembled_r)
                e_r = compute_ci_energy(ci_r, k)
                dag.record_ci_eval(f"r{r}_ci", ci_r, e_r)

                # Atomic SQLite Metropolis trigger (`UPDATE ... WHERE ? < ci_energy`)
                accepted_r = ledger.try_metropolis_commit(class_id, r, assembled_r, e_r)
                ledger.update_method_outcomes_from_ci(
                    class_id, m_to_tc, cand_codes_r, perrs_r, ci_r, accepted_commit=accepted_r
                )
                if accepted_r:
                    curr_ci = ci_r

            final_commit = ledger.get_committed_state(class_id)
            final_code = str(final_commit["assembled_code"])
            final_e = float(final_commit["ci_energy"])
            sql_rejections = int(ledger.metropolis_rejections)
        finally:
            ledger.close()

    thrash_num, thrash_den = _compute_within_loop_method_thrash(r0_ci, curr_ci, m_to_tc)
    first_m = next(iter(sample_sql_prompts), "")
    return {
        "arm": arm_name,
        "task_id": class_id,
        "final_code": final_code,
        "final_ci_res": curr_ci,
        "r0_ci_energy": e0,
        "final_ci_energy": final_e,
        "repair_rounds_used": rounds_used,
        "metropolis_rejections": sql_rejections,
        "reviewer_false_alarms": 0,
        "reviewer_checks": 0,
        "within_loop_method_thrash_num": thrash_num,
        "within_loop_method_thrash_den": thrash_den,
        "trace_artifacts": {
            "sample_method": first_m,
            "sample_sql_worker_prompt": sample_sql_prompts.get(first_m, "")[:1400],
            "all_r0_sql_prompts": sample_sql_prompts,
        },
        **dag.summary(),
    }


def run_arm3_sqlite_verbatim(
    public_task: dict[str, Any],
    llm_call_fn: Callable[[list[dict[str, str]], int], dict[str, Any]],
    ci_eval_fn: Callable[[str], dict[str, Any]],
    tokenizer: Any = None,
    max_repair_rounds: int = 2,
) -> dict[str, Any]:
    return _run_sqlite_ledger_arm(
        public_task=public_task,
        llm_call_fn=llm_call_fn,
        ci_eval_fn=ci_eval_fn,
        zero_prose=False,
        tokenizer=tokenizer,
        max_repair_rounds=max_repair_rounds,
    )


def run_arm4_sqlite_zeroprose(
    public_task: dict[str, Any],
    llm_call_fn: Callable[[list[dict[str, str]], int], dict[str, Any]],
    ci_eval_fn: Callable[[str], dict[str, Any]],
    tokenizer: Any = None,
    max_repair_rounds: int = 2,
) -> dict[str, Any]:
    return _run_sqlite_ledger_arm(
        public_task=public_task,
        llm_call_fn=llm_call_fn,
        ci_eval_fn=ci_eval_fn,
        zero_prose=True,
        tokenizer=tokenizer,
        max_repair_rounds=max_repair_rounds,
    )
