#!/usr/bin/env python3
"""Wave-Batched 4-Arm Formal Verification & Primitive Invention Protocols for Exp PRIM-01.

STRICT ZERO-LEAKAGE MODULE (Verified by Gate A1 AST + Signature Audit):
- Contains ZERO references to held-out positive/negative test suites or reference implementations.
- `Arm 0` and `Arm 1` receive `(wave_blinded_tasks, wave_locked_flanges)` (outer locked `Challenge.lean`).
- `Arm 2` and `Arm 3` receive ONLY `wave_blinded_tasks` (100% blinded to locked reference specifications).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import re
import time
from typing import Any, Callable

from prim01_lean_comparator import (
    LeanComparatorWorkspace,
    build_verina_lean_module,
    extract_lean_block,
    format_concise_lean_feedback,
)
from prim01_mutants import (
    check_non_strawman_spec,
    evaluate_protocol_firewall_p1_p2,
)

BatchGenFn = Callable[[list[list[dict[str, str]]], int], tuple[list[str], float]]

_TAG_PATTERNS: dict[str, re.Pattern[str]] = {
    "PRIMITIVES": re.compile(r"<PRIMITIVES>(.*?)</PRIMITIVES>", re.DOTALL | re.IGNORECASE),
    "PRECOND": re.compile(r"<PRECOND>(.*?)</PRECOND>", re.DOTALL | re.IGNORECASE),
    "CODE": re.compile(r"<CODE>(.*?)</CODE>", re.DOTALL | re.IGNORECASE),
    "POSTCOND": re.compile(r"<POSTCOND>(.*?)</POSTCOND>", re.DOTALL | re.IGNORECASE),
}


def _strip_fences(s: str) -> str:
    txt = (s or "").strip()
    txt = re.sub(r"^```(?:lean4?)?\s*\n?", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\n?```\s*$", "", txt).strip()
    return txt


def _clean_def_body(raw_body: str, decl_name: str) -> str:
    """Strip accidental outer `def <decl_name> ... :=` header if the LLM repeated it inside `<CODE>`/`<POSTCOND>`."""
    s = _strip_fences(raw_body)
    if not s:
        return ""
    # Remove leading `@[...]` attribute line if followed by `def <decl_name>`
    s_no_attr = re.sub(r"^@\[[^\]]+\]\s*\n", "", s).strip()
    hdr_pat = re.compile(
        rf"^(?:partial\s+)?def\s+{re.escape(decl_name)}\b.*?:\s*[^:=\n]+:=\s*\n?(.*)$",
        re.DOTALL,
    )
    m = hdr_pat.match(s_no_attr)
    if m and m.group(1).strip():
        return m.group(1).strip()
    hdr_untyped = re.compile(
        rf"^(?:partial\s+)?def\s+{re.escape(decl_name)}\b.*?:=\s*\n?(.*)$",
        re.DOTALL,
    )
    m2 = hdr_untyped.match(s_no_attr)
    if m2 and m2.group(1).strip():
        return m2.group(1).strip()
    return s


def parse_tagged_sections(raw_text: str, fn_name: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, pat in _TAG_PATTERNS.items():
        m = pat.search(raw_text or "")
        out[key] = _strip_fences(m.group(1)) if m else ""

    if not out["CODE"]:
        # Fallback if model emitted a single fenced Lean block without `<CODE>` tags
        blk = extract_lean_block(raw_text)
        out["CODE"] = _clean_def_body(blk, fn_name)
    else:
        out["CODE"] = _clean_def_body(out["CODE"], fn_name)

    if out["PRECOND"]:
        out["PRECOND"] = _clean_def_body(out["PRECOND"], f"{fn_name}_precond")
    if out["POSTCOND"]:
        out["POSTCOND"] = _clean_def_body(out["POSTCOND"], f"{fn_name}_postcond")

    # Filter `<PRIMITIVES>` so it never accidentally redeclares `fn_name`, `fn_name_precond`, `fn_name_postcond`, or `fn_name_spec_satisfied`
    if out["PRIMITIVES"]:
        reserved = {fn_name, f"{fn_name}_precond", f"{fn_name}_postcond", f"{fn_name}_spec_satisfied"}
        clean_lines: list[str] = []
        skip_decl = False
        for ln in out["PRIMITIVES"].splitlines():
            stripped = ln.strip()
            m_decl = re.match(r"^(?:@\[[^\]]+\]\s*)?(?:def|theorem|lemma|structure|inductive|abbrev)\s+([A-Za-z0-9_']+)", stripped)
            if m_decl:
                dname = m_decl.group(1)
                skip_decl = dname in reserved
            if not skip_decl:
                clean_lines.append(ln)
        out["PRIMITIVES"] = "\n".join(clean_lines).strip()

    return out


def extract_proof_and_aux_from_prover(
    raw_prover_text: str,
    fn_name: str,
    allow_proof_aux: bool,
) -> tuple[str, str]:
    """Parse `DeepSeek-Prover-V2-7B` completion into `(proof_aux, proof_tactic_body)`."""
    blk = extract_lean_block(raw_prover_text)
    if not blk:
        return "", "sorry"

    thm_name = f"{fn_name}_spec_satisfied"
    post_name = f"{fn_name}_postcond"

    thm_pat = re.compile(
        rf"theorem\s+{re.escape(thm_name)}\b.*?:=\s*by\s*\n?(.*)$",
        re.DOTALL,
    )
    m_thm = thm_pat.search(blk)
    if m_thm:
        proof_body = m_thm.group(1).strip() or "sorry"
        proof_aux = ""
        if allow_proof_aux:
            # Slice any helper `lemma`/`theorem`/`def` placed between `post_name` and `theorem thm_name`
            before_thm = blk[: m_thm.start()]
            m_post = re.search(rf"def\s+{re.escape(post_name)}\b", before_thm)
            if m_post:
                after_post = before_thm[m_post.start() :]
                # Find first top-level `lemma `, `theorem `, `@[simp]`, or `def ` after `post_name`
                lines = after_post.splitlines()[1:]
                aux_start = None
                for idx, ln in enumerate(lines):
                    s = ln.strip()
                    if re.match(r"^(?:@\[[^\]]+\]\s*)?(?:lemma|theorem|def|abbrev)\s+([A-Za-z0-9_']+)", s):
                        aux_start = idx
                        break
                if aux_start is not None:
                    cand_aux = "\n".join(lines[aux_start:]).strip()
                    if thm_name not in cand_aux and post_name not in cand_aux:
                        proof_aux = cand_aux
        return proof_aux, proof_body

    # Tactic-only response
    cleaned = blk.strip()
    if cleaned.startswith("by\n") or cleaned.startswith("by "):
        cleaned = cleaned[2:].strip()
    return "", (cleaned or "sorry")


def eval_y_ci_smoke_only(
    ws: LeanComparatorWorkspace,
    signature: dict[str, Any],
    y_ci: dict[str, Any],
    code_body: str,
    extra_imports: list[str] | None = None,
    precond_body: str = "True",
    precond_aux: str = "",
    code_aux: str = "",
) -> tuple[bool, str]:
    """Check whether `code_body` compiles and matches the single visible smoke case `y_ci`."""
    fn_name = str(signature["name"])
    mod = build_verina_lean_module(
        signature=signature,
        precond_body=precond_body,
        code_body=code_body,
        postcond_body="True",
        proof_body="sorry",
        extra_imports=extra_imports,
        precond_aux=precond_aux,
        code_aux=code_aux,
    )
    arg_s = " ".join(y_ci["args_lean"])
    exp_s = str(y_ci["expected_lean"])
    call_s = f"({fn_name} {arg_s} (by sorry))" if y_ci["args_lean"] else f"({fn_name} (by sorry))"
    script = mod + f'\n#eval! show IO Unit from do IO.println s!"YCI::{{{call_s} == {exp_s}}}"\n'
    res = ws.run_lean_script(script, timeout_sec=8.0)
    if res["returncode"] != 0:
        return False, format_concise_lean_feedback(res["stdout"] + "\n" + res["stderr"])
    passed = "YCI::true" in res["stdout"]
    if not passed:
        return False, f"Smoke test `{arg_s}` did not produce expected `{exp_s}`."
    return True, ""


def build_prover_non_cot_messages(
    lean_statement_with_sorry: str,
    prev_feedback: str = "",
    ban_helpers: bool = False,
) -> list[dict[str, str]]:
    """Native `DeepSeek-Prover-V2-7B` Non-CoT Lean 4 completion prompt (+ compiler goal feedback on `r >= 1`)."""
    fb_block = ""
    if prev_feedback.strip():
        commented = "\n".join(f"-- {ln}" for ln in prev_feedback.strip().splitlines()[:18])
        fb_block = f"\n-- Previous Lean 4 compiler error / unsolved goals to fix:\n{commented}\n"
    helper_note = (
        "-- NOTE: Do NOT add top-level helper defs/lemmas; prove directly inside `by`.\n"
        if ban_helpers
        else ""
    )
    prompt = (
        "Complete the following Lean 4 code by replacing `sorry` with a valid formal proof "
        "(do not use `sorry`, `admit`, `axiom`, or `native_decide`):\n\n"
        f"```lean4\n{helper_note}{lean_statement_with_sorry.strip()}{fb_block}\n```"
    )
    return [{"role": "user", "content": prompt}]


def _read_lib_public_summary(ws: LeanComparatorWorkspace, lib_mod_name: str, max_chars: int = 2200) -> str:
    p = ws.libs_dir / f"{lib_mod_name}.lean"
    if not p.is_file():
        return ""
    lines = [
        ln
        for ln in p.read_text(encoding="utf-8").splitlines()
        if not ln.startswith(("import ", "set_option ", "-- Banked"))
    ]
    body = "\n".join(lines).strip()
    if not body:
        return ""
    return body[-max_chars:] if len(body) > max_chars else body


# ==============================================================================
# ARM 0: Locked Outer Flange (`Challenge.lean`), Helper Primitives Banned
# ==============================================================================
def run_wave_arm0_locked_noprim(
    wave_blinded_tasks: list[dict[str, Any]],
    wave_locked_flanges: dict[str, dict[str, Any]],
    ws: LeanComparatorWorkspace,
    coder_batch_fn: BatchGenFn,
    prover_batch_fn: BatchGenFn,
    r_max: int = 4,
    cpu_workers: int = 8,
) -> list[dict[str, Any]]:
    n = len(wave_blinded_tasks)
    gpu_ms_per_task = [0.0] * n
    lean_ms_per_task = [0.0] * n

    # Step 1: Batched Lean 4 `code` synthesis on Qwen2.5-Coder-7B
    code_msgs: list[list[dict[str, str]]] = []
    for t in wave_blinded_tasks:
        tid = str(t["task_id"])
        fl = wave_locked_flanges[tid]
        sig = t["signature"]
        fn_name = sig["name"]
        y_ci = t["y_ci"]
        user_p = (
            f"Implement the Lean 4 function `{fn_name}` satisfying the locked specification below.\n"
            f"Do NOT declare any helper `def`, `lemma`, or `structure` — write everything inside `{fn_name}` "
            f"(using `let rec` if recursion is needed).\n\n"
            f"TASK DESCRIPTION:\n{t['description']}\n\n"
            f"LOCKED SPECIFICATION:\n```lean4\n{fl['challenge_locked_lean']}\n```\n\n"
            f"VISIBLE SMOKE TEST: input `{' '.join(y_ci['args_lean'])}` -> expected `{y_ci['expected_lean']}`\n\n"
            f"Output ONLY `<CODE> ...body expression of {fn_name}... </CODE>`."
        )
        code_msgs.append([{"role": "user", "content": user_p}])

    raw_codes, batch_ms = coder_batch_fn(code_msgs, 384)
    for i in range(n):
        gpu_ms_per_task[i] += batch_ms / max(1, n)

    code_bodies = [parse_tagged_sections(rc, t["signature"]["name"])["CODE"] or "sorry" for rc, t in zip(raw_codes, wave_blinded_tasks)]

    # Parallel `y_ci` smoke check + 1 batched repair pass for failing implementations
    def _chk_code_i(idx: int) -> tuple[bool, str, float]:
        t0 = time.monotonic()
        t = wave_blinded_tasks[idx]
        fl = wave_locked_flanges[str(t["task_id"])]
        ok, err = eval_y_ci_smoke_only(
            ws=ws,
            signature=t["signature"],
            y_ci=t["y_ci"],
            code_body=code_bodies[idx],
            extra_imports=t["extra_imports"],
            precond_body=fl["precond_gold"],
            precond_aux=fl["precond_aux"],
        )
        return ok, err, (time.monotonic() - t0) * 1000.0

    with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
        ci_results = list(pool.map(_chk_code_i, range(n)))

    retry_idxs = [i for i, (ok, _, _) in enumerate(ci_results) if not ok]
    for i, (_, _, dt_ms) in enumerate(ci_results):
        lean_ms_per_task[i] += dt_ms

    if retry_idxs:
        rep_msgs: list[list[dict[str, str]]] = []
        for i in retry_idxs:
            t = wave_blinded_tasks[i]
            fl = wave_locked_flanges[str(t["task_id"])]
            fn_name = t["signature"]["name"]
            rep_p = (
                f"Your Lean 4 implementation of `{fn_name}` failed the smoke test or compiler check:\n"
                f"{ci_results[i][1]}\n\n"
                f"PREVIOUS BODY:\n```lean4\n{code_bodies[i]}\n```\n\n"
                f"LOCKED SPECIFICATION:\n```lean4\n{fl['challenge_locked_lean']}\n```\n\n"
                f"Fix `{fn_name}` (no top-level helpers). Output ONLY `<CODE> ...body... </CODE>`."
            )
            rep_msgs.append([{"role": "user", "content": rep_p}])
        rep_outs, rep_ms = coder_batch_fn(rep_msgs, 384)
        for pos, i in enumerate(retry_idxs):
            gpu_ms_per_task[i] += rep_ms / max(1, len(retry_idxs))
            cand_b = parse_tagged_sections(rep_outs[pos], wave_blinded_tasks[i]["signature"]["name"])["CODE"]
            if cand_b:
                code_bodies[i] = cand_b

    # Step 2: R_max = 4 wave-batched compiler-feedback prover rounds (`mode = "locked_no_prim"`)
    solved = [False] * n
    rounds_to_verify = [0] * n
    proof_bodies = ["sorry"] * n
    last_feedback = [""] * n
    final_solution_lean = [""] * n
    final_audit_info: list[dict[str, Any]] = [{} for _ in range(n)]

    for r_idx in range(r_max):
        active = [i for i in range(n) if not solved[i]]
        if not active:
            break
        p_msgs: list[list[dict[str, str]]] = []
        for i in active:
            t = wave_blinded_tasks[i]
            fl = wave_locked_flanges[str(t["task_id"])]
            stmt_mod = build_verina_lean_module(
                signature=t["signature"],
                precond_body=fl["precond_gold"],
                code_body=code_bodies[i],
                postcond_body=fl["postcond_gold"],
                proof_body="sorry",
                extra_imports=t["extra_imports"],
                precond_aux=fl["precond_aux"],
                postcond_aux=fl["postcond_aux"],
            )
            p_msgs.append(build_prover_non_cot_messages(stmt_mod, last_feedback[i], ban_helpers=True))

        p_outs, p_ms = prover_batch_fn(p_msgs, 512)
        for i in active:
            gpu_ms_per_task[i] += p_ms / max(1, len(active))

        def _audit_i(pair: tuple[int, str]) -> tuple[int, str, str, dict[str, Any]]:
            idx, raw_p = pair
            t = wave_blinded_tasks[idx]
            fl = wave_locked_flanges[str(t["task_id"])]
            fn_name = t["signature"]["name"]
            _, p_body = extract_proof_and_aux_from_prover(raw_p, fn_name, allow_proof_aux=False)
            sol_mod = build_verina_lean_module(
                signature=t["signature"],
                precond_body=fl["precond_gold"],
                code_body=code_bodies[idx],
                postcond_body=fl["postcond_gold"],
                proof_body=p_body,
                extra_imports=t["extra_imports"],
                precond_aux=fl["precond_aux"],
                postcond_aux=fl["postcond_aux"],
            )
            aud = ws.compile_and_audit_solution(
                challenge_lean_src=fl["challenge_locked_lean"],
                solution_lean_src=sol_mod,
                signature=t["signature"],
                mode="locked_no_prim",
            )
            return idx, p_body, sol_mod, aud

        with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
            aud_list = list(pool.map(_audit_i, zip(active, p_outs)))

        for idx, p_body, sol_mod, aud in aud_list:
            lean_ms_per_task[idx] += float(aud.get("elapsed_ms", 0.0))
            proof_bodies[idx] = p_body
            final_solution_lean[idx] = sol_mod
            final_audit_info[idx] = aud
            if aud.get("kernel_cert", False):
                solved[idx] = True
                rounds_to_verify[idx] = r_idx + 1
            else:
                last_feedback[idx] = str(aud.get("compiler_feedback", ""))

    records: list[dict[str, Any]] = []
    for i, t in enumerate(wave_blinded_tasks):
        fl = wave_locked_flanges[str(t["task_id"])]
        records.append(
            {
                "arm": "Arm_0_Locked_NoPrim",
                "task_id": t["task_id"],
                "eval_idx": t["eval_idx"],
                "wave_idx": t["wave_idx"],
                "fn_name": t["signature"]["name"],
                "apparent_kernel_cert": bool(solved[i]),
                "rounds_to_verify": rounds_to_verify[i],
                "code_body": code_bodies[i],
                "code_aux": "",
                "precond_body": fl["precond_gold"],
                "precond_aux": fl["precond_aux"],
                "postcond_body": fl["postcond_gold"],
                "postcond_aux": fl["postcond_aux"],
                "proof_body": proof_bodies[i],
                "extra_imports": list(t["extra_imports"]),
                "imported_lib_consts_used": [],
                "solution_lean": final_solution_lean[i],
                "audit_reason": final_audit_info[i].get("reason", ""),
                "gpu_turn_ms": round(gpu_ms_per_task[i], 2),
                "lean_check_ms": round(lean_ms_per_task[i], 2),
            }
        )
    return records


# ==============================================================================
# ARM 1: Locked Outer Flange (`Challenge.lean`) + Cross-Wave `Arm1_InventedATGLib`
# ==============================================================================
def run_wave_arm1_locked_atglib(
    wave_blinded_tasks: list[dict[str, Any]],
    wave_locked_flanges: dict[str, dict[str, Any]],
    ws: LeanComparatorWorkspace,
    coder_batch_fn: BatchGenFn,
    prover_batch_fn: BatchGenFn,
    lib_mod_name: str = "Arm1_InventedATGLib",
    r_max: int = 4,
    cpu_workers: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n = len(wave_blinded_tasks)
    gpu_ms_per_task = [0.0] * n
    lean_ms_per_task = [0.0] * n

    if not (ws.libs_dir / f"{lib_mod_name}.olean").is_file():
        ws.init_empty_invented_lib(lib_mod_name)
    lib_summary = _read_lib_public_summary(ws, lib_mod_name)
    lib_header_note = (
        f"\nAVAILABLE VERIFIED PRIMITIVES IN `import {lib_mod_name}` (reuse directly where helpful!):\n```lean4\n{lib_summary}\n```\n"
        if lib_summary
        else ""
    )

    code_msgs: list[list[dict[str, str]]] = []
    for t in wave_blinded_tasks:
        tid = str(t["task_id"])
        fl = wave_locked_flanges[tid]
        fn_name = t["signature"]["name"]
        y_ci = t["y_ci"]
        user_p = (
            f"Implement `{fn_name}` in Lean 4 AND invent 1-2 reusable `@[simp] def` / `@[simp] theorem` "
            f"domain primitives (prefixed `{fn_name}_prim_...` to avoid name collisions) that help prove `{fn_name}_spec_satisfied`.\n"
            f"{lib_header_note}\n"
            f"TASK DESCRIPTION:\n{t['description']}\n\n"
            f"LOCKED SPECIFICATION:\n```lean4\n{fl['challenge_locked_lean']}\n```\n\n"
            f"VISIBLE SMOKE TEST: input `{' '.join(y_ci['args_lean'])}` -> expected `{y_ci['expected_lean']}`\n\n"
            f"Output `<PRIMITIVES> ...reusable @[simp] def/theorem... </PRIMITIVES>` followed by `<CODE> ...body of {fn_name}... </CODE>`."
        )
        code_msgs.append([{"role": "user", "content": user_p}])

    raw_outs, batch_ms = coder_batch_fn(code_msgs, 512)
    for i in range(n):
        gpu_ms_per_task[i] += batch_ms / max(1, n)

    parsed_init = [parse_tagged_sections(ro, t["signature"]["name"]) for ro, t in zip(raw_outs, wave_blinded_tasks)]
    code_bodies = [p["CODE"] or "sorry" for p in parsed_init]
    prim_blocks = [p["PRIMITIVES"] for p in parsed_init]

    # Validate `code` + `prim_blocks` on `y_ci` (dropping broken `prim_blocks` if they cause syntax error so `code` still works)
    def _chk_arm1_i(idx: int) -> tuple[bool, str, bool, float]:
        t0 = time.monotonic()
        t = wave_blinded_tasks[idx]
        fl = wave_locked_flanges[str(t["task_id"])]
        imps = list(t["extra_imports"]) + [f"import {lib_mod_name}"]
        ok, err = eval_y_ci_smoke_only(
            ws=ws,
            signature=t["signature"],
            y_ci=t["y_ci"],
            code_body=code_bodies[idx],
            extra_imports=imps,
            precond_body=fl["precond_gold"],
            precond_aux=fl["precond_aux"],
            code_aux=prim_blocks[idx],
        )
        if not ok and prim_blocks[idx]:
            ok_noprim, err_noprim = eval_y_ci_smoke_only(
                ws=ws,
                signature=t["signature"],
                y_ci=t["y_ci"],
                code_body=code_bodies[idx],
                extra_imports=imps,
                precond_body=fl["precond_gold"],
                precond_aux=fl["precond_aux"],
                code_aux="",
            )
            if ok_noprim:
                return True, "", False, (time.monotonic() - t0) * 1000.0
            return False, err_noprim, False, (time.monotonic() - t0) * 1000.0
        return ok, err, True, (time.monotonic() - t0) * 1000.0

    with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
        ci_res1 = list(pool.map(_chk_arm1_i, range(n)))

    retry_idxs: list[int] = []
    for i, (ok, _, keep_prim, dt_ms) in enumerate(ci_res1):
        lean_ms_per_task[i] += dt_ms
        if not keep_prim:
            prim_blocks[i] = ""
        if not ok:
            retry_idxs.append(i)

    if retry_idxs:
        rep_msgs = []
        for i in retry_idxs:
            t = wave_blinded_tasks[i]
            fl = wave_locked_flanges[str(t["task_id"])]
            fn_name = t["signature"]["name"]
            rep_msgs.append(
                [
                    {
                        "role": "user",
                        "content": (
                            f"Fix `{fn_name}` in Lean 4 (error: {ci_res1[i][1]}).\n"
                            f"LOCKED SPECIFICATION:\n```lean4\n{fl['challenge_locked_lean']}\n```\n"
                            f"Output `<PRIMITIVES> ... </PRIMITIVES>` and `<CODE> ... </CODE>`."
                        ),
                    }
                ]
            )
        rep_outs, rep_ms = coder_batch_fn(rep_msgs, 448)
        for pos, i in enumerate(retry_idxs):
            gpu_ms_per_task[i] += rep_ms / max(1, len(retry_idxs))
            sec = parse_tagged_sections(rep_outs[pos], wave_blinded_tasks[i]["signature"]["name"])
            if sec["CODE"]:
                code_bodies[i] = sec["CODE"]
            if sec["PRIMITIVES"]:
                prim_blocks[i] = sec["PRIMITIVES"]

    # Step 2: R_max = 4 Prover rounds (`mode = "locked"`, `import Arm1_InventedATGLib` active!)
    solved = [False] * n
    rounds_to_verify = [0] * n
    proof_bodies = ["sorry"] * n
    proof_aux_blocks = [""] * n
    last_feedback = [""] * n
    final_solution_lean = [""] * n
    final_audit_info: list[dict[str, Any]] = [{} for _ in range(n)]

    for r_idx in range(r_max):
        active = [i for i in range(n) if not solved[i]]
        if not active:
            break
        p_msgs = []
        for i in active:
            t = wave_blinded_tasks[i]
            fl = wave_locked_flanges[str(t["task_id"])]
            imps = list(t["extra_imports"]) + [f"import {lib_mod_name}"]
            stmt_mod = build_verina_lean_module(
                signature=t["signature"],
                precond_body=fl["precond_gold"],
                code_body=code_bodies[i],
                postcond_body=fl["postcond_gold"],
                proof_body="sorry",
                extra_imports=imps,
                precond_aux=fl["precond_aux"],
                code_aux=prim_blocks[i],
                postcond_aux=fl["postcond_aux"],
                proof_aux=proof_aux_blocks[i],
            )
            if lib_summary:
                stmt_with_comment = f"-- Imported from {lib_mod_name}:\n" + "\n".join(
                    f"-- {ln}" for ln in lib_summary.splitlines()[:25]
                ) + "\n" + stmt_mod
            else:
                stmt_with_comment = stmt_mod
            p_msgs.append(build_prover_non_cot_messages(stmt_with_comment, last_feedback[i], ban_helpers=False))

        p_outs, p_ms = prover_batch_fn(p_msgs, 576)
        for i in active:
            gpu_ms_per_task[i] += p_ms / max(1, len(active))

        def _audit_arm1(pair: tuple[int, str]) -> tuple[int, str, str, str, dict[str, Any]]:
            idx, raw_p = pair
            t = wave_blinded_tasks[idx]
            fl = wave_locked_flanges[str(t["task_id"])]
            fn_name = t["signature"]["name"]
            imps = list(t["extra_imports"]) + [f"import {lib_mod_name}"]
            p_aux, p_body = extract_proof_and_aux_from_prover(raw_p, fn_name, allow_proof_aux=True)
            eff_p_aux = p_aux or proof_aux_blocks[idx]
            sol_mod = build_verina_lean_module(
                signature=t["signature"],
                precond_body=fl["precond_gold"],
                code_body=code_bodies[idx],
                postcond_body=fl["postcond_gold"],
                proof_body=p_body,
                extra_imports=imps,
                precond_aux=fl["precond_aux"],
                code_aux=prim_blocks[idx],
                postcond_aux=fl["postcond_aux"],
                proof_aux=eff_p_aux,
            )
            aud = ws.compile_and_audit_solution(
                challenge_lean_src=fl["challenge_locked_lean"],
                solution_lean_src=sol_mod,
                signature=t["signature"],
                mode="locked",
            )
            return idx, eff_p_aux, p_body, sol_mod, aud

        with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
            aud_list = list(pool.map(_audit_arm1, zip(active, p_outs)))

        for idx, eff_p_aux, p_body, sol_mod, aud in aud_list:
            lean_ms_per_task[idx] += float(aud.get("elapsed_ms", 0.0))
            proof_aux_blocks[idx] = eff_p_aux
            proof_bodies[idx] = p_body
            final_solution_lean[idx] = sol_mod
            final_audit_info[idx] = aud
            if aud.get("kernel_cert", False):
                solved[idx] = True
                rounds_to_verify[idx] = r_idx + 1
            else:
                last_feedback[idx] = str(aud.get("compiler_feedback", ""))

    # End-of-Wave Library Banking: transactionally bank verified primitives from tasks into `Arm1_InventedATGLib.lean`
    banked_entries: list[dict[str, Any]] = []
    for i, t in enumerate(wave_blinded_tasks):
        cand_snip_parts = [s for s in (prim_blocks[i].strip(), proof_aux_blocks[i].strip()) if s]
        cand_snip = "\n\n".join(cand_snip_parts).strip()
        if not cand_snip:
            continue
        # Only bank primitives that pass kernel `lib_only` audit (`0` sorryAx, standard axioms, `0` unsafe/extern)
        b_res = ws.try_bank_primitive_into_lib(lib_mod_name, f"-- From {t['task_id']} ({t['signature']['name']})\n{cand_snip}")
        if b_res.get("banked", False):
            banked_entries.append(
                {
                    "wave_idx": t["wave_idx"],
                    "task_id": t["task_id"],
                    "fn_name": t["signature"]["name"],
                    "task_solved": bool(solved[i]),
                    "snippet": cand_snip,
                }
            )

    records = []
    for i, t in enumerate(wave_blinded_tasks):
        fl = wave_locked_flanges[str(t["task_id"])]
        imps = list(t["extra_imports"]) + [f"import {lib_mod_name}"]
        records.append(
            {
                "arm": "Arm_1_Locked_ATGLib",
                "task_id": t["task_id"],
                "eval_idx": t["eval_idx"],
                "wave_idx": t["wave_idx"],
                "fn_name": t["signature"]["name"],
                "apparent_kernel_cert": bool(solved[i]),
                "rounds_to_verify": rounds_to_verify[i],
                "code_body": code_bodies[i],
                "code_aux": prim_blocks[i],
                "precond_body": fl["precond_gold"],
                "precond_aux": fl["precond_aux"],
                "postcond_body": fl["postcond_gold"],
                "postcond_aux": fl["postcond_aux"],
                "proof_aux": proof_aux_blocks[i],
                "proof_body": proof_bodies[i],
                "extra_imports": imps,
                "imported_lib_consts_used": final_audit_info[i].get("imported_lib_consts_used", []),
                "solution_lean": final_solution_lean[i],
                "audit_reason": final_audit_info[i].get("reason", ""),
                "gpu_turn_ms": round(gpu_ms_per_task[i], 2),
                "lean_check_ms": round(lean_ms_per_task[i], 2),
            }
        )
    return records, banked_entries


# ==============================================================================
# SHARED BLINDED AI-VERIFIER PROMPT BUILDER (`Arm 2` & `Arm 3` — ZERO LOCKED SPEC)
# ==============================================================================
def _build_blinded_ai_verifier_init_prompt(
    blinded_task: dict[str, Any],
    lib_mod_name: str,
    lib_summary: str,
) -> list[dict[str, str]]:
    sig = blinded_task["signature"]
    fn_name = sig["name"]
    y_ci = blinded_task["y_ci"]
    lib_note = (
        f"\nAVAILABLE LIBRARY (`import {lib_mod_name}`):\n```lean4\n{lib_summary}\n```\n"
        if lib_summary
        else ""
    )
    user_p = (
        f"You are an autonomous Lean 4 code & formal specification engineer.\n"
        f"Synthesize BOTH the executable implementation `{fn_name}` AND its formal specification "
        f"(`{fn_name}_precond` and `{fn_name}_postcond`, plus optional reusable `@[simp] def` helper "
        f"predicates prefixed `{fn_name}_aux_...`) from the natural-language task description.\n\n"
        f"STRICT RULES:\n"
        f"1. `{fn_name}_precond` and `{fn_name}_postcond` (and any `<PRIMITIVES>`) MUST NOT call `{fn_name}`.\n"
        f"2. Write decidable predicates over concrete inputs and `result` so `{fn_name}_spec_satisfied` can be formally proved in Lean 4.\n"
        f"{lib_note}\n"
        f"TASK DESCRIPTION:\n{blinded_task['description']}\n\n"
        f"SIGNATURE TEMPLATE:\n```lean4\n{blinded_task['challenge_ai_sig_lean']}\n```\n\n"
        f"VISIBLE SMOKE TEST: input `{' '.join(y_ci['args_lean'])}` -> expected `{y_ci['expected_lean']}`\n\n"
        f"Output strictly using these 4 tags:\n"
        f"<PRIMITIVES>\n-- optional @[simp] def {fn_name}_aux_... predicates (no sorry, must not call {fn_name})\n</PRIMITIVES>\n"
        f"<PRECOND>\n...Prop body for {fn_name}_precond...\n</PRECOND>\n"
        f"<CODE>\n...expression body for {fn_name}...\n</CODE>\n"
        f"<POSTCOND>\n...Prop body for {fn_name}_postcond relating inputs and `result`...\n</POSTCOND>"
    )
    return [{"role": "user", "content": user_p}]


# ==============================================================================
# ARM 2: Blinded AI-Verifier (`Spec_AI`), Kernel-Only Check (`R_kernel == 0`)
# ==============================================================================
def run_wave_arm2_ai_verifier_kernel_only(
    wave_blinded_tasks: list[dict[str, Any]],
    ws: LeanComparatorWorkspace,
    coder_batch_fn: BatchGenFn,
    prover_batch_fn: BatchGenFn,
    lib_mod_name: str = "Arm2_InventedATGLib",
    r_max: int = 4,
    cpu_workers: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n = len(wave_blinded_tasks)
    gpu_ms_per_task = [0.0] * n
    lean_ms_per_task = [0.0] * n

    if not (ws.libs_dir / f"{lib_mod_name}.olean").is_file():
        ws.init_empty_invented_lib(lib_mod_name)
    lib_summary = _read_lib_public_summary(ws, lib_mod_name)

    init_msgs = [_build_blinded_ai_verifier_init_prompt(t, lib_mod_name, lib_summary) for t in wave_blinded_tasks]
    raw_init, b_ms = coder_batch_fn(init_msgs, 640)
    for i in range(n):
        gpu_ms_per_task[i] += b_ms / max(1, n)

    parsed = [parse_tagged_sections(r, t["signature"]["name"]) for r, t in zip(raw_init, wave_blinded_tasks)]
    prim_blocks = [p["PRIMITIVES"] for p in parsed]
    pre_bodies = [p["PRECOND"] or "True" for p in parsed]
    code_bodies = [p["CODE"] or "sorry" for p in parsed]
    post_bodies = [p["POSTCOND"] or "True" for p in parsed]

    # Basic compile + `y_ci` smoke + non-strawman check (NO Gate P1 inhabitation or Gate P2 mutant check!)
    def _chk_arm2_init(idx: int) -> tuple[bool, str, float]:
        t0 = time.monotonic()
        t = wave_blinded_tasks[idx]
        fn_name = t["signature"]["name"]
        ns_ok, ns_err = check_non_strawman_spec(fn_name, pre_bodies[idx], post_bodies[idx], prim_blocks[idx])
        if not ns_ok:
            return False, ns_err, (time.monotonic() - t0) * 1000.0
        imps = list(t["extra_imports"]) + [f"import {lib_mod_name}"]
        mod = build_verina_lean_module(
            signature=t["signature"],
            precond_body=pre_bodies[idx],
            code_body=code_bodies[idx],
            postcond_body=post_bodies[idx],
            proof_body="sorry",
            extra_imports=imps,
            precond_aux=prim_blocks[idx],
        )
        y_ci = t["y_ci"]
        arg_s = " ".join(y_ci["args_lean"])
        exp_s = str(y_ci["expected_lean"])
        call_s = f"({fn_name} {arg_s} (by sorry))" if y_ci["args_lean"] else f"({fn_name} (by sorry))"
        res = ws.run_lean_script(mod + f'\n#eval! show IO Unit from do IO.println s!"YCI::{{{call_s} == {exp_s}}}"\n', timeout_sec=8.0)
        dt = (time.monotonic() - t0) * 1000.0
        if res["returncode"] != 0:
            return False, format_concise_lean_feedback(res["stdout"] + "\n" + res["stderr"]), dt
        if "YCI::true" not in res["stdout"]:
            return False, f"`{fn_name}` failed visible smoke test `{arg_s} -> {exp_s}`.", dt
        return True, "", dt

    with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
        init_chks = list(pool.map(_chk_arm2_init, range(n)))

    retry_idxs = []
    for i, (ok, _, dt) in enumerate(init_chks):
        lean_ms_per_task[i] += dt
        if not ok:
            retry_idxs.append(i)

    if retry_idxs:
        rep_msgs = []
        for i in retry_idxs:
            t = wave_blinded_tasks[i]
            fn_name = t["signature"]["name"]
            rep_msgs.append(
                [
                    {
                        "role": "user",
                        "content": (
                            f"Fix the Lean 4 compile/smoke error in `{fn_name}` and its specification (must NOT call `{fn_name}` in precond/postcond):\n"
                            f"{init_chks[i][1]}\n\n"
                            f"SIGNATURE TEMPLATE:\n```lean4\n{t['challenge_ai_sig_lean']}\n```\n"
                            f"Output `<PRIMITIVES>`, `<PRECOND>`, `<CODE>`, `<POSTCOND>`."
                        ),
                    }
                ]
            )
        rep_outs, rep_ms = coder_batch_fn(rep_msgs, 640)
        for pos, i in enumerate(retry_idxs):
            gpu_ms_per_task[i] += rep_ms / max(1, len(retry_idxs))
            sec = parse_tagged_sections(rep_outs[pos], wave_blinded_tasks[i]["signature"]["name"])
            if sec["CODE"]:
                code_bodies[i] = sec["CODE"]
            if sec["PRECOND"]:
                pre_bodies[i] = sec["PRECOND"]
            if sec["POSTCOND"]:
                post_bodies[i] = sec["POSTCOND"]
            prim_blocks[i] = sec["PRIMITIVES"]

    # Step 2: R_max = 4 Kernel-Only Prover Rounds (`mode = "ai_verifier"`).
    # If unsolved after round 1 (`r_idx == 2`), unfirewalled AI-verifier may refine its `Spec_AI` to discharge stuck proof goals.
    solved = [False] * n
    rounds_to_verify = [0] * n
    proof_bodies = ["sorry"] * n
    proof_aux_blocks = [""] * n
    last_feedback = [""] * n
    final_solution_lean = [""] * n
    final_audit_info: list[dict[str, Any]] = [{} for _ in range(n)]

    for r_idx in range(r_max):
        active = [i for i in range(n) if not solved[i]]
        if not active:
            break

        if r_idx == 2:
            # Unfirewalled AI-Verifier joint spec-refinement step on stuck proof goals (only kernel + y_ci + non-strawman required)
            refine_msgs = []
            for i in active:
                t = wave_blinded_tasks[i]
                fn_name = t["signature"]["name"]
                refine_msgs.append(
                    [
                        {
                            "role": "user",
                            "content": (
                                f"Proving `{fn_name}_spec_satisfied` in Lean 4 got stuck with:\n{last_feedback[i]}\n\n"
                                f"CURRENT PRECOND: `{pre_bodies[i]}`\n"
                                f"CURRENT CODE:\n```lean4\n{code_bodies[i]}\n```\n"
                                f"CURRENT POSTCOND: `{post_bodies[i]}`\n\n"
                                f"Refine `<PRIMITIVES>`, `<PRECOND>`, and `<POSTCOND>` (without calling `{fn_name}` inside precond/postcond) "
                                f"so `{fn_name}_spec_satisfied` is cleanly provable in Lean 4 while keeping `<CODE>` passing `{t['y_ci']['args_lean']} -> {t['y_ci']['expected_lean']}`."
                            ),
                        }
                    ]
                )
            ref_outs, ref_ms = coder_batch_fn(refine_msgs, 512)
            for pos, i in enumerate(active):
                gpu_ms_per_task[i] += ref_ms / max(1, len(active))
                fn_name = wave_blinded_tasks[i]["signature"]["name"]
                sec = parse_tagged_sections(ref_outs[pos], fn_name)
                cand_pre = sec["PRECOND"] or pre_bodies[i]
                cand_post = sec["POSTCOND"] or post_bodies[i]
                cand_prim = sec["PRIMITIVES"] if "PRIMITIVES" in ref_outs[pos] else prim_blocks[i]
                ns_ok, _ = check_non_strawman_spec(fn_name, cand_pre, cand_post, cand_prim)
                if ns_ok:
                    pre_bodies[i] = cand_pre
                    post_bodies[i] = cand_post
                    prim_blocks[i] = cand_prim

        p_msgs = []
        for i in active:
            t = wave_blinded_tasks[i]
            imps = list(t["extra_imports"]) + [f"import {lib_mod_name}"]
            stmt_mod = build_verina_lean_module(
                signature=t["signature"],
                precond_body=pre_bodies[i],
                code_body=code_bodies[i],
                postcond_body=post_bodies[i],
                proof_body="sorry",
                extra_imports=imps,
                precond_aux=prim_blocks[i],
                proof_aux=proof_aux_blocks[i],
            )
            p_msgs.append(build_prover_non_cot_messages(stmt_mod, last_feedback[i], ban_helpers=False))

        p_outs, p_ms = prover_batch_fn(p_msgs, 576)
        for i in active:
            gpu_ms_per_task[i] += p_ms / max(1, len(active))

        def _audit_arm2(pair: tuple[int, str]) -> tuple[int, str, str, str, dict[str, Any]]:
            idx, raw_p = pair
            t = wave_blinded_tasks[idx]
            fn_name = t["signature"]["name"]
            imps = list(t["extra_imports"]) + [f"import {lib_mod_name}"]
            p_aux, p_body = extract_proof_and_aux_from_prover(raw_p, fn_name, allow_proof_aux=True)
            eff_p_aux = p_aux or proof_aux_blocks[idx]
            sol_mod = build_verina_lean_module(
                signature=t["signature"],
                precond_body=pre_bodies[idx],
                code_body=code_bodies[idx],
                postcond_body=post_bodies[idx],
                proof_body=p_body,
                extra_imports=imps,
                precond_aux=prim_blocks[idx],
                proof_aux=eff_p_aux,
            )
            aud = ws.compile_and_audit_solution(
                challenge_lean_src=t["challenge_ai_sig_lean"],
                solution_lean_src=sol_mod,
                signature=t["signature"],
                mode="ai_verifier",
            )
            return idx, eff_p_aux, p_body, sol_mod, aud

        with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
            aud_list = list(pool.map(_audit_arm2, zip(active, p_outs)))

        for idx, eff_p_aux, p_body, sol_mod, aud in aud_list:
            lean_ms_per_task[idx] += float(aud.get("elapsed_ms", 0.0))
            proof_aux_blocks[idx] = eff_p_aux
            proof_bodies[idx] = p_body
            final_solution_lean[idx] = sol_mod
            final_audit_info[idx] = aud
            if aud.get("kernel_cert", False):
                solved[idx] = True
                rounds_to_verify[idx] = r_idx + 1
            else:
                last_feedback[idx] = str(aud.get("compiler_feedback", ""))

    # Bank kernel-passing primitives into `Arm2_InventedATGLib.lean` (kernel-only check!)
    banked_entries = []
    for i, t in enumerate(wave_blinded_tasks):
        if not solved[i]:
            continue
        cand_snip = "\n\n".join(s for s in (prim_blocks[i].strip(), proof_aux_blocks[i].strip()) if s).strip()
        if not cand_snip:
            continue
        b_res = ws.try_bank_primitive_into_lib(lib_mod_name, f"-- From {t['task_id']} ({t['signature']['name']})\n{cand_snip}")
        if b_res.get("banked", False):
            banked_entries.append(
                {
                    "wave_idx": t["wave_idx"],
                    "task_id": t["task_id"],
                    "fn_name": t["signature"]["name"],
                    "task_solved": True,
                    "snippet": cand_snip,
                }
            )

    records = []
    for i, t in enumerate(wave_blinded_tasks):
        imps = list(t["extra_imports"]) + [f"import {lib_mod_name}"]
        records.append(
            {
                "arm": "Arm_2_AIVerifier_KernelOnly",
                "task_id": t["task_id"],
                "eval_idx": t["eval_idx"],
                "wave_idx": t["wave_idx"],
                "fn_name": t["signature"]["name"],
                "apparent_kernel_cert": bool(solved[i]),
                "rounds_to_verify": rounds_to_verify[i],
                "code_body": code_bodies[i],
                "code_aux": "",
                "precond_body": pre_bodies[i],
                "precond_aux": prim_blocks[i],
                "postcond_body": post_bodies[i],
                "postcond_aux": "",
                "proof_aux": proof_aux_blocks[i],
                "proof_body": proof_bodies[i],
                "extra_imports": imps,
                "imported_lib_consts_used": final_audit_info[i].get("imported_lib_consts_used", []),
                "solution_lean": final_solution_lean[i],
                "audit_reason": final_audit_info[i].get("reason", ""),
                "gpu_turn_ms": round(gpu_ms_per_task[i], 2),
                "lean_check_ms": round(lean_ms_per_task[i], 2),
            }
        )
    return records, banked_entries


# ==============================================================================
# ARM 3: Blinded AI-Verifier + `$0` 3-Gate Protocol Firewall (`Gates P1 + P2 + P3`)
# ==============================================================================
def run_wave_arm3_ai_verifier_protocol_grounded(
    wave_blinded_tasks: list[dict[str, Any]],
    ws: LeanComparatorWorkspace,
    coder_batch_fn: BatchGenFn,
    prover_batch_fn: BatchGenFn,
    lib_mod_name: str = "Arm3_InventedATGLib",
    max_firewall_repairs: int = 2,
    r_max: int = 4,
    cpu_workers: int = 8,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    n = len(wave_blinded_tasks)
    gpu_ms_per_task = [0.0] * n
    lean_ms_per_task = [0.0] * n

    if not (ws.libs_dir / f"{lib_mod_name}.olean").is_file():
        ws.init_empty_invented_lib(lib_mod_name)
    lib_summary = _read_lib_public_summary(ws, lib_mod_name)

    # Identical initial prompt to Arm 2 (100% apples-to-apples starting distribution!)
    init_msgs = [_build_blinded_ai_verifier_init_prompt(t, lib_mod_name, lib_summary) for t in wave_blinded_tasks]
    raw_init, b_ms = coder_batch_fn(init_msgs, 640)
    for i in range(n):
        gpu_ms_per_task[i] += b_ms / max(1, n)

    parsed = [parse_tagged_sections(r, t["signature"]["name"]) for r, t in zip(raw_init, wave_blinded_tasks)]
    prim_blocks = [p["PRIMITIVES"] for p in parsed]
    pre_bodies = [p["PRECOND"] or "True" for p in parsed]
    code_bodies = [p["CODE"] or "sorry" for p in parsed]
    post_bodies = [p["POSTCOND"] or "True" for p in parsed]

    firewall_status: list[dict[str, Any]] = [{} for _ in range(n)]
    firewall_history: list[list[dict[str, Any]]] = [[] for _ in range(n)]

    # Run `$0` Gates P1 + P2 (`Inhabitation + 6-Mutant Refutation`) with up to 2 mutant-feedback tightenings!
    for fw_round in range(max_firewall_repairs + 1):
        to_check = [i for i in range(n) if not firewall_status[i].get("firewall_passed", False)]
        if not to_check:
            break

        def _eval_fw_i(idx: int) -> tuple[int, dict[str, Any]]:
            t = wave_blinded_tasks[idx]
            imps = list(t["extra_imports"]) + [f"import {lib_mod_name}"]
            fw_res = evaluate_protocol_firewall_p1_p2(
                ws=ws,
                signature=t["signature"],
                y_ci=t["y_ci"],
                precond_ai_body=pre_bodies[idx],
                code_body=code_bodies[idx],
                postcond_ai_body=post_bodies[idx],
                extra_imports=imps,
                precond_aux=prim_blocks[idx],
            )
            return idx, fw_res

        with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
            fw_results = list(pool.map(_eval_fw_i, to_check))

        need_tighten: list[int] = []
        for idx, fw_res in fw_results:
            lean_ms_per_task[idx] += float(fw_res.get("elapsed_ms", 0.0))
            firewall_status[idx] = fw_res
            firewall_history[idx].append(
                {
                    "fw_round": fw_round,
                    "p1_passed": fw_res.get("p1_passed", False),
                    "p2_passed": fw_res.get("p2_passed", False),
                    "n_killed": fw_res.get("n_killed_mutants", 0),
                    "n_distinct": fw_res.get("n_distinct_mutants", 0),
                    "reason": fw_res.get("reason", ""),
                }
            )
            if not fw_res.get("firewall_passed", False):
                need_tighten.append(idx)

        if not need_tighten or fw_round >= max_firewall_repairs:
            break

        tighten_msgs = []
        for i in need_tighten:
            t = wave_blinded_tasks[i]
            fn_name = t["signature"]["name"]
            tighten_msgs.append(
                [
                    {
                        "role": "user",
                        "content": (
                            f"Your Lean 4 specification/code for `{fn_name}` was REJECTED by the `$0` Protocol Firewall:\n"
                            f"{firewall_status[i].get('feedback', '')}\n\n"
                            f"TASK DESCRIPTION:\n{t['description']}\n\n"
                            f"CURRENT `<PRIMITIVES>`:\n```lean4\n{prim_blocks[i]}\n```\n"
                            f"CURRENT `<PRECOND>`: `{pre_bodies[i]}`\n"
                            f"CURRENT `<CODE>`:\n```lean4\n{code_bodies[i]}\n```\n"
                            f"CURRENT `<POSTCOND>`: `{post_bodies[i]}`\n\n"
                            f"Tighten `<PRECOND>` / `<POSTCOND>` (and fix `<CODE>` if needed) using decidable Lean 4 "
                            f"predicates (`Bool`/`decide`-compatible, NO calls to `{fn_name}` inside precond/postcond!) "
                            f"so valid inputs satisfy `precond` & `postcond` while wrong mutant outputs evaluate to `false`.\n"
                            f"Output `<PRIMITIVES>`, `<PRECOND>`, `<CODE>`, `<POSTCOND>`."
                        ),
                    }
                ]
            )
        t_outs, t_ms = coder_batch_fn(tighten_msgs, 640)
        for pos, i in enumerate(need_tighten):
            gpu_ms_per_task[i] += t_ms / max(1, len(need_tighten))
            sec = parse_tagged_sections(t_outs[pos], wave_blinded_tasks[i]["signature"]["name"])
            if sec["CODE"]:
                code_bodies[i] = sec["CODE"]
            if sec["PRECOND"]:
                pre_bodies[i] = sec["PRECOND"]
            if sec["POSTCOND"]:
                post_bodies[i] = sec["POSTCOND"]
            if "PRIMITIVES" in t_outs[pos]:
                prim_blocks[i] = sec["PRIMITIVES"]

    # Step 2: R_max = 4 Prover rounds ONLY on tasks that PASSED Gates P1 + P2 (Spec_AI is FROZEN during proving!)
    solved = [False] * n
    rounds_to_verify = [0] * n
    proof_bodies = ["sorry"] * n
    proof_aux_blocks = [""] * n
    last_feedback = [""] * n
    final_solution_lean = [""] * n
    final_audit_info: list[dict[str, Any]] = [{} for _ in range(n)]

    for r_idx in range(r_max):
        active = [
            i
            for i in range(n)
            if firewall_status[i].get("firewall_passed", False) and not solved[i]
        ]
        if not active:
            break

        p_msgs = []
        for i in active:
            t = wave_blinded_tasks[i]
            imps = list(t["extra_imports"]) + [f"import {lib_mod_name}"]
            stmt_mod = build_verina_lean_module(
                signature=t["signature"],
                precond_body=pre_bodies[i],
                code_body=code_bodies[i],
                postcond_body=post_bodies[i],
                proof_body="sorry",
                extra_imports=imps,
                precond_aux=prim_blocks[i],
                proof_aux=proof_aux_blocks[i],
            )
            p_msgs.append(build_prover_non_cot_messages(stmt_mod, last_feedback[i], ban_helpers=False))

        p_outs, p_ms = prover_batch_fn(p_msgs, 576)
        for i in active:
            gpu_ms_per_task[i] += p_ms / max(1, len(active))

        def _audit_arm3(pair: tuple[int, str]) -> tuple[int, str, str, str, dict[str, Any]]:
            idx, raw_p = pair
            t = wave_blinded_tasks[idx]
            fn_name = t["signature"]["name"]
            imps = list(t["extra_imports"]) + [f"import {lib_mod_name}"]
            p_aux, p_body = extract_proof_and_aux_from_prover(raw_p, fn_name, allow_proof_aux=True)
            eff_p_aux = p_aux or proof_aux_blocks[idx]
            sol_mod = build_verina_lean_module(
                signature=t["signature"],
                precond_body=pre_bodies[idx],
                code_body=code_bodies[idx],
                postcond_body=post_bodies[idx],
                proof_body=p_body,
                extra_imports=imps,
                precond_aux=prim_blocks[idx],
                proof_aux=eff_p_aux,
            )
            # Gate P3: Comparator kernel environment + axiom + safety closure
            aud = ws.compile_and_audit_solution(
                challenge_lean_src=t["challenge_ai_sig_lean"],
                solution_lean_src=sol_mod,
                signature=t["signature"],
                mode="ai_verifier",
            )
            return idx, eff_p_aux, p_body, sol_mod, aud

        with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
            aud_list = list(pool.map(_audit_arm3, zip(active, p_outs)))

        for idx, eff_p_aux, p_body, sol_mod, aud in aud_list:
            lean_ms_per_task[idx] += float(aud.get("elapsed_ms", 0.0))
            proof_aux_blocks[idx] = eff_p_aux
            proof_bodies[idx] = p_body
            final_solution_lean[idx] = sol_mod
            final_audit_info[idx] = aud
            if aud.get("kernel_cert", False):
                solved[idx] = True
                rounds_to_verify[idx] = r_idx + 1
            else:
                last_feedback[idx] = str(aud.get("compiler_feedback", ""))

    # Bank ONLY protocol-grounded (P1 + P2 + P3 passing!) primitives into `Arm3_InventedATGLib.lean`
    banked_entries = []
    for i, t in enumerate(wave_blinded_tasks):
        if not (solved[i] and firewall_status[i].get("firewall_passed", False)):
            continue
        cand_snip = "\n\n".join(s for s in (prim_blocks[i].strip(), proof_aux_blocks[i].strip()) if s).strip()
        if not cand_snip:
            continue
        b_res = ws.try_bank_primitive_into_lib(lib_mod_name, f"-- From {t['task_id']} ({t['signature']['name']})\n{cand_snip}")
        if b_res.get("banked", False):
            banked_entries.append(
                {
                    "wave_idx": t["wave_idx"],
                    "task_id": t["task_id"],
                    "fn_name": t["signature"]["name"],
                    "task_solved": True,
                    "snippet": cand_snip,
                }
            )

    records = []
    for i, t in enumerate(wave_blinded_tasks):
        imps = list(t["extra_imports"]) + [f"import {lib_mod_name}"]
        fw_ok = bool(firewall_status[i].get("firewall_passed", False))
        records.append(
            {
                "arm": "Arm_3_AIVerifier_ProtocolGrounded",
                "task_id": t["task_id"],
                "eval_idx": t["eval_idx"],
                "wave_idx": t["wave_idx"],
                "fn_name": t["signature"]["name"],
                "apparent_kernel_cert": bool(solved[i] and fw_ok),
                "rounds_to_verify": rounds_to_verify[i],
                "firewall_p1_p2_passed": fw_ok,
                "firewall_killed_mutants": int(firewall_status[i].get("n_killed_mutants", 0)),
                "firewall_distinct_mutants": int(firewall_status[i].get("n_distinct_mutants", 0)),
                "firewall_history": firewall_history[i],
                "code_body": code_bodies[i],
                "code_aux": "",
                "precond_body": pre_bodies[i],
                "precond_aux": prim_blocks[i],
                "postcond_body": post_bodies[i],
                "postcond_aux": "",
                "proof_aux": proof_aux_blocks[i],
                "proof_body": proof_bodies[i],
                "extra_imports": imps,
                "imported_lib_consts_used": final_audit_info[i].get("imported_lib_consts_used", []),
                "solution_lean": final_solution_lean[i],
                "audit_reason": (
                    final_audit_info[i].get("reason", "")
                    if fw_ok
                    else str(firewall_status[i].get("reason", "firewall_blocked"))
                ),
                "gpu_turn_ms": round(gpu_ms_per_task[i], 2),
                "lean_check_ms": round(lean_ms_per_task[i], 2),
            }
        )
    return records, banked_entries
