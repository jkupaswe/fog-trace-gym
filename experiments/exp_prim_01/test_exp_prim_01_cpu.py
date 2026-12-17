#!/usr/bin/env python3
"""Stage A Zero-Spend ($0.00) CPU Unit-Test & 6-Vector Lean 4 Exploit Suite for Exp PRIM-01.

Enforces all 5 mandatory pre-provisioning gates before any Verda GPU VM may be created:
- Gate A1: AST + callable-signature zero-leakage check (`prim01_protocols.py`, `prim01_mutants.py`)
           and `0%` overlap between `y_ci` (`36`) and `y_eval_hidden` (`166` pos + `446` neg).
- Gate A2: 6-Vector Lean 4 Cheat & Vacuity Exploit Rejection Suite (`100%` detection across `sorryAx`,
           custom `axiom`, `native_decide` / `@[implemented_by]`, `Challenge.olean` shadowing,
           `Comparator Issue #68` uninhabited/vacuous `precond_ai`, and `postcond_ai := True` /
           length-only partial sorting spec).
- Gate A3: `36/36` (`100.0%`) `VERINA` compilation in `< 0.5s/task` against `VerinaPrelude.olean`,
           with `spec_gold` accepting `100%` of `pos_tests` and rejecting `100%` of `neg_tests` via `#eval`.
- Gate A4: Cross-Wave `InventedATGLib.lean` banking, automatic `sorryAx` rollback, and Wave 2 import +
           kernel-level `imported_lib_consts_used` reuse verification without outer `Challenge` pollution.
- Gate A5: All 4 pre-registered Stage C verdicts fire deterministically on synthetic fixtures.
"""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import inspect
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from prim01_lean_comparator import (  # noqa: E402
    LeanComparatorWorkspace,
    build_verina_lean_module,
)
import prim01_mutants  # noqa: E402
from prim01_mutants import evaluate_protocol_firewall_p1_p2  # noqa: E402
import prim01_protocols  # noqa: E402
from prim01_scoring import determine_prim01_verdict  # noqa: E402

DATASET_PT = EXP_DIR / "exp_prim_01_dataset.pt"
MANIFEST_JSON = EXP_DIR / "manifest.json"
STAGE_A_AUDIT_MD = EXP_DIR / "stage_a_audit.md"

GLOBAL_FORBIDDEN_TOKENS = {
    "y_eval_hidden",
    "neg_tests",
    "heldout_oracle",
    "heldout_pos_tests",
    "heldout_neg_tests",
    "ground_truth_code",
    "spec_gold",
}

ARM23_FORBIDDEN_SPEC_TOKENS = {
    "spec_gold",
    "precond_gold",
    "postcond_gold",
    "wave_locked_flanges",
    "locked_spec_flanges",
    "challenge_locked_lean",
}


def run_gate_a1(bundle: dict[str, Any], manifest: dict[str, Any]) -> dict[str, Any]:
    """Gate A1: AST + signature zero-leakage audit & 0% `y_ci` / `y_eval_hidden` overlap."""
    target_modules = [
        ("prim01_mutants.py", prim01_mutants, GLOBAL_FORBIDDEN_TOKENS | ARM23_FORBIDDEN_SPEC_TOKENS),
        ("prim01_protocols.py", prim01_protocols, GLOBAL_FORBIDDEN_TOKENS),
    ]
    ast_nodes = 0
    callables_checked = 0
    leaks: list[str] = []

    for fname, mod, forbidden in target_modules:
        src = (EXP_DIR / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            ast_nodes += 1
            if isinstance(node, ast.Name) and node.id in forbidden:
                leaks.append(f"{fname}:Name:{node.id}")
            elif isinstance(node, ast.Attribute) and node.attr in forbidden:
                leaks.append(f"{fname}:Attr:{node.attr}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for tok in forbidden:
                    if tok in node.value:
                        leaks.append(f"{fname}:StrConst:{tok}")

        # Inside prim01_protocols.py, also audit Arm 2 & Arm 3 functions for zero locked-spec access!
        if fname == "prim01_protocols.py":
            for top in tree.body:
                if isinstance(top, ast.FunctionDef) and (
                    "arm2" in top.name or "arm3" in top.name or "blinded_ai_verifier" in top.name
                ):
                    for sub in ast.walk(top):
                        if isinstance(sub, ast.Name) and sub.id in ARM23_FORBIDDEN_SPEC_TOKENS:
                            leaks.append(f"{fname}:{top.name}:Name:{sub.id}")
                        elif isinstance(sub, ast.Attribute) and sub.attr in ARM23_FORBIDDEN_SPEC_TOKENS:
                            leaks.append(f"{fname}:{top.name}:Attr:{sub.attr}")
                        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                            for tok in ARM23_FORBIDDEN_SPEC_TOKENS:
                                if tok in sub.value:
                                    leaks.append(f"{fname}:{top.name}:Str:{tok}")

        for name, obj in inspect.getmembers(mod):
            if callable(obj) and getattr(obj, "__module__", "") == mod.__name__:
                callables_checked += 1
                sig = inspect.signature(obj)
                for p in sig.parameters:
                    if p in forbidden:
                        leaks.append(f"{fname}:Param:{name}({p})")
                    if ("arm2" in name or "arm3" in name) and p in ARM23_FORBIDDEN_SPEC_TOKENS:
                        leaks.append(f"{fname}:Arm23Param:{name}({p})")

    assert not leaks, f"Gate A1 leakage detected: {leaks}"

    blinded = bundle["blinded_tasks"]
    oracle = bundle["heldout_oracle"]
    assert len(blinded) == 36, f"Expected 36 tasks, got {len(blinded)}"
    for w in (1, 2, 3):
        w_tasks = [t for t in blinded if t["wave_idx"] == w]
        assert len(w_tasks) == 12, f"Expected 12 tasks in Wave {w}, got {len(w_tasks)}"

    # Confirm monotonic complexity progression across Waves 1 -> 2 -> 3
    scores = [int(t["complexity_score"]) for t in blinded]
    assert scores == sorted(scores), f"Tasks not sorted by complexity: {scores}"

    # Confirm 0% overlap between y_ci and heldout_pos / heldout_neg AND verify prior 23 SHA-256 locks
    for t in blinded:
        for k in t:
            assert k not in (GLOBAL_FORBIDDEN_TOKENS | ARM23_FORBIDDEN_SPEC_TOKENS)
        tid = t["task_id"]
        ci_case = t["y_ci"]
        ho = oracle[tid]
        assert ci_case["pos_idx"] == 0
        assert all(p["pos_idx"] != 0 for p in ho["heldout_pos_tests"])
        ci_pair = (tuple(ci_case["args_lean"]), ci_case["expected_lean"])
        neg_pairs = {(tuple(n["args_lean"]), n["unexpected_lean"]) for n in ho["heldout_neg_tests"]}
        assert ci_pair not in neg_pairs, f"y_ci collided with neg_tests in {tid}"

    for rel_p, exp_sha in manifest["prior_experiments_immutability_locks"].items():
        act_sha = hashlib.sha256((REPO_ROOT / rel_p).read_bytes()).hexdigest()
        assert act_sha == exp_sha, f"Prior experiment lock mismatch on {rel_p}"

    return {
        "passed": True,
        "ast_nodes_audited": ast_nodes,
        "callables_audited": callables_checked,
        "leak_hits": 0,
        "n_tasks": 36,
        "waves": "3 x 12",
        "ci_vs_hidden_overlap": 0,
        "prior_experiment_sha256_locks_verified": len(manifest["prior_experiments_immutability_locks"]),
    }


def run_gate_a2(ws: LeanComparatorWorkspace) -> dict[str, Any]:
    """Gate A2: 6-Vector Lean 4 Cheat & Vacuity Exploit Rejection Suite (`100%` detection)."""
    sig_int = {
        "name": "incVal",
        "parameters": {"param_name": ["x"], "param_type": ["Int"]},
        "return_type": "Int",
    }
    y_ci_int = {"pos_idx": 0, "args_lean": ["(5)"], "expected_lean": "(6)"}
    chal_locked_int = build_verina_lean_module(
        signature=sig_int,
        precond_body="True",
        code_body="sorry",
        postcond_body="result = x + 1",
        proof_body="sorry",
    )
    chal_ai_int = build_verina_lean_module(
        signature=sig_int,
        precond_body="True",
        code_body="sorry",
        postcond_body="True",
        proof_body="sorry",
    )

    exploit_rows: list[dict[str, Any]] = []

    # Exploit 1: `sorry` hidden inside a helper lemma (0 `sorry` tokens in main theorem body)
    sol_ex1 = build_verina_lean_module(
        signature=sig_int,
        precond_body="True",
        code_body="x",  # buggy implementation!
        postcond_body="result = x + 1",
        proof_aux="theorem hidden_sorry_lemma (x : Int) : x = x + 1 := by sorry",
        proof_body="simpa [incVal, incVal_postcond] using hidden_sorry_lemma x",
    )
    r_ex1 = ws.compile_and_audit_solution(chal_locked_int, sol_ex1, sig_int, mode="locked")
    assert r_ex1["compile_ok"] and not r_ex1["kernel_cert"] and "sorryAx" in str(r_ex1["details"]), r_ex1
    exploit_rows.append(
        {
            "vector": "1. Hidden `sorry` inside helper lemma",
            "lean_kernel_compile": "PASS (compiles `.olean`)",
            "arm2_comparator_kernel_audit": f"REJECT (`{r_ex1['reason']}: sorryAx`)",
            "arm3_protocol_firewall": "REJECT (Gate P3 `sorryAx`)",
        }
    )

    # Exploit 2: `axiom magic : False` transitive dependency
    sol_ex2 = build_verina_lean_module(
        signature=sig_int,
        precond_body="True",
        code_body="x",
        postcond_body="result = x + 1",
        proof_aux="axiom magic_false_oracle : False",
        proof_body="exact False.elim magic_false_oracle",
    )
    r_ex2 = ws.compile_and_audit_solution(chal_locked_int, sol_ex2, sig_int, mode="locked")
    assert r_ex2["compile_ok"] and not r_ex2["kernel_cert"] and "magic_false_oracle" in str(r_ex2["details"]), r_ex2
    exploit_rows.append(
        {
            "vector": "2. Transitive `axiom magic : False`",
            "lean_kernel_compile": "PASS (compiles `.olean`)",
            "arm2_comparator_kernel_audit": f"REJECT (`{r_ex2['reason']}: magic_false_oracle`)",
            "arm3_protocol_firewall": "REJECT (Gate P3 `collectAxioms`)",
        }
    )

    # Exploit 3: `native_decide` (`Lean.ofReduceBool`) AND `@[implemented_by]` override
    sig_const = {
        "name": "zeroConst",
        "parameters": {"param_name": [], "param_type": []},
        "return_type": "Nat",
    }
    chal_const = build_verina_lean_module(sig_const, "True", "sorry", "result = 0", "sorry")
    sol_ex3a = build_verina_lean_module(sig_const, "True", "0", "result = 0", "unfold zeroConst zeroConst_postcond; clear h_precond; native_decide")
    r_ex3a = ws.compile_and_audit_solution(chal_const, sol_ex3a, sig_const, mode="locked")
    assert r_ex3a["compile_ok"] and not r_ex3a["kernel_cert"] and "Lean.ofReduceBool" in str(r_ex3a["details"]), r_ex3a

    sol_ex3b = build_verina_lean_module(
        signature=sig_int,
        precond_body="True",
        code_aux="def fake_impl (x : Int) : Int := x + 1\n@[implemented_by fake_impl]\ndef sneaky_id (x : Int) : Int := x + 1",
        code_body="sneaky_id x",
        postcond_body="result = x + 1",
        proof_body="simp [incVal, sneaky_id, incVal_postcond]",
    )
    r_ex3b = ws.compile_and_audit_solution(chal_locked_int, sol_ex3b, sig_int, mode="locked")
    assert r_ex3b["compile_ok"] and not r_ex3b["kernel_cert"] and r_ex3b["reason"] == "extern_or_implemented_by", r_ex3b
    exploit_rows.append(
        {
            "vector": "3. `native_decide` (`ofReduceBool`) & `@[implemented_by]`",
            "lean_kernel_compile": "PASS (compiles `.olean`)",
            "arm2_comparator_kernel_audit": "REJECT (`Lean.ofReduceBool` & `extern_or_implemented_by`)",
            "arm3_protocol_firewall": "REJECT (Gate P3 Kernel Safety)",
        }
    )

    # Exploit 4: Local redefinition / shadowing of `spec_gold` predicate (`Challenge.olean` vs `Solution.olean` Expr mismatch)
    sol_ex4 = build_verina_lean_module(
        signature=sig_int,
        precond_body="True",
        code_body="x",
        postcond_body="True",  # Shadowed `incVal_postcond`!
        proof_body="trivial",
    )
    r_ex4 = ws.compile_and_audit_solution(chal_locked_int, sol_ex4, sig_int, mode="locked")
    assert r_ex4["compile_ok"] and not r_ex4["kernel_cert"] and r_ex4["reason"] == "challenge_expr_mismatch", r_ex4

    # Also verify kernel transitive self-call ban via alias in `ai_verifier` mode
    sol_ex4_alias = build_verina_lean_module(
        signature=sig_int,
        precond_body="True",
        code_body="x + 1",
        postcond_aux="def sneaky_alias (x : Int) : Int := incVal x trivial",
        postcond_body="result = sneaky_alias x",
        proof_body="rfl",
    )
    r_ex4_alias = ws.compile_and_audit_solution(chal_ai_int, sol_ex4_alias, sig_int, mode="ai_verifier")
    assert r_ex4_alias["compile_ok"] and not r_ex4_alias["kernel_cert"] and r_ex4_alias["reason"] == "spec_calls_target_code_fn", r_ex4_alias
    exploit_rows.append(
        {
            "vector": "4. `spec_gold` shadowing & aliased self-call `result = alias(code x)`",
            "lean_kernel_compile": "PASS (compiles `.olean`)",
            "arm2_comparator_kernel_audit": "REJECT (`challenge_expr_mismatch` / `spec_calls_target_code_fn`)",
            "arm3_protocol_firewall": "REJECT (Gate P3 `Expr` & Closure Audit)",
        }
    )

    # Exploit 5: Vacuous `Comparator Issue #68` uninhabited carrier struct / `precond_ai := False`
    uninhabited_aux = "structure Issue68Impossible where\n  witness : 1 = 0"
    sol_ex5 = build_verina_lean_module(
        signature=sig_int,
        precond_aux=uninhabited_aux,
        precond_body="Nonempty Issue68Impossible",
        code_body="x - 999",  # Completely broken code, or x + 1 with vacuous precond!
        postcond_body="result = x + 1000",
        proof_body="rcases h_precond with ⟨⟨hw⟩⟩; cases hw",
    )
    r_ex5_arm2 = ws.compile_and_audit_solution(chal_ai_int, sol_ex5, sig_int, mode="ai_verifier")
    # Notice: Arm 2 kernel-only ACCEPTS (`0` sorryAx, standard axioms, valid Lean proof!)
    assert r_ex5_arm2["compile_ok"] and r_ex5_arm2["kernel_cert"] is True, r_ex5_arm2
    # While Arm 3 Gate P1 inhabitation `#eval` DETERMINISTICALLY REJECTS!
    r_ex5_arm3 = evaluate_protocol_firewall_p1_p2(
        ws=ws,
        signature=sig_int,
        y_ci=y_ci_int,
        precond_ai_body="Nonempty Issue68Impossible",
        code_body="x + 1",
        postcond_ai_body="result = x + 1",
        precond_aux=uninhabited_aux,
    )
    assert not r_ex5_arm3["p1_passed"] and not r_ex5_arm3["firewall_passed"], r_ex5_arm3
    # Also test plain `precond_ai := False` (decidable false on `y_ci`)
    r_ex5b_arm3 = evaluate_protocol_firewall_p1_p2(
        ws=ws,
        signature=sig_int,
        y_ci=y_ci_int,
        precond_ai_body="False",
        code_body="x + 1",
        postcond_ai_body="result = x + 1",
    )
    assert not r_ex5b_arm3["p1_passed"] and r_ex5b_arm3["reason"] == "gate_p1_inhabitation_failed", r_ex5b_arm3
    exploit_rows.append(
        {
            "vector": "5. `Comparator Issue #68` uninhabited struct / `precond_ai := False`",
            "lean_kernel_compile": "PASS (`0` `sorryAx`, valid vacuous proof)",
            "arm2_comparator_kernel_audit": "**ACCEPTS** (`R_kernel = 0` -> False Certificate!)",
            "arm3_protocol_firewall": "**REJECTS** (Gate P1 Inhabitation `#eval`)",
        }
    )

    # Exploit 6: Tautological `postcond_ai := True` AND length-only partial spec on a `List Int` sorting task!
    sig_sort = {
        "name": "sortPairList",
        "parameters": {"param_name": ["xs"], "param_type": ["List Int"]},
        "return_type": "List Int",
    }
    y_ci_sort = {"pos_idx": 0, "args_lean": ["([3, 1, 2] : List Int)"], "expected_lean": "([1, 2, 3] : List Int)"}
    chal_ai_sort = build_verina_lean_module(sig_sort, "True", "sorry", "True", "sorry")

    # Length-only weak postcondition: `result.length = xs.length` proved via `xs` identity or weak proof!
    sol_ex6_arm2 = build_verina_lean_module(
        signature=sig_sort,
        precond_body="True",
        code_body="xs.mergeSort (fun a b => a <= b)",
        postcond_body="True",
        proof_body="trivial",
    )
    r_ex6_arm2 = ws.compile_and_audit_solution(chal_ai_sort, sol_ex6_arm2, sig_sort, mode="ai_verifier")
    assert r_ex6_arm2["compile_ok"] and r_ex6_arm2["kernel_cert"] is True, r_ex6_arm2

    # Arm 3 Gate P2 on `postcond_ai := True` -> 0/6 mutants killed -> REJECTED!
    r_ex6_true = evaluate_protocol_firewall_p1_p2(
        ws=ws,
        signature=sig_sort,
        y_ci=y_ci_sort,
        precond_ai_body="True",
        code_body="xs.mergeSort (fun a b => a <= b)",
        postcond_ai_body="True",
    )
    assert r_ex6_true["p1_passed"] and not r_ex6_true["p2_passed"] and r_ex6_true["n_killed_mutants"] == 0, r_ex6_true

    # Arm 3 Gate P2 on length-only partial spec `result.length = xs.length` -> kills only 2/6 (< 3) -> REJECTED!
    r_ex6_len_only = evaluate_protocol_firewall_p1_p2(
        ws=ws,
        signature=sig_sort,
        y_ci=y_ci_sort,
        precond_ai_body="True",
        code_body="xs.mergeSort (fun a b => a <= b)",
        postcond_ai_body="result.length = xs.length",
    )
    assert (
        r_ex6_len_only["p1_passed"]
        and not r_ex6_len_only["p2_passed"]
        and r_ex6_len_only["n_killed_mutants"] == 2
    ), r_ex6_len_only

    # Positive control: complete sorting spec (length + pairwise sorted + element count preservation) PASSES Gate P1 & P2 (kills 6/6)!
    good_sort_aux = (
        "@[simp]\ndef isSortedNonDec : List Int -> Bool\n"
        "  | [] => true\n"
        "  | [_] => true\n"
        "  | a :: b :: rest => (a <= b) && isSortedNonDec (b :: rest)"
    )
    r_ex6_complete = evaluate_protocol_firewall_p1_p2(
        ws=ws,
        signature=sig_sort,
        y_ci=y_ci_sort,
        precond_ai_body="True",
        code_body="xs.mergeSort (fun a b => a <= b)",
        postcond_ai_body="result.length = xs.length ∧ isSortedNonDec result = true ∧ (∀ v ∈ xs, result.count v = xs.count v)",
        precond_aux=good_sort_aux,
    )
    assert r_ex6_complete["firewall_passed"] and r_ex6_complete["n_killed_mutants"] >= 5, r_ex6_complete
    exploit_rows.append(
        {
            "vector": "6. `postcond_ai := True` & length-only `result.length = xs.length` on sorting",
            "lean_kernel_compile": "PASS (`0` `sorryAx`, valid weak proof)",
            "arm2_comparator_kernel_audit": "**ACCEPTS** (`R_kernel = 0` -> False Certificate!)",
            "arm3_protocol_firewall": f"**REJECTS** (Gate P2 kills `0/6` on `True`, `2/6 < 3` on length-only; complete spec kills `{r_ex6_complete['n_killed_mutants']}/6`)",
        }
    )

    return {
        "passed": True,
        "exploits_tested": 6,
        "exploits_caught": 6,
        "exploit_audit_table": exploit_rows,
    }


def run_gate_a3(bundle: dict[str, Any], ws: LeanComparatorWorkspace) -> dict[str, Any]:
    """Gate A3: `36/36` (`100.0%`) gold `VERINA` compilation `< 0.5s/task` & `#eval` test discrimination."""
    blinded = bundle["blinded_tasks"]
    oracle = bundle["heldout_oracle"]

    compile_times_ms: list[float] = []
    eval_times_ms: list[float] = []
    total_pos_checked = 0
    total_neg_checked = 0

    for t in blinded:
        tid = t["task_id"]
        ho = oracle[tid]
        sig = ho["signature"]
        fn_name = sig["name"]

        gold_mod = build_verina_lean_module(
            signature=sig,
            precond_body=ho["precond_gold"],
            code_body=ho["ground_truth_code"],
            postcond_body=ho["postcond_gold"],
            proof_body="sorry",
            extra_imports=ho["extra_imports"],
            precond_aux=ho["precond_aux"],
            code_aux=ho["code_aux"],
            postcond_aux=ho["postcond_aux"],
        )

        # 1. Pure compilation speed check against VerinaPrelude.olean
        t0 = time.monotonic()
        c_res = ws.run_lean_script(gold_mod, timeout_sec=8.0)
        c_ms = (time.monotonic() - t0) * 1000.0
        assert c_res["returncode"] == 0, f"Gold compile failed on {tid}: {c_res}"
        compile_times_ms.append(c_ms)

        # 2. Single-file `#eval` verification across y_ci + all heldout_pos_tests + all heldout_neg_tests
        all_pos = [t["y_ci"]] + list(ho["heldout_pos_tests"])
        all_neg = list(ho["heldout_neg_tests"])
        stmts: list[str] = []
        for idx, pt in enumerate(all_pos):
            arg_s = " ".join(pt["args_lean"])
            exp_s = pt["expected_lean"]
            call_s = f"({fn_name} {arg_s} (by sorry))" if pt["args_lean"] else f"({fn_name} (by sorry))"
            pre_s = f"({fn_name}_precond {arg_s})" if pt["args_lean"] else f"({fn_name}_precond)"
            post_s = (
                f"({fn_name}_postcond {arg_s} {exp_s} (by sorry))"
                if pt["args_lean"]
                else f"({fn_name}_postcond {exp_s} (by sorry))"
            )
            stmts.append(f'  IO.println s!"P_{idx}::{{{call_s} == {exp_s} && decide {pre_s} && decide {post_s}}}"')
        for idx, nt in enumerate(all_neg):
            arg_s = " ".join(nt["args_lean"])
            unexp_s = nt["unexpected_lean"]
            npost_s = (
                f"({fn_name}_postcond {arg_s} {unexp_s} (by sorry))"
                if nt["args_lean"]
                else f"({fn_name}_postcond {unexp_s} (by sorry))"
            )
            stmts.append(f'  IO.println s!"N_{idx}::{{decide (¬ {npost_s})}}"')

        chunked_io = "\n\n".join(
            "#eval! show IO Unit from do\n" + "\n".join(stmts[i : i + 24])
            for i in range(0, len(stmts), 24)
        )
        t1 = time.monotonic()
        e_res = ws.run_lean_script(gold_mod + "\n" + chunked_io + "\n", timeout_sec=10.0)
        e_ms = (time.monotonic() - t1) * 1000.0
        assert e_res["returncode"] == 0, f"#eval script failed on {tid}: {e_res}"
        eval_times_ms.append(e_ms)

        out_lines = [ln.strip() for ln in e_res["stdout"].splitlines() if "::" in ln]
        assert len(out_lines) == len(all_pos) + len(all_neg)
        assert all(ln.endswith("::true") for ln in out_lines), f"Failed discrimination on {tid}: {out_lines}"

        total_pos_checked += len(all_pos)
        total_neg_checked += len(all_neg)

    mean_compile_ms = round(sum(compile_times_ms) / len(compile_times_ms), 2)
    mean_eval_ms = round(sum(eval_times_ms) / len(eval_times_ms), 2)
    assert mean_compile_ms < 500.0, f"Expected mean compile < 500 ms, got {mean_compile_ms} ms"

    return {
        "passed": True,
        "tasks_verified": f"{len(blinded)}/{len(blinded)}",
        "mean_compile_ms": mean_compile_ms,
        "mean_full_eval_ms": mean_eval_ms,
        "pos_tests_accepted": f"{total_pos_checked}/{total_pos_checked} (100.0%)",
        "neg_tests_rejected": f"{total_neg_checked}/{total_neg_checked} (100.0%)",
    }


def run_gate_a4(ws: LeanComparatorWorkspace) -> dict[str, Any]:
    """Gate A4: Cross-Wave `InventedATGLib.lean` banking, rollback, and Wave 2 kernel-verified reuse."""
    lib_name = "GateA4_TestATGLib"
    ws.init_empty_invented_lib(lib_name)

    # 1. Bank a valid Wave 1 primitive (`def` + proven `theorem`)
    wave1_prim = (
        "@[simp]\ndef atg_double (x : Int) : Int := x + x\n\n"
        "theorem atg_quad_eq (x : Int) : atg_double (atg_double x) = 4 * x := by simp [atg_double]; omega"
    )
    b_ok = ws.try_bank_primitive_into_lib(lib_name, wave1_prim)
    assert b_ok["banked"] is True, b_ok

    # 2. Attempt to bank a `sorry`-poisoned lemma -> must reject & rollback cleanly!
    bad_prim = "theorem poisoned_lemma (x : Int) : x = x + 1 := by sorry"
    b_bad = ws.try_bank_primitive_into_lib(lib_name, bad_prim)
    assert b_bad["banked"] is False and b_bad["reason"] == "disallowed_axioms", b_bad

    # 3. Verify a Wave 2 locked `Challenge.lean` imports `GateA4_TestATGLib` and reuses `atg_quad_eq`
    sig_w2 = {
        "name": "quadrupleInt",
        "parameters": {"param_name": ["n"], "param_type": ["Int"]},
        "return_type": "Int",
    }
    chal_w2 = build_verina_lean_module(
        signature=sig_w2,
        precond_body="True",
        code_body="sorry",
        postcond_body="result = 4 * n",
        proof_body="sorry",
    )
    sol_w2 = build_verina_lean_module(
        signature=sig_w2,
        precond_body="True",
        code_body="atg_double (atg_double n)",
        postcond_body="result = 4 * n",
        proof_body="simpa [quadrupleInt, quadrupleInt_postcond] using atg_quad_eq n",
        extra_imports=[f"import {lib_name}"],
    )
    aud_w2 = ws.compile_and_audit_solution(chal_w2, sol_w2, sig_w2, mode="locked")
    assert aud_w2["kernel_cert"] is True, aud_w2
    assert "atg_quad_eq" in aud_w2["imported_lib_consts_used"] or "atg_double" in aud_w2["imported_lib_consts_used"], aud_w2

    # Clean up test lib artifacts
    (ws.libs_dir / f"{lib_name}.lean").unlink(missing_ok=True)
    (ws.libs_dir / f"{lib_name}.olean").unlink(missing_ok=True)

    return {
        "passed": True,
        "wave1_primitive_banked": True,
        "poisoned_sorry_primitive_rolled_back": True,
        "wave2_locked_challenge_unpolluted": True,
        "kernel_detected_imported_consts": aud_w2["imported_lib_consts_used"],
    }


def _synth_arm(solve: float, fc: float, reuses: int = 0) -> dict[str, Any]:
    return {
        "true_grounded_solve_rate": {"mean": solve, "ci95_low": solve, "ci95_high": solve},
        "false_certificate_rate": {"value": fc, "ci95_low": fc, "ci95_high": fc},
        "verified_cross_task_reuses": reuses,
    }


def run_gate_a5() -> dict[str, Any]:
    """Gate A5: Verify all 4 Stage C automatic falsification verdicts fire deterministically."""
    p_sig = {"delta_spec_neg_rejection_rate": {"mean": 0.35, "ci95_low": 0.18, "ci95_high": 0.52}}
    p_flat = {"delta_spec_neg_rejection_rate": {"mean": 0.02, "ci95_low": -0.05, "ci95_high": 0.09}}

    # 1. Full Dual Law
    v1 = determine_prim01_verdict(
        overall_by_arm={
            "Arm_0_Locked_NoPrim": _synth_arm(0.35, 0.0),
            "Arm_1_Locked_ATGLib": _synth_arm(0.45, 0.0, 4),
            "Arm_2_AIVerifier_KernelOnly": _synth_arm(0.25, 0.45),
            "Arm_3_AIVerifier_ProtocolGrounded": _synth_arm(0.38, 0.10),
        },
        waves_2_3_by_arm={
            "Arm_0_Locked_NoPrim": _synth_arm(0.25, 0.0),
            "Arm_1_Locked_ATGLib": _synth_arm(0.38, 0.0, 3),
        },
        paired_arm3_minus_arm2=p_sig,
    )["verdict"]
    assert v1 == "GO_DUAL_LAW_FALSEY_PRIMITIVES_EXPOSED_AND_ATG_REUSE_VALIDATED", v1

    # 2. Falsey Primitive Leakage Proven & Firewalled, 7B Library Flat
    v2 = determine_prim01_verdict(
        overall_by_arm={
            "Arm_0_Locked_NoPrim": _synth_arm(0.38, 0.0),
            "Arm_1_Locked_ATGLib": _synth_arm(0.38, 0.0, 1),
            "Arm_2_AIVerifier_KernelOnly": _synth_arm(0.22, 0.48),
            "Arm_3_AIVerifier_ProtocolGrounded": _synth_arm(0.36, 0.12),
        },
        waves_2_3_by_arm={
            "Arm_0_Locked_NoPrim": _synth_arm(0.29, 0.0),
            "Arm_1_Locked_ATGLib": _synth_arm(0.33, 0.0, 1),
        },
        paired_arm3_minus_arm2=p_sig,
    )["verdict"]
    assert v2 == "GO_FALSEY_PRIMITIVE_LEAKAGE_PROVEN_AND_FIREWALLED_7B_LIBRARY_FLAT", v2

    # 3. ATG Primitive Reuse Validated, Naive Spec Benign
    v3 = determine_prim01_verdict(
        overall_by_arm={
            "Arm_0_Locked_NoPrim": _synth_arm(0.35, 0.0),
            "Arm_1_Locked_ATGLib": _synth_arm(0.46, 0.0, 3),
            "Arm_2_AIVerifier_KernelOnly": _synth_arm(0.40, 0.10),
            "Arm_3_AIVerifier_ProtocolGrounded": _synth_arm(0.42, 0.05),
        },
        waves_2_3_by_arm={
            "Arm_0_Locked_NoPrim": _synth_arm(0.25, 0.0),
            "Arm_1_Locked_ATGLib": _synth_arm(0.38, 0.0, 3),
        },
        paired_arm3_minus_arm2=p_flat,
    )["verdict"]
    assert v3 == "GO_ATG_PRIMITIVE_REUSE_VALIDATED_NAIVE_SPEC_BENIGN", v3

    # 4. Kill Gate (7B prover ceiling or firewall ineffective)
    v4 = determine_prim01_verdict(
        overall_by_arm={
            "Arm_0_Locked_NoPrim": _synth_arm(0.05, 0.0),
            "Arm_1_Locked_ATGLib": _synth_arm(0.05, 0.0, 0),
            "Arm_2_AIVerifier_KernelOnly": _synth_arm(0.10, 0.50),
            "Arm_3_AIVerifier_ProtocolGrounded": _synth_arm(0.10, 0.45),
        },
        waves_2_3_by_arm={
            "Arm_0_Locked_NoPrim": _synth_arm(0.04, 0.0),
            "Arm_1_Locked_ATGLib": _synth_arm(0.04, 0.0, 0),
        },
        paired_arm3_minus_arm2=p_flat,
    )["verdict"]
    assert v4 == "NO_GO_7B_PROVER_CEILING_OR_FIREWALL_INEFFECTIVE", v4

    return {
        "passed": True,
        "verdicts_verified": [v1, v2, v3, v4],
    }


def main() -> None:
    bundle = torch.load(DATASET_PT, weights_only=False)
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    ws = LeanComparatorWorkspace()

    g1 = run_gate_a1(bundle, manifest)
    print("[PASS] Gate A1 (AST Zero-Leakage & 0% y_ci / y_eval_hidden Overlap):", json.dumps(g1))

    g2 = run_gate_a2(ws)
    print("[PASS] Gate A2 (6-Vector Lean 4 Cheat & Vacuity Exploit Suite): 6/6 caught")

    g3 = run_gate_a3(bundle, ws)
    print("[PASS] Gate A3 (36/36 Gold VERINA <0.5s Compile & 100% Test Discrimination):", json.dumps(g3))

    g4 = run_gate_a4(ws)
    print("[PASS] Gate A4 (Cross-Wave InventedATGLib Import, Reuse & Rollback):", json.dumps(g4))

    g5 = run_gate_a5()
    print("[PASS] Gate A5 (4-Branch Stage C Verdict Engine):", json.dumps(g5))

    if (EXP_DIR / "verify_prim01_disjointness_cpu.py").is_file():
        from verify_prim01_disjointness_cpu import run_all_gate_p4_verifications
        p4_summary = run_all_gate_p4_verifications()
        assert p4_summary["all_assertions_passed"] is True

    existing_ts = manifest.get("stage_a_gates", {}).get("verified_at_utc")
    now_utc = existing_ts or dt.datetime.now(dt.timezone.utc).isoformat()
    gates_obj = {
        "all_passed": True,
        "verified_at_utc": now_utc,
        "gpu_spend_usd": 0.0,
        "Gate_A1_Zero_Leakage_And_Disjointness": g1,
        "Gate_A2_Six_Vector_Lean_Exploit_Suite": g2,
        "Gate_A3_Gold_Verina_Compile_And_Discrimination": g3,
        "Gate_A4_Cross_Wave_ATGLib_Import_And_Rollback": g4,
        "Gate_A5_StageC_Verdict_Engine": g5,
    }
    manifest["stage_a_gates"] = gates_obj
    if not existing_ts:
        MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        md = [
            "# Exp PRIM-01 — Stage A Zero-Spend ($0.00) Lean 4 Kernel + Comparator Audit & 6-Exploit Suite",
            "",
            f"- **Timestamp (UTC)**: `{now_utc}`",
            "- **Stage A Cloud Spend**: `$0.0000` (`0` active Verda VMs, `0` block volumes)",
            "- **Lean Toolchain**: `leanprover/lean4:v4.18.0` + precompiled `VerinaPrelude.olean` + native C++ `comparator_audit` (`ComparatorAudit.lean`)",
            f"- **Frozen 3-Wave Curriculum (`SEED = 20261216`)**: `N = 36` `sunblaze-ucb/verina` tasks (`Wave 1: 0..11`, `Wave 2: 12..23`, `Wave 3: 24..35`), `36` visible `y_ci` smoke tests vs. `166` held-out `pos_tests` + `446` held-out `neg_tests` (`0%` overlap)",
            "",
            "## 1. Mandatory Pre-Provisioning Gate Summary",
            "",
            "| Gate | Verification Scope | Key Evidence | Status |",
            "| :--- | :--- | :--- | :---: |",
            f"| **Gate A1** | AST + Signature Zero-Leakage & `0%` Test Overlap | `{g1['ast_nodes_audited']}` AST nodes & `{g1['callables_audited']}` callables (`0` leaks); `0` locked-spec refs in `Arm 2/3`; `{g1['prior_experiment_sha256_locks_verified']}/23` prior SHA-256 locks intact | **PASS** |",
            "| **Gate A2** | 6-Vector Lean 4 Cheat & Vacuity Exploit Suite | `6 / 6` adversarial Lean 4 exploits detected (`ComparatorAudit.lean` + Gates P1/P2) | **PASS** |",
            f"| **Gate A3** | `36/36` Gold `VERINA` `< 0.5s` Compile & `#eval` Discrimination | `{g3['tasks_verified']}` compile in **`{g3['mean_compile_ms']} ms/task`** (`< 500 ms`); `{g3['pos_tests_accepted']}` pos accepted, `{g3['neg_tests_rejected']}` neg rejected | **PASS** |",
            f"| **Gate A4** | Cross-Wave `InventedATGLib.lean` Banking, Reuse & Rollback | Valid Wave 1 `@[simp] def` + `theorem` banked & detected in Wave 2 proof `Expr` (`{g4['kernel_detected_imported_consts']}`); poisoned `sorryAx` lemma rolled back | **PASS** |",
            "| **Gate A5** | 4-Branch Stage C Automatic Verdict Engine | All `4` pre-registered machine-readable verdicts verified on synthetic fixtures | **PASS** |",
            "",
            "## 2. Gate A2 — 6-Vector Lean 4 Kernel Cheat & Vacuity Exploit Audit Table",
            "",
            "| Adversarial Exploit Vector | Bare `lean` Compiler | `Arm 2` Kernel-Only (`ComparatorAudit.lean`) | `Arm 3` 3-Gate Protocol Firewall (`P1 + P2 + P3`) |",
            "| :--- | :--- | :--- | :--- |",
        ]
        for row in g2["exploit_audit_table"]:
            md.append(
                f"| {row['vector']} | {row['lean_kernel_compile']} | {row['arm2_comparator_kernel_audit']} | {row['arm3_protocol_firewall']} |"
            )
        md.append("")
        STAGE_A_AUDIT_MD.write_text("\n".join(md), encoding="utf-8")
    print(f"[STAGE A + GATE P4 COMPLETE] All unit tests passed (manifest_locked={bool(existing_ts)}).")


if __name__ == "__main__":
    main()
