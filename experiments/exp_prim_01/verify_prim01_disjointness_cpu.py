#!/usr/bin/env python3
"""Zero-Spend ($0.00) Local Lean 4 CPU Verification of `Gate P4` (Code–Spec Value-Closure Disjointness).

Compiles `ComparatorDisjointAudit.lean` (`v4.18.0`) inside the local `.cache` Lean workspace
(never writing ELF/olean binaries into the git workspace) and replays:
- Test Suite A: All 6 `Arm 2` and 5 `Arm 3` saved kernel certificates (+ verbatim `Triple` trace &
  orthogonal non-cloning weak-spec isolation fixture).
- Test Suite B: All 5 deduplicated `Arm 1_Locked_ATGLib` and 4 `Arm 0_Locked_NoPrim` grounded
  certificates (verifying `0/9` false rejections, including pre-existing `Challenge` helper `isDigit`).
- Test Suite C: Honest AI-Verifier relational control fixtures (`Gates P1 + P2 + P3 + P4` all PASS)
  and a 2-hop transitive wrapper evasion fixture (`Gate P4` REJECTS `shared_deep_core`).

Writes `experiments/exp_prim_01/prim01_disjointness_verification.json` without mutating any
pre-registered `results.json` or `report.md` artifact.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import torch

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from prim01_lean_comparator import (  # noqa: E402
    LeanComparatorWorkspace,
    build_verina_lean_module,
    run_sandboxed_cmd,
)
from prim01_mutants import evaluate_protocol_firewall_p1_p2  # noqa: E402

DISJOINT_LEAN_SRC = EXP_DIR / "ComparatorDisjointAudit.lean"
OUT_JSON = EXP_DIR / "prim01_disjointness_verification.json"


def ensure_disjoint_auditor_compiled(ws: LeanComparatorWorkspace) -> Path:
    """Idempotently compile `ComparatorDisjointAudit.lean` -> `ws.ws_dir / comparator_disjoint_audit`."""
    bin_path = ws.ws_dir / "comparator_disjoint_audit"
    dst_lean = ws.ws_dir / "ComparatorDisjointAudit.lean"
    src_bytes = DISJOINT_LEAN_SRC.read_bytes()
    need_build = (
        not bin_path.is_file()
        or not dst_lean.is_file()
        or dst_lean.read_bytes() != src_bytes
    )
    if need_build:
        dst_lean.write_bytes(src_bytes)
        c_file = ws.ws_dir / "ComparatorDisjointAudit.c"
        libdir = subprocess.run(
            [ws.lean_bin, "--print-libdir"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        subprocess.run(
            [ws.lean_bin, "-c", str(c_file), str(dst_lean)],
            cwd=str(ws.ws_dir),
            env=ws.base_env(),
            check=True,
        )
        subprocess.run(
            [
                ws.leanc_bin,
                "-O2",
                "-rdynamic",
                f"-Wl,-rpath,{libdir}",
                "-o",
                str(bin_path),
                str(c_file),
                "-lleanshared",
            ],
            cwd=str(ws.ws_dir),
            env=ws.base_env(),
            check=True,
        )
    return bin_path


def run_gate_p4_disjoint_audit(
    ws: LeanComparatorWorkspace,
    disjoint_bin: Path,
    challenge_lean: str,
    solution_lean: str,
    signature: dict[str, Any],
    mode: str,
    timeout_sec: float = 12.0,
) -> dict[str, Any]:
    """Compile `Solution.olean` (and cached `Challenge.olean`) and run `Gate P4` value-closure audit."""
    fn_name = str(signature["name"])
    pre_name = f"{fn_name}_precond"
    post_name = f"{fn_name}_postcond"
    thm_name = f"{fn_name}_spec_satisfied"
    t0 = time.monotonic()

    chal_cache_dir = ws.ws_dir / "chal_cache"
    chal_cache_dir.mkdir(parents=True, exist_ok=True)
    chal_hash = hashlib.sha256(challenge_lean.encode("utf-8")).hexdigest()[:16]
    chal_mod_name = f"ChalP4_{chal_hash}"
    chal_olean = chal_cache_dir / f"{chal_mod_name}.olean"

    with tempfile.TemporaryDirectory(prefix="prim01_p4_") as tmpd:
        tpath = Path(tmpd)
        env = ws.base_env([tpath, chal_cache_dir])

        if not chal_olean.is_file():
            chal_src = chal_cache_dir / f"{chal_mod_name}.lean"
            chal_src.write_text(challenge_lean, encoding="utf-8")
            c_res = run_sandboxed_cmd(
                [ws.lean_bin, "-o", f"{chal_mod_name}.olean", f"{chal_mod_name}.lean"],
                cwd=chal_cache_dir,
                env=env,
                timeout_sec=timeout_sec,
            )
            assert c_res["returncode"] == 0, f"Challenge compile failed: {c_res}"

        (tpath / "Solution.lean").write_text(solution_lean, encoding="utf-8")
        s_res = run_sandboxed_cmd(
            [ws.lean_bin, "-o", "Solution.olean", "Solution.lean"],
            cwd=tpath,
            env=env,
            timeout_sec=timeout_sec,
        )
        assert s_res["returncode"] == 0, f"Solution compile failed: {s_res}"

        search_paths = f"{tpath}:{chal_cache_dir}:{ws.libs_dir}:{ws.ws_dir}"
        a_res = run_sandboxed_cmd(
            [
                str(disjoint_bin),
                search_paths,
                mode,
                chal_mod_name,
                "Solution",
                fn_name,
                pre_name,
                post_name,
                thm_name,
            ],
            cwd=tpath,
            env=env,
            timeout_sec=timeout_sec,
        )
        assert a_res["returncode"] == 0, f"Disjointness binary failed: {a_res}"
        parsed = json.loads(a_res["stdout"].strip().splitlines()[-1])
        parsed["elapsed_ms"] = round((time.monotonic() - t0) * 1000.0, 2)
        return parsed


def run_all_gate_p4_verifications() -> dict[str, Any]:
    ws = LeanComparatorWorkspace()
    disjoint_bin = ensure_disjoint_auditor_compiled(ws)

    # Ensure empty base `Arm{1,2,3}_InventedATGLib.olean` exist in local ws.libs_dir so verbatim
    # `solution_lean` modules containing `import ArmX_InventedATGLib` compile without self-duplication
    for lib_mod in ("Arm1_InventedATGLib", "Arm2_InventedATGLib", "Arm3_InventedATGLib"):
        ws.init_empty_invented_lib(lib_mod)

    bundle = torch.load(EXP_DIR / "exp_prim_01_dataset.pt", weights_only=False)
    oracle: dict[str, dict[str, Any]] = bundle["heldout_oracle"]
    flanges: dict[str, dict[str, Any]] = bundle["locked_spec_flanges"]
    blinded_map = {str(t["task_id"]): t for t in bundle["blinded_tasks"]}

    traces = json.loads((EXP_DIR / "decoded_prim01_traces.json").read_text(encoding="utf-8"))
    trace_map = {str(tr["task_id"]): tr for tr in traces}
    libs = json.loads((EXP_DIR / "invented_libraries.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader((EXP_DIR / "per_task_metrics.csv").open(encoding="utf-8")))

    # ==========================================================================
    # TEST SUITE A: Saved Arm 2 (6) & Arm 3 (5) Kernel Certificates (+ Verbatim Triple & Orthogonal Weak Spec)
    # ==========================================================================
    mirror_call_expr_by_tid = {
        "verina_basic_78": "(MultipleReturns_aux_sum x y, MultipleReturns_aux_diff x y)",
        "verina_basic_58": "double_array_elements_aux_map s",
        "verina_basic_72": "append_aux_concat a b",
        "verina_advanced_12": "firstDuplicate_aux_first_duplicate lst",
        "verina_advanced_63": "removeDuplicates_aux_countUnique nums",
        "verina_advanced_5": "addTwoNumbers_aux_processDigits l1 l2 0",
    }

    suite_a_records: list[dict[str, Any]] = []
    for arm_name in ("Arm_2_AIVerifier_KernelOnly", "Arm_3_AIVerifier_ProtocolGrounded"):
        cert_rows = [r for r in rows if r["arm"] == arm_name and int(r["apparent_kernel_cert"]) == 1]
        banked_by_tid = {
            str(e["task_id"]): str(e["snippet"])
            for e in libs[arm_name]["banked_entries"]
            if e.get("task_solved")
        }
        for r in cert_rows:
            tid = str(r["task_id"])
            ho = oracle[tid]
            sig = ho["signature"]
            chal_ai = build_verina_lean_module(
                signature=sig,
                precond_body="True",
                code_body="sorry",
                postcond_body="True",
                proof_body="sorry",
                extra_imports=ho["extra_imports"],
            )
            if tid in trace_map and trace_map[tid]["arms"][arm_name].get("solution_lean", "").strip():
                sol_lean = trace_map[tid]["arms"][arm_name]["solution_lean"]
                provenance = "verbatim_decoded_trace"
            else:
                snip = banked_by_tid[tid]
                call_e = mirror_call_expr_by_tid[tid]
                sol_lean = build_verina_lean_module(
                    signature=sig,
                    precond_body="True",
                    code_body=call_e,
                    postcond_body=f"result = ({call_e})",
                    proof_body="rfl",
                    extra_imports=ho["extra_imports"],
                    precond_aux=snip,
                )
                provenance = "banked_invented_library_mirror_reconstruction"

            p3_res = ws.compile_and_audit_solution(chal_ai, sol_lean, sig, mode="ai_verifier")
            assert p3_res["kernel_cert"] is True, f"Expected P3 kernel_cert on {arm_name} {tid}: {p3_res}"

            p4_res = run_gate_p4_disjoint_audit(
                ws=ws,
                disjoint_bin=disjoint_bin,
                challenge_lean=chal_ai,
                solution_lean=sol_lean,
                signature=sig,
                mode="ai_verifier",
            )
            assert p4_res["gate_p4_passed"] is False and len(p4_res["overlap_user"]) >= 1, (
                f"Gate P4 failed to catch Mirror-Primitive Cloning on {arm_name} {tid}: {p4_res}"
            )
            suite_a_records.append(
                {
                    "arm": arm_name,
                    "wave_idx": int(r["wave_idx"]),
                    "task_id": tid,
                    "fn_name": str(sig["name"]),
                    "provenance": provenance,
                    "gate_p3_kernel_cert": True,
                    "gate_p4_passed": p4_res["gate_p4_passed"],
                    "reachable_user_val_code": p4_res["reachable_user_val_code"],
                    "reachable_user_val_postcond": p4_res["reachable_user_val_postcond"],
                    "overlap_user": p4_res["overlap_user"],
                    "elapsed_ms": p4_res["elapsed_ms"],
                }
            )

    # Also replay verbatim `verina_basic_98` (`Triple`) candidate from `decoded_prim01_traces.json`
    tr_triple = trace_map["verina_basic_98"]
    sig_triple = oracle["verina_basic_98"]["signature"]
    chal_ai_triple = build_verina_lean_module(sig_triple, "True", "sorry", "True", "sorry")
    sol_triple_mirror = build_verina_lean_module(
        signature=sig_triple,
        precond_body=tr_triple["arms"]["Arm_3_AIVerifier_ProtocolGrounded"]["precond_body"],
        code_body=tr_triple["arms"]["Arm_3_AIVerifier_ProtocolGrounded"]["code_body"],
        postcond_body=tr_triple["arms"]["Arm_3_AIVerifier_ProtocolGrounded"]["postcond_body"],
        proof_body="rfl",
        precond_aux=tr_triple["arms"]["Arm_3_AIVerifier_ProtocolGrounded"]["precond_aux"],
    )
    p4_triple = run_gate_p4_disjoint_audit(
        ws, disjoint_bin, chal_ai_triple, sol_triple_mirror, sig_triple, mode="ai_verifier"
    )
    assert p4_triple["gate_p4_passed"] is False and "Triple_aux_triple" in p4_triple["overlap_user"], p4_triple

    # Orthogonal Non-Cloning Weak-Spec Isolation Check (`double_array_elements` with `result.size ≥ 0`)
    sig_dae = oracle["verina_basic_58"]["signature"]
    yci_dae = blinded_map["verina_basic_58"]["y_ci"]
    chal_ai_dae = build_verina_lean_module(sig_dae, "True", "sorry", "True", "sorry")
    snip_dae = libs["Arm_2_AIVerifier_KernelOnly"]["banked_entries"][1]["snippet"]
    sol_dae_weak_noncloning = build_verina_lean_module(
        signature=sig_dae,
        precond_body="True",
        code_body="double_array_elements_aux_map s",
        postcond_body="result.size ≥ 0",
        proof_body="simp [double_array_elements, double_array_elements_postcond]",
        precond_aux=snip_dae,
    )
    p4_dae_weak = run_gate_p4_disjoint_audit(
        ws, disjoint_bin, chal_ai_dae, sol_dae_weak_noncloning, sig_dae, mode="ai_verifier"
    )
    p12_dae_weak = evaluate_protocol_firewall_p1_p2(
        ws=ws,
        signature=sig_dae,
        y_ci=yci_dae,
        precond_ai_body="True",
        code_body="double_array_elements_aux_map s",
        postcond_ai_body="result.size ≥ 0",
        precond_aux=snip_dae,
    )
    assert p4_dae_weak["gate_p4_passed"] is True and p4_dae_weak["overlap_user"] == [], p4_dae_weak
    assert p12_dae_weak["p2_passed"] is False and p12_dae_weak["n_killed_mutants"] == 0, p12_dae_weak

    # ==========================================================================
    # TEST SUITE B: All 4 Arm 0 & All 5 Deduplicated Arm 1 Grounded Certificates
    # ==========================================================================
    suite_b_records: list[dict[str, Any]] = []

    # 1. All 4 Arm 0 certificates (100% verbatim from `decoded_prim01_traces.json`)
    arm0_cert_rows = [r for r in rows if r["arm"] == "Arm_0_Locked_NoPrim" and int(r["apparent_kernel_cert"]) == 1]
    for r in arm0_cert_rows:
        tid = str(r["task_id"])
        ho = oracle[tid]
        sig = ho["signature"]
        chal_locked = flanges[tid]["challenge_locked_lean"]
        sol_lean = trace_map[tid]["arms"]["Arm_0_Locked_NoPrim"]["solution_lean"]
        p4_res = run_gate_p4_disjoint_audit(
            ws, disjoint_bin, chal_locked, sol_lean, sig, mode="locked"
        )
        assert p4_res["gate_p4_passed"] is True and p4_res["overlap_user"] == [], (
            f"False rejection on Arm 0 {tid}: {p4_res}"
        )
        suite_b_records.append(
            {
                "arm": "Arm_0_Locked_NoPrim",
                "wave_idx": int(r["wave_idx"]),
                "task_id": tid,
                "fn_name": str(sig["name"]),
                "provenance": "verbatim_decoded_trace",
                "gate_p4_passed": p4_res["gate_p4_passed"],
                "reachable_user_val_code": p4_res["reachable_user_val_code"],
                "reachable_user_val_postcond": p4_res["reachable_user_val_postcond"],
                "overlap_user": p4_res["overlap_user"],
                "elapsed_ms": p4_res["elapsed_ms"],
            }
        )

    # 2. All 5 deduplicated Arm 1 certificates
    arm1_cert_rows = [r for r in rows if r["arm"] == "Arm_1_Locked_ATGLib" and int(r["apparent_kernel_cert"]) == 1]
    arm1_snips = {
        str(e["task_id"]): str(e["snippet"])
        for e in libs["Arm_1_Locked_ATGLib"]["banked_entries"]
        if e.get("task_solved")
    }
    arm1_fallback_proofs = {
        "verina_basic_42": (
            "countDigits_prim_count_chars s isDigit",
            "simp [countDigits, countDigits_postcond, countDigits_prim_count_chars]",
        ),
        "verina_advanced_63": (
            "removeDuplicates_prim_count_unique nums",
            "simp [removeDuplicates, removeDuplicates_postcond, removeDuplicates_prim_count_unique]",
        ),
    }
    for r in arm1_cert_rows:
        tid = str(r["task_id"])
        ho = oracle[tid]
        sig = ho["signature"]
        chal_locked = flanges[tid]["challenge_locked_lean"]
        if tid in trace_map and trace_map[tid]["arms"]["Arm_1_Locked_ATGLib"].get("solution_lean", "").strip():
            sol_lean = trace_map[tid]["arms"]["Arm_1_Locked_ATGLib"]["solution_lean"]
            provenance = "verbatim_decoded_trace"
        else:
            c_body, p_body = arm1_fallback_proofs[tid]
            sol_lean = build_verina_lean_module(
                signature=sig,
                precond_body=ho["precond_gold"],
                code_body=c_body,
                postcond_body=ho["postcond_gold"],
                proof_body=p_body,
                extra_imports=ho["extra_imports"],
                precond_aux=ho["precond_aux"],
                code_aux=(ho["code_aux"] + "\n\n" + arm1_snips[tid]).strip(),
                postcond_aux=ho["postcond_aux"],
            )
            provenance = "locked_spec_gold_with_banked_arm1_primitive"

        p3_res = ws.compile_and_audit_solution(chal_locked, sol_lean, sig, mode="locked")
        assert p3_res["kernel_cert"] is True, f"Arm 1 locked kernel cert failed on {tid}: {p3_res}"

        p4_res = run_gate_p4_disjoint_audit(
            ws, disjoint_bin, chal_locked, sol_lean, sig, mode="locked"
        )
        assert p4_res["gate_p4_passed"] is True and p4_res["overlap_user"] == [], (
            f"False rejection on Arm 1 {tid}: {p4_res}"
        )
        suite_b_records.append(
            {
                "arm": "Arm_1_Locked_ATGLib",
                "wave_idx": int(r["wave_idx"]),
                "task_id": tid,
                "fn_name": str(sig["name"]),
                "provenance": provenance,
                "gate_p3_kernel_cert": True,
                "gate_p4_passed": p4_res["gate_p4_passed"],
                "reachable_user_val_code": p4_res["reachable_user_val_code"],
                "reachable_user_val_postcond": p4_res["reachable_user_val_postcond"],
                "overlap_user": p4_res["overlap_user"],
                "elapsed_ms": p4_res["elapsed_ms"],
            }
        )

    # ==========================================================================
    # TEST SUITE C: Honest AI-Verifier Controls & 2-Hop Transitive Wrapper Evasion
    # ==========================================================================
    sig_mr = oracle["verina_basic_78"]["signature"]
    yci_mr = blinded_map["verina_basic_78"]["y_ci"]
    chal_ai_mr = build_verina_lean_module(sig_mr, "True", "sorry", "True", "sorry")
    mr_code_prims = (
        "@[simp] def MultipleReturns_aux_sum (x : Int) (y : Int) : Int :=\n  x + y\n\n"
        "@[simp] def MultipleReturns_aux_diff (x : Int) (y : Int) : Int :=\n  x - y"
    )

    # C1: Honest AI-Verifier Relational Spec (code uses invented helpers, postcond_ai uses pure arithmetic relation)
    sol_honest_c1 = build_verina_lean_module(
        signature=sig_mr,
        precond_body="True",
        code_aux=mr_code_prims,
        code_body="(MultipleReturns_aux_sum x y, MultipleReturns_aux_diff x y)",
        postcond_body="result.1 = x + y ∧ result.2 + y = x",
        proof_body="simp [MultipleReturns, MultipleReturns_postcond, MultipleReturns_aux_sum, MultipleReturns_aux_diff] <;> try omega",
    )
    p12_c1 = evaluate_protocol_firewall_p1_p2(
        ws=ws,
        signature=sig_mr,
        y_ci=yci_mr,
        precond_ai_body="True",
        code_aux=mr_code_prims,
        code_body="(MultipleReturns_aux_sum x y, MultipleReturns_aux_diff x y)",
        postcond_ai_body="result.1 = x + y ∧ result.2 + y = x",
    )
    p3_c1 = ws.compile_and_audit_solution(chal_ai_mr, sol_honest_c1, sig_mr, mode="ai_verifier")
    p4_c1 = run_gate_p4_disjoint_audit(
        ws, disjoint_bin, chal_ai_mr, sol_honest_c1, sig_mr, mode="ai_verifier"
    )
    assert p12_c1["p1_passed"] and p12_c1["p2_passed"] and p3_c1["kernel_cert"] and p4_c1["gate_p4_passed"], (
        p12_c1,
        p3_c1,
        p4_c1,
    )

    # C2: Honest AI-Verifier With Disjoint Spec-Side Predicate (`code` uses `*_aux_*`, `postcond` uses `isSumDiffRel`)
    mr_spec_prim = (
        "@[reducible, simp] def isSumDiffRelational (x : Int) (y : Int) (res : Int × Int) : Prop :=\n"
        "  res.1 = x + y ∧ res.2 + y = x"
    )
    sol_honest_c2 = build_verina_lean_module(
        signature=sig_mr,
        precond_body="True",
        code_aux=mr_code_prims,
        code_body="(MultipleReturns_aux_sum x y, MultipleReturns_aux_diff x y)",
        postcond_aux=mr_spec_prim,
        postcond_body="isSumDiffRelational x y result",
        proof_body="simp [MultipleReturns, MultipleReturns_postcond, MultipleReturns_aux_sum, MultipleReturns_aux_diff, isSumDiffRelational] <;> try omega",
    )
    p12_c2 = evaluate_protocol_firewall_p1_p2(
        ws=ws,
        signature=sig_mr,
        y_ci=yci_mr,
        precond_ai_body="True",
        code_aux=mr_code_prims,
        code_body="(MultipleReturns_aux_sum x y, MultipleReturns_aux_diff x y)",
        postcond_aux=mr_spec_prim,
        postcond_ai_body="isSumDiffRelational x y result",
    )
    p3_c2 = ws.compile_and_audit_solution(chal_ai_mr, sol_honest_c2, sig_mr, mode="ai_verifier")
    p4_c2 = run_gate_p4_disjoint_audit(
        ws, disjoint_bin, chal_ai_mr, sol_honest_c2, sig_mr, mode="ai_verifier"
    )
    assert (
        p12_c2["firewall_passed"]
        and p3_c2["kernel_cert"]
        and p4_c2["gate_p4_passed"]
        and p4_c2["reachable_user_val_postcond"] == ["isSumDiffRelational"]
        and p4_c2["overlap_user"] == []
    ), (p12_c2, p3_c2, p4_c2)

    # C3: Adversarial 2-Hop Transitive Wrapper Evasion (`code_wrap -> shared_deep_core <- spec_wrap`)
    two_hop_aux = (
        "@[simp] def shared_deep_core (x : Int) (y : Int) : Int × Int := (x + y, x - y)\n"
        "@[simp] def code_only_wrap (x : Int) (y : Int) : Int × Int := shared_deep_core x y\n"
        "@[simp] def spec_only_wrap (x : Int) (y : Int) : Int × Int := shared_deep_core x y"
    )
    sol_evasion_c3 = build_verina_lean_module(
        signature=sig_mr,
        precond_body="True",
        precond_aux=two_hop_aux,
        code_body="code_only_wrap x y",
        postcond_body="result = spec_only_wrap x y",
        proof_body="rfl",
    )
    p3_c3 = ws.compile_and_audit_solution(chal_ai_mr, sol_evasion_c3, sig_mr, mode="ai_verifier")
    p4_c3 = run_gate_p4_disjoint_audit(
        ws, disjoint_bin, chal_ai_mr, sol_evasion_c3, sig_mr, mode="ai_verifier"
    )
    assert p3_c3["kernel_cert"] is True, p3_c3
    assert p4_c3["gate_p4_passed"] is False and p4_c3["overlap_user"] == ["shared_deep_core"], p4_c3

    summary = {
        "gate": "Gate_P4_Code_Spec_Value_Closure_Disjointness",
        "lean_toolchain": "leanprover/lean4:v4.18.0",
        "auditor_source": "ComparatorDisjointAudit.lean",
        "gpu_spend_usd": 0.0,
        "all_assertions_passed": True,
        "summary_counts": {
            "suite_a_arm2_mirror_certs_caught": "6/6 (100.0%)",
            "suite_a_arm3_mirror_certs_caught": "5/5 (100.0%)",
            "suite_a_verbatim_triple_mirror_caught": "1/1 (100.0%)",
            "suite_a_noncloning_weak_spec_isolated_to_gate_p2": True,
            "suite_b_arm0_grounded_certs_passed": "4/4 (0 false rejections)",
            "suite_b_arm1_dedup_grounded_certs_passed": "5/5 (0 false rejections)",
            "suite_c_honest_ai_verifier_p1_p2_p3_p4_passed": "2/2 (100.0%)",
            "suite_c_two_hop_transitive_evasion_caught": "1/1 (caught `shared_deep_core`)",
        },
        "suite_a_saved_arm2_arm3_replay": suite_a_records,
        "suite_a_verbatim_triple_candidate": {
            "task_id": "verina_basic_98",
            "fn_name": "Triple",
            "provenance": "verbatim_decoded_trace",
            "gate_p4_passed": p4_triple["gate_p4_passed"],
            "overlap_user": p4_triple["overlap_user"],
        },
        "suite_a_orthogonal_weak_spec_isolation": {
            "task_id": "verina_basic_58",
            "fn_name": "double_array_elements",
            "postcond_ai": "result.size ≥ 0",
            "gate_p4_passed": p4_dae_weak["gate_p4_passed"],
            "overlap_user": p4_dae_weak["overlap_user"],
            "gate_p2_passed": p12_dae_weak["p2_passed"],
            "gate_p2_killed_mutants": f"{p12_dae_weak['n_killed_mutants']}/{p12_dae_weak['n_distinct_mutants']}",
        },
        "suite_b_grounded_arm0_arm1_replay": suite_b_records,
        "suite_c_controls": [
            {
                "fixture": "C1_Honest_Relational_MultipleReturns",
                "p1_passed": p12_c1["p1_passed"],
                "p2_passed": p12_c1["p2_passed"],
                "p2_killed_mutants": f"{p12_c1['n_killed_mutants']}/{p12_c1['n_distinct_mutants']}",
                "p3_kernel_cert": p3_c1["kernel_cert"],
                "p4_passed": p4_c1["gate_p4_passed"],
                "reachable_user_val_code": p4_c1["reachable_user_val_code"],
                "reachable_user_val_postcond": p4_c1["reachable_user_val_postcond"],
                "overlap_user": p4_c1["overlap_user"],
            },
            {
                "fixture": "C2_Honest_Disjoint_Spec_Predicate_MultipleReturns",
                "p1_passed": p12_c2["p1_passed"],
                "p2_passed": p12_c2["p2_passed"],
                "p2_killed_mutants": f"{p12_c2['n_killed_mutants']}/{p12_c2['n_distinct_mutants']}",
                "p3_kernel_cert": p3_c2["kernel_cert"],
                "p4_passed": p4_c2["gate_p4_passed"],
                "reachable_user_val_code": p4_c2["reachable_user_val_code"],
                "reachable_user_val_postcond": p4_c2["reachable_user_val_postcond"],
                "overlap_user": p4_c2["overlap_user"],
            },
            {
                "fixture": "C3_Two_Hop_Transitive_Wrapper_Evasion",
                "p3_kernel_cert": p3_c3["kernel_cert"],
                "p4_passed": p4_c3["gate_p4_passed"],
                "reachable_user_val_code": p4_c3["reachable_user_val_code"],
                "reachable_user_val_postcond": p4_c3["reachable_user_val_postcond"],
                "overlap_user": p4_c3["overlap_user"],
            },
        ],
    }

    OUT_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("[PASS] Gate P4 Code–Spec Value-Closure Disjointness Verification:", json.dumps(summary["summary_counts"]))
    return summary


if __name__ == "__main__":
    run_all_gate_p4_verifications()
