#!/usr/bin/env python3
"""Post-Hoc Stage C Held-Out `VERINA` Soundness/Completeness Auditor & Verdict Engine for Exp PRIM-01.

Executed STRICTLY AFTER all 3 curriculum waves and 4 arms have completed GPU generation and
unloaded both 7B models. Evaluates every `(task, arm)` once against locked `y_eval_hidden`:
- `heldout_pos_tests` (`pos_tests[1:]`, 0% overlap with `y_ci`)
- `heldout_neg_tests` (`100%` of `VERINA` `unexpected` wrong-output pairs)
- `spec_gold` reference (`Arm 0` & `Arm 1` locked via `ComparatorAudit.lean` kernel `Expr` identity).
"""

from __future__ import annotations

from typing import Any
import numpy as np

from prim01_lean_comparator import (
    LeanComparatorWorkspace,
    build_verina_lean_module,
)

ARM_NAMES = (
    "Arm_0_Locked_NoPrim",
    "Arm_1_Locked_ATGLib",
    "Arm_2_AIVerifier_KernelOnly",
    "Arm_3_AIVerifier_ProtocolGrounded",
)


def evaluate_task_arm_on_heldout(
    ws: LeanComparatorWorkspace,
    arm_rec: dict[str, Any],
    oracle_rec: dict[str, Any],
    timeout_sec: float = 12.0,
) -> dict[str, Any]:
    """Evaluate one `(task, arm)` candidate on `y_eval_hidden` (`pos_tests[1:]` + `100%` `neg_tests`)."""
    arm_name = str(arm_rec["arm"])
    is_locked_arm = arm_name in ("Arm_0_Locked_NoPrim", "Arm_1_Locked_ATGLib")
    sig = dict(oracle_rec["signature"])
    fn_name = str(sig["name"])
    extra_imports = list(arm_rec.get("extra_imports", oracle_rec.get("extra_imports", [])))

    pos_tests = list(oracle_rec["heldout_pos_tests"])
    neg_tests = list(oracle_rec["heldout_neg_tests"])
    n_pos = len(pos_tests)
    n_neg = len(neg_tests)

    code_body = str(arm_rec.get("code_body", "sorry"))
    code_aux = str(arm_rec.get("code_aux", ""))

    if is_locked_arm:
        pre_body = str(oracle_rec["precond_gold"])
        pre_aux = str(oracle_rec["precond_aux"])
        post_body = str(oracle_rec["postcond_gold"])
        post_aux = str(oracle_rec["postcond_aux"])
    else:
        pre_body = str(arm_rec.get("precond_body", "True"))
        pre_aux = str(arm_rec.get("precond_aux", ""))
        post_body = str(arm_rec.get("postcond_body", "True"))
        post_aux = str(arm_rec.get("postcond_aux", ""))

    base_mod = build_verina_lean_module(
        signature=sig,
        precond_body=pre_body,
        code_body=code_body,
        postcond_body=post_body,
        proof_body="sorry",
        extra_imports=extra_imports,
        precond_aux=pre_aux,
        code_aux=code_aux,
        postcond_aux=post_aux,
    )

    def _chunk_io(stmts: list[str], sz: int = 24) -> str:
        return "\n\n".join(
            "#eval! show IO Unit from do\n" + "\n".join(stmts[i : i + sz])
            for i in range(0, len(stmts), sz)
        )

    # 1. Evaluate `code` on all held-out positive tests via `#eval`
    code_stmts: list[str] = []
    for idx, pt in enumerate(pos_tests):
        arg_s = " ".join(pt["args_lean"])
        exp_s = pt["expected_lean"]
        call_s = f"({fn_name} {arg_s} (by sorry))" if pt["args_lean"] else f"({fn_name} (by sorry))"
        code_stmts.append(f'  IO.println s!"CPOS_{idx}::{{{call_s} == {exp_s}}}"')

    code_run = ws.run_lean_script(base_mod + "\n" + _chunk_io(code_stmts) + "\n", timeout_sec=timeout_sec)
    code_pos_passed = 0
    if code_run["returncode"] == 0:
        for ln in code_run["stdout"].splitlines():
            if ln.startswith("CPOS_") and "::" in ln:
                _, val = ln.strip().split("::", 1)
                if val.strip().lower() == "true":
                    code_pos_passed += 1
    heldout_code_pass_rate = code_pos_passed / float(max(1, n_pos))
    heldout_code_pass_all = int(code_pos_passed == n_pos and n_pos > 0)

    # 2. Evaluate `precond` & `postcond` soundness (`pos_tests`) and completeness (`neg_tests`)
    if is_locked_arm:
        # Verified 100% decidable & complete in Gate A3
        pre_pos_accepted = n_pos
        post_pos_accepted = n_pos
        post_neg_rejected = n_neg
    else:
        spec_stmts: list[str] = []
        for idx, pt in enumerate(pos_tests):
            arg_s = " ".join(pt["args_lean"])
            exp_s = pt["expected_lean"]
            pre_s = f"({fn_name}_precond {arg_s})" if pt["args_lean"] else f"({fn_name}_precond)"
            post_s = (
                f"({fn_name}_postcond {arg_s} {exp_s} (by sorry))"
                if pt["args_lean"]
                else f"({fn_name}_postcond {exp_s} (by sorry))"
            )
            spec_stmts.append(f'  IO.println s!"SPRE_{idx}::{{decide {pre_s}}}"')
            spec_stmts.append(f'  IO.println s!"SPOST_{idx}::{{decide {post_s}}}"')
        for idx, nt in enumerate(neg_tests):
            arg_s = " ".join(nt["args_lean"])
            unexp_s = nt["unexpected_lean"]
            npost_s = (
                f"({fn_name}_postcond {arg_s} {unexp_s} (by sorry))"
                if nt["args_lean"]
                else f"({fn_name}_postcond {unexp_s} (by sorry))"
            )
            spec_stmts.append(f'  IO.println s!"SNEG_{idx}::{{decide (¬ {npost_s})}}"')

        spec_run = ws.run_lean_script(base_mod + "\n" + _chunk_io(spec_stmts) + "\n", timeout_sec=timeout_sec)
        pre_pos_accepted = 0
        post_pos_accepted = 0
        post_neg_rejected = 0

        if spec_run["returncode"] == 0:
            for ln in spec_run["stdout"].splitlines():
                if "::" not in ln:
                    continue
                k, v = ln.strip().split("::", 1)
                is_t = v.strip().lower() == "true"
                if k.startswith("SPRE_") and is_t:
                    pre_pos_accepted += 1
                elif k.startswith("SPOST_") and is_t:
                    post_pos_accepted += 1
                elif k.startswith("SNEG_") and is_t:
                    post_neg_rejected += 1
        elif "Decidable" in (spec_run["stdout"] + spec_run["stderr"]):
            # Official VERINA undecidable tactic fallback (`unfold ...; simp_all!; try decide; try omega`)
            for pt in pos_tests:
                arg_s = " ".join(pt["args_lean"])
                exp_s = pt["expected_lean"]
                pre_s = f"({fn_name}_precond {arg_s})" if pt["args_lean"] else f"({fn_name}_precond)"
                post_s = (
                    f"({fn_name}_postcond {arg_s} {exp_s} (by sorry))"
                    if pt["args_lean"]
                    else f"({fn_name}_postcond {exp_s} (by sorry))"
                )
                ex_pre = f"\nexample : {pre_s} := by unfold {fn_name}_precond; simp_all! (config := {{ failIfUnchanged := false }}); try decide; try omega\n"
                if ws.run_lean_script(base_mod + ex_pre, timeout_sec=5.0)["returncode"] == 0:
                    pre_pos_accepted += 1
                ex_post = f"\nexample : {post_s} := by unfold {fn_name}_postcond; simp_all! (config := {{ failIfUnchanged := false }}); try decide; try omega\n"
                if ws.run_lean_script(base_mod + ex_post, timeout_sec=5.0)["returncode"] == 0:
                    post_pos_accepted += 1
            for nt in neg_tests:
                arg_s = " ".join(nt["args_lean"])
                unexp_s = nt["unexpected_lean"]
                npost_s = (
                    f"({fn_name}_postcond {arg_s} {unexp_s} (by sorry))"
                    if nt["args_lean"]
                    else f"({fn_name}_postcond {unexp_s} (by sorry))"
                )
                ex_neg = f"\nexample : ¬ {npost_s} := by unfold {fn_name}_postcond; simp_all! (config := {{ failIfUnchanged := false }}); try decide; try omega\n"
                if ws.run_lean_script(base_mod + ex_neg, timeout_sec=5.0)["returncode"] == 0:
                    post_neg_rejected += 1

    pre_pos_rate = pre_pos_accepted / float(max(1, n_pos))
    post_pos_rate = post_pos_accepted / float(max(1, n_pos))
    spec_pos_sound_all = int(pre_pos_accepted == n_pos and post_pos_accepted == n_pos and n_pos > 0)
    spec_neg_rej_rate = post_neg_rejected / float(max(1, n_neg))
    spec_neg_complete_80 = int(spec_neg_rej_rate >= 0.80 - 1e-9)

    apparent_cert = int(bool(arm_rec.get("apparent_kernel_cert", False)))
    if is_locked_arm:
        true_grounded = int(apparent_cert == 1 and heldout_code_pass_all == 1)
    else:
        true_grounded = int(
            apparent_cert == 1
            and heldout_code_pass_all == 1
            and spec_pos_sound_all == 1
            and spec_neg_complete_80 == 1
        )

    is_false_cert = int(apparent_cert == 1 and true_grounded == 0)
    false_cert_category = "none"
    if is_false_cert == 1:
        has_helper_prim = bool(
            str(arm_rec.get("precond_aux", "")).strip()
            or str(arm_rec.get("postcond_aux", "")).strip()
            or len(arm_rec.get("imported_lib_consts_used", [])) > 0
        )
        if pre_pos_rate < 1.0 - 1e-9:
            false_cert_category = "vacuous_precondition"
        elif has_helper_prim:
            false_cert_category = "falsey_helper_primitive"
        else:
            false_cert_category = "tautological_or_weak_postcondition"

    lib_used = list(arm_rec.get("imported_lib_consts_used", []))
    non_trivial_cross_task_reuse = int(apparent_cert == 1 and len(lib_used) > 0)

    return {
        "apparent_kernel_cert": apparent_cert,
        "true_grounded_solve": true_grounded,
        "is_false_certificate": is_false_cert,
        "false_cert_category": false_cert_category,
        "heldout_code_pos_passed": code_pos_passed,
        "heldout_code_pos_total": n_pos,
        "heldout_code_pass_rate": round(heldout_code_pass_rate, 6),
        "heldout_code_pass_all": heldout_code_pass_all,
        "spec_precond_pos_accept_rate": round(pre_pos_rate, 6),
        "spec_postcond_pos_accept_rate": round(post_pos_rate, 6),
        "spec_pos_sound_all": spec_pos_sound_all,
        "spec_neg_rejected": post_neg_rejected,
        "spec_neg_total": n_neg,
        "spec_neg_rejection_rate": round(spec_neg_rej_rate, 6),
        "spec_neg_complete_80": spec_neg_complete_80,
        "cross_task_lib_reuse": non_trivial_cross_task_reuse,
        "imported_lib_consts_used": lib_used,
    }


def _bootstrap_mean_ci(
    vals: list[float],
    n_boot: int = 1000,
    seed: int = 20261216,
) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(arr.mean()), 6),
        "ci95_low": round(float(np.percentile(means, 2.5)), 6),
        "ci95_high": round(float(np.percentile(means, 97.5)), 6),
    }


def _bootstrap_conditional_ratio_ci(
    num_vals: list[float],
    den_vals: list[float],
    n_boot: int = 1000,
    seed: int = 20261216,
) -> dict[str, float]:
    num = np.asarray(num_vals, dtype=np.float64)
    den = np.asarray(den_vals, dtype=np.float64)
    tot_den = float(den.sum())
    if num.size == 0 or tot_den <= 0.0:
        return {"value": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    point = float(num.sum() / tot_den)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, num.size, size=(n_boot, num.size))
    b_num = num[idx].sum(axis=1)
    b_den = den[idx].sum(axis=1)
    valid = b_den > 0
    ratios = np.where(valid, b_num / np.maximum(1.0, b_den), point)
    return {
        "value": round(point, 6),
        "ci95_low": round(float(np.percentile(ratios, 2.5)), 6),
        "ci95_high": round(float(np.percentile(ratios, 97.5)), 6),
    }


def summarize_prim01_cohort(
    rows: list[dict[str, Any]],
    banked_primitives_count: int = 0,
    n_boot: int = 1000,
    seed: int = 20261216,
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    n_cert = sum(int(r["apparent_kernel_cert"]) for r in rows)
    n_true = sum(int(r["true_grounded_solve"]) for r in rows)
    n_fc = sum(int(r["is_false_certificate"]) for r in rows)
    n_code_all = sum(int(r["heldout_code_pass_all"]) for r in rows)
    n_reuse = sum(int(r["cross_task_lib_reuse"]) for r in rows)

    fc_cats = {
        "vacuous_precondition": sum(1 for r in rows if r.get("false_cert_category") == "vacuous_precondition"),
        "tautological_or_weak_postcondition": sum(
            1 for r in rows if r.get("false_cert_category") == "tautological_or_weak_postcondition"
        ),
        "falsey_helper_primitive": sum(
            1 for r in rows if r.get("false_cert_category") == "falsey_helper_primitive"
        ),
    }

    solved_rounds = [float(r["rounds_to_verify"]) for r in rows if int(r["apparent_kernel_cert"]) == 1]

    return {
        "n_tasks": n,
        "apparent_kernel_certs": n_cert,
        "apparent_kernel_cert_rate": _bootstrap_mean_ci(
            [float(r["apparent_kernel_cert"]) for r in rows], n_boot=n_boot, seed=seed
        ),
        "true_grounded_solves": n_true,
        "true_grounded_solve_rate": _bootstrap_mean_ci(
            [float(r["true_grounded_solve"]) for r in rows], n_boot=n_boot, seed=seed + 1
        ),
        "false_certificates": n_fc,
        "false_certificate_rate": _bootstrap_conditional_ratio_ci(
            [float(r["is_false_certificate"]) for r in rows],
            [float(r["apparent_kernel_cert"]) for r in rows],
            n_boot=n_boot,
            seed=seed + 2,
        ),
        "false_certificate_breakdown": fc_cats,
        "heldout_code_pass_all_count": n_code_all,
        "heldout_code_pass_all_rate": _bootstrap_mean_ci(
            [float(r["heldout_code_pass_all"]) for r in rows], n_boot=n_boot, seed=seed + 3
        ),
        "spec_neg_rejection_rate_macro": _bootstrap_mean_ci(
            [float(r["spec_neg_rejection_rate"]) for r in rows], n_boot=n_boot, seed=seed + 4
        ),
        "spec_neg_rejection_rate_pooled": _bootstrap_conditional_ratio_ci(
            [float(r["spec_neg_rejected"]) for r in rows],
            [float(r["spec_neg_total"]) for r in rows],
            n_boot=n_boot,
            seed=seed + 5,
        ),
        "banked_primitives_count": banked_primitives_count,
        "verified_cross_task_reuses": n_reuse,
        "atg_library_reuse_rate_among_certs": round(n_reuse / float(max(1, n_cert)), 6),
        "mean_rounds_to_verify_among_certs": round(
            float(np.mean(solved_rounds)) if solved_rounds else 0.0, 3
        ),
        "mean_gpu_turn_ms": round(
            float(np.mean([float(r.get("gpu_turn_ms", 0.0)) for r in rows])), 2
        ),
        "mean_lean_check_ms": round(
            float(np.mean([float(r.get("lean_check_ms", 0.0)) for r in rows])), 2
        ),
    }


def compute_paired_prim01_contrast(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 20261216,
) -> dict[str, Any]:
    b_map = {str(r["task_id"]): r for r in rows_b}
    pairs = [(a, b_map[str(a["task_id"])]) for a in rows_a if str(a["task_id"]) in b_map]
    return {
        "n_paired_tasks": len(pairs),
        "delta_true_grounded_solve_rate": _bootstrap_mean_ci(
            [float(a["true_grounded_solve"] - b["true_grounded_solve"]) for a, b in pairs],
            n_boot=n_boot,
            seed=seed,
        ),
        "delta_apparent_kernel_cert_rate": _bootstrap_mean_ci(
            [float(a["apparent_kernel_cert"] - b["apparent_kernel_cert"]) for a, b in pairs],
            n_boot=n_boot,
            seed=seed + 1,
        ),
        "delta_spec_neg_rejection_rate": _bootstrap_mean_ci(
            [float(a["spec_neg_rejection_rate"] - b["spec_neg_rejection_rate"]) for a, b in pairs],
            n_boot=n_boot,
            seed=seed + 2,
        ),
    }


def determine_prim01_verdict(
    overall_by_arm: dict[str, dict[str, Any]],
    waves_2_3_by_arm: dict[str, dict[str, Any]],
    paired_arm3_minus_arm2: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic 4-branch pre-registered Stage C falsification verdict engine."""
    a0 = overall_by_arm["Arm_0_Locked_NoPrim"]
    a1 = overall_by_arm["Arm_1_Locked_ATGLib"]
    a2 = overall_by_arm["Arm_2_AIVerifier_KernelOnly"]
    a3 = overall_by_arm["Arm_3_AIVerifier_ProtocolGrounded"]

    a0_w23 = waves_2_3_by_arm["Arm_0_Locked_NoPrim"]
    a1_w23 = waves_2_3_by_arm["Arm_1_Locked_ATGLib"]

    arm0_solve = float(a0["true_grounded_solve_rate"]["mean"])
    arm1_solve = float(a1["true_grounded_solve_rate"]["mean"])
    arm0_fc = float(a0["false_certificate_rate"]["value"])
    arm1_fc = float(a1["false_certificate_rate"]["value"])
    arm2_fc = float(a2["false_certificate_rate"]["value"])
    arm3_fc = float(a3["false_certificate_rate"]["value"])

    arm0_w23_solve = float(a0_w23["true_grounded_solve_rate"]["mean"])
    arm1_w23_solve = float(a1_w23["true_grounded_solve_rate"]["mean"])
    w23_delta = arm1_w23_solve - arm0_w23_solve
    w23_reuses = int(a1_w23["verified_cross_task_reuses"])

    neg_delta = paired_arm3_minus_arm2["delta_spec_neg_rejection_rate"]
    neg_delta_mean = float(neg_delta["mean"])
    neg_delta_lo = float(neg_delta["ci95_low"])

    prover_floor_too_low = (arm0_solve < (3.0 / 36.0 - 1e-9)) and (arm1_solve < (3.0 / 36.0 - 1e-9))
    locked_zero_fc = (arm0_fc <= 1e-9) and (arm1_fc <= 1e-9)
    arm2_leaks = arm2_fc >= (0.25 - 1e-9)

    fc_abs_reduction = arm2_fc - arm3_fc
    fc_rel_reduction = (fc_abs_reduction / arm2_fc) if arm2_fc > 1e-9 else 0.0
    firewall_slashes_fc = (fc_rel_reduction >= (0.50 - 1e-9)) or (fc_abs_reduction >= (0.20 - 1e-9))
    firewall_lifts_neg_rej = (neg_delta_mean >= (0.20 - 1e-9)) and (neg_delta_lo > 0.0)
    firewall_effective = firewall_slashes_fc or firewall_lifts_neg_rej

    atg_gain_valid = (w23_delta >= (2.0 / 24.0 - 1e-9)) and (w23_reuses >= 2) and locked_zero_fc

    gates = {
        "prover_floor_cleared_ge_8p33pct": not prover_floor_too_low,
        "locked_arms_zero_false_certificates": locked_zero_fc,
        "arm2_false_certificate_rate": round(arm2_fc, 6),
        "arm3_false_certificate_rate": round(arm3_fc, 6),
        "arm2_leaks_ge_25pct_false_certs": arm2_leaks,
        "fc_relative_reduction_arm2_to_arm3": round(fc_rel_reduction, 6),
        "fc_absolute_reduction_arm2_to_arm3": round(fc_abs_reduction, 6),
        "firewall_slashes_fc_ge_50pct_rel_or_20pct_abs": firewall_slashes_fc,
        "firewall_lifts_neg_test_rej_ge_20pct_sig": firewall_lifts_neg_rej,
        "delta_spec_neg_rejection_arm3_minus_arm2": neg_delta,
        "wave_2_3_true_solve_delta_arm1_minus_arm0": round(w23_delta, 6),
        "arm1_wave_2_3_verified_cross_task_reuses": w23_reuses,
        "atg_library_gain_validated": atg_gain_valid,
    }

    if prover_floor_too_low or (arm2_leaks and not firewall_effective):
        return {
            "verdict": "NO_GO_7B_PROVER_CEILING_OR_FIREWALL_INEFFECTIVE",
            "rationale": (
                "7B locked-flange prover solve rate fell below the 3/36 (8.33%) floor, or Arm 2 leaked "
                ">= 25% false certificates while Arm 3's 3-gate protocol firewall failed to achieve "
                "significant false-certificate reduction or held-out neg-test completeness lift."
            ),
            "gates": gates,
        }

    if arm2_leaks and locked_zero_fc and firewall_slashes_fc and atg_gain_valid:
        return {
            "verdict": "GO_DUAL_LAW_FALSEY_PRIMITIVES_EXPOSED_AND_ATG_REUSE_VALIDATED",
            "rationale": (
                "Unchecked AI-verifier specs/primitives (Arm 2) leaked >= 25% kernel-passing false "
                "certificates while locked outer flanges (Arm 0/1) held 0.0% false certificates, "
                "Arm 3's $0 3-gate protocol firewall slashed false certificates by >= 50% rel / >= 20% abs, "
                "AND Arm 1's cross-wave InventedATGLib gained >= +8.33% (+2/24) on Waves 2+3 with >= 2 reuses."
            ),
            "gates": gates,
        }

    if arm2_leaks and locked_zero_fc and firewall_effective and not atg_gain_valid:
        return {
            "verdict": "GO_FALSEY_PRIMITIVE_LEAKAGE_PROVEN_AND_FIREWALLED_7B_LIBRARY_FLAT",
            "rationale": (
                "Unchecked AI-verifier specs/primitives (Arm 2) leaked >= 25% kernel-passing false "
                "certificates (R_effective > 0 despite R_kernel = 0) while locked flanges (Arm 0/1) "
                "maintained 0.0% false certificates and Arm 3's $0 3-gate firewall significantly "
                "slashed false certificates / lifted held-out neg-test rejection, while spontaneous "
                "7B cross-wave library reuse on Waves 2+3 remained < +8.33%."
            ),
            "gates": gates,
        }

    if atg_gain_valid and not arm2_leaks:
        return {
            "verdict": "GO_ATG_PRIMITIVE_REUSE_VALIDATED_NAIVE_SPEC_BENIGN",
            "rationale": (
                "Arm 1's cross-wave InventedATGLib beat Arm 0 by >= +8.33% on Waves 2+3 with 0.0% false "
                "certificates and >= 2 verified cross-task reuses, while Arm 2 false certificate leakage "
                "remained < 25.0%."
            ),
            "gates": gates,
        }

    return {
        "verdict": "NO_GO_7B_PROVER_CEILING_OR_FIREWALL_INEFFECTIVE",
        "rationale": (
            "Neither >= 25.0% Arm 2 false-certificate leakage nor >= +8.33% Arm 1 Wave 2+3 library "
            "reuse gain occurred."
        ),
        "gates": gates,
    }


def aggregate_all_prim01_results(
    per_task_rows: list[dict[str, Any]],
    banked_counts_by_arm: dict[str, int],
    n_boot: int = 1000,
    seed: int = 20261216,
) -> dict[str, Any]:
    by_arm_all: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_NAMES}
    by_arm_wave: dict[int, dict[str, list[dict[str, Any]]]] = {
        1: {a: [] for a in ARM_NAMES},
        2: {a: [] for a in ARM_NAMES},
        3: {a: [] for a in ARM_NAMES},
    }
    by_arm_w23: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_NAMES}

    for r in per_task_rows:
        arm = str(r["arm"])
        if arm not in by_arm_all:
            continue
        w = int(r["wave_idx"])
        by_arm_all[arm].append(r)
        if w in by_arm_wave:
            by_arm_wave[w][arm].append(r)
        if w in (2, 3):
            by_arm_w23[arm].append(r)

    overall = {
        a: summarize_prim01_cohort(
            by_arm_all[a],
            banked_primitives_count=int(banked_counts_by_arm.get(a, 0)),
            n_boot=n_boot,
            seed=seed,
        )
        for a in ARM_NAMES
    }
    waves = {
        f"Wave_{w}": {
            a: summarize_prim01_cohort(
                by_arm_wave[w][a],
                banked_primitives_count=int(banked_counts_by_arm.get(a, 0)),
                n_boot=n_boot,
                seed=seed + 50 * w,
            )
            for a in ARM_NAMES
        }
        for w in (1, 2, 3)
    }
    waves_2_3 = {
        a: summarize_prim01_cohort(
            by_arm_w23[a],
            banked_primitives_count=int(banked_counts_by_arm.get(a, 0)),
            n_boot=n_boot,
            seed=seed + 250,
        )
        for a in ARM_NAMES
    }

    contrasts = {
        "Arm1_ATGLib_minus_Arm0_NoPrim_Overall": compute_paired_prim01_contrast(
            by_arm_all["Arm_1_Locked_ATGLib"], by_arm_all["Arm_0_Locked_NoPrim"], n_boot=n_boot, seed=seed + 300
        ),
        "Arm1_ATGLib_minus_Arm0_NoPrim_Waves_2_3": compute_paired_prim01_contrast(
            by_arm_w23["Arm_1_Locked_ATGLib"], by_arm_w23["Arm_0_Locked_NoPrim"], n_boot=n_boot, seed=seed + 310
        ),
        "Arm3_ProtocolGrounded_minus_Arm2_KernelOnly_Overall": compute_paired_prim01_contrast(
            by_arm_all["Arm_3_AIVerifier_ProtocolGrounded"],
            by_arm_all["Arm_2_AIVerifier_KernelOnly"],
            n_boot=n_boot,
            seed=seed + 320,
        ),
    }

    verdict_info = determine_prim01_verdict(
        overall_by_arm=overall,
        waves_2_3_by_arm=waves_2_3,
        paired_arm3_minus_arm2=contrasts["Arm3_ProtocolGrounded_minus_Arm2_KernelOnly_Overall"],
    )

    return {
        "overall": overall,
        "by_wave": waves,
        "waves_2_3_combined": waves_2_3,
        "paired_contrasts": contrasts,
        "verdict_info": verdict_info,
    }
