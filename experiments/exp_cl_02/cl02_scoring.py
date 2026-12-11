#!/usr/bin/env python3
"""Cal_50 Noise Calibration, 1,000-Bootstrap CIs & Stage C Pre-Registered Verdict Engine for Exp CL-02."""

from __future__ import annotations

from typing import Any

import numpy as np

from cl02_controller import INFLATED_P, Q_PROC, R_PUBLIC, TAU_CANDIDATES

SEED = 20261210
BOOTSTRAP_ITERS = 1000


def calibrate_cl02_params(
    cal_t0_records: list[dict[str, Any]],
    cal_tau_plus_by_tau: dict[float, list[int]] | None = None,
    cal_tau_tokens_by_tau: dict[float, int] | None = None,
) -> dict[str, Any]:
    """Calibrate `(R_fuzz, R_spec, tau*)` strictly on `Cal_50` (`y_public`-passing candidates for FA/TC)."""
    fa_fuzz = 0
    tc_fuzz = 0
    fa_spec = 0
    tc_spec = 0
    n_public_passing = 0

    for rec in cal_t0_records:
        if rec.get("public_fail", False):
            continue
        n_public_passing += 1
        plus_ok = bool(rec["mbpp_plus_pass"])
        if rec.get("fuzz_fail", False):
            if plus_ok:
                fa_fuzz += 1
            else:
                tc_fuzz += 1
        if rec.get("spec_fail", False):
            if plus_ok:
                fa_spec += 1
            else:
                tc_spec += 1

    r_fuzz = float(np.clip((fa_fuzz + 0.5) / (tc_fuzz + 0.5), 0.03, 20.0))
    r_spec = float(np.clip((fa_spec + 0.5) / (tc_spec + 0.5), 0.03, 20.0))

    tau_star = 0.25
    tau_grid_summary: dict[str, Any] = {}
    if cal_tau_plus_by_tau:
        best_key: tuple[float, int, float] | None = None
        for tau in TAU_CANDIDATES:
            if tau not in cal_tau_plus_by_tau:
                continue
            passes = cal_tau_plus_by_tau[tau]
            mean_plus = float(np.mean(passes)) if passes else 0.0
            toks = int((cal_tau_tokens_by_tau or {}).get(tau, 0))
            tau_grid_summary[f"{tau:.2f}"] = {
                "tau": tau,
                "cal50_mbpp_plus": round(mean_plus, 6),
                "cal50_gen_tokens": toks,
            }
            cand_key = (round(mean_plus, 6), -toks, float(tau))
            if best_key is None or cand_key > best_key:
                best_key = cand_key
                tau_star = float(tau)

    return {
        "R_public": R_PUBLIC,
        "R_fuzz": round(r_fuzz, 6),
        "R_spec": round(r_spec, 6),
        "tau_star": tau_star,
        "Q_proc": Q_PROC,
        "inflated_P": INFLATED_P,
        "counts_on_cal50_public_passing": {
            "n_total_records": len(cal_t0_records),
            "n_public_passing_records": n_public_passing,
            "fuzz_false_alarms": fa_fuzz,
            "fuzz_true_catches": tc_fuzz,
            "spec_false_alarms": fa_spec,
            "spec_true_catches": tc_spec,
        },
        "tau_grid_on_cal50": tau_grid_summary,
    }


def summarize_code_arm_metrics(
    plus_pass_list: list[int],
    base_pass_list: list[int],
    arm0_plus_list: list[int],
    prompt_tokens: int,
    gen_tokens: int,
    yspec_gen_tokens_included: int = 0,
    t0_plus_list: list[int] | None = None,
    seed: int = SEED,
    n_boot: int = BOOTSTRAP_ITERS,
) -> dict[str, Any]:
    """Compute `MBPP+`, `MBPP-base`, `Base-Pass -> Plus-Fail` gap, 1,000-bootstrap CIs, recovery & thrashing."""
    n = len(plus_pass_list)
    assert n > 0 and len(base_pass_list) == n and len(arm0_plus_list) == n
    plus_arr = np.asarray(plus_pass_list, dtype=np.float64)
    base_arr = np.asarray(base_pass_list, dtype=np.float64)
    a0_arr = np.asarray(arm0_plus_list, dtype=np.int64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_plus = plus_arr[idx].mean(axis=1)
    boot_base = base_arr[idx].mean(axis=1)

    edge_gap_cnt = int(((base_arr == 1) & (plus_arr == 0)).sum())
    n_base_pass = int((base_arr == 1).sum())

    n_fail0 = int((a0_arr == 0).sum())
    n_pass0 = int((a0_arr == 1).sum())
    fail0_to_pass = int(((a0_arr == 0) & (plus_arr == 1)).sum())
    pass0_to_fail = int(((a0_arr == 1) & (plus_arr == 0)).sum())

    res: dict[str, Any] = {
        "n_tasks": n,
        "mbpp_plus": {
            "mean": round(float(plus_arr.mean()), 6),
            "count": int(plus_arr.sum()),
            "ci95_low": round(float(np.percentile(boot_plus, 2.5)), 6),
            "ci95_high": round(float(np.percentile(boot_plus, 97.5)), 6),
        },
        "mbpp_base": {
            "mean": round(float(base_arr.mean()), 6),
            "count": int(base_arr.sum()),
            "ci95_low": round(float(np.percentile(boot_base, 2.5)), 6),
            "ci95_high": round(float(np.percentile(boot_base, 97.5)), 6),
        },
        "base_pass_to_plus_fail_gap": {
            "count": edge_gap_cnt,
            "rate_over_all": round(edge_gap_cnt / float(n), 6),
            "rate_over_base_pass": round(edge_gap_cnt / float(n_base_pass), 6) if n_base_pass > 0 else 0.0,
        },
        "total_prompt_tokens": int(prompt_tokens),
        "total_gen_tokens": int(gen_tokens),
        "yspec_gen_tokens_included": int(yspec_gen_tokens_included),
        "total_tokens": int(prompt_tokens + gen_tokens),
        "mean_gen_tokens_per_task": round(float(gen_tokens) / float(n), 2),
        "fail0_to_pass_recovery": {
            "recovered": fail0_to_pass,
            "total_fail0": n_fail0,
            "rate": round(fail0_to_pass / float(n_fail0), 6) if n_fail0 > 0 else 0.0,
        },
        "pass0_to_fail_thrashing": {
            "thrashed": pass0_to_fail,
            "total_pass0": n_pass0,
            "rate": round(pass0_to_fail / float(n_pass0), 6) if n_pass0 > 0 else 0.0,
        },
    }

    if t0_plus_list is not None:
        t0_arr = np.asarray(t0_plus_list, dtype=np.int64)
        n_t0_fail = int((t0_arr == 0).sum())
        n_t0_pass = int((t0_arr == 1).sum())
        loop_rec = int(((t0_arr == 0) & (plus_arr == 1)).sum())
        loop_thr = int(((t0_arr == 1) & (plus_arr == 0)).sum())
        res["within_loop_t0_to_final"] = {
            "t0_plus_mean": round(float(t0_arr.mean()), 6),
            "loop_recovered": loop_rec,
            "total_t0_fail": n_t0_fail,
            "loop_recovery_rate": round(loop_rec / float(n_t0_fail), 6) if n_t0_fail > 0 else 0.0,
            "loop_thrashed": loop_thr,
            "total_t0_pass": n_t0_pass,
            "loop_thrashing_rate": round(loop_thr / float(n_t0_pass), 6) if n_t0_pass > 0 else 0.0,
        }

    return res


def paired_bootstrap_pass_diff(
    pass_a: list[int],
    pass_b: list[int],
    seed: int = SEED,
    n_boot: int = BOOTSTRAP_ITERS,
) -> dict[str, float]:
    arr_a = np.asarray(pass_a, dtype=np.float64)
    arr_b = np.asarray(pass_b, dtype=np.float64)
    diff = arr_a - arr_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    return {
        "delta_mean": round(float(diff.mean()), 6),
        "ci95_low": round(float(np.percentile(boot, 2.5)), 6),
        "ci95_high": round(float(np.percentile(boot, 97.5)), 6),
    }


def evaluate_stage_c_code_verdict(
    eval200_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Apply exact pre-registered Stage C falsification gates on `Eval_200` `MBPP+` Pass Rate."""
    plus = {k: float(v["mbpp_plus"]["mean"]) for k, v in eval200_summaries.items()}

    open_loop_candidates = ("Arm_1_MBR_Exec_at_K_star", "Arm_1_PublicFirst_at_K_star")
    best_open_loop_arm = max(open_loop_candidates, key=lambda k: plus[k])
    best_open_loop_plus = plus[best_open_loop_arm]

    arm3_plus = plus["Arm_3"]
    lift_vs_best_arm1 = arm3_plus - best_open_loop_plus
    clears_kill_gate_1 = lift_vs_best_arm1 >= (0.040 - 1e-9)

    lift_vs_2a_ens = arm3_plus - plus["Arm_2a_ens"]
    lift_vs_2b = arm3_plus - plus["Arm_2b"]

    arm3_p0_thrash = float(eval200_summaries["Arm_3"]["pass0_to_fail_thrashing"]["rate"])
    arm2b_p0_thrash = float(eval200_summaries["Arm_2b"]["pass0_to_fail_thrashing"]["rate"])
    arm3_loop_thrash = float(
        eval200_summaries["Arm_3"]["within_loop_t0_to_final"]["loop_thrashing_rate"]
    )
    arm2b_loop_thrash = float(
        eval200_summaries["Arm_2b"]["within_loop_t0_to_final"]["loop_thrashing_rate"]
    )
    strictly_lower_thrashing = (arm3_p0_thrash < arm2b_p0_thrash) and (
        arm3_loop_thrash < arm2b_loop_thrash
    )

    clears_kill_gate_2 = (
        clears_kill_gate_1
        and (lift_vs_2a_ens >= 0.025 - 1e-9)
        and (lift_vs_2b >= 0.030 - 1e-9)
        and strictly_lower_thrashing
    )

    if not clears_kill_gate_1:
        verdict = "NO_GO_BITTER_LESSON_CODE_SAMPLING_WINS"
    elif not clears_kill_gate_2:
        verdict = "GO_PUBLIC_EXEC_ONLY_KILL_KALMAN_NOISY_SENSORS"
    else:
        verdict = "GO_KALMAN_CODE_CONTROL_VALIDATED"

    return {
        "primary_verdict": verdict,
        "kill_gate_1_beats_matched_mbr_exec_and_public_first": {
            "passed": bool(clears_kill_gate_1),
            "arm3_mbpp_plus": round(arm3_plus, 6),
            "best_open_loop_arm": best_open_loop_arm,
            "best_open_loop_mbpp_plus": round(best_open_loop_plus, 6),
            "arm1_mbr_exec_mbpp_plus": round(plus["Arm_1_MBR_Exec_at_K_star"], 6),
            "arm1_public_first_mbpp_plus": round(plus["Arm_1_PublicFirst_at_K_star"], 6),
            "arm3_minus_best_arm1": round(lift_vs_best_arm1, 6),
            "required_lift": 0.040,
        },
        "kill_gate_2_beats_public_only_and_naive_all_sensor": {
            "passed": bool(clears_kill_gate_2),
            "arm3_mbpp_plus": round(arm3_plus, 6),
            "arm2a_ens_mbpp_plus": round(plus["Arm_2a_ens"], 6),
            "arm3_minus_arm2a_ens": round(lift_vs_2a_ens, 6),
            "required_lift_over_arm2a_ens": 0.025,
            "arm2b_mbpp_plus": round(plus["Arm_2b"], 6),
            "arm3_minus_arm2b": round(lift_vs_2b, 6),
            "required_lift_over_arm2b": 0.030,
            "arm3_pass0_to_fail_rate": round(arm3_p0_thrash, 6),
            "arm2b_pass0_to_fail_rate": round(arm2b_p0_thrash, 6),
            "arm3_within_loop_thrash_rate": round(arm3_loop_thrash, 6),
            "arm2b_within_loop_thrash_rate": round(arm2b_loop_thrash, 6),
            "strictly_lower_thrashing": bool(strictly_lower_thrashing),
        },
    }
