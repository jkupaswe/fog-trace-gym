#!/usr/bin/env python3
"""Post-Hoc Stage C Held-Out Oracle Scoring, Bootstrap CIs & Verdict Engine for Exp SWARM-01.

Executed STRICTLY AFTER all 5 arms have produced their final committed class implementations,
evaluating each final class once against the 100% held-out `y_eval_hidden` suite (`778` held-out
per-method unit tests + `46` class-level integration `Main` tests across `N = 40` classes).
"""

from __future__ import annotations

from typing import Any
import numpy as np

from swarm01_protocols import ARM_NAMES
from swarm01_sandbox import SwarmSandboxClient


def evaluate_class_on_hidden_oracle(
    assembled_code: str,
    ci_res: dict[str, Any],
    oracle_rec: dict[str, Any],
    sandbox: SwarmSandboxClient,
) -> dict[str, Any]:
    """Score a committed class implementation on `y_eval_hidden` (`unit` + `integration` classes)."""
    cls_name = str(oracle_rec["class_name"])
    hid_code = str(oracle_rec["y_eval_hidden_code"])
    unit_tcs = list(oracle_rec["unit_test_classes"])
    integ_tcs = list(oracle_rec["integration_test_classes"])

    hid_res = sandbox.run_unittest(assembled_code, hid_code, cls_name, timeout_sec=2.5)
    ci_per_cls = ci_res.get("per_class_passed", {})
    hid_per_cls = hid_res.get("per_class_passed", {})

    n_methods = len(unit_tcs)
    ci_methods_passed = sum(1 for tc in unit_tcs if bool(ci_per_cls.get(tc, False)))
    hid_methods_passed = sum(1 for tc in unit_tcs if bool(hid_per_cls.get(tc, False)))
    full_methods_passed = sum(
        1 for tc in unit_tcs if bool(ci_per_cls.get(tc, False)) and bool(hid_per_cls.get(tc, False))
    )

    integ_passed = all(bool(hid_per_cls.get(tc, False)) for tc in integ_tcs) and len(integ_tcs) > 0
    ci_class_pass = bool(ci_res.get("ok", False)) and (ci_methods_passed == n_methods)
    hid_class_pass = (
        bool(hid_res.get("ok", False))
        and (hid_methods_passed == n_methods)
        and integ_passed
    )
    full_class_pass = ci_class_pass and hid_class_pass

    return {
        "n_methods": n_methods,
        "ci_methods_passed": ci_methods_passed,
        "ci_method_pass_rate": ci_methods_passed / float(max(1, n_methods)),
        "ci_class_pass": int(ci_class_pass),
        "heldout_methods_passed": hid_methods_passed,
        "heldout_method_pass_rate": hid_methods_passed / float(max(1, n_methods)),
        "full_methods_passed": full_methods_passed,
        "heldout_integration_pass": int(integ_passed),
        "heldout_class_pass": int(hid_class_pass),
        "full_suite_class_pass": int(full_class_pass),
        "heldout_total_tests": int(hid_res.get("total_tests", 0)),
        "heldout_passed_tests": int(hid_res.get("passed_tests", 0)),
        "heldout_exec_ms": float(hid_res.get("exec_ms", 0.0)),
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


def _bootstrap_ratio_ci(
    num_vals: list[float],
    den_vals: list[float],
    n_boot: int = 1000,
    seed: int = 20261216,
) -> dict[str, float]:
    num = np.asarray(num_vals, dtype=np.float64)
    den = np.asarray(den_vals, dtype=np.float64)
    if num.size == 0 or float(den.sum()) <= 0.0:
        return {"value": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    point = float(num.sum() / den.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, num.size, size=(n_boot, num.size))
    b_num = num[idx].sum(axis=1)
    b_den = np.maximum(1e-9, den[idx].sum(axis=1))
    ratios = b_num / b_den
    return {
        "value": round(point, 6),
        "ci95_low": round(float(np.percentile(ratios, 2.5)), 6),
        "ci95_high": round(float(np.percentile(ratios, 97.5)), 6),
    }


def summarize_cohort_arm(
    rows: list[dict[str, Any]],
    arm0_rows: list[dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Compute full accuracy, generalization, scaling, and bureaucracy metrics for one arm on a cohort."""
    n = len(rows)
    if n == 0:
        return {}

    tot_methods = sum(int(r["n_methods"]) for r in rows)
    tot_ci_m = sum(int(r["ci_methods_passed"]) for r in rows)
    tot_hid_m = sum(int(r["heldout_methods_passed"]) for r in rows)
    tot_gen_tok = sum(int(r["total_gen_tokens"]) for r in rows)
    tot_prose_tok = sum(int(r["total_non_ast_prose_tokens"]) for r in rows)
    tot_ast_tok = sum(int(r["total_code_ast_tokens"]) for r in rows)
    tot_prefill_tok = sum(int(r["total_prefill_tokens"]) for r in rows)

    ci_m_micro = _bootstrap_ratio_ci(
        [float(r["ci_methods_passed"]) for r in rows],
        [float(r["n_methods"]) for r in rows],
        n_boot=n_boot,
        seed=seed,
    )
    hid_m_micro = _bootstrap_ratio_ci(
        [float(r["heldout_methods_passed"]) for r in rows],
        [float(r["n_methods"]) for r in rows],
        n_boot=n_boot,
        seed=seed + 1,
    )
    gen_drop_micro = _bootstrap_ratio_ci(
        [float(r["ci_methods_passed"] - r["heldout_methods_passed"]) for r in rows],
        [float(r["n_methods"]) for r in rows],
        n_boot=n_boot,
        seed=seed + 2,
    )

    ci_cls = _bootstrap_mean_ci([float(r["ci_class_pass"]) for r in rows], n_boot=n_boot, seed=seed + 3)
    hid_integ = _bootstrap_mean_ci(
        [float(r["heldout_integration_pass"]) for r in rows], n_boot=n_boot, seed=seed + 4
    )
    hid_cls = _bootstrap_mean_ci(
        [float(r["heldout_class_pass"]) for r in rows], n_boot=n_boot, seed=seed + 5
    )
    full_cls = _bootstrap_mean_ci(
        [float(r["full_suite_class_pass"]) for r in rows], n_boot=n_boot, seed=seed + 6
    )

    t_crit = _bootstrap_mean_ci([float(r["t_crit_ms"]) for r in rows], n_boot=n_boot, seed=seed + 7)
    t_comp = _bootstrap_mean_ci(
        [float(r["total_compute_ms"]) for r in rows], n_boot=n_boot, seed=seed + 8
    )

    # Team Scaling Factor = Mean(T_crit_Arm0) / Mean(T_crit_Arm) paired by class
    arm0_by_tid = {str(r["task_id"]): float(r["t_crit_ms"]) for r in arm0_rows}
    aligned_arm0_t = [arm0_by_tid[str(r["task_id"])] for r in rows]
    scaling_factor = _bootstrap_ratio_ci(
        aligned_arm0_t,
        [float(r["t_crit_ms"]) for r in rows],
        n_boot=n_boot,
        seed=seed + 9,
    )

    bureaucracy_pooled = _bootstrap_ratio_ci(
        [float(r["total_non_ast_prose_tokens"]) for r in rows],
        [float(r["total_gen_tokens"]) for r in rows],
        n_boot=n_boot,
        seed=seed + 10,
    )
    innovation_yield = _bootstrap_ratio_ci(
        [1000.0 * float(r["heldout_methods_passed"]) for r in rows],
        [float(r["total_gen_tokens"]) for r in rows],
        n_boot=n_boot,
        seed=seed + 11,
    )

    rev_fa = sum(int(r.get("reviewer_false_alarms", 0)) for r in rows)
    rev_chk = sum(int(r.get("reviewer_checks", 0)) for r in rows)
    thrash_num = sum(int(r.get("within_loop_method_thrash_num", 0)) for r in rows)
    thrash_den = sum(int(r.get("within_loop_method_thrash_den", 0)) for r in rows)
    metro_rej = sum(int(r.get("metropolis_rejections", 0)) for r in rows)

    return {
        "n_classes": n,
        "n_methods": tot_methods,
        "ci_methods_passed": tot_ci_m,
        "ci_method_pass_rate": ci_m_micro,
        "ci_class_pass_at_1": ci_cls,
        "heldout_methods_passed": tot_hid_m,
        "heldout_method_pass_rate": hid_m_micro,
        "heldout_integration_pass_at_1": hid_integ,
        "heldout_class_pass_at_1": hid_cls,
        "full_suite_class_pass_at_1": full_cls,
        "ci_to_hidden_method_gen_drop": gen_drop_micro,
        "ci_to_hidden_class_gen_drop": round(ci_cls["mean"] - hid_cls["mean"], 6),
        "t_crit_ms": t_crit,
        "team_scaling_factor": scaling_factor,
        "total_compute_ms": t_comp,
        "mean_prefill_tokens": round(tot_prefill_tok / float(n), 2),
        "mean_gen_tokens": round(tot_gen_tok / float(n), 2),
        "mean_code_ast_tokens": round(tot_ast_tok / float(n), 2),
        "mean_non_ast_prose_tokens": round(tot_prose_tok / float(n), 2),
        "total_prefill_tokens": tot_prefill_tok,
        "total_gen_tokens": tot_gen_tok,
        "bureaucracy_ratio": bureaucracy_pooled,
        "mean_llm_calls_per_class": round(
            sum(int(r["llm_calls"]) for r in rows) / float(n), 3
        ),
        "mean_repair_rounds_used": round(
            sum(int(r["repair_rounds_used"]) for r in rows) / float(n), 3
        ),
        "reviewer_false_alarms": rev_fa,
        "reviewer_checks": rev_chk,
        "reviewer_false_alarm_rate": round(rev_fa / float(max(1, rev_chk)), 6),
        "sql_metropolis_rejections": metro_rej,
        "within_loop_thrash_num": thrash_num,
        "within_loop_thrash_den": thrash_den,
        "within_loop_thrash_rate": round(thrash_num / float(max(1, thrash_den)), 6),
        "oracle_innovation_yield_per_1k_gen_tok": innovation_yield,
    }


def compute_paired_contrast(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Paired bootstrap (`A - B`) aligned 1-to-1 by `task_id`."""
    b_map = {str(r["task_id"]): r for r in rows_b}
    aligned = [(ra, b_map[str(ra["task_id"])]) for ra in rows_a if str(ra["task_id"]) in b_map]
    return {
        "n_paired_classes": len(aligned),
        "delta_heldout_class_pass_at_1": _bootstrap_mean_ci(
            [float(a["heldout_class_pass"] - b["heldout_class_pass"]) for a, b in aligned],
            n_boot=n_boot,
            seed=seed,
        ),
        "delta_heldout_integration_pass_at_1": _bootstrap_mean_ci(
            [float(a["heldout_integration_pass"] - b["heldout_integration_pass"]) for a, b in aligned],
            n_boot=n_boot,
            seed=seed + 1,
        ),
        "delta_heldout_method_pass_rate": _bootstrap_ratio_ci(
            [float(a["heldout_methods_passed"] - b["heldout_methods_passed"]) for a, b in aligned],
            [float(a["n_methods"]) for a, _ in aligned],
            n_boot=n_boot,
            seed=seed + 2,
        ),
        "delta_t_crit_ms": _bootstrap_mean_ci(
            [float(a["t_crit_ms"] - b["t_crit_ms"]) for a, b in aligned],
            n_boot=n_boot,
            seed=seed + 3,
        ),
        "delta_gen_tokens": _bootstrap_mean_ci(
            [float(a["total_gen_tokens"] - b["total_gen_tokens"]) for a, b in aligned],
            n_boot=n_boot,
            seed=seed + 4,
        ),
    }


def determine_swarm01_verdict(
    overall_by_arm: dict[str, dict[str, Any]],
    stratum_l_by_arm: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Deterministic 4-branch pre-registered Stage C falsification verdict engine.

    Branches:
    1. `NO_GO_SOLO_BEATS_SWARM_COORDINATION_OVERHEAD`
    2. `GO_ZERO_PROSE_SQLITE_LEDGER_DOMINATES`
    3. `GO_SQLITE_LEDGER_KILLS_COORDINATION_PROSE_BUT_HUMAN_INTENT_REQUIRED`
    4. `GO_SQLITE_SWARM_SPEEDUP_VALIDATED_SPEC_MEDIUM_NEUTRAL`
    """
    a0 = overall_by_arm["Arm_0_Solo_Seq"]
    a1 = overall_by_arm["Arm_1_Prose_Swarm"]
    a2 = overall_by_arm["Arm_2_Paraphrase_Exec"]
    a3 = overall_by_arm["Arm_3_SQLite_Verbatim"]
    a4 = overall_by_arm["Arm_4_SQLite_ZeroProse"]

    a3_l = stratum_l_by_arm.get("Arm_3_SQLite_Verbatim", a3)
    a4_l = stratum_l_by_arm.get("Arm_4_SQLite_ZeroProse", a4)

    a0_cls = float(a0["heldout_class_pass_at_1"]["mean"])
    a0_m = float(a0["heldout_method_pass_rate"]["value"])
    a1_cls = float(a1["heldout_class_pass_at_1"]["mean"])
    a1_t = float(a1["t_crit_ms"]["mean"])

    def _sql_arm_passes_solo_gate(arm_sum: dict[str, Any], arm_l_sum: dict[str, Any]) -> bool:
        cls_p = float(arm_sum["heldout_class_pass_at_1"]["mean"])
        m_p = float(arm_sum["heldout_method_pass_rate"]["value"])
        tsf_all = float(arm_sum["team_scaling_factor"]["value"])
        tsf_l = float(arm_l_sum["team_scaling_factor"]["value"])
        t_ms = float(arm_sum["t_crit_ms"]["mean"])

        speed_ok = (tsf_all >= 1.20) or (tsf_l >= 1.35)
        quality_parity_vs_solo = (cls_p >= a0_cls - 0.0251) and (m_p >= a0_m - 0.0201)
        not_dominated_by_prose_swarm = not ((a1_cls > cls_p + 0.0251) and (a1_t <= t_ms))
        return speed_ok and quality_parity_vs_solo and not_dominated_by_prose_swarm

    a3_valid = _sql_arm_passes_solo_gate(a3, a3_l)
    a4_valid = _sql_arm_passes_solo_gate(a4, a4_l)

    a3_cls = float(a3["heldout_class_pass_at_1"]["mean"])
    a4_cls = float(a4["heldout_class_pass_at_1"]["mean"])
    a3_m = float(a3["heldout_method_pass_rate"]["value"])
    a4_m = float(a4["heldout_method_pass_rate"]["value"])
    a3_drop = float(a3["ci_to_hidden_method_gen_drop"]["value"])
    a4_drop = float(a4["ci_to_hidden_method_gen_drop"]["value"])

    gates = {
        "arm3_passes_solo_speed_and_fidelity_gate": a3_valid,
        "arm4_passes_solo_speed_and_fidelity_gate": a4_valid,
        "arm3_team_scaling_factor_overall": float(a3["team_scaling_factor"]["value"]),
        "arm3_team_scaling_factor_stratum_L": float(a3_l["team_scaling_factor"]["value"]),
        "arm4_team_scaling_factor_overall": float(a4["team_scaling_factor"]["value"]),
        "arm4_team_scaling_factor_stratum_L": float(a4_l["team_scaling_factor"]["value"]),
        "delta_class_pass_arm3_minus_arm0": round(a3_cls - a0_cls, 6),
        "delta_class_pass_arm4_minus_arm0": round(a4_cls - a0_cls, 6),
        "delta_class_pass_arm3_minus_arm2_paraphrase_tax": round(
            a3_cls - float(a2["heldout_class_pass_at_1"]["mean"]), 6
        ),
        "delta_class_pass_arm4_minus_arm3": round(a4_cls - a3_cls, 6),
        "delta_method_pass_arm4_minus_arm3": round(a4_m - a3_m, 6),
        "delta_gen_drop_arm4_minus_arm3": round(a4_drop - a3_drop, 6),
        "arm1_bureaucracy_ratio": float(a1["bureaucracy_ratio"]["value"]),
        "arm3_bureaucracy_ratio": float(a3["bureaucracy_ratio"]["value"]),
        "arm4_bureaucracy_ratio": float(a4["bureaucracy_ratio"]["value"]),
    }

    if not (a3_valid or a4_valid):
        return {
            "verdict": "NO_GO_SOLO_BEATS_SWARM_COORDINATION_OVERHEAD",
            "rationale": (
                "Neither transactional SQLite swarm arm achieved both required critical-path parallel "
                "speedup (Team_Scaling_Factor >= 1.20x overall or >= 1.35x on Stratum L) and held-out "
                "quality parity against single-agent sequential Arm_0_Solo_Seq."
            ),
            "gates": gates,
        }

    # Compare Arm 4 (Pure Zero-Prose SQLite) vs Arm 3 (SQLite + Verbatim Human Docstrings)
    human_intent_required = (
        (a3_cls - a4_cls >= 0.050 - 1e-9)
        or (a3_m - a4_m >= 0.030 - 1e-9)
        or ((a4_drop - a3_drop >= 0.030 - 1e-9) and (a3_cls >= a4_cls))
    )
    zero_prose_dominates = (
        a4_valid
        and not human_intent_required
        and (
            (a4_cls - a3_cls >= 0.025 - 1e-9)
            or ((a4_cls >= a3_cls - 1e-9) and (a4_m - a3_m >= 0.020 - 1e-9))
        )
    )

    if zero_prose_dominates:
        return {
            "verdict": "GO_ZERO_PROSE_SQLITE_LEDGER_DOMINATES",
            "rationale": (
                "Pure zero-prose transactional SQLite + 1-test AST contract (Arm_4) scaled critical-path "
                "execution past Solo Arm_0 while strictly outperforming verbatim-docstring SQLite (Arm_3) "
                "on held-out unit + integration tests with near-zero bureaucracy."
            ),
            "gates": gates,
        }

    if human_intent_required and a3_valid:
        return {
            "verdict": "GO_SQLITE_LEDGER_KILLS_COORDINATION_PROSE_BUT_HUMAN_INTENT_REQUIRED",
            "rationale": (
                "Transactional SQLite + R=0 CI Metropolis gating (Arm_3) eliminated inter-agent coordination "
                "prose and accelerated critical-path latency past Solo Arm_0 and Prose Swarm Arm_1, while "
                "stripping human docstrings (Arm_4) suffered significant CI->Hidden under-specification drop."
            ),
            "gates": gates,
        }

    return {
        "verdict": "GO_SQLITE_SWARM_SPEEDUP_VALIDATED_SPEC_MEDIUM_NEUTRAL",
        "rationale": (
            "Transactional SQLite parallel swarm execution achieved validated critical-path speedup and "
            "held-out fidelity parity/gain over Solo Arm_0 and Prose Swarm Arm_1, while Arm_3 (verbatim "
            "docstring) and Arm_4 (zero-prose smoke AST) tied within equivalence tolerance."
        ),
        "gates": gates,
    }


def aggregate_all_swarm01_results(
    per_class_rows: list[dict[str, Any]],
    n_boot: int = 1000,
    seed: int = 20261216,
) -> dict[str, Any]:
    """Build full Overall (`N=40`), Stratum M (`N_M=20`), Stratum L (`N_L=20`) scorecards & verdict."""
    by_arm_all: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_NAMES}
    by_arm_m: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_NAMES}
    by_arm_l: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_NAMES}

    for r in per_class_rows:
        arm = str(r["arm"])
        if arm not in by_arm_all:
            continue
        by_arm_all[arm].append(r)
        if str(r["stratum"]) == "M":
            by_arm_m[arm].append(r)
        else:
            by_arm_l[arm].append(r)

    overall_sum = {
        a: summarize_cohort_arm(by_arm_all[a], by_arm_all["Arm_0_Solo_Seq"], n_boot=n_boot, seed=seed)
        for a in ARM_NAMES
    }
    stratum_m_sum = {
        a: summarize_cohort_arm(by_arm_m[a], by_arm_m["Arm_0_Solo_Seq"], n_boot=n_boot, seed=seed + 100)
        for a in ARM_NAMES
    }
    stratum_l_sum = {
        a: summarize_cohort_arm(by_arm_l[a], by_arm_l["Arm_0_Solo_Seq"], n_boot=n_boot, seed=seed + 200)
        for a in ARM_NAMES
    }

    contrasts = {
        "Arm3_SQLiteVerbatim_minus_Arm0_SoloSeq": compute_paired_contrast(
            by_arm_all["Arm_3_SQLite_Verbatim"], by_arm_all["Arm_0_Solo_Seq"], n_boot=n_boot, seed=seed + 300
        ),
        "Arm3_SQLiteVerbatim_minus_Arm1_ProseSwarm": compute_paired_contrast(
            by_arm_all["Arm_3_SQLite_Verbatim"], by_arm_all["Arm_1_Prose_Swarm"], n_boot=n_boot, seed=seed + 310
        ),
        "Arm3_SQLiteVerbatim_minus_Arm2_ParaphraseExec": compute_paired_contrast(
            by_arm_all["Arm_3_SQLite_Verbatim"], by_arm_all["Arm_2_Paraphrase_Exec"], n_boot=n_boot, seed=seed + 320
        ),
        "Arm4_SQLiteZeroProse_minus_Arm3_SQLiteVerbatim": compute_paired_contrast(
            by_arm_all["Arm_4_SQLite_ZeroProse"], by_arm_all["Arm_3_SQLite_Verbatim"], n_boot=n_boot, seed=seed + 330
        ),
        "Arm4_SQLiteZeroProse_minus_Arm0_SoloSeq": compute_paired_contrast(
            by_arm_all["Arm_4_SQLite_ZeroProse"], by_arm_all["Arm_0_Solo_Seq"], n_boot=n_boot, seed=seed + 340
        ),
    }

    verdict_block = determine_swarm01_verdict(overall_sum, stratum_l_sum)
    return {
        "overall": overall_sum,
        "stratum_M_3_4_workers": stratum_m_sum,
        "stratum_L_5_8_workers": stratum_l_sum,
        "paired_contrasts": contrasts,
        "verdict_info": verdict_block,
    }
