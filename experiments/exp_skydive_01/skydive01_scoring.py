#!/usr/bin/env python3
"""Stage C Metrics, 1,000-Bootstrap Paired Contrasts & 4-Branch Verdict Engine for Exp SKYDIVE-01."""

from __future__ import annotations

from typing import Any

import numpy as np

from skydive01_protocols import ARM_NAMES

BOOTSTRAP_SEED = 20261217
N_BOOT = 1000

SUB_STRATA = (
    "A_Backend",
    "B1_UI_HitTest",
    "B2_MultiPane_CORS",
    "B3_Temporal_Stall",
)


def bootstrap_mean_ci(
    vals: list[float],
    scale: float = 1.0,
    n_boot: int = N_BOOT,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=np.float64) * scale
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 0.0
    point = float(arr.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(point, 4), round(float(lo), 4), round(float(hi), 4)


def paired_bootstrap_diff_ci(
    vals_a: list[float],
    vals_b: list[float],
    scale: float = 100.0,
    n_boot: int = N_BOOT,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, float]:
    a = np.asarray(vals_a, dtype=np.float64) * scale
    b = np.asarray(vals_b, dtype=np.float64) * scale
    assert len(a) == len(b), f"Paired length mismatch: {len(a)} vs {len(b)}"
    n = len(a)
    if n == 0:
        return {"diff": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0}
    diffs = a - b
    point = float(diffs.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "diff": round(point, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
    }


def _summarize_slice(rows: list[dict[str, Any]], seed_offset: int = 0) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n_tasks": 0}

    passes = [float(r["heldout_pass"]) for r in rows]
    pass_pct, pass_lo, pass_hi = bootstrap_mean_ci(passes, scale=100.0, seed=BOOTSTRAP_SEED + seed_offset)

    kv_prefill = [float(r["cumulative_kv_prefill_tokens"]) for r in rows]
    vlm_vis = [float(r["vlm_visual_tokens"]) for r in rows]
    vlm_txt = [float(r["vlm_text_tokens"]) for r in rows]
    coder_pre = [float(r["coder_prefill_tokens"]) for r in rows]
    tot_gen = [float(r["total_gen_tokens"]) for r in rows]
    vlm_gen = [float(r["vlm_gen_tokens"]) for r in rows]
    coder_gen = [float(r["coder_gen_tokens"]) for r in rows]
    peak_mib = [float(r["peak_kv_cache_mib"]) for r in rows]
    cum_mib = [float(r["cumulative_kv_mib_turns"]) for r in rows]
    t_crit = [float(r["t_crit_ms"]) for r in rows]
    gpu_ms = [float(r["gpu_ms"]) for r in rows]
    env_ms = [float(r["env_wall_ms"]) for r in rows]
    wakeups = [float(r["sensor_wakeups"]) for r in rows]
    rounds = [float(r["repair_rounds_used"]) for r in rows]

    b3_hangs = [
        float(r["time_to_hang_interrupt_ms"])
        for r in rows
        if r.get("stratum") == "B3_Temporal_Stall" and float(r.get("time_to_hang_interrupt_ms", 0.0)) > 0.0
    ]
    stratum_a_rows = [r for r in rows if r.get("stratum") == "A_Backend"]
    stratum_a_fa_pct = (
        round(100.0 * sum(1 for r in stratum_a_rows if int(r.get("ui_world_alert_count", 0)) > 0) / len(stratum_a_rows), 2)
        if stratum_a_rows
        else 0.0
    )

    total_solved = int(round(sum(passes)))
    total_kv_prefill = int(round(sum(kv_prefill)))
    kv_yield = round(10000.0 * total_solved / max(1, total_kv_prefill), 4)

    kv_mean, kv_lo, kv_hi = bootstrap_mean_ci(kv_prefill, scale=1.0, seed=BOOTSTRAP_SEED + 100 + seed_offset)
    tc_mean, tc_lo, tc_hi = bootstrap_mean_ci(t_crit, scale=1.0, seed=BOOTSTRAP_SEED + 200 + seed_offset)

    return {
        "n_tasks": n,
        "solved_count": total_solved,
        "heldout_pass_at_1_pct": pass_pct,
        "heldout_pass_ci95": [pass_lo, pass_hi],
        "total_cumulative_kv_prefill_tokens": total_kv_prefill,
        "mean_cumulative_kv_prefill_tokens": round(kv_mean, 2),
        "cumulative_kv_prefill_ci95": [round(kv_lo, 2), round(kv_hi, 2)],
        "mean_vlm_visual_tokens": round(float(np.mean(vlm_vis)), 2),
        "mean_vlm_text_tokens": round(float(np.mean(vlm_txt)), 2),
        "mean_coder_prefill_tokens": round(float(np.mean(coder_pre)), 2),
        "mean_total_gen_tokens": round(float(np.mean(tot_gen)), 2),
        "mean_vlm_gen_tokens": round(float(np.mean(vlm_gen)), 2),
        "mean_coder_gen_tokens": round(float(np.mean(coder_gen)), 2),
        "mean_peak_kv_cache_mib": round(float(np.mean(peak_mib)), 4),
        "max_peak_kv_cache_mib": round(float(np.max(peak_mib)), 4),
        "mean_cumulative_kv_mib_turns": round(float(np.mean(cum_mib)), 4),
        "kv_efficiency_yield_per_10k_tok": kv_yield,
        "mean_t_crit_ms": round(tc_mean, 2),
        "t_crit_ms_ci95": [round(tc_lo, 2), round(tc_hi, 2)],
        "mean_gpu_ms": round(float(np.mean(gpu_ms)), 2),
        "mean_env_wall_ms": round(float(np.mean(env_ms)), 2),
        "mean_time_to_hang_interrupt_ms": round(float(np.mean(b3_hangs)), 2) if b3_hangs else 0.0,
        "total_sensor_wakeups": int(round(sum(wakeups))),
        "mean_sensor_wakeups": round(float(np.mean(wakeups)), 2),
        "sensor_false_alarm_rate_stratum_a_pct": stratum_a_fa_pct,
        "mean_repair_rounds_used": round(float(np.mean(rounds)), 2),
    }


def score_skydive01_experiment(per_task_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate all 5 arms across Overall (`32`), Stratum A (`8`), Stratum B (`24`), and `B1..B3`, plus verdict."""
    by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_NAMES}
    for r in per_task_rows:
        by_arm[r["arm"]].append(r)
    for a in ARM_NAMES:
        by_arm[a].sort(key=lambda x: int(x["eval_idx"]))

    arm_summaries: dict[str, Any] = {}
    for arm_idx, arm in enumerate(ARM_NAMES):
        rows_all = by_arm[arm]
        rows_a = [r for r in rows_all if r["major_stratum"] == "Stratum_A"]
        rows_b = [r for r in rows_all if r["major_stratum"] == "Stratum_B"]
        sub_map = {
            st: _summarize_slice([r for r in rows_all if r["stratum"] == st], seed_offset=arm_idx * 17 + j)
            for j, st in enumerate(SUB_STRATA)
        }
        arm_summaries[arm] = {
            "overall": _summarize_slice(rows_all, seed_offset=arm_idx * 11),
            "stratum_a": _summarize_slice(rows_a, seed_offset=arm_idx * 11 + 3),
            "stratum_b": _summarize_slice(rows_b, seed_offset=arm_idx * 11 + 7),
            "sub_strata": sub_map,
        }

    # KV reduction vs Arm_2_Continuous_Stream_VLM & B3 hang speedup vs Arm_0_CLI_Coder_OOB
    arm2_kv_all = max(1, arm_summaries["Arm_2_Continuous_Stream_VLM"]["overall"]["total_cumulative_kv_prefill_tokens"])
    arm2_kv_b = max(1, arm_summaries["Arm_2_Continuous_Stream_VLM"]["stratum_b"]["total_cumulative_kv_prefill_tokens"])
    arm0_b3_hang = arm_summaries["Arm_0_CLI_Coder_OOB"]["sub_strata"]["B3_Temporal_Stall"]["mean_time_to_hang_interrupt_ms"]
    arm0_b3_tcrit = arm_summaries["Arm_0_CLI_Coder_OOB"]["sub_strata"]["B3_Temporal_Stall"]["mean_t_crit_ms"]

    efficiency_ratios: dict[str, Any] = {}
    for arm in ARM_NAMES:
        kv_all = arm_summaries[arm]["overall"]["total_cumulative_kv_prefill_tokens"]
        kv_b = arm_summaries[arm]["stratum_b"]["total_cumulative_kv_prefill_tokens"]
        b3_hang = arm_summaries[arm]["sub_strata"]["B3_Temporal_Stall"]["mean_time_to_hang_interrupt_ms"]
        b3_tcrit = arm_summaries[arm]["sub_strata"]["B3_Temporal_Stall"]["mean_t_crit_ms"]
        efficiency_ratios[arm] = {
            "kv_prefill_reduction_vs_arm2_overall_pct": round(100.0 * (1.0 - kv_all / arm2_kv_all), 2),
            "kv_prefill_reduction_vs_arm2_stratum_b_pct": round(100.0 * (1.0 - kv_b / arm2_kv_b), 2),
            "b3_hang_interrupt_speedup_vs_arm0_x": round(arm0_b3_hang / b3_hang, 3) if b3_hang > 0 else 0.0,
            "b3_t_crit_speedup_vs_arm0_x": round(arm0_b3_tcrit / b3_tcrit, 3) if b3_tcrit > 0 else 0.0,
        }

    # Paired bootstrap contrasts on HeldOut_Pass@1 (%)
    def _passes(arm: str, scope: str) -> list[float]:
        rows = by_arm[arm]
        if scope == "stratum_a":
            rows = [r for r in rows if r["major_stratum"] == "Stratum_A"]
        elif scope == "stratum_b":
            rows = [r for r in rows if r["major_stratum"] == "Stratum_B"]
        return [float(r["heldout_pass"]) for r in rows]

    contrast_pairs = (
        ("Arm_4_vs_Arm_0", "Arm_4_ZeroVLM_Delta_SQLite", "Arm_0_CLI_Coder_OOB"),
        ("Arm_3_vs_Arm_0", "Arm_3_InnovGated_VLM_SQLite", "Arm_0_CLI_Coder_OOB"),
        ("Arm_2_vs_Arm_0", "Arm_2_Continuous_Stream_VLM", "Arm_0_CLI_Coder_OOB"),
        ("Arm_1_vs_Arm_0", "Arm_1_Static_Camera_VLM", "Arm_0_CLI_Coder_OOB"),
        ("Arm_4_vs_Arm_2", "Arm_4_ZeroVLM_Delta_SQLite", "Arm_2_Continuous_Stream_VLM"),
        ("Arm_4_vs_Arm_3", "Arm_4_ZeroVLM_Delta_SQLite", "Arm_3_InnovGated_VLM_SQLite"),
        ("Arm_3_vs_Arm_4", "Arm_3_InnovGated_VLM_SQLite", "Arm_4_ZeroVLM_Delta_SQLite"),
        ("Arm_3_vs_Arm_2", "Arm_3_InnovGated_VLM_SQLite", "Arm_2_Continuous_Stream_VLM"),
    )

    paired_contrasts: dict[str, Any] = {"overall": {}, "stratum_a": {}, "stratum_b": {}}
    for idx, (label, a1, a2) in enumerate(contrast_pairs):
        for scope_idx, scope in enumerate(("overall", "stratum_a", "stratum_b")):
            paired_contrasts[scope][label] = paired_bootstrap_diff_ci(
                _passes(a1, scope),
                _passes(a2, scope),
                scale=100.0,
                seed=BOOTSTRAP_SEED + 500 + idx * 7 + scope_idx,
            )

    verdict, verdict_gates = determine_skydive01_verdict(
        arm_summaries=arm_summaries,
        paired_contrasts=paired_contrasts,
        efficiency_ratios=efficiency_ratios,
    )

    return {
        "arm_summaries": arm_summaries,
        "efficiency_ratios": efficiency_ratios,
        "paired_contrasts": paired_contrasts,
        "verdict": verdict,
        "verdict_gates": verdict_gates,
    }


def determine_skydive01_verdict(
    arm_summaries: dict[str, Any],
    paired_contrasts: dict[str, Any],
    efficiency_ratios: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """Evaluate pre-registered 4-branch Exp SKYDIVE-01 falsification decision rules."""
    min_b_gain_pct = (5.0 / 24.0) * 100.0 - 1e-4  # +20.8333% (>= +5/24 tasks)
    max_a_drop_pct = -(1.0 / 8.0) * 100.0 - 1e-4  # >= -12.50% (<= 1/8 task drop)
    max_b_parity_gap_pct = -(1.0 / 24.0) * 100.0 - 1e-4  # >= -4.1667% (<= 1/24 task gap)
    min_arm3_over_arm4_b_pct = (2.0 / 24.0) * 100.0 - 1e-4  # >= +8.3333% (>= +2/24 tasks)

    c_b = paired_contrasts["stratum_b"]
    c_a = paired_contrasts["stratum_a"]

    arm4_beats_arm0_b = (
        c_b["Arm_4_vs_Arm_0"]["diff"] >= min_b_gain_pct and c_b["Arm_4_vs_Arm_0"]["ci95_lo"] > 0.0
    )
    arm3_beats_arm0_b = (
        c_b["Arm_3_vs_Arm_0"]["diff"] >= min_b_gain_pct and c_b["Arm_3_vs_Arm_0"]["ci95_lo"] > 0.0
    )
    arm2_beats_arm0_b = (
        c_b["Arm_2_vs_Arm_0"]["diff"] >= min_b_gain_pct and c_b["Arm_2_vs_Arm_0"]["ci95_lo"] > 0.0
    )

    arm4_stratum_a_parity = c_a["Arm_4_vs_Arm_0"]["diff"] >= max_a_drop_pct
    arm4_matches_arm2_b = c_b["Arm_4_vs_Arm_2"]["diff"] >= max_b_parity_gap_pct
    arm4_matches_arm3_b = c_b["Arm_4_vs_Arm_3"]["diff"] >= max_b_parity_gap_pct
    arm4_kv_cut_50 = efficiency_ratios["Arm_4_ZeroVLM_Delta_SQLite"]["kv_prefill_reduction_vs_arm2_overall_pct"] >= 50.0
    arm4_zero_stratum_a_fa = (
        arm_summaries["Arm_4_ZeroVLM_Delta_SQLite"]["overall"]["sensor_false_alarm_rate_stratum_a_pct"] == 0.0
    )

    arm3_kv_cut_35 = efficiency_ratios["Arm_3_InnovGated_VLM_SQLite"]["kv_prefill_reduction_vs_arm2_overall_pct"] >= 35.0
    arm3_beats_arm4_b = c_b["Arm_3_vs_Arm_4"]["diff"] >= min_arm3_over_arm4_b_pct

    def _hang_speedup_2x(arm: str) -> bool:
        r = efficiency_ratios[arm]
        return (
            r["b3_hang_interrupt_speedup_vs_arm0_x"] >= 2.0
            or r["b3_t_crit_speedup_vs_arm0_x"] >= 2.0
        )

    any_live_stream_wins_b_and_hang = (
        (arm2_beats_arm0_b and _hang_speedup_2x("Arm_2_Continuous_Stream_VLM"))
        or (arm3_beats_arm0_b and _hang_speedup_2x("Arm_3_InnovGated_VLM_SQLite"))
        or (arm4_beats_arm0_b and _hang_speedup_2x("Arm_4_ZeroVLM_Delta_SQLite"))
    )

    gates = {
        "arm4_beats_arm0_stratum_b_ge_20p83_ci_pos": bool(arm4_beats_arm0_b),
        "arm3_beats_arm0_stratum_b_ge_20p83_ci_pos": bool(arm3_beats_arm0_b),
        "arm2_beats_arm0_stratum_b_ge_20p83_ci_pos": bool(arm2_beats_arm0_b),
        "arm4_stratum_a_parity_ge_neg12p5": bool(arm4_stratum_a_parity),
        "arm4_matches_arm2_stratum_b_ge_neg4p17": bool(arm4_matches_arm2_b),
        "arm4_matches_arm3_stratum_b_ge_neg4p17": bool(arm4_matches_arm3_b),
        "arm4_kv_prefill_reduction_vs_arm2_ge_50pct": bool(arm4_kv_cut_50),
        "arm4_zero_stratum_a_false_alarms": bool(arm4_zero_stratum_a_fa),
        "arm3_kv_prefill_reduction_vs_arm2_ge_35pct": bool(arm3_kv_cut_35),
        "arm3_beats_arm4_stratum_b_ge_8p33": bool(arm3_beats_arm4_b),
        "any_live_stream_wins_b_and_2x_hang_cut": bool(any_live_stream_wins_b_and_hang),
    }

    if (
        arm4_beats_arm0_b
        and arm4_stratum_a_parity
        and arm4_matches_arm2_b
        and arm4_matches_arm3_b
        and arm4_kv_cut_50
        and arm4_zero_stratum_a_fa
    ):
        return "GO_ZEROVLM_STATE_DELTA_DOMINATES_VLM_STREAM", gates

    if arm3_beats_arm0_b and arm3_kv_cut_35 and arm3_beats_arm4_b:
        return "GO_INNOV_GATED_VLM_REQUIRED_FOR_VISUAL_PERCEPTION", gates

    if any_live_stream_wins_b_and_hang:
        return "GO_LIVE_STREAM_OBSERVABILITY_WINS_KV_GATING_MODEST", gates

    return "NO_GO_CLI_CODER_SUFFICES_OBSERVABILITY_OVERHEAD", gates
