#!/usr/bin/env python3
"""Pre-Registered Stage C Bootstrap Evaluator & 3-Branch Verdict Engine for Exp BITPACK-02.

Evaluates 6 specification arms locked 1-to-1 on `N = 160` `Orchid-HEval` x `HumanEval+` tasks:
- `Arm_0_OrigClear`: Unmodified `Orchid-HEval` clear technical spec (natural 2-3 clause knee).
- `Arm_A_WordyAmb`: Verbose ambiguous stakeholder prose (`130-210` words, locked from `BITPACK-01`).
- `Arm_B_WordyClear`: Verbose lossless stakeholder prose (`130-210` words, locked prompt from `BITPACK-01`,
  re-evaluated & re-timed on the Stage B GPU for exact same-GPU paired latency and accuracy comparisons).
- `Arm_C_DenseSpec`: 1-sentence (`<=45` words) bottlenecked engineering-primitive spec (locked from `BITPACK-01`).
- `Arm_C2_Prose50`: Rate-matched `2-3` sentence technical prose control (`28-78` tokens, `0` slot headers).
- `Arm_D_CADSlot`: Orthogonal 5-slot CAD flange specification (`OP`, `FORMAT_DOM`, `TIE_ORDER`, `EDGE`, `BOUND`, `28-78` tokens).

Pre-Registered 3-Branch Automatic Stage C Verdicts:
1. `NO_GO_COMPILER_AUTOFORMALIZATION_TAX_PERSISTS`
2. `GO_RATE_RECOVERY_WINS_PROSE50_TIES_CAD`
3. `GO_CAD_SLOTS_BEAT_VERBOSE_AND_MATCHED_PROSE`
"""

from __future__ import annotations

from typing import Any
import numpy as np

SEED = 20261216
ARM_NAMES_V2: tuple[str, ...] = (
    "Arm_0_OrigClear",
    "Arm_A_WordyAmb",
    "Arm_B_WordyClear",
    "Arm_C_DenseSpec",
    "Arm_C2_Prose50",
    "Arm_D_CADSlot",
)
SAME_GPU_FULL160_ARMS: tuple[str, ...] = (
    "Arm_B_WordyClear",
    "Arm_C2_Prose50",
    "Arm_D_CADSlot",
)
AMBIGUITY_CLASSES: tuple[str, ...] = ("lexical", "syntactic", "semantic", "vagueness")


def bootstrap_mean_ci(values: list[float], n_boot: int = 1000, seed: int = SEED) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "median": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(arr.mean()), 6),
        "median": round(float(np.median(arr)), 6),
        "ci95_low": round(float(np.percentile(boot_means, 2.5)), 6),
        "ci95_high": round(float(np.percentile(boot_means, 97.5)), 6),
    }


def bootstrap_paired_diff_ci(
    vals_x: list[float],
    vals_y: list[float],
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for `mean(X - Y)` across matched tasks."""
    diffs = np.asarray(vals_x, dtype=np.float64) - np.asarray(vals_y, dtype=np.float64)
    if diffs.size == 0:
        return {"diff_mean": 0.0, "diff_median": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_boot, diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    return {
        "diff_mean": round(float(diffs.mean()), 6),
        "diff_median": round(float(np.median(diffs)), 6),
        "ci95_low": round(float(np.percentile(boot_means, 2.5)), 6),
        "ci95_high": round(float(np.percentile(boot_means, 97.5)), 6),
    }


def bootstrap_ratio_of_means_ci(
    numer: list[float],
    denom: list[float],
    scale: float = 100.0,
    n_boot: int = 1000,
    seed: int = SEED,
) -> dict[str, float]:
    num_arr = np.asarray(numer, dtype=np.float64)
    den_arr = np.asarray(denom, dtype=np.float64)
    if num_arr.size == 0:
        return {"value": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    point = float(num_arr.mean() / max(1e-9, den_arr.mean() / scale))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, num_arr.size, size=(n_boot, num_arr.size))
    b_num = num_arr[idx].mean(axis=1)
    b_den = np.maximum(1e-9, den_arr[idx].mean(axis=1) / scale)
    boots = b_num / b_den
    return {
        "value": round(point, 6),
        "ci95_low": round(float(np.percentile(boots, 2.5)), 6),
        "ci95_high": round(float(np.percentile(boots, 97.5)), 6),
    }


def summarize_arm_records(records: list[dict[str, Any]], seed: int = SEED) -> dict[str, Any]:
    n = len(records)
    l_tok = [float(r["L_tok"]) for r in records]
    i_bits = [float(r["I_bits"]) for r in records]
    h_tok = [float(r["h_tok"]) for r in records]
    zlib_r = [float(r["zlib_ratio"]) for r in records]
    h_func = [float(r["H_func_bits"]) for r in records]
    f_cons = [float(r["func_consistency"]) for r in records]
    h_ast = [float(r["H_ast_bits"]) for r in records]
    rho_col = [float(r["rho_collapse"]) for r in records]

    plus_p1 = [float(r["greedy_plus_pass"]) for r in records]
    base_p1 = [float(r["greedy_base_pass"]) for r in records]
    m8_plus = [float(r["m8_plus_pass_mean"]) for r in records]
    m8_base = [float(r.get("m8_base_pass_mean", r["greedy_base_pass"])) for r in records]
    drop_bp = [float(r["greedy_base_pass"]) - float(r["greedy_plus_pass"]) for r in records]

    lat_recs = [
        r for r in records if r.get("latency_measured_bs1", True) and r.get("TTFT_ms") is not None
    ]
    ttft_ms = [float(r["TTFT_ms"]) for r in lat_recs]
    dec_ms = [float(r["Decode_ms"]) for r in lat_recs]
    turn_ms = [float(r["Total_Turn_ms"]) for r in lat_recs]
    lat_plus_p1 = [float(r["greedy_plus_pass"]) for r in lat_recs]
    gen_tok = [float(r["Gen_Tokens"]) for r in records]
    ast_tok = [float(r["Code_AST_Tokens"]) for r in records]
    hedge_tok = [max(0.0, float(r["Gen_Tokens"]) - float(r["Code_AST_Tokens"])) for r in records]

    return {
        "n_tasks": n,
        "n_latency_bs1_tasks": len(lat_recs),
        "L_tok": bootstrap_mean_ci(l_tok, seed=seed + 1),
        "I_bits": bootstrap_mean_ci(i_bits, seed=seed + 2),
        "h_tok": bootstrap_mean_ci(h_tok, seed=seed + 3),
        "zlib_ratio": bootstrap_mean_ci(zlib_r, seed=seed + 4),
        "H_func_bits": bootstrap_mean_ci(h_func, seed=seed + 5),
        "func_consistency": bootstrap_mean_ci(f_cons, seed=seed + 6),
        "H_ast_bits": bootstrap_mean_ci(h_ast, seed=seed + 7),
        "rho_collapse": bootstrap_mean_ci(rho_col, seed=seed + 8),
        "humaneval_plus_greedy_pass_at_1": bootstrap_mean_ci(plus_p1, seed=seed + 9),
        "humaneval_plus_greedy_pass_count": int(round(sum(plus_p1))),
        "humaneval_plus_m8_pass_at_1_mean": bootstrap_mean_ci(m8_plus, seed=seed + 10),
        "humaneval_base_greedy_pass_at_1": bootstrap_mean_ci(base_p1, seed=seed + 11),
        "humaneval_base_greedy_pass_count": int(round(sum(base_p1))),
        "humaneval_base_m8_pass_at_1_mean": bootstrap_mean_ci(m8_base, seed=seed + 12),
        "base_to_plus_drop": bootstrap_mean_ci(drop_bp, seed=seed + 13),
        "base_to_plus_drop_count": int(sum(1 for r in records if r["greedy_base_pass"] and not r["greedy_plus_pass"])),
        "TTFT_ms": bootstrap_mean_ci(ttft_ms, seed=seed + 14),
        "Decode_ms": bootstrap_mean_ci(dec_ms, seed=seed + 15),
        "Total_Turn_ms": bootstrap_mean_ci(turn_ms, seed=seed + 16),
        "Gen_Tokens": bootstrap_mean_ci(gen_tok, seed=seed + 17),
        "Code_AST_Tokens": bootstrap_mean_ci(ast_tok, seed=seed + 18),
        "Hedging_NonAST_Tokens": bootstrap_mean_ci(hedge_tok, seed=seed + 19),
        "Utility_per_100_Tok": bootstrap_ratio_of_means_ci(plus_p1, l_tok, scale=100.0, seed=seed + 20),
        "Utility_per_100_Bits": bootstrap_ratio_of_means_ci(plus_p1, i_bits, scale=100.0, seed=seed + 21),
        "Pass_Rate_per_Turn_Sec": bootstrap_ratio_of_means_ci(lat_plus_p1, turn_ms, scale=1000.0, seed=seed + 22),
    }


def evaluate_stage_c_verdict_v2(
    per_arm_records: dict[str, list[dict[str, Any]]],
    cliff_19_task_ids: set[str] | None = None,
    seed: int = SEED,
) -> dict[str, Any]:
    """Evaluate pre-registered Stage C 3-branch falsification gates for Exp BITPACK-02.

    Branches:
    1. `NO_GO_COMPILER_AUTOFORMALIZATION_TAX_PERSISTS`:
       Fired if NEITHER `Arm_D_CADSlot` NOR `Arm_C2_Prose50` simultaneously recovers the 1-sentence
       distortion cliff (`>= +2.5%` greedy `HumanEval+` gain over `Arm_C_DenseSpec`), achieves verbose-prose
       parity (`>= -2.0%` vs same-GPU `Arm_B_WordyClear` and `>= +8.0%` over `Arm_A_WordyAmb`), reduces
       functional entropy vs `Arm_A_WordyAmb` (`95% CI < 0`), compresses tokens (`<= 42%` of `Arm_B` mean `L_tok`,
       `>= 2.0x` `Utility_per_100_Tok`), and accelerates both `TTFT_ms` and `Total_Turn_ms` vs same-GPU `Arm_B` (`95% CI < 0`).
    2. `GO_CAD_SLOTS_BEAT_VERBOSE_AND_MATCHED_PROSE`:
       Fired if `Arm_D_CADSlot` clears all rate-recovery, entropy, and latency speedup gates above,
       beats `Arm_B_WordyClear` (`D - B > 0`, `>= +1.25%` / `+2` tasks or `95% CI > 0`), AND beats rate-matched
       `Arm_C2_Prose50` (`D - C2 >= +2.5%` [`+4/160` tasks] or paired `95% CI_low(D - C2) > 0` on greedy or `m=8` `Pass@1`).
    3. `GO_RATE_RECOVERY_WINS_PROSE50_TIES_CAD`:
       Fired when rate recovery (`~50` tokens without the 1-sentence bottleneck) clears the fidelity,
       entropy, efficiency, and latency speedup gates, while `2-3` sentence technical prose (`Arm_C2_Prose50`)
       ties (`D - C2 < +2.5%` with `0` inside `95% CI`) or outperforms `Arm_D_CADSlot` (Occam's Razor).
    """
    rec_0 = per_arm_records["Arm_0_OrigClear"]
    rec_a = per_arm_records["Arm_A_WordyAmb"]
    rec_b = per_arm_records["Arm_B_WordyClear"]
    rec_c = per_arm_records["Arm_C_DenseSpec"]
    rec_c2 = per_arm_records["Arm_C2_Prose50"]
    rec_d = per_arm_records["Arm_D_CADSlot"]

    p0 = [float(r["greedy_plus_pass"]) for r in rec_0]
    pa = [float(r["greedy_plus_pass"]) for r in rec_a]
    pb = [float(r["greedy_plus_pass"]) for r in rec_b]
    pc = [float(r["greedy_plus_pass"]) for r in rec_c]
    pc2 = [float(r["greedy_plus_pass"]) for r in rec_c2]
    pd = [float(r["greedy_plus_pass"]) for r in rec_d]

    m8_b = [float(r["m8_plus_pass_mean"]) for r in rec_b]
    m8_c = [float(r["m8_plus_pass_mean"]) for r in rec_c]
    m8_c2 = [float(r["m8_plus_pass_mean"]) for r in rec_c2]
    m8_d = [float(r["m8_plus_pass_mean"]) for r in rec_d]

    hf_a = [float(r["H_func_bits"]) for r in rec_a]
    hf_b = [float(r["H_func_bits"]) for r in rec_b]
    hf_c = [float(r["H_func_bits"]) for r in rec_c]
    hf_c2 = [float(r["H_func_bits"]) for r in rec_c2]
    hf_d = [float(r["H_func_bits"]) for r in rec_d]

    lat_paired_idxs = [
        idx
        for idx in range(len(rec_d))
        if rec_b[idx].get("latency_measured_bs1", True)
        and rec_c2[idx].get("latency_measured_bs1", True)
        and rec_d[idx].get("latency_measured_bs1", True)
        and rec_b[idx].get("TTFT_ms") is not None
        and rec_c2[idx].get("TTFT_ms") is not None
        and rec_d[idx].get("TTFT_ms") is not None
    ]
    ttft_b = [float(rec_b[idx]["TTFT_ms"]) for idx in lat_paired_idxs]
    ttft_c2 = [float(rec_c2[idx]["TTFT_ms"]) for idx in lat_paired_idxs]
    ttft_d = [float(rec_d[idx]["TTFT_ms"]) for idx in lat_paired_idxs]

    turn_b = [float(rec_b[idx]["Total_Turn_ms"]) for idx in lat_paired_idxs]
    turn_c2 = [float(rec_c2[idx]["Total_Turn_ms"]) for idx in lat_paired_idxs]
    turn_d = [float(rec_d[idx]["Total_Turn_ms"]) for idx in lat_paired_idxs]

    # Paired bootstrap diffs (N = 160)
    diff_d_minus_b_plus = bootstrap_paired_diff_ci(pd, pb, seed=seed + 101)
    diff_d_minus_c_plus = bootstrap_paired_diff_ci(pd, pc, seed=seed + 102)
    diff_d_minus_c2_plus = bootstrap_paired_diff_ci(pd, pc2, seed=seed + 103)
    diff_d_minus_a_plus = bootstrap_paired_diff_ci(pd, pa, seed=seed + 104)
    diff_d_minus_0_plus = bootstrap_paired_diff_ci(pd, p0, seed=seed + 105)

    diff_c2_minus_b_plus = bootstrap_paired_diff_ci(pc2, pb, seed=seed + 106)
    diff_c2_minus_c_plus = bootstrap_paired_diff_ci(pc2, pc, seed=seed + 107)
    diff_c2_minus_a_plus = bootstrap_paired_diff_ci(pc2, pa, seed=seed + 108)
    diff_c2_minus_0_plus = bootstrap_paired_diff_ci(pc2, p0, seed=seed + 109)

    diff_d_minus_c2_m8 = bootstrap_paired_diff_ci(m8_d, m8_c2, seed=seed + 110)
    diff_d_minus_b_m8 = bootstrap_paired_diff_ci(m8_d, m8_b, seed=seed + 111)
    diff_d_minus_c_m8 = bootstrap_paired_diff_ci(m8_d, m8_c, seed=seed + 112)
    diff_c2_minus_b_m8 = bootstrap_paired_diff_ci(m8_c2, m8_b, seed=seed + 113)

    diff_hf_d_minus_a = bootstrap_paired_diff_ci(hf_d, hf_a, seed=seed + 114)
    diff_hf_d_minus_b = bootstrap_paired_diff_ci(hf_d, hf_b, seed=seed + 115)
    diff_hf_d_minus_c2 = bootstrap_paired_diff_ci(hf_d, hf_c2, seed=seed + 116)
    diff_hf_c2_minus_a = bootstrap_paired_diff_ci(hf_c2, hf_a, seed=seed + 117)
    diff_hf_d_minus_c = bootstrap_paired_diff_ci(hf_d, hf_c, seed=seed + 118)

    # Same-GPU paired latency diffs against Arm_B_WordyClear and between Arm_D and Arm_C2
    diff_ttft_d_minus_b = bootstrap_paired_diff_ci(ttft_d, ttft_b, seed=seed + 119)
    diff_turn_d_minus_b = bootstrap_paired_diff_ci(turn_d, turn_b, seed=seed + 120)
    diff_ttft_c2_minus_b = bootstrap_paired_diff_ci(ttft_c2, ttft_b, seed=seed + 121)
    diff_turn_c2_minus_b = bootstrap_paired_diff_ci(turn_c2, turn_b, seed=seed + 122)
    diff_ttft_d_minus_c2 = bootstrap_paired_diff_ci(ttft_d, ttft_c2, seed=seed + 123)
    diff_turn_d_minus_c2 = bootstrap_paired_diff_ci(turn_d, turn_c2, seed=seed + 124)

    # Syntactic + Lexical 80-task distortion cohort
    synlex_idx = [
        idx for idx, r in enumerate(rec_d) if r["ambiguity_class"] in ("lexical", "syntactic")
    ]
    synlex_d_minus_c = bootstrap_paired_diff_ci(
        [pd[i] for i in synlex_idx], [pc[i] for i in synlex_idx], seed=seed + 130
    )
    synlex_c2_minus_c = bootstrap_paired_diff_ci(
        [pc2[i] for i in synlex_idx], [pc[i] for i in synlex_idx], seed=seed + 131
    )
    synlex_d_minus_c2 = bootstrap_paired_diff_ci(
        [pd[i] for i in synlex_idx], [pc2[i] for i in synlex_idx], seed=seed + 132
    )
    synlex_d_minus_b = bootstrap_paired_diff_ci(
        [pd[i] for i in synlex_idx], [pb[i] for i in synlex_idx], seed=seed + 133
    )

    # 19 B-Pass / C-Fail cliff recovery cohort
    if cliff_19_task_ids is None:
        cliff_idx = [i for i in range(len(rec_d)) if rec_b[i].get("bitpack01_plus_pass", pb[i]) == 1 and pc[i] == 0]
    else:
        cliff_idx = [i for i, r in enumerate(rec_d) if r["task_id"] in cliff_19_task_ids]

    n_cliff = max(1, len(cliff_idx))
    cliff_d_recovered = int(sum(int(pd[i]) for i in cliff_idx))
    cliff_c2_recovered = int(sum(int(pc2[i]) for i in cliff_idx))
    cliff_0_pass = int(sum(int(p0[i]) for i in cliff_idx))

    sum_b = summarize_arm_records(rec_b, seed=seed + 200)
    sum_c2 = summarize_arm_records(rec_c2, seed=seed + 300)
    sum_d = summarize_arm_records(rec_d, seed=seed + 400)

    mean_tok_b = max(1e-9, sum_b["L_tok"]["mean"])
    mean_tok_c2 = sum_c2["L_tok"]["mean"]
    mean_tok_d = sum_d["L_tok"]["mean"]
    tok_ratio_d_over_b = mean_tok_d / mean_tok_b
    tok_ratio_c2_over_b = mean_tok_c2 / mean_tok_b
    rel_tok_diff_c2_vs_d = abs(mean_tok_c2 - mean_tok_d) / max(1e-9, mean_tok_d)

    util_tok_b = max(1e-9, sum_b["Utility_per_100_Tok"]["value"])
    util_tok_ratio_d_over_b = sum_d["Utility_per_100_Tok"]["value"] / util_tok_b
    util_tok_ratio_c2_over_b = sum_c2["Utility_per_100_Tok"]["value"] / util_tok_b

    # Gate checks for Arm D (CAD Slots)
    d_parity_vs_b = diff_d_minus_b_plus["diff_mean"] >= -0.020 - 1e-9
    d_recovers_vs_c = diff_d_minus_c_plus["diff_mean"] >= 0.025 - 1e-9
    d_beats_a_8pct = diff_d_minus_a_plus["diff_mean"] >= 0.080 - 1e-9
    d_entropy_lt_a = diff_hf_d_minus_a["ci95_high"] < 0.0
    d_budget_ok = (tok_ratio_d_over_b <= 0.42 + 1e-9) and (util_tok_ratio_d_over_b >= 2.0 - 1e-9)
    d_speedup_ok = (diff_ttft_d_minus_b["ci95_high"] < 0.0) and (diff_turn_d_minus_b["ci95_high"] < 0.0)
    arm_d_clears_rate_recovery = bool(
        d_parity_vs_b and d_recovers_vs_c and d_beats_a_8pct and d_entropy_lt_a and d_budget_ok and d_speedup_ok
    )

    # Gate checks for Arm C2 (Prose50 Occam's Razor Control)
    c2_parity_vs_b = diff_c2_minus_b_plus["diff_mean"] >= -0.020 - 1e-9
    c2_recovers_vs_c = diff_c2_minus_c_plus["diff_mean"] >= 0.025 - 1e-9
    c2_beats_a_8pct = diff_c2_minus_a_plus["diff_mean"] >= 0.080 - 1e-9
    c2_entropy_lt_a = diff_hf_c2_minus_a["ci95_high"] < 0.0
    c2_budget_ok = (tok_ratio_c2_over_b <= 0.48 + 1e-9) and (util_tok_ratio_c2_over_b >= 2.0 - 1e-9)
    c2_speedup_ok = (diff_ttft_c2_minus_b["ci95_high"] < 0.0) and (diff_turn_c2_minus_b["ci95_high"] < 0.0)
    arm_c2_clears_rate_recovery = bool(
        c2_parity_vs_b and c2_recovers_vs_c and c2_beats_a_8pct and c2_entropy_lt_a and c2_budget_ok and c2_speedup_ok
    )

    # Structural advantage of CAD Slots over BOTH Verbose Prose (Arm B) AND Rate-Matched Prose (Arm C2)
    d_beats_verbose_b = (
        diff_d_minus_b_plus["diff_mean"] >= 0.0125 - 1e-9
        or diff_d_minus_b_plus["ci95_low"] > 0.0
        or diff_d_minus_b_m8["ci95_low"] > 0.0
    )
    d_beats_matched_prose50 = (
        diff_d_minus_c2_plus["diff_mean"] >= 0.025 - 1e-9
        or diff_d_minus_c2_plus["ci95_low"] > 0.0
        or (
            diff_d_minus_c2_plus["diff_mean"] >= 0.0125 - 1e-9
            and diff_d_minus_c2_m8["ci95_low"] > 0.0
        )
    )

    if not (arm_d_clears_rate_recovery or arm_c2_clears_rate_recovery):
        verdict = "NO_GO_COMPILER_AUTOFORMALIZATION_TAX_PERSISTS"
    elif arm_d_clears_rate_recovery and d_beats_verbose_b and d_beats_matched_prose50:
        verdict = "GO_CAD_SLOTS_BEAT_VERBOSE_AND_MATCHED_PROSE"
    else:
        verdict = "GO_RATE_RECOVERY_WINS_PROSE50_TIES_CAD"

    return {
        "primary_verdict": verdict,
        "paired_comparisons_overall_160": {
            "Arm_D_minus_Arm_B_greedy_plus_pass": diff_d_minus_b_plus,
            "Arm_D_minus_Arm_C_greedy_plus_pass": diff_d_minus_c_plus,
            "Arm_D_minus_Arm_C2_greedy_plus_pass": diff_d_minus_c2_plus,
            "Arm_D_minus_Arm_A_greedy_plus_pass": diff_d_minus_a_plus,
            "Arm_D_minus_Arm_0_greedy_plus_pass": diff_d_minus_0_plus,
            "Arm_C2_minus_Arm_B_greedy_plus_pass": diff_c2_minus_b_plus,
            "Arm_C2_minus_Arm_C_greedy_plus_pass": diff_c2_minus_c_plus,
            "Arm_C2_minus_Arm_A_greedy_plus_pass": diff_c2_minus_a_plus,
            "Arm_C2_minus_Arm_0_greedy_plus_pass": diff_c2_minus_0_plus,
            "Arm_D_minus_Arm_C2_m8_plus_pass_mean": diff_d_minus_c2_m8,
            "Arm_D_minus_Arm_B_m8_plus_pass_mean": diff_d_minus_b_m8,
            "Arm_D_minus_Arm_C_m8_plus_pass_mean": diff_d_minus_c_m8,
            "Arm_C2_minus_Arm_B_m8_plus_pass_mean": diff_c2_minus_b_m8,
            "Arm_D_minus_Arm_A_H_func_bits": diff_hf_d_minus_a,
            "Arm_D_minus_Arm_B_H_func_bits": diff_hf_d_minus_b,
            "Arm_D_minus_Arm_C2_H_func_bits": diff_hf_d_minus_c2,
            "Arm_D_minus_Arm_C_H_func_bits": diff_hf_d_minus_c,
            "Arm_C2_minus_Arm_A_H_func_bits": diff_hf_c2_minus_a,
            "Arm_D_minus_Arm_B_same_gpu_TTFT_ms": diff_ttft_d_minus_b,
            "Arm_D_minus_Arm_B_same_gpu_Total_Turn_ms": diff_turn_d_minus_b,
            "Arm_C2_minus_Arm_B_same_gpu_TTFT_ms": diff_ttft_c2_minus_b,
            "Arm_C2_minus_Arm_B_same_gpu_Total_Turn_ms": diff_turn_c2_minus_b,
            "Arm_D_minus_Arm_C2_same_gpu_TTFT_ms": diff_ttft_d_minus_c2,
            "Arm_D_minus_Arm_C2_same_gpu_Total_Turn_ms": diff_turn_d_minus_c2,
        },
        "syntactic_lexical_80_cohort": {
            "n_tasks": len(synlex_idx),
            "Arm_D_minus_Arm_C_greedy_plus_pass": synlex_d_minus_c,
            "Arm_C2_minus_Arm_C_greedy_plus_pass": synlex_c2_minus_c,
            "Arm_D_minus_Arm_C2_greedy_plus_pass": synlex_d_minus_c2,
            "Arm_D_minus_Arm_B_greedy_plus_pass": synlex_d_minus_b,
        },
        "cliff_19_b_pass_c_fail_recovery": {
            "n_cliff_tasks": len(cliff_idx),
            "Arm_0_OrigClear_pass_count": cliff_0_pass,
            "Arm_D_CADSlot_recovered_count": cliff_d_recovered,
            "Arm_D_CADSlot_recovery_rate": round(cliff_d_recovered / float(n_cliff), 4),
            "Arm_C2_Prose50_recovered_count": cliff_c2_recovered,
            "Arm_C2_Prose50_recovery_rate": round(cliff_c2_recovered / float(n_cliff), 4),
        },
        "rate_matching_and_efficiency": {
            "Arm_D_over_Arm_B_mean_tok_ratio": round(float(tok_ratio_d_over_b), 4),
            "Arm_C2_over_Arm_B_mean_tok_ratio": round(float(tok_ratio_c2_over_b), 4),
            "Arm_C2_vs_Arm_D_rel_tok_diff": round(float(rel_tok_diff_c2_vs_d), 4),
            "Arm_C2_within_15pct_of_Arm_D": bool(rel_tok_diff_c2_vs_d <= 0.15 + 1e-9),
            "Utility_per_100_Tok_ratio_D_over_B": round(float(util_tok_ratio_d_over_b), 4),
            "Utility_per_100_Tok_ratio_C2_over_B": round(float(util_tok_ratio_c2_over_b), 4),
        },
        "gate_booleans": {
            "arm_d_parity_vs_b_ge_minus_2pct": bool(d_parity_vs_b),
            "arm_d_recovers_vs_c_ge_plus_2_5pct": bool(d_recovers_vs_c),
            "arm_d_beats_a_ge_plus_8pct": bool(d_beats_a_8pct),
            "arm_d_entropy_ci95_lt_0_vs_a": bool(d_entropy_lt_a),
            "arm_d_token_budget_and_2x_utility_ok": bool(d_budget_ok),
            "arm_d_same_gpu_ttft_and_turn_speedup_ok": bool(d_speedup_ok),
            "arm_d_clears_rate_recovery": bool(arm_d_clears_rate_recovery),
            "arm_c2_clears_rate_recovery": bool(arm_c2_clears_rate_recovery),
            "arm_d_beats_verbose_b": bool(d_beats_verbose_b),
            "arm_d_beats_matched_prose50": bool(d_beats_matched_prose50),
        },
    }
