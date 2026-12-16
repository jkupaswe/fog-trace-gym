#!/usr/bin/env python3
"""Pre-Registered Stage C Bootstrap Evaluator & Automatic Verdict Engine for Exp BITPACK-01."""

from __future__ import annotations

from typing import Any
import numpy as np

SEED = 20261216
ARM_NAMES = ("Arm_0_OrigClear", "Arm_A_WordyAmb", "Arm_B_WordyClear", "Arm_C_DenseSpec")
AMBIGUITY_CLASSES = ("lexical", "syntactic", "semantic", "vagueness")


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
    """Bootstrap 95% CI for `mean(numer) / (mean(denom) / scale)`."""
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
    """Summarize one arm's metrics across `N` tasks with 1,000-bootstrap 95% CIs."""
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
    m8_base = [float(r["m8_base_pass_mean"]) for r in records]
    drop_bp = [float(r["greedy_base_pass"]) - float(r["greedy_plus_pass"]) for r in records]

    ttft_ms = [float(r["TTFT_ms"]) for r in records]
    dec_ms = [float(r["Decode_ms"]) for r in records]
    turn_ms = [float(r["Total_Turn_ms"]) for r in records]
    gen_tok = [float(r["Gen_Tokens"]) for r in records]
    ast_tok = [float(r["Code_AST_Tokens"]) for r in records]
    hedge_tok = [max(0.0, float(r["Gen_Tokens"]) - float(r["Code_AST_Tokens"])) for r in records]

    return {
        "n_tasks": n,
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
        "Pass_Rate_per_Turn_Sec": bootstrap_ratio_of_means_ci(plus_p1, turn_ms, scale=1000.0, seed=seed + 22),
    }


def evaluate_stage_c_verdict(
    per_arm_records: dict[str, list[dict[str, Any]]],
    seed: int = SEED,
) -> dict[str, Any]:
    """Evaluate exact Stage C pre-registered falsification gates on `N = 160` paired tasks."""
    rec_a = per_arm_records["Arm_A_WordyAmb"]
    rec_b = per_arm_records["Arm_B_WordyClear"]
    rec_c = per_arm_records["Arm_C_DenseSpec"]

    c_plus = [float(r["greedy_plus_pass"]) for r in rec_c]
    b_plus = [float(r["greedy_plus_pass"]) for r in rec_b]
    a_plus = [float(r["greedy_plus_pass"]) for r in rec_a]

    c_m8 = [float(r["m8_plus_pass_mean"]) for r in rec_c]
    b_m8 = [float(r["m8_plus_pass_mean"]) for r in rec_b]

    c_hf = [float(r["H_func_bits"]) for r in rec_c]
    a_hf = [float(r["H_func_bits"]) for r in rec_a]
    b_hf = [float(r["H_func_bits"]) for r in rec_b]

    c_ttft = [float(r["TTFT_ms"]) for r in rec_c]
    a_ttft = [float(r["TTFT_ms"]) for r in rec_a]
    b_ttft = [float(r["TTFT_ms"]) for r in rec_b]

    c_turn = [float(r["Total_Turn_ms"]) for r in rec_c]
    a_turn = [float(r["Total_Turn_ms"]) for r in rec_a]
    b_turn = [float(r["Total_Turn_ms"]) for r in rec_b]

    diff_c_minus_b_plus = bootstrap_paired_diff_ci(c_plus, b_plus, seed=seed + 101)
    diff_c_minus_b_m8 = bootstrap_paired_diff_ci(c_m8, b_m8, seed=seed + 102)
    diff_c_minus_a_plus = bootstrap_paired_diff_ci(c_plus, a_plus, seed=seed + 103)
    diff_hfunc_c_minus_a = bootstrap_paired_diff_ci(c_hf, a_hf, seed=seed + 104)
    diff_hfunc_c_minus_b = bootstrap_paired_diff_ci(c_hf, b_hf, seed=seed + 105)

    diff_ttft_c_minus_a = bootstrap_paired_diff_ci(c_ttft, a_ttft, seed=seed + 106)
    diff_ttft_c_minus_b = bootstrap_paired_diff_ci(c_ttft, b_ttft, seed=seed + 107)
    diff_turn_c_minus_a = bootstrap_paired_diff_ci(c_turn, a_turn, seed=seed + 108)
    diff_turn_c_minus_b = bootstrap_paired_diff_ci(c_turn, b_turn, seed=seed + 109)

    sum_b = summarize_arm_records(rec_b, seed=seed + 200)
    sum_c = summarize_arm_records(rec_c, seed=seed + 300)

    util_tok_c = sum_c["Utility_per_100_Tok"]["value"]
    util_tok_b = max(1e-9, sum_b["Utility_per_100_Tok"]["value"])
    util_tok_ratio_c_over_b = util_tok_c / util_tok_b

    util_bits_c = sum_c["Utility_per_100_Bits"]["value"]
    util_bits_b = max(1e-9, sum_b["Utility_per_100_Bits"]["value"])
    util_bits_ratio_c_over_b = util_bits_c / util_bits_b

    # Gate checks
    parity_floor_passed = diff_c_minus_b_plus["diff_mean"] >= -0.020 - 1e-9
    beats_amb_by_8pct = diff_c_minus_a_plus["diff_mean"] >= 0.080 - 1e-9
    entropy_reduced_vs_amb = diff_hfunc_c_minus_a["ci95_high"] < 0.0
    util_tok_2_5x_passed = util_tok_ratio_c_over_b >= 2.5 - 1e-9
    util_bits_higher_passed = util_bits_ratio_c_over_b > 1.0
    ttft_faster_passed = (diff_ttft_c_minus_a["ci95_high"] < 0.0) and (diff_ttft_c_minus_b["ci95_high"] < 0.0)
    turn_faster_passed = (diff_turn_c_minus_a["ci95_high"] < 0.0) and (diff_turn_c_minus_b["ci95_high"] < 0.0)

    superior_artifact_passed = (
        diff_c_minus_b_plus["diff_mean"] >= 0.025 - 1e-9
        or diff_c_minus_b_plus["ci95_low"] > 0.0
        or diff_c_minus_b_m8["ci95_low"] > 0.0
    )

    if not (parity_floor_passed and beats_amb_by_8pct and entropy_reduced_vs_amb):
        verdict = "NO_GO_COMPRESSION_LOSES_FIDELITY"
    elif not (util_tok_2_5x_passed and ttft_faster_passed and turn_faster_passed):
        verdict = "NO_GO_COMPRESSION_LOSES_FIDELITY"
    elif superior_artifact_passed and util_bits_higher_passed:
        verdict = "GO_DENSE_PRIMITIVES_SUPERIOR_ARTIFACT_AND_LATENCY"
    else:
        verdict = "GO_PARITY_AND_LATENCY_SPEEDUP_VALIDATED"

    return {
        "primary_verdict": verdict,
        "paired_comparisons": {
            "Arm_C_minus_Arm_B_greedy_plus_pass": diff_c_minus_b_plus,
            "Arm_C_minus_Arm_B_m8_plus_pass_mean": diff_c_minus_b_m8,
            "Arm_C_minus_Arm_A_greedy_plus_pass": diff_c_minus_a_plus,
            "Arm_C_minus_Arm_A_H_func_bits": diff_hfunc_c_minus_a,
            "Arm_C_minus_Arm_B_H_func_bits": diff_hfunc_c_minus_b,
            "Arm_C_minus_Arm_A_TTFT_ms": diff_ttft_c_minus_a,
            "Arm_C_minus_Arm_B_TTFT_ms": diff_ttft_c_minus_b,
            "Arm_C_minus_Arm_A_Total_Turn_ms": diff_turn_c_minus_a,
            "Arm_C_minus_Arm_B_Total_Turn_ms": diff_turn_c_minus_b,
        },
        "gate_booleans": {
            "kill_gate_1_parity_floor_ge_minus_2pct": bool(parity_floor_passed),
            "kill_gate_1_beats_arm_a_ge_plus_8pct": bool(beats_amb_by_8pct),
            "kill_gate_1_entropy_ci95_lt_0_vs_arm_a": bool(entropy_reduced_vs_amb),
            "gate_2_utility_per_100_tok_ratio_ge_2_5x": bool(util_tok_2_5x_passed),
            "gate_2_utility_per_100_tok_ratio": round(float(util_tok_ratio_c_over_b), 4),
            "gate_2_utility_per_100_bits_ratio": round(float(util_bits_ratio_c_over_b), 4),
            "gate_2_ttft_paired_ci95_lt_0_vs_a_and_b": bool(ttft_faster_passed),
            "gate_2_total_turn_paired_ci95_lt_0_vs_a_and_b": bool(turn_faster_passed),
            "gate_3_superior_artifact_vs_arm_b": bool(superior_artifact_passed),
        },
    }
