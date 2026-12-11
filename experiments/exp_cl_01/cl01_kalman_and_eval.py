#!/usr/bin/env python3
"""Kalman-Gain Calibration, Gating Controller, Token-Budget Accounting & Verdict Engine for Exp CL-01.

Kept strictly separate from `cl01_verifiers.py` so `cl01_verifiers.py` never imports or accepts
ground-truth labels (`gold_answers`), while this module handles:
1. Official DROP grading (`exact_match`, `max_f1`, `parse_prose_cot_answer`).
2. `Cal_40` empirical sensor noise calibration (`R_schema = 0.01`, `R_ground`, `R_cover`) and
   gain threshold selection `tau* in {0.20, 0.35, 0.50, 0.65}`.
3. Prior uncertainty `P_0 in [0.05, 1.00]` from `m = 3` initial `y_exec` disagreement + NLL spread,
   Kalman gain `K_t = P_t / (P_t + R_eff)`, posterior damping `P_{t+1} = (1 - K_t) P_t + Q_proc`,
   and covariance inflation `P_t <- 0.85` under persistent innovation + answer/Layer-20 stagnation.
4. Matched-budget `Arm 1@K*` locking, 1,000-bootstrap 95% CIs, and pre-registered Stage C verdicts.
"""

from __future__ import annotations

from collections import Counter
import re
from typing import Any

import numpy as np

from cl01_verifiers import normalize_drop

SEED = 20261210
BOOTSTRAP_ITERS = 1000

R_EXEC = 0.0
R_SCHEMA = 0.01
Q_PROC = 0.05
INFLATED_P = 0.85
COS_DRIFT_STAGNATION_THRESH = 0.02
TAU_CANDIDATES = (0.20, 0.35, 0.50, 0.65)

_ANSWER_SPAN_RE = re.compile(
    r"(?:^|[\n.!?]|(?<=\s))\s*\*{0,2}Answer\*{0,2}\s*:\*{0,2}\s*([^\n]+?)\s*$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 1. Official DROP Scoring & Open-Loop Prose CoT Answer Parsing
# ---------------------------------------------------------------------------


def exact_match(pred: str, gold_answers: list[str]) -> int:
    pred_n = normalize_drop(pred)
    if not pred_n:
        return 0
    for g in gold_answers:
        if pred_n == normalize_drop(g):
            return 1
    return 0


def token_f1_single(pred: str, gold: str) -> float:
    p_toks = normalize_drop(pred).split()
    g_toks = normalize_drop(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / float(len(p_toks))
    rec = num_same / float(len(g_toks))
    return 2.0 * prec * rec / (prec + rec)


def max_f1(pred: str, gold_answers: list[str]) -> float:
    if not gold_answers:
        return 0.0
    return max(token_f1_single(pred, g) for g in gold_answers)


def parse_prose_cot_answer(resp_text: str) -> str:
    """Extract `Answer: <pred>` from open-loop prose CoT rollout (with graceful tail fallback)."""
    stripped = str(resp_text).rstrip()
    if not stripped:
        return ""
    matches = list(_ANSWER_SPAN_RE.finditer(stripped))
    if matches:
        raw = matches[-1].group(1).strip()
        return raw.strip("*`\"' ").rstrip(".!?; ")
    # Fallback if model omitted `Answer:` label on a stochastic sample: check inline `Answer:` anywhere
    any_m = list(re.finditer(r"\*{0,2}Answer\*{0,2}\s*:\*{0,2}\s*([^\n.!?]+)", stripped, re.IGNORECASE))
    if any_m:
        return any_m[-1].group(1).strip().strip("*`\"' ").rstrip(".!?; ")
    last_line = stripped.splitlines()[-1].strip().strip("*`\"' ").rstrip(".!?; ")
    if len(last_line.split()) <= 6:
        return last_line
    return ""


def majority_vote_answers(raw_answers: list[str]) -> str:
    """Deterministic majority vote over normalized non-empty DROP answers (ties broken by first seen)."""
    counts: Counter[str] = Counter()
    first_raw: dict[str, str] = {}
    first_idx: dict[str, int] = {}
    for idx, ans in enumerate(raw_answers):
        norm = normalize_drop(ans)
        if not norm:
            continue
        counts[norm] += 1
        if norm not in first_raw:
            first_raw[norm] = ans
            first_idx[norm] = idx
    if not counts:
        return ""
    best_norm = max(counts.keys(), key=lambda k: (counts[k], -first_idx[k]))
    return first_raw[best_norm]


# ---------------------------------------------------------------------------
# 2. Prior Uncertainty P_0, Cal_40 Sensor Noise Calibration & Kalman Step
# ---------------------------------------------------------------------------


def select_modal_initial_ledger(
    sensor_reports: list[dict[str, Any]],
    seq_nlls: list[float],
) -> dict[str, Any]:
    """Select modal `y_exec`-valid initial ledger from `(L_0^(0), L_0^(1), L_0^(2))` and compute `P_0`."""
    m = len(sensor_reports)
    assert m >= 1 and len(seq_nlls) == m

    valid_norms: list[tuple[int, str, str]] = []
    for k, rep in enumerate(sensor_reports):
        ex = rep["y_exec"]
        if not ex["exec_schema_err"]:
            norm_a = normalize_drop(ex["exec_answer"])
            if norm_a:
                valid_norms.append((k, norm_a, ex["exec_answer"]))

    if not valid_norms:
        disagreement_d0 = 1.0
        chosen_idx = 0
        modal_answer = ""
    else:
        counts = Counter(norm_a for _, norm_a, _ in valid_norms)
        max_agree = max(counts.values())
        disagreement_d0 = 1.0 - (float(max_agree) / float(m))
        # Prefer modal answer; break ties by preferring primary low-temp k=0, then lowest NLL
        best_candidates = [
            (k, norm_a, raw_a) for k, norm_a, raw_a in valid_norms if counts[norm_a] == max_agree
        ]
        best_candidates.sort(key=lambda t: (0 if t[0] == 0 else 1, seq_nlls[t[0]]))
        chosen_idx, _, modal_answer = best_candidates[0]

    finite_nlls = [float(x) for x in seq_nlls if np.isfinite(x)]
    nll_std = float(np.std(finite_nlls)) if len(finite_nlls) >= 2 else 0.0
    nll_spread_term = 0.25 * min(1.0, nll_std / 0.50)

    p0 = float(np.clip(0.05 + 0.80 * disagreement_d0 + nll_spread_term, 0.05, 1.00))
    return {
        "chosen_idx": chosen_idx,
        "modal_exec_answer": modal_answer,
        "disagreement_d0": round(disagreement_d0, 6),
        "nll_std": round(nll_std, 6),
        "nll_spread_term": round(nll_spread_term, 6),
        "p0": round(p0, 6),
        "n_valid_initial_ledgers": len(valid_norms),
    }


def calibrate_kalman_params(
    cal_t0_records: list[dict[str, Any]],
    cal_tau_em_by_tau: dict[float, list[int]] | None = None,
    cal_tau_tokens_by_tau: dict[float, int] | None = None,
) -> dict[str, Any]:
    """Calibrate `(R_schema, R_ground, R_cover)` and `tau*` strictly on `Cal_40` records.

    Each entry in `cal_t0_records` has:
      - `is_correct_t0`: bool (`EM == 1` of `t = 0` `y_exec` answer on `Cal_40`)
      - `exec_schema_err`: bool
      - `ground_unverified`: bool
      - `cover_unaccounted`: bool
    """
    fa_ground = 0
    tc_ground = 0
    fa_cover = 0
    tc_cover = 0
    fa_schema = 0
    tc_schema = 0

    for rec in cal_t0_records:
        ok = bool(rec["is_correct_t0"])
        if rec.get("exec_schema_err", False):
            if ok:
                fa_schema += 1
            else:
                tc_schema += 1
        if rec.get("ground_unverified", False):
            if ok:
                fa_ground += 1
            else:
                tc_ground += 1
        if rec.get("cover_unaccounted", False):
            if ok:
                fa_cover += 1
            else:
                tc_cover += 1

    # Laplace-smoothed false-alarm-to-true-catch noise variance ratio
    r_ground = float(np.clip((fa_ground + 0.5) / (tc_ground + 0.5), 0.03, 20.0))
    r_cover = float(np.clip((fa_cover + 0.5) / (tc_cover + 0.5), 0.03, 20.0))

    tau_star = 0.35
    tau_grid_summary: dict[str, Any] = {}
    if cal_tau_em_by_tau:
        best_score: tuple[float, int, float] | None = None
        for tau in TAU_CANDIDATES:
            if tau not in cal_tau_em_by_tau:
                continue
            ems = cal_tau_em_by_tau[tau]
            mean_em = float(np.mean(ems)) if ems else 0.0
            toks = int((cal_tau_tokens_by_tau or {}).get(tau, 0))
            tau_grid_summary[f"{tau:.2f}"] = {
                "tau": tau,
                "cal40_em": round(mean_em, 6),
                "cal40_gen_tokens": toks,
            }
            # Maximize Cal_40 Exact Match; break ties by lower token spend then higher damping tau
            cand_key = (round(mean_em, 6), -toks, tau)
            if best_score is None or cand_key > best_score:
                best_score = cand_key
                tau_star = float(tau)

    return {
        "R_exec": R_EXEC,
        "R_schema": R_SCHEMA,
        "R_ground": round(r_ground, 6),
        "R_cover": round(r_cover, 6),
        "tau_star": tau_star,
        "Q_proc": Q_PROC,
        "inflated_P": INFLATED_P,
        "counts_on_cal40": {
            "n_records": len(cal_t0_records),
            "schema_false_alarms": fa_schema,
            "schema_true_catches": tc_schema,
            "ground_false_alarms": fa_ground,
            "ground_true_catches": tc_ground,
            "cover_false_alarms": fa_cover,
            "cover_true_catches": tc_cover,
        },
        "tau_grid_on_cal40": tau_grid_summary,
    }


def kalman_step(
    p_t: float,
    sensor_report: dict[str, Any],
    r_params: dict[str, float],
    tau_star: float,
    step_idx: int = 0,
    prev_exec_answer: str | None = None,
    curr_exec_answer: str | None = None,
    layer20_cosine_drift: float | None = None,
) -> dict[str, Any]:
    """Execute one calibrated Kalman-gain gating & covariance-update step.

    - Always applies `y_exec` deterministic answer override (`R_exec = 0 => K_exec = 1`).
    - Combines active alarms `s in {schema, ground, cover}` via precision summation:
        `R_eff = (sum_{s in active} R_s^{-1})^{-1}`, `K_t = P_t / (P_t + R_eff)`.
    - At `step_idx >= 1`, if innovation persists (`active` non-empty) while state stagnates
      (`normalize_drop(curr_exec_answer) == normalize_drop(prev_exec_answer)` OR
      `layer20_cosine_drift < 0.02`), triggers covariance inflation `P_t <- 0.85` BEFORE
      gating Turn 2 so decomposition reset can escape the local fixed point.
    """
    ex = sensor_report["y_exec"]
    gr = sensor_report["y_ground"]
    cv = sensor_report["y_cover"]

    r_map = {
        "schema": float(r_params.get("R_schema", R_SCHEMA)),
        "ground": float(r_params.get("R_ground", 0.5)),
        "cover": float(r_params.get("R_cover", 1.5)),
    }
    diag_map = {
        "schema": ex.get("diagnostic", ""),
        "ground": gr.get("diagnostic", ""),
        "cover": cv.get("diagnostic", ""),
    }

    active_sensors: list[str] = []
    if ex.get("exec_schema_err", False):
        active_sensors.append("schema")
    if gr.get("ground_unverified", False):
        active_sensors.append("ground")
    if cv.get("cover_unaccounted", False):
        active_sensors.append("cover")

    if not active_sensors:
        return {
            "active_sensors": [],
            "p_in": round(float(p_t), 6),
            "p_effective": round(float(p_t), 6),
            "covariance_inflated": False,
            "stagnation_detected": False,
            "r_eff": None,
            "k_gain": 0.0,
            "should_revise": False,
            "damped_alarm": False,
            "clearing_sensors": [],
            "clearing_diagnostics": [],
            "p_next": round(float(np.clip(p_t, 0.05, 1.0)), 6),
            "use_decomposition_reset": False,
        }

    stagnation_detected = False
    covariance_inflated = False
    p_eff = float(p_t)

    if step_idx >= 1:
        ans_same = (
            prev_exec_answer is not None
            and curr_exec_answer is not None
            and normalize_drop(curr_exec_answer) == normalize_drop(prev_exec_answer)
        )
        low_cos_drift = (
            layer20_cosine_drift is not None
            and float(layer20_cosine_drift) < COS_DRIFT_STAGNATION_THRESH
        )
        if ans_same or low_cos_drift:
            stagnation_detected = True
            p_eff = max(p_eff, INFLATED_P)
            covariance_inflated = True

    precision_sum = sum(1.0 / max(r_map[s], 1e-6) for s in active_sensors)
    r_eff = 1.0 / precision_sum
    k_gain = p_eff / (p_eff + r_eff)

    if k_gain < tau_star:
        return {
            "active_sensors": active_sensors,
            "p_in": round(float(p_t), 6),
            "p_effective": round(p_eff, 6),
            "covariance_inflated": covariance_inflated,
            "stagnation_detected": stagnation_detected,
            "r_eff": round(r_eff, 6),
            "k_gain": round(k_gain, 6),
            "should_revise": False,
            "damped_alarm": True,
            "clearing_sensors": [],
            "clearing_diagnostics": [],
            "p_next": round(p_eff, 6),
            "use_decomposition_reset": False,
        }

    # Filter to sensor innovations that individually clear `P_eff / (P_eff + R_s) >= tau_star`
    # (if combined precision cleared tau_star while no single sensor did, keep lowest-noise active sensor)
    clearing_sensors = [
        s for s in active_sensors if (p_eff / (p_eff + r_map[s])) >= tau_star
    ]
    if not clearing_sensors:
        best_s = min(active_sensors, key=lambda s: r_map[s])
        clearing_sensors = [best_s]

    clearing_diagnostics = [diag_map[s] for s in clearing_sensors if diag_map[s]]
    p_next = float(np.clip((1.0 - k_gain) * p_eff + Q_PROC, 0.05, 1.00))

    return {
        "active_sensors": active_sensors,
        "p_in": round(float(p_t), 6),
        "p_effective": round(p_eff, 6),
        "covariance_inflated": covariance_inflated,
        "stagnation_detected": stagnation_detected,
        "r_eff": round(r_eff, 6),
        "k_gain": round(k_gain, 6),
        "should_revise": True,
        "damped_alarm": False,
        "clearing_sensors": clearing_sensors,
        "clearing_diagnostics": clearing_diagnostics,
        "p_next": round(p_next, 6),
        "use_decomposition_reset": bool(covariance_inflated and step_idx >= 1),
    }


# ---------------------------------------------------------------------------
# 3. Matched-Budget Token Accounting & Pre-Registered Stage C Verdict Engine
# ---------------------------------------------------------------------------


def select_matched_budget_k_star(
    arm1_cum_gen_tokens_by_k: dict[int, int],
    closed_loop_gen_tokens_by_arm: dict[str, int],
) -> dict[str, Any]:
    """Find smallest `K*` such that `gen_tokens(Arm 1 @ K*) >= max(closed_loop_gen_tokens)`."""
    if not closed_loop_gen_tokens_by_arm:
        raise ValueError("closed_loop_gen_tokens_by_arm cannot be empty")
    heaviest_arm = max(closed_loop_gen_tokens_by_arm, key=lambda a: closed_loop_gen_tokens_by_arm[a])
    target_tokens = int(closed_loop_gen_tokens_by_arm[heaviest_arm])

    for k in sorted(arm1_cum_gen_tokens_by_k.keys()):
        if int(arm1_cum_gen_tokens_by_k[k]) >= target_tokens:
            return {
                "k_star": int(k),
                "arm1_gen_tokens_at_k_star": int(arm1_cum_gen_tokens_by_k[k]),
                "max_closed_loop_gen_tokens": target_tokens,
                "heaviest_closed_loop_arm": heaviest_arm,
                "budget_assertion_passed": True,
            }

    max_k = max(arm1_cum_gen_tokens_by_k.keys())
    raise AssertionError(
        f"Arm 1 even at K_max={max_k} ({arm1_cum_gen_tokens_by_k[max_k]} tokens) < "
        f"heaviest closed-loop arm `{heaviest_arm}` ({target_tokens} tokens)!"
    )


def summarize_arm_metrics(
    em_list: list[int],
    f1_list: list[float],
    arm0_em_list: list[int],
    prompt_tokens: int,
    gen_tokens: int,
    t0_init_em_list: list[int] | None = None,
    seed: int = SEED,
    n_boot: int = BOOTSTRAP_ITERS,
) -> dict[str, Any]:
    """Compute EM, F1, 1,000-bootstrap 95% CIs, `FAIL_0 -> PASS` recovery, and `PASS_0 -> FAIL` thrashing."""
    n = len(em_list)
    assert n > 0 and len(f1_list) == n and len(arm0_em_list) == n
    em_arr = np.asarray(em_list, dtype=np.float64)
    f1_arr = np.asarray(f1_list, dtype=np.float64)
    a0_arr = np.asarray(arm0_em_list, dtype=np.int64)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot_em = em_arr[idx].mean(axis=1)
    boot_f1 = f1_arr[idx].mean(axis=1)

    fail0_mask = a0_arr == 0
    pass0_mask = a0_arr == 1
    n_fail0 = int(fail0_mask.sum())
    n_pass0 = int(pass0_mask.sum())

    fail0_to_pass_cnt = int(((a0_arr == 0) & (em_arr == 1)).sum())
    pass0_to_fail_cnt = int(((a0_arr == 1) & (em_arr == 0)).sum())

    res: dict[str, Any] = {
        "n_items": n,
        "em": {
            "mean": round(float(em_arr.mean()), 6),
            "ci95_low": round(float(np.percentile(boot_em, 2.5)), 6),
            "ci95_high": round(float(np.percentile(boot_em, 97.5)), 6),
        },
        "f1": {
            "mean": round(float(f1_arr.mean()), 6),
            "ci95_low": round(float(np.percentile(boot_f1, 2.5)), 6),
            "ci95_high": round(float(np.percentile(boot_f1, 97.5)), 6),
        },
        "total_prompt_tokens": int(prompt_tokens),
        "total_gen_tokens": int(gen_tokens),
        "total_tokens": int(prompt_tokens + gen_tokens),
        "mean_gen_tokens_per_item": round(float(gen_tokens) / float(n), 2),
        "fail0_to_pass_recovery": {
            "recovered": fail0_to_pass_cnt,
            "total_fail0": n_fail0,
            "rate": round(fail0_to_pass_cnt / float(n_fail0), 6) if n_fail0 > 0 else 0.0,
        },
        "pass0_to_fail_thrashing": {
            "thrashed": pass0_to_fail_cnt,
            "total_pass0": n_pass0,
            "rate": round(pass0_to_fail_cnt / float(n_pass0), 6) if n_pass0 > 0 else 0.0,
        },
    }

    if t0_init_em_list is not None:
        t0_arr = np.asarray(t0_init_em_list, dtype=np.int64)
        n_t0_fail = int((t0_arr == 0).sum())
        n_t0_pass = int((t0_arr == 1).sum())
        loop_rec = int(((t0_arr == 0) & (em_arr == 1)).sum())
        loop_thrash = int(((t0_arr == 1) & (em_arr == 0)).sum())
        res["within_loop_t0_to_final"] = {
            "t0_em_mean": round(float(t0_arr.mean()), 6),
            "loop_recovered": loop_rec,
            "total_t0_fail": n_t0_fail,
            "loop_recovery_rate": round(loop_rec / float(n_t0_fail), 6) if n_t0_fail > 0 else 0.0,
            "loop_thrashed": loop_thrash,
            "total_t0_pass": n_t0_pass,
            "loop_thrashing_rate": round(loop_thrash / float(n_t0_pass), 6) if n_t0_pass > 0 else 0.0,
        }

    return res


def paired_bootstrap_em_diff(
    em_a: list[int],
    em_b: list[int],
    seed: int = SEED,
    n_boot: int = BOOTSTRAP_ITERS,
) -> dict[str, float]:
    arr_a = np.asarray(em_a, dtype=np.float64)
    arr_b = np.asarray(em_b, dtype=np.float64)
    diff = arr_a - arr_b
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    return {
        "delta_mean": round(float(diff.mean()), 6),
        "ci95_low": round(float(np.percentile(boot, 2.5)), 6),
        "ci95_high": round(float(np.percentile(boot, 97.5)), 6),
    }


def evaluate_stage_c_verdict(
    eval200_summaries: dict[str, dict[str, Any]],
    boundary60_summaries: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Apply exact pre-registered Stage C falsification gates on `N_eval = 200` & `Eval_Boundary_60`."""
    em200 = {k: float(v["em"]["mean"]) for k, v in eval200_summaries.items()}
    em60 = {k: float(v["em"]["mean"]) for k, v in boundary60_summaries.items()}

    best_cl_candidates_200 = ("Arm_2a_1pass", "Arm_2a_ens", "Arm_3")
    best_cl_arm_200 = max(best_cl_candidates_200, key=lambda k: em200[k])
    best_cl_em_200 = em200[best_cl_arm_200]
    best_cl_em_60 = max(em60[k] for k in best_cl_candidates_200)

    lift_vs_arm1_200 = best_cl_em_200 - em200["Arm_1_at_K_star"]
    lift_vs_arm0_60 = best_cl_em_60 - em60["Arm_0"]

    clears_kill_gate_1 = (lift_vs_arm1_200 >= 0.050 - 1e-9) and (lift_vs_arm0_60 >= 0.100 - 1e-9)

    arm3_minus_2b3 = em200["Arm_3"] - em200["Arm_2b_3init"]
    arm3_minus_2a_ens = em200["Arm_3"] - em200["Arm_2a_ens"]

    thrash_arm3_vs_arm0 = float(eval200_summaries["Arm_3"]["pass0_to_fail_thrashing"]["rate"])
    thrash_2b3_vs_arm0 = float(eval200_summaries["Arm_2b_3init"]["pass0_to_fail_thrashing"]["rate"])
    loop_thrash_arm3 = float(
        eval200_summaries["Arm_3"]
        .get("within_loop_t0_to_final", {})
        .get("loop_thrashing_rate", thrash_arm3_vs_arm0)
    )
    loop_thrash_2b3 = float(
        eval200_summaries["Arm_2b_3init"]
        .get("within_loop_t0_to_final", {})
        .get("loop_thrashing_rate", thrash_2b3_vs_arm0)
    )
    lower_thrashing = (thrash_arm3_vs_arm0 < thrash_2b3_vs_arm0) or (loop_thrash_arm3 < loop_thrash_2b3)

    clears_kill_gate_2 = (
        clears_kill_gate_1
        and (arm3_minus_2b3 >= 0.030 - 1e-9)
        and lower_thrashing
        and (arm3_minus_2a_ens >= 0.015 - 1e-9)
    )

    if not clears_kill_gate_1:
        verdict = "NO_GO_BITTER_LESSON_SAMPLING_WINS"
    elif not clears_kill_gate_2:
        verdict = "GO_EXACT_SYMBOLIC_ONLY_KILL_KALMAN_GAIN"
    else:
        verdict = "GO_KALMAN_GAIN_GATING_VALIDATED"

    return {
        "primary_verdict": verdict,
        "kill_gate_1_verifier_beats_matched_sampling": {
            "passed": bool(clears_kill_gate_1),
            "best_closed_loop_arm_eval200": best_cl_arm_200,
            "best_closed_loop_em_eval200": round(best_cl_em_200, 6),
            "arm1_k_star_em_eval200": round(em200["Arm_1_at_K_star"], 6),
            "lift_over_arm1_k_star_eval200": round(lift_vs_arm1_200, 6),
            "required_lift_eval200": 0.050,
            "best_closed_loop_em_boundary60": round(best_cl_em_60, 6),
            "arm0_em_boundary60": round(em60["Arm_0"], 6),
            "lift_over_arm0_boundary60": round(lift_vs_arm0_60, 6),
            "required_lift_boundary60": 0.100,
        },
        "kill_gate_2_kalman_beats_naive_and_symbolic_only": {
            "passed": bool(clears_kill_gate_2),
            "arm3_em_eval200": round(em200["Arm_3"], 6),
            "arm2b_3init_em_eval200": round(em200["Arm_2b_3init"], 6),
            "arm3_minus_arm2b_3init_em": round(arm3_minus_2b3, 6),
            "required_lift_over_arm2b_3init": 0.030,
            "arm2a_ens_em_eval200": round(em200["Arm_2a_ens"], 6),
            "arm3_minus_arm2a_ens_em": round(arm3_minus_2a_ens, 6),
            "required_lift_over_arm2a_ens": 0.015,
            "arm3_pass0_to_fail_rate": round(thrash_arm3_vs_arm0, 6),
            "arm2b_3init_pass0_to_fail_rate": round(thrash_2b3_vs_arm0, 6),
            "arm3_within_loop_thrash_rate": round(loop_thrash_arm3, 6),
            "arm2b_3init_within_loop_thrash_rate": round(loop_thrash_2b3, 6),
            "lower_thrashing_than_arm2b_3init": bool(lower_thrashing),
        },
    }
