#!/usr/bin/env python3
"""Zero-Leakage Kalman-Gain + Metropolis Energy Controller & MBR-Exec Selector for Exp CL-02.

ARCHITECTURAL INVARIANT (Enforced by Gate A1 AST & Signature Audit):
This module operates strictly on observable sensor reports (`y_public`, `y_fuzz`, `y_spec`),
behavioral output signatures, and model token NLLs. Zero references to reference solutions
or hidden test suites exist anywhere in this file.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

PUBLIC_FAIL_PENALTY = 10000.0
R_PUBLIC = 0.0
Q_PROC = 0.05
INFLATED_P = 0.85
METROPOLIS_EPS = 1e-6
TAU_CANDIDATES = (0.15, 0.25, 0.35, 0.50)


# ---------------------------------------------------------------------------
# 1. Observable Sensor Energy & Metropolis Acceptance Gate
# ---------------------------------------------------------------------------


def compute_sensor_energy(sensor_rep: dict[str, Any], r_params: dict[str, float]) -> float:
    """Compute observable sensor energy:
    `E(C) = 10^4 * I[public_fail] + fuzz_fail_frac / R_fuzz + spec_fail_frac / R_spec`.
    """
    r_fuzz = max(float(r_params.get("R_fuzz", 0.5)), 1e-6)
    r_spec = max(float(r_params.get("R_spec", 1.5)), 1e-6)
    pub_term = PUBLIC_FAIL_PENALTY if bool(sensor_rep.get("public_fail", True)) else 0.0
    fuzz_term = float(sensor_rep.get("fuzz_fail_frac", 0.0)) / r_fuzz
    spec_term = float(sensor_rep.get("spec_fail_frac", 0.0)) / r_spec
    return float(pub_term + fuzz_term + spec_term)


def metropolis_accept(
    curr_energy: float,
    prop_energy: float,
    eps: float = METROPOLIS_EPS,
) -> bool:
    """Accept `C_{t+1}` over `C_t` iff `E(C_{t+1}) < E(C_t) - 1e-6`."""
    return bool(float(prop_energy) < float(curr_energy) - float(eps))


# ---------------------------------------------------------------------------
# 2. Behavioral Dispersion Prior P_0, Modal Initial Selection & MBR-Exec
# ---------------------------------------------------------------------------


def select_modal_code_candidate(
    sensor_reports: list[dict[str, Any]],
    mean_nlls: list[float],
) -> dict[str, Any]:
    """Select modal `y_public`-passing program by behavioral output cluster majority + lowest NLL."""
    m = len(sensor_reports)
    assert m >= 1 and len(mean_nlls) == m

    valid_clusters: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for k, rep in enumerate(sensor_reports):
        if not rep.get("public_fail", True):
            sig = tuple(rep.get("behavioral_sig", (f"<IDX_{k}>",)))
            valid_clusters[sig].append(k)

    n_valid = sum(len(v) for v in valid_clusters.values())
    if n_valid == 0:
        d0_func = 1.0
        max_cluster_size = 0
        # Start repair from primary low-temp candidate k=0
        chosen_idx = 0
    else:
        max_cluster_size = max(len(idxs) for idxs in valid_clusters.values())
        d0_func = 1.0 - (float(max_cluster_size) / float(m))
        # Among clusters achieving max_cluster_size, break ties by lowest min-NLL in cluster, then earliest index
        top_clusters = [
            idxs for idxs in valid_clusters.values() if len(idxs) == max_cluster_size
        ]
        top_clusters.sort(key=lambda idxs: (min(mean_nlls[i] for i in idxs), min(idxs)))
        winning_cluster = top_clusters[0]
        chosen_idx = min(winning_cluster, key=lambda i: (mean_nlls[i], i))

    finite_nlls = [float(x) for x in mean_nlls if np.isfinite(x)]
    nll_std = float(np.std(finite_nlls)) if len(finite_nlls) >= 2 else 0.0
    nll_spread_term = 0.25 * min(1.0, nll_std / 0.50)

    p0 = float(np.clip(0.05 + 0.80 * d0_func + nll_spread_term, 0.05, 1.00))
    return {
        "chosen_idx": int(chosen_idx),
        "n_public_valid": int(n_valid),
        "n_distinct_valid_clusters": len(valid_clusters),
        "max_valid_cluster_size": int(max_cluster_size),
        "d0_functional": round(d0_func, 6),
        "nll_std": round(nll_std, 6),
        "p0": round(p0, 6),
    }


def select_public_first_candidate(sensor_reports: list[dict[str, Any]]) -> int:
    """Standard execution-filtered retry (`Arm 1_PublicFirst@K`): first `y_public`-passing sample, else 0."""
    for idx, rep in enumerate(sensor_reports):
        if not rep.get("public_fail", True):
            return idx
    return 0


def select_mbr_exec_candidate(
    sensor_reports: list[dict[str, Any]],
    mean_nlls: list[float],
) -> int:
    """`Arm 1_MBR_Exec@K`: filter by `y_public`, cluster by functional output signature, pick largest cluster's lowest-NLL program."""
    assert len(sensor_reports) == len(mean_nlls) and len(sensor_reports) >= 1
    clusters: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for idx, rep in enumerate(sensor_reports):
        if not rep.get("public_fail", True):
            sig = tuple(rep.get("behavioral_sig", (f"<IDX_{idx}>",)))
            clusters[sig].append(idx)

    if not clusters:
        return int(min(range(len(mean_nlls)), key=lambda i: (mean_nlls[i], i)))

    max_sz = max(len(idxs) for idxs in clusters.values())
    top = [idxs for idxs in clusters.values() if len(idxs) == max_sz]
    top.sort(key=lambda idxs: (min(mean_nlls[i] for i in idxs), min(idxs)))
    win_cluster = top[0]
    return int(min(win_cluster, key=lambda i: (mean_nlls[i], i)))


# ---------------------------------------------------------------------------
# 3. Calibrated Kalman-Gain Gate & Non-Stationary Covariance Inflation
# ---------------------------------------------------------------------------


def kalman_code_step(
    p_t: float,
    d0_functional: float,
    curr_rep: dict[str, Any],
    r_params: dict[str, float],
    tau_star: float,
    step_idx: int = 0,
    prev_rep: dict[str, Any] | None = None,
    last_proposal_rep: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute one Kalman-gain gating step with non-stationary covariance inflation guard.

    - `y_public` failure (`R_public = 0`) ALWAYS triggers `K_t = 1.0` repair.
    - Non-stationary covariance inflation at `step_idx >= 1`: `P_1 <- 0.85` triggers ONLY when:
        (a) `public_fail` persists, OR
        (b) under `d0_functional > 0`, the active failure signature changed (`curr_sig != prev_sig`)
            or an unhandled runtime fuzz/public crash occurred (`curr.fuzz_fail` or rejected proposal crashed).
      NEVER inflates on an unchanged static `y_spec`-only disagreement!
    """
    r_fuzz = max(float(r_params.get("R_fuzz", 0.5)), 1e-6)
    r_spec = max(float(r_params.get("R_spec", 1.5)), 1e-6)

    pub_fail = bool(curr_rep.get("public_fail", False))
    fuzz_fail = bool(curr_rep.get("fuzz_fail", False))
    spec_fail = bool(curr_rep.get("spec_fail", False))

    active_sensors: list[str] = []
    if pub_fail:
        active_sensors.append("public")
    if fuzz_fail:
        active_sensors.append("fuzz")
    if spec_fail:
        active_sensors.append("spec")

    if not active_sensors:
        return {
            "active_sensors": [],
            "p_in": round(float(p_t), 6),
            "p_effective": round(float(p_t), 6),
            "covariance_inflated": False,
            "r_eff": None,
            "k_gain": 0.0,
            "should_revise": False,
            "damped_alarm": False,
            "clearing_sensors": [],
            "clearing_diagnostics": [],
            "p_next": round(float(np.clip(p_t, 0.05, 1.0)), 6),
            "use_reset_temp": False,
        }

    # Evaluate non-stationary covariance inflation at Turn 1 -> Turn 2
    covariance_inflated = False
    p_eff = float(p_t)
    if step_idx >= 1:
        prev_sig = prev_rep.get("failure_signature") if prev_rep is not None else None
        curr_sig = curr_rep.get("failure_signature")
        prev_fuzz = bool(prev_rep.get("fuzz_fail", False)) if prev_rep is not None else False
        prop_crashed = bool(
            last_proposal_rep is not None
            and (last_proposal_rep.get("public_fail", False) or last_proposal_rep.get("fuzz_fail", False))
        )
        static_spec_only = (
            (not pub_fail)
            and (not fuzz_fail)
            and (not prev_fuzz)
            and (not prop_crashed)
            and (prev_sig is not None and curr_sig == prev_sig)
        )
        if pub_fail:
            covariance_inflated = True
            p_eff = max(p_eff, INFLATED_P)
        elif (not static_spec_only) and (float(d0_functional) > 0.0) and (
            (prev_sig is not None and curr_sig != prev_sig) or fuzz_fail or prop_crashed
        ):
            covariance_inflated = True
            p_eff = max(p_eff, INFLATED_P)

    # Exact `y_public` failure (`R_public = 0 => K = 1.0`)
    if pub_fail:
        clearing_sensors = ["public"]
        clearing_diags = [curr_rep["public_diag"]] if curr_rep.get("public_diag") else []
        if fuzz_fail and (p_eff / (p_eff + r_fuzz)) >= tau_star:
            clearing_sensors.append("fuzz")
            clearing_diags.extend(curr_rep.get("fuzz_diags", []))
        if spec_fail and (p_eff / (p_eff + r_spec)) >= tau_star:
            clearing_sensors.append("spec")
            clearing_diags.extend(curr_rep.get("spec_diags", []))
        p_next = float(np.clip(Q_PROC, 0.05, 1.00))
        return {
            "active_sensors": active_sensors,
            "p_in": round(float(p_t), 6),
            "p_effective": round(p_eff, 6),
            "covariance_inflated": covariance_inflated,
            "r_eff": 0.0,
            "k_gain": 1.0,
            "should_revise": True,
            "damped_alarm": False,
            "clearing_sensors": clearing_sensors,
            "clearing_diagnostics": clearing_diags,
            "p_next": round(p_next, 6),
            "use_reset_temp": bool(covariance_inflated and step_idx >= 1),
        }

    # `y_public` passed: combine active noisy sensors `s in {fuzz, spec}` via precision summation
    r_map = {"fuzz": r_fuzz, "spec": r_spec}
    noisy_active = [s for s in ("fuzz", "spec") if s in active_sensors]
    precision_sum = sum(1.0 / r_map[s] for s in noisy_active)
    r_eff = 1.0 / precision_sum
    k_gain = p_eff / (p_eff + r_eff)

    if k_gain < tau_star:
        return {
            "active_sensors": active_sensors,
            "p_in": round(float(p_t), 6),
            "p_effective": round(p_eff, 6),
            "covariance_inflated": covariance_inflated,
            "r_eff": round(r_eff, 6),
            "k_gain": round(k_gain, 6),
            "should_revise": False,
            "damped_alarm": True,
            "clearing_sensors": [],
            "clearing_diagnostics": [],
            "p_next": round(p_eff, 6),
            "use_reset_temp": False,
        }

    clearing_sensors = [s for s in noisy_active if (p_eff / (p_eff + r_map[s])) >= tau_star]
    if not clearing_sensors:
        clearing_sensors = [min(noisy_active, key=lambda s: r_map[s])]

    clearing_diags = []
    if "fuzz" in clearing_sensors:
        clearing_diags.extend(curr_rep.get("fuzz_diags", []))
    if "spec" in clearing_sensors:
        clearing_diags.extend(curr_rep.get("spec_diags", []))

    p_next = float(np.clip((1.0 - k_gain) * p_eff + Q_PROC, 0.05, 1.00))
    return {
        "active_sensors": active_sensors,
        "p_in": round(float(p_t), 6),
        "p_effective": round(p_eff, 6),
        "covariance_inflated": covariance_inflated,
        "r_eff": round(r_eff, 6),
        "k_gain": round(k_gain, 6),
        "should_revise": True,
        "damped_alarm": False,
        "clearing_sensors": clearing_sensors,
        "clearing_diagnostics": clearing_diags,
        "p_next": round(p_next, 6),
        "use_reset_temp": bool(covariance_inflated and step_idx >= 1),
    }


# ---------------------------------------------------------------------------
# 4. Matched-Budget K* Selector (Including Blinded `y_spec` Token Budget!)
# ---------------------------------------------------------------------------


def select_matched_budget_k_star(
    arm1_cum_gen_tokens_by_k: dict[int, int],
    closed_loop_gen_tokens_by_arm: dict[str, int],
) -> dict[str, Any]:
    """Find smallest `K*` with `total_gen_tokens(Arm 1@K*) >= max(closed_loop_gen_tokens)`."""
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
                "closed_loop_budgets_all": {k_a: int(v_a) for k_a, v_a in closed_loop_gen_tokens_by_arm.items()},
                "budget_assertion_passed": True,
            }

    max_k = max(arm1_cum_gen_tokens_by_k.keys())
    raise AssertionError(
        f"Arm 1 even at K_max={max_k} ({arm1_cum_gen_tokens_by_k[max_k]}) < "
        f"heaviest closed-loop arm `{heaviest_arm}` ({target_tokens})!"
    )
