#!/usr/bin/env python3
"""Action Parser, Grounding/Operation-F1 Evaluators, 1,000-Bootstrap CIs & Stage C Verdict Engine."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from stream01_compiler import CANVAS_H, CANVAS_W, SEED

BOOTSTRAP_ITERS = 1000

_ACTION_CALL_RE = re.compile(
    r"\b(CLICK|TYPE|SELECT|HOVER|PRESS|TAP)\s*\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)"
    r"(?:\s*,\s*(?:\"([^\"]*)\"|'([^']*)'|([^)]*?)))?\s*\)",
    flags=re.IGNORECASE,
)
_JSON_PT_RE = re.compile(
    r"(?:point_2d|point|coordinate|coords|click)\"?\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]",
    flags=re.IGNORECASE,
)
_BBOX_4_RE = re.compile(
    r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]"
)
_TUPLE_2_RE = re.compile(r"\(\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\)")


def _normalize_op_name(raw_op: str) -> str:
    up = str(raw_op or "").strip().upper()
    if up in ("CLICK", "HOVER", "TAP", "PRESS", "ENTER"):
        return "CLICK"
    if up in ("TYPE", "INPUT", "FILL"):
        return "TYPE"
    if up in ("SELECT", "CHOOSE", "OPTION"):
        return "SELECT"
    return "CLICK"


def parse_gui_action_output(
    raw_text: str,
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> dict[str, Any]:
    """Deterministically parse predicted `(x, y)` pixel coordinates and `(op, value)` from VLM text."""
    txt = str(raw_text or "").strip()
    m_call = _ACTION_CALL_RE.search(txt)
    if m_call:
        op = _normalize_op_name(m_call.group(1))
        px = float(m_call.group(2))
        py = float(m_call.group(3))
        val = (
            m_call.group(4)
            if m_call.group(4) is not None
            else (m_call.group(5) if m_call.group(5) is not None else (m_call.group(6) or ""))
        )
        val = str(val).strip().strip("\"'")
        px = max(0.0, min(float(canvas_w), px))
        py = max(0.0, min(float(canvas_h), py))
        return {"parsed_ok": True, "op": op, "x": round(px, 2), "y": round(py, 2), "value": val}

    # Detect explicit operation keyword if present alongside JSON/tuple coordinates
    op_guess = "CLICK"
    val_guess = ""
    if re.search(r"\bSELECT\b", txt, flags=re.IGNORECASE):
        op_guess = "SELECT"
    elif re.search(r"\bTYPE\b", txt, flags=re.IGNORECASE):
        op_guess = "TYPE"
    q_match = re.findall(r"\"([^\"]{1,80})\"|'([^']{1,80})'", txt)
    if op_guess in ("TYPE", "SELECT") and q_match:
        last_q = q_match[-1][0] or q_match[-1][1]
        if last_q.upper() not in ("CLICK", "TYPE", "SELECT", "POINT_2D", "ACTION"):
            val_guess = last_q.strip()

    m_jpt = _JSON_PT_RE.search(txt)
    if m_jpt:
        px = max(0.0, min(float(canvas_w), float(m_jpt.group(1))))
        py = max(0.0, min(float(canvas_h), float(m_jpt.group(2))))
        return {"parsed_ok": True, "op": op_guess, "x": round(px, 2), "y": round(py, 2), "value": val_guess}

    m_box = _BBOX_4_RE.search(txt)
    if m_box:
        x1, y1, x2, y2 = [float(m_box.group(k)) for k in range(1, 5)]
        px = max(0.0, min(float(canvas_w), 0.5 * (x1 + x2)))
        py = max(0.0, min(float(canvas_h), 0.5 * (y1 + y2)))
        return {"parsed_ok": True, "op": op_guess, "x": round(px, 2), "y": round(py, 2), "value": val_guess}

    m_tup = _TUPLE_2_RE.search(txt)
    if m_tup:
        px = max(0.0, min(float(canvas_w), float(m_tup.group(1))))
        py = max(0.0, min(float(canvas_h), float(m_tup.group(2))))
        return {"parsed_ok": True, "op": op_guess, "x": round(px, 2), "y": round(py, 2), "value": val_guess}

    nums = re.findall(r"\b(\d+(?:\.\d+)?)\b", txt)
    if len(nums) >= 2:
        px = max(0.0, min(float(canvas_w), float(nums[0])))
        py = max(0.0, min(float(canvas_h), float(nums[1])))
        return {"parsed_ok": True, "op": op_guess, "x": round(px, 2), "y": round(py, 2), "value": val_guess}

    return {"parsed_ok": False, "op": "NONE", "x": -1.0, "y": -1.0, "value": ""}


def score_click_grounding(
    pred_x: float,
    pred_y: float,
    gold_bbox_xyxy: list[float],
    canvas_w: int = CANVAS_W,
    canvas_h: int = CANVAS_H,
) -> dict[str, Any]:
    """Compute Point-in-BBox hit (`0/1`) and Euclidean pixel L2 distance to `bbox` center."""
    x1, y1, x2, y2 = [float(v) for v in gold_bbox_xyxy]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    if pred_x < 0.0 or pred_y < 0.0:
        diag = math.hypot(float(canvas_w), float(canvas_h))
        return {"hit": 0, "l2_error_px": round(diag, 3)}

    hit = int((x1 <= pred_x <= x2) and (y1 <= pred_y <= y2))
    l2 = math.hypot(pred_x - cx, pred_y - cy)
    return {"hit": hit, "l2_error_px": round(l2, 3)}


def _tokenize_op_val(op: str, val: str) -> list[str]:
    op_norm = _normalize_op_name(op).lower()
    if op_norm == "click":
        return ["click"]
    val_toks = re.findall(r"[a-z0-9]+", str(val or "").lower())
    return [op_norm, *val_toks]


def score_operation_f1(pred_op: str, pred_val: str, gold_op: str, gold_val: str) -> float:
    """Official Mind2Web token-level Operation F1 (`op` + value tokens)."""
    if str(pred_op).upper() == "NONE":
        return 0.0
    p_toks = _tokenize_op_val(pred_op, pred_val)
    g_toks = _tokenize_op_val(gold_op, gold_val)
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0

    from collections import Counter

    pc = Counter(p_toks)
    gc = Counter(g_toks)
    common = sum((pc & gc).values())
    if common == 0:
        return 0.0
    prec = common / float(len(p_toks))
    rec = common / float(len(g_toks))
    return round(2.0 * prec * rec / (prec + rec), 6)


def _bootstrap_mean_ci(values: list[float], seed: int = SEED, n_boot: int = BOOTSTRAP_ITERS) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    assert n > 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    return {
        "mean": round(float(arr.mean()), 6),
        "ci95_low": round(float(np.percentile(means, 2.5)), 6),
        "ci95_high": round(float(np.percentile(means, 97.5)), 6),
    }


def _bootstrap_median_ci(values: list[float], seed: int = SEED, n_boot: int = BOOTSTRAP_ITERS) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    assert n > 0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    meds = np.median(arr[idx], axis=1)
    return {
        "median": round(float(np.median(arr)), 3),
        "ci95_low": round(float(np.percentile(meds, 2.5)), 3),
        "ci95_high": round(float(np.percentile(meds, 97.5)), 3),
    }


def summarize_stream_arm(records: list[dict[str, Any]], seed: int = SEED) -> dict[str, Any]:
    """Summarize Cohort G (`ScreenSpot-v2`), Cohort M (`Mind2Web`), Combined, and Localized-Update telemetry."""
    coh_g = [r for r in records if r["cohort"] == "G"]
    coh_m = [r for r in records if r["cohort"] == "M"]
    localized = [r for r in records if r["is_localized_update"]]

    assert len(coh_g) > 0 and len(coh_m) > 0

    def _pack_subset(sub: list[dict[str, Any]], include_op_f1: bool = False) -> dict[str, Any]:
        hits = [float(r["hit"]) for r in sub]
        l2s = [float(r["l2_error_px"]) for r in sub]
        prefill = [float(r["llm_prefill_tokens_step"]) for r in sub]
        peak_kv = [int(r["peak_kv_tokens"]) for r in sub]
        lat_ms = [float(r["gpu_latency_ms_step"]) for r in sub]
        vit_ms = [float(r.get("vit_ms_step", 0.0)) for r in sub]
        llm_pf_ms = [float(r.get("llm_prefill_ms_step", 0.0)) for r in sub]
        llm_dec_ms = [float(r.get("llm_decode_ms_step", 0.0)) for r in sub]

        total_nu0 = sum(int(r["n_nu0_frames"]) for r in sub)
        total_fw = sum(int(r["n_false_wakeups"]) for r in sub)
        total_nu1 = sum(int(r["n_nu1_frames"]) for r in sub)
        total_miss = sum(int(r["n_missed_transitions"]) for r in sub)

        d_out: dict[str, Any] = {
            "n_steps": len(sub),
            "click_grounding_acc": _bootstrap_mean_ci(hits, seed=seed),
            "click_hit_count": int(sum(hits)),
            "pixel_l2_error": _bootstrap_median_ci(l2s, seed=seed),
            "false_wakeup_rate_nu0": round(total_fw / float(max(1, total_nu0)), 6),
            "false_wakeups_count": total_fw,
            "total_nu0_frames": total_nu0,
            "missed_transition_rate_nu1": round(total_miss / float(max(1, total_nu1)), 6),
            "missed_transitions_count": total_miss,
            "total_nu1_frames": total_nu1,
            "llm_prefill_tokens_per_step": _bootstrap_mean_ci(prefill, seed=seed),
            "total_llm_prefill_tokens": int(round(sum(prefill))),
            "peak_kv_cache_tokens_max": int(max(peak_kv)),
            "peak_kv_cache_tokens_mean": round(float(np.mean(peak_kv)), 1),
            "gpu_latency_ms_per_step": _bootstrap_mean_ci(lat_ms, seed=seed),
            "latency_breakdown_mean_ms": {
                "vit_ms": round(float(np.mean(vit_ms)), 2),
                "llm_prefill_ms": round(float(np.mean(llm_pf_ms)), 2),
                "llm_decode_ms": round(float(np.mean(llm_dec_ms)), 2),
                "total_ms": round(float(np.mean(lat_ms)), 2),
            },
        }
        if include_op_f1:
            op_f1s = [float(r["op_f1"]) for r in sub]
            d_out["operation_f1"] = _bootstrap_mean_ci(op_f1s, seed=seed)
        return d_out

    return {
        "combined_160": _pack_subset(records, include_op_f1=False),
        "cohort_g_screenspot_80": _pack_subset(coh_g, include_op_f1=False),
        "cohort_m_mind2web_80": _pack_subset(coh_m, include_op_f1=True),
        "localized_ui_updates": _pack_subset(localized, include_op_f1=False) if localized else None,
    }


def evaluate_stage_c_stream_verdict(arm_summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Apply exact pre-registered Stage C falsification gates across all 6 streaming arms."""
    c_acc = {k: float(v["combined_160"]["click_grounding_acc"]["mean"]) for k, v in arm_summaries.items()}
    c_tok = {k: float(v["combined_160"]["llm_prefill_tokens_per_step"]["mean"]) for k, v in arm_summaries.items()}
    c_lat = {k: float(v["combined_160"]["gpu_latency_ms_per_step"]["mean"]) for k, v in arm_summaries.items()}

    arm0_acc = c_acc["Arm_0"]
    arm1_acc = c_acc["Arm_1"]
    arm2_acc = c_acc["Arm_2"]
    arm4_acc = c_acc["Arm_4"]
    ref_ceiling_acc = max(arm0_acc, arm2_acc)

    drop_vs_arm0 = arm0_acc - arm4_acc
    drop_vs_arm2 = arm2_acc - arm4_acc
    max_drop_vs_0_or_2 = max(drop_vs_arm0, drop_vs_arm2)
    preserves_grounding_acc = max_drop_vs_0_or_2 <= (0.025 + 1e-9)

    lift_vs_arm1 = arm4_acc - arm1_acc
    beats_arm1_by_15pct = lift_vs_arm1 >= (0.150 - 1e-9)

    tok_ratio_vs_arm0 = c_tok["Arm_0"] / max(1.0, c_tok["Arm_4"])
    tok_ratio_vs_arm2 = c_tok["Arm_2"] / max(1.0, c_tok["Arm_4"])
    arm4_false_wakeup = float(arm_summaries["Arm_4"]["combined_160"]["false_wakeup_rate_nu0"])

    clears_macro_token_and_wakeup = (
        (tok_ratio_vs_arm0 >= 5.0 - 1e-9)
        and (tok_ratio_vs_arm2 >= 2.0 - 1e-9)
        and (arm4_false_wakeup <= 0.10 + 1e-9)
    )

    # Kill Gate 2 specifically evaluates Arm 4 vs Arm 4_fullframe on localized UI updates (`|D|/N_vis <= 0.45`)
    loc4 = arm_summaries["Arm_4"]["localized_ui_updates"] or arm_summaries["Arm_4"]["combined_160"]
    loc4_ff = arm_summaries["Arm_4_fullframe"]["localized_ui_updates"] or arm_summaries["Arm_4_fullframe"]["combined_160"]

    loc_tok_4 = float(loc4["llm_prefill_tokens_per_step"]["mean"])
    loc_tok_4ff = float(loc4_ff["llm_prefill_tokens_per_step"]["mean"])
    loc_lat_4 = float(loc4["gpu_latency_ms_per_step"]["mean"])
    loc_lat_4ff = float(loc4_ff["gpu_latency_ms_per_step"]["mean"])

    loc_tok_ratio_vs_4ff = loc_tok_4ff / max(1.0, loc_tok_4)
    loc_lat_speedup_vs_4ff = loc_lat_4ff / max(1e-3, loc_lat_4)

    all_tok_ratio_vs_4ff = c_tok["Arm_4_fullframe"] / max(1.0, c_tok["Arm_4"])
    all_lat_speedup_vs_4ff = c_lat["Arm_4_fullframe"] / max(1e-3, c_lat["Arm_4"])

    clears_inplace_kv_vs_4ff = (loc_tok_ratio_vs_4ff >= 1.40 - 1e-9) and (
        loc_lat_speedup_vs_4ff >= 1.25 - 1e-9
    )

    if not preserves_grounding_acc:
        verdict = "NO_GO_KV_DRIFT_BREAKS_GROUNDING"
    elif (not clears_inplace_kv_vs_4ff) and clears_macro_token_and_wakeup:
        verdict = "GO_INNOVATION_GATE_ONLY_KILL_INPLACE_KV"
    elif (
        preserves_grounding_acc
        and beats_arm1_by_15pct
        and clears_macro_token_and_wakeup
        and clears_inplace_kv_vs_4ff
    ):
        verdict = "GO_2D_KV_REGISTER_AND_INNOVATION_GATE_VALIDATED"
    else:
        verdict = "GO_INNOVATION_GATE_ONLY_KILL_INPLACE_KV"

    return {
        "primary_verdict": verdict,
        "kill_gate_1_kv_drift_grounding": {
            "passed_accuracy_preservation": bool(preserves_grounding_acc),
            "arm4_combined_acc": round(arm4_acc, 6),
            "arm0_combined_acc": round(arm0_acc, 6),
            "arm2_combined_acc": round(arm2_acc, 6),
            "ref_ceiling_acc": round(ref_ceiling_acc, 6),
            "drop_vs_arm0": round(drop_vs_arm0, 6),
            "drop_vs_arm2": round(drop_vs_arm2, 6),
            "max_drop_vs_arm0_or_arm2": round(max_drop_vs_0_or_2, 6),
            "max_allowed_drop": 0.025,
        },
        "coordinate_preservation_vs_arm1": {
            "passed_15pct_lift": bool(beats_arm1_by_15pct),
            "arm4_combined_acc": round(arm4_acc, 6),
            "arm1_combined_acc": round(arm1_acc, 6),
            "arm4_minus_arm1": round(lift_vs_arm1, 6),
            "required_lift": 0.150,
        },
        "macro_efficiency_and_wakeup_gate": {
            "passed": bool(clears_macro_token_and_wakeup),
            "prefill_token_reduction_vs_arm0": round(tok_ratio_vs_arm0, 4),
            "required_vs_arm0": 5.0,
            "prefill_token_reduction_vs_arm2": round(tok_ratio_vs_arm2, 4),
            "required_vs_arm2": 2.0,
            "arm4_false_wakeup_rate": round(arm4_false_wakeup, 6),
            "max_allowed_false_wakeup_rate": 0.10,
        },
        "kill_gate_2_inplace_kv_vs_arm4_fullframe_on_localized_updates": {
            "passed_inplace_kv_justification": bool(clears_inplace_kv_vs_4ff),
            "n_localized_steps": int(loc4["n_steps"]),
            "localized_prefill_token_reduction_vs_4ff": round(loc_tok_ratio_vs_4ff, 4),
            "required_token_reduction_vs_4ff": 1.40,
            "localized_gpu_latency_speedup_vs_4ff": round(loc_lat_speedup_vs_4ff, 4),
            "required_latency_speedup_vs_4ff": 1.25,
            "localized_arm4_prefill_tokens": round(loc_tok_4, 2),
            "localized_arm4_fullframe_prefill_tokens": round(loc_tok_4ff, 2),
            "localized_arm4_latency_ms": round(loc_lat_4, 2),
            "localized_arm4_fullframe_latency_ms": round(loc_lat_4ff, 2),
            "overall_160_token_reduction_vs_4ff": round(all_tok_ratio_vs_4ff, 4),
            "overall_160_latency_speedup_vs_4ff": round(all_lat_speedup_vs_4ff, 4),
        },
    }
