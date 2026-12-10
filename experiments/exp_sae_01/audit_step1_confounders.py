#!/usr/bin/env python3
"""Step 1 Local Zero-Spend ($0.00) CPU Confounder Audit for Exp SAE-01.

Audits whether `D_err` (0.8406 Macro AUROC at 2B, 0.8213 at 9B) and `S1`'s sub-random
AUROC (0.3198 at 2B, 0.2860 at 9B) in `Exp SAE-01` are confounded by:
  1. Monotonic chronological ordering (`y = 0` strictly at `n < n_inject` vs.
     `y = 1` strictly at `n >= n_inject`), and/or
  2. Crossing `Gemma-2`'s pretrained RoPE positional horizon (`max_position_embeddings = 8192`)
     right near `t_inject`.

Writes:
  - `experiments/exp_sae_01/step1_confounder_audit.json`
  - `experiments/exp_sae_01/step1_confounder_audit.md`
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
import torch
from transformers import AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
sys.path.insert(0, str(EXP_DIR))

from prepare_frozen_30 import is_root_cause_container, load_hf_token  # noqa: E402
from run_exp_sae_01_gpu import (  # noqa: E402
    BOOTSTRAP_ITERS,
    BOOTSTRAP_SEED,
    bootstrap_mean_ci,
    evaluate_trace_signals,
)

ROPE_HORIZON = 8192
FAULT_ORDER = ("cpu", "mem", "disk", "delay", "loss", "socket")


def quantiles_dict(vals: list[float] | np.ndarray, digits: int = 4) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    q0, q25, q50, q75, q100 = np.percentile(arr, [0, 25, 50, 75, 100])
    return {
        "min": round(float(q0), digits),
        "p25": round(float(q25), digits),
        "median": round(float(q50), digits),
        "p75": round(float(q75), digits),
        "max": round(float(q100), digits),
        "mean": round(float(np.mean(arr)), digits),
        "std": round(float(np.std(arr)), digits),
    }


def safe_corr(x: np.ndarray, y: np.ndarray) -> dict[str, float | None]:
    if np.std(x) < 1e-15 or np.std(y) < 1e-15:
        return {
            "pearson_r": None,
            "pearson_p": None,
            "spearman_rho": None,
            "spearman_p": None,
        }
    pr, pp = pearsonr(x, y)
    sr, sp = spearmanr(x, y)
    return {
        "pearson_r": round(float(pr), 6),
        "pearson_p": round(float(pp), 6),
        "spearman_rho": round(float(sr), 6),
        "spearman_p": round(float(sp), 6),
    }


def extract_lines_with_token_spans(
    input_ids_1d: torch.Tensor,
    y_primary: np.ndarray,
    y_any_onset: np.ndarray,
    burn_in_n: int,
    root_cause_service: str,
    tokenizer: Any,
) -> list[dict[str, Any]]:
    """Split `input_ids` into exact decoded log lines with 0-based token spans `[tok_start .. tok_end]`
    and window-endpoint `n` spans `[n_start .. n_end]` (`n = tok + 1`).
    """
    ids = input_ids_1d.tolist()
    seq_len = len(ids)
    tokens_str = tokenizer.convert_ids_to_tokens(ids)

    # Identify line boundaries on content tokens 1 .. seq_len - 1
    line_token_ranges: list[tuple[int, int]] = []
    cur_start = 1
    for t in range(1, seq_len):
        piece = tokens_str[t]
        if "\n" in piece or "<0x0A>" in piece:
            # If this token is purely newline(s), end content at t (include t so range covers full tokens)
            if t >= cur_start:
                line_token_ranges.append((cur_start, t))
            cur_start = t + 1
    if cur_start < seq_len:
        line_token_ranges.append((cur_start, seq_len - 1))

    out_lines: list[dict[str, Any]] = []
    for tok_s, tok_e in line_token_ranges:
        text = tokenizer.decode(ids[tok_s : tok_e + 1], skip_special_tokens=False).strip()
        if not text:
            continue
        parts = text.split(" ", 2)
        raw_ts = parts[0] if len(parts) >= 1 else ""
        raw_container = parts[1] if len(parts) >= 2 else ""
        raw_msg = parts[2] if len(parts) >= 3 else ""
        is_rc = is_root_cause_container(raw_container, root_cause_service)

        # Window indices n = tok + 1 for tokens inside [tok_s .. tok_e] with n >= burn_in_n
        n_s = tok_s + 1
        n_e = tok_e + 1
        w_lo = max(0, n_s - burn_in_n)
        w_hi = min(len(y_primary) - 1, n_e - burn_in_n)
        if w_hi >= w_lo:
            yp_slice = y_primary[w_lo : w_hi + 1]
            ya_slice = y_any_onset[w_lo : w_hi + 1]
            # Exclude trailing newline token if it bumped into next line's offset
            yp_maj = int(yp_slice[len(yp_slice) // 2])
            ya_maj = int(ya_slice[len(ya_slice) // 2])
        else:
            yp_maj = 0
            ya_maj = 0

        out_lines.append(
            {
                "tok_start": tok_s,
                "tok_end": tok_e,
                "n_start": n_s,
                "n_end": n_e,
                "raw_ts": raw_ts,
                "container": raw_container,
                "message": raw_msg,
                "full_line": text,
                "is_rc": is_rc,
                "y_primary": yp_maj,
                "y_any_onset": ya_maj,
            }
        )
    return out_lines


def classify_textual_shift(
    pre_lines: list[dict[str, Any]],
    post_lines: list[dict[str, Any]],
) -> dict[str, Any]:
    error_kw = (
        "error",
        "exception",
        "traceback",
        "timeout",
        "timed out",
        "fail",
        "refused",
        "warn",
        "500",
        "502",
        "503",
        "504",
        "panic",
        "fatal",
        "no space",
        "oom",
        "outofmemory",
        "eof",
        "reset by peer",
        "broken pipe",
        "unavailable",
        "ioexception",
        "sqlexception",
    )
    pre_text_l = " ".join(x["message"].lower() for x in pre_lines)
    post_text_l = " ".join(x["message"].lower() for x in post_lines)
    pre_hits = sorted({kw for kw in error_kw if kw in pre_text_l})
    post_hits = sorted({kw for kw in error_kw if kw in post_text_l})
    new_hits = sorted(set(post_hits) - set(pre_hits))
    return {
        "pre_error_keywords": pre_hits,
        "post_error_keywords": post_hits,
        "new_post_error_keywords": new_hits,
        "has_new_error_keywords": len(new_hits) > 0,
    }


def main() -> None:
    load_hf_token(REPO_ROOT)

    bundle = torch.load(EXP_DIR / "frozen_30_bundle.pt", map_location="cpu", weights_only=False)
    manifest = json.loads((EXP_DIR / "frozen_30_manifest.json").read_text(encoding="utf-8"))
    results = json.loads((EXP_DIR / "results.json").read_text(encoding="utf-8"))

    burn_in_n = int(bundle.get("burn_in_n", 64))
    traces: list[dict[str, Any]] = bundle["traces"]
    manifest_by_idx = {int(c["trace_idx"]): c for c in manifest["cases"]}
    assert len(traces) == 30

    # -----------------------------------------------------------------------
    # TASK 1: Positional & 8,192 RoPE-Horizon Alignment Audit
    # -----------------------------------------------------------------------
    per_trace_pos: list[dict[str, Any]] = []
    for tr in traces:
        t_idx = int(tr["trace_idx"])
        m_case = manifest_by_idx[t_idx]
        seq_len = int(tr["input_ids"].shape[0])
        yp = tr["y_primary"].numpy()
        ya = tr["y_any_onset"].numpy()
        hu = tr["has_uuid_or_hex"].numpy()

        # Window index n in [64 .. seq_len] (slice input_ids[n-5 : n], ending at 0-based token pos = n - 1)
        n_arr = np.arange(burn_in_n, seq_len + 1, dtype=np.int64)
        pos_id_arr = n_arr - 1  # 0-based Gemma-2 RoPE position_id in [63 .. seq_len - 1]

        # Exact first 0-based token index with ts >= t_inject:
        # Tokens 1 .. n_pre_tokens have ts < t_inject; token (1 + n_pre_tokens) is first token >= t_inject.
        n_pre_tokens = int(m_case["n_pre_tokens"])
        n_onset_any_tokens = int(m_case["n_onset_any_tokens"])
        tok_inject = 1 + n_pre_tokens
        tok_onset_end = n_pre_tokens + n_onset_any_tokens

        # Cross-verify against y_any_onset array
        ya1_w = np.nonzero(ya == 1)[0]
        assert len(ya1_w) > 0
        assert (burn_in_n - 1 + int(ya1_w[0])) == tok_inject, (
            f"Trace {t_idx}: ya1 first pos {burn_in_n - 1 + int(ya1_w[0])} != {tok_inject}"
        )
        assert (burn_in_n - 1 + int(ya1_w[-1])) == tok_onset_end, (
            f"Trace {t_idx}: ya1 last pos {burn_in_n - 1 + int(ya1_w[-1])} != {tok_onset_end}"
        )

        # Window-n index for first onset window is n_inject_win = tok_inject + 1
        n_inject_win = tok_inject + 1
        n_onset_end_win = tok_onset_end + 1

        y0_mask = yp == 0
        y1_mask = yp == 1
        ya0_mask = ya == 0
        ya1_mask = ya == 1
        masked_onset_other_svc = int(np.sum((ya == 1) & (yp == -1)))
        masked_post_60s = int(np.sum(ya == -1))

        n_y0 = int(np.sum(y0_mask))
        n_y1 = int(np.sum(y1_mask))
        n_ya0 = int(np.sum(ya0_mask))
        n_ya1 = int(np.sum(ya1_mask))
        assert n_y0 == n_ya0, "Pre-fault y=0 count must match between primary and secondary!"

        # Check monotonic separation: max(n[y==0]) < min(n[y==1])
        max_n_y0 = int(np.max(n_arr[y0_mask]))
        min_n_y1 = int(np.min(n_arr[y1_mask]))
        max_n_y1 = int(np.max(n_arr[y1_mask]))
        strictly_monotonic = max_n_y0 < min_n_y1

        # Fractions at n >= 8192 (and also 0-based position_id >= 8192 for completeness)
        frac_y0_ge_8192 = float(np.mean(n_arr[y0_mask] >= ROPE_HORIZON))
        frac_y1_ge_8192 = float(np.mean(n_arr[y1_mask] >= ROPE_HORIZON))
        frac_ya1_ge_8192 = float(np.mean(n_arr[ya1_mask] >= ROPE_HORIZON))

        frac_y0_pos_ge_8192 = float(np.mean(pos_id_arr[y0_mask] >= ROPE_HORIZON))
        frac_y1_pos_ge_8192 = float(np.mean(pos_id_arr[y1_mask] >= ROPE_HORIZON))

        p_y1 = n_y1 / float(n_y0 + n_y1)
        p_ya1 = n_ya1 / float(n_ya0 + n_ya1)

        per_trace_pos.append(
            {
                "trace_idx": t_idx,
                "dataset": tr["dataset"],
                "raw_case_name": tr["raw_case_name"],
                "root_cause_service": tr["root_cause_service"],
                "fault_type": tr["fault_type"],
                "seq_len": seq_len,
                "n_windows": len(yp),
                "n_inject": tok_inject,
                "n_onset_end": tok_onset_end,
                "n_inject_window_n": n_inject_win,
                "n_onset_end_window_n": n_onset_end_win,
                "n_y0": n_y0,
                "n_y1": n_y1,
                "n_y0_uuid": int(np.sum(y0_mask & hu)),
                "n_ya1": n_ya1,
                "n_masked_non_rc_in_onset": masked_onset_other_svc,
                "n_masked_post_60s": masked_post_60s,
                "p_y1": p_y1,
                "p_y_any_onset_1": p_ya1,
                "max_n_y0": max_n_y0,
                "min_n_y1": min_n_y1,
                "max_n_y1": max_n_y1,
                "strictly_monotonic_y0_lt_y1": strictly_monotonic,
                "frac_y0_n_ge_8192": frac_y0_ge_8192,
                "frac_y1_n_ge_8192": frac_y1_ge_8192,
                "frac_ya1_n_ge_8192": frac_ya1_ge_8192,
                "frac_y0_posid_ge_8192": frac_y0_pos_ge_8192,
                "frac_y1_posid_ge_8192": frac_y1_pos_ge_8192,
            }
        )

    task1_summary = {
        "gemma2_max_position_embeddings": ROPE_HORIZON,
        "gemma2_sliding_window": 4096,
        "gemma_scope_training_context_size": 1024,
        "label_masking_semantics": {
            "evaluated_windows": "Sliding 5-token suffixes input_ids[n-5 : n] for n in 64 .. seq_len (ending at 0-based token position end_tok = n - 1).",
            "primary_y": (
                "y = 0 for ts[end_tok] < t_inject; y = 1 for t_inject <= ts[end_tok] <= t_inject + 60s "
                "emitted by root_cause_service; y = -1 (MASKED OUT of PR-AUC and AUROC) for BOTH "
                "(i) non-root-cause tokens in [t_inject, t_inject + 60s] and (ii) all tokens > t_inject + 60s."
            ),
            "secondary_y_any_onset": (
                "y_any_onset = 0 for ts[end_tok] < t_inject; y_any_onset = 1 for t_inject <= ts[end_tok] <= t_inject + 60s "
                "(any service); y_any_onset = -1 (MASKED OUT) for all tokens > t_inject + 60s."
            ),
            "structural_consequence": (
                "In 30/30 traces, 100% of unmasked negatives (y = 0) lie at n < n_inject and 100% of positives "
                "(y = 1 and y_any_onset = 1) lie at n >= n_inject (max_n(y=0) < min_n(y=1) on all 30/30 traces)."
            ),
        },
        "base_rates": {
            "P_y1_primary": quantiles_dict([r["p_y1"] for r in per_trace_pos], 6),
            "P_y_any_onset_1": quantiles_dict([r["p_y_any_onset_1"] for r in per_trace_pos], 6),
            "mean_masked_non_rc_onset_windows": round(
                float(np.mean([r["n_masked_non_rc_in_onset"] for r in per_trace_pos])), 2
            ),
            "mean_masked_post_60s_windows": round(
                float(np.mean([r["n_masked_post_60s"] for r in per_trace_pos])), 2
            ),
        },
        "distributions": {
            "seq_len": quantiles_dict([r["seq_len"] for r in per_trace_pos], 2),
            "n_inject_tok0": quantiles_dict([r["n_inject"] for r in per_trace_pos], 2),
            "n_onset_end_tok0": quantiles_dict([r["n_onset_end"] for r in per_trace_pos], 2),
            "frac_y0_at_n_ge_8192": quantiles_dict(
                [r["frac_y0_n_ge_8192"] for r in per_trace_pos], 6
            ),
            "frac_y1_at_n_ge_8192": quantiles_dict(
                [r["frac_y1_n_ge_8192"] for r in per_trace_pos], 6
            ),
            "frac_y_any_onset_1_at_n_ge_8192": quantiles_dict(
                [r["frac_ya1_n_ge_8192"] for r in per_trace_pos], 6
            ),
        },
        "rope_8192_trace_counts": {
            "n_traces_total": 30,
            "strictly_monotonic_y0_before_y1": sum(
                1 for r in per_trace_pos if r["strictly_monotonic_y0_lt_y1"]
            ),
            "n_inject_tok0_ge_8192": sum(1 for r in per_trace_pos if r["n_inject"] >= ROPE_HORIZON),
            "n_inject_window_n_ge_8192": sum(
                1 for r in per_trace_pos if r["n_inject_window_n"] >= ROPE_HORIZON
            ),
            "y1_wholly_ge_8192": sum(1 for r in per_trace_pos if r["min_n_y1"] >= ROPE_HORIZON),
            "y1_straddles_8192": sum(
                1 for r in per_trace_pos if r["min_n_y1"] < ROPE_HORIZON <= r["max_n_y1"]
            ),
            "y1_straddles_or_exceeds_8192": sum(
                1 for r in per_trace_pos if r["max_n_y1"] >= ROPE_HORIZON
            ),
            "y1_wholly_below_8192": sum(1 for r in per_trace_pos if r["max_n_y1"] < ROPE_HORIZON),
            "any_y0_at_n_ge_8192": sum(1 for r in per_trace_pos if r["frac_y0_n_ge_8192"] > 0.0),
        },
    }

    # -----------------------------------------------------------------------
    # TASK 2: Zero-Model Positional Odometer Falsification Baselines
    # -----------------------------------------------------------------------
    odom_names = ("Odom_Linear", "Odom_Inverse", "Odom_RoPE8k")
    odom_per_trace: list[dict[str, dict[str, float]]] = []
    for tr in traces:
        seq_len = int(tr["input_ids"].shape[0])
        yp = tr["y_primary"].numpy()
        ya = tr["y_any_onset"].numpy()
        hu = tr["has_uuid_or_hex"].numpy()
        n_f = np.arange(burn_in_n, seq_len + 1, dtype=np.float64)
        odom_sigs = {
            "Odom_Linear": n_f,
            "Odom_Inverse": -n_f,
            "Odom_RoPE8k": np.maximum(0.0, n_f - float(ROPE_HORIZON)),
        }
        odom_per_trace.append(evaluate_trace_signals(odom_sigs, yp, ya, hu))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot_idx = rng.integers(0, len(traces), size=(BOOTSTRAP_ITERS, len(traces)))

    odom_macro: dict[str, dict[str, Any]] = {}
    for oname in odom_names:
        odom_macro[oname] = {
            "macro_pr_auc": bootstrap_mean_ci(
                np.array([m[oname]["pr_auc"] for m in odom_per_trace]), boot_idx
            ),
            "macro_auroc": bootstrap_mean_ci(
                np.array([m[oname]["auroc"] for m in odom_per_trace]), boot_idx
            ),
            "uuid_fpr_at_80r": bootstrap_mean_ci(
                np.array([m[oname]["uuid_fpr_at_80r"] for m in odom_per_trace]), boot_idx
            ),
            "any_onset_macro_pr_auc": bootstrap_mean_ci(
                np.array([m[oname]["any_onset_pr_auc"] for m in odom_per_trace]), boot_idx
            ),
            "any_onset_macro_auroc": bootstrap_mean_ci(
                np.array([m[oname]["any_onset_auroc"] for m in odom_per_trace]), boot_idx
            ),
        }

    # Build unified comparison table rows (Odometers + 2B + 9B)
    comparison_rows: list[dict[str, Any]] = []
    for oname in odom_names:
        om = odom_macro[oname]
        comparison_rows.append(
            {
                "group": "Zero-Model",
                "signal": oname,
                "macro_pr_auc": om["macro_pr_auc"],
                "macro_auroc": om["macro_auroc"],
                "uuid_fpr_at_80r": om["uuid_fpr_at_80r"],
                "any_onset_macro_pr_auc": om["any_onset_macro_pr_auc"],
                "any_onset_macro_auroc": om["any_onset_macro_auroc"],
            }
        )
    mm_saved = results["verdict"]["macro_metrics"]
    for sc in ("2B", "9B"):
        for sig in ("D_err", "B0", "B1", "S1", "S2"):
            sm = mm_saved[sc][sig]
            comparison_rows.append(
                {
                    "group": sc,
                    "signal": sig,
                    "macro_pr_auc": sm["macro_pr_auc"],
                    "macro_auroc": sm["macro_auroc"],
                    "uuid_fpr_at_80r": sm["uuid_fpr_at_80r"],
                    "any_onset_macro_pr_auc": sm["any_onset_macro_pr_auc"],
                    "any_onset_macro_auroc": sm["any_onset_macro_auroc"],
                }
            )

    # -----------------------------------------------------------------------
    # TASK 3: Per-Fault-Type Breakdown & Per-Trace Confounder Correlations
    # -----------------------------------------------------------------------
    csv_rows: list[dict[str, Any]] = []
    with (EXP_DIR / "per_trace_metrics.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            csv_rows.append(row)

    by_fault_metrics: dict[str, Any] = {}
    for ft in FAULT_ORDER:
        ft_trace_idxs = [r["trace_idx"] for r in per_trace_pos if r["fault_type"] == ft]
        ft_entry: dict[str, Any] = {"n_traces": len(ft_trace_idxs), "Zero-Model": {}, "2B": {}, "9B": {}}
        for oname in odom_names:
            ft_entry["Zero-Model"][oname] = {
                "macro_pr_auc": round(
                    float(np.mean([odom_per_trace[i][oname]["pr_auc"] for i in ft_trace_idxs])), 6
                ),
                "macro_auroc": round(
                    float(np.mean([odom_per_trace[i][oname]["auroc"] for i in ft_trace_idxs])), 6
                ),
                "any_onset_pr_auc": round(
                    float(
                        np.mean([odom_per_trace[i][oname]["any_onset_pr_auc"] for i in ft_trace_idxs])
                    ),
                    6,
                ),
            }
        for sc in ("2B", "9B"):
            for sig in ("D_err", "B0", "B1", "S1"):
                sub = [
                    r
                    for r in csv_rows
                    if r["scale"] == sc and r["fault_type"] == ft and r["signal"] == sig
                ]
                ft_entry[sc][sig] = {
                    "macro_pr_auc": round(float(np.mean([float(x["pr_auc"]) for x in sub])), 6),
                    "macro_auroc": round(float(np.mean([float(x["auroc"]) for x in sub])), 6),
                    "any_onset_pr_auc": round(
                        float(np.mean([float(x["any_onset_pr_auc"]) for x in sub])), 6
                    ),
                }
        by_fault_metrics[ft] = ft_entry

    # Correlations across N=30 traces
    n_inject_vec = np.array([r["n_inject"] for r in per_trace_pos], dtype=np.float64)
    frac_y1_8k_vec = np.array([r["frac_y1_n_ge_8192"] for r in per_trace_pos], dtype=np.float64)
    frac_y0_8k_vec = np.array([r["frac_y0_n_ge_8192"] for r in per_trace_pos], dtype=np.float64)
    prev_y1_vec = np.array([r["p_y1"] for r in per_trace_pos], dtype=np.float64)
    odom_rope_auroc_vec = np.array(
        [odom_per_trace[i]["Odom_RoPE8k"]["auroc"] for i in range(30)], dtype=np.float64
    )

    correlations: dict[str, Any] = {}
    for sc in ("2B", "9B"):
        sc_traces = results["per_scale_traces"][sc]
        derr_auroc = np.array([r["metrics"]["D_err"]["auroc"] for r in sc_traces], dtype=np.float64)
        derr_prauc = np.array([r["metrics"]["D_err"]["pr_auc"] for r in sc_traces], dtype=np.float64)
        s1_auroc = np.array([r["metrics"]["S1"]["auroc"] for r in sc_traces], dtype=np.float64)
        correlations[sc] = {
            "D_err_AUROC_vs_n_inject": safe_corr(derr_auroc, n_inject_vec),
            "D_err_AUROC_vs_frac_y1_ge_8192": safe_corr(derr_auroc, frac_y1_8k_vec),
            "D_err_AUROC_vs_frac_y0_ge_8192": safe_corr(derr_auroc, frac_y0_8k_vec),
            "D_err_AUROC_vs_P_y1": safe_corr(derr_auroc, prev_y1_vec),
            "D_err_AUROC_vs_Odom_RoPE8k_AUROC": safe_corr(derr_auroc, odom_rope_auroc_vec),
            "D_err_PRAUC_vs_n_inject": safe_corr(derr_prauc, n_inject_vec),
            "D_err_PRAUC_vs_frac_y1_ge_8192": safe_corr(derr_prauc, frac_y1_8k_vec),
            "D_err_PRAUC_vs_frac_y0_ge_8192": safe_corr(derr_prauc, frac_y0_8k_vec),
            "D_err_PRAUC_vs_P_y1": safe_corr(derr_prauc, prev_y1_vec),
            "S1_AUROC_vs_n_inject": safe_corr(s1_auroc, n_inject_vec),
        }

    # -----------------------------------------------------------------------
    # TASK 4: Decoded Log Content Sanity Check
    # -----------------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    sc_2b = results["per_scale_traces"]["2B"]
    sc_9b = results["per_scale_traces"]["9B"]
    ranked_2b = sorted(
        range(30), key=lambda i: float(sc_2b[i]["metrics"]["D_err"]["auroc"]), reverse=True
    )
    selected_indices: list[tuple[str, int]] = [
        ("Top-1 Highest 2B D_err AUROC", ranked_2b[0]),
        ("Top-2 Highest 2B D_err AUROC", ranked_2b[1]),
        ("Bottom-2 Lowest 2B D_err AUROC", ranked_2b[-2]),
        ("Bottom-1 Lowest 2B D_err AUROC", ranked_2b[-1]),
    ]
    sel_id_set = {idx for _, idx in selected_indices}
    if not any(per_trace_pos[idx]["fault_type"] in ("cpu", "delay") for idx in sel_id_set):
        # Include the highest-2B-D_err cpu/delay trace so cpu/delay is guaranteed inspected
        for idx in ranked_2b:
            if per_trace_pos[idx]["fault_type"] in ("cpu", "delay"):
                selected_indices.append(("Representative CPU/Delay Trace", idx))
                break

    decoded_inspections: list[dict[str, Any]] = []
    for role_label, t_idx in selected_indices:
        tr = traces[t_idx]
        pos_meta = per_trace_pos[t_idx]
        yp = tr["y_primary"].numpy()
        ya = tr["y_any_onset"].numpy()
        lines = extract_lines_with_token_spans(
            input_ids_1d=tr["input_ids"],
            y_primary=yp,
            y_any_onset=ya,
            burn_in_n=burn_in_n,
            root_cause_service=tr["root_cause_service"],
            tokenizer=tokenizer,
        )
        rc_pre = [ln for ln in lines if ln["is_rc"] and ln["y_primary"] == 0]
        rc_post = [ln for ln in lines if ln["is_rc"] and ln["y_primary"] == 1]

        pre_3 = rc_pre[-3:]
        post_3 = rc_post[:3]
        shift_diag = classify_textual_shift(pre_3, post_3)

        decoded_inspections.append(
            {
                "role": role_label,
                "trace_idx": t_idx,
                "raw_case_name": tr["raw_case_name"],
                "dataset": tr["dataset"],
                "root_cause_service": tr["root_cause_service"],
                "fault_type": tr["fault_type"],
                "seq_len": pos_meta["seq_len"],
                "n_inject": pos_meta["n_inject"],
                "frac_y0_n_ge_8192": round(pos_meta["frac_y0_n_ge_8192"], 4),
                "frac_y1_n_ge_8192": round(pos_meta["frac_y1_n_ge_8192"], 4),
                "2B_D_err_auroc": round(float(sc_2b[t_idx]["metrics"]["D_err"]["auroc"]), 4),
                "2B_D_err_pr_auc": round(float(sc_2b[t_idx]["metrics"]["D_err"]["pr_auc"]), 4),
                "9B_D_err_auroc": round(float(sc_9b[t_idx]["metrics"]["D_err"]["auroc"]), 4),
                "2B_B0_auroc": round(float(sc_2b[t_idx]["metrics"]["B0"]["auroc"]), 4),
                "Odom_RoPE8k_auroc": round(
                    float(odom_per_trace[t_idx]["Odom_RoPE8k"]["auroc"]), 4
                ),
                "Odom_RoPE8k_pr_auc": round(
                    float(odom_per_trace[t_idx]["Odom_RoPE8k"]["pr_auc"]), 4
                ),
                "n_rc_pre_lines_total": len(rc_pre),
                "n_rc_post_lines_total": len(rc_post),
                "pre_fault_rc_lines_just_before_inject": pre_3,
                "post_inject_rc_lines_in_onset": post_3,
                "textual_shift_check": shift_diag,
            }
        )

    # Full per-trace table joining position, Odom_RoPE8k, and 2B/9B D_err & S1
    per_trace_joined: list[dict[str, Any]] = []
    for i in range(30):
        pm = per_trace_pos[i]
        per_trace_joined.append(
            {
                "trace_idx": i,
                "raw_case_name": pm["raw_case_name"],
                "fault_type": pm["fault_type"],
                "seq_len": pm["seq_len"],
                "n_inject": pm["n_inject"],
                "min_n_y1": pm["min_n_y1"],
                "max_n_y1": pm["max_n_y1"],
                "p_y1": round(pm["p_y1"], 5),
                "frac_y0_ge_8192": round(pm["frac_y0_n_ge_8192"], 4),
                "frac_y1_ge_8192": round(pm["frac_y1_n_ge_8192"], 4),
                "Odom_RoPE8k_auroc": round(odom_per_trace[i]["Odom_RoPE8k"]["auroc"], 4),
                "Odom_RoPE8k_pr_auc": round(odom_per_trace[i]["Odom_RoPE8k"]["pr_auc"], 4),
                "2B_D_err_auroc": round(sc_2b[i]["metrics"]["D_err"]["auroc"], 4),
                "2B_D_err_pr_auc": round(sc_2b[i]["metrics"]["D_err"]["pr_auc"], 4),
                "9B_D_err_auroc": round(sc_9b[i]["metrics"]["D_err"]["auroc"], 4),
                "9B_D_err_pr_auc": round(sc_9b[i]["metrics"]["D_err"]["pr_auc"], 4),
                "2B_S1_auroc": round(sc_2b[i]["metrics"]["S1"]["auroc"], 4),
                "9B_S1_auroc": round(sc_9b[i]["metrics"]["S1"]["auroc"], 4),
            }
        )

    audit_payload = {
        "audit": "Exp SAE-01 — Step 1 Local CPU Confounder Audit",
        "gpu_spend_usd": 0.0,
        "task1_positional_and_rope_alignment": task1_summary,
        "task2_odometer_comparison": comparison_rows,
        "task3_by_fault_type": by_fault_metrics,
        "task3_correlations": correlations,
        "task4_decoded_log_inspections": decoded_inspections,
        "per_trace_joined": per_trace_joined,
    }

    json_out = EXP_DIR / "step1_confounder_audit.json"
    json_out.write_text(json.dumps(audit_payload, indent=2) + "\n", encoding="utf-8")

    # Render Markdown report
    md_lines = render_markdown(audit_payload)
    md_out = EXP_DIR / "step1_confounder_audit.md"
    md_out.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Wrote {json_out} ({json_out.stat().st_size} bytes)")
    print(f"Wrote {md_out} ({md_out.stat().st_size} bytes)")


def render_markdown(payload: dict[str, Any]) -> list[str]:
    t1 = payload["task1_positional_and_rope_alignment"]
    dist = t1["distributions"]
    cnt = t1["rope_8192_trace_counts"]
    br = t1["base_rates"]

    lines = [
        "# Exp SAE-01 — Step 1 Confounder Audit (`$0.00` Local CPU)",
        "",
        "## 1. Positional & `8,192` RoPE-Horizon Alignment (`frozen_30_bundle.pt`)",
        "",
        "### Label & Masking Semantics",
        f"- **Evaluated Windows**: {t1['label_masking_semantics']['evaluated_windows']}",
        f"- **Primary `y`**: {t1['label_masking_semantics']['primary_y']}",
        f"- **Secondary `y_any_onset`**: {t1['label_masking_semantics']['secondary_y_any_onset']}",
        f"- **Structural Consequence**: {t1['label_masking_semantics']['structural_consequence']}",
        f"- **Base Rates**: `P(y=1)` mean = `{br['P_y1_primary']['mean']:.4f}` (`min={br['P_y1_primary']['min']:.4f}`, `median={br['P_y1_primary']['median']:.4f}`, `max={br['P_y1_primary']['max']:.4f}`); `P(y_any_onset=1)` mean = `{br['P_y_any_onset_1']['mean']:.4f}` (`min={br['P_y_any_onset_1']['min']:.4f}`, `max={br['P_y_any_onset_1']['max']:.4f}`).",
        f"- **Gemma-2 Architecture Horizon**: `max_position_embeddings = {t1['gemma2_max_position_embeddings']}`, `sliding_window = {t1['gemma2_sliding_window']}` (Gemma Scope SAE training `context_size = {t1['gemma_scope_training_context_size']}`).",
        "",
        "### Positional Quantiles Across `N = 30` Traces",
        "",
        "| Metric | Min | P25 | Median | P75 | Max | Mean |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, key in [
        ("`seq_len`", "seq_len"),
        ("`n_inject` (first token `ts >= t_inject`)", "n_inject_tok0"),
        ("`n_onset_end` (last token in `[t_inject, t_inject+60s]`)", "n_onset_end_tok0"),
        ("Fraction of `y = 0` windows at `n >= 8192`", "frac_y0_at_n_ge_8192"),
        ("Fraction of `y = 1` windows at `n >= 8192`", "frac_y1_at_n_ge_8192"),
        ("Fraction of `y_any_onset = 1` windows at `n >= 8192`", "frac_y_any_onset_1_at_n_ge_8192"),
    ]:
        q = dist[key]
        lines.append(
            f"| {label} | {q['min']} | {q['p25']} | {q['median']} | {q['p75']} | {q['max']} | {q['mean']} |"
        )

    lines.extend(
        [
            "",
            "### `8,192` Boundary Counts (`out of 30`)",
            f"- Traces with strictly monotonic `max_n(y=0) < min_n(y=1)`: **`{cnt['strictly_monotonic_y0_before_y1']} / 30`**",
            f"- Traces with `n_inject >= 8192` (`0`-based token index): **`{cnt['n_inject_tok0_ge_8192']} / 30`** (window `n >= 8192`: **`{cnt['n_inject_window_n_ge_8192']} / 30`**)",
            f"- Traces where `y = 1` is wholly at `n >= 8192`: **`{cnt['y1_wholly_ge_8192']} / 30`**",
            f"- Traces where `y = 1` straddles `8192` (`min_n < 8192 <= max_n`): **`{cnt['y1_straddles_8192']} / 30`**",
            f"- Traces where `y = 1` straddles or exceeds `8192` (`max_n >= 8192`): **`{cnt['y1_straddles_or_exceeds_8192']} / 30`**",
            f"- Traces with ANY `y = 0` window at `n >= 8192`: **`{cnt['any_y0_at_n_ge_8192']} / 30`**",
            "",
            "## 2. Zero-Model Positional Odometers vs. `2B` & `9B` Signals",
            "",
            "| Group | Signal | Macro PR-AUC `[95% CI]` | Macro AUROC `[95% CI]` | `UUID_FPR@80R` `[95% CI]` | Any-Onset PR-AUC | Any-Onset AUROC |",
            "| :--- | :--- | :--- | :--- | :--- | ---: | ---: |",
        ]
    )
    for row in payload["task2_odometer_comparison"]:
        pr = row["macro_pr_auc"]
        roc = row["macro_auroc"]
        uf = row["uuid_fpr_at_80r"]
        apr = row["any_onset_macro_pr_auc"]["mean"]
        aroc = row["any_onset_macro_auroc"]["mean"]
        lines.append(
            f"| `{row['group']}` | `{row['signal']}` | "
            f"{pr['mean']:.4f} [{pr['ci95_low']:.4f}, {pr['ci95_high']:.4f}] | "
            f"{roc['mean']:.4f} [{roc['ci95_low']:.4f}, {roc['ci95_high']:.4f}] | "
            f"{uf['mean']:.4f} [{uf['ci95_low']:.4f}, {uf['ci95_high']:.4f}] | "
            f"{apr:.4f} | {aroc:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Per-Fault-Type Breakdown & Confounder Correlations",
            "",
            "| Fault Type (`N`) | Scale | `D_err` PR / ROC / AnyPR | `B0` PR / ROC / AnyPR | `B1` PR / ROC / AnyPR | `S1` PR / ROC / AnyPR | `Odom_RoPE8k` PR / ROC / AnyPR |",
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for ft in FAULT_ORDER:
        fobj = payload["task3_by_fault_type"][ft]
        n_ft = fobj["n_traces"]
        od = fobj["Zero-Model"]["Odom_RoPE8k"]
        od_s = f"{od['macro_pr_auc']:.3f} / {od['macro_auroc']:.3f} / {od['any_onset_pr_auc']:.3f}"
        for sc in ("2B", "9B"):
            def _f(sig: str) -> str:
                x = fobj[sc][sig]
                return f"{x['macro_pr_auc']:.3f} / {x['macro_auroc']:.3f} / {x['any_onset_pr_auc']:.3f}"
            lines.append(
                f"| `{ft}` (`{n_ft}`) | `{sc}` | {_f('D_err')} | {_f('B0')} | {_f('B1')} | {_f('S1')} | {od_s} |"
            )

    lines.extend(
        [
            "",
            "### Per-Trace Confounder Correlations (`N = 30`)",
            "",
            "| Scale | Pair | Pearson `r` (`p`) | Spearman `rho` (`p`) |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for sc in ("2B", "9B"):
        cobj = payload["task3_correlations"][sc]
        for k, v in cobj.items():
            pr_s = "const (N/A)" if v["pearson_r"] is None else f"{v['pearson_r']:+.4f} (p={v['pearson_p']:.4g})"
            sr_s = "const (N/A)" if v["spearman_rho"] is None else f"{v['spearman_rho']:+.4f} (p={v['spearman_p']:.4g})"
            lines.append(f"| `{sc}` | `{k}` | {pr_s} | {sr_s} |")

    lines.extend(["", "## 4. Decoded Log Content Sanity Check (`root_cause_service`)", ""])
    for item in payload["task4_decoded_log_inspections"]:
        lines.append(
            f"### {item['role']}: `{item['raw_case_name']}` (`fault={item['fault_type']}`, `rc={item['root_cause_service']}`)"
        )
        lines.append(
            f"- `seq_len={item['seq_len']}`, `n_inject={item['n_inject']}`, "
            f"`frac(y=0 at n>=8192)={item['frac_y0_n_ge_8192']:.4f}`, "
            f"`frac(y=1 at n>=8192)={item['frac_y1_n_ge_8192']:.4f}`"
        )
        lines.append(
            f"- `2B D_err`: AUROC=`{item['2B_D_err_auroc']:.4f}`, PR-AUC=`{item['2B_D_err_pr_auc']:.4f}` | "
            f"`9B D_err`: AUROC=`{item['9B_D_err_auroc']:.4f}` | "
            f"`2B B0`: AUROC=`{item['2B_B0_auroc']:.4f}` | "
            f"`Odom_RoPE8k`: AUROC=`{item['Odom_RoPE8k_auroc']:.4f}`, PR-AUC=`{item['Odom_RoPE8k_pr_auc']:.4f}`"
        )
        lines.append(
            f"- Textual keyword check: `pre={item['textual_shift_check']['pre_error_keywords']}`, "
            f"`post={item['textual_shift_check']['post_error_keywords']}`, "
            f"`new_post={item['textual_shift_check']['new_post_error_keywords']}`"
        )
        lines.append("- **Pre-fault (`y = 0`) `root_cause_service` lines just before `t_inject`**:")
        for ln in item["pre_fault_rc_lines_just_before_inject"]:
            lines.append(f"  - `[tok {ln['tok_start']}..{ln['tok_end']}]` `{ln['full_line'][:240]}`")
        lines.append("- **Post-inject (`y = 1`) `root_cause_service` lines in `[t_inject, t_inject + 60s]`**:")
        for ln in item["post_inject_rc_lines_in_onset"]:
            lines.append(f"  - `[tok {ln['tok_start']}..{ln['tok_end']}]` `{ln['full_line'][:240]}`")
        lines.append("")

    return lines


if __name__ == "__main__":
    main()
