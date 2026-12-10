#!/usr/bin/env python3
"""Exp SAE-03 GPU Runner & Pre-Locked Directional Verdict Evaluator (`NJU-LINK/CodeTraceBench`).

Instrument kept 100% invariant from `Exp SAE-01` & `Exp SAE-02` (zero checkpoint shopping):
  - Scale 2B: `google/gemma-2-2b` + SAELens `gemma-scope-2b-pt-res-canonical`
              (`layer_12/width_16k/canonical`)
  - Scale 9B: `google/gemma-2-9b` + SAELens `gemma-scope-9b-pt-res-canonical`
              (`layer_20/width_16k/canonical`)

Two Pre-Registered Counterfactual Step-Matched Cohorts (`512 <= L_i <= 1,024` tokens, `100% <= 1,024`):
  - Cohort A — Active Derailment (`N_inc = 60` pairs, `incorrect_step_ids` vs `clean`, pre-locked `+score`)
  - Cohort B — Loop / Stagnation GPS (`N_unu = 60` pairs, `unuseful_step_ids` vs `clean`, pre-locked `-score`
    novelty deficit for novelty/anomaly signals and `+B_ngram_rep` for 3-gram repetition overlap)
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

WINDOW_LEN = 5
ROLLING_W = 256
MIN_WARM_N = ROLLING_W + WINDOW_LEN + 1  # 262: n - 261 >= 1 (excludes <bos> at index 0)
BOOTSTRAP_ITERS = 1000
BOOTSTRAP_SEED = 20261210

LEXICAL_SIGNALS = ("B_err_kw", "B_lex_roll", "B_ngram_rep")
MODEL_SIGNALS = (
    "B0",
    "B1_roll",
    "S1_roll",
    "S1_roll_l1",
    "S2_roll",
    "D_err",
)
ALL_SCORED_SIGNALS = LEXICAL_SIGNALS + MODEL_SIGNALS

SCALE_SPECS = (
    {
        "scale": "2B",
        "model_id": "google/gemma-2-2b",
        "sae_release": "gemma-scope-2b-pt-res-canonical",
        "sae_id": "layer_12/width_16k/canonical",
        "layer_idx": 12,
    },
    {
        "scale": "9B",
        "model_id": "google/gemma-2-9b",
        "sae_release": "gemma-scope-9b-pt-res-canonical",
        "sae_id": "layer_20/width_16k/canonical",
        "layer_idx": 20,
    },
)


class _EarlyExitTargetLayer(Exception):
    """Halt base model forward immediately after target layer during batched isolated S2_roll."""


# ---------------------------------------------------------------------------
# Stationary Rolling Tensor Signal Kernels (`shape [T + 1]`, indexed by `n`)
# ---------------------------------------------------------------------------


def compute_b0_full(
    token_nll_bits: torch.Tensor,
    min_n: int = MIN_WARM_N,
    window_len: int = WINDOW_LEN,
) -> np.ndarray:
    """`B0[n] = max_{t in [n-5 : n)} (-log2 P(x_t | x_{<t}))` for `n in min_n .. T`."""
    t_len = int(token_nll_bits.shape[0])
    out = np.full(t_len + 1, np.nan, dtype=np.float64)
    if t_len < min_n:
        return out
    wins = token_nll_bits.float().unfold(0, window_len, 1)[min_n - window_len : t_len - window_len + 1]
    out[min_n : t_len + 1] = wins.max(dim=-1).values.detach().cpu().numpy().astype(np.float64)
    return out


def compute_b1_roll_full(
    h: torch.Tensor,
    rolling_w: int = ROLLING_W,
    min_n: int = MIN_WARM_N,
    window_len: int = WINDOW_LEN,
) -> np.ndarray:
    """`B1_roll[n] = max_{t in [n-5 : n)} (1 - cos(h_t, mean(h[n - 261 : n - 5])))` in `float32`."""
    t_len, d_model = h.shape
    b1_roll = np.full(t_len + 1, np.nan, dtype=np.float64)
    if t_len < min_n:
        return b1_roll

    assert min_n >= rolling_w + window_len + 1
    csum = torch.zeros((t_len + 1, d_model), device=h.device, dtype=torch.float64)
    csum[1:] = torch.cumsum(h.to(torch.float64), dim=0)

    n_vals = torch.arange(min_n, t_len + 1, device=h.device, dtype=torch.long)
    ref_end = n_vals - window_len  # n - 5
    ref_start = ref_end - rolling_w  # n - 261 >= 1
    mu_roll = ((csum[ref_end] - csum[ref_start]) / float(rolling_w)).to(torch.float32)

    h_f32 = h.to(torch.float32)
    h_wins = h_f32.unfold(0, window_len, 1).permute(0, 2, 1)[
        min_n - window_len : t_len - window_len + 1
    ]
    hw_norm = F.normalize(h_wins, p=2.0, dim=-1, eps=1e-12)
    mu_roll_norm = F.normalize(mu_roll, p=2.0, dim=-1, eps=1e-12)
    cos_roll = (hw_norm * mu_roll_norm.unsqueeze(1)).sum(dim=-1)
    b1_roll[min_n : t_len + 1] = (
        (1.0 - cos_roll).max(dim=-1).values.detach().cpu().numpy().astype(np.float64)
    )
    return b1_roll


def compute_s1_roll_and_derr_full(
    h: torch.Tensor,
    sae: Any,
    rolling_w: int = ROLLING_W,
    min_n: int = MIN_WARM_N,
    window_len: int = WINDOW_LEN,
    sae_chunk_size: int = 1024,
) -> dict[str, np.ndarray]:
    """Compute `S1_roll`, `S1_roll_l1`, and `D_err` (`shape [T + 1]`, `T <= 1024`)."""
    t_len, _d_model = h.shape
    nan_arr = lambda: np.full(t_len + 1, np.nan, dtype=np.float64)
    out = {
        "S1_roll": nan_arr(),
        "S1_roll_l1": nan_arr(),
        "D_err": nan_arr(),
    }
    if t_len < min_n:
        return out

    device = h.device
    sae_dtype = sae.W_enc.dtype
    d_sae = int(sae.W_dec.shape[0])
    dec_norm = torch.linalg.vector_norm(sae.W_dec.to(torch.float32), dim=-1)

    active_all = torch.zeros((t_len, d_sae), device=device, dtype=torch.bool)
    jump_all = torch.zeros((t_len, d_sae), device=device, dtype=torch.float32)
    rel_err_tok = torch.zeros(t_len, device=device, dtype=torch.float32)

    with torch.no_grad():
        for s in range(0, t_len, sae_chunk_size):
            e = min(t_len, s + sae_chunk_size)
            h_chunk_f32 = h[s:e].to(torch.float32)
            z_chunk = sae.encode(h_chunk_f32.to(sae_dtype)).to(torch.float32)
            h_hat = sae.decode(z_chunk.to(sae_dtype)).to(torch.float32)

            h_norm = torch.linalg.vector_norm(h_chunk_f32, dim=-1).clamp_min(1e-12)
            diff_norm = torch.linalg.vector_norm(h_chunk_f32 - h_hat, dim=-1)
            rel_err_tok[s:e] = diff_norm / h_norm

            active_all[s:e] = z_chunk > 0.0
            jump_all[s:e] = (z_chunk * dec_norm.unsqueeze(0)) / h_norm.unsqueeze(1)

        d_wins = rel_err_tok.unfold(0, window_len, 1)[min_n - window_len : t_len - window_len + 1]
        out["D_err"][min_n : t_len + 1] = (
            d_wins.max(dim=-1).values.detach().cpu().numpy().astype(np.float64)
        )

        csum_act = torch.zeros((t_len + 1, d_sae), device=device, dtype=torch.int32)
        csum_act[1:] = torch.cumsum(active_all.to(torch.int32), dim=0)

        n_w = t_len - min_n + 1
        s1_roll_arr = np.zeros(n_w, dtype=np.float64)
        s1_roll_l1_arr = np.zeros(n_w, dtype=np.float64)

        for ws in range(0, n_w, 256):
            we = min(n_w, ws + 256)
            n_start = min_n + ws
            n_end = min_n + we - 1
            n_idx = torch.arange(n_start, n_end + 1, device=device, dtype=torch.long)

            win_act = (csum_act[n_idx] - csum_act[n_idx - window_len]) > 0
            seen_roll = (
                csum_act[n_idx - window_len] - csum_act[n_idx - window_len - rolling_w]
            ) > 0
            novel_roll = win_act & (~seen_roll)

            j_slice = jump_all[n_start - window_len : n_end]
            win_max_j = j_slice.unfold(0, window_len, 1).max(dim=-1).values

            s1_roll_arr[ws:we] = novel_roll.sum(dim=-1).detach().cpu().numpy().astype(np.float64)
            s1_roll_l1_arr[ws:we] = (
                (win_max_j * novel_roll.to(torch.float32))
                .sum(dim=-1)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )

    out["S1_roll"][min_n : t_len + 1] = s1_roll_arr
    out["S1_roll_l1"][min_n : t_len + 1] = s1_roll_l1_arr
    return out


def compute_s2_roll_from_iso_active(
    iso_active_by_m: torch.Tensor,
    t_len: int,
    rolling_w: int = ROLLING_W,
    min_n: int = MIN_WARM_N,
    window_len: int = WINDOW_LEN,
) -> np.ndarray:
    """Compute `S2_roll[n]` (`shape [T + 1]`) vs. rolling 256-token isolated bitmask."""
    out = np.full(t_len + 1, np.nan, dtype=np.float64)
    if t_len < min_n:
        return out
    assert iso_active_by_m.shape[0] == t_len + 1
    device = iso_active_by_m.device
    d_sae = int(iso_active_by_m.shape[1])

    csum_iso = torch.zeros((t_len + 2, d_sae), device=device, dtype=torch.int32)
    csum_iso[1:] = torch.cumsum(iso_active_by_m.to(torch.int32), dim=0)

    n_vals = torch.arange(min_n, t_len + 1, device=device, dtype=torch.long)
    s2_vals = np.zeros(int(n_vals.shape[0]), dtype=np.float64)
    for ws in range(0, int(n_vals.shape[0]), 512):
        we = min(int(n_vals.shape[0]), ws + 512)
        nc = n_vals[ws:we]
        seen_iso_roll = (csum_iso[nc - window_len + 1] - csum_iso[nc - rolling_w]) > 0
        act_c = iso_active_by_m[nc]
        s2_vals[ws:we] = (
            (act_c & (~seen_iso_roll)).sum(dim=-1).detach().cpu().numpy().astype(np.float64)
        )

    out[min_n : t_len + 1] = s2_vals
    return out


def forward_full_sequence(
    model: Any,
    input_ids_1d: torch.Tensor,
    layer_idx: int,
    logits_chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single causal forward returning `(token_nll_bits [T], h_layer [T, d_model])`."""
    device = next(model.parameters()).device
    ids = input_ids_1d.to(device=device, dtype=torch.long).unsqueeze(0)
    t_len = int(ids.shape[1])

    backbone = getattr(model, "model", model)
    layers = backbone.layers
    captured: dict[str, torch.Tensor] = {}

    def _capture_hook(_mod: Any, _inp: Any, out: Any) -> None:
        h_out = out[0] if isinstance(out, tuple) else out
        captured["h"] = h_out[0].detach()

    handle = layers[layer_idx].register_forward_hook(_capture_hook)
    try:
        with torch.no_grad():
            base_out = backbone(input_ids=ids, use_cache=False)
            last_hidden = base_out.last_hidden_state[0]

            token_nll_bits = torch.zeros(t_len, device=device, dtype=torch.float32)
            softcap = getattr(model.config, "final_logit_softcapping", None)
            ln2 = math.log(2.0)
            for s in range(0, t_len - 1, logits_chunk_size):
                e = min(t_len - 1, s + logits_chunk_size)
                logits = model.lm_head(last_hidden[s:e])
                if softcap is not None:
                    logits = torch.tanh(logits / float(softcap)) * float(softcap)
                targets = ids[0, s + 1 : e + 1]
                nll_nats = F.cross_entropy(logits.float(), targets, reduction="none")
                token_nll_bits[s + 1 : e + 1] = nll_nats / ln2
    finally:
        handle.remove()

    return token_nll_bits, captured["h"]


def forward_isolated_windows_s2_roll(
    model: Any,
    sae: Any,
    input_ids_1d: torch.Tensor,
    layer_idx: int,
    bos_token_id: int = 2,
    rolling_w: int = ROLLING_W,
    min_n: int = MIN_WARM_N,
    window_len: int = WINDOW_LEN,
    batch_size: int = 1024,
) -> np.ndarray:
    """Batched isolated 5-token windows through base model up to `layer_idx` + `sae`."""
    device = next(model.parameters()).device
    ids = input_ids_1d.to(device=device, dtype=torch.long)
    t_len = int(ids.shape[0])
    if t_len < min_n:
        return np.full(t_len + 1, np.nan, dtype=np.float64)

    d_sae = int(sae.W_dec.shape[0])
    sae_dtype = sae.W_enc.dtype

    content_wins = ids[1:].unfold(0, window_len, 1)
    n_iso = int(content_wins.shape[0])
    bos_col = torch.full((n_iso, 1), int(bos_token_id), device=device, dtype=torch.long)
    iso_inputs = torch.cat([bos_col, content_wins], dim=1)

    iso_active_by_m = torch.zeros((t_len + 1, d_sae), device=device, dtype=torch.bool)

    backbone = getattr(model, "model", model)
    layers = backbone.layers
    captured: dict[str, torch.Tensor] = {}

    def _capture_hook(_mod: Any, _inp: Any, out: Any) -> None:
        h_out = out[0] if isinstance(out, tuple) else out
        captured["h_batch"] = h_out.detach()

    def _stop_pre_hook(_mod: Any, _inp: Any) -> None:
        raise _EarlyExitTargetLayer()

    h1 = layers[layer_idx].register_forward_hook(_capture_hook)
    h2 = (
        layers[layer_idx + 1].register_forward_pre_hook(_stop_pre_hook)
        if (layer_idx + 1) < len(layers)
        else None
    )
    try:
        with torch.no_grad():
            for bs in range(0, n_iso, batch_size):
                be = min(n_iso, bs + batch_size)
                batch_ids = iso_inputs[bs:be]
                try:
                    backbone(input_ids=batch_ids, use_cache=False)
                except _EarlyExitTargetLayer:
                    pass
                h_win5 = captured["h_batch"][:, 1 : 1 + window_len, :].to(sae_dtype)
                z_iso = sae.encode(h_win5)
                iso_active_by_m[6 + bs : 6 + be] = (z_iso > 0).any(dim=1)
                del captured["h_batch"], h_win5, z_iso
    finally:
        h1.remove()
        if h2 is not None:
            h2.remove()

    return compute_s2_roll_from_iso_active(
        iso_active_by_m,
        t_len=t_len,
        rolling_w=rolling_w,
        min_n=min_n,
        window_len=window_len,
    )


# ---------------------------------------------------------------------------
# Span Aggregation, Directional Pair Metrics & Pre-Registered Verdict Gates
# ---------------------------------------------------------------------------


def agg_span(arr: np.ndarray, abs_start: int, abs_end: int, mode: str = "mean") -> float:
    vals = arr[abs_start + 1 : abs_end + 1]
    assert len(vals) == (abs_end - abs_start) and len(vals) >= 1
    assert np.all(np.isfinite(vals)), f"NaN in window slice [{abs_start+1}:{abs_end+1}]"
    if mode == "mean":
        return float(np.mean(vals))
    if mode == "max":
        return float(np.max(vals))
    raise ValueError(f"Unknown agg mode: {mode}")


def compute_pair_metrics_from_scores(
    fail_scores: np.ndarray,
    pass_scores: np.ndarray,
) -> dict[str, float]:
    assert len(fail_scores) == len(pass_scores) and len(fail_scores) > 0
    diffs = fail_scores - pass_scores
    win_rate = float(np.mean(diffs > 0.0) + 0.5 * np.mean(diffs == 0.0))
    y_true = np.concatenate(
        [np.ones(len(fail_scores), dtype=np.int32), np.zeros(len(pass_scores), dtype=np.int32)]
    )
    y_score = np.concatenate([fail_scores, pass_scores])
    auroc = float(roc_auc_score(y_true, y_score))
    pr_auc = float(average_precision_score(y_true, y_score))
    return {
        "pairwise_win_rate": win_rate,
        "pooled_auroc": auroc,
        "pooled_pr_auc": pr_auc,
        "fail_mean": float(np.mean(fail_scores)),
        "pass_mean": float(np.mean(pass_scores)),
    }


def bootstrap_paired_scores(
    fail_scores: np.ndarray,
    pass_scores: np.ndarray,
    n_bootstrap: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Vectorized 1,000-bootstrap 95% CIs over pairs (`1e-16` parity with `sklearn`)."""
    n = len(fail_scores)
    point = compute_pair_metrics_from_scores(fail_scores, pass_scores)
    if n < 4 or n_bootstrap <= 0:
        return {
            "n_pairs": n,
            **(
                {
                    k: {"mean": round(v, 6), "ci95_low": round(v, 6), "ci95_high": round(v, 6)}
                    if k in ("pairwise_win_rate", "pooled_auroc", "pooled_pr_auc")
                    else round(v, 6)
                    for k, v in point.items()
                }
            ),
        }

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_bootstrap, n))
    fs = fail_scores[boot_idx]
    ps = pass_scores[boot_idx]
    d = fs - ps
    w_boots = np.mean(d > 0.0, axis=1) + 0.5 * np.mean(d == 0.0, axis=1)

    ys = np.concatenate([fs, ps], axis=1)
    ranks = rankdata(ys, method="average", axis=1)
    roc_boots = (ranks[:, :n].sum(axis=1) - n * (n + 1) / 2.0) / float(n * n)

    y_mat = np.zeros((n_bootstrap, 2 * n), dtype=np.float64)
    y_mat[:, :n] = 1.0
    order = np.argsort(-ys, axis=1, kind="mergesort")
    ys_sorted = np.take_along_axis(ys, order, axis=1)
    y_sorted = np.take_along_axis(y_mat, order, axis=1)
    tps = np.cumsum(y_sorted, axis=1)
    fps = np.cumsum(1.0 - y_sorted, axis=1)
    is_last = np.ones((n_bootstrap, 2 * n), dtype=bool)
    is_last[:, :-1] = ys_sorted[:, :-1] != ys_sorted[:, 1:]

    pr_boots = np.empty(n_bootstrap, dtype=np.float64)
    inv_n = 1.0 / float(n)
    for b in range(n_bootstrap):
        m = is_last[b]
        tp_m = tps[b, m]
        fp_m = fps[b, m]
        prec = tp_m / (tp_m + fp_m)
        rec = tp_m * inv_n
        d_rec = np.empty_like(rec)
        d_rec[0] = rec[0]
        d_rec[1:] = rec[1:] - rec[:-1]
        pr_boots[b] = float(np.sum(d_rec * prec))

    def _pack(pt: float, arr_b: np.ndarray) -> dict[str, float]:
        lo, hi = np.percentile(arr_b, [2.5, 97.5])
        return {
            "mean": round(pt, 6),
            "ci95_low": round(float(lo), 6),
            "ci95_high": round(float(hi), 6),
        }

    return {
        "n_pairs": n,
        "pairwise_win_rate": _pack(point["pairwise_win_rate"], w_boots),
        "pooled_auroc": _pack(point["pooled_auroc"], roc_boots),
        "pooled_pr_auc": _pack(point["pooled_pr_auc"], pr_boots),
        "fail_mean": round(point["fail_mean"], 6),
        "pass_mean": round(point["pass_mean"], 6),
    }


def prelocked_sign(cohort_name: str, sig_name: str) -> float:
    """Return pre-locked directional sign (`+1.0` or `-1.0`) — zero post-hoc sign flipping!

    - Cohort A (`derailment` / `incorrect_step_ids`): `+1.0` for all signals (`+score`).
    - Cohort B (`stagnation` / `unuseful_step_ids`): `-1.0` (`-score` novelty deficit) for all
      novelty/anomaly signals (`B_lex_roll`, `B0`, `B1_roll`, `S1_roll`, `S1_roll_l1`, `S2_roll`,
      `D_err`), and `+1.0` for direct 3-gram repetition overlap (`+B_ngram_rep`) and `B_err_kw`.
    """
    if cohort_name == "cohort_a_derailment":
        return 1.0
    if cohort_name == "cohort_b_stagnation":
        if sig_name in ("B_ngram_rep", "B_err_kw"):
            return 1.0
        return -1.0
    raise ValueError(f"Unknown cohort_name: {cohort_name}")


def evaluate_cohort(
    cohort_name: str,
    pairs: list[dict[str, Any]],
    seq_signals: dict[str, dict[str, np.ndarray]],
    signal_names: tuple[str, ...],
    agg_mode: str = "mean",
    n_bootstrap: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a cohort (`cohort_a_derailment` or `cohort_b_stagnation`) + benchmark breakdowns."""
    n_pairs = len(pairs)
    odom_defs = {
        "Odom_EvalStart": (
            np.array([float(p["n_eval_start"]) for p in pairs], dtype=np.float64),
            np.array([float(p["n_eval_start"]) for p in pairs], dtype=np.float64),
        ),
        "Odom_EvalEnd": (
            np.array([float(p["n_eval_end"]) for p in pairs], dtype=np.float64),
            np.array([float(p["n_eval_end"]) for p in pairs], dtype=np.float64),
        ),
        "Odom_1024": (
            np.array([float(max(0, p["n_eval_end"] - 1024)) for p in pairs], dtype=np.float64),
            np.array([float(max(0, p["n_eval_end"] - 1024)) for p in pairs], dtype=np.float64),
        ),
        "Odom_WinCount": (
            np.array([float(p["m_windows"]) for p in pairs], dtype=np.float64),
            np.array([float(p["m_windows"]) for p in pairs], dtype=np.float64),
        ),
        "Odom_StepIdx": (
            np.array([float(p["fail_step_id"]) for p in pairs], dtype=np.float64),
            np.array([float(p["pass_step_id"]) for p in pairs], dtype=np.float64),
        ),
    }

    out_summary: dict[str, Any] = {}
    for od_name, (fo, po) in odom_defs.items():
        b_cnt = n_bootstrap if od_name == "Odom_StepIdx" else 0
        st = bootstrap_paired_scores(fo, po, n_bootstrap=b_cnt, seed=seed)
        out_summary[od_name] = {
            "direction": "+score",
            "directed": st,
            "raw_plus_auroc": st["pooled_auroc"]["mean"],
            "raw_plus_win_rate": st["pairwise_win_rate"]["mean"],
            "by_benchmark": {},
        }

    csv_rows: list[dict[str, Any]] = [
        {
            "cohort": cohort_name,
            "pair_idx": p["pair_idx"],
            "benchmark": p["benchmark"],
            "agent": p["agent"],
            "pairing_scope": p["pairing_scope"],
            "fail_traj_id": p["fail_traj_id"],
            "pass_traj_id": p["pass_traj_id"],
            "fail_step_id": p["fail_step_id"],
            "pass_step_id": p["pass_step_id"],
            "seq_len": p["seq_len"],
            "n_eval_start": p["n_eval_start"],
            "n_eval_end": p["n_eval_end"],
            "m_windows": p["m_windows"],
            "agg_mode": agg_mode,
        }
        for p in pairs
    ]

    bench_idx = {
        "SWE-bench": [i for i, p in enumerate(pairs) if p["benchmark"] == "SWE-bench"],
        "TerminalBench": [i for i, p in enumerate(pairs) if p["benchmark"] == "TerminalBench"],
    }

    for sig in signal_names:
        raw_f = np.empty(n_pairs, dtype=np.float64)
        raw_p = np.empty(n_pairs, dtype=np.float64)
        for i, p in enumerate(pairs):
            a_s, a_e = p["n_eval_start"], p["n_eval_end"]
            fv = agg_span(seq_signals[p["fail_seq_id"]][sig], a_s, a_e, mode=agg_mode)
            pv = agg_span(seq_signals[p["pass_seq_id"]][sig], a_s, a_e, mode=agg_mode)
            raw_f[i] = fv
            raw_p[i] = pv
            csv_rows[i][f"{sig}_fail_raw"] = round(fv, 6)
            csv_rows[i][f"{sig}_pass_raw"] = round(pv, 6)

        sgn = prelocked_sign(cohort_name, sig)
        dir_label = "+score" if sgn > 0 else "-score"
        dir_f = sgn * raw_f
        dir_p = sgn * raw_p

        directed_stats = bootstrap_paired_scores(dir_f, dir_p, n_bootstrap=n_bootstrap, seed=seed)
        raw_plus_point = compute_pair_metrics_from_scores(raw_f, raw_p)

        by_bench: dict[str, Any] = {}
        for bname, idxs in bench_idx.items():
            if len(idxs) >= 4:
                by_bench[bname] = bootstrap_paired_scores(
                    dir_f[idxs], dir_p[idxs], n_bootstrap=n_bootstrap, seed=seed
                )

        out_summary[sig] = {
            "direction": dir_label,
            "directed": directed_stats,
            "raw_plus_auroc": round(raw_plus_point["pooled_auroc"], 6),
            "raw_plus_win_rate": round(raw_plus_point["pairwise_win_rate"], 6),
            "raw_fail_mean": round(raw_plus_point["fail_mean"], 6),
            "raw_pass_mean": round(raw_plus_point["pass_mean"], 6),
            "by_benchmark": by_bench,
        }

    return out_summary, csv_rows


def evaluate_verdict_gates(
    cohort_a_by_scale: dict[str, dict[str, Any]],
    cohort_b_by_scale: dict[str, dict[str, Any]],
    agg_mode: str = "mean",
) -> dict[str, Any]:
    """Apply pre-registered `Exp SAE-03` verdict gates separately on Cohort A and Cohort B."""
    derailment_per_scale: dict[str, Any] = {}
    stagnation_per_scale: dict[str, Any] = {}

    # 1. Cohort A — Active Derailment (`+score`: +S1_roll, +S1_roll_l1, or +D_err vs +B_lex_roll, +B_ngram_rep, +B0, +B1_roll)
    for sc, smap in cohort_a_by_scale.items():
        def _roc_a(s: str) -> float:
            return float(smap[s]["directed"]["pooled_auroc"]["mean"])

        def _win_a(s: str) -> float:
            return float(smap[s]["directed"]["pairwise_win_rate"]["mean"])

        base_names_a = ("B_lex_roll", "B_ngram_rep", "B0", "B1_roll")
        ceil_roc_a = max(_roc_a(b) for b in base_names_a)
        ceil_win_a = max(_win_a(b) for b in base_names_a)

        cands_a: dict[str, Any] = {}
        any_go_a = False
        for cand in ("S1_roll", "S1_roll_l1", "D_err"):
            l_roc = _roc_a(cand) - ceil_roc_a
            l_win = _win_a(cand) - ceil_win_a
            ok = (l_roc >= 0.05) and (l_win >= 0.05)
            cands_a[f"+{cand}"] = {
                "pooled_auroc": round(_roc_a(cand), 6),
                "pairwise_win_rate": round(_win_a(cand), 6),
                "lift_over_all4_baselines_auroc": round(l_roc, 6),
                "lift_over_all4_baselines_win_rate": round(l_win, 6),
                "passes": ok,
            }
            if ok:
                any_go_a = True

        derailment_per_scale[sc] = {
            "baseline_ceiling_auroc": round(ceil_roc_a, 6),
            "baseline_ceiling_win_rate": round(ceil_win_a, 6),
            "baselines": {
                f"+{b}": {"pooled_auroc": round(_roc_a(b), 6), "pairwise_win_rate": round(_win_a(b), 6)}
                for b in base_names_a
            },
            "sae_candidates": cands_a,
            "GO_SAE_DERAILMENT_GPS": any_go_a,
        }

    # 2. Cohort B — Loop / Stagnation GPS (`-S1_roll` or `-S1_roll_l1` vs `-B_lex_roll`, `+B_ngram_rep`, `-B0`, `-B1_roll`)
    for sc, smap in cohort_b_by_scale.items():
        def _roc_b(s: str) -> float:
            return float(smap[s]["directed"]["pooled_auroc"]["mean"])

        def _win_b(s: str) -> float:
            return float(smap[s]["directed"]["pairwise_win_rate"]["mean"])

        base_names_b = ("B_lex_roll", "B_ngram_rep", "B0", "B1_roll")
        ceil_roc_b = max(_roc_b(b) for b in base_names_b)
        ceil_win_b = max(_win_b(b) for b in base_names_b)

        cands_b: dict[str, Any] = {}
        any_go_b = False
        for cand in ("S1_roll", "S1_roll_l1"):
            l_roc = _roc_b(cand) - ceil_roc_b
            l_win = _win_b(cand) - ceil_win_b
            ok = (l_roc >= 0.05) and (l_win >= 0.05)
            cands_b[f"-{cand}"] = {
                "directed_auroc": round(_roc_b(cand), 6),
                "raw_plus_auroc": smap[cand]["raw_plus_auroc"],
                "directed_win_rate": round(_win_b(cand), 6),
                "lift_over_all4_baselines_auroc": round(l_roc, 6),
                "lift_over_all4_baselines_win_rate": round(l_win, 6),
                "passes": ok,
            }
            if ok:
                any_go_b = True

        stagnation_per_scale[sc] = {
            "baseline_ceiling_auroc": round(ceil_roc_b, 6),
            "baseline_ceiling_win_rate": round(ceil_win_b, 6),
            "baselines": {
                (f"+{b}" if b == "B_ngram_rep" else f"-{b}"): {
                    "directed_auroc": round(_roc_b(b), 6),
                    "raw_plus_auroc": smap[b]["raw_plus_auroc"],
                    "directed_win_rate": round(_win_b(b), 6),
                }
                for b in base_names_b
            },
            "sae_candidates": cands_b,
            "GO_SAE_STAGNATION_GPS": any_go_b,
        }

    go_derail = any(v["GO_SAE_DERAILMENT_GPS"] for v in derailment_per_scale.values())
    go_stag = any(v["GO_SAE_STAGNATION_GPS"] for v in stagnation_per_scale.values())

    if go_derail and go_stag:
        verdict = "GO_SAE_DERAILMENT_AND_STAGNATION_GPS"
    elif go_derail:
        verdict = "GO_SAE_DERAILMENT_GPS"
    elif go_stag:
        verdict = "GO_SAE_STAGNATION_GPS"
    else:
        verdict = "NO_GO_SAE_GPS_FALSIFIED"

    return {
        "agg_mode": agg_mode,
        "primary_verdict": verdict,
        "GO_SAE_DERAILMENT_GPS": go_derail,
        "GO_SAE_STAGNATION_GPS": go_stag,
        "NO_GO_SAE_GPS_FALSIFIED": not (go_derail or go_stag),
        "cohort_a_derailment": derailment_per_scale,
        "cohort_b_stagnation": stagnation_per_scale,
    }


def render_markdown_report(results: dict[str, Any]) -> str:
    vm = results["verdict_mean"]
    vx = results["verdict_max"]
    ca = results["cohort_a_derailment_mean"]
    cb = results["cohort_b_stagnation_mean"]

    report_sigs = (
        "Odom_EvalEnd",
        "Odom_StepIdx",
        "B_err_kw",
        "B_lex_roll",
        "B_ngram_rep",
        "B0",
        "B1_roll",
        "S1_roll",
        "S1_roll_l1",
        "S2_roll",
        "D_err",
    )

    lines = [
        "# Exp SAE-03 — `NJU-LINK/CodeTraceBench` (`verified`) Trajectory Diagnosis Falsification Report",
        "",
        f"- **Primary Machine-Readable Verdict (`mean` window agg)**: `{vm['primary_verdict']}`",
        f"  - `GO_SAE_DERAILMENT_GPS`: `{vm['GO_SAE_DERAILMENT_GPS']}` | `GO_SAE_STAGNATION_GPS`: `{vm['GO_SAE_STAGNATION_GPS']}` | `NO_GO_SAE_GPS_FALSIFIED`: `{vm['NO_GO_SAE_GPS_FALSIFIED']}`",
        f"- **Secondary Onset-Peak Verdict (`max` window agg)**: `{vx['primary_verdict']}`",
        f"- **Cohorts (`SEED = {results['seed']}`, `100%` sequences `<= 1,024` tokens)**:",
        f"  - **Cohort A (Active Derailment, `incorrect_step_ids`, pre-locked `+score`)**: `N_inc = {results['n_cohort_a_pairs']}` pairs (`30 SWE-bench + 30 TerminalBench`)",
        f"  - **Cohort B (Loop / Stagnation GPS, `unuseful_step_ids`, pre-locked `-score` novelty deficit)**: `N_unu = {results['n_cohort_b_pairs']}` pairs (`30 SWE-bench + 30 TerminalBench`)",
        "",
        "## 1. Cohort A — Active Derailment (`incorrect_step_ids` vs `clean`, Pre-Locked `+score`, `mean` Agg)",
        "",
        "| Scale | Signal | Dir | Pairwise Win Rate [95% CI] | Pooled AUROC [95% CI] | Pooled PR-AUC | `SWE-bench` AUROC | `TerminalBench` AUROC |",
        "| :--- | :--- | :---: | :--- | :--- | ---: | ---: | ---: |",
    ]

    for sc in ("2B", "9B"):
        if sc not in ca:
            continue
        smap = ca[sc]
        for sig in report_sigs:
            if sig not in smap:
                continue
            r = smap[sig]
            d = r["directed"]
            wr = d["pairwise_win_rate"]
            roc = d["pooled_auroc"]
            pr = d["pooled_pr_auc"]["mean"]
            swe = r["by_benchmark"].get("SWE-bench", {}).get("pooled_auroc", {}).get("mean", float("nan"))
            tb = r["by_benchmark"].get("TerminalBench", {}).get("pooled_auroc", {}).get("mean", float("nan"))
            lines.append(
                f"| `{sc}` | `{sig}` | `{r['direction']}` | "
                f"{wr['mean']:.4f} [{wr['ci95_low']:.4f}, {wr['ci95_high']:.4f}] | "
                f"{roc['mean']:.4f} [{roc['ci95_low']:.4f}, {roc['ci95_high']:.4f}] | "
                f"{pr:.4f} | {swe:.4f} | {tb:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 2. Cohort B — Loop / Stagnation GPS (`unuseful_step_ids` vs `clean`, Pre-Locked `-score` Novelty Deficit, `mean` Agg)",
            "",
            "| Scale | Signal | Pre-Locked Dir | Directed Win Rate [95% CI] | Directed AUROC [95% CI] | Raw `AUROC(+score)` | `SWE-bench` Dir AUROC | `TerminalBench` Dir AUROC |",
            "| :--- | :--- | :---: | :--- | :--- | ---: | ---: | ---: |",
        ]
    )

    for sc in ("2B", "9B"):
        if sc not in cb:
            continue
        smap = cb[sc]
        for sig in report_sigs:
            if sig not in smap:
                continue
            r = smap[sig]
            d = r["directed"]
            wr = d["pairwise_win_rate"]
            roc = d["pooled_auroc"]
            raw_plus = r["raw_plus_auroc"]
            swe = r["by_benchmark"].get("SWE-bench", {}).get("pooled_auroc", {}).get("mean", float("nan"))
            tb = r["by_benchmark"].get("TerminalBench", {}).get("pooled_auroc", {}).get("mean", float("nan"))
            lines.append(
                f"| `{sc}` | `{sig}` | `{r['direction']}` | "
                f"{wr['mean']:.4f} [{wr['ci95_low']:.4f}, {wr['ci95_high']:.4f}] | "
                f"{roc['mean']:.4f} [{roc['ci95_low']:.4f}, {roc['ci95_high']:.4f}] | "
                f"{raw_plus:.4f} | {swe:.4f} | {tb:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 3. Pre-Registered Verdict Gate Audit (`mean` & `max`)",
            "",
            "```json",
            json.dumps({"verdict_mean": vm, "verdict_max": vx}, indent=2),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main GPU Runner Entrypoint
# ---------------------------------------------------------------------------


def run_gpu_experiment(
    bundle_path: Path,
    out_dir: Path,
    s2_batch_size: int = 1024,
    purge_2b_cache: bool = True,
) -> dict[str, Any]:
    from sae_lens import SAE
    from transformers import AutoModelForCausalLM

    t_start_all = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if device.type == "cuda"
        else 0.0
    )
    eff_s2_batch = s2_batch_size if (vram_gb >= 65.0 or device.type == "cpu") else min(s2_batch_size, 512)
    print(f"[exp_sae_03] Device={device} ({gpu_name}, {vram_gb} GiB), S2 batch={eff_s2_batch}", flush=True)

    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    sequences: dict[str, dict[str, Any]] = bundle["sequences"]
    cohort_a_pairs: list[dict[str, Any]] = bundle["cohort_a_pairs"]
    cohort_b_pairs: list[dict[str, Any]] = bundle["cohort_b_pairs"]
    bos_token_id = int(bundle.get("bos_token_id", 2))

    seq_ids_sorted = sorted(sequences.keys())
    print(
        f"[exp_sae_03] Loaded {len(seq_ids_sorted)} unique <=1024-tok sequences | "
        f"Cohort A={len(cohort_a_pairs)} pairs | Cohort B={len(cohort_b_pairs)} pairs",
        flush=True,
    )

    ca_mean_by_scale: dict[str, dict[str, Any]] = {}
    cb_mean_by_scale: dict[str, dict[str, Any]] = {}
    ca_max_by_scale: dict[str, dict[str, Any]] = {}
    cb_max_by_scale: dict[str, dict[str, Any]] = {}
    all_csv_rows: list[dict[str, Any]] = []
    scale_timings: dict[str, Any] = {}

    for spec in SCALE_SPECS:
        sc = spec["scale"]
        t_sc_0 = time.time()
        print(
            f"\n[exp_sae_03] === Loading Scale {sc}: {spec['model_id']} + "
            f"{spec['sae_release']}:{spec['sae_id']} (layer {spec['layer_idx']}) ===",
            flush=True,
        )
        t_load_0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            spec["model_id"],
            torch_dtype=torch.bfloat16,
            low_cpu_mem_usage=True,
        ).to(device)
        model.eval()

        sae_res = SAE.from_pretrained(
            release=spec["sae_release"],
            sae_id=spec["sae_id"],
            device=str(device),
        )
        sae = sae_res[0] if isinstance(sae_res, tuple) else sae_res
        sae.eval()
        load_sec = round(time.time() - t_load_0, 2)
        print(f"[exp_sae_03] Loaded {sc} model + SAE in {load_sec:.2f}s", flush=True)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t_eval_0 = time.time()
        seq_signals: dict[str, dict[str, np.ndarray]] = {}

        for idx, sid_key in enumerate(seq_ids_sorted):
            srec = sequences[sid_key]
            input_ids = srec["input_ids"]

            with torch.no_grad():
                nll_bits, h_layer = forward_full_sequence(
                    model=model,
                    input_ids_1d=input_ids,
                    layer_idx=spec["layer_idx"],
                )
                b0 = compute_b0_full(nll_bits)
                b1_roll = compute_b1_roll_full(h_layer)
                s1_derr = compute_s1_roll_and_derr_full(h_layer, sae=sae)
                del nll_bits, h_layer
                s2_roll = forward_isolated_windows_s2_roll(
                    model=model,
                    sae=sae,
                    input_ids_1d=input_ids,
                    layer_idx=spec["layer_idx"],
                    bos_token_id=bos_token_id,
                    batch_size=eff_s2_batch,
                )

            seq_signals[sid_key] = {
                "B_err_kw": srec["B_err_kw"].numpy().astype(np.float64),
                "B_lex_roll": srec["B_lex_roll"].numpy().astype(np.float64),
                "B_ngram_rep": srec["B_ngram_rep"].numpy().astype(np.float64),
                "B0": b0,
                "B1_roll": b1_roll,
                "S1_roll": s1_derr["S1_roll"],
                "S1_roll_l1": s1_derr["S1_roll_l1"],
                "S2_roll": s2_roll,
                "D_err": s1_derr["D_err"],
            }

            if (idx + 1) % 40 == 0 or (idx + 1) == len(seq_ids_sorted):
                print(
                    f"[exp_sae_03][{sc}] Scored {idx + 1}/{len(seq_ids_sorted)} sequences "
                    f"({time.time() - t_eval_0:.1f}s elapsed)",
                    flush=True,
                )

        ca_m, csv_ca_m = evaluate_cohort(
            "cohort_a_derailment", cohort_a_pairs, seq_signals, ALL_SCORED_SIGNALS, agg_mode="mean"
        )
        cb_m, csv_cb_m = evaluate_cohort(
            "cohort_b_stagnation", cohort_b_pairs, seq_signals, ALL_SCORED_SIGNALS, agg_mode="mean"
        )
        ca_x, csv_ca_x = evaluate_cohort(
            "cohort_a_derailment", cohort_a_pairs, seq_signals, ALL_SCORED_SIGNALS, agg_mode="max"
        )
        cb_x, csv_cb_x = evaluate_cohort(
            "cohort_b_stagnation", cohort_b_pairs, seq_signals, ALL_SCORED_SIGNALS, agg_mode="max"
        )

        ca_mean_by_scale[sc] = ca_m
        cb_mean_by_scale[sc] = cb_m
        ca_max_by_scale[sc] = ca_x
        cb_max_by_scale[sc] = cb_x

        for row in csv_ca_m + csv_cb_m + csv_ca_x + csv_cb_x:
            all_csv_rows.append({"scale": sc, **row})

        eval_sec = round(time.time() - t_eval_0, 2)
        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
            if device.type == "cuda"
            else 0.0
        )
        scale_timings[sc] = {
            "load_sec": load_sec,
            "eval_sec": eval_sec,
            "total_scale_sec": round(time.time() - t_sc_0, 2),
            "peak_vram_gb": peak_vram_gb,
        }
        print(
            f"[exp_sae_03][{sc}] Finished in {scale_timings[sc]['total_scale_sec']}s "
            f"(peak VRAM={peak_vram_gb} GiB)",
            flush=True,
        )

        del model, sae, seq_signals
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if sc == "2B" and purge_2b_cache:
            hf_home = os.environ.get("HF_HOME")
            if hf_home and Path(hf_home).is_dir():
                shutil.rmtree(hf_home, ignore_errors=True)
                Path(hf_home).mkdir(parents=True, exist_ok=True)
                print(f"[exp_sae_03] Purged ephemeral 2B HF cache at {hf_home}", flush=True)

    verdict_mean = evaluate_verdict_gates(ca_mean_by_scale, cb_mean_by_scale, agg_mode="mean")
    verdict_max = evaluate_verdict_gates(ca_max_by_scale, cb_max_by_scale, agg_mode="max")

    results: dict[str, Any] = {
        "experiment": "Exp SAE-03",
        "dataset": "NJU-LINK/CodeTraceBench (verified)",
        "seed": int(bundle.get("seed", BOOTSTRAP_SEED)),
        "n_cohort_a_pairs": len(cohort_a_pairs),
        "n_cohort_b_pairs": len(cohort_b_pairs),
        "n_unique_sequences": len(seq_ids_sorted),
        "device": {"type": str(device), "gpu_name": gpu_name, "total_vram_gb": vram_gb},
        "scale_specs": list(SCALE_SPECS),
        "scale_timings": scale_timings,
        "total_wall_sec": round(time.time() - t_start_all, 2),
        "primary_verdict": verdict_mean["primary_verdict"],
        "verdict_mean": verdict_mean,
        "verdict_max": verdict_max,
        "cohort_a_derailment_mean": ca_mean_by_scale,
        "cohort_b_stagnation_mean": cb_mean_by_scale,
        "cohort_a_derailment_max": ca_max_by_scale,
        "cohort_b_stagnation_max": cb_max_by_scale,
    }

    csv_path = out_dir / "per_pair_metrics.csv"
    if all_csv_rows:
        fieldnames = list(all_csv_rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_csv_rows)

    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown_report(results), encoding="utf-8")
    print(
        f"\n[exp_sae_03] Verdict (mean) = {verdict_mean['primary_verdict']} | "
        f"Verdict (max) = {verdict_max['primary_verdict']}",
        flush=True,
    )
    return results


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exp SAE-03 GPU Runner")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--s2-batch-size", type=int, default=1024)
    p.add_argument("--no-purge-cache", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_gpu_experiment(
        bundle_path=args.bundle,
        out_dir=args.out_dir,
        s2_batch_size=args.s2_batch_size,
        purge_2b_cache=not args.no_purge_cache,
    )
