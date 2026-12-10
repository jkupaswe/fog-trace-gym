#!/usr/bin/env python3
"""Exp SAE-02 GPU Runner & Unconfounded Counterfactual Verdict Evaluator (`ParticleMedia/RAGTruth`).

Instrument kept 100% invariant from `Exp SAE-01` (zero checkpoint shopping):
  - Scale 2B: `google/gemma-2-2b` + SAELens `gemma-scope-2b-pt-res-canonical`
              (`layer_12/width_16k/canonical`)
  - Scale 9B: `google/gemma-2-9b` + SAELens `gemma-scope-9b-pt-res-canonical`
              (`layer_20/width_16k/canonical`)

Per-window indexing convention (100% shift-free):
  Every per-sequence signal array has shape `[T + 1]` (`float64`) where index `n` (`n in 262 .. T`)
  evaluates the 5-token suffix `tokens[n-5 : n]` (token indices `{n-5, n-4, n-3, n-2, n-1}`,
  ending at token `t_end = n - 1`):
    - Rolling 256-token reference (`roll`): `tokens[n - 261 : n - 5]` (indices `n-261 .. n-6`,
      exact `256` tokens, `n - 261 >= 1` for all `n >= 262`, strictly excluding `<bos>` at `0`).
    - Prompt-grounded reference (`ground`): `tokens[1 : n_prompt]` (indices `1 .. n_prompt - 1`,
      100% bit-for-bit identical within every Same-Prompt pair).
  For any token slice `[abs_start, abs_end)`, all sliding 5-token suffixes `[n-5 : n]` whose
  end token `t_end = n - 1` falls in `[abs_start, abs_end)` correspond directly to
  `n in range(abs_start + 1, abs_end + 1)` -> `arr[abs_start + 1 : abs_end + 1]`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn.functional as F

WINDOW_LEN = 5
ROLLING_W = 256
MIN_WARM_N = ROLLING_W + WINDOW_LEN + 1  # 262: n - 261 >= 1 (excludes <bos> at index 0)
BOOTSTRAP_ITERS = 1000
BOOTSTRAP_SEED = 20261210

LEXICAL_SIGNALS = ("B_lex_ground", "B_lex_roll", "B_err_kw")
MODEL_SIGNALS = (
    "B0",
    "B1_roll",
    "B1_ground",
    "S1_roll",
    "S1_ground",
    "S1_roll_l1",
    "S1_ground_l1",
    "S2_roll",
    "D_err",
)
ODOM_SIGNALS = ("Odom_Linear", "Odom_Inverse", "Odom_1024", "Odom_WinCount")
ALL_REPORT_SIGNALS = (
    "Odom_Linear",
    "B_err_kw",
    "B_lex_ground",
    "B_lex_roll",
    "B0",
    "B1_roll",
    "B1_ground",
    "S1_roll",
    "S1_ground",
    "S1_roll_l1",
    "S1_ground_l1",
    "S2_roll",
    "D_err",
)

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
# Pure Tensor Signal Kernels (`shape [T + 1]`, indexed directly by `n`)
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
    # unfold(0, 5, 1) row s is slice [s : s + 5] -> window n = s + 5
    wins = token_nll_bits.float().unfold(0, window_len, 1)[min_n - window_len : t_len - window_len + 1]
    out[min_n : t_len + 1] = wins.max(dim=-1).values.detach().cpu().numpy().astype(np.float64)
    return out


def compute_b1_roll_and_ground_full(
    h: torch.Tensor,
    n_prompt: int,
    rolling_w: int = ROLLING_W,
    min_n: int = MIN_WARM_N,
    window_len: int = WINDOW_LEN,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(B1_roll, B1_ground)` of shape `[T + 1]` in `float32`.

    - `B1_roll[n] = max_{t in [n-5 : n)} (1 - cos(h_t, mean(h[n - 261 : n - 5])))`
    - `B1_ground[n] = max_{t in [n-5 : n)} (1 - cos(h_t, mean(h[1 : n_prompt])))`
    """
    t_len, d_model = h.shape
    b1_roll = np.full(t_len + 1, np.nan, dtype=np.float64)
    b1_ground = np.full(t_len + 1, np.nan, dtype=np.float64)
    if t_len < min_n:
        return b1_roll, b1_ground

    assert min_n >= rolling_w + window_len + 1, "min_n must exclude <bos> at index 0"
    assert 2 <= n_prompt <= t_len, f"Invalid n_prompt={n_prompt} for T={t_len}"

    # Cumsum in float64 for exact rolling 256-token mean: sum(h[a:b]) = csum[b] - csum[a]
    csum = torch.zeros((t_len + 1, d_model), device=h.device, dtype=torch.float64)
    csum[1:] = torch.cumsum(h.to(torch.float64), dim=0)

    n_vals = torch.arange(min_n, t_len + 1, device=h.device, dtype=torch.long)  # [W]
    ref_end = n_vals - window_len  # n - 5
    ref_start = ref_end - rolling_w  # n - 261 >= 1
    mu_roll = ((csum[ref_end] - csum[ref_start]) / float(rolling_w)).to(torch.float32)  # [W, d]

    mu_ground = ((csum[n_prompt] - csum[1]) / float(n_prompt - 1)).to(torch.float32)  # [d]

    h_f32 = h.to(torch.float32)
    h_wins = h_f32.unfold(0, window_len, 1).permute(0, 2, 1)[
        min_n - window_len : t_len - window_len + 1
    ]  # [W, 5, d]
    hw_norm = F.normalize(h_wins, p=2.0, dim=-1, eps=1e-12)  # [W, 5, d]

    mu_roll_norm = F.normalize(mu_roll, p=2.0, dim=-1, eps=1e-12)  # [W, d]
    cos_roll = (hw_norm * mu_roll_norm.unsqueeze(1)).sum(dim=-1)  # [W, 5]
    b1_roll[min_n : t_len + 1] = (
        (1.0 - cos_roll).max(dim=-1).values.detach().cpu().numpy().astype(np.float64)
    )

    mu_g_norm = F.normalize(mu_ground.unsqueeze(0), p=2.0, dim=-1, eps=1e-12)  # [1, d]
    cos_ground = (hw_norm * mu_g_norm.unsqueeze(1)).sum(dim=-1)  # [W, 5]
    b1_ground[min_n : t_len + 1] = (
        (1.0 - cos_ground).max(dim=-1).values.detach().cpu().numpy().astype(np.float64)
    )
    return b1_roll, b1_ground


def compute_s1_and_derr_full(
    h: torch.Tensor,
    sae: Any,
    n_prompt: int,
    rolling_w: int = ROLLING_W,
    min_n: int = MIN_WARM_N,
    window_len: int = WINDOW_LEN,
    sae_chunk_size: int = 1024,
) -> dict[str, np.ndarray]:
    """Compute `S1_roll`, `S1_ground`, `S1_roll_l1`, `S1_ground_l1`, and `D_err` (`shape [T + 1]`)."""
    t_len, _d_model = h.shape
    nan_template = lambda: np.full(t_len + 1, np.nan, dtype=np.float64)
    out = {
        "S1_roll": nan_template(),
        "S1_ground": nan_template(),
        "S1_roll_l1": nan_template(),
        "S1_ground_l1": nan_template(),
        "D_err": nan_template(),
    }
    if t_len < min_n:
        return out

    device = h.device
    sae_dtype = sae.W_enc.dtype
    d_sae = int(sae.W_dec.shape[0])
    dec_norm = torch.linalg.vector_norm(sae.W_dec.to(torch.float32), dim=-1)  # [d_sae]

    # T <= 2048, d_sae = 16384 -> active [T, d_sae] is 33 MB, jump [T, d_sae] is 134 MB
    active_all = torch.zeros((t_len, d_sae), device=device, dtype=torch.bool)
    jump_all = torch.zeros((t_len, d_sae), device=device, dtype=torch.float32)
    rel_err_tok = torch.zeros(t_len, device=device, dtype=torch.float32)

    with torch.no_grad():
        for s in range(0, t_len, sae_chunk_size):
            e = min(t_len, s + sae_chunk_size)
            h_chunk_f32 = h[s:e].to(torch.float32)
            z_chunk = sae.encode(h_chunk_f32.to(sae_dtype)).to(torch.float32)  # [C, d_sae]
            h_hat = sae.decode(z_chunk.to(sae_dtype)).to(torch.float32)

            h_norm = torch.linalg.vector_norm(h_chunk_f32, dim=-1).clamp_min(1e-12)  # [C]
            diff_norm = torch.linalg.vector_norm(h_chunk_f32 - h_hat, dim=-1)
            rel_err_tok[s:e] = diff_norm / h_norm

            act_c = z_chunk > 0.0
            active_all[s:e] = act_c
            jump_all[s:e] = (z_chunk * dec_norm.unsqueeze(0)) / h_norm.unsqueeze(1)

        # 1. D_err[n] = max_{t in [n-5 : n)} rel_err_tok[t]
        d_wins = rel_err_tok.unfold(0, window_len, 1)[min_n - window_len : t_len - window_len + 1]
        out["D_err"][min_n : t_len + 1] = (
            d_wins.max(dim=-1).values.detach().cpu().numpy().astype(np.float64)
        )

        # 2. Cumulative active counts along token axis: sum(active[a:b]) = csum_act[b] - csum_act[a]
        csum_act = torch.zeros((t_len + 1, d_sae), device=device, dtype=torch.int32)
        csum_act[1:] = torch.cumsum(active_all.to(torch.int32), dim=0)

        # Prompt-grounded bitmask: tokens[1 : n_prompt]
        seen_ground = (csum_act[n_prompt] - csum_act[1]) > 0  # [d_sae]

        # Evaluate windows n in min_n .. T in chunks of 512 windows
        n_all = list(range(min_n, t_len + 1))
        n_w = len(n_all)
        s1_roll_arr = np.zeros(n_w, dtype=np.float64)
        s1_ground_arr = np.zeros(n_w, dtype=np.float64)
        s1_roll_l1_arr = np.zeros(n_w, dtype=np.float64)
        s1_ground_l1_arr = np.zeros(n_w, dtype=np.float64)

        # 5-token window active mask: active in [n-5 : n) <=> (csum_act[n] - csum_act[n-5]) > 0!
        # 5-token window max jump: unfold jump_all [T, d_sae] in chunks
        for ws in range(0, n_w, 256):
            we = min(n_w, ws + 256)
            n_start = min_n + ws
            n_end = min_n + we - 1  # inclusive window index n
            n_idx = torch.arange(n_start, n_end + 1, device=device, dtype=torch.long)  # [B]

            win_act = (csum_act[n_idx] - csum_act[n_idx - window_len]) > 0  # [B, d_sae]
            seen_roll = (
                csum_act[n_idx - window_len] - csum_act[n_idx - window_len - rolling_w]
            ) > 0  # [B, d_sae]

            novel_roll = win_act & (~seen_roll)
            novel_ground = win_act & (~seen_ground.unsqueeze(0))

            # Slice jump_all[n_start - 5 : n_end] -> unfold(0, 5, 1) -> [B, d_sae, 5] -> max(dim=-1)
            j_slice = jump_all[n_start - window_len : n_end]  # [B + 4, d_sae]
            win_max_j = j_slice.unfold(0, window_len, 1).max(dim=-1).values  # [B, d_sae]

            s1_roll_arr[ws:we] = novel_roll.sum(dim=-1).detach().cpu().numpy().astype(np.float64)
            s1_ground_arr[ws:we] = (
                novel_ground.sum(dim=-1).detach().cpu().numpy().astype(np.float64)
            )
            s1_roll_l1_arr[ws:we] = (
                (win_max_j * novel_roll.to(torch.float32))
                .sum(dim=-1)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            s1_ground_l1_arr[ws:we] = (
                (win_max_j * novel_ground.to(torch.float32))
                .sum(dim=-1)
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )

    out["S1_roll"][min_n : t_len + 1] = s1_roll_arr
    out["S1_ground"][min_n : t_len + 1] = s1_ground_arr
    out["S1_roll_l1"][min_n : t_len + 1] = s1_roll_l1_arr
    out["S1_ground_l1"][min_n : t_len + 1] = s1_ground_l1_arr
    return out


def compute_s2_roll_from_iso_active(
    iso_active_by_m: torch.Tensor,
    t_len: int,
    rolling_w: int = ROLLING_W,
    min_n: int = MIN_WARM_N,
    window_len: int = WINDOW_LEN,
) -> np.ndarray:
    """Compute `S2_roll[n]` (`shape [T + 1]`) vs. rolling 256-token isolated bitmask.

    Isolated window `m` (`m in 6 .. T`) covers `tokens[m-5 : m]` (indices `m-5 .. m-1`).
    All isolated 5-token windows strictly inside `tokens[n - 261 : n - 5]` (`indices n-261 .. n-6`)
    are `m in [n - 256 .. n - 5]` (`m - 5 >= n - 261` and `m - 1 <= n - 6`).
    """
    out = np.full(t_len + 1, np.nan, dtype=np.float64)
    if t_len < min_n:
        return out
    assert iso_active_by_m.shape[0] == t_len + 1
    device = iso_active_by_m.device
    d_sae = int(iso_active_by_m.shape[1])

    csum_iso = torch.zeros((t_len + 2, d_sae), device=device, dtype=torch.int32)
    csum_iso[1:] = torch.cumsum(iso_active_by_m.to(torch.int32), dim=0)

    # Sum over m in [a .. b] inclusive on iso_active_by_m is csum_iso[b + 1] - csum_iso[a].
    # Here a = n - rolling_w (n - 256 >= 6 for n >= 262) and b = n - window_len (n - 5),
    # so b + 1 = n - window_len + 1 (n - 4).
    n_vals = torch.arange(min_n, t_len + 1, device=device, dtype=torch.long)
    s2_vals = np.zeros(int(n_vals.shape[0]), dtype=np.float64)
    for ws in range(0, int(n_vals.shape[0]), 512):
        we = min(int(n_vals.shape[0]), ws + 512)
        nc = n_vals[ws:we]
        seen_iso_roll = (csum_iso[nc - window_len + 1] - csum_iso[nc - rolling_w]) > 0
        act_c = iso_active_by_m[nc]
        s2_vals[ws:we] = (act_c & (~seen_iso_roll)).sum(dim=-1).detach().cpu().numpy().astype(np.float64)

    out[min_n : t_len + 1] = s2_vals
    return out


# ---------------------------------------------------------------------------
# Base Model + SAE Forward Helpers
# ---------------------------------------------------------------------------


def forward_full_sequence(
    model: Any,
    input_ids_1d: torch.Tensor,
    layer_idx: int,
    logits_chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single causal forward returning `(token_nll_bits [T], h_layer [T, d_model])`."""
    device = next(model.parameters()).device
    ids = input_ids_1d.to(device=device, dtype=torch.long).unsqueeze(0)  # [1, T]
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

    content_wins = ids[1:].unfold(0, window_len, 1)  # [T - 5, 5], row j -> m = j + 6
    n_iso = int(content_wins.shape[0])
    bos_col = torch.full((n_iso, 1), int(bos_token_id), device=device, dtype=torch.long)
    iso_inputs = torch.cat([bos_col, content_wins], dim=1)  # [T - 5, 6]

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
# Span Aggregation, Secondary Controls (0 Extra Forward Passes) & Verdict Gates
# ---------------------------------------------------------------------------


def slice_window_scores(
    arr: np.ndarray,
    abs_start: int,
    abs_end: int,
) -> np.ndarray:
    """All 5-token suffixes `[n-5 : n]` whose end token `n - 1` falls in `[abs_start, abs_end)`."""
    vals = arr[abs_start + 1 : abs_end + 1]
    assert len(vals) == (abs_end - abs_start) and len(vals) >= 1
    assert np.all(np.isfinite(vals)), f"NaN in window slice [{abs_start+1}:{abs_end+1}]"
    return vals


def agg_span(arr: np.ndarray, abs_start: int, abs_end: int, mode: str = "mean") -> float:
    vals = slice_window_scores(arr, abs_start, abs_end)
    if mode == "mean":
        return float(np.mean(vals))
    if mode == "max":
        return float(np.max(vals))
    raise ValueError(f"Unknown agg mode: {mode}")


def compute_pair_metrics_from_scores(
    fail_scores: np.ndarray,
    pass_scores: np.ndarray,
) -> dict[str, float]:
    """Compute Pairwise Win Rate, Pooled AUROC, and Pooled PR-AUC over matched `(fail_i, pass_i)`."""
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
    """1,000-bootstrap 95% CIs resampling pairs `(fail_i, pass_i)` jointly (vectorized, bit-exact)."""
    from scipy.stats import rankdata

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
    fs = fail_scores[boot_idx]  # [B, n]
    ps = pass_scores[boot_idx]  # [B, n]
    d = fs - ps
    w_boots = np.mean(d > 0.0, axis=1) + 0.5 * np.mean(d == 0.0, axis=1)

    ys = np.concatenate([fs, ps], axis=1)  # [B, 2n]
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


def evaluate_within_response_did_auroc(
    pairs: list[dict[str, Any]],
    seq_signals: dict[str, dict[str, np.ndarray]],
    sig_name: str,
) -> dict[str, float]:
    """Control View 3: Within-Response Placebo-Subtracted Localization (`DiD_AUROC`).

    Inside `fail_seq`, compute AUROC of target hallucinated windows (`[n_eval_start : n_eval_end)`)
    vs. clean faithful response windows (windows in `[max(262, n_prompt + 5) .. T]` not overlapping
    ANY annotated span in `fail_seq`), minus the AUROC of the identical `[r_start : r_end)` dummy
    mask vs. corresponding clean faithful windows inside `pass_seq` (restricted to shared response
    horizon `min(T_fail, T_pass)` so pure positional odometers yield exact `0.0000` DiD_AUROC).
    """
    fail_aurocs: list[float] = []
    pass_aurocs: list[float] = []
    did_vals: list[float] = []

    for p in pairs:
        fid = p["fail_seq_id"]
        pid = p["pass_seq_id"]
        arr_f = seq_signals[fid][sig_name]
        arr_p = seq_signals[pid][sig_name]

        pos_ns: list[int] = p["eval_window_ns"]
        neg_ns: list[int] = p["did_shared_clean_window_ns"]
        if len(pos_ns) < 2 or len(neg_ns) < 5:
            continue

        pos_idx = np.array(pos_ns, dtype=np.int64)
        neg_idx = np.array(neg_ns, dtype=np.int64)
        y_w = np.concatenate(
            [np.ones(len(pos_idx), dtype=np.int32), np.zeros(len(neg_idx), dtype=np.int32)]
        )

        sf = np.concatenate([arr_f[pos_idx], arr_f[neg_idx]])
        sp = np.concatenate([arr_p[pos_idx], arr_p[neg_idx]])
        roc_f = float(roc_auc_score(y_w, sf))
        roc_p = float(roc_auc_score(y_w, sp))
        fail_aurocs.append(roc_f)
        pass_aurocs.append(roc_p)
        did_vals.append(roc_f - roc_p)

    if not did_vals:
        return {"n_valid_pairs": 0, "fail_within_auroc": 0.5, "pass_dummy_auroc": 0.5, "did_auroc": 0.0}
    return {
        "n_valid_pairs": len(did_vals),
        "fail_within_auroc": round(float(np.mean(fail_aurocs)), 6),
        "pass_dummy_auroc": round(float(np.mean(pass_aurocs)), 6),
        "did_auroc": round(float(np.mean(did_vals)), 6),
    }


def evaluate_cohort_all_views(
    pairs: list[dict[str, Any]],
    same_gen_pairs: list[dict[str, Any]],
    seq_signals: dict[str, dict[str, np.ndarray]],
    signal_names: tuple[str, ...],
    agg_mode: str = "mean",
    n_bootstrap: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate Primary Same-Prompt cohort + all 3 Secondary Control Views + Subtypes."""
    n_pairs = len(pairs)

    # Precompute Odom vectors on Same-Prompt pairs (identical on fail_i and pass_i by construction!)
    odom_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "Odom_Linear": (
            np.array([float(p["n_eval_end"]) for p in pairs], dtype=np.float64),
            np.array([float(p["n_eval_end"]) for p in pairs], dtype=np.float64),
        ),
        "Odom_Inverse": (
            np.array([-float(p["n_eval_end"]) for p in pairs], dtype=np.float64),
            np.array([-float(p["n_eval_end"]) for p in pairs], dtype=np.float64),
        ),
        "Odom_1024": (
            np.array([float(max(0, p["n_eval_end"] - 1024)) for p in pairs], dtype=np.float64),
            np.array([float(max(0, p["n_eval_end"] - 1024)) for p in pairs], dtype=np.float64),
        ),
        "Odom_WinCount": (
            np.array([float(p["m_windows"]) for p in pairs], dtype=np.float64),
            np.array([float(p["m_windows"]) for p in pairs], dtype=np.float64),
        ),
    }

    summary_by_sig: dict[str, Any] = {}
    for od_name, (f_od, p_od) in odom_scores.items():
        le1024_mask = np.array([p["n_eval_end"] <= 1024 for p in pairs], dtype=bool)
        summary_by_sig[od_name] = {
            "primary_same_prompt": bootstrap_paired_scores(f_od, p_od, n_bootstrap=0, seed=seed),
            "le_1024_subcohort": compute_pair_metrics_from_scores(
                f_od[le1024_mask], p_od[le1024_mask]
            )
            if np.any(le1024_mask)
            else None,
            "same_generator_control": None,
            "faithful_prefix_placebo": {"n_pairs": 0, "pooled_auroc": 0.5, "pairwise_win_rate": 0.5},
            "within_response_did": {"n_valid_pairs": n_pairs, "did_auroc": 0.0, "fail_within_auroc": 0.5, "pass_dummy_auroc": 0.5},
            "subtypes": {},
        }

    # Build per-pair flat table rows (for per_pair_metrics.csv)
    per_pair_rows: list[dict[str, Any]] = [
        {
            "pair_idx": p["pair_idx"],
            "task_type": p["task_type"],
            "source_id": p["source_id"],
            "split": p["split"],
            "label_type": p["label_type"],
            "mechanism": p["mechanism"],
            "severity": p["severity"],
            "fail_model": p["fail_model"],
            "pass_model": p["pass_model"],
            "n_prompt": p["n_prompt"],
            "r_start": p["r_start"],
            "r_end": p["r_end"],
            "n_eval_start": p["n_eval_start"],
            "n_eval_end": p["n_eval_end"],
            "m_windows": p["m_windows"],
            "le_1024": p["n_eval_end"] <= 1024,
            "agg_mode": agg_mode,
        }
        for p in pairs
    ]

    le1024_idx = [i for i, p in enumerate(pairs) if p["n_eval_end"] <= 1024]
    prefix_placebo_pairs = [p for p in pairs if p["has_prefix_placebo"]]

    subtype_filters = {
        "Conflict": [i for i, p in enumerate(pairs) if p["mechanism"] == "Conflict"],
        "Baseless Info": [i for i, p in enumerate(pairs) if p["mechanism"] == "Baseless Info"],
        "Evident": [i for i, p in enumerate(pairs) if p["severity"] == "Evident"],
        "Subtle": [i for i, p in enumerate(pairs) if p["severity"] == "Subtle"],
        "Evident Conflict": [i for i, p in enumerate(pairs) if p["label_type"] == "Evident Conflict"],
        "Subtle Conflict": [i for i, p in enumerate(pairs) if p["label_type"] == "Subtle Conflict"],
        "Evident Baseless Info": [i for i, p in enumerate(pairs) if p["label_type"] == "Evident Baseless Info"],
        "Subtle Baseless Info": [i for i, p in enumerate(pairs) if p["label_type"] == "Subtle Baseless Info"],
    }

    for sig in signal_names:
        f_arr = np.empty(n_pairs, dtype=np.float64)
        p_arr = np.empty(n_pairs, dtype=np.float64)
        for i, p in enumerate(pairs):
            a_s, a_e = p["n_eval_start"], p["n_eval_end"]
            fv = agg_span(seq_signals[p["fail_seq_id"]][sig], a_s, a_e, mode=agg_mode)
            pv = agg_span(seq_signals[p["pass_seq_id"]][sig], a_s, a_e, mode=agg_mode)
            f_arr[i] = fv
            p_arr[i] = pv
            per_pair_rows[i][f"{sig}_fail"] = round(fv, 6)
            per_pair_rows[i][f"{sig}_pass"] = round(pv, 6)
            per_pair_rows[i][f"{sig}_diff"] = round(fv - pv, 6)

        primary_stats = bootstrap_paired_scores(
            f_arr, p_arr, n_bootstrap=n_bootstrap, seed=seed
        )

        # Sub-cohort: L <= 1,024 (n_eval_end <= 1024)
        le_stats = (
            bootstrap_paired_scores(
                f_arr[le1024_idx], p_arr[le1024_idx], n_bootstrap=n_bootstrap, seed=seed
            )
            if len(le1024_idx) >= 4
            else None
        )

        # Control View 1: Faithful Pre-Span Prefix Placebo [n_prompt + 5 : n_prompt + r_start)
        if len(prefix_placebo_pairs) >= 4:
            fp_f = np.array(
                [
                    agg_span(
                        seq_signals[p["fail_seq_id"]][sig],
                        p["placebo_eval_start"],
                        p["placebo_eval_end"],
                        mode=agg_mode,
                    )
                    for p in prefix_placebo_pairs
                ],
                dtype=np.float64,
            )
            fp_p = np.array(
                [
                    agg_span(
                        seq_signals[p["pass_seq_id"]][sig],
                        p["placebo_eval_start"],
                        p["placebo_eval_end"],
                        mode=agg_mode,
                    )
                    for p in prefix_placebo_pairs
                ],
                dtype=np.float64,
            )
            placebo_stats = bootstrap_paired_scores(
                fp_f, fp_p, n_bootstrap=n_bootstrap, seed=seed
            )
        else:
            placebo_stats = None

        # Control View 2: Same-Generator-Model Pairing (0 extra forward passes)
        if len(same_gen_pairs) >= 4:
            sg_f = np.array(
                [
                    agg_span(
                        seq_signals[sg["fail_seq_id"]][sig],
                        sg["fail_eval_start"],
                        sg["fail_eval_end"],
                        mode=agg_mode,
                    )
                    for sg in same_gen_pairs
                ],
                dtype=np.float64,
            )
            sg_p = np.array(
                [
                    agg_span(
                        seq_signals[sg["pass_seq_id"]][sig],
                        sg["pass_eval_start"],
                        sg["pass_eval_end"],
                        mode=agg_mode,
                    )
                    for sg in same_gen_pairs
                ],
                dtype=np.float64,
            )
            same_gen_stats = bootstrap_paired_scores(
                sg_f, sg_p, n_bootstrap=n_bootstrap, seed=seed
            )
        else:
            same_gen_stats = None

        # Control View 3: Within-Response Placebo-Subtracted Localization (DiD_AUROC)
        did_stats = evaluate_within_response_did_auroc(pairs, seq_signals, sig)

        # Subtype breakdowns
        sub_out: dict[str, Any] = {}
        for st_name, idxs in subtype_filters.items():
            if len(idxs) >= 4:
                sub_out[st_name] = bootstrap_paired_scores(
                    f_arr[idxs], p_arr[idxs], n_bootstrap=n_bootstrap, seed=seed
                )

        summary_by_sig[sig] = {
            "primary_same_prompt": primary_stats,
            "le_1024_subcohort": le_stats,
            "same_generator_control": same_gen_stats,
            "faithful_prefix_placebo": placebo_stats,
            "within_response_did": did_stats,
            "subtypes": sub_out,
        }

    return summary_by_sig, per_pair_rows


def evaluate_verdict_gates(
    scale_evals: dict[str, dict[str, Any]],
    agg_mode: str = "mean",
) -> dict[str, Any]:
    """Apply pre-registered `Exp SAE-02` verdict gates across `2B` and `9B`."""
    per_scale_gates: dict[str, Any] = {}

    for sc, sig_map in scale_evals.items():
        def _p_roc(s: str) -> float:
            return float(sig_map[s]["primary_same_prompt"]["pooled_auroc"]["mean"])

        def _p_win(s: str) -> float:
            return float(sig_map[s]["primary_same_prompt"]["pairwise_win_rate"]["mean"])

        def _le_roc(s: str) -> float:
            sub = sig_map[s]["le_1024_subcohort"]
            return float(sub["pooled_auroc"]["mean"]) if sub else 0.5

        def _sg_roc(s: str) -> float:
            sg = sig_map[s]["same_generator_control"]
            return float(sg["pooled_auroc"]["mean"]) if sg else 0.5

        def _pl_roc(s: str) -> float:
            pl = sig_map[s]["faithful_prefix_placebo"]
            return float(pl["pooled_auroc"]["mean"]) if pl else 0.5

        odom_lin = _p_roc("Odom_Linear")
        best_blex_roc = max(_p_roc("B_lex_ground"), _p_roc("B_lex_roll"))
        best_blex_win = max(_p_win("B_lex_ground"), _p_win("B_lex_roll"))
        b0_roc, b0_win = _p_roc("B0"), _p_win("B0")
        best_b1_roc = max(_p_roc("B1_roll"), _p_roc("B1_ground"))
        best_b1_win = max(_p_win("B1_roll"), _p_win("B1_ground"))

        non_sae_ceil_roc = max(best_blex_roc, b0_roc, best_b1_roc)
        non_sae_ceil_win = max(best_blex_win, b0_win, best_b1_win)

        # Check S1 candidates (S1_roll and S1_ground)
        s1_checks: dict[str, Any] = {}
        any_s1_go = False
        for s1_cand in ("S1_roll", "S1_ground"):
            lift_roc = _p_roc(s1_cand) - non_sae_ceil_roc
            lift_win = _p_win(s1_cand) - non_sae_ceil_win
            le_ok = _le_roc(s1_cand) > 0.55
            sg_ok = _sg_roc(s1_cand) > 0.55
            pl_ok = _pl_roc(s1_cand) <= 0.58
            cand_go = (lift_roc >= 0.05) and (lift_win >= 0.05) and le_ok and sg_ok and pl_ok
            s1_checks[s1_cand] = {
                "pooled_auroc": round(_p_roc(s1_cand), 6),
                "pairwise_win_rate": round(_p_win(s1_cand), 6),
                "lift_over_all3_baselines_auroc": round(lift_roc, 6),
                "lift_over_all3_baselines_win_rate": round(lift_win, 6),
                "le_1024_auroc": round(_le_roc(s1_cand), 6),
                "same_generator_auroc": round(_sg_roc(s1_cand), 6),
                "faithful_prefix_placebo_auroc": round(_pl_roc(s1_cand), 6),
                "passes_go_sae_grounding_sensor": cand_go,
            }
            if cand_go:
                any_s1_go = True

        # Check D_err against B_lex_nov, B0, B1, AND S1
        best_s1_roc = max(_p_roc("S1_roll"), _p_roc("S1_ground"))
        best_s1_win = max(_p_win("S1_roll"), _p_win("S1_ground"))
        derr_ceil_roc = max(non_sae_ceil_roc, best_s1_roc)
        derr_ceil_win = max(non_sae_ceil_win, best_s1_win)

        derr_lift_roc = _p_roc("D_err") - derr_ceil_roc
        derr_lift_win = _p_win("D_err") - derr_ceil_win
        derr_lift_non_sae_roc = _p_roc("D_err") - non_sae_ceil_roc
        derr_lift_non_sae_win = _p_win("D_err") - non_sae_ceil_win
        odom_null_ok = abs(odom_lin - 0.5000) <= 0.001
        derr_le_ok = _le_roc("D_err") > 0.55 and (_le_roc("D_err") - max(_le_roc("B_lex_ground"), _le_roc("B_lex_roll"), _le_roc("B0"), _le_roc("B1_roll"), _le_roc("B1_ground")) >= 0.05)
        derr_sg_ok = _sg_roc("D_err") > 0.55
        derr_pl_ok = _pl_roc("D_err") <= 0.58
        derr_go = (
            (derr_lift_roc >= 0.05)
            and (derr_lift_win >= 0.05)
            and odom_null_ok
            and derr_le_ok
            and derr_sg_ok
            and derr_pl_ok
        )

        per_scale_gates[sc] = {
            "non_sae_ceiling_auroc": round(non_sae_ceil_roc, 6),
            "non_sae_ceiling_win_rate": round(non_sae_ceil_win, 6),
            "best_B_lex_nov_auroc": round(best_blex_roc, 6),
            "B0_auroc": round(b0_roc, 6),
            "best_B1_auroc": round(best_b1_roc, 6),
            "odom_linear_auroc": round(odom_lin, 6),
            "s1_candidates": s1_checks,
            "d_err_check": {
                "pooled_auroc": round(_p_roc("D_err"), 6),
                "pairwise_win_rate": round(_p_win("D_err"), 6),
                "lift_over_all3_non_sae_auroc": round(derr_lift_non_sae_roc, 6),
                "lift_over_all3_non_sae_win_rate": round(derr_lift_non_sae_win, 6),
                "lift_over_baselines_and_s1_auroc": round(derr_lift_roc, 6),
                "lift_over_baselines_and_s1_win_rate": round(derr_lift_win, 6),
                "le_1024_auroc": round(_le_roc("D_err"), 6),
                "same_generator_auroc": round(_sg_roc("D_err"), 6),
                "faithful_prefix_placebo_auroc": round(_pl_roc("D_err"), 6),
                "odom_null_ok": odom_null_ok,
                "passes_go_dark_matter_sensor": derr_go,
            },
            "GO_SAE_GROUNDING_SENSOR": any_s1_go,
            "GO_DARK_MATTER_HALLUCINATION_SENSOR": derr_go,
        }

    any_s1_either = any(v["GO_SAE_GROUNDING_SENSOR"] for v in per_scale_gates.values())
    any_derr_either = any(v["GO_DARK_MATTER_HALLUCINATION_SENSOR"] for v in per_scale_gates.values())

    if any_s1_either:
        verdict = "GO_SAE_GROUNDING_SENSOR"
    elif any_derr_either:
        verdict = "GO_DARK_MATTER_HALLUCINATION_SENSOR"
    else:
        verdict = "NO_GO_SAE_FALSIFIED_ON_RAGTRUTH"

    return {
        "agg_mode": agg_mode,
        "primary_verdict": verdict,
        "GO_SAE_GROUNDING_SENSOR": any_s1_either,
        "GO_DARK_MATTER_HALLUCINATION_SENSOR": any_derr_either,
        "NO_GO_SAE_FALSIFIED_ON_RAGTRUTH": not (any_s1_either or any_derr_either),
        "per_scale": per_scale_gates,
    }


def render_markdown_report(results: dict[str, Any]) -> str:
    v_mean = results["verdict_mean"]
    v_max = results["verdict_max"]
    ev_mean = results["primary_data2txt_mean"]
    lines = [
        "# Exp SAE-02 — `ParticleMedia/RAGTruth` (`Data2txt`) Counterfactual Falsification Report",
        "",
        f"- **Primary Machine-Readable Verdict (`mean` window agg)**: `{v_mean['primary_verdict']}`",
        f"- **Secondary Onset-Peak Verdict (`max` window agg)**: `{v_max['primary_verdict']}`",
        f"- **Primary Cohort**: `N = {results['n_primary_pairs']}` Same-Prompt, Exact-Offset `Data2txt` pairs (`{results['n_unique_sequences']}` sequences, `SEED = {results['seed']}`)",
        f"- **Positional Null Verification**: `Odom_Linear == {ev_mean['2B']['Odom_Linear']['primary_same_prompt']['pooled_auroc']['mean']:.4f}` (`±0.0000` across `fail_seq` vs `pass_seq`)",
        "",
        "## 1. Paired `2B` vs `9B` Results Across All Controls (`Data2txt`, `mean` Span Score, 1,000-Bootstrap 95% CIs)",
        "",
        "| Scale | Signal | Pairwise Win Rate [95% CI] | Pooled AUROC [95% CI] | Pooled PR-AUC | `L<=1024` AUROC | Same-Gen AUROC | Prefix Placebo AUROC | Within-Resp `DiD_AUROC` |",
        "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]

    for sc in ("2B", "9B"):
        if sc not in ev_mean:
            continue
        smap = ev_mean[sc]
        for sig in ALL_REPORT_SIGNALS:
            if sig not in smap:
                continue
            row = smap[sig]
            p = row["primary_same_prompt"]
            wr = p["pairwise_win_rate"]
            roc = p["pooled_auroc"]
            pr = p["pooled_pr_auc"]["mean"]
            le = row["le_1024_subcohort"]["pooled_auroc"]["mean"] if row["le_1024_subcohort"] and isinstance(row["le_1024_subcohort"].get("pooled_auroc"), dict) else (row["le_1024_subcohort"]["pooled_auroc"] if row["le_1024_subcohort"] else float("nan"))
            sg = row["same_generator_control"]["pooled_auroc"]["mean"] if row["same_generator_control"] else float("nan")
            pl = row["faithful_prefix_placebo"]["pooled_auroc"]["mean"] if row["faithful_prefix_placebo"] and isinstance(row["faithful_prefix_placebo"].get("pooled_auroc"), dict) else (row["faithful_prefix_placebo"]["pooled_auroc"] if row["faithful_prefix_placebo"] else float("nan"))
            did = row["within_response_did"]["did_auroc"]
            lines.append(
                f"| `{sc}` | `{sig}` | "
                f"{wr['mean']:.4f} [{wr['ci95_low']:.4f}, {wr['ci95_high']:.4f}] | "
                f"{roc['mean']:.4f} [{roc['ci95_low']:.4f}, {roc['ci95_high']:.4f}] | "
                f"{pr:.4f} | {le:.4f} | {sg:.4f} | {pl:.4f} | {did:+.4f} |"
            )

    sample_sc = next(iter(ev_mean.values()))
    sample_sig = next((s for s in ALL_REPORT_SIGNALS[1:] if s in sample_sc), None)
    st_ref = sample_sc[sample_sig]["subtypes"] if sample_sig else {}
    n_conf = st_ref.get("Conflict", {}).get("n_pairs", 0)
    n_base = st_ref.get("Baseless Info", {}).get("n_pairs", 0)
    n_evid = st_ref.get("Evident", {}).get("n_pairs", 0)
    n_subt = st_ref.get("Subtle", {}).get("n_pairs", 0)

    lines.extend(
        [
            "",
            "## 2. Hallucination Subtype Breakdown (`Conflict` vs `Baseless Info`, `Evident` vs `Subtle` — Pooled AUROC, `mean` agg)",
            "",
            f"| Scale | Signal | `Conflict` (n={n_conf}) | `Baseless Info` (n={n_base}) | `Evident` (n={n_evid}) | `Subtle` (n={n_subt}) |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for sc in ("2B", "9B"):
        if sc not in ev_mean:
            continue
        smap = ev_mean[sc]
        for sig in ALL_REPORT_SIGNALS[1:]:
            if sig not in smap:
                continue
            st = smap[sig]["subtypes"]
            c_roc = st.get("Conflict", {}).get("pooled_auroc", {}).get("mean", float("nan"))
            b_roc = st.get("Baseless Info", {}).get("pooled_auroc", {}).get("mean", float("nan"))
            e_roc = st.get("Evident", {}).get("pooled_auroc", {}).get("mean", float("nan"))
            s_roc = st.get("Subtle", {}).get("pooled_auroc", {}).get("mean", float("nan"))
            lines.append(f"| `{sc}` | `{sig}` | {c_roc:.4f} | {b_roc:.4f} | {e_roc:.4f} | {s_roc:.4f} |")

    lines.extend(
        [
            "",
            "## 3. Secondary Onset-Peak (`max` Across `M_i` Windows) Summary",
            "",
            "| Scale | Signal | Pairwise Win Rate | Pooled AUROC | `L<=1024` AUROC | Same-Gen AUROC | Prefix Placebo AUROC |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    ev_max = results["primary_data2txt_max"]
    for sc in ("2B", "9B"):
        if sc not in ev_max:
            continue
        smap = ev_max[sc]
        for sig in ALL_REPORT_SIGNALS[1:]:
            if sig not in smap:
                continue
            row = smap[sig]
            wr = row["primary_same_prompt"]["pairwise_win_rate"]["mean"]
            roc = row["primary_same_prompt"]["pooled_auroc"]["mean"]
            le = row["le_1024_subcohort"]["pooled_auroc"]["mean"] if row["le_1024_subcohort"] else float("nan")
            sg = row["same_generator_control"]["pooled_auroc"]["mean"] if row["same_generator_control"] else float("nan")
            pl = row["faithful_prefix_placebo"]["pooled_auroc"]["mean"] if row["faithful_prefix_placebo"] else float("nan")
            lines.append(f"| `{sc}` | `{sig}` | {wr:.4f} | {roc:.4f} | {le:.4f} | {sg:.4f} | {pl:.4f} |")

    lines.extend(
        [
            "",
            "## 4. Pre-Registered Verdict Gate Audit (`mean` & `max`)",
            "",
            "```json",
            json.dumps({"verdict_mean": v_mean, "verdict_max": v_max}, indent=2),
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
    print(f"[exp_sae_02] Device={device} ({gpu_name}, {vram_gb} GiB), S2 batch={eff_s2_batch}", flush=True)

    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    sequences: dict[str, dict[str, Any]] = bundle["sequences"]
    primary_pairs: list[dict[str, Any]] = bundle["primary_pairs"]
    same_gen_pairs: list[dict[str, Any]] = bundle["same_generator_pairs"]
    qa_control_pairs: list[dict[str, Any]] = bundle.get("qa_control_pairs", [])
    bos_token_id = int(bundle.get("bos_token_id", 2))

    seq_ids_sorted = sorted(sequences.keys())
    print(
        f"[exp_sae_02] Loaded {len(seq_ids_sorted)} unique sequences, "
        f"{len(primary_pairs)} Data2txt Same-Prompt pairs, "
        f"{len(same_gen_pairs)} Same-Generator pairs, "
        f"{len(qa_control_pairs)} QA control pairs",
        flush=True,
    )

    eval_mean_by_scale: dict[str, dict[str, Any]] = {}
    eval_max_by_scale: dict[str, dict[str, Any]] = {}
    qa_mean_by_scale: dict[str, dict[str, Any]] = {}
    all_csv_rows: list[dict[str, Any]] = []
    scale_timings: dict[str, Any] = {}

    all_scored_signals = LEXICAL_SIGNALS + MODEL_SIGNALS

    for spec in SCALE_SPECS:
        sc = spec["scale"]
        t_sc_0 = time.time()
        print(
            f"\n[exp_sae_02] === Loading Scale {sc}: {spec['model_id']} + "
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
        print(f"[exp_sae_02] Loaded {sc} model + SAE in {load_sec:.2f}s", flush=True)

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        t_eval_0 = time.time()
        seq_signals: dict[str, dict[str, np.ndarray]] = {}

        for idx, sid_key in enumerate(seq_ids_sorted):
            srec = sequences[sid_key]
            input_ids = srec["input_ids"]
            n_prompt = int(srec["n_prompt"])

            with torch.no_grad():
                nll_bits, h_layer = forward_full_sequence(
                    model=model,
                    input_ids_1d=input_ids,
                    layer_idx=spec["layer_idx"],
                )
                b0 = compute_b0_full(nll_bits)
                b1_roll, b1_ground = compute_b1_roll_and_ground_full(h_layer, n_prompt=n_prompt)
                s1_derr = compute_s1_and_derr_full(h_layer, sae=sae, n_prompt=n_prompt)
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
                "B_lex_ground": srec["B_lex_ground"].numpy().astype(np.float64),
                "B_lex_roll": srec["B_lex_roll"].numpy().astype(np.float64),
                "B_err_kw": srec["B_err_kw"].numpy().astype(np.float64),
                "B0": b0,
                "B1_roll": b1_roll,
                "B1_ground": b1_ground,
                "S1_roll": s1_derr["S1_roll"],
                "S1_ground": s1_derr["S1_ground"],
                "S1_roll_l1": s1_derr["S1_roll_l1"],
                "S1_ground_l1": s1_derr["S1_ground_l1"],
                "S2_roll": s2_roll,
                "D_err": s1_derr["D_err"],
            }

            if (idx + 1) % 20 == 0 or (idx + 1) == len(seq_ids_sorted):
                print(
                    f"[exp_sae_02][{sc}] Scored {idx + 1}/{len(seq_ids_sorted)} sequences "
                    f"({time.time() - t_eval_0:.1f}s elapsed)",
                    flush=True,
                )

        sc_mean, csv_mean = evaluate_cohort_all_views(
            pairs=primary_pairs,
            same_gen_pairs=same_gen_pairs,
            seq_signals=seq_signals,
            signal_names=all_scored_signals,
            agg_mode="mean",
        )
        sc_max, csv_max = evaluate_cohort_all_views(
            pairs=primary_pairs,
            same_gen_pairs=same_gen_pairs,
            seq_signals=seq_signals,
            signal_names=all_scored_signals,
            agg_mode="max",
        )
        eval_mean_by_scale[sc] = sc_mean
        eval_max_by_scale[sc] = sc_max

        for row in csv_mean + csv_max:
            all_csv_rows.append({"scale": sc, **row})

        if qa_control_pairs:
            qa_mean, _ = evaluate_cohort_all_views(
                pairs=qa_control_pairs,
                same_gen_pairs=[],
                seq_signals=seq_signals,
                signal_names=all_scored_signals,
                agg_mode="mean",
            )
            qa_mean_by_scale[sc] = qa_mean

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
            f"[exp_sae_02][{sc}] Finished in {scale_timings[sc]['total_scale_sec']}s "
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
                print(f"[exp_sae_02] Purged ephemeral 2B HF cache at {hf_home}", flush=True)

    verdict_mean = evaluate_verdict_gates(eval_mean_by_scale, agg_mode="mean")
    verdict_max = evaluate_verdict_gates(eval_max_by_scale, agg_mode="max")

    results: dict[str, Any] = {
        "experiment": "Exp SAE-02",
        "dataset": "ParticleMedia/RAGTruth",
        "primary_task_type": "Data2txt",
        "seed": int(bundle.get("seed", BOOTSTRAP_SEED)),
        "n_primary_pairs": len(primary_pairs),
        "n_same_generator_pairs": len(same_gen_pairs),
        "n_qa_control_pairs": len(qa_control_pairs),
        "n_unique_sequences": len(seq_ids_sorted),
        "device": {"type": str(device), "gpu_name": gpu_name, "total_vram_gb": vram_gb},
        "scale_specs": list(SCALE_SPECS),
        "scale_timings": scale_timings,
        "total_wall_sec": round(time.time() - t_start_all, 2),
        "primary_verdict": verdict_mean["primary_verdict"],
        "verdict_mean": verdict_mean,
        "verdict_max": verdict_max,
        "primary_data2txt_mean": eval_mean_by_scale,
        "primary_data2txt_max": eval_max_by_scale,
        "qa_le1024_control_mean": qa_mean_by_scale if qa_mean_by_scale else None,
    }

    # Write per_pair_metrics.csv, results.json, report.md
    csv_path = out_dir / "per_pair_metrics.csv"
    if all_csv_rows:
        fieldnames = list(all_csv_rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_csv_rows)

    (out_dir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    (out_dir / "report.md").write_text(render_markdown_report(results), encoding="utf-8")
    print(f"\n[exp_sae_02] Verdict (mean) = {verdict_mean['primary_verdict']} | Verdict (max) = {verdict_max['primary_verdict']}", flush=True)
    return results


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Exp SAE-02 GPU Runner")
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--s2-batch-size", type=int, default=1024)
    p.add_argument("--no-purge-cache", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    import os

    args = _parse_args()
    run_gpu_experiment(
        bundle_path=args.bundle,
        out_dir=args.out_dir,
        s2_batch_size=args.s2_batch_size,
        purge_2b_cache=not args.no_purge_cache,
    )
