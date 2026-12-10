#!/usr/bin/env python3
"""Exp SAE-01 Remote GPU Runner & Pre-Registered Stage C Verdict Evaluator.

Evaluates the paired 2-point Renormalization Group (RG) scale test (`2B` vs `9B`)
on the frozen `N = 30` uncurated `RCAEval` RE2 log bundle (`frozen_30_bundle.pt`):
  - Scale 2B: `google/gemma-2-2b` + SAELens `gemma-scope-2b-pt-res-canonical`
              (`layer_12/width_16k/canonical`)
  - Scale 9B: `google/gemma-2-9b` + SAELens `gemma-scope-9b-pt-res-canonical`
              (`layer_20/width_16k/canonical`)

Signals on sliding 5-token suffixes `[n-5 : n]` (`n in 64 .. T`, prefix `1 .. n-6`):
  - `B0`: `max_{t in [n-5:n]} (-log2 P(x_t | x_{<t}))`
  - `B1`: `max_{t in [n-5:n]} (1 - cos(h_t, mean(h_{1..n-6})))` (float32 running prefix mean)
  - `S1`: count of distinct active SAE latents (`z_{t,i} > 0` in `[n-5:n]`) unseen in `seen[1..n-6]`
  - `S1_l1_novel`: secondary sum of normalized jumps `max_{t in [n-5:n]} (z_{t,i} * ||d_i||_2 / ||h_t||_2)`
                   over unseen active latents
  - `S2`: batched isolated 5-token windows (`batch_size = 1024`) through base model up to target
          layer + same SAE, counting active latents unseen in isolated prefix bitmask `seen_iso[1..n-6]`
  - `D_err`: `max_{t in [n-5:n]} (||h_t - h_hat_t||_2 / ||h_t||_2)`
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
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch
import torch.nn.functional as F

PRIMARY_SIGNALS = ("B0", "B1", "S1", "S1_l1_novel", "S2", "D_err")
BOOTSTRAP_ITERS = 1000
BOOTSTRAP_SEED = 20261210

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
    """Lightweight control-flow exception to halt base model after target layer in S2."""


# ---------------------------------------------------------------------------
# Pure Tensor Signal Kernels (CPU & GPU compatible, unit-tested in Gate 4)
# ---------------------------------------------------------------------------


def compute_b0_windows(
    token_nll_bits: torch.Tensor,
    burn_in_n: int = 64,
    window_len: int = 5,
) -> np.ndarray:
    """`B0[n] = max_{t in [n-5 : n]} (-log2 P(x_t | x_{<t}))` for `n in burn_in_n .. T`.

    `token_nll_bits`: shape `[T]` float32 where `token_nll_bits[t] = -log2 P(x_t | x_{<t})` for `t >= 1`.
    """
    t_len = int(token_nll_bits.shape[0])
    assert t_len >= burn_in_n >= window_len + 2
    # token_nll_bits.unfold(0, 5, 1) at index s has slice [s : s + 5].
    # For n = burn_in_n, slice is [burn_in_n - 5 : burn_in_n] -> s = burn_in_n - 5 .. T - 5.
    wins = token_nll_bits.float().unfold(0, window_len, 1)[burn_in_n - window_len : t_len - window_len + 1]
    b0 = wins.max(dim=-1).values
    return b0.detach().cpu().numpy().astype(np.float64)


def compute_b1_windows(
    h: torch.Tensor,
    burn_in_n: int = 64,
    window_len: int = 5,
) -> np.ndarray:
    """`B1[n] = max_{t in [n-5 : n]} (1 - cos(h_t, mean(h_{1..n-6})))` in `float32`.

    `h`: shape `[T, d_model]`, index `0` is `<bos>`, content tokens at `1 .. T-1`.
    For window `n` (`[n-5 : n]`), running prefix is `h[1 : n-5]` (indices `1 .. n-6`).
    """
    t_len, _d = h.shape
    assert t_len >= burn_in_n >= window_len + 2
    # Accumulate sum in float64 to avoid drift over 12k tokens, then cast prefix mean to float32
    h_content = h[1:].to(torch.float64)  # [T-1, d], index k corresponds to h[k + 1]
    csum = torch.cumsum(h_content, dim=0)  # csum[m - 1] = sum_{j=1}^{m} h[j]

    # For n in burn_in_n .. T, last prefix index is m = n - 6 (count = n - 6 >= 58).
    # In csum (0-indexed from j=1), sum_{j=1}^{m} h[j] is at csum[m - 1] = csum[n - 7].
    m_counts = torch.arange(
        burn_in_n - 6, t_len - 5, device=h.device, dtype=torch.float64
    ).unsqueeze(-1)  # [W, 1]
    prefix_sums = csum[burn_in_n - 7 : t_len - 6]  # [W, d]
    prefix_means_f32 = (prefix_sums / m_counts).to(torch.float32)  # [W, d]

    # Sliding 5-token windows h[n-5 : n] for n in burn_in_n .. T
    h_f32 = h.to(torch.float32)
    # unfold(0, 5, 1) on [T, d] returns [T - 4, d, 5] -> transpose to [T - 4, 5, d]
    h_wins = h_f32.unfold(0, window_len, 1).permute(0, 2, 1)[
        burn_in_n - window_len : t_len - window_len + 1
    ]  # [W, 5, d]

    mu_norm = F.normalize(prefix_means_f32, p=2.0, dim=-1, eps=1e-12)  # [W, d]
    hw_norm = F.normalize(h_wins, p=2.0, dim=-1, eps=1e-12)  # [W, 5, d]
    cos_sim = (hw_norm * mu_norm.unsqueeze(1)).sum(dim=-1)  # [W, 5]
    b1 = (1.0 - cos_sim).max(dim=-1).values
    return b1.detach().cpu().numpy().astype(np.float64)


def compute_s1_and_derr_windows(
    h: torch.Tensor,
    sae: Any,
    burn_in_n: int = 64,
    window_len: int = 5,
    sae_chunk_size: int = 2048,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute `S1`, `S1_l1_novel`, and `D_err` across windows `n in burn_in_n .. T`.

    Returns `(s1, s1_l1_novel, d_err)` each of shape `[T - burn_in_n + 1]`.
    """
    t_len, _d_model = h.shape
    n_windows = t_len - burn_in_n + 1
    device = h.device
    sae_dtype = sae.W_enc.dtype
    d_sae = int(sae.W_dec.shape[0])
    dec_norm = torch.linalg.vector_norm(sae.W_dec.to(torch.float32), dim=-1)  # [d_sae]

    rel_err_tok = torch.zeros(t_len, device=device, dtype=torch.float32)
    # Track earliest firing token t >= 1 for each latent i
    inf_idx = t_len + 10
    first_seen = torch.full((d_sae,), inf_idx, device=device, dtype=torch.long)
    # Also store normalized jump values ONLY at tokens [first_seen[i] .. min(T-1, first_seen[i]+4)]
    # Shape [d_sae, 5]: offset k in 0..4 stores jump at token (first_seen[i] + k)
    first_5_jumps = torch.zeros((d_sae, window_len), device=device, dtype=torch.float32)

    with torch.no_grad():
        for s in range(0, t_len, sae_chunk_size):
            e = min(t_len, s + sae_chunk_size)
            h_chunk_f32 = h[s:e].to(torch.float32)
            z_chunk = sae.encode(h_chunk_f32.to(sae_dtype)).to(torch.float32)  # [C, d_sae]
            h_hat = sae.decode(z_chunk.to(sae_dtype)).to(torch.float32)  # [C, d_model]

            h_norm = torch.linalg.vector_norm(h_chunk_f32, dim=-1).clamp_min(1e-12)  # [C]
            diff_norm = torch.linalg.vector_norm(h_chunk_f32 - h_hat, dim=-1)
            rel_err_tok[s:e] = diff_norm / h_norm

            # Content tokens strictly t >= 1 for prefix/novelty tracking
            c_start = 1 if s == 0 else 0
            if e <= c_start:
                continue
            z_sub = z_chunk[c_start:]  # [C', d_sae], global token indices (s + c_start) .. (e - 1)
            h_norm_sub = h_norm[c_start:]  # [C']
            g_start = s + c_start

            active_sub = z_sub > 0.0  # [C', d_sae]
            any_in_chunk = active_sub.any(dim=0)  # [d_sae]
            newly_seen_mask = (first_seen == inf_idx) & any_in_chunk
            if newly_seen_mask.any():
                new_latents = torch.nonzero(newly_seen_mask, as_tuple=False).squeeze(-1)
                # argmax on uint8/int gives first True index along dim 0 (int64)
                local_first = active_sub[:, new_latents].to(torch.uint8).argmax(dim=0)
                first_seen[new_latents] = g_start + local_first

            # Fill first_5_jumps for any latent whose [first_seen .. first_seen + 4] overlaps [g_start, e)
            overlap_mask = (first_seen < e) & ((first_seen + window_len) > g_start)
            if overlap_mask.any():
                ov_latents = torch.nonzero(overlap_mask, as_tuple=False).squeeze(-1)
                f_idx = first_seen[ov_latents]  # [M]
                for k_off in range(window_len):
                    tok_pos = f_idx + k_off  # [M]
                    in_range = (tok_pos >= g_start) & (tok_pos < e)
                    if in_range.any():
                        lat_k = ov_latents[in_range]
                        local_t = (tok_pos[in_range] - g_start).long()
                        z_vals = z_sub[local_t, lat_k]
                        valid_z = z_vals > 0.0
                        if valid_z.any():
                            lat_vz = lat_k[valid_z]
                            lt_vz = local_t[valid_z]
                            zv = z_vals[valid_z]
                            jumps = zv * dec_norm[lat_vz] / h_norm_sub[lt_vz]
                            first_5_jumps[lat_vz, k_off] = jumps

    # 1. D_err[n] = max_{t in [n-5 : n]} rel_err_tok[t]
    d_err_wins = rel_err_tok.unfold(0, window_len, 1)[
        burn_in_n - window_len : t_len - window_len + 1
    ]
    d_err = d_err_wins.max(dim=-1).values

    # 2. S1[n]: latent i is active in [n-5 : n] and unseen in [1 .. n-6]
    #    iff first_seen[i] in {n-5, n-4, n-3, n-2, n-1}.
    valid_seen = first_seen[first_seen < t_len].long()
    first_counts = torch.zeros(t_len, device=device, dtype=torch.int64)
    if valid_seen.numel() > 0:
        ones = torch.ones_like(valid_seen, dtype=torch.int64)
        first_counts.scatter_add_(0, valid_seen, ones)
    s1_wins = first_counts.unfold(0, window_len, 1)[
        burn_in_n - window_len : t_len - window_len + 1
    ].sum(dim=-1)

    # 3. S1_l1_novel[n]: for each latent i with f_i = first_seen[i] < T,
    #    it is unseen & active strictly in windows n = f_i + 1 .. min(T, f_i + 5).
    #    In window n = f_i + m (m in 1..5, slice [f_i + m - 5 : f_i + m]),
    #    since z_{t, i} == 0 for all t < f_i, max_{t in [n-5:n]} jump_{t,i}
    #    equals max_{k_off in 0 .. m-1} first_5_jumps[i, k_off] (cumulative max over k_off!).
    s1_l1_all_n = torch.zeros(t_len + window_len + 2, device=device, dtype=torch.float32)
    ever_latents = torch.nonzero(first_seen < t_len, as_tuple=False).squeeze(-1)
    if ever_latents.numel() > 0:
        f_pos = first_seen[ever_latents].long()  # [M]
        cum_max_jumps = torch.cummax(first_5_jumps[ever_latents], dim=-1).values  # [M, 5]
        for m_step in range(1, window_len + 1):
            win_n = f_pos + m_step  # window index n in 1 .. T + 5
            s1_l1_all_n.scatter_add_(0, win_n, cum_max_jumps[:, m_step - 1])
    s1_l1_novel = s1_l1_all_n[burn_in_n : t_len + 1]
    assert s1_l1_novel.shape[0] == n_windows

    return (
        s1_wins.detach().cpu().numpy().astype(np.float64),
        s1_l1_novel.detach().cpu().numpy().astype(np.float64),
        d_err.detach().cpu().numpy().astype(np.float64),
    )


def compute_s2_from_iso_active(
    iso_active_by_m: torch.Tensor,
    t_len: int,
    burn_in_n: int = 64,
    window_len: int = 5,
) -> np.ndarray:
    """Compute `S2[n]` (`n in burn_in_n .. T`) from isolated 5-token window active masks.

    `iso_active_by_m`: bool tensor of shape `[T + 1, d_sae]` where row `m` (`m in 6 .. T`)
    is the OR of active SAE latents across the 5 content tokens of isolated window `tokens[m-5 : m]`.
    At window `n`, `seen_iso[1 .. n-6]` is the union over all strictly preceding non-overlapping
    isolated windows `m in 6 .. n-5` (covering strictly tokens `1 .. n-6`).
    """
    assert iso_active_by_m.shape[0] == t_len + 1
    device = iso_active_by_m.device
    d_sae = iso_active_by_m.shape[1]
    inf_m = t_len + 10

    valid_rows = iso_active_by_m[6 : t_len + 1]  # [T - 5, d_sae], index 0 -> m = 6
    ever = valid_rows.any(dim=0)
    first_m = torch.full((d_sae,), inf_m, device=device, dtype=torch.long)
    if ever.any():
        ev_idx = torch.nonzero(ever, as_tuple=False).squeeze(-1)
        first_m[ev_idx] = 6 + valid_rows[:, ev_idx].to(torch.uint8).argmax(dim=0)

    n_vals = torch.arange(burn_in_n, t_len + 1, device=device, dtype=torch.long)  # [W]
    # Unseen in m = 6 .. n - 5  <=>  first_m > (n - 5)
    s2_out = torch.zeros(n_vals.shape[0], device=device, dtype=torch.int64)
    # Chunk over windows to keep bool temporary tiny
    for ws in range(0, n_vals.shape[0], 1024):
        we = min(n_vals.shape[0], ws + 1024)
        n_chunk = n_vals[ws:we]  # [B]
        act_chunk = iso_active_by_m[n_chunk]  # [B, d_sae]
        unseen_chunk = first_m.unsqueeze(0) > (n_chunk.unsqueeze(1) - window_len)  # [B, d_sae]
        s2_out[ws:we] = (act_chunk & unseen_chunk).sum(dim=-1)

    return s2_out.detach().cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# Base Model + SAE Forward Helpers (Full Prefix & Early-Exit Batched S2)
# ---------------------------------------------------------------------------


def forward_full_trace(
    model: Any,
    input_ids_1d: torch.Tensor,
    layer_idx: int,
    logits_chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single full-context causal pass returning `(token_nll_bits [T], h_layer [T, d_model])`."""
    device = next(model.parameters()).device
    ids = input_ids_1d.to(device=device, dtype=torch.long).unsqueeze(0)  # [1, T]
    t_len = ids.shape[1]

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
            last_hidden = base_out.last_hidden_state[0]  # [T, d_model]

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


def forward_isolated_windows_s2(
    model: Any,
    sae: Any,
    input_ids_1d: torch.Tensor,
    layer_idx: int,
    bos_token_id: int = 2,
    burn_in_n: int = 64,
    window_len: int = 5,
    batch_size: int = 1024,
) -> np.ndarray:
    """Batched isolated 5-token windows through base model up to `layer_idx` + `sae`."""
    device = next(model.parameters()).device
    ids = input_ids_1d.to(device=device, dtype=torch.long)
    t_len = int(ids.shape[0])
    d_sae = int(sae.W_dec.shape[0])
    sae_dtype = sae.W_enc.dtype

    # Build all isolated 5-token windows for m in 6 .. T: tokens[m-5 : m] (starts at index 1..T-5)
    # Prepend <bos> (token 2) at position 0 as required by Gemma-2 / Gemma-Scope (prepend_bos=True).
    content_wins = ids[1:].unfold(0, window_len, 1)  # [T - 5, 5], row j corresponds to m = j + 6
    n_iso = content_wins.shape[0]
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
                batch_ids = iso_inputs[bs:be]  # [B, 6]
                try:
                    backbone(input_ids=batch_ids, use_cache=False)
                except _EarlyExitTargetLayer:
                    pass
                # Content tokens of the 5-token window are at positions 1..5 (excluding <bos> at 0)
                h_win5 = captured["h_batch"][:, 1 : 1 + window_len, :].to(sae_dtype)  # [B, 5, d]
                z_iso = sae.encode(h_win5)  # [B, 5, d_sae]
                iso_active_by_m[6 + bs : 6 + be] = (z_iso > 0).any(dim=1)
                del captured["h_batch"], h_win5, z_iso
    finally:
        h1.remove()
        if h2 is not None:
            h2.remove()

    return compute_s2_from_iso_active(
        iso_active_by_m, t_len=t_len, burn_in_n=burn_in_n, window_len=window_len
    )


# ---------------------------------------------------------------------------
# Per-Trace Metrics, 1,000-Bootstrap 95% CIs & Pre-Registered Stage C Verdict
# ---------------------------------------------------------------------------


def compute_uuid_fpr_at_80r(
    scores_pos: np.ndarray,
    scores_uuid_neg: np.ndarray,
    target_recall: float = 0.80,
) -> tuple[float, float]:
    """Compute `(interpolated_roc_fpr_at_80r, raw_step_fpr_at_80r)` on positives vs UUID negatives.

    `interpolated_roc_fpr_at_80r` evaluates exact Neyman-Pearson linear interpolation along the
    empirical ROC curve (`sklearn.metrics.roc_curve`) at `TPR = 0.80`, ensuring discrete counts
    (`S1`, `S2`) and continuous scores (`B0`, `B1`, `D_err`) are compared on the exact same ROC curve.
    """
    y_sub = np.concatenate(
        [np.ones(len(scores_pos), dtype=np.int32), np.zeros(len(scores_uuid_neg), dtype=np.int32)]
    )
    s_sub = np.concatenate([scores_pos.astype(np.float64), scores_uuid_neg.astype(np.float64)])
    fpr, tpr, _ = roc_curve(y_sub, s_sub)
    fpr_interp = float(np.interp(target_recall, tpr, fpr))

    # Raw non-interpolated threshold check for diagnostic transparency
    pos_sorted_desc = np.sort(scores_pos)[::-1]
    k80 = max(1, int(math.ceil(target_recall * len(pos_sorted_desc))))
    tau80 = pos_sorted_desc[k80 - 1]
    fpr_raw = float(np.mean(scores_uuid_neg >= tau80))
    return fpr_interp, fpr_raw


def evaluate_trace_signals(
    signals: dict[str, np.ndarray],
    y_primary: np.ndarray,
    y_any_onset: np.ndarray,
    has_uuid_or_hex: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute `PR-AUC`, `AUROC`, `UUID_FPR@80R`, and secondary `any_onset` metrics for one trace."""
    valid_p = (y_primary == 0) | (y_primary == 1)
    y_p = y_primary[valid_p].astype(np.int32)
    pos_mask = y_primary == 1
    uuid_neg_mask = (y_primary == 0) & has_uuid_or_hex

    valid_any = (y_any_onset == 0) | (y_any_onset == 1)
    y_a = y_any_onset[valid_any].astype(np.int32)

    out: dict[str, dict[str, float]] = {}
    for sig_name, arr in signals.items():
        s_p = arr[valid_p]
        pr_auc = float(average_precision_score(y_p, s_p))
        auroc = float(roc_auc_score(y_p, s_p))
        fpr_80, fpr_80_raw = compute_uuid_fpr_at_80r(arr[pos_mask], arr[uuid_neg_mask], 0.80)

        s_a = arr[valid_any]
        any_pr = float(average_precision_score(y_a, s_a))
        any_roc = float(roc_auc_score(y_a, s_a))
        out[sig_name] = {
            "pr_auc": pr_auc,
            "auroc": auroc,
            "uuid_fpr_at_80r": fpr_80,
            "uuid_fpr_at_80r_raw": fpr_80_raw,
            "any_onset_pr_auc": any_pr,
            "any_onset_auroc": any_roc,
        }
    return out


def bootstrap_mean_ci(
    values: np.ndarray,
    boot_indices: np.ndarray,
) -> dict[str, float]:
    """Compute point estimate (`mean`) and 95% bootstrap percentile CI `[ci_low, ci_high]`."""
    point = float(np.mean(values))
    boot_means = np.mean(values[boot_indices], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": round(point, 6),
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
    }


def evaluate_stage_c_verdict(
    per_scale_trace_metrics: dict[str, list[dict[str, Any]]],
    n_bootstrap: int = BOOTSTRAP_ITERS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Apply exact unmodified Stage C pre-registered verdict gates + 1,000-bootstrap 95% CIs."""
    scales_present = sorted(per_scale_trace_metrics.keys())
    n_traces = len(per_scale_trace_metrics[scales_present[0]])
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_traces, size=(n_bootstrap, n_traces))

    macro_summary: dict[str, dict[str, Any]] = {}
    lifts_summary: dict[str, dict[str, Any]] = {}

    for sc in scales_present:
        rows = per_scale_trace_metrics[sc]
        assert len(rows) == n_traces
        macro_summary[sc] = {}
        for sig in PRIMARY_SIGNALS:
            pr_arr = np.array([r["metrics"][sig]["pr_auc"] for r in rows], dtype=np.float64)
            roc_arr = np.array([r["metrics"][sig]["auroc"] for r in rows], dtype=np.float64)
            ufpr_arr = np.array(
                [r["metrics"][sig]["uuid_fpr_at_80r"] for r in rows], dtype=np.float64
            )
            ufpr_raw_arr = np.array(
                [r["metrics"][sig]["uuid_fpr_at_80r_raw"] for r in rows], dtype=np.float64
            )
            any_pr_arr = np.array(
                [r["metrics"][sig]["any_onset_pr_auc"] for r in rows], dtype=np.float64
            )
            any_roc_arr = np.array(
                [r["metrics"][sig]["any_onset_auroc"] for r in rows], dtype=np.float64
            )
            macro_summary[sc][sig] = {
                "macro_pr_auc": bootstrap_mean_ci(pr_arr, boot_idx),
                "macro_auroc": bootstrap_mean_ci(roc_arr, boot_idx),
                "uuid_fpr_at_80r": bootstrap_mean_ci(ufpr_arr, boot_idx),
                "uuid_fpr_at_80r_raw": bootstrap_mean_ci(ufpr_raw_arr, boot_idx),
                "any_onset_macro_pr_auc": bootstrap_mean_ci(any_pr_arr, boot_idx),
                "any_onset_macro_auroc": bootstrap_mean_ci(any_roc_arr, boot_idx),
            }

        # Paired lifts on the same backbone
        s1_pr = np.array([r["metrics"]["S1"]["pr_auc"] for r in rows])
        b0_pr = np.array([r["metrics"]["B0"]["pr_auc"] for r in rows])
        b1_pr = np.array([r["metrics"]["B1"]["pr_auc"] for r in rows])
        s2_pr = np.array([r["metrics"]["S2"]["pr_auc"] for r in rows])
        derr_pr = np.array([r["metrics"]["D_err"]["pr_auc"] for r in rows])

        s1_roc = np.array([r["metrics"]["S1"]["auroc"] for r in rows])
        b0_roc = np.array([r["metrics"]["B0"]["auroc"] for r in rows])
        b1_roc = np.array([r["metrics"]["B1"]["auroc"] for r in rows])
        s2_roc = np.array([r["metrics"]["S2"]["auroc"] for r in rows])
        derr_roc = np.array([r["metrics"]["D_err"]["auroc"] for r in rows])

        s1_uf = np.array([r["metrics"]["S1"]["uuid_fpr_at_80r"] for r in rows])
        b0_uf = np.array([r["metrics"]["B0"]["uuid_fpr_at_80r"] for r in rows])
        b1_uf = np.array([r["metrics"]["B1"]["uuid_fpr_at_80r"] for r in rows])

        lifts_summary[sc] = {
            "S1_minus_B0_pr_auc": bootstrap_mean_ci(s1_pr - b0_pr, boot_idx),
            "S1_minus_B1_pr_auc": bootstrap_mean_ci(s1_pr - b1_pr, boot_idx),
            "S1_minus_B0_auroc": bootstrap_mean_ci(s1_roc - b0_roc, boot_idx),
            "S1_minus_B1_auroc": bootstrap_mean_ci(s1_roc - b1_roc, boot_idx),
            "S1_minus_S2_pr_auc": bootstrap_mean_ci(s1_pr - s2_pr, boot_idx),
            "S1_minus_S2_auroc": bootstrap_mean_ci(s1_roc - s2_roc, boot_idx),
            "D_err_minus_S1_pr_auc": bootstrap_mean_ci(derr_pr - s1_pr, boot_idx),
            "D_err_minus_S1_auroc": bootstrap_mean_ci(derr_roc - s1_roc, boot_idx),
            "S1_minus_B0_uuid_fpr_at_80r": bootstrap_mean_ci(s1_uf - b0_uf, boot_idx),
            "S1_minus_B1_uuid_fpr_at_80r": bootstrap_mean_ci(s1_uf - b1_uf, boot_idx),
        }

    # Cross-scale RG delta (9B - 2B) if both scales present
    rg_delta = {}
    if "2B" in macro_summary and "9B" in macro_summary:
        for sig in PRIMARY_SIGNALS:
            pr_2b = np.array([r["metrics"][sig]["pr_auc"] for r in per_scale_trace_metrics["2B"]])
            pr_9b = np.array([r["metrics"][sig]["pr_auc"] for r in per_scale_trace_metrics["9B"]])
            roc_2b = np.array([r["metrics"][sig]["auroc"] for r in per_scale_trace_metrics["2B"]])
            roc_9b = np.array([r["metrics"][sig]["auroc"] for r in per_scale_trace_metrics["9B"]])
            rg_delta[sig] = {
                "delta_9B_minus_2B_pr_auc": bootstrap_mean_ci(pr_9b - pr_2b, boot_idx),
                "delta_9B_minus_2B_auroc": bootstrap_mean_ci(roc_9b - roc_2b, boot_idx),
            }

    def _beats_lift_gate(sc: str) -> bool:
        m = macro_summary[sc]
        s1_pr = m["S1"]["macro_pr_auc"]["mean"]
        b0_pr = m["B0"]["macro_pr_auc"]["mean"]
        b1_pr = m["B1"]["macro_pr_auc"]["mean"]
        s1_roc = m["S1"]["macro_auroc"]["mean"]
        b0_roc = m["B0"]["macro_auroc"]["mean"]
        b1_roc = m["B1"]["macro_auroc"]["mean"]
        return (
            (s1_pr - b0_pr >= 0.05)
            and (s1_pr - b1_pr >= 0.05)
            and (s1_roc - b0_roc >= 0.05)
            and (s1_roc - b1_roc >= 0.05)
        )

    def _passes_uuid_gate(sc: str) -> bool:
        m = macro_summary[sc]
        s1_u = m["S1"]["uuid_fpr_at_80r"]["mean"]
        b0_u = m["B0"]["uuid_fpr_at_80r"]["mean"]
        b1_u = m["B1"]["uuid_fpr_at_80r"]["mean"]
        return (s1_u <= b1_u) and (s1_u < b0_u)

    lift_9b = _beats_lift_gate("9B") if "9B" in macro_summary else False
    lift_2b = _beats_lift_gate("2B") if "2B" in macro_summary else False
    rg_survival_2b = bool(lift_2b and _passes_uuid_gate("2B")) if "2B" in macro_summary else False

    m9 = macro_summary.get("9B", macro_summary[scales_present[-1]])
    no_go_trivial_geometry = bool((not lift_9b) and (not lift_2b))
    no_go_trivial_geometry_9b = bool(not lift_9b)
    no_go_uuid_leak = bool(
        m9["S1"]["uuid_fpr_at_80r"]["mean"] > m9["B1"]["uuid_fpr_at_80r"]["mean"]
    )
    no_go_dark_matter = bool(
        (not lift_9b) and (m9["D_err"]["macro_auroc"]["mean"] > m9["S1"]["macro_auroc"]["mean"])
    )
    go_to_stage_2 = bool(lift_9b and _passes_uuid_gate("9B")) if "9B" in macro_summary else False

    triggered_no_go: list[str] = []
    if no_go_trivial_geometry:
        triggered_no_go.append("NO_GO_TRIVIAL_GEOMETRY")
    elif no_go_trivial_geometry_9b:
        triggered_no_go.append("NO_GO_TRIVIAL_GEOMETRY")
    if no_go_uuid_leak:
        triggered_no_go.append("NO_GO_UUID_LEAK")
    if no_go_dark_matter:
        triggered_no_go.append("NO_GO_DARK_MATTER")

    if go_to_stage_2:
        primary_verdict = "GO_TO_STAGE_2"
    elif no_go_trivial_geometry or no_go_trivial_geometry_9b:
        primary_verdict = "NO_GO_TRIVIAL_GEOMETRY"
    elif no_go_uuid_leak:
        primary_verdict = "NO_GO_UUID_LEAK"
    elif no_go_dark_matter:
        primary_verdict = "NO_GO_DARK_MATTER"
    else:
        # e.g. lift_9b passed, UUID_FPR(S1) <= UUID_FPR(B1), but UUID_FPR(S1) >= UUID_FPR(B0)
        primary_verdict = "NO_GO_UUID_LEAK"
        triggered_no_go.append("NO_GO_UUID_FPR_VS_B0")

    return {
        "primary_verdict": primary_verdict,
        "triggered_no_go_gates": triggered_no_go,
        "gates": {
            "GO_TO_STAGE_2": go_to_stage_2,
            "RG_SURVIVAL_2B": rg_survival_2b,
            "NO_GO_TRIVIAL_GEOMETRY": no_go_trivial_geometry,
            "NO_GO_TRIVIAL_GEOMETRY_9B": no_go_trivial_geometry_9b,
            "NO_GO_UUID_LEAK": no_go_uuid_leak,
            "NO_GO_DARK_MATTER": no_go_dark_matter,
            "LIFT_GATE_9B_PASS": lift_9b,
            "LIFT_GATE_2B_PASS": lift_2b,
        },
        "macro_metrics": macro_summary,
        "paired_lifts": lifts_summary,
        "rg_scale_deltas": rg_delta,
        "bootstrap_iters": n_bootstrap,
        "bootstrap_seed": seed,
        "n_traces": n_traces,
    }


def render_markdown_report(results: dict[str, Any]) -> str:
    v = results["verdict"]
    mm = v["macro_metrics"]
    pl = v["paired_lifts"]
    lines = [
        "# Exp SAE-01 — Pre-Registered Falsification Report",
        "",
        f"- **Primary Machine-Readable Verdict**: `{v['primary_verdict']}`",
        f"- **Triggered NO-GO Gates**: `{v['triggered_no_go_gates']}`",
        f"- **RG_SURVIVAL_2B**: `{v['gates']['RG_SURVIVAL_2B']}`",
        f"- **Frozen Dataset**: `N = {v['n_traces']}` uncurated `RCAEval` RE2 traces (`SEED = {results.get('seed', BOOTSTRAP_SEED)}`)",
        f"- **Bootstrap**: `{v['bootstrap_iters']}` paired trace resamples (`95%` percentile CIs)",
        "",
        "## 1. Paired 2-Point RG Scale Metrics (`2B` vs `9B`)",
        "",
        "| Scale | Signal | Macro PR-AUC [95% CI] | Macro AUROC [95% CI] | UUID_FPR@80R [95% CI] | Any-Onset PR-AUC | Any-Onset AUROC |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for sc in ("2B", "9B"):
        if sc not in mm:
            continue
        for sig in PRIMARY_SIGNALS:
            row = mm[sc][sig]
            pr = row["macro_pr_auc"]
            roc = row["macro_auroc"]
            uf = row["uuid_fpr_at_80r"]
            apr = row["any_onset_macro_pr_auc"]["mean"]
            aroc = row["any_onset_macro_auroc"]["mean"]
            lines.append(
                f"| `{sc}` | `{sig}` | "
                f"{pr['mean']:.4f} [{pr['ci95_low']:.4f}, {pr['ci95_high']:.4f}] | "
                f"{roc['mean']:.4f} [{roc['ci95_low']:.4f}, {roc['ci95_high']:.4f}] | "
                f"{uf['mean']:.4f} [{uf['ci95_low']:.4f}, {uf['ci95_high']:.4f}] | "
                f"{apr:.4f} | {aroc:.4f} |"
            )

    lines.extend(
        [
            "",
            "## 2. Paired Lift & Falsification Gate Deltas",
            "",
            "| Scale | Comparison | Delta Mean [95% CI] | Gate Requirement |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for sc in ("2B", "9B"):
        if sc not in pl:
            continue
        for key, req in [
            ("S1_minus_B0_pr_auc", ">= +0.0500"),
            ("S1_minus_B1_pr_auc", ">= +0.0500"),
            ("S1_minus_B0_auroc", ">= +0.0500"),
            ("S1_minus_B1_auroc", ">= +0.0500"),
            ("S1_minus_S2_pr_auc", "Context vs Isolated 5-gram"),
            ("S1_minus_S2_auroc", "Context vs Isolated 5-gram"),
            ("D_err_minus_S1_auroc", "> 0 triggers DARK_MATTER if lift fails"),
            ("S1_minus_B1_uuid_fpr_at_80r", "<= 0.0000 (> 0 triggers UUID_LEAK)"),
            ("S1_minus_B0_uuid_fpr_at_80r", "< 0.0000"),
        ]:
            d = pl[sc][key]
            lines.append(
                f"| `{sc}` | `{key}` | "
                f"{d['mean']:+.4f} [{d['ci95_low']:+.4f}, {d['ci95_high']:+.4f}] | `{req}` |"
            )

    lines.extend(
        [
            "",
            "## 3. Gate-by-Gate Boolean Evaluation",
            "",
            "```json",
            json.dumps(v["gates"], indent=2),
            "```",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main GPU Execution Entrypoint
# ---------------------------------------------------------------------------


def run_gpu_experiment(
    bundle_path: Path,
    out_dir: Path,
    s2_batch_size: int = 1024,
    purge_2b_cache: bool = True,
) -> dict[str, Any]:
    from sae_lens import SAE
    from transformers import AutoModelForCausalLM

    t_start_total = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
    vram_gb = (
        round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        if device.type == "cuda"
        else 0.0
    )
    # Adapt S2 batch size safely on 48GB fallback GPUs while keeping 1024 on >=70GB A100/RTX PRO 6000
    eff_s2_batch = s2_batch_size if (vram_gb >= 65.0 or device.type == "cpu") else min(s2_batch_size, 512)
    print(f"[exp_sae_01] Device={device} ({gpu_name}, {vram_gb} GiB), S2 batch_size={eff_s2_batch}", flush=True)

    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    traces: list[dict[str, Any]] = bundle["traces"]
    bos_token_id = int(bundle.get("bos_token_id", 2))
    burn_in_n = int(bundle.get("burn_in_n", 64))
    window_len = int(bundle.get("window_len", 5))
    print(f"[exp_sae_01] Loaded {len(traces)} frozen traces from {bundle_path}", flush=True)

    per_scale_trace_metrics: dict[str, list[dict[str, Any]]] = {}
    scale_timings: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    for spec in SCALE_SPECS:
        sc = spec["scale"]
        t_sc_0 = time.time()
        print(
            f"\n[exp_sae_01] === Loading Scale {sc}: {spec['model_id']} + "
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
        print(f"[exp_sae_01] Loaded {sc} model + SAE in {load_sec:.2f}s", flush=True)

        sc_rows: list[dict[str, Any]] = []
        t_eval_0 = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for idx, tr in enumerate(traces):
            t_tr_0 = time.time()
            input_ids = tr["input_ids"]
            y_primary = tr["y_primary"].numpy()
            y_any_onset = tr["y_any_onset"].numpy()
            has_uuid = tr["has_uuid_or_hex"].numpy()

            with torch.no_grad():
                nll_bits, h_layer = forward_full_trace(
                    model=model,
                    input_ids_1d=input_ids,
                    layer_idx=spec["layer_idx"],
                )
                b0 = compute_b0_windows(nll_bits, burn_in_n=burn_in_n, window_len=window_len)
                b1 = compute_b1_windows(h_layer, burn_in_n=burn_in_n, window_len=window_len)
                s1, s1_l1, d_err = compute_s1_and_derr_windows(
                    h_layer, sae=sae, burn_in_n=burn_in_n, window_len=window_len
                )
                del nll_bits, h_layer
                s2 = forward_isolated_windows_s2(
                    model=model,
                    sae=sae,
                    input_ids_1d=input_ids,
                    layer_idx=spec["layer_idx"],
                    bos_token_id=bos_token_id,
                    burn_in_n=burn_in_n,
                    window_len=window_len,
                    batch_size=eff_s2_batch,
                )

            sig_map = {
                "B0": b0,
                "B1": b1,
                "S1": s1,
                "S1_l1_novel": s1_l1,
                "S2": s2,
                "D_err": d_err,
            }
            m_tr = evaluate_trace_signals(sig_map, y_primary, y_any_onset, has_uuid)
            tr_sec = round(time.time() - t_tr_0, 3)

            seq_len = int(input_ids.shape[0])
            n_y0 = int(np.sum(y_primary == 0))
            n_y1 = int(np.sum(y_primary == 1))
            n_y0_uuid = int(np.sum((y_primary == 0) & has_uuid))

            sc_rows.append(
                {
                    "trace_idx": int(tr["trace_idx"]),
                    "dataset": tr["dataset"],
                    "raw_case_name": tr["raw_case_name"],
                    "root_cause_service": tr["root_cause_service"],
                    "fault_type": tr["fault_type"],
                    "seq_len": seq_len,
                    "n_y0": n_y0,
                    "n_y1": n_y1,
                    "n_y0_uuid": n_y0_uuid,
                    "wall_sec": tr_sec,
                    "metrics": m_tr,
                }
            )
            for sig_name in PRIMARY_SIGNALS:
                sm = m_tr[sig_name]
                csv_rows.append(
                    {
                        "scale": sc,
                        "trace_idx": int(tr["trace_idx"]),
                        "dataset": tr["dataset"],
                        "raw_case_name": tr["raw_case_name"],
                        "root_cause_service": tr["root_cause_service"],
                        "fault_type": tr["fault_type"],
                        "seq_len": seq_len,
                        "n_y0": n_y0,
                        "n_y1": n_y1,
                        "n_y0_uuid": n_y0_uuid,
                        "signal": sig_name,
                        "pr_auc": round(sm["pr_auc"], 6),
                        "auroc": round(sm["auroc"], 6),
                        "uuid_fpr_at_80r": round(sm["uuid_fpr_at_80r"], 6),
                        "uuid_fpr_at_80r_raw": round(sm["uuid_fpr_at_80r_raw"], 6),
                        "any_onset_pr_auc": round(sm["any_onset_pr_auc"], 6),
                        "any_onset_auroc": round(sm["any_onset_auroc"], 6),
                    }
                )

            print(
                f"  [{sc} {idx+1:02d}/{len(traces)}] {tr['raw_case_name']:36s} ({tr_sec:.2f}s) | "
                f"PR-AUC B0={m_tr['B0']['pr_auc']:.3f} B1={m_tr['B1']['pr_auc']:.3f} "
                f"S1={m_tr['S1']['pr_auc']:.3f} S2={m_tr['S2']['pr_auc']:.3f} "
                f"D={m_tr['D_err']['pr_auc']:.3f} | "
                f"AUROC B0={m_tr['B0']['auroc']:.3f} B1={m_tr['B1']['auroc']:.3f} "
                f"S1={m_tr['S1']['auroc']:.3f}",
                flush=True,
            )

        peak_vram_gb = (
            round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)
            if device.type == "cuda"
            else 0.0
        )
        eval_sec = round(time.time() - t_eval_0, 2)
        total_sc_sec = round(time.time() - t_sc_0, 2)
        scale_timings[sc] = {
            "load_sec": load_sec,
            "eval_sec": eval_sec,
            "total_sec": total_sc_sec,
            "peak_vram_gb": peak_vram_gb,
            "s2_batch_size": eff_s2_batch,
        }
        per_scale_trace_metrics[sc] = sc_rows
        print(
            f"[exp_sae_01] Finished Scale {sc} in {total_sc_sec:.2f}s "
            f"(eval={eval_sec:.2f}s, peak_vram={peak_vram_gb} GiB)",
            flush=True,
        )

        # Free VRAM and optionally purge 2B weight cache so 50GiB OS disk has ample room for 9B
        del model, sae
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if sc == "2B" and purge_2b_cache:
            hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
            for sub_p in (hf_home / "hub" / "models--google--gemma-2-2b", hf_home / "xet"):
                if sub_p.is_dir():
                    shutil.rmtree(sub_p, ignore_errors=True)
            print(f"[exp_sae_01] Purged 2B HF cache under {hf_home} to preserve disk headroom", flush=True)

    verdict_info = evaluate_stage_c_verdict(
        per_scale_trace_metrics, n_bootstrap=BOOTSTRAP_ITERS, seed=BOOTSTRAP_SEED
    )

    # Per-system breakdown (RE2-OB, RE2-SS, RE2-TT)
    per_system: dict[str, dict[str, Any]] = {}
    for sc, sc_rows in per_scale_trace_metrics.items():
        per_system[sc] = {}
        for ds in sorted({r["dataset"] for r in sc_rows}):
            sub = [r for r in sc_rows if r["dataset"] == ds]
            per_system[sc][ds] = {
                sig: {
                    "macro_pr_auc": round(
                        float(np.mean([r["metrics"][sig]["pr_auc"] for r in sub])), 6
                    ),
                    "macro_auroc": round(
                        float(np.mean([r["metrics"][sig]["auroc"] for r in sub])), 6
                    ),
                    "uuid_fpr_at_80r": round(
                        float(np.mean([r["metrics"][sig]["uuid_fpr_at_80r"] for r in sub])), 6
                    ),
                }
                for sig in PRIMARY_SIGNALS
            }

    total_wall_sec = round(time.time() - t_start_total, 2)
    results_payload = {
        "experiment": "Exp SAE-01",
        "seed": int(bundle.get("seed", BOOTSTRAP_SEED)),
        "gpu_name": gpu_name,
        "gpu_vram_gb": vram_gb,
        "total_runner_wall_sec": total_wall_sec,
        "scale_timings": scale_timings,
        "verdict": verdict_info,
        "per_system_breakdown": per_system,
        "per_scale_traces": per_scale_trace_metrics,
    }

    # Write per_trace_metrics.csv
    csv_path = out_dir / "per_trace_metrics.csv"
    fieldnames = [
        "scale",
        "trace_idx",
        "dataset",
        "raw_case_name",
        "root_cause_service",
        "fault_type",
        "seq_len",
        "n_y0",
        "n_y1",
        "n_y0_uuid",
        "signal",
        "pr_auc",
        "auroc",
        "uuid_fpr_at_80r",
        "uuid_fpr_at_80r_raw",
        "any_onset_pr_auc",
        "any_onset_auroc",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    # Write results.json and report.md
    results_path = out_dir / "results.json"
    results_path.write_text(json.dumps(results_payload, indent=2) + "\n", encoding="utf-8")

    report_path = out_dir / "report.md"
    report_path.write_text(render_markdown_report(results_payload) + "\n", encoding="utf-8")

    print(
        f"\n[exp_sae_01] DONE in {total_wall_sec:.2f}s | "
        f"VERDICT = {verdict_info['primary_verdict']} | "
        f"Wrote {csv_path}, {results_path}, {report_path}",
        flush=True,
    )
    return results_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp SAE-01 GPU runner")
    parser.add_argument("--bundle", type=Path, required=True, help="Path to frozen_30_bundle.pt")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory")
    parser.add_argument("--s2-batch-size", type=int, default=1024)
    parser.add_argument("--no-purge-2b", action="store_true")
    args = parser.parse_args()

    run_gpu_experiment(
        bundle_path=args.bundle,
        out_dir=args.out_dir,
        s2_batch_size=args.s2_batch_size,
        purge_2b_cache=not args.no_purge_2b,
    )


if __name__ == "__main__":
    main()
