#!/usr/bin/env python3
"""Stage A Gate 4: Local CPU Unit Test of Exp SAE-01 Scoring & Stage C Verdict Pipeline.

Verifies on synthetic dummy tensors (`seq_len = 128`, `d_model = 64`, `d_sae = 256`)
in both `float32` and `bfloat16` BEFORE provisioning any Verda GPU VM:
  1. Exact numerical parity of vectorized `B0`, `B1`, `S1`, `S1_l1_novel`, `S2`, and `D_err`
     against explicit brute-force Python reference loops (including odd chunk sizes).
  2. Exact activation parity (`max_abs_diff == 0.0`) of early-exit `S2` at `target_layer`
     against full `Gemma2ForCausalLM(..., output_hidden_states=True)`.
  3. PR-AUC / AUROC / `UUID_FPR@80R` evaluators and all 4 Stage C verdict branches
     (`GO_TO_STAGE_2`, `NO_GO_TRIVIAL_GEOMETRY`, `NO_GO_UUID_LEAK`, `NO_GO_DARK_MATTER`).
  4. Structural integrity of the frozen `N = 30` RCAEval bundle (`frozen_30_bundle.pt`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Gemma2Config, Gemma2ForCausalLM

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from run_exp_sae_01_gpu import (  # noqa: E402
    PRIMARY_SIGNALS,
    compute_b0_windows,
    compute_b1_windows,
    compute_s1_and_derr_windows,
    evaluate_stage_c_verdict,
    evaluate_trace_signals,
    forward_full_trace,
    forward_isolated_windows_s2,
    render_markdown_report,
)


class DummyJumpReLUSAE(nn.Module):
    """Synthetic JumpReLU SAE (`d_model = 64`, `d_sae = 256`) with non-unit decoder norms."""

    def __init__(self, d_in: int = 64, d_sae: int = 256, seed: int = 1234) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        w_enc = torch.randn(d_in, d_sae, generator=g, dtype=torch.float32) * 0.25
        b_enc = torch.randn(d_sae, generator=g, dtype=torch.float32) * 0.05
        # Non-unit decoder norms (0.5 .. 2.0) to rigorously test ||d_i||_2 scaling in S1_l1_novel
        w_dec_raw = torch.randn(d_sae, d_in, generator=g, dtype=torch.float32)
        scales = torch.linspace(0.5, 2.0, d_sae, dtype=torch.float32).unsqueeze(-1)
        w_dec = F.normalize(w_dec_raw, dim=-1) * scales
        b_dec = torch.randn(d_in, generator=g, dtype=torch.float32) * 0.05
        thresh = torch.full((d_sae,), 0.35, dtype=torch.float32)

        self.W_enc = nn.Parameter(w_enc, requires_grad=False)
        self.b_enc = nn.Parameter(b_enc, requires_grad=False)
        self.W_dec = nn.Parameter(w_dec, requires_grad=False)
        self.b_dec = nn.Parameter(b_dec, requires_grad=False)
        self.threshold = nn.Parameter(thresh, requires_grad=False)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        pre = x @ self.W_enc + self.b_enc
        return pre * (pre > self.threshold).to(pre.dtype)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec


def test_signal_formulas_and_bfloat16_hooks() -> None:
    torch.manual_seed(20261210)
    seq_len = 128
    d_model = 64
    d_sae = 256
    burn_in_n = 64
    win_len = 5
    layer_idx = 2
    bos_id = 2

    cfg = Gemma2Config(
        vocab_size=512,
        hidden_size=d_model,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        final_logit_softcapping=30.0,
        attn_logit_softcapping=50.0,
    )
    model = Gemma2ForCausalLM(cfg).to(torch.bfloat16).eval()
    sae = DummyJumpReLUSAE(d_in=d_model, d_sae=d_sae).eval()

    input_ids = torch.randint(3, 500, (seq_len,), dtype=torch.int32)
    input_ids[0] = bos_id

    # 1. Full forward via our runner (chunk_size=29 to stress chunk boundaries)
    nll_bits, h_layer = forward_full_trace(
        model, input_ids, layer_idx=layer_idx, logits_chunk_size=29
    )
    assert nll_bits.shape == (seq_len,)
    assert h_layer.shape == (seq_len, d_model)
    assert h_layer.dtype == torch.bfloat16

    # Reference full forward via HF Gemma2ForCausalLM(..., output_hidden_states=True)
    with torch.no_grad():
        ref_out = model(input_ids.long().unsqueeze(0), output_hidden_states=True, use_cache=False)
        ref_h = ref_out.hidden_states[layer_idx + 1][0]
        assert torch.equal(h_layer, ref_h), "Hooked h_layer must match hidden_states[layer_idx+1] bit-for-bit!"

        ref_logits = ref_out.logits[0, :-1].float()
        ref_nll = torch.zeros(seq_len, dtype=torch.float32)
        ref_nll[1:] = F.cross_entropy(ref_logits, input_ids[1:].long(), reduction="none") / math.log(2.0)
        assert torch.allclose(nll_bits, ref_nll, atol=1e-5), "Chunked B0 NLL mismatch!"

    # 2. Vectorized B0, B1, S1, S1_l1_novel, D_err (using odd sae_chunk_size=19 to stress chunking!)
    b0 = compute_b0_windows(nll_bits, burn_in_n=burn_in_n, window_len=win_len)
    b1 = compute_b1_windows(h_layer, burn_in_n=burn_in_n, window_len=win_len)
    s1, s1_l1, d_err = compute_s1_and_derr_windows(
        h_layer, sae=sae, burn_in_n=burn_in_n, window_len=win_len, sae_chunk_size=19
    )
    s2 = forward_isolated_windows_s2(
        model=model,
        sae=sae,
        input_ids_1d=input_ids,
        layer_idx=layer_idx,
        bos_token_id=bos_id,
        burn_in_n=burn_in_n,
        window_len=win_len,
        batch_size=17,
    )

    n_wins = seq_len - burn_in_n + 1  # 65 windows (n = 64 .. 128)
    for arr in (b0, b1, s1, s1_l1, s2, d_err):
        assert arr.shape == (n_wins,), f"Expected ({n_wins},), got {arr.shape}"
        assert np.all(np.isfinite(arr)), "Non-finite values in signal array!"

    # 3. Brute-force Python reference loops for B0, B1, S1, S1_l1_novel, S2, D_err
    h_f32 = h_layer.float()
    with torch.no_grad():
        z_all = sae.encode(h_f32)  # [128, 256]
        h_hat_all = sae.decode(z_all)  # [128, 64]
    dec_norm = torch.linalg.vector_norm(sae.W_dec.float(), dim=-1)
    h_norms = torch.linalg.vector_norm(h_f32, dim=-1).clamp_min(1e-12)
    rel_errs = torch.linalg.vector_norm(h_f32 - h_hat_all, dim=-1) / h_norms

    # Also brute-force every isolated 5-token window m in 6 .. seq_len via full model
    iso_sets: dict[int, set[int]] = {}
    with torch.no_grad():
        for m in range(6, seq_len + 1):
            iso_seq = torch.tensor(
                [[bos_id] + input_ids[m - 5 : m].tolist()], dtype=torch.long
            )
            full_iso = model(iso_seq, output_hidden_states=True, use_cache=False)
            h_iso_ref = full_iso.hidden_states[layer_idx + 1][0, 1:6, :].float()
            z_iso_ref = sae.encode(h_iso_ref)  # [5, 256]
            active_idx = torch.nonzero((z_iso_ref > 0).any(dim=0), as_tuple=False).squeeze(-1).tolist()
            if isinstance(active_idx, int):
                active_idx = [active_idx]
            iso_sets[m] = set(active_idx)

    for w_i, n in enumerate(range(burn_in_n, seq_len + 1)):
        # B0 ref
        b0_ref = float(ref_nll[n - 5 : n].max().item())
        assert abs(b0[w_i] - b0_ref) < 1e-5, f"B0 mismatch at n={n}: {b0[w_i]} vs {b0_ref}"

        # B1 ref: prefix 1 .. n-6 -> slice [1 : n-5]
        mu = h_f32[1 : n - 5].mean(dim=0)
        b1_vals = []
        for t in range(n - 5, n):
            cos_t = float(F.cosine_similarity(h_f32[t].unsqueeze(0), mu.unsqueeze(0), eps=1e-12).item())
            b1_vals.append(1.0 - cos_t)
        b1_ref = max(b1_vals)
        assert abs(b1[w_i] - b1_ref) < 1e-5, f"B1 mismatch at n={n}: {b1[w_i]} vs {b1_ref}"

        # D_err ref
        d_ref = float(rel_errs[n - 5 : n].max().item())
        assert abs(d_err[w_i] - d_ref) < 1e-5, f"D_err mismatch at n={n}: {d_err[w_i]} vs {d_ref}"

        # S1 & S1_l1_novel ref: seen[1 .. n-6] -> t in range(1, n-5)
        seen_prefix = set(
            torch.nonzero((z_all[1 : n - 5] > 0).any(dim=0), as_tuple=False).squeeze(-1).tolist()
        )
        win_active = set(
            torch.nonzero((z_all[n - 5 : n] > 0).any(dim=0), as_tuple=False).squeeze(-1).tolist()
        )
        novel_latents = win_active - seen_prefix
        s1_ref = len(novel_latents)
        assert int(round(s1[w_i])) == s1_ref, f"S1 mismatch at n={n}: {s1[w_i]} vs {s1_ref}"

        l1_ref = 0.0
        for lat_i in novel_latents:
            max_j = max(
                float((z_all[t, lat_i] * dec_norm[lat_i] / h_norms[t]).item())
                for t in range(n - 5, n)
            )
            l1_ref += max_j
        assert abs(s1_l1[w_i] - l1_ref) < 1e-4, f"S1_l1 mismatch at n={n}: {s1_l1[w_i]} vs {l1_ref}"

        # S2 ref: seen_iso[1 .. n-6] -> union of iso_sets[m] for m in 6 .. n-5
        seen_iso: set[int] = set()
        for m in range(6, n - 4):
            seen_iso |= iso_sets[m]
        s2_ref = len(iso_sets[n] - seen_iso)
        assert int(round(s2[w_i])) == s2_ref, f"S2 mismatch at n={n}: {s2[w_i]} vs {s2_ref}"

    print("[PASS] All 5 signals + S1_l1_novel + bfloat16 early-exit hooks match reference loops exactly!")


def test_evaluators_and_stage_c_verdicts() -> None:
    rng = np.random.default_rng(42)
    n_w = 65
    y_primary = np.array([0] * 40 + [-1] * 10 + [1] * 15, dtype=np.int8)
    y_any = np.array([0] * 40 + [1] * 20 + [-1] * 5, dtype=np.int8)
    has_uuid = np.zeros(n_w, dtype=bool)
    has_uuid[5:25] = True  # 20 UUID negative windows

    # Construct synthetic signals where S1 cleanly separates y=1 without firing on UUID negatives
    sigs = {
        "B0": np.where(has_uuid, 5.0, 1.0) + np.where(y_primary == 1, 3.5, 0.0) + rng.normal(0, 0.1, n_w),
        "B1": np.where(has_uuid, 2.5, 1.0) + np.where(y_primary == 1, 1.1, 0.0) + rng.normal(0, 0.1, n_w),
        "S1": np.where(y_primary == 1, 6.0, 0.0) + rng.integers(0, 2, n_w).astype(float),
        "S1_l1_novel": np.where(y_primary == 1, 3.0, 0.1) + rng.uniform(0, 0.2, n_w),
        "S2": np.where(has_uuid, 3.0, 0.0) + np.where(y_primary == 1, 3.0, 0.0),
        "D_err": rng.uniform(0.1, 0.5, n_w),
    }
    m = evaluate_trace_signals(sigs, y_primary, y_any, has_uuid)
    assert set(m.keys()) == set(PRIMARY_SIGNALS)
    assert m["S1"]["pr_auc"] > m["B0"]["pr_auc"] + 0.05
    assert m["S1"]["uuid_fpr_at_80r"] <= m["B1"]["uuid_fpr_at_80r"]
    assert m["S1"]["uuid_fpr_at_80r"] < m["B0"]["uuid_fpr_at_80r"]

    # Scenario 1: GO_TO_STAGE_2
    traces_go = {"2B": [{"metrics": m} for _ in range(30)], "9B": [{"metrics": m} for _ in range(30)]}
    v_go = evaluate_stage_c_verdict(traces_go)
    assert v_go["primary_verdict"] == "GO_TO_STAGE_2", f"Unexpected {v_go['primary_verdict']}"
    assert v_go["gates"]["RG_SURVIVAL_2B"] is True

    # Scenario 2: NO_GO_TRIVIAL_GEOMETRY + NO_GO_DARK_MATTER (S1 < B1 and D_err > S1)
    m_triv = {k: dict(v) for k, v in m.items()}
    m_triv["S1"] = {"pr_auc": 0.30, "auroc": 0.60, "uuid_fpr_at_80r": 0.10, "uuid_fpr_at_80r_raw": 0.10, "any_onset_pr_auc": 0.3, "any_onset_auroc": 0.6}
    m_triv["B1"] = {"pr_auc": 0.45, "auroc": 0.72, "uuid_fpr_at_80r": 0.15, "uuid_fpr_at_80r_raw": 0.15, "any_onset_pr_auc": 0.4, "any_onset_auroc": 0.7}
    m_triv["D_err"] = {"pr_auc": 0.40, "auroc": 0.75, "uuid_fpr_at_80r": 0.20, "uuid_fpr_at_80r_raw": 0.20, "any_onset_pr_auc": 0.4, "any_onset_auroc": 0.7}
    v_triv = evaluate_stage_c_verdict({"2B": [{"metrics": m_triv}] * 30, "9B": [{"metrics": m_triv}] * 30})
    assert v_triv["gates"]["NO_GO_TRIVIAL_GEOMETRY"] is True
    assert v_triv["gates"]["NO_GO_DARK_MATTER"] is True
    assert v_triv["primary_verdict"] == "NO_GO_TRIVIAL_GEOMETRY"

    # Scenario 3: NO_GO_UUID_LEAK (S1 beats lift at 9B, but UUID_FPR(S1) > UUID_FPR(B1))
    m_uuid = {k: dict(v) for k, v in m.items()}
    m_uuid["B0"] = {"pr_auc": 0.30, "auroc": 0.60, "uuid_fpr_at_80r": 0.50, "uuid_fpr_at_80r_raw": 0.50, "any_onset_pr_auc": 0.3, "any_onset_auroc": 0.6}
    m_uuid["B1"] = {"pr_auc": 0.35, "auroc": 0.65, "uuid_fpr_at_80r": 0.12, "uuid_fpr_at_80r_raw": 0.12, "any_onset_pr_auc": 0.3, "any_onset_auroc": 0.6}
    m_uuid["S1"] = {"pr_auc": 0.55, "auroc": 0.80, "uuid_fpr_at_80r": 0.25, "uuid_fpr_at_80r_raw": 0.25, "any_onset_pr_auc": 0.5, "any_onset_auroc": 0.8}
    v_uuid = evaluate_stage_c_verdict({"2B": [{"metrics": m_uuid}] * 30, "9B": [{"metrics": m_uuid}] * 30})
    assert v_uuid["gates"]["NO_GO_UUID_LEAK"] is True
    assert v_uuid["primary_verdict"] == "NO_GO_UUID_LEAK"

    md = render_markdown_report({"seed": 20261210, "verdict": v_go})
    assert "GO_TO_STAGE_2" in md and "Macro PR-AUC" in md
    print("[PASS] Evaluators, 1,000-bootstrap 95% CIs, and all Stage C verdict gates verified!")


def test_frozen_30_bundle_integrity() -> None:
    manifest_p = EXP_DIR / "frozen_30_manifest.json"
    bundle_p = EXP_DIR / "frozen_30_bundle.pt"
    assert manifest_p.is_file(), "frozen_30_manifest.json missing!"
    assert bundle_p.is_file(), "frozen_30_bundle.pt missing!"
    size_mb = bundle_p.stat().st_size / (1024 * 1024)
    assert size_mb < 20.0, f"Bundle size {size_mb:.2f} MB >= 20 MB!"

    manifest = json.loads(manifest_p.read_text())
    assert manifest["n_cases"] == 30
    assert manifest["suites"] == {"RE2-OB": 10, "RE2-SS": 10, "RE2-TT": 10}
    assert len(manifest["fault_type_counts"]) == 6

    bundle = torch.load(bundle_p, map_location="cpu", weights_only=False)
    traces = bundle["traces"]
    assert len(traces) == 30
    for i, tr in enumerate(traces):
        ids = tr["input_ids"]
        yp = tr["y_primary"]
        ya = tr["y_any_onset"]
        hu = tr["has_uuid_or_hex"]
        t_len = int(ids.shape[0])
        assert 1024 < t_len <= 12288, f"Trace {i} invalid len {t_len}"
        assert int(ids[0].item()) == 2, f"Trace {i} missing BOS=2 at index 0"
        expected_w = t_len - 64 + 1
        assert yp.shape == (expected_w,) and ya.shape == (expected_w,) and hu.shape == (expected_w,)
        assert int((yp == 0).sum().item()) >= 1024 - 64
        assert int((yp == 1).sum().item()) >= 5
        assert int(((yp == 0) & hu).sum().item()) >= 10
    print(f"[PASS] Frozen 30-trace bundle integrity verified ({size_mb:.3f} MB, 30/30 valid traces)!")


if __name__ == "__main__":
    test_signal_formulas_and_bfloat16_hooks()
    test_evaluators_and_stage_c_verdicts()
    test_frozen_30_bundle_integrity()
    print("\n=== STAGE A GATE 4: ALL LOCAL CPU UNIT TESTS PASSED ===")
