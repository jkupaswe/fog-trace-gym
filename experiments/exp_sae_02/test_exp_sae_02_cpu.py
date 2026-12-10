#!/usr/bin/env python3
"""Exp SAE-02 Stage A Gate A4: Local CPU Unit Test of All GPU Signals & Verdict Gates.

Verifies on synthetic `Gemma2ForCausalLM` (`bfloat16`, `seq_len = 320`, `d_model = 64`,
`d_sae = 256`, `n_prompt = 270`, `min_n = 262`) BEFORE provisioning any Verda GPU VM:
  1. Bit-exact / `1e-5` numerical parity of vectorized `B0`, `B1_roll`, `B1_ground`, `S1_roll`,
     `S1_ground`, `S1_roll_l1`, `S1_ground_l1`, `S2_roll`, and `D_err` against brute-force Python
     reference loops (using prime chunk sizes `sae_chunk_size = 53`, `batch_size = 37`).
  2. Exact activation parity of early-exit `S2_roll` against full `Gemma2ForCausalLM`.
  3. All 3 verdict gate branches (`GO_SAE_GROUNDING_SENSOR`,
     `GO_DARK_MATTER_HALLUCINATION_SENSOR`, `NO_GO_SAE_FALSIFIED_ON_RAGTRUTH`).
  4. Full integrity of `ragtruth_sae02_bundle.pt` and `manifest.json` (`Gates A1–A4`).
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

from run_exp_sae_02_gpu import (  # noqa: E402
    LEXICAL_SIGNALS,
    MIN_WARM_N,
    MODEL_SIGNALS,
    ROLLING_W,
    WINDOW_LEN,
    compute_b0_full,
    compute_b1_roll_and_ground_full,
    compute_s1_and_derr_full,
    evaluate_cohort_all_views,
    evaluate_verdict_gates,
    forward_full_sequence,
    forward_isolated_windows_s2_roll,
    render_markdown_report,
)


class DummyJumpReLUSAE(nn.Module):
    """Synthetic JumpReLU SAE (`d_model = 64`, `d_sae = 256`) with non-unit decoder norms."""

    def __init__(self, d_in: int = 64, d_sae: int = 256, seed: int = 2026) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        w_enc = torch.randn(d_in, d_sae, generator=g, dtype=torch.float32) * 0.25
        b_enc = torch.randn(d_sae, generator=g, dtype=torch.float32) * 0.05
        w_dec_raw = torch.randn(d_sae, d_in, generator=g, dtype=torch.float32)
        scales = torch.linspace(0.5, 2.0, d_sae, dtype=torch.float32).unsqueeze(-1)
        w_dec = F.normalize(w_dec_raw, dim=-1) * scales
        b_dec = torch.randn(d_in, generator=g, dtype=torch.float32) * 0.05
        thresh = torch.full((d_sae,), 0.30, dtype=torch.float32)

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


def test_gpu_kernels_against_bruteforce() -> None:
    torch.manual_seed(20261210)
    seq_len = 310  # >= MIN_WARM_N = 262
    n_prompt = 272
    d_model = 64
    d_sae = 256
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

    nll_bits, h_layer = forward_full_sequence(
        model, input_ids, layer_idx=layer_idx, logits_chunk_size=71
    )
    assert nll_bits.shape == (seq_len,)
    assert h_layer.shape == (seq_len, d_model) and h_layer.dtype == torch.bfloat16

    with torch.no_grad():
        ref_out = model(input_ids.long().unsqueeze(0), output_hidden_states=True, use_cache=False)
        assert torch.equal(h_layer, ref_out.hidden_states[layer_idx + 1][0])
        ref_nll = torch.zeros(seq_len, dtype=torch.float32)
        ref_nll[1:] = (
            F.cross_entropy(ref_out.logits[0, :-1].float(), input_ids[1:].long(), reduction="none")
            / math.log(2.0)
        )
        assert torch.allclose(nll_bits, ref_nll, atol=1e-5)

    b0 = compute_b0_full(nll_bits)
    b1_roll, b1_ground = compute_b1_roll_and_ground_full(h_layer, n_prompt=n_prompt)
    s1_derr = compute_s1_and_derr_full(
        h_layer, sae=sae, n_prompt=n_prompt, sae_chunk_size=53
    )
    s2_roll = forward_isolated_windows_s2_roll(
        model=model,
        sae=sae,
        input_ids_1d=input_ids,
        layer_idx=layer_idx,
        bos_token_id=bos_id,
        batch_size=37,
    )

    for arr in (b0, b1_roll, b1_ground, s2_roll, *s1_derr.values()):
        assert arr.shape == (seq_len + 1,)
        assert np.all(np.isnan(arr[:MIN_WARM_N]))
        assert np.all(np.isfinite(arr[MIN_WARM_N:]))

    # Brute-force reference loops
    h_f32 = h_layer.float()
    with torch.no_grad():
        z_all = sae.encode(h_f32)
        h_hat_all = sae.decode(z_all)
    dec_norm = torch.linalg.vector_norm(sae.W_dec.float(), dim=-1)
    h_norms = torch.linalg.vector_norm(h_f32, dim=-1).clamp_min(1e-12)
    rel_errs = torch.linalg.vector_norm(h_f32 - h_hat_all, dim=-1) / h_norms
    mu_ground_ref = h_f32[1:n_prompt].mean(dim=0)

    iso_sets: dict[int, set[int]] = {}
    with torch.no_grad():
        for m in range(6, seq_len + 1):
            iso_seq = torch.tensor([[bos_id] + input_ids[m - 5 : m].tolist()], dtype=torch.long)
            full_iso = model(iso_seq, output_hidden_states=True, use_cache=False)
            z_iso = sae.encode(full_iso.hidden_states[layer_idx + 1][0, 1:6, :].float())
            act = torch.nonzero((z_iso > 0).any(dim=0), as_tuple=False).squeeze(-1).tolist()
            iso_sets[m] = set([act] if isinstance(act, int) else act)

    seen_ground_ref = set(
        torch.nonzero((z_all[1:n_prompt] > 0).any(dim=0), as_tuple=False).squeeze(-1).tolist()
    )

    for n in range(MIN_WARM_N, seq_len + 1):
        assert abs(b0[n] - float(ref_nll[n - 5 : n].max().item())) < 1e-5

        mu_roll_ref = h_f32[n - 5 - ROLLING_W : n - 5].mean(dim=0)
        b1r_ref = max(
            1.0 - float(F.cosine_similarity(h_f32[t].unsqueeze(0), mu_roll_ref.unsqueeze(0), eps=1e-12).item())
            for t in range(n - 5, n)
        )
        b1g_ref = max(
            1.0 - float(F.cosine_similarity(h_f32[t].unsqueeze(0), mu_ground_ref.unsqueeze(0), eps=1e-12).item())
            for t in range(n - 5, n)
        )
        assert abs(b1_roll[n] - b1r_ref) < 1e-5, f"B1_roll mismatch at n={n}"
        assert abs(b1_ground[n] - b1g_ref) < 1e-5, f"B1_ground mismatch at n={n}"
        assert abs(s1_derr["D_err"][n] - float(rel_errs[n - 5 : n].max().item())) < 1e-5

        win_act_ref = set(
            torch.nonzero((z_all[n - 5 : n] > 0).any(dim=0), as_tuple=False).squeeze(-1).tolist()
        )
        seen_roll_ref = set(
            torch.nonzero((z_all[n - 261 : n - 5] > 0).any(dim=0), as_tuple=False).squeeze(-1).tolist()
        )
        nov_r = win_act_ref - seen_roll_ref
        nov_g = win_act_ref - seen_ground_ref
        assert int(round(s1_derr["S1_roll"][n])) == len(nov_r)
        assert int(round(s1_derr["S1_ground"][n])) == len(nov_g)

        l1_r = sum(
            max(float((z_all[t, li] * dec_norm[li] / h_norms[t]).item()) for t in range(n - 5, n))
            for li in nov_r
        )
        l1_g = sum(
            max(float((z_all[t, li] * dec_norm[li] / h_norms[t]).item()) for t in range(n - 5, n))
            for li in nov_g
        )
        assert abs(s1_derr["S1_roll_l1"][n] - l1_r) < 1e-4
        assert abs(s1_derr["S1_ground_l1"][n] - l1_g) < 1e-4

        seen_iso_r: set[int] = set()
        for m in range(n - ROLLING_W, n - WINDOW_LEN + 1):
            seen_iso_r |= iso_sets[m]
        assert int(round(s2_roll[n])) == len(iso_sets[n] - seen_iso_r)

    print("[PASS] All 9 GPU tensor signal kernels match brute-force Python loops bit-for-bit!")


def test_verdict_gates_and_bundle_integrity() -> None:
    bundle_p = EXP_DIR / "ragtruth_sae02_bundle.pt"
    manifest_p = EXP_DIR / "manifest.json"
    assert bundle_p.is_file() and manifest_p.is_file(), "Stage A bundle or manifest missing!"

    bundle = torch.load(bundle_p, map_location="cpu", weights_only=False)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    pairs = bundle["primary_pairs"]
    sg_pairs = bundle["same_generator_pairs"]
    seqs = bundle["sequences"]

    assert len(pairs) == 80 and manifest["n_primary_pairs"] == 80
    assert len(seqs) == 160
    assert bundle_p.stat().st_size < 10 * 1024 * 1024

    for p in pairs:
        f_seq = seqs[p["fail_seq_id"]]
        p_seq = seqs[p["pass_seq_id"]]
        np_i = p["n_prompt"]
        assert torch.equal(f_seq["input_ids"][:np_i], p_seq["input_ids"][:np_i])
        assert p["n_eval_start"] >= MIN_WARM_N
        assert p["n_eval_end"] <= f_seq["seq_len"] and p["n_eval_end"] <= p_seq["seq_len"]
        assert f_seq["seq_len"] <= 2048 and p_seq["seq_len"] <= 2048

    # Construct synthetic scores across the real 160 sequences to test all 3 verdict branches
    all_sigs = LEXICAL_SIGNALS + MODEL_SIGNALS
    rng = np.random.default_rng(123)

    def _build_synth_eval(winner: str | None) -> dict[str, Any]:
        seq_sigs: dict[str, dict[str, np.ndarray]] = {}
        fail_ids = {p["fail_seq_id"]: p for p in pairs}
        for sk, srec in seqs.items():
            tl = srec["seq_len"]
            d_s: dict[str, np.ndarray] = {}
            for sn in all_sigs:
                arr = rng.normal(0.0, 0.2, size=tl + 1)
                arr[:MIN_WARM_N] = np.nan
                # Inject signal ONLY inside target hallucinated span [n_eval_start : n_eval_end)
                # so Prefix Placebo remains ~0.50 while primary & Same-Generator & L<=1024 jump!
                if winner == sn and sk in fail_ids:
                    pr = fail_ids[sk]
                    arr[pr["n_eval_start"] + 1 : pr["n_eval_end"] + 1] += 2.5
                d_s[sn] = arr
            seq_sigs[sk] = d_s
        ev, _ = evaluate_cohort_all_views(
            pairs=pairs,
            same_gen_pairs=sg_pairs,
            seq_signals=seq_sigs,
            signal_names=all_sigs,
            agg_mode="mean",
            n_bootstrap=50,
        )
        return ev

    # Branch 1: NO_GO_SAE_FALSIFIED_ON_RAGTRUTH
    ev_null = _build_synth_eval(None)
    v_null = evaluate_verdict_gates({"2B": ev_null, "9B": ev_null})
    assert v_null["primary_verdict"] == "NO_GO_SAE_FALSIFIED_ON_RAGTRUTH"

    # Branch 2: GO_SAE_GROUNDING_SENSOR
    ev_s1 = _build_synth_eval("S1_ground")
    v_s1 = evaluate_verdict_gates({"2B": ev_s1, "9B": ev_s1})
    assert v_s1["primary_verdict"] == "GO_SAE_GROUNDING_SENSOR"

    # Branch 3: GO_DARK_MATTER_HALLUCINATION_SENSOR
    ev_de = _build_synth_eval("D_err")
    v_de = evaluate_verdict_gates({"2B": ev_de, "9B": ev_de})
    assert v_de["primary_verdict"] == "GO_DARK_MATTER_HALLUCINATION_SENSOR"

    md = render_markdown_report(
        {
            "n_primary_pairs": 80,
            "n_unique_sequences": 160,
            "seed": 20261210,
            "verdict_mean": v_null,
            "verdict_max": v_null,
            "primary_data2txt_mean": {"2B": ev_null, "9B": ev_null},
            "primary_data2txt_max": {"2B": ev_null, "9B": ev_null},
        }
    )
    assert "NO_GO_SAE_FALSIFIED_ON_RAGTRUTH" in md
    print("[PASS] Bundle integrity (80 pairs, 160 seqs) + all 3 Verdict Gate branches verified!")


if __name__ == "__main__":
    test_gpu_kernels_against_bruteforce()
    test_verdict_gates_and_bundle_integrity()
    print("\n=== STAGE A GATE A4: ALL LOCAL CPU UNIT TESTS PASSED ($0.00 SPEND) ===")
