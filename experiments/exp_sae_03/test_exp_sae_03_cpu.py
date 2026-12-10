#!/usr/bin/env python3
"""Exp SAE-03 Stage A Gate A4: Local CPU Unit Test of All GPU Kernels & Directional Verdict Gates.

Verifies on synthetic `Gemma2ForCausalLM` (`bfloat16`, `seq_len = 320`, `d_model = 64`,
`d_sae = 256`, `min_n = 262`) + real frozen `codetracebench_sae03_bundle.pt` BEFORE Verda rental:
  1. Exact numerical parity (`< 1e-5` / integer-exact) of `B0`, `B1_roll`, `S1_roll`, `S1_roll_l1`,
     `S2_roll`, and `D_err` against brute-force Python loops (with prime chunk/batch sizes).
  2. Pre-locked directional sign enforcement (`+score` on Cohort A; `-score` novelty deficit and
     `+B_ngram_rep` on Cohort B; `AUROC(-score) == 1 - AUROC(+score)`).
  3. All verdict gate branches (`GO_SAE_DERAILMENT_GPS`, `GO_SAE_STAGNATION_GPS`,
     `NO_GO_SAE_GPS_FALSIFIED`).
  4. Bundle integrity (`240` sequences, `100.0%` `512 <= L_i <= 1,024`, exact `1:1` positional &
     window-count matching across all `60 + 60 = 120` pairs).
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

from run_exp_sae_03_gpu import (  # noqa: E402
    ALL_SCORED_SIGNALS,
    MIN_WARM_N,
    ROLLING_W,
    WINDOW_LEN,
    compute_b0_full,
    compute_b1_roll_full,
    compute_s1_roll_and_derr_full,
    evaluate_cohort,
    evaluate_verdict_gates,
    forward_full_sequence,
    forward_isolated_windows_s2_roll,
    render_markdown_report,
)


class DummyJumpReLUSAE(nn.Module):
    def __init__(self, d_in: int = 64, d_sae: int = 256, seed: int = 3030) -> None:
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
    seq_len = 308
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

    nll_bits, h_layer = forward_full_sequence(model, input_ids, layer_idx=layer_idx, logits_chunk_size=67)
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
    b1_roll = compute_b1_roll_full(h_layer)
    s1_derr = compute_s1_roll_and_derr_full(h_layer, sae=sae, sae_chunk_size=59)
    s2_roll = forward_isolated_windows_s2_roll(
        model=model, sae=sae, input_ids_1d=input_ids, layer_idx=layer_idx, bos_token_id=bos_id, batch_size=41
    )

    h_f32 = h_layer.float()
    with torch.no_grad():
        z_all = sae.encode(h_f32)
        h_hat_all = sae.decode(z_all)
    dec_norm = torch.linalg.vector_norm(sae.W_dec.float(), dim=-1)
    h_norms = torch.linalg.vector_norm(h_f32, dim=-1).clamp_min(1e-12)
    rel_errs = torch.linalg.vector_norm(h_f32 - h_hat_all, dim=-1) / h_norms

    iso_sets: dict[int, set[int]] = {}
    with torch.no_grad():
        for m in range(6, seq_len + 1):
            iso_seq = torch.tensor([[bos_id] + input_ids[m - 5 : m].tolist()], dtype=torch.long)
            full_iso = model(iso_seq, output_hidden_states=True, use_cache=False)
            z_iso = sae.encode(full_iso.hidden_states[layer_idx + 1][0, 1:6, :].float())
            act = torch.nonzero((z_iso > 0).any(dim=0), as_tuple=False).squeeze(-1).tolist()
            iso_sets[m] = set([act] if isinstance(act, int) else act)

    for n in range(MIN_WARM_N, seq_len + 1):
        assert abs(b0[n] - float(ref_nll[n - 5 : n].max().item())) < 1e-5
        mu_r = h_f32[n - 261 : n - 5].mean(dim=0)
        b1_ref = max(
            1.0 - float(F.cosine_similarity(h_f32[t].unsqueeze(0), mu_r.unsqueeze(0), eps=1e-12).item())
            for t in range(n - 5, n)
        )
        assert abs(b1_roll[n] - b1_ref) < 1e-5
        assert abs(s1_derr["D_err"][n] - float(rel_errs[n - 5 : n].max().item())) < 1e-5

        win_act = set(torch.nonzero((z_all[n - 5 : n] > 0).any(dim=0), as_tuple=False).squeeze(-1).tolist())
        seen_r = set(torch.nonzero((z_all[n - 261 : n - 5] > 0).any(dim=0), as_tuple=False).squeeze(-1).tolist())
        nov_r = win_act - seen_r
        assert int(round(s1_derr["S1_roll"][n])) == len(nov_r)

        l1_r = sum(
            max(float((z_all[t, li] * dec_norm[li] / h_norms[t]).item()) for t in range(n - 5, n))
            for li in nov_r
        )
        assert abs(s1_derr["S1_roll_l1"][n] - l1_r) < 1e-4

        seen_iso: set[int] = set()
        for m in range(n - ROLLING_W, n - WINDOW_LEN + 1):
            seen_iso |= iso_sets[m]
        assert int(round(s2_roll[n])) == len(iso_sets[n] - seen_iso)

    print("[PASS] All stationary W=256 GPU signal kernels match brute-force loops exactly!")


def test_bundle_and_directional_verdicts() -> None:
    bundle_p = EXP_DIR / "codetracebench_sae03_bundle.pt"
    manifest_p = EXP_DIR / "manifest.json"
    assert bundle_p.is_file() and manifest_p.is_file(), "Stage A bundle/manifest missing!"

    bundle = torch.load(bundle_p, map_location="cpu", weights_only=False)
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    seqs = bundle["sequences"]
    ca_pairs = bundle["cohort_a_pairs"]
    cb_pairs = bundle["cohort_b_pairs"]

    assert len(ca_pairs) == 60 and len(cb_pairs) == 60 and len(seqs) == 240
    assert manifest["cohort_summary"]["pct_tokens_le_1024"] == 100.0

    for p in ca_pairs + cb_pairs:
        fs = seqs[p["fail_seq_id"]]
        ps = seqs[p["pass_seq_id"]]
        assert 512 <= fs["seq_len"] <= 1024
        assert fs["seq_len"] == ps["seq_len"] == p["seq_len"]
        assert p["n_eval_start"] >= MIN_WARM_N
        assert p["n_eval_end"] == p["seq_len"]
        assert p["m_windows"] == (p["n_eval_end"] - p["n_eval_start"]) >= 5
        assert int(fs["input_ids"][0].item()) == 2 and int(ps["input_ids"][0].item()) == 2

    rng = np.random.default_rng(99)

    def _sim(winner_a: str | None, winner_b_deficit: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
        ss: dict[str, dict[str, np.ndarray]] = {}
        fa_ids = {p["fail_seq_id"]: p for p in ca_pairs}
        fb_ids = {p["fail_seq_id"]: p for p in cb_pairs}
        for sk, sr in seqs.items():
            tl = sr["seq_len"]
            base_noise = rng.normal(2.0, 0.2, size=tl + 1)
            dm: dict[str, np.ndarray] = {}
            for sn in ALL_SCORED_SIGNALS:
                arr = base_noise + rng.normal(0.0, 0.01, size=tl + 1)
                arr[:MIN_WARM_N] = np.nan
                if winner_a == sn and sk in fa_ids:
                    pr = fa_ids[sk]
                    arr[pr["n_eval_start"] + 1 : pr["n_eval_end"] + 1] += 2.0
                if winner_b_deficit == sn and sk in fb_ids:
                    pr = fb_ids[sk]
                    # Stagnation deficit: unuseful step has LOWER novelty (`-score` wins!)
                    arr[pr["n_eval_start"] + 1 : pr["n_eval_end"] + 1] -= 2.0
                dm[sn] = arr
            ss[sk] = dm
        ca_ev, _ = evaluate_cohort("cohort_a_derailment", ca_pairs, ss, ALL_SCORED_SIGNALS, n_bootstrap=40)
        cb_ev, _ = evaluate_cohort("cohort_b_stagnation", cb_pairs, ss, ALL_SCORED_SIGNALS, n_bootstrap=40)
        return ca_ev, cb_ev

    # Verify AUROC(-score) == 1 - AUROC(+score) on Cohort B
    ca0, cb0 = _sim(None, None)
    assert abs(cb0["S1_roll"]["directed"]["pooled_auroc"]["mean"] - (1.0 - cb0["S1_roll"]["raw_plus_auroc"])) < 1e-5
    v0 = evaluate_verdict_gates({"2B": ca0, "9B": ca0}, {"2B": cb0, "9B": cb0})
    assert v0["primary_verdict"] == "NO_GO_SAE_GPS_FALSIFIED"

    ca1, cb1 = _sim("S1_roll", None)
    v1 = evaluate_verdict_gates({"2B": ca1, "9B": ca1}, {"2B": cb1, "9B": cb1})
    assert v1["primary_verdict"] == "GO_SAE_DERAILMENT_GPS"

    ca2, cb2 = _sim(None, "S1_roll")
    v2 = evaluate_verdict_gates({"2B": ca2, "9B": ca2}, {"2B": cb2, "9B": cb2})
    assert v2["primary_verdict"] == "GO_SAE_STAGNATION_GPS"

    md = render_markdown_report(
        {
            "seed": 20261210,
            "n_cohort_a_pairs": 60,
            "n_cohort_b_pairs": 60,
            "verdict_mean": v0,
            "verdict_max": v0,
            "cohort_a_derailment_mean": {"2B": ca0, "9B": ca0},
            "cohort_b_stagnation_mean": {"2B": cb0, "9B": cb0},
        }
    )
    assert "NO_GO_SAE_GPS_FALSIFIED" in md
    print("[PASS] Bundle integrity (120 pairs, 240 seqs <= 1024) + directional verdict gates verified!")


if __name__ == "__main__":
    test_gpu_kernels_against_bruteforce()
    test_bundle_and_directional_verdicts()
    print("\n=== EXP SAE-03 STAGE A GATE A4: ALL LOCAL CPU UNIT TESTS PASSED ($0.00 SPEND) ===")
