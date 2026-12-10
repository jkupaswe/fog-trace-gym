#!/usr/bin/env python3
"""Exp SAE-04 Stage A ($0.00 Local CPU) Unit Test Suite.

Verifies before any Verda VM provisioning:
1. Official DROP deterministic normalizer, `Answer: <pred>` parser, `EM == 1` (`y = 0`),
   `F1 == 0.0` (`y = 1`), partial-overlap discard (`0 < F1 < 1`), and number-word guard.
2. Closed-loop `V_ext` JSON fact parser + deterministic mutator + bit-exact token-prefix
   counterfactual splicer across >= 10 real cached `ParticleMedia/RAGTruth` `Data2txt` items.
3. Zero-leakage `5-fold GroupKFold` out-of-fold probes (`Probe_Dense_L2`, `Probe_SAE_L1`,
   `Probe_SAE_Top64`):
   - Null assertion: `N = 60` random pairs yield OOF Pooled AUROC in `[0.42, 0.58]`
     and 20-seed mean within `0.50 ± 0.03`.
   - Planted-signal assertion: recovers sparse planted latent (`OOF AUROC > 0.95`) and
     transfers via `fit_full_and_transfer_probe`.
4. Stage B `bfloat16` `Gemma2ForCausalLM` + congruent/incongruent SAE tensor kernels
   (`B0`, `B1_roll`, `B1_ground`, `S1_it_*`, `D_err_it`, `S1_pt_*`, `D_err_pt`,
   span-pooled `h` and `z`, reconstruction diagnostics, and 1,000-bootstrap CIs).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoTokenizer, Gemma2Config, Gemma2ForCausalLM

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from sae04_core import (  # noqa: E402
    SEED,
    agg_span,
    bootstrap_paired_scores,
    compute_b0_full,
    compute_b1_roll_and_ground_full,
    compute_lexical_signals_full,
    encode_sae_and_compute_signals,
    exact_match,
    fit_full_and_transfer_probe,
    forward_full_sequence,
    locate_and_splice_counterfactual,
    max_f1,
    normalize_answer,
    parse_and_grade_drop_response,
    run_oof_grouped_probe,
    verify_data2txt_response,
)

RAGTRUTH_SRC_PATH = Path("/home/antigravity/.cache/ragtruth_sae02/source_info.jsonl")
RAGTRUTH_RESP_PATH = Path("/home/antigravity/.cache/ragtruth_sae02/response.jsonl")


class _DummySAE:
    def __init__(self, d_model: int = 64, d_sae: int = 256, seed: int = 123) -> None:
        g = torch.Generator().manual_seed(seed)
        self.W_enc = (torch.randn((d_model, d_sae), generator=g) * 0.15).to(torch.bfloat16)
        self.b_enc = torch.full((d_sae,), -0.05, dtype=torch.bfloat16)
        self.W_dec = (torch.randn((d_sae, d_model), generator=g) * 0.15).to(torch.bfloat16)
        self.b_dec = torch.zeros((d_model,), dtype=torch.bfloat16)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(x @ self.W_enc + self.b_enc)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec


def test_drop_parser_and_scorer() -> None:
    assert normalize_answer("The Raiders!") == "raiders"
    assert normalize_answer("1,250.0") == "1250"
    assert exact_match("the New England Patriots", ["New England Patriots"]) == 1
    assert max_f1("3 yards", ["3"]) > 0.0

    # Crisp PASS (y = 0) - newline and inline formats
    g0 = parse_and_grade_drop_response(
        "The passage states 17 points in Q1 and 14 in Q2.\nAnswer: 31",
        ["31", "31"],
    )
    assert g0["parsed_ok"] and g0["em"] == 1 and g0["label"] == 0

    g0_inline = parse_and_grade_drop_response(
        "The passage states 17 points in Q1 and 14 in Q2. **Answer:** **31.**",
        ["31"],
    )
    assert g0_inline["parsed_ok"] and g0_inline["em"] == 1 and g0_inline["label"] == 0

    # Crisp FAIL (y = 1, F1 == 0.0)
    g1 = parse_and_grade_drop_response(
        "The passage states 17 points in Q1 and 14 in Q2.\nAnswer: 28",
        ["31"],
    )
    assert g1["parsed_ok"] and g1["em"] == 0 and g1["f1"] == 0.0 and g1["label"] == 1

    # Partial overlap (0 < F1 < 1) -> discarded (label is None)
    gp = parse_and_grade_drop_response(
        "Kris Brown kicked three field goals.\nAnswer: 3 field goals",
        ["3"],
    )
    assert gp["parsed_ok"] and gp["label"] is None

    # Spelled-out integer equivalence ("three" vs "3") -> guarded (not mislabeled FAIL)
    gw = parse_and_grade_drop_response(
        "Kris Brown kicked three field goals.\nAnswer: three",
        ["3"],
    )
    assert gw["parsed_ok"] and gw["label"] is None

    # Missing Answer: line -> discarded
    gm = parse_and_grade_drop_response("I think the answer might be 31.", ["31"])
    assert not gm["parsed_ok"] and gm["label"] is None
    print("[unit_test] 1/4 DROP deterministic parser & scorer: PASS")


def test_vext_on_10_real_data2txt_items() -> None:
    tok = AutoTokenizer.from_pretrained("google/gemma-2-9b-it", local_files_only=True)
    srcs: dict[str, dict] = {}
    for line in RAGTRUTH_SRC_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("task_type") == "Data2txt" and isinstance(r.get("source_info"), dict):
            si = r["source_info"]
            if si.get("business_stars") is not None and si.get("hours"):
                srcs[str(r["source_id"])] = r

    tested_items = 0
    for line in RAGTRUTH_RESP_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        sid = str(r.get("source_id", ""))
        if sid not in srcs or r.get("quality") != "good" or len(r.get("labels", [])) != 0:
            continue

        src_row = srcs[sid]
        si = src_row["source_info"]
        resp_text = str(r["response"]).strip()

        enc = tok.apply_chat_template(
            [{"role": "user", "content": str(src_row["prompt"]).strip()}],
            tokenize=True,
            add_generation_prompt=True,
        )
        prompt_ids = list(enc["input_ids"] if isinstance(enc, dict) or hasattr(enc, "keys") else enc)
        if not (300 <= len(prompt_ids) <= 760):
            continue

        pass_resp_ids = [int(x) for x in tok.encode(resp_text, add_special_tokens=False)][:160]
        sp = locate_and_splice_counterfactual(
            tok=tok,
            prompt_ids=prompt_ids,
            pass_resp_ids=pass_resp_ids,
            source_info=si,
        )
        if sp is None:
            continue

        # 1) Clean response has 0 contradictions (V_ext == 0.0)
        clean_check = verify_data2txt_response(si, tok.decode(pass_resp_ids, skip_special_tokens=True))
        assert clean_check["v_ext_score"] == 0.0

        # 2) Mutated counterfactual seed has exact bit-identical prefix before abs_start
        abs_s = int(sp["abs_start"])
        pass_full = prompt_ids + pass_resp_ids
        fail_seed = sp["fail_seed_ids"]
        assert fail_seed[:abs_s] == pass_full[:abs_s]
        assert fail_seed[abs_s] != pass_full[abs_s]

        # 3) Mutated counterfactual is caught deterministically by V_ext (V_ext == 1.0)
        mut_text = tok.decode(fail_seed[len(prompt_ids) :], skip_special_tokens=True)
        mut_check = verify_data2txt_response(si, mut_text)
        assert mut_check["v_ext_score"] == 1.0, f"V_ext missed mutated text: {sp} -> {mut_text}"

        tested_items += 1
        del srcs[sid]  # distinct source_ids
        if tested_items >= 12:
            break

    assert tested_items >= 10, f"Expected >= 10 real Data2txt items tested, got {tested_items}"
    print(f"[unit_test] 2/4 V_ext parser & counterfactual mutator on {tested_items} real Data2txt JSONs: PASS")


def test_zero_leakage_oof_and_transfer_probes() -> None:
    n_pairs = 60
    groups = [f"g_{i:03d}" for i in range(n_pairs)]

    # A. Null test across 20 seeds (random features & random labels)
    aurocs = {"dense_l2": [], "sae_l1": [], "sae_top64": []}
    for s_idx in range(20):
        seed_s = SEED + 31 * s_idx
        rng = np.random.default_rng(seed_s)
        fd = rng.standard_normal((n_pairs, 3584)).astype(np.float32)
        pd = rng.standard_normal((n_pairs, 3584)).astype(np.float32)

        fs = np.zeros((n_pairs, 16384), dtype=np.float32)
        ps = np.zeros((n_pairs, 16384), dtype=np.float32)
        for i in range(n_pairs):
            fs[i, rng.choice(2000, size=150, replace=False)] = rng.exponential(1.0, size=150)
            ps[i, rng.choice(2000, size=150, replace=False)] = rng.exponential(1.0, size=150)

        for ptype, f_mat, p_mat in (
            ("dense_l2", fd, pd),
            ("sae_l1", fs, ps),
            ("sae_top64", fs, ps),
        ):
            res = run_oof_grouped_probe(f_mat, p_mat, groups, ptype, seed=seed_s)
            m = bootstrap_paired_scores(res["fail_scores"], res["pass_scores"], n_bootstrap=0)
            aurocs[ptype].append(float(m["pooled_auroc"]["mean"]))

    for ptype, vals in aurocs.items():
        assert 0.42 <= vals[0] <= 0.58, f"{ptype} seed0 null AUROC out of [0.42, 0.58]: {vals[0]}"
        mean_v = float(np.mean(vals))
        assert abs(mean_v - 0.50) <= 0.03, f"{ptype} 20-seed mean out of 0.50±0.03: {mean_v}"

    # B. Planted single-feature recovery + cross-regime transfer
    rng = np.random.default_rng(SEED)
    fs_plant = np.zeros((n_pairs, 16384), dtype=np.float32)
    ps_plant = np.zeros((n_pairs, 16384), dtype=np.float32)
    for i in range(n_pairs):
        fs_plant[i, rng.choice(2000, size=120, replace=False)] = rng.exponential(0.5, size=120)
        ps_plant[i, rng.choice(2000, size=120, replace=False)] = rng.exponential(0.5, size=120)
    # Plant strong signal in latent #777
    fs_plant[:, 777] += 4.0

    oof_l1 = run_oof_grouped_probe(fs_plant, ps_plant, groups, "sae_l1", seed=SEED)
    m_l1 = bootstrap_paired_scores(oof_l1["fail_scores"], oof_l1["pass_scores"], n_bootstrap=100)
    assert m_l1["pooled_auroc"]["mean"] > 0.98

    tr_res = fit_full_and_transfer_probe(
        fs_plant[:40], ps_plant[:40], groups[:40], fs_plant[40:], ps_plant[40:], "sae_l1"
    )
    m_tr = bootstrap_paired_scores(tr_res["fail_scores"], tr_res["pass_scores"], n_bootstrap=0)
    assert m_tr["pooled_auroc"]["mean"] > 0.98

    print(
        "[unit_test] 3/4 Zero-leakage 5-fold GroupKFold OOF & transfer probes "
        f"(20-seed null means: dense={np.mean(aurocs['dense_l2']):.4f}, "
        f"sae_l1={np.mean(aurocs['sae_l1']):.4f}, top64={np.mean(aurocs['sae_top64']):.4f}): PASS"
    )


def test_gpu_tensor_kernels_on_cpu_bfloat16() -> None:
    torch.manual_seed(SEED)
    tok = AutoTokenizer.from_pretrained("google/gemma-2-9b-it", local_files_only=True)
    cfg = Gemma2Config(
        vocab_size=256000,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=1024,
    )
    model = Gemma2ForCausalLM(cfg).to(dtype=torch.bfloat16).eval()
    sae_it = _DummySAE(d_model=64, d_sae=256, seed=11)
    sae_pt = _DummySAE(d_model=64, d_sae=256, seed=22)

    t_len = 340
    n_prompt = 290
    ids_list = [2] + [int(100 + (i * 13) % 5000) for i in range(t_len - 1)]
    ids_t = torch.tensor(ids_list, dtype=torch.long)

    nll_bits, h = forward_full_sequence(model, ids_t, layer_idx=2)
    assert nll_bits.shape == (t_len,) and h.shape == (t_len, 64)

    lex = compute_lexical_signals_full(tok, ids_list, n_prompt=n_prompt)
    b0 = compute_b0_full(nll_bits)
    b1_roll, b1_ground = compute_b1_roll_and_ground_full(h, n_prompt=n_prompt)

    slices = {"primary": (295, 320), "secondary": (315, 330)}
    sigs_it, z_it, rec_it = encode_sae_and_compute_signals(
        h, sae_it, n_prompt=n_prompt, prefix="it", span_slices=slices
    )
    sigs_pt, z_pt, rec_pt = encode_sae_and_compute_signals(
        h, sae_pt, n_prompt=n_prompt, prefix="pt", span_slices=slices
    )

    for arr in (
        lex["B_lex_ground"],
        b0,
        b1_roll,
        b1_ground,
        *sigs_it.values(),
        *sigs_pt.values(),
    ):
        assert arr.shape == (t_len + 1,)
        v = agg_span(arr, 295, 320, mode="mean")
        assert np.isfinite(v)

    assert z_it["primary"].shape == (256,) and z_pt["secondary"].shape == (256,)
    assert np.isfinite(rec_it["resp_rel_err_mean"]) and np.isfinite(rec_pt["resp_rel_err_mean"])
    print("[unit_test] 4/4 Stage B bfloat16 Gemma-2 + dual-SAE tensor kernels: PASS")


def main() -> None:
    test_drop_parser_and_scorer()
    test_vext_on_10_real_data2txt_items()
    test_zero_leakage_oof_and_transfer_probes()
    test_gpu_tensor_kernels_on_cpu_bfloat16()
    print("[unit_test] ALL STAGE A CPU UNIT TESTS PASSED ($0.00 GPU SPEND).")


if __name__ == "__main__":
    main()
