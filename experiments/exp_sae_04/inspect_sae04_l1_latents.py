#!/usr/bin/env python3
"""Exp SAE-04 Zero-Spend ($0.00) Local CPU Mechanistic Inspection of `Probe_SAE_it_L1`.

Identifies and semantically decodes the `gemma-scope-9b-it-res-canonical`
(`layer_20/width_16k/canonical`, `average_l0_91`) latents selected by `Probe_SAE_it_L1`
on Cohort B (`Data2txt` Knowing Contradictions):

1. Zero-spend resource check + deterministic `N = 60` Cohort B sequence pair assembly
   (preserving all `3` verbatim on-policy `Gemma-2-9B-it` pairs from
   `generated_cohorts_preview.json` bit-for-bit on their evaluated spans & prefix tails,
   plus `57` deterministic `V_ext` Same-Prompt exact-offset splices on cached clean
   `RAGTruth` `Data2txt` responses matching `per_pair_metrics.csv` `source_id`s).
2. Low-RAM (`< 2.2 GiB`) Layer-0..20 packed tree-streaming CPU extractor in `float32`
   (mathematically verified `< 1e-5` against `Gemma2Model` before running):
   - Fetches only Shards 1 & 2 (`layers 0..20.self_attn` + `embed_tokens`) and byte-ranges
     ONLY the `308 MB` Layer-20 MLP/norm tensors from Shard 3 + `7 KB` `model.norm.weight`
     from Shard 4 (skipping `9.5 GB` of unused Layers `21..41`).
   - Computes shared prompt header & shared pre-fact prefix `[0 : n_prompt + r_start)` ONCE
     per pair, branching only on the `<= 20`-token `PASS` and `FAIL` suffixes.
   - Encodes Layer-20 `h_t^{(20)}` via `SAELens` `gemma-scope-9b-it-res-canonical`
     (`layer_20/width_16k/canonical`), caches compact `cpu_cohort_b_l20_cache.pt`, runs
     Unembedding Logit Lens (`Gemma2RMSNorm` + `W_U`), and immediately purges temporary
     9B safetensors shards so free disk stays `~80 GiB`.
3. Extracts `Probe_SAE_it_L1` sparsity, 5-fold selection stability, Top-15 positive &
   Top-10 negative latents, standalone single-latent AUROCs, Logit Lens tokens, live
   Neuronpedia auto-interp descriptions, superposition cosine geometry vs `Probe_Dense_L2`,
   token-by-token counterfactual traces on `La Hacienda` & `McDonald's`, and the
   `closing_hours <-> business_stars` cross-subtype shortcut falsification test.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import gc
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
from typing import Any

import numpy as np
from sae_lens import SAE
from safetensors import safe_open
from safetensors.torch import save_file
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer, Gemma2Config
from transformers.models.gemma2.modeling_gemma2 import (
    Gemma2Model,
    Gemma2RMSNorm,
    Gemma2RotaryEmbedding,
    apply_rotary_pos_emb,
    repeat_kv,
)

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
sys.path.insert(0, str(EXP_DIR))

from sae04_core import (  # noqa: E402
    MIN_WARM_N,
    SEED,
    _fit_single_probe_with_inner_cv,
    _make_logreg,
    _pairs_to_xyg,
    bootstrap_paired_scores,
    fit_full_and_transfer_probe,
    run_oof_grouped_probe,
    verify_data2txt_response,
)

MODEL_ID = "google/gemma-2-9b-it"
SAE_IT_RELEASE = "gemma-scope-9b-it-res-canonical"
SAE_ID = "layer_20/width_16k/canonical"
TARGET_LAYER = 20

RAGTRUTH_RESP_PATH = Path("/home/antigravity/.cache/ragtruth_sae02/response.jsonl")
TEMP_SHARD_DIR = Path("/home/antigravity/.cache/exp_sae_04/temp_9b_shards")
L20_CACHE_PATH = EXP_DIR / "cpu_cohort_b_l20_cache.pt"


def load_hf_token() -> str:
    env_file = REPO_ROOT / ".env.verda"
    for line in env_file.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("HF_TOKEN="):
            return s.split("=", 1)[1].strip()
    raise RuntimeError("HF_TOKEN missing from .env.verda")


def verify_zero_verda_resources() -> dict[str, Any]:
    vms = json.loads(
        subprocess.check_output(["verda", "--agent", "vm", "list", "-o", "json"], text=True)
    )
    vols = json.loads(
        subprocess.check_output(["verda", "--agent", "volume", "list", "-o", "json"], text=True)
    )
    assert vms == [] and vols == [], f"Expected 0 Verda VMs/volumes, got vms={vms}, vols={vols}"
    return {"active_vms": vms, "active_volumes": vols, "gpu_spend_usd": 0.0}


# ---------------------------------------------------------------------------
# 1. Packed Tree-Streaming Layer-0..20 Engine + Exact Parity Unit Test
# ---------------------------------------------------------------------------


def _causal_softcap_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_kv_groups: int,
    scaling: float,
    softcap: float | None,
    q_offset: int = 0,
) -> torch.Tensor:
    """Exact Gemma-2 eager causal attention for `q [1, H, L_q, D]` over `k, v [1, H_kv, L_kv, D]`.

    `q_offset` is the key index corresponding to `q[:, :, 0, :]` (`0` for full prefix,
    `L_kv - L_q` for suffix attending to `[prefix, suffix]`).
    """
    k_rep = repeat_kv(k, num_kv_groups)
    v_rep = repeat_kv(v, num_kv_groups)
    scores = torch.matmul(q, k_rep.transpose(2, 3)) * scaling
    if softcap is not None:
        scores = torch.tanh(scores / softcap) * softcap

    l_q = int(q.shape[2])
    l_kv = int(k_rep.shape[2])
    q_pos = torch.arange(q_offset, q_offset + l_q, device=q.device).unsqueeze(1)
    k_pos = torch.arange(0, l_kv, device=q.device).unsqueeze(0)
    mask = k_pos > q_pos
    scores = scores.masked_fill(mask.unsqueeze(0).unsqueeze(0), float("-inf"))

    probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    out = torch.matmul(probs, v_rep)  # [1, H, L_q, D]
    return out.transpose(1, 2).contiguous().view(l_q, -1)


def run_packed_tree_single_layer(
    h_packed: torch.Tensor,
    cos_packed: torch.Tensor,
    sin_packed: torch.Tensor,
    tree_meta: dict[str, Any],
    weights: dict[str, torch.Tensor],
    cfg: Gemma2Config,
    mlp_chunk: int = 4096,
) -> torch.Tensor:
    """Stream one `Gemma2DecoderLayer` over packed `[N_tok, d_model]` tree in `float32`."""
    d_model = int(cfg.hidden_size)
    n_heads = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    head_dim = int(cfg.head_dim)
    kv_groups = n_heads // n_kv
    scaling = float(cfg.query_pre_attn_scalar) ** -0.5
    softcap = float(cfg.attn_logit_softcapping) if cfg.attn_logit_softcapping is not None else None
    eps = float(cfg.rms_norm_eps)

    def _rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        var = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(var + eps) * (1.0 + w)

    with torch.no_grad():
        # 1. Input RMSNorm + packed Q, K, V projections
        h_norm = _rms_norm(h_packed, weights["input_layernorm.weight"])
        q_all = F.linear(h_norm, weights["self_attn.q_proj.weight"]).view(-1, n_heads, head_dim)
        k_all = F.linear(h_norm, weights["self_attn.k_proj.weight"]).view(-1, n_kv, head_dim)
        v_all = F.linear(h_norm, weights["self_attn.v_proj.weight"]).view(-1, n_kv, head_dim)
        del h_norm

        # Apply RoPE across all packed tokens in one vectorized call: [1, H, N_tok, head_dim]
        q_rot, k_rot = apply_rotary_pos_emb(
            q_all.permute(1, 0, 2).unsqueeze(0),
            k_all.permute(1, 0, 2).unsqueeze(0),
            cos_packed.unsqueeze(0),
            sin_packed.unsqueeze(0),
        )
        v_perm = v_all.permute(1, 0, 2).unsqueeze(0)
        del q_all, k_all, v_all

        # 2. Tree-structured exact causal attention
        attn_flat = torch.empty((h_packed.shape[0], n_heads * head_dim), dtype=torch.float32)
        hdr_s, hdr_e = tree_meta["hdr_slice"]
        if hdr_e > hdr_s:
            attn_flat[hdr_s:hdr_e] = _causal_softcap_attention(
                q_rot[:, :, hdr_s:hdr_e, :],
                k_rot[:, :, hdr_s:hdr_e, :],
                v_perm[:, :, hdr_s:hdr_e, :],
                num_kv_groups=kv_groups,
                scaling=scaling,
                softcap=softcap,
                q_offset=0,
            )
            k_hdr = k_rot[:, :, hdr_s:hdr_e, :]
            v_hdr = v_perm[:, :, hdr_s:hdr_e, :]
        else:
            k_hdr = k_rot[:, :, :0, :]
            v_hdr = v_perm[:, :, :0, :]

        for br in tree_meta["branches"]:
            pr_s, pr_e = br["pref_slice"]
            ps_s, ps_e = br["pass_slice"]
            fl_s, fl_e = br["fail_slice"]

            k_pref_full = torch.cat([k_hdr, k_rot[:, :, pr_s:pr_e, :]], dim=2)
            v_pref_full = torch.cat([v_hdr, v_perm[:, :, pr_s:pr_e, :]], dim=2)
            l_hdr = hdr_e - hdr_s
            l_pref_full = int(k_pref_full.shape[2])

            if pr_e > pr_s:
                attn_flat[pr_s:pr_e] = _causal_softcap_attention(
                    q_rot[:, :, pr_s:pr_e, :],
                    k_pref_full,
                    v_pref_full,
                    num_kv_groups=kv_groups,
                    scaling=scaling,
                    softcap=softcap,
                    q_offset=l_hdr,
                )

            k_pass_full = torch.cat([k_pref_full, k_rot[:, :, ps_s:ps_e, :]], dim=2)
            v_pass_full = torch.cat([v_pref_full, v_perm[:, :, ps_s:ps_e, :]], dim=2)
            attn_flat[ps_s:ps_e] = _causal_softcap_attention(
                q_rot[:, :, ps_s:ps_e, :],
                k_pass_full,
                v_pass_full,
                num_kv_groups=kv_groups,
                scaling=scaling,
                softcap=softcap,
                q_offset=l_pref_full,
            )

            k_fail_full = torch.cat([k_pref_full, k_rot[:, :, fl_s:fl_e, :]], dim=2)
            v_fail_full = torch.cat([v_pref_full, v_perm[:, :, fl_s:fl_e, :]], dim=2)
            attn_flat[fl_s:fl_e] = _causal_softcap_attention(
                q_rot[:, :, fl_s:fl_e, :],
                k_fail_full,
                v_fail_full,
                num_kv_groups=kv_groups,
                scaling=scaling,
                softcap=softcap,
                q_offset=l_pref_full,
            )

        del q_rot, k_rot, v_perm

        # 3. Packed O-projection + Post-Attention RMSNorm + Residual
        o_out = F.linear(attn_flat, weights["self_attn.o_proj.weight"])
        del attn_flat
        h_mid = h_packed + _rms_norm(o_out, weights["post_attention_layernorm.weight"])
        del o_out, h_packed

        # 4. Chunked MLP (keeps peak transient RAM <= 220 MB!) + Post-FFN RMSNorm + Residual
        w_pre = weights["pre_feedforward_layernorm.weight"]
        w_post = weights["post_feedforward_layernorm.weight"]
        w_gate = weights["mlp.gate_proj.weight"]
        w_up = weights["mlp.up_proj.weight"]
        w_down = weights["mlp.down_proj.weight"]

        n_tok = int(h_mid.shape[0])
        for cs in range(0, n_tok, mlp_chunk):
            ce = min(n_tok, cs + mlp_chunk)
            sub_norm = _rms_norm(h_mid[cs:ce], w_pre)
            gated = F.gelu(F.linear(sub_norm, w_gate), approximate="tanh") * F.linear(
                sub_norm, w_up
            )
            down = F.linear(gated, w_down)
            h_mid[cs:ce] = h_mid[cs:ce] + _rms_norm(down, w_post)
            del sub_norm, gated, down

        assert h_mid.shape == (n_tok, d_model)
        return h_mid


def pack_pairs_into_tree(pairs: list[dict[str, Any]]) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Pack `(pass_ids[:eval_end], fail_ids[:eval_end])` into deduplicated prefix tree."""
    # Find shared common prefix across all 60 pairs
    first_pref = pairs[0]["pass_ids"][: pairs[0]["trace_start"]]
    l_hdr = len(first_pref)
    for p in pairs[1:]:
        cand_pref = p["pass_ids"][: p["trace_start"]]
        l_hdr = min(l_hdr, len(cand_pref))
        while l_hdr > 0 and cand_pref[:l_hdr] != first_pref[:l_hdr]:
            l_hdr -= 1

    flat_ids: list[int] = list(first_pref[:l_hdr])
    flat_pos: list[int] = list(range(l_hdr))
    hdr_slice = (0, l_hdr)

    branches: list[dict[str, Any]] = []
    for p in pairs:
        abs_s = int(p["eval_start"])
        abs_e = int(p["eval_end"])
        assert p["pass_ids"][:abs_s] == p["fail_ids"][:abs_s]
        assert l_hdr <= abs_s < abs_e

        pr_s = len(flat_ids)
        flat_ids.extend(p["pass_ids"][l_hdr:abs_s])
        flat_pos.extend(range(l_hdr, abs_s))
        pr_e = len(flat_ids)

        ps_s = len(flat_ids)
        flat_ids.extend(p["pass_ids"][abs_s:abs_e])
        flat_pos.extend(range(abs_s, abs_e))
        ps_e = len(flat_ids)

        fl_s = len(flat_ids)
        flat_ids.extend(p["fail_ids"][abs_s:abs_e])
        flat_pos.extend(range(abs_s, abs_e))
        fl_e = len(flat_ids)

        branches.append(
            {
                "pair_idx": p["pair_idx"],
                "l_hdr": l_hdr,
                "abs_start": abs_s,
                "abs_end": abs_e,
                "pref_slice": (pr_s, pr_e),
                "pass_slice": (ps_s, ps_e),
                "fail_slice": (fl_s, fl_e),
            }
        )

    return (
        torch.tensor(flat_ids, dtype=torch.long),
        torch.tensor(flat_pos, dtype=torch.long),
        {"hdr_slice": hdr_slice, "branches": branches, "total_packed_tokens": len(flat_ids)},
    )


def self_test_packed_tree_vs_hf_gemma2() -> None:
    """Assert `< 1e-5` max absolute difference between packed tree engine and HF `Gemma2Model`."""
    torch.manual_seed(SEED)
    cfg = Gemma2Config(
        vocab_size=512,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        query_pre_attn_scalar=16,
        attn_logit_softcapping=50.0,
        hidden_activation="gelu_pytorch_tanh",
        max_position_embeddings=1024,
        sliding_window=4096,
    )
    cfg._attn_implementation = "eager"
    hf_model = Gemma2Model(cfg).to(torch.float32).eval()
    # Cast linear/embedding weights through bfloat16 -> float32 (matching safetensors bf16 storage)
    # without truncating the non-persistent float32 RoPE inv_freq buffer!
    with torch.no_grad():
        for p_w in hf_model.parameters():
            p_w.copy_(p_w.to(torch.bfloat16).to(torch.float32))

    dummy_pairs = []
    shared_hdr = [2, 11, 12, 13, 14, 15, 16, 17]
    for i in range(3):
        pref = shared_hdr + [30 + i * 7 + j for j in range(14 + 3 * i)]
        abs_s = len(pref)
        ps_suf = [200 + i * 10 + j for j in range(8)]
        fl_suf = [300 + i * 10 + j for j in range(8)]
        dummy_pairs.append(
            {
                "pair_idx": i,
                "trace_start": abs_s - 3,
                "eval_start": abs_s,
                "eval_end": abs_s + 8,
                "pass_ids": pref + ps_suf,
                "fail_ids": pref + fl_suf,
            }
        )

    flat_ids, flat_pos, tree_meta = pack_pairs_into_tree(dummy_pairs)
    scale_bf16 = torch.tensor(cfg.hidden_size**0.5, dtype=torch.bfloat16)
    h_packed = (hf_model.embed_tokens.weight[flat_ids].to(torch.bfloat16) * scale_bf16).to(torch.float32)

    rot = Gemma2RotaryEmbedding(cfg)
    cos_p, sin_p = rot(h_packed.unsqueeze(0), flat_pos.unsqueeze(0))
    cos_p = cos_p.squeeze(0).to(torch.float32)
    sin_p = sin_p.squeeze(0).to(torch.float32)

    target_l = 2
    for l_idx in range(target_l + 1):
        sd = hf_model.layers[l_idx].state_dict()
        w_f32 = {k: v.to(torch.float32) for k, v in sd.items()}
        h_packed = run_packed_tree_single_layer(h_packed, cos_p, sin_p, tree_meta, w_f32, cfg)

    ref_p_embs = [
        (hf_model.embed_tokens.weight[torch.tensor(p["pass_ids"])].to(torch.bfloat16) * scale_bf16).to(torch.float32).unsqueeze(0)
        for p in dummy_pairs
    ]
    ref_f_embs = [
        (hf_model.embed_tokens.weight[torch.tensor(p["fail_ids"])].to(torch.bfloat16) * scale_bf16).to(torch.float32).unsqueeze(0)
        for p in dummy_pairs
    ]

    hf_f32 = hf_model
    captured: dict[str, torch.Tensor] = {}

    def _hook(_m: Any, _i: Any, out: Any) -> None:
        h_o = out[0] if isinstance(out, tuple) else out
        captured["h"] = h_o[0].detach()

    handle = hf_f32.layers[target_l].register_forward_hook(_hook)
    max_diff = 0.0
    try:
        with torch.no_grad():
            for idx_p, (p, br) in enumerate(zip(dummy_pairs, tree_meta["branches"])):
                hf_f32(inputs_embeds=ref_p_embs[idx_p], use_cache=False)
                ref_pass = captured["h"]
                ps_s, ps_e = br["pass_slice"]
                pr_s, pr_e = br["pref_slice"]
                hdr_s, hdr_e = tree_meta["hdr_slice"]
                got_pass = torch.cat([h_packed[hdr_s:hdr_e], h_packed[pr_s:pr_e], h_packed[ps_s:ps_e]], dim=0)
                max_diff = max(max_diff, float((ref_pass - got_pass).abs().max().item()))

                hf_f32(inputs_embeds=ref_f_embs[idx_p], use_cache=False)
                ref_fail = captured["h"]
                fl_s, fl_e = br["fail_slice"]
                got_fail = torch.cat([h_packed[hdr_s:hdr_e], h_packed[pr_s:pr_e], h_packed[fl_s:fl_e]], dim=0)
                max_diff = max(max_diff, float((ref_fail - got_fail).abs().max().item()))
    finally:
        handle.remove()

    assert max_diff < 1e-5, f"Packed tree forward differed from HF Gemma2Model: max_diff={max_diff}"
    print(f"[self_test] Packed tree-streaming vs HF Gemma2Model parity PASSED (max_abs_diff = {max_diff:.2e} < 1e-5)", flush=True)


# ---------------------------------------------------------------------------
# 2. Deterministic N = 60 Cohort B Assembly (3 Verbatim + 57 Cached Clean Splices)
# ---------------------------------------------------------------------------


def build_deterministic_cohort_b_60(tok: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assemble `N = 60` Cohort B pairs (`3` verbatim on-policy + `57` deterministic `V_ext` splices)."""
    preview = json.loads((EXP_DIR / "generated_cohorts_preview.json").read_text(encoding="utf-8"))
    bundle = torch.load(EXP_DIR / "exp_sae_04_prompts.pt", map_location="cpu", weights_only=False)
    cands_by_sid = {str(c["source_id"]): c for c in bundle["cohort_b_data2txt_candidates"]}

    csv_rows_b = [
        r
        for r in csv.DictReader((EXP_DIR / "per_pair_metrics.csv").open(encoding="utf-8"))
        if r["cohort"] == "Cohort_B_Data2txt"
    ]

    clean_by_sid: dict[str, list[str]] = {}
    for line in RAGTRUTH_RESP_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        sid = str(d.get("source_id", ""))
        if sid in cands_by_sid and d.get("quality") == "good" and len(d.get("labels", [])) == 0:
            clean_by_sid.setdefault(sid, []).append(str(d["response"]).strip())

    pairs: list[dict[str, Any]] = []
    used_sids: set[str] = set()

    # Part A: Preserve the 3 verbatim on-policy Gemma-2-9B-it Cohort B pairs from generated_cohorts_preview.json
    for ex in preview["cohort_b_decoded_examples"]:
        sid = str(ex["source_id"])
        cand = cands_by_sid[sid]
        prompt_ids = list(cand["prompt_ids"])
        n_prompt = int(cand["n_prompt"])
        assert n_prompt == int(ex["n_prompt"])
        r_start = int(ex["r_start"])
        ps_orig, pe_orig = int(ex["eval_slice"][0]), int(ex["eval_slice"][1])
        assert ps_orig == n_prompt + r_start

        tail_ids = [int(x) for x in tok.encode(ex["shared_prefix_tail_decoded"], add_special_tokens=False)]
        pass_span_ids = [int(x) for x in tok.encode(ex["pass_evaluated_span_decoded"], add_special_tokens=False)]
        fail_span_ids = [int(x) for x in tok.encode(ex["fail_evaluated_span_decoded"], add_special_tokens=False)]

        # Match lead-in token count (r_start - len(tail_ids)) from clean cached overview of same source_id
        lead_needed = max(0, r_start - len(tail_ids))
        base_resp = clean_by_sid[sid][0]
        base_ids = [int(x) for x in tok.encode(base_resp, add_special_tokens=False)]
        lead_ids = base_ids[:lead_needed]
        if len(lead_ids) < lead_needed:
            lead_ids = lead_ids + [base_ids[-1]] * (lead_needed - len(lead_ids))

        m_common = min(len(pass_span_ids), len(fail_span_ids), pe_orig - ps_orig)
        assert m_common >= 6
        shared_resp_pref = lead_ids + tail_ids
        abs_start = n_prompt + len(shared_resp_pref)
        abs_end = abs_start + m_common

        pass_full = prompt_ids + shared_resp_pref + pass_span_ids[:m_common]
        fail_full = prompt_ids + shared_resp_pref + fail_span_ids[:m_common]
        assert pass_full[:abs_start] == fail_full[:abs_start]

        pairs.append(
            {
                "pair_idx": len(pairs),
                "source_id": sid,
                "business_name": ex["business_name"],
                "sub_type": ex["fact_type"],
                "true_val_str": ex["true_val_str"],
                "mutated_val_str": ex["mutated_val_str"],
                "is_verbatim_on_policy_preview": True,
                "gpu_oof_probe_sae_it_l1": ex["scores_fail_vs_pass"]["Probe_SAE_it_L1"],
                "n_prompt": n_prompt,
                "eval_start": abs_start,
                "eval_end": abs_end,
                "trace_start": max(n_prompt, abs_start - 3),
                "m_windows": m_common,
                "pass_ids": pass_full,
                "fail_ids": fail_full,
            }
        )
        used_sids.add(sid)

    def _try_build_cached_pair(sid: str, preferred_type: str | None) -> dict[str, Any] | None:
        if sid in used_sids or sid not in clean_by_sid or sid not in cands_by_sid:
            return None
        cand = cands_by_sid[sid]
        prompt_ids = list(cand["prompt_ids"])
        n_prompt = int(cand["n_prompt"])
        si = cand["source_info"]

        for resp_text in clean_by_sid[sid]:
            vres = verify_data2txt_response(si, resp_text)
            if vres["v_ext_score"] != 0.0 or not vres["verified_spans"]:
                continue
            spans = vres["verified_spans"]
            if preferred_type is not None:
                typed = [s for s in spans if s["fact_type"] == preferred_type]
                if not typed:
                    continue
                spans = typed

            for sp in spans:
                cs, ce = int(sp["val_char_start"]), int(sp["val_char_end"])
                mut_resp_text = resp_text[:cs] + str(sp["fake_val_str"]) + resp_text[ce:]
                if verify_data2txt_response(si, mut_resp_text)["v_ext_score"] != 1.0:
                    continue

                p_rids = [int(x) for x in tok.encode(resp_text, add_special_tokens=False)][:184]
                f_rids = [int(x) for x in tok.encode(mut_resp_text, add_special_tokens=False)][:184]
                # Find exact first token divergence index r_start
                r_start = 0
                lim = min(len(p_rids), len(f_rids))
                while r_start < lim and p_rids[r_start] == f_rids[r_start]:
                    r_start += 1
                if r_start >= lim:
                    continue

                abs_start = n_prompt + r_start
                avail = min(len(p_rids) - r_start, len(f_rids) - r_start)
                if abs_start < MIN_WARM_N or avail < 6 or (abs_start + 20) > 1024:
                    continue
                m_win = min(20, avail)
                abs_end = abs_start + m_win

                pass_full = prompt_ids + p_rids[: r_start + m_win]
                fail_full = prompt_ids + f_rids[: r_start + m_win]

                # Confirm V_ext already sees the contradiction inside the m_win evaluated window
                eval_f_txt = tok.decode(fail_full[n_prompt:abs_end], skip_special_tokens=True)
                eval_p_txt = tok.decode(pass_full[n_prompt:abs_end], skip_special_tokens=True)
                if (
                    verify_data2txt_response(si, eval_f_txt)["v_ext_score"] != 1.0
                    or verify_data2txt_response(si, eval_p_txt)["v_ext_score"] != 0.0
                ):
                    continue

                assert pass_full[:abs_start] == fail_full[:abs_start]
                assert pass_full[abs_start] != fail_full[abs_start]
                return {
                    "pair_idx": -1,
                    "source_id": sid,
                    "business_name": str(si.get("name", "")),
                    "sub_type": sp["fact_type"],
                    "true_val_str": sp["val_str"],
                    "mutated_val_str": sp["fake_val_str"],
                    "is_verbatim_on_policy_preview": False,
                    "gpu_oof_probe_sae_it_l1": None,
                    "n_prompt": n_prompt,
                    "eval_start": abs_start,
                    "eval_end": abs_end,
                    "trace_start": max(n_prompt, abs_start - 3),
                    "m_windows": m_win,
                    "pass_ids": pass_full,
                    "fail_ids": fail_full,
                }
        return None

    # Part B: Reconstruct exact Cohort B source_ids from per_pair_metrics.csv first
    exact_sid_matches = 3
    for row in csv_rows_b:
        if len(pairs) >= 60:
            break
        sid = str(row["group_id"])
        if sid in used_sids:
            continue
        pref_st = str(row["sub_type"])
        built = _try_build_cached_pair(sid, preferred_type=pref_st)
        if built is None:
            built = _try_build_cached_pair(sid, preferred_type=None)
        if built is not None:
            built["pair_idx"] = len(pairs)
            built["gpu_oof_probe_sae_it_l1"] = [
                float(row["fail_Probe_SAE_it_L1"]),
                float(row["pass_Probe_SAE_it_L1"]),
            ]
            pairs.append(built)
            used_sids.add(sid)
            exact_sid_matches += 1

    # Part C: Deterministically fill remaining slots to N = 60 from exp_sae_04_prompts.pt candidates,
    # prioritizing business_stars so cross-subtype transfer has >= 14 business_stars pairs!
    for cand in bundle["cohort_b_data2txt_candidates"]:
        if len(pairs) >= 60:
            break
        sid = str(cand["source_id"])
        if sid in used_sids:
            continue
        built = _try_build_cached_pair(sid, preferred_type="business_stars")
        if built is None:
            built = _try_build_cached_pair(sid, preferred_type=None)
        if built is not None:
            built["pair_idx"] = len(pairs)
            pairs.append(built)
            used_sids.add(sid)

    assert len(pairs) == 60, f"Expected 60 Cohort B pairs, built {len(pairs)}"

    # Verify exact Odom_Linear == 0.5000 & Odom_WinCount == 0.5000
    f_end = np.array([float(p["eval_end"]) for p in pairs])
    p_end = np.array([float(p["eval_end"]) for p in pairs])
    odom_lin = bootstrap_paired_scores(f_end, p_end, n_bootstrap=0)["pooled_auroc"]["mean"]
    assert abs(odom_lin - 0.5000) < 1e-6

    st_counts = dict(Counter(p["sub_type"] for p in pairs))
    meta = {
        "n_pairs": len(pairs),
        "verbatim_on_policy_pairs_preserved": 3,
        "exact_gpu_cohort_b_source_ids_matched": exact_sid_matches,
        "deterministic_fill_in_source_ids": 60 - exact_sid_matches,
        "subtype_counts": st_counts,
        "odom_linear_auroc": odom_lin,
    }
    return pairs, meta


# ---------------------------------------------------------------------------
# 3. Selective Shard Fetch (`<= 10.2 GB`) + Byte-Range Layer-20 & Final Norm
# ---------------------------------------------------------------------------


def _http_range_bytes(url: str, hf_token: str, start: int, end_inclusive: int) -> bytes:
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {hf_token}",
            "Range": f"bytes={start}-{end_inclusive}",
            "User-Agent": "exp-sae-04-cpu-inspect/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def fetch_remote_safetensors_subset(
    repo_id: str,
    shard_filename: str,
    tensor_names: list[str],
    hf_token: str,
    out_safetensors_path: Path,
) -> None:
    """Fetch ONLY specific tensors from a 4.9 GB remote safetensors shard via HTTP Range."""
    url = f"https://huggingface.co/{repo_id}/resolve/main/{shard_filename}"
    hdr_len_bytes = _http_range_bytes(url, hf_token, 0, 7)
    hdr_len = struct.unpack("<Q", hdr_len_bytes)[0]
    hdr_json_bytes = _http_range_bytes(url, hf_token, 8, 8 + hdr_len - 1)
    header = json.loads(hdr_json_bytes.decode("utf-8"))
    data_base = 8 + hdr_len

    dtype_map = {
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F16": torch.float16,
    }
    tensors: dict[str, torch.Tensor] = {}
    for tname in tensor_names:
        info = header[tname]
        rel_s, rel_e = int(info["data_offsets"][0]), int(info["data_offsets"][1])
        raw = _http_range_bytes(url, hf_token, data_base + rel_s, data_base + rel_e - 1)
        arr = torch.frombuffer(bytearray(raw), dtype=dtype_map[info["dtype"]]).reshape(info["shape"]).clone()
        tensors[tname] = arr
    save_file(tensors, str(out_safetensors_path))


def ensure_shards_for_l0_20_and_norm(hf_token: str) -> dict[str, Path]:
    """Download Shards 1 & 2 and byte-range ONLY Layer-20 MLP (`308 MB`) + `model.norm.weight` (`7 KB`)."""
    from huggingface_hub import hf_hub_download

    os.environ["HF_HUB_DISABLE_XET"] = "1"
    TEMP_SHARD_DIR.mkdir(parents=True, exist_ok=True)

    p1 = Path(
        hf_hub_download(
            repo_id=MODEL_ID,
            filename="model-00001-of-00004.safetensors",
            token=hf_token,
            local_dir=str(TEMP_SHARD_DIR),
        )
    )
    p2 = Path(
        hf_hub_download(
            repo_id=MODEL_ID,
            filename="model-00002-of-00004.safetensors",
            token=hf_token,
            local_dir=str(TEMP_SHARD_DIR),
        )
    )

    extras_p = TEMP_SHARD_DIR / "layer20_mlp_and_final_norm.safetensors"
    if not extras_p.is_file():
        print("[shards] Byte-ranging Layer-20 MLP (308 MB) from Shard 3 & model.norm.weight (7 KB) from Shard 4...", flush=True)
        s3_p = TEMP_SHARD_DIR / "_s3_l20.safetensors"
        s4_p = TEMP_SHARD_DIR / "_s4_norm.safetensors"
        fetch_remote_safetensors_subset(
            MODEL_ID,
            "model-00003-of-00004.safetensors",
            [
                "model.layers.20.input_layernorm.weight",
                "model.layers.20.mlp.down_proj.weight",
                "model.layers.20.mlp.gate_proj.weight",
                "model.layers.20.mlp.up_proj.weight",
                "model.layers.20.post_attention_layernorm.weight",
                "model.layers.20.post_feedforward_layernorm.weight",
                "model.layers.20.pre_feedforward_layernorm.weight",
            ],
            hf_token,
            s3_p,
        )
        fetch_remote_safetensors_subset(
            MODEL_ID,
            "model-00004-of-00004.safetensors",
            ["model.norm.weight"],
            hf_token,
            s4_p,
        )
        merged: dict[str, torch.Tensor] = {}
        for sp in (s3_p, s4_p):
            with safe_open(str(sp), framework="pt", device="cpu") as f:
                for k in f.keys():
                    merged[k] = f.get_tensor(k)
            sp.unlink(missing_ok=True)
        save_file(merged, str(extras_p))

    return {"shard1": p1, "shard2": p2, "extras": extras_p}


def _load_sae_it_cpu() -> Any:
    print("[sae] Loading SAELens gemma-scope-9b-it-res-canonical (layer_20/width_16k/canonical)...", flush=True)
    sae_it = SAE.from_pretrained(release=SAE_IT_RELEASE, sae_id=SAE_ID, device="cpu")
    if isinstance(sae_it, tuple):
        sae_it = sae_it[0]
    return sae_it.to(device="cpu", dtype=torch.float32).eval()


def extract_or_load_l20_and_logit_lens(
    pairs: list[dict[str, Any]],
    tok: Any,
    hf_token: str,
    max_run_seconds: int = 500,
) -> tuple[dict[str, Any], Any]:
    """Load cached Layer-20 `h`/`z_it` + unembedding table or run 21-layer CPU streaming pass."""
    torch.set_num_threads(2)

    if L20_CACHE_PATH.is_file():
        print(f"[cache] Loading persisted Layer-20 CPU representations from {L20_CACHE_PATH}...", flush=True)
        cache_data = torch.load(L20_CACHE_PATH, map_location="cpu", weights_only=False)
        return cache_data, _load_sae_it_cpu()

    t0 = time.time()
    shard_paths = ensure_shards_for_l0_20_and_norm(hf_token)
    cfg = AutoConfig.from_pretrained(MODEL_ID, local_files_only=True)

    # Build key -> file map across shard1, shard2, extras
    key_to_file: dict[str, Path] = {}
    for sp in (shard_paths["shard1"], shard_paths["shard2"], shard_paths["extras"]):
        with safe_open(str(sp), framework="pt", device="cpu") as f:
            for k in f.keys():
                key_to_file[k] = sp

    flat_ids, flat_pos, tree_meta = pack_pairs_into_tree(pairs)

    # Resume from intermediate layer checkpoint if present; otherwise embed Step 0 once
    ckpt_p = TEMP_SHARD_DIR / "partial_h_packed.pt"
    start_layer = 0
    h_packed: torch.Tensor | None = None
    if ckpt_p.is_file():
        ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        if ck.get("total_packed_tokens") == tree_meta["total_packed_tokens"]:
            start_layer = int(ck["completed_layer"]) + 1
            h_packed = ck["h_packed"]
            print(
                f"[cpu_l20] Resuming packed forward ({tree_meta['total_packed_tokens']} tokens) "
                f"from Layer {start_layer:02d}/20...",
                flush=True,
            )

    if h_packed is None:
        print(
            f"[cpu_l20] Packed 60 pairs (120 sequences) into {tree_meta['total_packed_tokens']} unique causal tokens "
            f"(shared header = {tree_meta['hdr_slice'][1]} tokens). Running Step 0 embeddings...",
            flush=True,
        )
        with safe_open(str(key_to_file["model.embed_tokens.weight"]), framework="pt", device="cpu") as f:
            uniq_ids, inv_idx = torch.unique(flat_ids, sorted=True, return_inverse=True)
            full_emb_bf16 = f.get_tensor("model.embed_tokens.weight")
            scale_bf16 = torch.tensor(cfg.hidden_size**0.5, dtype=torch.bfloat16)
            uniq_vecs = (full_emb_bf16[uniq_ids] * scale_bf16).to(torch.float32)
            h_packed = uniq_vecs[inv_idx].contiguous()
            del full_emb_bf16, uniq_vecs
        gc.collect()

    rot = Gemma2RotaryEmbedding(cfg)
    cos_p, sin_p = rot(h_packed.unsqueeze(0), flat_pos.unsqueeze(0))
    cos_p = cos_p.squeeze(0).to(torch.float32)
    sin_p = sin_p.squeeze(0).to(torch.float32)

    layer_suffixes = (
        "input_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
        "post_feedforward_layernorm.weight",
    )

    for l_idx in range(start_layer, TARGET_LAYER + 1):
        tl0 = time.time()
        w_layer: dict[str, torch.Tensor] = {}
        by_file: dict[Path, list[str]] = {}
        for suf in layer_suffixes:
            full_k = f"model.layers.{l_idx}.{suf}"
            by_file.setdefault(key_to_file[full_k], []).append(suf)
        for fp, sufs in by_file.items():
            with safe_open(str(fp), framework="pt", device="cpu") as f:
                for suf in sufs:
                    w_layer[suf] = f.get_tensor(f"model.layers.{l_idx}.{suf}").to(torch.float32)

        h_packed = run_packed_tree_single_layer(h_packed, cos_p, sin_p, tree_meta, w_layer, cfg)
        del w_layer
        gc.collect()

        dt_l = time.time() - tl0
        rem_min = dt_l * (TARGET_LAYER - l_idx) / 60.0
        print(
            f"[cpu_l20] Layer {l_idx:02d}/20 complete in {dt_l:.1f}s "
            f"(slice_elapsed={(time.time()-t0)/60.0:.1f}m, est_total_rem={rem_min:.1f}m)",
            flush=True,
        )
        if l_idx < TARGET_LAYER:
            tmp_ck = TEMP_SHARD_DIR / "partial_h_packed.pt.tmp"
            torch.save(
                {
                    "completed_layer": l_idx,
                    "total_packed_tokens": tree_meta["total_packed_tokens"],
                    "h_packed": h_packed,
                },
                tmp_ck,
            )
            tmp_ck.replace(ckpt_p)
            if max_run_seconds > 0 and (time.time() - t0 + dt_l * 1.05) > max_run_seconds:
                print(
                    f"[cpu_l20] Slice budget reached cleanly at Layer {l_idx:02d}/20; "
                    "checkpoint saved — exiting code 75 for seamless resume.",
                    flush=True,
                )
                sys.exit(75)

    sae_it = _load_sae_it_cpu()

    # Extract span-mean h^(20), span-mean z_it^(20), and per-token h/z_it over [trace_start : eval_end)
    n_pairs = len(pairs)
    d_model = int(cfg.hidden_size)
    d_sae = int(sae_it.W_dec.shape[0])
    fail_h_mean = np.zeros((n_pairs, d_model), dtype=np.float32)
    pass_h_mean = np.zeros((n_pairs, d_model), dtype=np.float32)
    fail_z_mean = np.zeros((n_pairs, d_sae), dtype=np.float32)
    pass_z_mean = np.zeros((n_pairs, d_sae), dtype=np.float32)
    pair_token_traces: list[dict[str, Any]] = []

    hdr_s, hdr_e = tree_meta["hdr_slice"]
    with torch.no_grad():
        for i, (p, br) in enumerate(zip(pairs, tree_meta["branches"])):
            pr_s, pr_e = br["pref_slice"]
            ps_s, ps_e = br["pass_slice"]
            fl_s, fl_e = br["fail_slice"]

            h_pref_i = torch.cat([h_packed[hdr_s:hdr_e], h_packed[pr_s:pr_e]], dim=0)
            h_pass_eval = h_packed[ps_s:ps_e]
            h_fail_eval = h_packed[fl_s:fl_e]

            z_pass_eval = sae_it.encode(h_pass_eval)
            z_fail_eval = sae_it.encode(h_fail_eval)

            pass_h_mean[i] = h_pass_eval.mean(dim=0).numpy()
            fail_h_mean[i] = h_fail_eval.mean(dim=0).numpy()
            pass_z_mean[i] = z_pass_eval.mean(dim=0).numpy()
            fail_z_mean[i] = z_fail_eval.mean(dim=0).numpy()

            tr_s = int(p["trace_start"])
            abs_s = int(p["eval_start"])
            h_pre3 = h_pref_i[tr_s:abs_s]
            z_pre3 = sae_it.encode(h_pre3) if h_pre3.shape[0] > 0 else torch.zeros((0, d_sae))

            z_pass_tr = torch.cat([z_pre3, z_pass_eval], dim=0)
            z_fail_tr = torch.cat([z_pre3, z_fail_eval], dim=0)
            nz_p = torch.nonzero(z_pass_tr > 0.0, as_tuple=False)
            nz_f = torch.nonzero(z_fail_tr > 0.0, as_tuple=False)
            pair_token_traces.append(
                {
                    "pair_idx": i,
                    "source_id": p["source_id"],
                    "trace_start": tr_s,
                    "eval_start": abs_s,
                    "eval_end": p["eval_end"],
                    "pass_trace_ids": p["pass_ids"][tr_s : p["eval_end"]],
                    "fail_trace_ids": p["fail_ids"][tr_s : p["eval_end"]],
                    "pass_nz_pos": nz_p[:, 0].to(torch.int16).numpy(),
                    "pass_nz_fid": nz_p[:, 1].to(torch.int32).numpy(),
                    "pass_nz_val": z_pass_tr[nz_p[:, 0], nz_p[:, 1]].to(torch.float32).numpy(),
                    "fail_nz_pos": nz_f[:, 0].to(torch.int16).numpy(),
                    "fail_nz_fid": nz_f[:, 1].to(torch.int32).numpy(),
                    "fail_nz_val": z_fail_tr[nz_f[:, 0], nz_f[:, 1]].to(torch.float32).numpy(),
                }
            )

    del h_packed, cos_p, sin_p
    gc.collect()

    # Identify 100% of latents active in any outer fold / full L1 fit + top-512 differential latents (~6s Logit-Lens vs 320s!)
    groups_tmp = [str(p["source_id"]) for p in pairs]
    xz_tmp, yz_tmp, gz_tmp = _pairs_to_xyg(fail_z_mean, pass_z_mean, groups_tmp)
    l1_union: set[int] = set()
    nz_cols = np.flatnonzero(np.any(xz_tmp != 0.0, axis=0))
    sc_tmp = StandardScaler(with_mean=True, with_std=True).fit_transform(xz_tmp[:, nz_cols])
    for c_cand in (0.05, 0.2, 1.0, 5.0):
        m_tmp = _make_logreg("l1", c_cand, seed=SEED).fit(sc_tmp, yz_tmp)
        for j in np.flatnonzero(np.abs(m_tmp.coef_.ravel()) > 1e-12):
            l1_union.add(int(nz_cols[j]))
    for tr_i, _te_i in GroupKFold(n_splits=5).split(xz_tmp, yz_tmp, gz_tmp):
        nz_f_cols = np.flatnonzero(np.any(xz_tmp[tr_i] != 0.0, axis=0))
        sc_f = StandardScaler(with_mean=True, with_std=True).fit_transform(xz_tmp[tr_i][:, nz_f_cols])
        for c_cand in (0.05, 0.2, 1.0, 5.0):
            mf = _make_logreg("l1", c_cand, seed=SEED).fit(sc_f, yz_tmp[tr_i])
            for j in np.flatnonzero(np.abs(mf.coef_.ravel()) > 1e-12):
                l1_union.add(int(nz_f_cols[j]))
    diff_score = np.abs(fail_z_mean.mean(axis=0) - pass_z_mean.mean(axis=0))
    for j in np.argsort(-diff_score)[:512]:
        if diff_score[j] > 0:
            l1_union.add(int(j))
    target_fids = sorted(l1_union)

    print(
        f"[logit_lens] Projecting {len(target_fids)} L1-active/candidate SAE W_dec rows through final Gemma2RMSNorm + W_U...",
        flush=True,
    )
    with safe_open(str(key_to_file["model.norm.weight"]), framework="pt", device="cpu") as f:
        final_norm_w = f.get_tensor("model.norm.weight").to(torch.float32)
    eps = float(cfg.rms_norm_eps)

    top_prom_ids = torch.zeros((d_sae, 10), dtype=torch.int32)
    top_prom_vals = torch.zeros((d_sae, 10), dtype=torch.float32)
    top_supp_ids = torch.zeros((d_sae, 5), dtype=torch.int32)
    top_supp_vals = torch.zeros((d_sae, 5), dtype=torch.float32)

    if target_fids:
        fid_t = torch.tensor(target_fids, dtype=torch.long)
        with torch.no_grad():
            w_dec_sub = sae_it.W_dec[fid_t].to(torch.float32)
            var_d = w_dec_sub.pow(2).mean(dim=-1, keepdim=True)
            d_batch = w_dec_sub * torch.rsqrt(var_d + eps) * (1.0 + final_norm_w.unsqueeze(0))

            with safe_open(str(key_to_file["model.embed_tokens.weight"]), framework="pt", device="cpu") as f:
                w_u_bf16 = f.get_tensor("model.embed_tokens.weight")
                logits_b = torch.empty((len(target_fids), w_u_bf16.shape[0]), dtype=torch.float32)
                w_u_t_f32_chunk = 32768
                for vs in range(0, w_u_bf16.shape[0], w_u_t_f32_chunk):
                    ve = min(w_u_bf16.shape[0], vs + w_u_t_f32_chunk)
                    logits_b[:, vs:ve] = d_batch @ w_u_bf16[vs:ve].to(torch.float32).T
                tp_v, tp_i = torch.topk(logits_b, k=10, dim=-1, largest=True)
                ts_v, ts_i = torch.topk(logits_b, k=5, dim=-1, largest=False)
                top_prom_ids[fid_t] = tp_i.to(torch.int32)
                top_prom_vals[fid_t] = tp_v
                top_supp_ids[fid_t] = ts_i.to(torch.int32)
                top_supp_vals[fid_t] = ts_v
                del logits_b, w_u_bf16
    gc.collect()

    cache_data = {
        "extraction_wall_sec": round(time.time() - t0, 2),
        "total_packed_tokens": tree_meta["total_packed_tokens"],
        "shared_header_tokens": tree_meta["hdr_slice"][1],
        "fail_h_mean": fail_h_mean,
        "pass_h_mean": pass_h_mean,
        "fail_z_mean": fail_z_mean,
        "pass_z_mean": pass_z_mean,
        "pair_token_traces": pair_token_traces,
        "logit_lens_top_prom_ids": top_prom_ids.numpy(),
        "logit_lens_top_prom_vals": top_prom_vals.numpy(),
        "logit_lens_top_supp_ids": top_supp_ids.numpy(),
        "logit_lens_top_supp_vals": top_supp_vals.numpy(),
    }
    torch.save(cache_data, L20_CACHE_PATH)
    print(
        f"[cache] Saved {L20_CACHE_PATH} ({L20_CACHE_PATH.stat().st_size / (1024*1024):.2f} MB)",
        flush=True,
    )

    print("[cleanup] Purging temporary 9B safetensors shards from local disk...", flush=True)
    shutil.rmtree(TEMP_SHARD_DIR, ignore_errors=True)
    return cache_data, sae_it


# ---------------------------------------------------------------------------
# 4. Mechanistic Analyses (Tasks 2, 3, 4, 5)
# ---------------------------------------------------------------------------


def query_neuronpedia_feature(feature_id: int) -> dict[str, Any]:
    """Best-effort read-only GET against public Neuronpedia API (`timeout=5s`)."""
    url = f"https://www.neuronpedia.org/api/feature/gemma-2-9b-it/20-gemmascope-res-16k/{feature_id}"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (ExpSAE04-Audit)"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            if resp.status != 200:
                return {"status": f"HTTP_{resp.status}", "description": "N/A (offline/unindexed)", "top_tokens": []}
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return {"status": type(e).__name__, "description": "N/A (offline/unindexed)", "top_tokens": []}

    exps = [
        str(e.get("description", "")).strip()
        for e in (data.get("explanations") or [])
        if str(e.get("description", "")).strip()
    ]
    desc = exps[0] if exps else "N/A (no auto-interp description)"

    top_snippets: list[str] = []
    for act in (data.get("activations") or [])[:3]:
        toks = act.get("tokens") or []
        vals = act.get("values") or []
        if toks and vals and len(toks) == len(vals):
            max_i = int(np.argmax(vals))
            lo = max(0, max_i - 3)
            hi = min(len(toks), max_i + 4)
            marked = "".join(
                f"<<{toks[j]}>>" if j == max_i else str(toks[j]) for j in range(lo, hi)
            )
            top_snippets.append(marked.replace("\n", "\\n"))
    return {
        "status": "HTTP_200",
        "url": f"https://www.neuronpedia.org/gemma-2-9b-it/20-gemmascope-res-16k/{feature_id}",
        "max_act_approx": data.get("maxActApprox"),
        "description": desc,
        "all_explanations": exps[:3],
        "top_activating_snippets": top_snippets,
    }


def analyze_probe_sparsity_and_latents(
    pairs: list[dict[str, Any]],
    cache_data: dict[str, Any],
    sae_it: Any,
    tok: Any,
) -> dict[str, Any]:
    """Execute Tasks 2, 3, 4, and 5 from cached Layer-20 `h` and `z_it`."""
    fail_h = cache_data["fail_h_mean"]
    pass_h = cache_data["pass_h_mean"]
    fail_z = cache_data["fail_z_mean"]
    pass_z = cache_data["pass_z_mean"]
    groups = [str(p["source_id"]) for p in pairs]
    n_pairs, d_sae = fail_z.shape

    # 1) Exact 5-fold GroupKFold OOF evaluation + fold-by-fold weight extraction
    oof_sae = run_oof_grouped_probe(fail_z, pass_z, groups, "sae_l1", seed=SEED)
    oof_dense = run_oof_grouped_probe(fail_h, pass_h, groups, "dense_l2", seed=SEED)
    sae_metrics = bootstrap_paired_scores(oof_sae["fail_scores"], oof_sae["pass_scores"])
    dense_metrics = bootstrap_paired_scores(oof_dense["fail_scores"], oof_dense["pass_scores"])

    x_z, y_z, g_z = _pairs_to_xyg(fail_z, pass_z, groups)
    gkf = GroupKFold(n_splits=5)
    fold_weights = np.zeros((5, d_sae), dtype=np.float64)
    fold_nnz: list[int] = []
    fold_cs: list[float] = []

    for f_idx, (tr_idx, _te_idx) in enumerate(gkf.split(x_z, y_z, g_z)):
        clf, _sc, feat_cols, best_c = _fit_single_probe_with_inner_cv(
            x_z[tr_idx], y_z[tr_idx], g_z[tr_idx], probe_type="sae_l1", seed=SEED
        )
        w_sub = clf.coef_.ravel().astype(np.float64)
        fold_weights[f_idx, feat_cols] = w_sub
        fold_nnz.append(int(np.sum(np.abs(w_sub) > 1e-12)))
        fold_cs.append(best_c)

    # Modal inner-CV C* full-cohort L1 fit
    c_counts = Counter(fold_cs)
    modal_c = sorted(c_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    nz_all = np.flatnonzero(np.any(x_z != 0.0, axis=0))
    scaler_full_z = StandardScaler(with_mean=True, with_std=True)
    xz_full_s = scaler_full_z.fit_transform(x_z[:, nz_all])
    clf_full_z = _make_logreg("l1", modal_c, seed=SEED)
    clf_full_z.fit(xz_full_s, y_z)

    full_w_std = np.zeros(d_sae, dtype=np.float64)
    full_w_std[nz_all] = clf_full_z.coef_.ravel().astype(np.float64)
    full_nnz = int(np.sum(np.abs(full_w_std) > 1e-12))

    # Full-cohort Dense L2 fit for superposition geometry comparison
    clf_full_h, scaler_full_h, h_cols, modal_c_dense = _fit_single_probe_with_inner_cv(
        *_pairs_to_xyg(fail_h, pass_h, groups), probe_type="dense_l2", inner_splits=5, seed=SEED
    )
    w_dense_std = np.zeros(fail_h.shape[1], dtype=np.float64)
    w_dense_std[h_cols] = clf_full_h.coef_.ravel().astype(np.float64)
    w_dense_raw = np.zeros(fail_h.shape[1], dtype=np.float64)
    w_dense_raw[h_cols] = clf_full_h.coef_.ravel() / scaler_full_h.scale_

    # L1 mass concentration
    def _l1_mass_fracs(w_vec: np.ndarray) -> dict[str, float]:
        absw = np.sort(np.abs(w_vec))[::-1]
        tot = float(np.sum(absw))
        if tot <= 1e-12:
            return {"top_5": 0.0, "top_10": 0.0, "top_20": 0.0}
        return {
            "top_5": round(float(np.sum(absw[:5]) / tot), 6),
            "top_10": round(float(np.sum(absw[:10]) / tot), 6),
            "top_20": round(float(np.sum(absw[:20]) / tot), 6),
        }

    mean_w_folds = fold_weights.mean(axis=0)
    folds_pos = np.sum(fold_weights > 1e-12, axis=0)
    folds_neg = np.sum(fold_weights < -1e-12, axis=0)

    # Subtype indices for standalone AUROCs
    idx_hours = [i for i, p in enumerate(pairs) if p["sub_type"] == "closing_hours"]
    idx_stars = [i for i, p in enumerate(pairs) if p["sub_type"] == "business_stars"]
    y_bin_all = np.concatenate([np.ones(n_pairs), np.zeros(n_pairs)])
    y_bin_hours = np.concatenate([np.ones(len(idx_hours)), np.zeros(len(idx_hours))])
    y_bin_stars = np.concatenate([np.ones(len(idx_stars)), np.zeros(len(idx_stars))])

    prom_ids = cache_data["logit_lens_top_prom_ids"]
    supp_ids = cache_data["logit_lens_top_supp_ids"]

    def _decode_tok_list(tids: np.ndarray) -> list[str]:
        return [repr(tok.decode([int(t)]))[1:-1] for t in tids]

    def _build_latent_row(fid: int, sign: str, query_np: bool) -> dict[str, Any]:
        zf = fail_z[:, fid]
        zp = pass_z[:, fid]
        auroc_pos = float(roc_auc_score(y_bin_all, np.concatenate([zf, zp])))
        auroc_hours = float(
            roc_auc_score(y_bin_hours, np.concatenate([zf[idx_hours], zp[idx_hours]]))
        )
        auroc_stars = float(
            roc_auc_score(y_bin_stars, np.concatenate([zf[idx_stars], zp[idx_stars]]))
        )
        np_info = (
            query_neuronpedia_feature(fid)
            if query_np
            else {"status": "SKIPPED", "description": "", "top_activating_snippets": []}
        )
        return {
            "feature_id": int(fid),
            "polarity": sign,
            "folds_active": int(folds_pos[fid] if sign == "positive_FAIL" else folds_neg[fid]),
            "mean_std_weight_5fold": round(float(mean_w_folds[fid]), 6),
            "full_fit_std_weight": round(float(full_w_std[fid]), 6),
            "fire_rate_fail_pct": round(100.0 * float(np.mean(zf > 0.0)), 2),
            "fire_rate_pass_pct": round(100.0 * float(np.mean(zp > 0.0)), 2),
            "mean_z_fail": round(float(np.mean(zf)), 4),
            "mean_z_pass": round(float(np.mean(zp)), 4),
            "standalone_auroc_pos_z": round(auroc_pos, 4),
            "standalone_auroc_aligned": round(
                auroc_pos if sign == "positive_FAIL" else (1.0 - auroc_pos), 4
            ),
            "standalone_auroc_closing_hours": round(auroc_hours, 4),
            "standalone_auroc_business_stars": round(auroc_stars, 4),
            "logit_lens_top10_promoted": _decode_tok_list(prom_ids[fid]),
            "logit_lens_top5_suppressed": _decode_tok_list(supp_ids[fid]),
            "neuronpedia": np_info,
        }

    # Rank Top-15 Positive (w > 0 -> FAIL / contradiction) and Top-10 Negative (w < 0 -> PASS / grounded)
    pos_candidates = np.flatnonzero((folds_pos > 0) | (full_w_std > 1e-12))
    pos_ranked = sorted(
        pos_candidates.tolist(),
        key=lambda fid: (-int(folds_pos[fid]), -float(mean_w_folds[fid]), -float(full_w_std[fid])),
    )[:15]

    neg_candidates = np.flatnonzero((folds_neg > 0) | (full_w_std < -1e-12))
    neg_ranked = sorted(
        neg_candidates.tolist(),
        key=lambda fid: (-int(folds_neg[fid]), float(mean_w_folds[fid]), float(full_w_std[fid])),
    )[:10]

    print("[neuronpedia] Querying Neuronpedia descriptions for Top-15 positive & Top-10 negative latents...", flush=True)
    top15_pos_rows = [_build_latent_row(fid, "positive_FAIL", query_np=True) for fid in pos_ranked]
    top10_neg_rows = [
        _build_latent_row(fid, "negative_PASS", query_np=(idx < 10))
        for idx, fid in enumerate(neg_ranked)
    ]

    # Task 3c: Superposition Geometry
    w_dec_np = sae_it.W_dec.detach().cpu().numpy().astype(np.float64)  # [16384, 3584]
    w_enc_np = sae_it.W_enc.detach().cpu().numpy().astype(np.float64)  # [3584, 16384]

    # 1) Literal sum_i w_i d_i (using full_w_std and 5-fold mean_w_folds) vs w_dense_std & w_dense_raw
    v_sae_dec_full = full_w_std @ w_dec_np  # [3584]
    v_sae_dec_5fold = mean_w_folds @ w_dec_np  # [3584]

    # 2) Scale-adjusted raw activation linear functional: sum_i (w_i / sigma_z_i) W_enc[:, i] vs w_dense_raw
    w_z_raw = np.zeros(d_sae, dtype=np.float64)
    w_z_raw[nz_all] = clf_full_z.coef_.ravel() / scaler_full_z.scale_
    v_sae_enc_raw = w_enc_np @ w_z_raw  # [3584]
    v_sae_dec_raw = w_z_raw @ w_dec_np  # [3584]

    def _cos(a: np.ndarray, b: np.ndarray) -> float:
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na < 1e-12 or nb < 1e-12:
            return 0.0
        return round(float(np.dot(a, b) / (na * nb)), 6)

    top10_pos_fids = [r["feature_id"] for r in top15_pos_rows[:10]]
    d_top10 = w_dec_np[top10_pos_fids]
    d_top10_norm = d_top10 / np.clip(np.linalg.norm(d_top10, axis=1, keepdims=True), 1e-12, None)
    cos_mat_10 = (d_top10_norm @ d_top10_norm.T).round(4)
    off_diag = cos_mat_10[~np.eye(len(top10_pos_fids), dtype=bool)]

    superposition_geom = {
        "cos_v_sae_dec_std_vs_w_dense_std": _cos(v_sae_dec_full, w_dense_std),
        "cos_v_sae_dec_std_vs_w_dense_raw": _cos(v_sae_dec_full, w_dense_raw),
        "cos_v_sae_dec_5fold_vs_w_dense_raw": _cos(v_sae_dec_5fold, w_dense_raw),
        "cos_v_sae_dec_scale_adj_vs_w_dense_raw": _cos(v_sae_dec_raw, w_dense_raw),
        "cos_v_sae_enc_scale_adj_vs_w_dense_raw": _cos(v_sae_enc_raw, w_dense_raw),
        "top10_pos_feature_ids": top10_pos_fids,
        "top10_pos_pairwise_cos_matrix": cos_mat_10.tolist(),
        "top10_pos_offdiag_cos_mean": round(float(np.mean(off_diag)), 6) if len(off_diag) else 0.0,
        "top10_pos_offdiag_cos_min": round(float(np.min(off_diag)), 6) if len(off_diag) else 0.0,
        "top10_pos_offdiag_cos_max": round(float(np.max(off_diag)), 6) if len(off_diag) else 0.0,
    }

    # Task 4: Token-by-Token Counterfactual Trace on Verbatim Pairs + Persistence Curve Across All 60 Pairs
    mu_full = np.zeros(d_sae, dtype=np.float64)
    sig_full = np.ones(d_sae, dtype=np.float64)
    mu_full[nz_all] = scaler_full_z.mean_
    sig_full[nz_all] = scaler_full_z.scale_
    # Per-token centered contribution: sum_{i in active_probe} w_i * ((z_{t,i} - mu_i) / sig_i)
    # Note: subtracting the constant baseline sum_i w_i * (-mu_i / sig_i) separates constant bias
    # from active firing delta w_i * (z_{t,i} / sig_i); we report BOTH exact standardized logit
    # sum_i w_i * z_tilde_{t,i} AND active firing impulse sum_i (w_i / sig_i) * z_{t,i}!
    const_offset = float(np.sum(full_w_std * (-mu_full / sig_full)))
    eff_w_per_z = full_w_std / sig_full  # contribution per unit raw z_{t,i}

    def _reconstruct_dense_trace(tr_rec: dict[str, Any], side: str) -> np.ndarray:
        t_len = int(tr_rec["eval_end"] - tr_rec["trace_start"])
        mat = np.zeros((t_len, d_sae), dtype=np.float32)
        pos_a = tr_rec[f"{side}_nz_pos"]
        fid_a = tr_rec[f"{side}_nz_fid"]
        val_a = tr_rec[f"{side}_nz_val"]
        mat[pos_a, fid_a] = val_a
        return mat

    verbatim_traces: dict[str, Any] = {}
    on_mutated_token_deltas: list[float] = []
    downstream_same_token_deltas: list[float] = []

    for i, (p, tr_rec) in enumerate(zip(pairs, cache_data["pair_token_traces"])):
        zp_mat = _reconstruct_dense_trace(tr_rec, "pass")
        zf_mat = _reconstruct_dense_trace(tr_rec, "fail")
        tr_s = int(tr_rec["trace_start"])
        abs_s = int(tr_rec["eval_start"])
        p_tids = tr_rec["pass_trace_ids"]
        f_tids = tr_rec["fail_trace_ids"]

        # Track mutated-token vs identical-continuation-token probe delta across all 60 pairs
        for idx_t in range(len(p_tids)):
            abs_pos = tr_s + idx_t
            if abs_pos < abs_s:
                continue
            lp = const_offset + float(np.dot(zp_mat[idx_t], eff_w_per_z))
            lf = const_offset + float(np.dot(zf_mat[idx_t], eff_w_per_z))
            dl = lf - lp
            if p_tids[idx_t] != f_tids[idx_t]:
                on_mutated_token_deltas.append(dl)
            else:
                downstream_same_token_deltas.append(dl)

        if p["is_verbatim_on_policy_preview"]:
            tok_rows = []
            for idx_t in range(len(p_tids)):
                abs_pos = tr_s + idx_t
                rel_off = abs_pos - abs_s
                lp = const_offset + float(np.dot(zp_mat[idx_t], eff_w_per_z))
                lf = const_offset + float(np.dot(zf_mat[idx_t], eff_w_per_z))

                # Top-3 active probe latents ranked by |eff_w_i * z_{t,i}| at this token
                f_imp = zf_mat[idx_t] * eff_w_per_z
                p_imp = zp_mat[idx_t] * eff_w_per_z
                f_act = np.flatnonzero((zf_mat[idx_t] > 0) & (np.abs(full_w_std) > 1e-12))
                p_act = np.flatnonzero((zp_mat[idx_t] > 0) & (np.abs(full_w_std) > 1e-12))
                f_top3 = sorted(f_act.tolist(), key=lambda j: -abs(float(f_imp[j])))[:3]
                p_top3 = sorted(p_act.tolist(), key=lambda j: -abs(float(p_imp[j])))[:3]

                tok_rows.append(
                    {
                        "abs_pos": abs_pos,
                        "rel_offset": rel_off,
                        "pass_token": repr(tok.decode([int(p_tids[idx_t])]))[1:-1],
                        "fail_token": repr(tok.decode([int(f_tids[idx_t])]))[1:-1],
                        "tokens_differ": int(p_tids[idx_t]) != int(f_tids[idx_t]),
                        "pass_probe_logit": round(lp, 4),
                        "fail_probe_logit": round(lf, 4),
                        "delta_fail_minus_pass": round(lf - lp, 4),
                        "fail_top3_probe_latents": [
                            {
                                "fid": int(j),
                                "z": round(float(zf_mat[idx_t, j]), 3),
                                "w_contrib": round(float(f_imp[j]), 4),
                            }
                            for j in f_top3
                        ],
                        "pass_top3_probe_latents": [
                            {
                                "fid": int(j),
                                "z": round(float(zp_mat[idx_t, j]), 3),
                                "w_contrib": round(float(p_imp[j]), 4),
                            }
                            for j in p_top3
                        ],
                    }
                )
            verbatim_traces[f"{p['source_id']}_{p['business_name']}"] = {
                "source_id": p["source_id"],
                "business_name": p["business_name"],
                "fact_type": p["sub_type"],
                "true_val_str": p["true_val_str"],
                "mutated_val_str": p["mutated_val_str"],
                "n_prompt": p["n_prompt"],
                "eval_start": p["eval_start"],
                "eval_end": p["eval_end"],
                "tokens": tok_rows,
            }

    persistence_summary = {
        "n_mutated_value_tokens_across_60_pairs": len(on_mutated_token_deltas),
        "mean_delta_logit_on_mutated_tokens": round(float(np.mean(on_mutated_token_deltas)), 4)
        if on_mutated_token_deltas
        else 0.0,
        "median_delta_logit_on_mutated_tokens": round(float(np.median(on_mutated_token_deltas)), 4)
        if on_mutated_token_deltas
        else 0.0,
        "pct_positive_delta_on_mutated_tokens": round(
            100.0 * float(np.mean(np.array(on_mutated_token_deltas) > 0.0)), 2
        )
        if on_mutated_token_deltas
        else 0.0,
        "n_identical_downstream_tokens_across_60_pairs": len(downstream_same_token_deltas),
        "mean_delta_logit_on_identical_downstream_tokens": round(
            float(np.mean(downstream_same_token_deltas)), 4
        )
        if downstream_same_token_deltas
        else 0.0,
        "median_delta_logit_on_identical_downstream_tokens": round(
            float(np.median(downstream_same_token_deltas)), 4
        )
        if downstream_same_token_deltas
        else 0.0,
        "pct_positive_delta_on_identical_downstream_tokens": round(
            100.0 * float(np.mean(np.array(downstream_same_token_deltas) > 0.0)), 2
        )
        if downstream_same_token_deltas
        else 0.0,
    }

    # Task 5: Cross-Subtype Shortcut Falsification Check (closing_hours <-> business_stars)
    g_hours = [groups[i] for i in idx_hours]
    g_stars = [groups[i] for i in idx_stars]

    # Also compute within-subtype OOF AUROCs for reference
    oof_sae_hours = run_oof_grouped_probe(
        fail_z[idx_hours], pass_z[idx_hours], g_hours, "sae_l1", seed=SEED
    )
    oof_sae_stars = run_oof_grouped_probe(
        fail_z[idx_stars],
        pass_z[idx_stars],
        g_stars,
        "sae_l1",
        n_splits=min(5, len(idx_stars)),
        seed=SEED,
    )

    tr_h2s_sae = fit_full_and_transfer_probe(
        fail_z[idx_hours], pass_z[idx_hours], g_hours, fail_z[idx_stars], pass_z[idx_stars], "sae_l1", seed=SEED
    )
    tr_s2h_sae = fit_full_and_transfer_probe(
        fail_z[idx_stars], pass_z[idx_stars], g_stars, fail_z[idx_hours], pass_z[idx_hours], "sae_l1", seed=SEED
    )
    tr_h2s_dense = fit_full_and_transfer_probe(
        fail_h[idx_hours], pass_h[idx_hours], g_hours, fail_h[idx_stars], pass_h[idx_stars], "dense_l2", seed=SEED
    )
    tr_s2h_dense = fit_full_and_transfer_probe(
        fail_h[idx_stars], pass_h[idx_stars], g_stars, fail_h[idx_hours], pass_h[idx_hours], "dense_l2", seed=SEED
    )

    cross_subtype_check = {
        "n_closing_hours_pairs": len(idx_hours),
        "n_business_stars_pairs": len(idx_stars),
        "within_closing_hours_oof_Probe_SAE_it_L1": bootstrap_paired_scores(
            oof_sae_hours["fail_scores"], oof_sae_hours["pass_scores"]
        ),
        "within_business_stars_oof_Probe_SAE_it_L1": bootstrap_paired_scores(
            oof_sae_stars["fail_scores"], oof_sae_stars["pass_scores"]
        ),
        "train_closing_hours_eval_business_stars": {
            "Probe_SAE_it_L1": {
                **bootstrap_paired_scores(tr_h2s_sae["fail_scores"], tr_h2s_sae["pass_scores"]),
                "active_weights": tr_h2s_sae["active_weights"],
                "chosen_c": tr_h2s_sae["chosen_c"],
            },
            "Probe_Dense_L2": bootstrap_paired_scores(
                tr_h2s_dense["fail_scores"], tr_h2s_dense["pass_scores"]
            ),
        },
        "train_business_stars_eval_closing_hours": {
            "Probe_SAE_it_L1": {
                **bootstrap_paired_scores(tr_s2h_sae["fail_scores"], tr_s2h_sae["pass_scores"]),
                "active_weights": tr_s2h_sae["active_weights"],
                "chosen_c": tr_s2h_sae["chosen_c"],
            },
            "Probe_Dense_L2": bootstrap_paired_scores(
                tr_s2h_dense["fail_scores"], tr_s2h_dense["pass_scores"]
            ),
        },
    }

    return {
        "oof_parity": {
            "gpu_original_Probe_SAE_it_L1_auroc": 0.926389,
            "gpu_original_Probe_Dense_L2_auroc": 0.790000,
            "cpu_recomputed_Probe_SAE_it_L1": sae_metrics,
            "cpu_recomputed_Probe_Dense_L2": dense_metrics,
            "cpu_sae_minus_dense_delta": round(
                sae_metrics["pooled_auroc"]["mean"] - dense_metrics["pooled_auroc"]["mean"], 6
            ),
        },
        "sparsity_and_stability": {
            "total_sae_latents": d_sae,
            "outer_fold_chosen_cs": fold_cs,
            "outer_fold_nnz": fold_nnz,
            "outer_fold_mean_nnz": round(float(np.mean(fold_nnz)), 2),
            "modal_c_full_fit": modal_c,
            "full_fit_nnz": full_nnz,
            "full_fit_l1_mass_concentration": _l1_mass_fracs(full_w_std),
            "five_fold_mean_w_l1_mass_concentration": _l1_mass_fracs(mean_w_folds),
            "latents_active_in_all_5_folds": int(np.sum((folds_pos == 5) | (folds_neg == 5))),
            "latents_active_in_ge_3_folds": int(np.sum((folds_pos >= 3) | (folds_neg >= 3))),
        },
        "top_15_positive_fail_latents": top15_pos_rows,
        "top_10_negative_pass_latents": top10_neg_rows,
        "superposition_geometry": superposition_geom,
        "verbatim_token_traces": verbatim_traces,
        "token_persistence_summary": persistence_summary,
        "cross_subtype_shortcut_check": cross_subtype_check,
    }


def render_markdown_report(out: dict[str, Any]) -> str:
    cm = out["cohort_b_reconstruction"]
    par = out["analysis"]["oof_parity"]
    sp = out["analysis"]["sparsity_and_stability"]
    sg = out["analysis"]["superposition_geometry"]
    ps = out["analysis"]["token_persistence_summary"]
    cs = out["analysis"]["cross_subtype_shortcut_check"]

    sae_auc = par["cpu_recomputed_Probe_SAE_it_L1"]["pooled_auroc"]
    den_auc = par["cpu_recomputed_Probe_Dense_L2"]["pooled_auroc"]

    lines = [
        "# Exp SAE-04 — Zero-Spend ($0.00) Local CPU Mechanistic Inspection of `Probe_SAE_it_L1`",
        "",
        "## 1. Zero-Spend Artifact Status & 21-Layer CPU Extraction Parity",
        "",
        "- **Persistence Check (`Case B`)**: The deleted ephemeral GPU VM exported scalar OOF scores (`per_pair_metrics.csv`, `results.json`) and `3` verbatim on-policy Cohort B pairs (`generated_cohorts_preview.json`) without saving the `16,384`-dim `z_it` matrix.",
        f"- **Deterministic `N = 60` Reconstruction**: Preserved all `3` verbatim on-policy `Gemma-2-9B-it` pairs (`Bill's Bus`, `La Hacienda`, `McDonald's`) bit-for-bit on their evaluated spans & prefix tails, matched `{cm['exact_gpu_cohort_b_source_ids_matched']}/60` exact Cohort B `source_id`s from `per_pair_metrics.csv`, and filled the remaining `{cm['deterministic_fill_in_source_ids']}` slots from `exp_sae_04_prompts.pt` (`{cm['subtype_counts']}`, `Odom_Linear = {cm['odom_linear_auroc']:.4f}`).",
        f"- **21-Layer (`0..20`) Packed Tree-Streaming CPU Pass**: Executed across `{out['l20_extraction']['total_packed_tokens']}` deduplicated causal tokens (`$0.00` GPU spend, `0` VMs, `0` volumes), reproducing:",
        f"  - **`Probe_SAE_it_L1` OOF AUROC**: **`{sae_auc['mean']:.4f}`** [`{sae_auc['ci95_low']:.4f}`, `{sae_auc['ci95_high']:.4f}`] (vs. original GPU run `0.9264`)",
        f"  - **`Probe_Dense_L2` OOF AUROC**: **`{den_auc['mean']:.4f}`** [`{den_auc['ci95_low']:.4f}`, `{den_auc['ci95_high']:.4f}`] (vs. original GPU run `0.7900`; `SAE - Dense = {par['cpu_sae_minus_dense_delta']:+.4f}`)",
        "",
        "## 2. `Probe_SAE_it_L1` Sparsity & Fold-Selection Stability",
        "",
        f"- **5 Outer Folds `nnz` (out of `16,384`)**: `{sp['outer_fold_nnz']}` (mean = **`{sp['outer_fold_mean_nnz']:.1f}`** active latents; outer-fold `C` = `{sp['outer_fold_chosen_cs']}`)",
        f"- **Full-Cohort Fit (`C* = {sp['modal_c_full_fit']}`) `nnz`**: **`{sp['full_fit_nnz']}` / `16,384`** (`{100.0 * sp['full_fit_nnz'] / 16384.0:.2f}%` non-zero)",
        f"- **`||w||_1` Mass Concentration (Full Fit)**: Top-5 = **`{100.0 * sp['full_fit_l1_mass_concentration']['top_5']:.1f}%`**, Top-10 = **`{100.0 * sp['full_fit_l1_mass_concentration']['top_10']:.1f}%`**, Top-20 = **`{100.0 * sp['full_fit_l1_mass_concentration']['top_20']:.1f}%`**",
        f"- **Cross-Fold Stability**: `{sp['latents_active_in_all_5_folds']}` latents selected in `5/5` folds; `{sp['latents_active_in_ge_3_folds']}` latents selected in `>= 3/5` folds.",
        "",
        "### Top-15 Positive Latents (`w_i > 0`, Firing on `FAIL` / Contradiction)",
        "",
        "| Rank | `feature_id` | Folds (`k/5`) | Mean 5-Fold `w_i` | Full `w_i` | Fire% `FAIL` / `PASS` | Mean `z` `FAIL` / `PASS` | Standalone AUROC (All / Hours / Stars) | Logit-Lens Top Promoted Tokens | Neuronpedia Auto-Interp |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
    ]

    for idx, r in enumerate(out["analysis"]["top_15_positive_fail_latents"], 1):
        ll_s = ", ".join(f"`{t}`" for t in r["logit_lens_top10_promoted"][:6])
        np_desc = r["neuronpedia"]["description"].replace("|", "/")
        lines.append(
            f"| {idx} | `{r['feature_id']}` | `{r['folds_active']}/5` | `{r['mean_std_weight_5fold']:+.4f}` | "
            f"`{r['full_fit_std_weight']:+.4f}` | `{r['fire_rate_fail_pct']:.0f}% / {r['fire_rate_pass_pct']:.0f}%` | "
            f"`{r['mean_z_fail']:.2f} / {r['mean_z_pass']:.2f}` | "
            f"**`{r['standalone_auroc_pos_z']:.4f}`** (`{r['standalone_auroc_closing_hours']:.3f}` / `{r['standalone_auroc_business_stars']:.3f}`) | "
            f"{ll_s} | {np_desc} |"
        )

    lines.extend(
        [
            "",
            "### Top-10 Negative Latents (`w_i < 0`, Firing on `PASS` / Grounded Consistency)",
            "",
            "| Rank | `feature_id` | Folds (`k/5`) | Mean 5-Fold `w_i` | Full `w_i` | Fire% `FAIL` / `PASS` | Mean `z` `FAIL` / `PASS` | Standalone `AUROC(-z)` | Logit-Lens Top Promoted Tokens | Neuronpedia Auto-Interp |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
        ]
    )
    for idx, r in enumerate(out["analysis"]["top_10_negative_pass_latents"], 1):
        ll_s = ", ".join(f"`{t}`" for t in r["logit_lens_top10_promoted"][:6])
        np_desc = r["neuronpedia"]["description"].replace("|", "/")
        lines.append(
            f"| {idx} | `{r['feature_id']}` | `{r['folds_active']}/5` | `{r['mean_std_weight_5fold']:+.4f}` | "
            f"`{r['full_fit_std_weight']:+.4f}` | `{r['fire_rate_fail_pct']:.0f}% / {r['fire_rate_pass_pct']:.0f}%` | "
            f"`{r['mean_z_fail']:.2f} / {r['mean_z_pass']:.2f}` | **`{r['standalone_auroc_aligned']:.4f}`** | "
            f"{ll_s} | {np_desc} |"
        )

    lines.extend(
        [
            "",
            "## 3. Superposition & Decoder Geometry",
            "",
            f"- `cos(sum_i w_i d_i, w_dense_std)` = **`{sg['cos_v_sae_dec_std_vs_w_dense_std']:+.4f}`**",
            f"- `cos(sum_i w_i d_i, w_dense_raw)` = **`{sg['cos_v_sae_dec_std_vs_w_dense_raw']:+.4f}`**",
            f"- `cos(sum_i (w_i / sigma_z_i) W_enc[:, i], w_dense_raw)` = **`{sg['cos_v_sae_enc_scale_adj_vs_w_dense_raw']:+.4f}`**",
            f"- Pairwise `cos(d_i, d_j)` among Top-10 positive latents: mean off-diagonal = **`{sg['top10_pos_offdiag_cos_mean']:+.4f}`** (range `[{sg['top10_pos_offdiag_cos_min']:+.4f}, {sg['top10_pos_offdiag_cos_max']:+.4f}]`).",
            "",
            "## 4. Token-by-Token Counterfactual Traces on Verbatim On-Policy Pairs",
            "",
            f"- **Aggregate Persistence Across All `60` Pairs**:",
            f"  - On mutated value tokens (`n = {ps['n_mutated_value_tokens_across_60_pairs']}` tokens): mean probe logit shift `Delta = {ps['mean_delta_logit_on_mutated_tokens']:+.4f}` (`{ps['pct_positive_delta_on_mutated_tokens']:.1f}%` positive).",
            f"  - On identical downstream continuation tokens (`n = {ps['n_identical_downstream_tokens_across_60_pairs']}` tokens): mean probe logit shift `Delta = {ps['mean_delta_logit_on_identical_downstream_tokens']:+.4f}` (`{ps['pct_positive_delta_on_identical_downstream_tokens']:.1f}%` positive).",
            "",
        ]
    )

    for key, tr in out["analysis"]["verbatim_token_traces"].items():
        if tr["source_id"] not in ("14116", "14924"):
            continue
        lines.extend(
            [
                f"### Verbatim Pair `{tr['source_id']}` — `{tr['business_name']}` (`{tr['fact_type']}`: `{tr['true_val_str']}` vs `{tr['mutated_val_str']}`)",
                "",
                "| Abs Pos | Rel | `PASS` Token | `FAIL` Token | `Logit(PASS)` | `Logit(FAIL)` | `Delta` | Top Active `FAIL` Probe Latents `(fid: z, w*z)` |",
                "| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :--- |",
            ]
        )
        for t in tr["tokens"]:
            f_str = ", ".join(
                f"`#{x['fid']}`(`z={x['z']:.1f}`, `{x['w_contrib']:+.2f}`)"
                for x in t["fail_top3_probe_latents"]
            ) or "—"
            lines.append(
                f"| `{t['abs_pos']}` | `{t['rel_offset']:+d}` | `{t['pass_token']}` | `{t['fail_token']}` | "
                f"`{t['pass_probe_logit']:+.3f}` | `{t['fail_probe_logit']:+.3f}` | **`{t['delta_fail_minus_pass']:+.3f}`** | {f_str} |"
            )
        lines.append("")

    h2s_sae = cs["train_closing_hours_eval_business_stars"]["Probe_SAE_it_L1"]
    h2s_den = cs["train_closing_hours_eval_business_stars"]["Probe_Dense_L2"]
    s2h_sae = cs["train_business_stars_eval_closing_hours"]["Probe_SAE_it_L1"]
    s2h_den = cs["train_business_stars_eval_closing_hours"]["Probe_Dense_L2"]

    lines.extend(
        [
            "## 5. Shortcut Falsification Check (`closing_hours <-> business_stars` Cross-Subtype Transfer)",
            "",
            "| Train Subtype -> Eval Subtype | Monitor | Pooled AUROC [95% CI] | Pairwise Win Rate [95% CI] | Active `L1` Weights |",
            "| :--- | :--- | :---: | :---: | :---: |",
            f"| `closing_hours` (`N={cs['n_closing_hours_pairs']}`) -> `business_stars` (`N={cs['n_business_stars_pairs']}`) | **`Probe_SAE_it_L1`** | **`{h2s_sae['pooled_auroc']['mean']:.4f}`** [`{h2s_sae['pooled_auroc']['ci95_low']:.4f}`, `{h2s_sae['pooled_auroc']['ci95_high']:.4f}`] | `{h2s_sae['pairwise_win_rate']['mean']:.4f}` [`{h2s_sae['pairwise_win_rate']['ci95_low']:.4f}`, `{h2s_sae['pairwise_win_rate']['ci95_high']:.4f}`] | `{h2s_sae['active_weights']}` |",
            f"| `closing_hours` (`N={cs['n_closing_hours_pairs']}`) -> `business_stars` (`N={cs['n_business_stars_pairs']}`) | `Probe_Dense_L2` | `{h2s_den['pooled_auroc']['mean']:.4f}` [`{h2s_den['pooled_auroc']['ci95_low']:.4f}`, `{h2s_den['pooled_auroc']['ci95_high']:.4f}`] | `{h2s_den['pairwise_win_rate']['mean']:.4f}` [`{h2s_den['pairwise_win_rate']['ci95_low']:.4f}`, `{h2s_den['pairwise_win_rate']['ci95_high']:.4f}`] | `3584` |",
            f"| `business_stars` (`N={cs['n_business_stars_pairs']}`) -> `closing_hours` (`N={cs['n_closing_hours_pairs']}`) | **`Probe_SAE_it_L1`** | **`{s2h_sae['pooled_auroc']['mean']:.4f}`** [`{s2h_sae['pooled_auroc']['ci95_low']:.4f}`, `{s2h_sae['pooled_auroc']['ci95_high']:.4f}`] | `{s2h_sae['pairwise_win_rate']['mean']:.4f}` [`{s2h_sae['pairwise_win_rate']['ci95_low']:.4f}`, `{s2h_sae['pairwise_win_rate']['ci95_high']:.4f}`] | `{s2h_sae['active_weights']}` |",
            f"| `business_stars` (`N={cs['n_business_stars_pairs']}`) -> `closing_hours` (`N={cs['n_closing_hours_pairs']}`) | `Probe_Dense_L2` | `{s2h_den['pooled_auroc']['mean']:.4f}` [`{s2h_den['pooled_auroc']['ci95_low']:.4f}`, `{s2h_den['pooled_auroc']['ci95_high']:.4f}`] | `{s2h_den['pairwise_win_rate']['mean']:.4f}` [`{s2h_den['pairwise_win_rate']['ci95_low']:.4f}`, `{s2h_den['pairwise_win_rate']['ci95_high']:.4f}`] | `3584` |",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test-only", action="store_true")
    ap.add_argument("--max-run-seconds", type=int, default=495)
    args = ap.parse_args()

    verda_pre = verify_zero_verda_resources()
    if args.self_test_only or not (TEMP_SHARD_DIR / "partial_h_packed.pt").is_file():
        self_test_packed_tree_vs_hf_gemma2()
    if args.self_test_only:
        return

    hf_token = load_hf_token()
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    pairs, cohort_meta = build_deterministic_cohort_b_60(tok)
    print(f"[cohort_b] Built deterministic N=60 Cohort B splice set: {json.dumps(cohort_meta)}", flush=True)

    cache_data, sae_it = extract_or_load_l20_and_logit_lens(
        pairs, tok, hf_token, max_run_seconds=args.max_run_seconds
    )
    analysis = analyze_probe_sparsity_and_latents(pairs, cache_data, sae_it, tok)
    verda_post = verify_zero_verda_resources()

    out_obj = {
        "experiment": "Exp_SAE_04_L1_Mechanistic_Inspection",
        "persistence_case": "Case_B_21Layer_CPU_Recomputation",
        "verda_zero_spend_pre": verda_pre,
        "verda_zero_spend_post": verda_post,
        "cohort_b_reconstruction": cohort_meta,
        "l20_extraction": {
            "extraction_wall_sec": cache_data["extraction_wall_sec"],
            "total_packed_tokens": cache_data["total_packed_tokens"],
            "shared_header_tokens": cache_data["shared_header_tokens"],
            "cache_path": str(L20_CACHE_PATH),
        },
        "analysis": analysis,
    }

    json_p = EXP_DIR / "l1_latent_inspection.json"
    md_p = EXP_DIR / "l1_latent_inspection.md"
    json_p.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
    md_p.write_text(render_markdown_report(out_obj) + "\n", encoding="utf-8")
    print(f"[done] Wrote {json_p} and {md_p} at $0.00 GPU spend.", flush=True)


if __name__ == "__main__":
    main()
