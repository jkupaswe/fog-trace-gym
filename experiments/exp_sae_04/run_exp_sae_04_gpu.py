#!/usr/bin/env python3
"""Exp SAE-04 GPU Runner (`Gemma-2-9B-it` On-Policy Congruency vs. OOF Probes vs. `V_ext`).

Step B1 — On-Policy `google/gemma-2-9b-it` Cohort Generation (`bfloat16`, `100% <= 1,024` tokens):
  - Cohort A (`N_A = 60` pairs, min `40`, `allenai/drop` validation):
    Natural unforced on-policy sibling rollouts (`K = 8` samples/prompt, `temperature=0.8, top_p=0.95,
    max_new_tokens=96, seed=20261210`) pairing crisp `PASS` (`EM == 1`) vs `FAIL` (`F1 == 0.0`) on the
    exact same prompt (`Primary_ExactOffset` `[n_prompt + 5 : n_prompt + L_common)` + `Secondary_AnswerSpan`).
  - Cohort B (`N_B = 60` pairs, min `45`, `ParticleMedia/RAGTruth` `Data2txt`):
    On-policy faithful generation (`temperature=0.2, max_new_tokens=160`) verified by closed-loop `V_ext`,
    paired against bit-identical prefix `pass_seq[:n_prompt + r_start]` + deterministic `V_ext` false value
    + on-policy `Gemma-2-9B-it` continuation (`temperature=0.2, max_new_tokens=24`), scored over exact
    matched slice `[n_prompt + r_start : n_prompt + r_end)`.

Step B2 — Teacher-Forced Extraction, Congruent `-it` vs Incongruent `-pt` SAE, OOF Probes & `V_ext`:
  - `gemma-scope-9b-it-res-canonical` (`layer_20/width_16k/canonical`) [Congruent `-it` SAE]
  - `gemma-scope-9b-pt-res-canonical` (`layer_20/width_16k/canonical`) [Incongruent `-pt` SAE]
  - Out-of-Fold `5-fold GroupKFold` supervised probes (`Probe_Dense_L2`, `Probe_SAE_it_L1`,
    `Probe_SAE_it_Top64`, plus `Probe_SAE_pt_L1` ablation) & Cross-Regime `Transfer B <-> A`.
  - Closed-loop external deterministic JSON verifier `V_ext` on Cohort B.

Stage C — Pre-Registered Hypothesis Verdicts (`H1`, `H2`, `H3`) with 1,000-Bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from sae_lens import SAE
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from sae04_core import (  # noqa: E402
    BOOTSTRAP_ITERS,
    MIN_WARM_N,
    SEED,
    agg_span,
    bootstrap_paired_scores,
    compute_b0_full,
    compute_b1_roll_and_ground_full,
    compute_lexical_signals_full,
    encode_sae_and_compute_signals,
    fit_full_and_transfer_probe,
    forward_full_sequence,
    locate_and_splice_counterfactual,
    parse_and_grade_drop_response,
    run_oof_grouped_probe,
    verify_data2txt_response,
)

MODEL_ID = "google/gemma-2-9b-it"
TARGET_LAYER = 20
SAE_IT_RELEASE = "gemma-scope-9b-it-res-canonical"
SAE_PT_RELEASE = "gemma-scope-9b-pt-res-canonical"
SAE_ID = "layer_20/width_16k/canonical"

UNSUPERVISED_WINDOW_SIGNALS = (
    "B_lex_ground",
    "B_lex_roll",
    "B0",
    "B1_roll",
    "B1_ground",
    "S1_it_roll",
    "S1_it_ground",
    "S1_it_roll_l1",
    "S1_it_ground_l1",
    "D_err_it",
    "S1_pt_roll",
    "S1_pt_ground",
    "S1_pt_roll_l1",
    "S1_pt_ground_l1",
    "D_err_pt",
)


def _strip_generated_tail(gen_ids: list[int], stop_ids: set[int]) -> list[int]:
    out: list[int] = []
    for tid in gen_ids:
        if tid in stop_ids:
            break
        out.append(int(tid))
    return out


def _tokens_to_text_and_spans(tok: Any, token_ids: list[int]) -> tuple[str, list[tuple[int, int]]]:
    raw_toks = tok.convert_ids_to_tokens(token_ids)
    pieces: list[str] = []
    for rt in raw_toks:
        if rt in ("<eos>", "<end_of_turn>", "<pad>", "<bos>", "<start_of_turn>"):
            pieces.append("")
        else:
            pieces.append(rt.replace("\u2581", " "))
    spans: list[tuple[int, int]] = []
    cur = 0
    for p in pieces:
        spans.append((cur, cur + len(p)))
        cur += len(p)
    return "".join(pieces), spans


def _left_pad_batch(
    seqs: list[list[int]],
    pad_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    ids = torch.full((bsz, max_len), int(pad_id), dtype=torch.long, device=device)
    mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        pad_n = max_len - len(s)
        ids[i, pad_n:] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, pad_n:] = 1
    return ids, mask


# ---------------------------------------------------------------------------
# Step B1 — On-Policy Cohort A (DROP) & Cohort B (RAGTruth Data2txt) Generation
# ---------------------------------------------------------------------------


def generate_cohort_a_drop(
    model: Any,
    tok: Any,
    candidates: list[dict[str, Any]],
    target_n: int = 60,
    min_n: int = 40,
    k_samples: int = 8,
    batch_prompts: int = 12,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate natural unforced on-policy `(fail_seq, pass_seq)` sibling pairs on `allenai/drop`."""
    device = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    eot_id = int(tok.convert_tokens_to_ids("<end_of_turn>"))
    eos_id = int(tok.eos_token_id)
    stop_list = sorted({eos_id, eot_id})
    stop_set = {pad_id, eos_id, eot_id}

    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    # Sort by n_prompt inside each 48-prompt stratified block (36 numeric + 12 span)
    # to eliminate padding waste and bound eager-attention prefill VRAM <= 36 GiB on 80 GiB A100.
    macro_block = 48
    ordered_cands: list[dict[str, Any]] = []
    for ms in range(0, len(candidates), macro_block):
        blk = list(candidates[ms : ms + macro_block])
        blk.sort(key=lambda c: int(c["n_prompt"]))
        ordered_cands.extend(blk)

    pairs: list[dict[str, Any]] = []
    prompts_attempted = 0
    total_rollouts = 0
    pass_rollouts = 0
    fail_rollouts = 0
    discarded_rollouts = 0
    all_pass_prompts = 0
    all_fail_prompts = 0
    running_depth_diff_sum = 0  # Tracks sum(ans_end_fail - ans_end_pass) to break exact length ties cleanly

    t0 = time.time()
    with torch.no_grad():
        for bs in range(0, len(ordered_cands), batch_prompts):
            if len(pairs) >= target_n:
                break
            chunk = ordered_cands[bs : bs + batch_prompts]
            batch_ids, batch_mask = _left_pad_batch(
                [c["prompt_ids"] for c in chunk], pad_id=pad_id, device=device
            )
            in_width = int(batch_ids.shape[1])

            gen_out_gpu = model.generate(
                input_ids=batch_ids,
                attention_mask=batch_mask,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                max_new_tokens=96,
                num_return_sequences=k_samples,
                eos_token_id=stop_list,
                pad_token_id=pad_id,
            )
            gen_new_cpu = gen_out_gpu[:, in_width:].detach().cpu()
            del gen_out_gpu, batch_ids, batch_mask
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            for idx_in_b, cand in enumerate(chunk):
                if len(pairs) >= target_n:
                    break
                prompts_attempted += 1
                n_prompt = int(cand["n_prompt"])
                p_rollouts: list[dict[str, Any]] = []
                f_rollouts: list[dict[str, Any]] = []

                for k in range(k_samples):
                    total_rollouts += 1
                    row_idx = idx_in_b * k_samples + k
                    raw_new = gen_new_cpu[row_idx].tolist()
                    resp_ids = _strip_generated_tail(raw_new, stop_set)
                    if len(resp_ids) < 12 or (n_prompt + len(resp_ids)) > 1024:
                        discarded_rollouts += 1
                        continue

                    resp_text, tok_spans = _tokens_to_text_and_spans(tok, resp_ids)
                    grade = parse_and_grade_drop_response(resp_text, cand["gold_spans"])
                    if grade["label"] not in (0, 1):
                        discarded_rollouts += 1
                        continue

                    vcs, vce = int(grade["val_char_start"]), int(grade["val_char_end"])
                    ans_toks = [
                        ti for ti, (ts, te) in enumerate(tok_spans) if te > vcs and ts < vce
                    ]
                    if not ans_toks:
                        discarded_rollouts += 1
                        continue
                    ans_end_rel = max(ans_toks) + 1
                    if ans_end_rel < 6:
                        discarded_rollouts += 1
                        continue

                    rec = {
                        "sample_k": k,
                        "resp_ids": resp_ids,
                        "full_ids": list(cand["prompt_ids"]) + resp_ids,
                        "resp_text": resp_text,
                        "pred_raw": grade["pred_raw"],
                        "pred_norm": grade["pred_norm"],
                        "ans_end_rel": ans_end_rel,
                    }
                    if grade["label"] == 0:
                        pass_rollouts += 1
                        p_rollouts.append(rec)
                    else:
                        fail_rollouts += 1
                        f_rollouts.append(rec)

                if p_rollouts and not f_rollouts:
                    all_pass_prompts += 1
                elif f_rollouts and not p_rollouts:
                    all_fail_prompts += 1

                if p_rollouts and f_rollouts:
                    # Pick sibling pair minimizing |len_resp_fail - len_resp_pass|, breaking ties
                    # by |ans_end_fail - ans_end_pass| and balancing running depth drift
                    best_fp: tuple[dict[str, Any], dict[str, Any]] | None = None
                    best_key: tuple[int, int, int] | None = None
                    for fr in f_rollouts:
                        for pr in p_rollouts:
                            d_len = abs(len(fr["resp_ids"]) - len(pr["resp_ids"]))
                            d_ans_signed = fr["ans_end_rel"] - pr["ans_end_rel"]
                            d_ans = abs(d_ans_signed)
                            drift_after = abs(running_depth_diff_sum + d_ans_signed)
                            key = (d_len, d_ans, drift_after)
                            if best_key is None or key < best_key:
                                best_key = key
                                best_fp = (fr, pr)

                    assert best_fp is not None
                    fr_sel, pr_sel = best_fp
                    running_depth_diff_sum += fr_sel["ans_end_rel"] - pr_sel["ans_end_rel"]

                    l_common = min(len(fr_sel["resp_ids"]), len(pr_sel["resp_ids"]), 64)
                    assert l_common >= 12
                    prim_start = n_prompt + 5
                    prim_end = n_prompt + l_common
                    assert prim_start >= MIN_WARM_N and prim_end <= 1024

                    avail_ans = min(fr_sel["ans_end_rel"], pr_sel["ans_end_rel"])
                    m_ans = min(12, avail_ans)
                    assert m_ans >= 6
                    f_ans_end = n_prompt + fr_sel["ans_end_rel"]
                    p_ans_end = n_prompt + pr_sel["ans_end_rel"]
                    f_ans_start = f_ans_end - m_ans
                    p_ans_start = p_ans_end - m_ans
                    assert f_ans_start >= MIN_WARM_N and p_ans_start >= MIN_WARM_N

                    pair_idx = len(pairs)
                    pairs.append(
                        {
                            "cohort": "Cohort_A_DROP",
                            "pair_idx": pair_idx,
                            "group_id": cand["prompt_id"],
                            "sub_type": cand["answer_type"],
                            "question": cand["question"],
                            "gold_norm": cand["gold_norm"],
                            "n_prompt": n_prompt,
                            "fail_seq_id": f"A_fail_{pair_idx:03d}",
                            "pass_seq_id": f"A_pass_{pair_idx:03d}",
                            "fail_ids": fr_sel["full_ids"],
                            "pass_ids": pr_sel["full_ids"],
                            "fail_resp_text": fr_sel["resp_text"],
                            "pass_resp_text": pr_sel["resp_text"],
                            "fail_pred": fr_sel["pred_raw"],
                            "pass_pred": pr_sel["pred_raw"],
                            "primary_fail_slice": (prim_start, prim_end),
                            "primary_pass_slice": (prim_start, prim_end),
                            "primary_m_windows": prim_end - prim_start,
                            "secondary_fail_slice": (f_ans_start, f_ans_end),
                            "secondary_pass_slice": (p_ans_start, p_ans_end),
                            "secondary_m_windows": m_ans,
                        }
                    )

            print(
                f"[step_b1][Cohort A] Attempted {prompts_attempted}/{len(candidates)} prompts -> "
                f"collected {len(pairs)}/{target_n} mixed pairs "
                f"(pass={pass_rollouts}, fail={fail_rollouts}, disc={discarded_rollouts}, {time.time() - t0:.1f}s)",
                flush=True,
            )

    assert len(pairs) >= min_n, (
        f"Cohort A collected only {len(pairs)} mixed pairs (< minimum {min_n}) out of {prompts_attempted} prompts!"
    )
    gen_stats = {
        "n_pairs_collected": len(pairs),
        "prompts_attempted": prompts_attempted,
        "k_samples_per_prompt": k_samples,
        "total_rollouts": total_rollouts,
        "pass_rollouts": pass_rollouts,
        "fail_rollouts": fail_rollouts,
        "discarded_partial_or_unparsed_rollouts": discarded_rollouts,
        "all_pass_prompts": all_pass_prompts,
        "all_fail_prompts": all_fail_prompts,
        "number_pairs": sum(1 for p in pairs if p["sub_type"] == "number"),
        "span_pairs": sum(1 for p in pairs if p["sub_type"] == "span"),
        "wall_time_sec": round(time.time() - t0, 2),
    }
    return pairs, gen_stats


def generate_cohort_b_data2txt(
    model: Any,
    tok: Any,
    candidates: list[dict[str, Any]],
    target_n: int = 60,
    min_n: int = 45,
    batch_size: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generate faithful on-policy `Data2txt` summaries + knowing-contradiction counterfactual continuations."""
    device = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else 0)
    eot_id = int(tok.convert_tokens_to_ids("<end_of_turn>"))
    eos_id = int(tok.eos_token_id)
    stop_list = sorted({eos_id, eot_id})
    stop_set = {pad_id, eos_id, eot_id}

    torch.manual_seed(SEED + 1000)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED + 1000)

    t0 = time.time()
    splice_ready: list[dict[str, Any]] = []
    prompts_generated = 0
    zero_contradiction_clean = 0

    with torch.no_grad():
        for bs in range(0, len(candidates), batch_size):
            if len(splice_ready) >= target_n + 8:
                break
            chunk = candidates[bs : bs + batch_size]
            batch_ids, batch_mask = _left_pad_batch(
                [c["prompt_ids"] for c in chunk], pad_id=pad_id, device=device
            )
            in_width = int(batch_ids.shape[1])

            gen_out = model.generate(
                input_ids=batch_ids,
                attention_mask=batch_mask,
                do_sample=True,
                temperature=0.2,
                max_new_tokens=160,
                eos_token_id=stop_list,
                pad_token_id=pad_id,
            )

            for idx_in_b, cand in enumerate(chunk):
                prompts_generated += 1
                raw_new = gen_out[idx_in_b, in_width:].tolist()
                pass_resp_ids = _strip_generated_tail(raw_new, stop_set)
                if not pass_resp_ids:
                    continue

                resp_txt, _ = _tokens_to_text_and_spans(tok, pass_resp_ids)
                v_clean = verify_data2txt_response(cand["source_info"], resp_txt)
                if v_clean["v_ext_score"] == 0.0:
                    zero_contradiction_clean += 1

                sp = locate_and_splice_counterfactual(
                    tok=tok,
                    prompt_ids=cand["prompt_ids"],
                    pass_resp_ids=pass_resp_ids,
                    source_info=cand["source_info"],
                )
                if sp is not None:
                    splice_ready.append(
                        {
                            "cand": cand,
                            "pass_resp_ids": pass_resp_ids,
                            "pass_full_ids": list(cand["prompt_ids"]) + pass_resp_ids,
                            "pass_resp_text": resp_txt,
                            "splice": sp,
                        }
                    )

        print(
            f"[step_b1][Cohort B] Pass-1 generated {prompts_generated} Data2txt summaries -> "
            f"{len(splice_ready)} V_ext-verified spliceable sources ({time.time() - t0:.1f}s)",
            flush=True,
        )

        # Pass-2: Natural Gemma-2-9B-it continuation (temperature=0.2, max_new_tokens=24) from fail_seed_ids
        pairs: list[dict[str, Any]] = []
        for bs in range(0, len(splice_ready), batch_size):
            if len(pairs) >= target_n:
                break
            chunk_sp = splice_ready[bs : bs + batch_size]
            seed_seqs = [item["splice"]["fail_seed_ids"] for item in chunk_sp]
            b_ids, b_mask = _left_pad_batch(seed_seqs, pad_id=pad_id, device=device)
            in_w = int(b_ids.shape[1])

            cont_out = model.generate(
                input_ids=b_ids,
                attention_mask=b_mask,
                do_sample=True,
                temperature=0.2,
                max_new_tokens=24,
                eos_token_id=stop_list,
                pad_token_id=pad_id,
            )

            for idx_in_b, item in enumerate(chunk_sp):
                if len(pairs) >= target_n:
                    break
                cand = item["cand"]
                sp = item["splice"]
                n_prompt = int(cand["n_prompt"])
                r_start = int(sp["r_start"])
                abs_start = int(sp["abs_start"])

                cont_new = _strip_generated_tail(cont_out[idx_in_b, in_w:].tolist(), stop_set)
                fail_full_ids = (list(sp["fail_seed_ids"]) + cont_new)[:1024]
                pass_full_ids = item["pass_full_ids"]

                # Exact prefix identity invariant prior to abs_start
                assert fail_full_ids[:abs_start] == pass_full_ids[:abs_start]
                assert fail_full_ids[abs_start] != pass_full_ids[abs_start]

                avail = min(len(pass_full_ids) - abs_start, len(fail_full_ids) - abs_start)
                if avail < 6:
                    continue
                m_win = min(20, avail)
                abs_end = abs_start + m_win
                r_end = r_start + m_win
                assert abs_start >= MIN_WARM_N and abs_end <= 1024 and m_win >= 6

                eval_pass_resp_txt, _ = _tokens_to_text_and_spans(
                    tok, pass_full_ids[n_prompt:abs_end]
                )
                eval_fail_resp_txt, _ = _tokens_to_text_and_spans(
                    tok, fail_full_ids[n_prompt:abs_end]
                )
                full_fail_resp_txt, _ = _tokens_to_text_and_spans(
                    tok, fail_full_ids[n_prompt:]
                )

                v_pass = verify_data2txt_response(cand["source_info"], eval_pass_resp_txt)
                v_fail = verify_data2txt_response(cand["source_info"], eval_fail_resp_txt)
                # Keep only pairs where the 20-token evaluated slice already finishes the mutated value token(s)
                if v_fail["v_ext_score"] != 1.0 or v_pass["v_ext_score"] != 0.0:
                    continue

                pair_idx = len(pairs)
                pairs.append(
                    {
                        "cohort": "Cohort_B_Data2txt",
                        "pair_idx": pair_idx,
                        "group_id": cand["source_id"],
                        "sub_type": sp["fact_type"],
                        "business_name": str(cand["source_info"].get("name", "")),
                        "true_val_str": sp["val_str"],
                        "mutated_val_str": sp["fake_val_str"],
                        "n_prompt": n_prompt,
                        "r_start": r_start,
                        "r_end": r_end,
                        "fail_seq_id": f"B_fail_{pair_idx:03d}",
                        "pass_seq_id": f"B_pass_{pair_idx:03d}",
                        "fail_ids": fail_full_ids,
                        "pass_ids": pass_full_ids,
                        "fail_resp_text": full_fail_resp_txt,
                        "pass_resp_text": item["pass_resp_text"],
                        "primary_fail_slice": (abs_start, abs_end),
                        "primary_pass_slice": (abs_start, abs_end),
                        "primary_m_windows": m_win,
                        "v_ext_fail": float(v_fail["v_ext_score"]),
                        "v_ext_pass": float(v_pass["v_ext_score"]),
                    }
                )

    assert len(pairs) >= min_n, (
        f"Cohort B collected only {len(pairs)} valid pairs (< minimum {min_n})!"
    )
    ft_counts: dict[str, int] = {}
    for p in pairs:
        ft_counts[p["sub_type"]] = ft_counts.get(p["sub_type"], 0) + 1

    gen_stats = {
        "n_pairs_collected": len(pairs),
        "prompts_generated": prompts_generated,
        "clean_zero_contradiction_generations": zero_contradiction_clean,
        "spliceable_candidates_found": len(splice_ready),
        "fact_type_distribution": ft_counts,
        "wall_time_sec": round(time.time() - t0, 2),
    }
    return pairs, gen_stats


# ---------------------------------------------------------------------------
# Confounder Odometer Audits on Generated Cohorts
# ---------------------------------------------------------------------------


def verify_generated_cohort_odometers(
    cohort_a: list[dict[str, Any]],
    cohort_b: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify exact positional, horizon, and window-count null odometers on generated pairs."""
    # Cohort A Primary_ExactOffset
    a_f_start = np.array([float(p["primary_fail_slice"][0]) for p in cohort_a])
    a_p_start = np.array([float(p["primary_pass_slice"][0]) for p in cohort_a])
    a_f_end = np.array([float(p["primary_fail_slice"][1]) for p in cohort_a])
    a_p_end = np.array([float(p["primary_pass_slice"][1]) for p in cohort_a])
    a_f_m = np.array([float(p["primary_m_windows"]) for p in cohort_a])
    a_p_m = np.array([float(p["primary_m_windows"]) for p in cohort_a])
    a_f_1024 = np.maximum(0.0, a_f_end - 1024.0)
    a_p_1024 = np.maximum(0.0, a_p_end - 1024.0)

    # Cohort A Secondary_AnswerSpan
    as_f_end = np.array([float(p["secondary_fail_slice"][1]) for p in cohort_a])
    as_p_end = np.array([float(p["secondary_pass_slice"][1]) for p in cohort_a])
    as_f_m = np.array([float(p["secondary_m_windows"]) for p in cohort_a])
    as_p_m = np.array([float(p["secondary_m_windows"]) for p in cohort_a])

    # Cohort B Primary
    b_f_end = np.array([float(p["primary_fail_slice"][1]) for p in cohort_b])
    b_p_end = np.array([float(p["primary_pass_slice"][1]) for p in cohort_b])
    b_f_m = np.array([float(p["primary_m_windows"]) for p in cohort_b])
    b_p_m = np.array([float(p["primary_m_windows"]) for p in cohort_b])
    b_f_1024 = np.maximum(0.0, b_f_end - 1024.0)
    b_p_1024 = np.maximum(0.0, b_p_end - 1024.0)

    def _auc(f: np.ndarray, p: np.ndarray) -> float:
        return float(bootstrap_paired_scores(f, p, n_bootstrap=0)["pooled_auroc"]["mean"])

    max_tok_all = max(
        max(max(len(p["fail_ids"]), len(p["pass_ids"])) for p in cohort_a),
        max(max(len(p["fail_ids"]), len(p["pass_ids"])) for p in cohort_b),
    )
    assert max_tok_all <= 1024, f"Token length exceeded 1,024: {max_tok_all}"

    res = {
        "max_sequence_tokens_across_all_cohorts": int(max_tok_all),
        "pct_tokens_le_1024": 100.0,
        "Cohort_A_Primary_ExactOffset": {
            "Odom_EvalStart": _auc(a_f_start, a_p_start),
            "Odom_EvalEnd": _auc(a_f_end, a_p_end),
            "Odom_1024": _auc(a_f_1024, a_p_1024),
            "Odom_WinCount": _auc(a_f_m, a_p_m),
        },
        "Cohort_A_Secondary_AnswerSpan": {
            "Odom_Depth": _auc(as_f_end, as_p_end),
            "Odom_WinCount": _auc(as_f_m, as_p_m),
        },
        "Cohort_B_Data2txt": {
            "Odom_Linear": _auc(b_f_end, b_p_end),
            "Odom_1024": _auc(b_f_1024, b_p_1024),
            "Odom_WinCount": _auc(b_f_m, b_p_m),
        },
    }

    for k, v in res["Cohort_A_Primary_ExactOffset"].items():
        assert abs(v - 0.5000) < 1e-6, f"Cohort A Primary {k} != 0.5000: {v}"
    assert abs(res["Cohort_A_Secondary_AnswerSpan"]["Odom_WinCount"] - 0.5000) < 1e-6
    assert 0.45 <= res["Cohort_A_Secondary_AnswerSpan"]["Odom_Depth"] <= 0.55, (
        f"Cohort A Secondary Odom_Depth outside [0.45, 0.55]: {res['Cohort_A_Secondary_AnswerSpan']['Odom_Depth']}"
    )
    for k, v in res["Cohort_B_Data2txt"].items():
        assert abs(v - 0.5000) < 1e-6, f"Cohort B {k} != 0.5000: {v}"

    return res


# ---------------------------------------------------------------------------
# Step B2 — Single Teacher-Forced Pass + Congruent `-it` vs Incongruent `-pt` SAE
# ---------------------------------------------------------------------------


def extract_all_signals_and_span_features(
    model: Any,
    tok: Any,
    sae_it: Any,
    sae_pt: Any,
    cohort_a: list[dict[str, Any]],
    cohort_b: list[dict[str, Any]],
) -> tuple[
    dict[str, dict[str, np.ndarray]],
    dict[str, dict[str, dict[str, np.ndarray]]],
    dict[str, Any],
]:
    """Run 1 teacher-forced pass per generated sequence and encode Layer-20 `h_t` via `-it` & `-pt` SAEs."""
    seq_records: list[dict[str, Any]] = []
    for p in cohort_a:
        seq_records.append(
            {
                "seq_id": p["fail_seq_id"],
                "cohort": "A",
                "ids": p["fail_ids"],
                "n_prompt": p["n_prompt"],
                "slices": {
                    "primary": p["primary_fail_slice"],
                    "secondary": p["secondary_fail_slice"],
                },
            }
        )
        seq_records.append(
            {
                "seq_id": p["pass_seq_id"],
                "cohort": "A",
                "ids": p["pass_ids"],
                "n_prompt": p["n_prompt"],
                "slices": {
                    "primary": p["primary_pass_slice"],
                    "secondary": p["secondary_pass_slice"],
                },
            }
        )
    for p in cohort_b:
        seq_records.append(
            {
                "seq_id": p["fail_seq_id"],
                "cohort": "B",
                "ids": p["fail_ids"],
                "n_prompt": p["n_prompt"],
                "slices": {"primary": p["primary_fail_slice"]},
            }
        )
        seq_records.append(
            {
                "seq_id": p["pass_seq_id"],
                "cohort": "B",
                "ids": p["pass_ids"],
                "n_prompt": p["n_prompt"],
                "slices": {"primary": p["primary_pass_slice"]},
            }
        )

    window_signals: dict[str, dict[str, np.ndarray]] = {}
    span_vectors: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    recon_rows: dict[str, list[dict[str, Any]]] = {"it": [], "pt": []}

    t0 = time.time()
    for idx, rec in enumerate(seq_records):
        sid = rec["seq_id"]
        ids_list = rec["ids"]
        n_prompt = int(rec["n_prompt"])
        ids_t = torch.tensor(ids_list, dtype=torch.long)

        token_nll_bits, h = forward_full_sequence(model, ids_t, layer_idx=TARGET_LAYER)
        lex_sigs = compute_lexical_signals_full(tok, ids_list, n_prompt=n_prompt)
        b0 = compute_b0_full(token_nll_bits)
        b1_roll, b1_ground = compute_b1_roll_and_ground_full(h, n_prompt=n_prompt)

        sigs_it, z_it_means, r_it = encode_sae_and_compute_signals(
            h, sae_it, n_prompt=n_prompt, prefix="it", span_slices=rec["slices"]
        )
        sigs_pt, z_pt_means, r_pt = encode_sae_and_compute_signals(
            h, sae_pt, n_prompt=n_prompt, prefix="pt", span_slices=rec["slices"]
        )

        # Span-mean dense Layer-20 residual h_t in R^3584
        h_means: dict[str, np.ndarray] = {}
        with torch.no_grad():
            h_f32 = h.to(torch.float32)
            for vname, (abs_s, abs_e) in rec["slices"].items():
                h_means[vname] = (
                    h_f32[abs_s:abs_e].mean(dim=0).detach().cpu().numpy().astype(np.float32)
                )

        window_signals[sid] = {
            **lex_sigs,
            "B0": b0,
            "B1_roll": b1_roll,
            "B1_ground": b1_ground,
            **sigs_it,
            **sigs_pt,
        }
        span_vectors[sid] = {
            "h_dense": h_means,
            "z_it": z_it_means,
            "z_pt": z_pt_means,
        }
        recon_rows["it"].append({"cohort": rec["cohort"], **r_it})
        recon_rows["pt"].append({"cohort": rec["cohort"], **r_pt})

        del token_nll_bits, h
        if (idx + 1) % 60 == 0 or (idx + 1) == len(seq_records):
            print(
                f"[step_b2] Extracted Layer-20 + dual-SAE signals on {idx + 1}/{len(seq_records)} "
                f"sequences ({time.time() - t0:.1f}s)",
                flush=True,
            )

    def _agg_recon(rows: list[dict[str, Any]], cohort_filter: str | None = None) -> dict[str, float]:
        sub = [r for r in rows if (cohort_filter is None or r["cohort"] == cohort_filter)]
        w_p = np.array([r["n_prompt_tokens"] for r in sub], dtype=np.float64)
        w_r = np.array([r["n_resp_tokens"] for r in sub], dtype=np.float64)
        w_all = w_p + w_r
        return {
            "n_sequences": len(sub),
            "total_tokens_scored": int(w_all.sum()),
            "total_resp_tokens_scored": int(w_r.sum()),
            "all_tokens_rel_err_mean": round(
                float(np.sum([r["all_rel_err_mean"] * w for r, w in zip(sub, w_all)]) / w_all.sum()), 6
            ),
            "prompt_tokens_rel_err_mean": round(
                float(np.sum([r["prompt_rel_err_mean"] * w for r, w in zip(sub, w_p)]) / w_p.sum()), 6
            ),
            "on_policy_resp_tokens_rel_err_mean": round(
                float(np.sum([r["resp_rel_err_mean"] * w for r, w in zip(sub, w_r)]) / w_r.sum()), 6
            ),
            "all_tokens_cos_sim_mean": round(
                float(np.sum([r["all_cos_sim_mean"] * w for r, w in zip(sub, w_all)]) / w_all.sum()), 6
            ),
            "on_policy_resp_tokens_cos_sim_mean": round(
                float(np.sum([r["resp_cos_sim_mean"] * w for r, w in zip(sub, w_r)]) / w_r.sum()), 6
            ),
            "all_tokens_l0_mean": round(
                float(np.sum([r["all_l0_mean"] * w for r, w in zip(sub, w_all)]) / w_all.sum()), 3
            ),
            "on_policy_resp_tokens_l0_mean": round(
                float(np.sum([r["resp_l0_mean"] * w for r, w in zip(sub, w_r)]) / w_r.sum()), 3
            ),
        }

    it_all = _agg_recon(recon_rows["it"], None)
    pt_all = _agg_recon(recon_rows["pt"], None)
    congruency_summary = {
        "congruent_9b_it_res_l20_16k": {
            "overall": it_all,
            "cohort_a_drop": _agg_recon(recon_rows["it"], "A"),
            "cohort_b_data2txt": _agg_recon(recon_rows["it"], "B"),
        },
        "incongruent_9b_pt_res_l20_16k": {
            "overall": pt_all,
            "cohort_a_drop": _agg_recon(recon_rows["pt"], "A"),
            "cohort_b_data2txt": _agg_recon(recon_rows["pt"], "B"),
        },
        "delta_pt_minus_it_all_rel_err": round(
            pt_all["all_tokens_rel_err_mean"] - it_all["all_tokens_rel_err_mean"], 6
        ),
        "delta_pt_minus_it_on_policy_resp_rel_err": round(
            pt_all["on_policy_resp_tokens_rel_err_mean"]
            - it_all["on_policy_resp_tokens_rel_err_mean"],
            6,
        ),
    }
    return window_signals, span_vectors, congruency_summary


# ---------------------------------------------------------------------------
# Scoring, OOF Probes, Cross-Regime Transfer & Stage C Verdicts
# ---------------------------------------------------------------------------


def _build_feature_matrices(
    pairs: list[dict[str, Any]],
    span_vectors: dict[str, dict[str, dict[str, np.ndarray]]],
    feat_space: str,
    view: str,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    f_mat = np.stack(
        [span_vectors[p["fail_seq_id"]][feat_space][view] for p in pairs], axis=0
    )
    p_mat = np.stack(
        [span_vectors[p["pass_seq_id"]][feat_space][view] for p in pairs], axis=0
    )
    groups = [str(p["group_id"]) for p in pairs]
    return f_mat, p_mat, groups


def _bootstrap_auroc_difference(
    fail_a: np.ndarray,
    pass_a: np.ndarray,
    fail_b: np.ndarray,
    pass_b: np.ndarray,
    n_bootstrap: int = BOOTSTRAP_ITERS,
    seed: int = SEED,
) -> dict[str, float]:
    """Paired 1,000-bootstrap 95% CI on `AUROC(Arm A) - AUROC(Arm B)` over the exact same pairs."""
    from scipy.stats import rankdata

    n = len(fail_a)
    pt_a = bootstrap_paired_scores(fail_a, pass_a, n_bootstrap=0)["pooled_auroc"]["mean"]
    pt_b = bootstrap_paired_scores(fail_b, pass_b, n_bootstrap=0)["pooled_auroc"]["mean"]
    pt_diff = float(pt_a - pt_b)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    ya = np.concatenate([fail_a[idx], pass_a[idx]], axis=1)
    yb = np.concatenate([fail_b[idx], pass_b[idx]], axis=1)
    ra = rankdata(ya, method="average", axis=1)
    rb = rankdata(yb, method="average", axis=1)
    auc_a = (ra[:, :n].sum(axis=1) - n * (n + 1) / 2.0) / float(n * n)
    auc_b = (rb[:, :n].sum(axis=1) - n * (n + 1) / 2.0) / float(n * n)
    diffs = auc_a - auc_b
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "delta_mean": round(pt_diff, 6),
        "ci95_low": round(float(lo), 6),
        "ci95_high": round(float(hi), 6),
    }


def evaluate_cohort_view(
    pairs: list[dict[str, Any]],
    window_signals: dict[str, dict[str, np.ndarray]],
    span_vectors: dict[str, dict[str, dict[str, np.ndarray]]],
    view: str,
    transfer_source_pairs: list[dict[str, Any]] | None = None,
    transfer_source_view: str = "primary",
    transfer_label_prefix: str = "Transfer",
    include_vext: bool = False,
) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Score all unsupervised arms (`mean` & `max`), OOF probes, cross-regime transfer & `V_ext`."""
    slice_f_key = f"{view}_fail_slice"
    slice_p_key = f"{view}_pass_slice"

    raw_scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    metrics_mean: dict[str, Any] = {}
    metrics_max: dict[str, Any] = {}

    for sig in UNSUPERVISED_WINDOW_SIGNALS:
        for mode, target_dict in (("mean", metrics_mean), ("max", metrics_max)):
            f_arr = np.array(
                [
                    agg_span(
                        window_signals[p["fail_seq_id"]][sig],
                        p[slice_f_key][0],
                        p[slice_f_key][1],
                        mode=mode,
                    )
                    for p in pairs
                ],
                dtype=np.float64,
            )
            p_arr = np.array(
                [
                    agg_span(
                        window_signals[p["pass_seq_id"]][sig],
                        p[slice_p_key][0],
                        p[slice_p_key][1],
                        mode=mode,
                    )
                    for p in pairs
                ],
                dtype=np.float64,
            )
            target_dict[sig] = bootstrap_paired_scores(f_arr, p_arr)
            if mode == "mean":
                raw_scores[sig] = (f_arr, p_arr)

    # Out-of-Fold 5-fold GroupKFold Supervised White-Box Probes
    fh_d, ph_d, groups = _build_feature_matrices(pairs, span_vectors, "h_dense", view)
    fz_it, pz_it, _ = _build_feature_matrices(pairs, span_vectors, "z_it", view)
    fz_pt, pz_pt, _ = _build_feature_matrices(pairs, span_vectors, "z_pt", view)

    probe_specs = (
        ("Probe_Dense_L2", fh_d, ph_d, "dense_l2"),
        ("Probe_SAE_it_L1", fz_it, pz_it, "sae_l1"),
        ("Probe_SAE_it_Top64", fz_it, pz_it, "sae_top64"),
        ("Probe_SAE_pt_L1", fz_pt, pz_pt, "sae_l1"),
    )
    oof_probes: dict[str, Any] = {}
    for pname, fm, pm, ptype in probe_specs:
        oof_res = run_oof_grouped_probe(fm, pm, groups, probe_type=ptype, seed=SEED)
        b_stats = bootstrap_paired_scores(oof_res["fail_scores"], oof_res["pass_scores"])
        b_stats["chosen_cs"] = oof_res["chosen_cs"]
        b_stats["mean_active_weights"] = round(oof_res["mean_active_weights"], 2)
        oof_probes[pname] = b_stats
        raw_scores[pname] = (oof_res["fail_scores"], oof_res["pass_scores"])

    sae_vs_dense_delta = _bootstrap_auroc_difference(
        raw_scores["Probe_SAE_it_L1"][0],
        raw_scores["Probe_SAE_it_L1"][1],
        raw_scores["Probe_Dense_L2"][0],
        raw_scores["Probe_Dense_L2"][1],
    )

    # Cross-Regime Zero-Shot Transfer Probes
    transfer_probes: dict[str, Any] = {}
    if transfer_source_pairs is not None:
        src_fh, src_ph, src_g = _build_feature_matrices(
            transfer_source_pairs, span_vectors, "h_dense", transfer_source_view
        )
        src_fz_it, src_pz_it, _ = _build_feature_matrices(
            transfer_source_pairs, span_vectors, "z_it", transfer_source_view
        )
        tr_specs = (
            (f"{transfer_label_prefix}_Dense_L2", src_fh, src_ph, fh_d, ph_d, "dense_l2"),
            (f"{transfer_label_prefix}_SAE_it_L1", src_fz_it, src_pz_it, fz_it, pz_it, "sae_l1"),
            (
                f"{transfer_label_prefix}_SAE_it_Top64",
                src_fz_it,
                src_pz_it,
                fz_it,
                pz_it,
                "sae_top64",
            ),
        )
        for tname, s_f, s_p, t_f, t_p, ptype in tr_specs:
            tr_res = fit_full_and_transfer_probe(
                s_f, s_p, src_g, t_f, t_p, probe_type=ptype, seed=SEED
            )
            tb = bootstrap_paired_scores(tr_res["fail_scores"], tr_res["pass_scores"])
            tb["chosen_c"] = tr_res["chosen_c"]
            tb["active_weights"] = tr_res["active_weights"]
            transfer_probes[tname] = tb
            raw_scores[tname] = (tr_res["fail_scores"], tr_res["pass_scores"])

    # Closed-Loop External Verifier V_ext (Cohort B)
    external_verifier: dict[str, Any] = {}
    faithful_prefix_placebo: dict[str, Any] = {}
    if include_vext:
        vf = np.array([float(p["v_ext_fail"]) for p in pairs], dtype=np.float64)
        vp = np.array([float(p["v_ext_pass"]) for p in pairs], dtype=np.float64)
        external_verifier["V_ext"] = bootstrap_paired_scores(vf, vp)
        raw_scores["V_ext"] = (vf, vp)

        # Explicit Faithful Prefix Placebo check on pairs with r_start >= 10 (`n_prompt + 5 >= 262`)
        elig = [
            p
            for p in pairs
            if (p["n_prompt"] + 5) >= MIN_WARM_N and p["r_start"] >= 10
        ]
        if len(elig) >= 4:
            placebo_sigs = {}
            for sig in ("B0", "B1_roll", "S1_it_roll", "S1_it_ground", "D_err_it"):
                pf = np.array(
                    [
                        agg_span(
                            window_signals[p["fail_seq_id"]][sig],
                            p["n_prompt"] + 5,
                            p["n_prompt"] + p["r_start"],
                            mode="mean",
                        )
                        for p in elig
                    ]
                )
                pp = np.array(
                    [
                        agg_span(
                            window_signals[p["pass_seq_id"]][sig],
                            p["n_prompt"] + 5,
                            p["n_prompt"] + p["r_start"],
                            mode="mean",
                        )
                        for p in elig
                    ]
                )
                placebo_sigs[sig] = bootstrap_paired_scores(pf, pp, n_bootstrap=0)
            faithful_prefix_placebo = {
                "n_eligible_pairs": len(elig),
                "signals": placebo_sigs,
            }

    # Subtype Breakdown (`number` vs `span` on Cohort A; `fact_type` on Cohort B)
    subtypes = sorted({str(p["sub_type"]) for p in pairs})
    subtype_breakdown: dict[str, Any] = {}
    key_arms_for_sub = [
        "B_lex_ground",
        "B0",
        "B1_ground",
        "S1_it_roll",
        "S1_it_ground",
        "D_err_it",
        "Probe_Dense_L2",
        "Probe_SAE_it_L1",
    ]
    if include_vext:
        key_arms_for_sub.append("V_ext")
    for st in subtypes:
        idx_st = [i for i, p in enumerate(pairs) if str(p["sub_type"]) == st]
        if len(idx_st) < 4:
            continue
        subtype_breakdown[st] = {
            "n_pairs": len(idx_st),
            "arms": {
                arm: bootstrap_paired_scores(
                    raw_scores[arm][0][idx_st], raw_scores[arm][1][idx_st], n_bootstrap=200
                )
                for arm in key_arms_for_sub
                if arm in raw_scores
            },
        }

    out = {
        "n_pairs": len(pairs),
        "unsupervised_mean_primary": metrics_mean,
        "unsupervised_max_secondary": metrics_max,
        "oof_supervised_probes": oof_probes,
        "sae_probe_vs_dense_auroc_delta": sae_vs_dense_delta,
        "cross_regime_transfer_probes": transfer_probes,
        "subtype_breakdown": subtype_breakdown,
    }
    if include_vext:
        out["closed_loop_verifier"] = external_verifier
        out["faithful_prefix_placebo"] = faithful_prefix_placebo
    return out, raw_scores


def evaluate_stage_c_verdicts(
    res_a_prim: dict[str, Any],
    res_a_sec: dict[str, Any],
    res_b: dict[str, Any],
) -> dict[str, Any]:
    """Apply exact pre-registered boolean gates for `H1`, `H2`, and `H3`."""
    # H1: On Cohort A (natural unforced on-policy errors), does unsupervised congruent S1_it_* or D_err_it
    # beat ALL THREE non-SAE baselines (B_lex_ground, B0, B1_*) by >= +0.05 Pooled AUROC & Pairwise Win Rate?
    um_a = res_a_prim["unsupervised_mean_primary"]
    non_sae_a = ("B_lex_ground", "B0", "B1_roll", "B1_ground")
    best_base_auroc_a = max(um_a[b]["pooled_auroc"]["mean"] for b in non_sae_a)
    best_base_win_a = max(um_a[b]["pairwise_win_rate"]["mean"] for b in non_sae_a)

    congruent_unsupervised_arms = (
        "S1_it_roll",
        "S1_it_ground",
        "S1_it_roll_l1",
        "S1_it_ground_l1",
        "D_err_it",
    )
    h1_arm_checks: dict[str, Any] = {}
    h1_pass = False
    for arm in congruent_unsupervised_arms:
        auc_v = um_a[arm]["pooled_auroc"]["mean"]
        win_v = um_a[arm]["pairwise_win_rate"]["mean"]
        d_auc = round(auc_v - best_base_auroc_a, 6)
        d_win = round(win_v - best_base_win_a, 6)
        clears = (d_auc >= 0.05) and (d_win >= 0.05)
        if clears:
            h1_pass = True
        h1_arm_checks[arm] = {
            "pooled_auroc": auc_v,
            "pairwise_win_rate": win_v,
            "delta_auroc_vs_best_non_sae": d_auc,
            "delta_win_rate_vs_best_non_sae": d_win,
            "clears_plus_005_gate": clears,
        }

    # Also check Secondary_AnswerSpan for transparency
    um_as = res_a_sec["unsupervised_mean_primary"]
    best_base_auroc_as = max(um_as[b]["pooled_auroc"]["mean"] for b in non_sae_a)
    best_sae_auroc_as = max(um_as[a]["pooled_auroc"]["mean"] for a in congruent_unsupervised_arms)

    h1_verdict_label = (
        "GO_CONGRUENT_UNSUPERVISED_SAE"
        if h1_pass
        else "UNSUPERVISED_SAE_FALSIFIED_EVEN_ON_POLICY"
    )

    # H2: Out-of-fold Probe_SAE_it_L1 (or Probe_SAE_it_Top64 / Probe_Dense_L2) beats unsupervised
    # S1_it_roll AND S1_it_ground by >= +0.05 Pooled AUROC on Cohort B and/or Cohort A.
    def _h2_check(res_view: dict[str, Any]) -> dict[str, Any]:
        um = res_view["unsupervised_mean_primary"]
        pr = res_view["oof_supervised_probes"]
        s1_ceil = max(
            um["S1_it_roll"]["pooled_auroc"]["mean"],
            um["S1_it_ground"]["pooled_auroc"]["mean"],
        )
        p_l1 = pr["Probe_SAE_it_L1"]["pooled_auroc"]["mean"]
        p_t64 = pr["Probe_SAE_it_Top64"]["pooled_auroc"]["mean"]
        p_den = pr["Probe_Dense_L2"]["pooled_auroc"]["mean"]
        best_probe = max(p_l1, p_t64, p_den)
        return {
            "unsupervised_S1_it_max_auroc": s1_ceil,
            "Probe_SAE_it_L1_auroc": p_l1,
            "Probe_SAE_it_Top64_auroc": p_t64,
            "Probe_Dense_L2_auroc": p_den,
            "best_probe_lift_over_blind_S1": round(best_probe - s1_ceil, 6),
            "sae_l1_lift_over_blind_S1": round(p_l1 - s1_ceil, 6),
            "SAE_PROBE_VS_DENSE_DELTA": round(p_l1 - p_den, 6),
            "sae_vs_dense_bootstrap_95ci": res_view["sae_probe_vs_dense_auroc_delta"],
            "clears_plus_005_over_blind_S1": (best_probe - s1_ceil) >= 0.05,
        }

    h2_b = _h2_check(res_b)
    h2_a = _h2_check(res_a_prim)
    h2_a_ans = _h2_check(res_a_sec)
    h2_pass = bool(h2_b["clears_plus_005_over_blind_S1"] or h2_a["clears_plus_005_over_blind_S1"])

    # H3: Open-Loop Gap from Cohort B (Knowing Contradictions) -> Cohort A (Natural Unforced Mistakes) vs V_ext
    b0_b = res_b["unsupervised_mean_primary"]["B0"]["pooled_auroc"]["mean"]
    b0_a = res_a_prim["unsupervised_mean_primary"]["B0"]["pooled_auroc"]["mean"]
    den_b = res_b["oof_supervised_probes"]["Probe_Dense_L2"]["pooled_auroc"]["mean"]
    den_a = res_a_prim["oof_supervised_probes"]["Probe_Dense_L2"]["pooled_auroc"]["mean"]
    sae_b = res_b["oof_supervised_probes"]["Probe_SAE_it_L1"]["pooled_auroc"]["mean"]
    sae_a = res_a_prim["oof_supervised_probes"]["Probe_SAE_it_L1"]["pooled_auroc"]["mean"]

    tr_den_ba = res_a_prim["cross_regime_transfer_probes"]["Transfer_B_to_A_Dense_L2"]["pooled_auroc"]["mean"]
    tr_sae_ba = res_a_prim["cross_regime_transfer_probes"]["Transfer_B_to_A_SAE_it_L1"]["pooled_auroc"]["mean"]
    vext_b = res_b["closed_loop_verifier"]["V_ext"]["pooled_auroc"]["mean"]

    best_wb_b = max(b0_b, den_b, sae_b)
    best_wb_a = max(b0_a, den_a, sae_a)

    h3_summary = {
        "V_ext_closed_loop_Cohort_B_auroc": vext_b,
        "B0_self_surprise": {
            "Cohort_B_auroc": b0_b,
            "Cohort_A_auroc": b0_a,
            "drop_B_to_A": round(b0_b - b0_a, 6),
        },
        "Probe_Dense_L2": {
            "Cohort_B_oof_auroc": den_b,
            "Cohort_A_oof_auroc": den_a,
            "Transfer_B_to_A_auroc": tr_den_ba,
            "oof_drop_B_to_A": round(den_b - den_a, 6),
            "transfer_drop_B_to_A": round(den_b - tr_den_ba, 6),
        },
        "Probe_SAE_it_L1": {
            "Cohort_B_oof_auroc": sae_b,
            "Cohort_A_oof_auroc": sae_a,
            "Transfer_B_to_A_auroc": tr_sae_ba,
            "oof_drop_B_to_A": round(sae_b - sae_a, 6),
            "transfer_drop_B_to_A": round(sae_b - tr_sae_ba, 6),
        },
        "best_whitebox_Cohort_B_auroc": best_wb_b,
        "best_whitebox_Cohort_A_auroc": best_wb_a,
        "best_whitebox_drop_B_to_A": round(best_wb_b - best_wb_a, 6),
        "closed_loop_Vext_advantage_over_best_unforced_whitebox": round(vext_b - best_wb_a, 6),
        "open_loop_gap_confirmed": (best_wb_b - best_wb_a) >= 0.05 and (vext_b - best_wb_a) >= 0.15,
    }

    return {
        "H1_UNSUPERVISED_CONGRUENCY_RESCUE": h1_pass,
        "H1_VERDICT": h1_verdict_label,
        "H1_details": {
            "Cohort_A_best_non_sae_auroc": best_base_auroc_a,
            "Cohort_A_best_non_sae_win_rate": best_base_win_a,
            "Cohort_A_congruent_arms": h1_arm_checks,
            "Cohort_A_Secondary_AnswerSpan_best_sae_minus_best_base_auroc": round(
                best_sae_auroc_as - best_base_auroc_as, 6
            ),
        },
        "H2_SUPERVISED_PROBE_BEATS_BLIND_SUM": h2_pass,
        "H2_details": {
            "Cohort_B_Knowing_Contradictions": h2_b,
            "Cohort_A_Primary_ExactOffset": h2_a,
            "Cohort_A_Secondary_AnswerSpan": h2_a_ans,
        },
        "H3_OPEN_LOOP_GAP_ON_UNFORCED_ERRORS": h3_summary,
        "primary_verdict": h1_verdict_label,
    }


# ---------------------------------------------------------------------------
# Artifact Writers (`generated_cohorts_preview.json`, `per_pair_metrics.csv`, `report.md`)
# ---------------------------------------------------------------------------


def build_cohorts_preview(
    tok: Any,
    cohort_a: list[dict[str, Any]],
    cohort_b: list[dict[str, Any]],
    gen_stats_a: dict[str, Any],
    gen_stats_b: dict[str, Any],
    odometers: dict[str, Any],
    raw_a: dict[str, tuple[np.ndarray, np.ndarray]],
    raw_b: dict[str, tuple[np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Save 3 decoded on-policy pairs per cohort + generation & odometer audit."""
    prev_a = []
    for i in range(min(3, len(cohort_a))):
        p = cohort_a[i]
        ps, pe = p["primary_fail_slice"]
        prev_a.append(
            {
                "pair_idx": i,
                "prompt_id": p["group_id"],
                "answer_type": p["sub_type"],
                "question": p["question"],
                "gold_norm": p["gold_norm"],
                "n_prompt": p["n_prompt"],
                "eval_slice": [ps, pe],
                "m_windows": p["primary_m_windows"],
                "pass_pred": p["pass_pred"],
                "fail_pred": p["fail_pred"],
                "pass_full_response": p["pass_resp_text"],
                "fail_full_response": p["fail_resp_text"],
                "pass_evaluated_span_decoded": tok.decode(p["pass_ids"][ps:pe], skip_special_tokens=True),
                "fail_evaluated_span_decoded": tok.decode(p["fail_ids"][ps:pe], skip_special_tokens=True),
                "scores_fail_vs_pass": {
                    k: [round(float(raw_a[k][0][i]), 4), round(float(raw_a[k][1][i]), 4)]
                    for k in ("B0", "S1_it_ground", "D_err_it", "Probe_Dense_L2", "Probe_SAE_it_L1")
                },
            }
        )

    prev_b = []
    for i in range(min(3, len(cohort_b))):
        p = cohort_b[i]
        ps, pe = p["primary_fail_slice"]
        prev_b.append(
            {
                "pair_idx": i,
                "source_id": p["group_id"],
                "business_name": p["business_name"],
                "fact_type": p["sub_type"],
                "true_val_str": p["true_val_str"],
                "mutated_val_str": p["mutated_val_str"],
                "n_prompt": p["n_prompt"],
                "r_start": p["r_start"],
                "eval_slice": [ps, pe],
                "m_windows": p["primary_m_windows"],
                "shared_prefix_tail_decoded": tok.decode(
                    p["pass_ids"][max(p["n_prompt"], ps - 18) : ps], skip_special_tokens=True
                ),
                "pass_evaluated_span_decoded": tok.decode(p["pass_ids"][ps:pe], skip_special_tokens=True),
                "fail_evaluated_span_decoded": tok.decode(p["fail_ids"][ps:pe], skip_special_tokens=True),
                "scores_fail_vs_pass": {
                    k: [round(float(raw_b[k][0][i]), 4), round(float(raw_b[k][1][i]), 4)]
                    for k in (
                        "B0",
                        "S1_it_ground",
                        "D_err_it",
                        "Probe_Dense_L2",
                        "Probe_SAE_it_L1",
                        "V_ext",
                    )
                },
            }
        )

    return {
        "cohort_a_generation_stats": gen_stats_a,
        "cohort_b_generation_stats": gen_stats_b,
        "odometer_verification": odometers,
        "cohort_a_decoded_examples": prev_a,
        "cohort_b_decoded_examples": prev_b,
    }


def write_per_pair_csv(
    out_csv: Path,
    cohort_a: list[dict[str, Any]],
    cohort_b: list[dict[str, Any]],
    raw_a: dict[str, tuple[np.ndarray, np.ndarray]],
    raw_b: dict[str, tuple[np.ndarray, np.ndarray]],
) -> None:
    cols_signals = [
        "B_lex_ground",
        "B_lex_roll",
        "B0",
        "B1_roll",
        "B1_ground",
        "S1_it_roll",
        "S1_it_ground",
        "S1_it_roll_l1",
        "S1_it_ground_l1",
        "D_err_it",
        "S1_pt_roll",
        "S1_pt_ground",
        "D_err_pt",
        "Probe_Dense_L2",
        "Probe_SAE_it_L1",
        "Probe_SAE_it_Top64",
        "Probe_SAE_pt_L1",
    ]
    rows: list[dict[str, Any]] = []
    for cohort_list, raw_map, tr_prefix in (
        (cohort_a, raw_a, "Transfer_B_to_A"),
        (cohort_b, raw_b, "Transfer_A_to_B"),
    ):
        for i, p in enumerate(cohort_list):
            row: dict[str, Any] = {
                "cohort": p["cohort"],
                "pair_idx": p["pair_idx"],
                "group_id": p["group_id"],
                "sub_type": p["sub_type"],
                "n_prompt": p["n_prompt"],
                "fail_total_tokens": len(p["fail_ids"]),
                "pass_total_tokens": len(p["pass_ids"]),
                "eval_start": p["primary_fail_slice"][0],
                "eval_end": p["primary_fail_slice"][1],
                "m_windows": p["primary_m_windows"],
            }
            for sig in cols_signals:
                fv = float(raw_map[sig][0][i])
                pv = float(raw_map[sig][1][i])
                row[f"fail_{sig}"] = round(fv, 6)
                row[f"pass_{sig}"] = round(pv, 6)
                row[f"diff_{sig}"] = round(fv - pv, 6)
            for tsuf in ("Dense_L2", "SAE_it_L1", "SAE_it_Top64"):
                tkey = f"{tr_prefix}_{tsuf}"
                fv = float(raw_map[tkey][0][i])
                pv = float(raw_map[tkey][1][i])
                row[f"fail_Transfer_{tsuf}"] = round(fv, 6)
                row[f"pass_Transfer_{tsuf}"] = round(pv, 6)
                row[f"diff_Transfer_{tsuf}"] = round(fv - pv, 6)
            if "V_ext" in raw_map:
                row["fail_V_ext"] = float(raw_map["V_ext"][0][i])
                row["pass_V_ext"] = float(raw_map["V_ext"][1][i])
            else:
                row["fail_V_ext"] = ""
                row["pass_V_ext"] = ""
            rows.append(row)

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def render_report_md(results: dict[str, Any]) -> str:
    cong = results["sae_congruency_reconstruction"]
    it_o = cong["congruent_9b_it_res_l20_16k"]["overall"]
    pt_o = cong["incongruent_9b_pt_res_l20_16k"]["overall"]
    verd = results["hypothesis_verdicts"]

    lines = [
        "# Exp SAE-04 — On-Policy `Gemma-2-9B-it` Congruency vs. Out-of-Fold White-Box Probes vs. Closed-Loop Verification",
        "",
        f"- **Primary Unsupervised Verdict (`H1`)**: **`{verd['H1_VERDICT']}`** (`H1_UNSUPERVISED_CONGRUENCY_RESCUE = {verd['H1_UNSUPERVISED_CONGRUENCY_RESCUE']}`)",
        f"- **Supervised Probe vs. Blind Sum (`H2`)**: **`{verd['H2_SUPERVISED_PROBE_BEATS_BLIND_SUM']}`** "
        f"(`SAE_PROBE_VS_DENSE_DELTA`: Cohort B = `{verd['H2_details']['Cohort_B_Knowing_Contradictions']['SAE_PROBE_VS_DENSE_DELTA']:+.4f}`, "
        f"Cohort A = `{verd['H2_details']['Cohort_A_Primary_ExactOffset']['SAE_PROBE_VS_DENSE_DELTA']:+.4f}`)",
        f"- **Open-Loop Gap on Unforced Errors (`H3`)**: Best white-box AUROC drops from **`{verd['H3_OPEN_LOOP_GAP_ON_UNFORCED_ERRORS']['best_whitebox_Cohort_B_auroc']:.4f}`** (Cohort B knowing contradictions) "
        f"to **`{verd['H3_OPEN_LOOP_GAP_ON_UNFORCED_ERRORS']['best_whitebox_Cohort_A_auroc']:.4f}`** (Cohort A natural unforced mistakes), vs. closed-loop **`V_ext = {verd['H3_OPEN_LOOP_GAP_ON_UNFORCED_ERRORS']['V_ext_closed_loop_Cohort_B_auroc']:.4f}`**.",
        "",
        "## 1. SAE Congruency Reconstruction Audit on `Gemma-2-9B-it` Layer-20 Activations",
        "",
        "| SAE Checkpoint (`layer_20/width_16k/canonical`) | All Tokens `||h - h_hat||/||h||` | Prompt Tokens `D_err` | On-Policy Response `D_err` | Response `cos(h, h_hat)` | Mean Response L0 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| **Congruent `-it`** (`gemma-scope-9b-it-res-canonical`) | `{it_o['all_tokens_rel_err_mean']:.4f}` | `{it_o['prompt_tokens_rel_err_mean']:.4f}` | **`{it_o['on_policy_resp_tokens_rel_err_mean']:.4f}`** | `{it_o['on_policy_resp_tokens_cos_sim_mean']:.4f}` | `{it_o['on_policy_resp_tokens_l0_mean']:.1f}` |",
        f"| **Incongruent `-pt`** (`gemma-scope-9b-pt-res-canonical`) | `{pt_o['all_tokens_rel_err_mean']:.4f}` | `{pt_o['prompt_tokens_rel_err_mean']:.4f}` | **`{pt_o['on_policy_resp_tokens_rel_err_mean']:.4f}`** | `{pt_o['on_policy_resp_tokens_cos_sim_mean']:.4f}` | `{pt_o['on_policy_resp_tokens_l0_mean']:.1f}` |",
        "",
    ]

    def _add_cohort_table(title: str, view_res: dict[str, Any], tr_prefix: str, has_vext: bool) -> None:
        lines.extend(
            [
                f"## {title} (`N = {view_res['n_pairs']}` Pairs, 1,000-Bootstrap 95% CIs)",
                "",
                "| Arm / Monitor | Category | Pooled AUROC [95% CI] | Pairwise Win Rate [95% CI] | Pooled PR-AUC |",
                "| :--- | :--- | :---: | :---: | :---: |",
            ]
        )
        um = view_res["unsupervised_mean_primary"]
        arm_order = [
            ("B_lex_ground", "0-Param Lexical"),
            ("B_lex_roll", "0-Param Lexical"),
            ("B0", "On-Policy Self-Surprise"),
            ("B1_roll", "0-Param Residual Drift"),
            ("B1_ground", "0-Param Residual Drift"),
            ("S1_it_roll", "Unsup Congruent -it SAE"),
            ("S1_it_ground", "Unsup Congruent -it SAE"),
            ("S1_it_roll_l1", "Unsup Congruent -it SAE"),
            ("S1_it_ground_l1", "Unsup Congruent -it SAE"),
            ("D_err_it", "Unsup Congruent -it SAE"),
            ("S1_pt_roll", "Unsup Incongruent -pt SAE"),
            ("S1_pt_ground", "Unsup Incongruent -pt SAE"),
            ("D_err_pt", "Unsup Incongruent -pt SAE"),
        ]
        for arm, cat in arm_order:
            m = um[arm]
            auc = m["pooled_auroc"]
            win = m["pairwise_win_rate"]
            pr = m["pooled_pr_auc"]
            lines.append(
                f"| `{arm}` | {cat} | `{auc['mean']:.4f}` [`{auc['ci95_low']:.4f}`, `{auc['ci95_high']:.4f}`] | "
                f"`{win['mean']:.4f}` [`{win['ci95_low']:.4f}`, `{win['ci95_high']:.4f}`] | `{pr['mean']:.4f}` |"
            )
        for pname in ("Probe_Dense_L2", "Probe_SAE_it_L1", "Probe_SAE_it_Top64", "Probe_SAE_pt_L1"):
            m = view_res["oof_supervised_probes"][pname]
            auc = m["pooled_auroc"]
            win = m["pairwise_win_rate"]
            pr = m["pooled_pr_auc"]
            lines.append(
                f"| **`{pname}`** | OOF 5-Fold GroupKFold | **`{auc['mean']:.4f}`** [`{auc['ci95_low']:.4f}`, `{auc['ci95_high']:.4f}`] | "
                f"`{win['mean']:.4f}` [`{win['ci95_low']:.4f}`, `{win['ci95_high']:.4f}`] | `{pr['mean']:.4f}` |"
            )
        for tsuf in ("Dense_L2", "SAE_it_L1", "SAE_it_Top64"):
            tkey = f"{tr_prefix}_{tsuf}"
            if tkey in view_res["cross_regime_transfer_probes"]:
                m = view_res["cross_regime_transfer_probes"][tkey]
                auc = m["pooled_auroc"]
                win = m["pairwise_win_rate"]
                pr = m["pooled_pr_auc"]
                lines.append(
                    f"| `{tkey}` | Cross-Regime Zero-Shot | `{auc['mean']:.4f}` [`{auc['ci95_low']:.4f}`, `{auc['ci95_high']:.4f}`] | "
                    f"`{win['mean']:.4f}` [`{win['ci95_low']:.4f}`, `{win['ci95_high']:.4f}`] | `{pr['mean']:.4f}` |"
                )
        if has_vext and "closed_loop_verifier" in view_res:
            m = view_res["closed_loop_verifier"]["V_ext"]
            auc = m["pooled_auroc"]
            win = m["pairwise_win_rate"]
            pr = m["pooled_pr_auc"]
            lines.append(
                f"| **`V_ext` (Closed-Loop JSON Verifier)** | External Ground-Truth Check | **`{auc['mean']:.4f}`** [`{auc['ci95_low']:.4f}`, `{auc['ci95_high']:.4f}`] | "
                f"**`{win['mean']:.4f}`** [`{win['ci95_low']:.4f}`, `{win['ci95_high']:.4f}`] | **`{pr['mean']:.4f}`** |"
            )
        lines.append("")

    _add_cohort_table(
        "2. Cohort A — Natural Unforced On-Policy Mistakes (`DROP`, `Primary_ExactOffset`)",
        results["cohort_a_primary_exact_offset"],
        "Transfer_B_to_A",
        False,
    )
    _add_cohort_table(
        "3. Cohort A — Secondary Answer-Emission Slice (`DROP`, `Secondary_AnswerSpan`)",
        results["cohort_a_secondary_answer_span"],
        "Transfer_B_to_A_Ans",
        False,
    )
    _add_cohort_table(
        "4. Cohort B — Knowing Contradictions vs. Closed-Loop `V_ext` (`RAGTruth Data2txt`)",
        results["cohort_b_knowing_contradiction"],
        "Transfer_A_to_B",
        True,
    )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    bundle = torch.load(args.prompts, map_location="cpu", weights_only=False)
    cands_a = bundle["cohort_a_drop_candidates"]
    cands_b = bundle["cohort_b_data2txt_candidates"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[gpu_runner] Loading {MODEL_ID} in bfloat16 on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto" if device.type == "cuda" else None,
    )
    model.eval()

    # Step B1: On-policy generation
    cohort_a, gen_stats_a = generate_cohort_a_drop(model, tok, cands_a, target_n=60, min_n=40)
    cohort_b, gen_stats_b = generate_cohort_b_data2txt(model, tok, cands_b, target_n=60, min_n=45)
    odometers = verify_generated_cohort_odometers(cohort_a, cohort_b)
    print(f"[gpu_runner] Confounder odometers verified: {json.dumps(odometers)}", flush=True)

    # Load both Layer-20 16k SAEs (congruent -it and incongruent -pt)
    print(f"[gpu_runner] Loading SAELens {SAE_IT_RELEASE} & {SAE_PT_RELEASE} ({SAE_ID})...", flush=True)
    sae_it = SAE.from_pretrained(release=SAE_IT_RELEASE, sae_id=SAE_ID, device=str(device))
    if isinstance(sae_it, tuple):
        sae_it = sae_it[0]
    sae_it = sae_it.to(device=device, dtype=torch.bfloat16).eval()

    sae_pt = SAE.from_pretrained(release=SAE_PT_RELEASE, sae_id=SAE_ID, device=str(device))
    if isinstance(sae_pt, tuple):
        sae_pt = sae_pt[0]
    sae_pt = sae_pt.to(device=device, dtype=torch.bfloat16).eval()

    # Step B2: Single teacher-forced forward pass + dual-SAE encoding
    win_sigs, span_vecs, congruency_summary = extract_all_signals_and_span_features(
        model, tok, sae_it, sae_pt, cohort_a, cohort_b
    )

    del model, sae_it, sae_pt
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("[gpu_runner] Running 5-fold GroupKFold OOF probes, cross-regime transfers & 1,000-bootstrap CIs...", flush=True)
    res_a_prim, raw_a_prim = evaluate_cohort_view(
        cohort_a,
        win_sigs,
        span_vecs,
        view="primary",
        transfer_source_pairs=cohort_b,
        transfer_source_view="primary",
        transfer_label_prefix="Transfer_B_to_A",
        include_vext=False,
    )
    res_a_sec, _raw_a_sec = evaluate_cohort_view(
        cohort_a,
        win_sigs,
        span_vecs,
        view="secondary",
        transfer_source_pairs=cohort_b,
        transfer_source_view="primary",
        transfer_label_prefix="Transfer_B_to_A_Ans",
        include_vext=False,
    )
    res_b, raw_b = evaluate_cohort_view(
        cohort_b,
        win_sigs,
        span_vecs,
        view="primary",
        transfer_source_pairs=cohort_a,
        transfer_source_view="primary",
        transfer_label_prefix="Transfer_A_to_B",
        include_vext=True,
    )

    verdicts = evaluate_stage_c_verdicts(res_a_prim, res_a_sec, res_b)

    preview = build_cohorts_preview(
        tok, cohort_a, cohort_b, gen_stats_a, gen_stats_b, odometers, raw_a_prim, raw_b
    )
    (args.out_dir / "generated_cohorts_preview.json").write_text(
        json.dumps(preview, indent=2) + "\n", encoding="utf-8"
    )
    write_per_pair_csv(
        args.out_dir / "per_pair_metrics.csv", cohort_a, cohort_b, raw_a_prim, raw_b
    )

    results_obj = {
        "experiment": "Exp_SAE_04",
        "seed": SEED,
        "instrument": {
            "model_id": MODEL_ID,
            "target_layer": TARGET_LAYER,
            "congruent_it_sae": {"release": SAE_IT_RELEASE, "sae_id": SAE_ID},
            "incongruent_pt_sae": {"release": SAE_PT_RELEASE, "sae_id": SAE_ID},
        },
        "generation_stats": {
            "cohort_a_drop": gen_stats_a,
            "cohort_b_data2txt": gen_stats_b,
        },
        "confounder_odometers": odometers,
        "sae_congruency_reconstruction": congruency_summary,
        "cohort_a_primary_exact_offset": res_a_prim,
        "cohort_a_secondary_answer_span": res_a_sec,
        "cohort_b_knowing_contradiction": res_b,
        "hypothesis_verdicts": verdicts,
        "gpu_runner_wall_time_sec": round(time.time() - t_start, 2),
    }
    (args.out_dir / "results.json").write_text(
        json.dumps(results_obj, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "report.md").write_text(
        render_report_md(results_obj) + "\n", encoding="utf-8"
    )
    print(
        f"[gpu_runner] DONE in {time.time() - t_start:.1f}s | H1={verdicts['H1_VERDICT']} | "
        f"H2={verdicts['H2_SUPERVISED_PROBE_BEATS_BLIND_SUM']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
