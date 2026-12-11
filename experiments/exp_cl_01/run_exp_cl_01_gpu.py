#!/usr/bin/env python3
"""Exp CL-01 Stage B GPU Runner: Typed-Ledger Symbolic Verification & Calibrated Kalman-Gain Gating.

Evaluates `google/gemma-2-9b-it` (`bfloat16`, `SEED = 20261210`) across `240` passage-disjoint DROP items
(`Cal_40` + `Eval_Boundary_60` + `Eval_Unbiased_140` = `N_eval = 200`) with zero test-set peeking:
- `Arm 0`: Open-loop single-pass prose CoT (`T = 0.2`, `max_new_tokens = 96`)
- `Arm 1@K*`: Matched-budget open-loop prose CoT majority vote (`T = 0.7, top_p = 0.95`, `K = 1..max(10, K*)`,
  where `K*` is the smallest `K` with `total_gen_tokens(Arm 1@K*) >= max_closed_loop_gen_tokens`)
- `Arm 2a_1pass`: Single-ledger exact symbolic `y_exec` + schema-only repair (`0` noisy sensors)
- `Arm 2a_ens`: `m = 3` initial ledger pool `y_exec` majority vote (`0` extra turns unless `0/3` parse)
- `Arm 2b_1init` & `Arm 2b_3init`: Naive infinite-gain retry (`K_t = 1`) whenever ANY sensor fires
- `Arm 3`: Calibrated Kalman-gain gated loop (`R_ground, R_cover, tau*` fit strictly on `Cal_40` and frozen)
  with prior uncertainty `P_0` (`m = 3` disagreement + NLL spread) and Turn-1 stagnation covariance
  inflation (`P_1 <- 0.85`, decomposition reset at `T = 0.6` when answer repeats or Layer-20 cosine drift `< 0.02`).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from cl01_kalman_and_eval import (  # noqa: E402
    SEED,
    TAU_CANDIDATES,
    calibrate_kalman_params,
    evaluate_stage_c_verdict,
    exact_match,
    kalman_step,
    majority_vote_answers,
    max_f1,
    paired_bootstrap_em_diff,
    parse_prose_cot_answer,
    select_matched_budget_k_star,
    select_modal_initial_ledger,
    summarize_arm_metrics,
)
from cl01_verifiers import (  # noqa: E402
    build_ledger_revision_prompt,
    normalize_drop,
    run_all_sensors,
)


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def unwrap_chat_ids(enc: Any) -> list[int]:
    if isinstance(enc, list):
        return [int(x) for x in enc]
    if isinstance(enc, dict) or hasattr(enc, "keys"):
        return [int(x) for x in enc["input_ids"]]
    if hasattr(enc, "input_ids"):
        return [int(x) for x in enc.input_ids]
    raise TypeError(f"Unsupported chat template output: {type(enc)}")


def encode_user_prompt(tok: Any, user_content: str) -> list[int]:
    return unwrap_chat_ids(
        tok.apply_chat_template(
            [{"role": "user", "content": user_content}],
            tokenize=True,
            add_generation_prompt=True,
        )
    )


def project_ledger_final_answer(sensor_rep: dict[str, Any], fallback_ans: str = "") -> str:
    ex = sensor_rep["y_exec"]
    if not ex["exec_schema_err"] and normalize_drop(ex["exec_answer"]):
        return str(ex["exec_answer"])
    if normalize_drop(ex.get("claimed_answer", "")):
        return str(ex["claimed_answer"])
    return fallback_ans


def trim_generated_ids(gen_ids: list[int], stop_ids: set[int]) -> list[int]:
    """Trim generated token sequence right after first EOS / `<end_of_turn>` token for exact token counting."""
    out: list[int] = []
    for tid in gen_ids:
        out.append(int(tid))
        if int(tid) in stop_ids:
            break
    return out


@torch.no_grad()
def batched_generate_from_prompt_ids(
    model: Any,
    tok: Any,
    prompt_ids_list: list[list[int]],
    max_new_tokens: int,
    temperature: float,
    top_p: float = 0.95,
    micro_batch_size: int = 16,
    seed_offset: int = 0,
) -> list[dict[str, Any]]:
    """Length-sorted left-padded batched generation returning exact prompt/gen token counts and decoded text."""
    n = len(prompt_ids_list)
    if n == 0:
        return []

    device = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    eot_id = tok.convert_tokens_to_ids("<end_of_turn>")
    stop_ids: set[int] = {int(tok.eos_token_id)}
    if isinstance(eot_id, int) and eot_id >= 0:
        stop_ids.add(int(eot_id))
    eos_arg = sorted(stop_ids)

    order = sorted(range(n), key=lambda i: len(prompt_ids_list[i]))
    results: list[dict[str, Any] | None] = [None] * n

    for start in range(0, n, micro_batch_size):
        batch_indices = order[start : start + micro_batch_size]
        b_prompts = [prompt_ids_list[idx] for idx in batch_indices]
        max_p_len = max(len(p) for p in b_prompts)

        input_mat = torch.full((len(batch_indices), max_p_len), pad_id, dtype=torch.long, device=device)
        attn_mat = torch.zeros((len(batch_indices), max_p_len), dtype=torch.long, device=device)
        for row_i, p_ids in enumerate(b_prompts):
            plen = len(p_ids)
            input_mat[row_i, max_p_len - plen :] = torch.tensor(p_ids, dtype=torch.long, device=device)
            attn_mat[row_i, max_p_len - plen :] = 1

        torch.manual_seed(SEED + seed_offset + start)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED + seed_offset + start)

        do_sample = temperature > 1e-5
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_mat,
            "attention_mask": attn_mat,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": pad_id,
            "eos_token_id": eos_arg,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        out_mat = model.generate(**gen_kwargs)

        for row_i, orig_idx in enumerate(batch_indices):
            raw_gen = out_mat[row_i, max_p_len:].tolist()
            trimmed_gen = trim_generated_ids(raw_gen, stop_ids)
            # Decode without special tokens for clean text parsing
            clean_ids = [tid for tid in trimmed_gen if tid not in stop_ids and tid != pad_id]
            text = tok.decode(clean_ids, skip_special_tokens=True)
            results[orig_idx] = {
                "prompt_ids": prompt_ids_list[orig_idx],
                "gen_ids": trimmed_gen,
                "n_prompt_tokens": len(prompt_ids_list[orig_idx]),
                "n_gen_tokens": len(trimmed_gen),
                "text": text,
            }

        del input_mat, attn_mat, out_mat
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return [r for r in results if r is not None]


@torch.no_grad()
def extract_nll_and_layer20_mean(
    model: Any,
    tok: Any,
    prompt_ids_list: list[list[int]],
    gen_ids_list: list[list[int]],
    target_layer: int = 20,
    micro_batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Teacher-forced pass extracting response mean NLL (nats/tok) and mean Layer-20 residual vector."""
    n = len(prompt_ids_list)
    assert len(gen_ids_list) == n
    if n == 0:
        return []

    device = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    full_seqs = [p + (g if len(g) > 0 else [int(tok.eos_token_id)]) for p, g in zip(prompt_ids_list, gen_ids_list)]
    p_lens = [len(p) for p in prompt_ids_list]
    order = sorted(range(n), key=lambda i: len(full_seqs[i]))

    captured_h20: dict[str, torch.Tensor | None] = {"tensor": None}

    def _hook(_module: Any, _inp: Any, out: Any) -> None:
        h = out[0] if isinstance(out, tuple) else out
        captured_h20["tensor"] = h.detach()

    handle = model.model.layers[target_layer].register_forward_hook(_hook)
    results: list[dict[str, Any] | None] = [None] * n

    try:
        for start in range(0, n, micro_batch_size):
            b_idx = order[start : start + micro_batch_size]
            b_seqs = [full_seqs[i] for i in b_idx]
            max_len = max(len(s) for s in b_seqs)

            inp = torch.full((len(b_idx), max_len), pad_id, dtype=torch.long, device=device)
            attn = torch.zeros((len(b_idx), max_len), dtype=torch.long, device=device)
            for r_i, seq in enumerate(b_seqs):
                inp[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                attn[r_i, : len(seq)] = 1

            captured_h20["tensor"] = None
            out = model(input_ids=inp, attention_mask=attn, use_cache=False)
            logits = out.logits  # [B, S, V]
            h20 = captured_h20["tensor"]
            assert h20 is not None

            for r_i, orig_i in enumerate(b_idx):
                plen = p_lens[orig_i]
                tot_len = len(full_seqs[orig_i])
                r_start = max(1, plen)
                r_end = max(r_start + 1, tot_len)

                # Token log-probs predicting positions [r_start .. tot_len - 1]
                pred_logits = logits[r_i, r_start - 1 : r_end - 1, :].float()
                targets = inp[r_i, r_start:r_end]
                token_nlls = F.cross_entropy(pred_logits, targets, reduction="none")
                mean_nll = float(token_nlls.mean().item()) if token_nlls.numel() > 0 else 0.0

                h_slice = h20[r_i, plen:r_end, :].float()
                h_mean = h_slice.mean(dim=0).cpu().numpy()

                results[orig_i] = {
                    "mean_nll": mean_nll,
                    "h20_mean": h_mean,
                }

            captured_h20["tensor"] = None
            del inp, attn, out, logits, h20
    finally:
        handle.remove()

    return [r for r in results if r is not None]


def cosine_drift(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    na = float(np.linalg.norm(vec_a))
    nb = float(np.linalg.norm(vec_b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    cos_sim = float(np.dot(vec_a, vec_b) / (na * nb))
    return float(np.clip(1.0 - cos_sim, 0.0, 2.0))


def run_arm3_on_subset(
    items: list[dict[str, Any]],
    init_states: list[dict[str, Any]],
    r_params: dict[str, float],
    tau_star: float,
    model: Any,
    tok: Any,
    gen_cache: dict[tuple[str, int, float], dict[str, Any]] | None = None,
    seed_base: int = 50000,
) -> list[dict[str, Any]]:
    """Run 2-turn calibrated Kalman-gain gated loop on `items` using `(r_params, tau_star)`."""
    n = len(items)
    assert len(init_states) == n

    # Initialize per-item state from modal t=0 ledger (paying m=3 initial ledger token budget)
    states: list[dict[str, Any]] = []
    for i, (item, st0) in enumerate(zip(items, init_states)):
        k_mod = st0["modal_info"]["chosen_idx"]
        rep0 = st0["reports_3"][k_mod]
        gen0 = st0["gens_3"][k_mod]
        ans0 = project_ledger_final_answer(rep0)
        states.append(
            {
                "item_idx": i,
                "prompt_id": item["prompt_id"],
                "p0": st0["modal_info"]["p0"],
                "p_curr": st0["modal_info"]["p0"],
                "curr_raw_text": gen0["text"],
                "curr_rep": rep0,
                "t0_ans": ans0,
                "curr_ans": ans0,
                "h20_t0": st0["feats_3"][k_mod]["h20_mean"],
                "prompt_tokens": int(st0["sum3_prompt_tokens"]),
                "gen_tokens": int(st0["sum3_gen_tokens"]),
                "turns": [
                    {
                        "turn": 0,
                        "chosen_initial_idx": k_mod,
                        "disagreement_d0": st0["modal_info"]["disagreement_d0"],
                        "p0": st0["modal_info"]["p0"],
                        "raw_text": gen0["text"],
                        "exec_answer": ans0,
                        "exec_schema_err": rep0["y_exec"]["exec_schema_err"],
                        "exec_mismatch": rep0["y_exec"]["exec_mismatch"],
                        "ground_unverified": rep0["y_ground"]["ground_unverified"],
                        "cover_unaccounted": rep0["y_cover"]["cover_unaccounted"],
                    }
                ],
            }
        )

    # --- Turn 1 (t = 0 -> 1) ---
    turn1_indices: list[int] = []
    turn1_prompts_text: list[str] = []
    turn1_prompt_ids: list[list[int]] = []
    turn1_ksteps: dict[int, dict[str, Any]] = {}

    for i, (item, st) in enumerate(zip(items, states)):
        ks = kalman_step(
            p_t=st["p_curr"],
            sensor_report=st["curr_rep"],
            r_params=r_params,
            tau_star=tau_star,
            step_idx=0,
        )
        st["turns"][0]["kalman_decision"] = ks
        if ks["should_revise"]:
            rev_text = build_ledger_revision_prompt(
                passage=item["passage"],
                question=item["question"],
                prev_raw_output=st["curr_raw_text"],
                active_diagnostics=ks["clearing_diagnostics"],
                decomposition_reset=False,
            )
            turn1_indices.append(i)
            turn1_prompts_text.append(rev_text)
            turn1_prompt_ids.append(encode_user_prompt(tok, rev_text))
            turn1_ksteps[i] = ks

    if turn1_indices:
        # Check cache (used during Cal_40 tau grid sweep to avoid duplicate generations on identical prompts)
        uncached_pos: list[int] = []
        t1_outs: list[dict[str, Any] | None] = [None] * len(turn1_indices)
        for pos, idx_i in enumerate(turn1_indices):
            ck = (items[idx_i]["prompt_id"], 1, 0.2)
            full_key = (f"{ck[0]}::{turn1_prompts_text[pos]}", 1, 0.2)
            if gen_cache is not None and full_key in gen_cache:
                t1_outs[pos] = gen_cache[full_key]
            else:
                uncached_pos.append(pos)

        if uncached_pos:
            sub_pids = [turn1_prompt_ids[pos] for pos in uncached_pos]
            sub_gens = batched_generate_from_prompt_ids(
                model=model,
                tok=tok,
                prompt_ids_list=sub_pids,
                max_new_tokens=220,
                temperature=0.2,
                micro_batch_size=16,
                seed_offset=seed_base + 100,
            )
            sub_feats = extract_nll_and_layer20_mean(
                model=model,
                tok=tok,
                prompt_ids_list=sub_pids,
                gen_ids_list=[g["gen_ids"] for g in sub_gens],
                target_layer=20,
                micro_batch_size=8,
            )
            for pos, g, ft in zip(uncached_pos, sub_gens, sub_feats):
                idx_i = turn1_indices[pos]
                rep1 = run_all_sensors(items[idx_i]["passage"], items[idx_i]["question"], g["text"])
                packed = {"gen": g, "feat": ft, "rep": rep1}
                t1_outs[pos] = packed
                if gen_cache is not None:
                    full_key = (f"{items[idx_i]['prompt_id']}::{turn1_prompts_text[pos]}", 1, 0.2)
                    gen_cache[full_key] = packed

        for pos, idx_i in enumerate(turn1_indices):
            packed = t1_outs[pos]
            assert packed is not None
            g1 = packed["gen"]
            ft1 = packed["feat"]
            rep1 = packed["rep"]
            st = states[idx_i]
            ks0 = turn1_ksteps[idx_i]

            prev_ans = st["curr_ans"]
            ans1 = project_ledger_final_answer(rep1, fallback_ans=prev_ans)
            cdrift1 = cosine_drift(ft1["h20_mean"], st["h20_t0"])

            st["prev_ans_before_t1"] = prev_ans
            st["curr_raw_text"] = g1["text"]
            st["curr_rep"] = rep1
            st["curr_ans"] = ans1
            st["cos_drift_t1"] = cdrift1
            st["p_curr"] = ks0["p_next"]
            st["prompt_tokens"] += g1["n_prompt_tokens"]
            st["gen_tokens"] += g1["n_gen_tokens"]
            st["turns"].append(
                {
                    "turn": 1,
                    "raw_text": g1["text"],
                    "exec_answer": ans1,
                    "cos_drift_vs_t0": round(cdrift1, 6),
                    "exec_schema_err": rep1["y_exec"]["exec_schema_err"],
                    "exec_mismatch": rep1["y_exec"]["exec_mismatch"],
                    "ground_unverified": rep1["y_ground"]["ground_unverified"],
                    "cover_unaccounted": rep1["y_cover"]["cover_unaccounted"],
                }
            )

    # --- Turn 2 (t = 1 -> 2, ONLY among items that revised at Turn 1) ---
    turn2_low_indices: list[int] = []
    turn2_low_texts: list[str] = []
    turn2_low_pids: list[list[int]] = []

    turn2_reset_indices: list[int] = []
    turn2_reset_texts: list[str] = []
    turn2_reset_pids: list[list[int]] = []

    for idx_i in turn1_indices:
        item = items[idx_i]
        st = states[idx_i]
        ks1 = kalman_step(
            p_t=st["p_curr"],
            sensor_report=st["curr_rep"],
            r_params=r_params,
            tau_star=tau_star,
            step_idx=1,
            prev_exec_answer=st.get("prev_ans_before_t1", st["t0_ans"]),
            curr_exec_answer=st["curr_ans"],
            layer20_cosine_drift=st.get("cos_drift_t1"),
        )
        st["turns"][-1]["kalman_decision"] = ks1
        if ks1["should_revise"]:
            use_reset = bool(ks1["use_decomposition_reset"])
            rev2_text = build_ledger_revision_prompt(
                passage=item["passage"],
                question=item["question"],
                prev_raw_output=st["curr_raw_text"],
                active_diagnostics=ks1["clearing_diagnostics"],
                decomposition_reset=use_reset,
                prev_exec_answer=st["curr_ans"],
            )
            pids2 = encode_user_prompt(tok, rev2_text)
            if use_reset:
                turn2_reset_indices.append(idx_i)
                turn2_reset_texts.append(rev2_text)
                turn2_reset_pids.append(pids2)
            else:
                turn2_low_indices.append(idx_i)
                turn2_low_texts.append(rev2_text)
                turn2_low_pids.append(pids2)

    for temp_val, idxs2, texts2, pids2, s_off in (
        (0.2, turn2_low_indices, turn2_low_texts, turn2_low_pids, seed_base + 200),
        (0.6, turn2_reset_indices, turn2_reset_texts, turn2_reset_pids, seed_base + 300),
    ):
        if not idxs2:
            continue
        uncached2: list[int] = []
        t2_outs: list[dict[str, Any] | None] = [None] * len(idxs2)
        for pos, idx_i in enumerate(idxs2):
            fk = (f"{items[idx_i]['prompt_id']}::{texts2[pos]}", 2, temp_val)
            if gen_cache is not None and fk in gen_cache:
                t2_outs[pos] = gen_cache[fk]
            else:
                uncached2.append(pos)

        if uncached2:
            sub_gens2 = batched_generate_from_prompt_ids(
                model=model,
                tok=tok,
                prompt_ids_list=[pids2[pos] for pos in uncached2],
                max_new_tokens=220,
                temperature=temp_val,
                micro_batch_size=16,
                seed_offset=s_off,
            )
            for pos, g2 in zip(uncached2, sub_gens2):
                idx_i = idxs2[pos]
                rep2 = run_all_sensors(items[idx_i]["passage"], items[idx_i]["question"], g2["text"])
                packed2 = {"gen": g2, "rep": rep2}
                t2_outs[pos] = packed2
                if gen_cache is not None:
                    fk = (f"{items[idx_i]['prompt_id']}::{texts2[pos]}", 2, temp_val)
                    gen_cache[fk] = packed2

        for pos, idx_i in enumerate(idxs2):
            packed2 = t2_outs[pos]
            assert packed2 is not None
            g2 = packed2["gen"]
            rep2 = packed2["rep"]
            st = states[idx_i]
            ans2 = project_ledger_final_answer(rep2, fallback_ans=st["curr_ans"])
            st["curr_raw_text"] = g2["text"]
            st["curr_rep"] = rep2
            st["curr_ans"] = ans2
            st["prompt_tokens"] += g2["n_prompt_tokens"]
            st["gen_tokens"] += g2["n_gen_tokens"]
            st["turns"].append(
                {
                    "turn": 2,
                    "temperature": temp_val,
                    "raw_text": g2["text"],
                    "exec_answer": ans2,
                    "exec_schema_err": rep2["y_exec"]["exec_schema_err"],
                    "exec_mismatch": rep2["y_exec"]["exec_mismatch"],
                    "ground_unverified": rep2["y_ground"]["ground_unverified"],
                    "cover_unaccounted": rep2["y_cover"]["cover_unaccounted"],
                }
            )

    return states


def run_naive_retry_arm_on_subset(
    items: list[dict[str, Any]],
    init_states: list[dict[str, Any]],
    use_3init_modal: bool,
    schema_only: bool,
    model: Any,
    tok: Any,
    shared_gen_cache: dict[str, dict[str, Any]],
    seed_base: int,
) -> list[dict[str, Any]]:
    """Execute `Arm 2a_1pass` (`schema_only=True`) or `Arm 2b_{1init,3init}` (`schema_only=False`, `K_t=1`)."""
    n = len(items)
    states: list[dict[str, Any]] = []
    for i, (item, st0) in enumerate(zip(items, init_states)):
        k_start = st0["modal_info"]["chosen_idx"] if use_3init_modal else 0
        rep0 = st0["reports_3"][k_start]
        gen0 = st0["gens_3"][k_start]
        ans0 = project_ledger_final_answer(rep0)
        p_toks = st0["sum3_prompt_tokens"] if use_3init_modal else gen0["n_prompt_tokens"]
        g_toks = st0["sum3_gen_tokens"] if use_3init_modal else gen0["n_gen_tokens"]
        states.append(
            {
                "item_idx": i,
                "prompt_id": item["prompt_id"],
                "curr_raw_text": gen0["text"],
                "curr_rep": rep0,
                "t0_ans": ans0,
                "curr_ans": ans0,
                "prompt_tokens": int(p_toks),
                "gen_tokens": int(g_toks),
                "turns": [
                    {
                        "turn": 0,
                        "start_idx": k_start,
                        "raw_text": gen0["text"],
                        "exec_answer": ans0,
                        "exec_schema_err": rep0["y_exec"]["exec_schema_err"],
                        "ground_unverified": rep0["y_ground"]["ground_unverified"],
                        "cover_unaccounted": rep0["y_cover"]["cover_unaccounted"],
                    }
                ],
            }
        )

    for turn_num in (1, 2):
        active_indices: list[int] = []
        active_texts: list[str] = []
        active_pids: list[list[int]] = []

        for i, (item, st) in enumerate(zip(items, states)):
            if len(st["turns"]) != turn_num:
                continue
            rep = st["curr_rep"]
            diags: list[str] = []
            if rep["y_exec"]["exec_schema_err"] and rep["y_exec"]["diagnostic"]:
                diags.append(rep["y_exec"]["diagnostic"])
            if not schema_only:
                if rep["y_ground"]["ground_unverified"] and rep["y_ground"]["diagnostic"]:
                    diags.append(rep["y_ground"]["diagnostic"])
                if rep["y_cover"]["cover_unaccounted"] and rep["y_cover"]["diagnostic"]:
                    diags.append(rep["y_cover"]["diagnostic"])
            if diags:
                rev_txt = build_ledger_revision_prompt(
                    passage=item["passage"],
                    question=item["question"],
                    prev_raw_output=st["curr_raw_text"],
                    active_diagnostics=diags,
                    decomposition_reset=False,
                )
                active_indices.append(i)
                active_texts.append(rev_txt)
                active_pids.append(encode_user_prompt(tok, rev_txt))

        if not active_indices:
            break

        uncached_pos: list[int] = []
        turn_outs: list[dict[str, Any] | None] = [None] * len(active_indices)
        for pos, idx_i in enumerate(active_indices):
            ck = f"{items[idx_i]['prompt_id']}::T0.2::{active_texts[pos]}"
            if ck in shared_gen_cache:
                turn_outs[pos] = shared_gen_cache[ck]
            else:
                uncached_pos.append(pos)

        if uncached_pos:
            sub_gens = batched_generate_from_prompt_ids(
                model=model,
                tok=tok,
                prompt_ids_list=[active_pids[pos] for pos in uncached_pos],
                max_new_tokens=220,
                temperature=0.2,
                micro_batch_size=16,
                seed_offset=seed_base + turn_num * 1000,
            )
            for pos, g in zip(uncached_pos, sub_gens):
                idx_i = active_indices[pos]
                rep_next = run_all_sensors(items[idx_i]["passage"], items[idx_i]["question"], g["text"])
                packed = {"gen": g, "rep": rep_next}
                turn_outs[pos] = packed
                ck = f"{items[idx_i]['prompt_id']}::T0.2::{active_texts[pos]}"
                shared_gen_cache[ck] = packed

        for pos, idx_i in enumerate(active_indices):
            packed = turn_outs[pos]
            assert packed is not None
            g = packed["gen"]
            rep_next = packed["rep"]
            st = states[idx_i]
            ans_next = project_ledger_final_answer(rep_next, fallback_ans=st["curr_ans"])
            st["curr_raw_text"] = g["text"]
            st["curr_rep"] = rep_next
            st["curr_ans"] = ans_next
            st["prompt_tokens"] += g["n_prompt_tokens"]
            st["gen_tokens"] += g["n_gen_tokens"]
            st["turns"].append(
                {
                    "turn": turn_num,
                    "raw_text": g["text"],
                    "exec_answer": ans_next,
                    "exec_schema_err": rep_next["y_exec"]["exec_schema_err"],
                    "ground_unverified": rep_next["y_ground"]["ground_unverified"],
                    "cover_unaccounted": rep_next["y_cover"]["cover_unaccounted"],
                }
            )

    return states


def select_4_decoded_traces(
    eval_items: list[dict[str, Any]],
    arm0_preds: list[str],
    arm0_ems: list[int],
    arm2a1_states: list[dict[str, Any]],
    arm2b3_states: list[dict[str, Any]],
    arm3_states: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Select 4 full decoded multi-turn traces covering the required diagnostic phenomena."""
    selected: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    def _pack_trace(idx: int, category: str) -> dict[str, Any]:
        it = eval_items[idx]
        used_ids.add(it["prompt_id"])
        return {
            "trace_category": category,
            "prompt_id": it["prompt_id"],
            "split": it["split"],
            "answer_type": it["answer_type"],
            "question": it["question"],
            "passage": it["passage"],
            "gold_spans": it["gold_spans"],
            "arm0_prose_pred": arm0_preds[idx],
            "arm0_em": arm0_ems[idx],
            "arm2a_1pass_final": arm2a1_states[idx]["curr_ans"],
            "arm2b_3init_t0": arm2b3_states[idx]["t0_ans"],
            "arm2b_3init_final": arm2b3_states[idx]["curr_ans"],
            "arm2b_3init_turns": arm2b3_states[idx]["turns"],
            "arm3_t0": arm3_states[idx]["t0_ans"],
            "arm3_final": arm3_states[idx]["curr_ans"],
            "arm3_turns": arm3_states[idx]["turns"],
        }

    # 1. FAIL_0 -> PASS symbolic y_exec recovery on Eval_Boundary_60 (Exp SAE-04 Cohort A)
    for idx, it in enumerate(eval_items):
        if it["split"] != "Eval_Boundary_60":
            continue
        em_3 = exact_match(arm3_states[idx]["curr_ans"], it["gold_spans"])
        t0_mismatch = arm3_states[idx]["turns"][0].get("exec_mismatch", False)
        if arm0_ems[idx] == 0 and em_3 == 1 and t0_mismatch:
            selected.append(_pack_trace(idx, "1_CohortA_FAIL_to_PASS_y_exec_symbolic_override"))
            break
    if len(selected) < 1:
        for idx, it in enumerate(eval_items):
            if it["split"] == "Eval_Boundary_60" and arm0_ems[idx] == 0 and exact_match(arm3_states[idx]["curr_ans"], it["gold_spans"]) == 1:
                selected.append(_pack_trace(idx, "1_CohortA_FAIL_to_PASS_y_exec_recovery"))
                break

    # 2. PASS -> FAIL naive thrashing in Arm 2b_3init blocked by Arm 3 Kalman gain damping
    for idx, it in enumerate(eval_items):
        if it["prompt_id"] in used_ids:
            continue
        em_t0 = exact_match(arm2b3_states[idx]["t0_ans"], it["gold_spans"])
        em_2b3 = exact_match(arm2b3_states[idx]["curr_ans"], it["gold_spans"])
        em_3 = exact_match(arm3_states[idx]["curr_ans"], it["gold_spans"])
        damped = arm3_states[idx]["turns"][0].get("kalman_decision", {}).get("damped_alarm", False)
        if em_t0 == 1 and em_2b3 == 0 and em_3 == 1 and damped:
            selected.append(_pack_trace(idx, "2_PASS_to_FAIL_Arm2b_thrashing_blocked_by_Arm3_Kalman_damping"))
            break
    if len(selected) < 2:
        for idx, it in enumerate(eval_items):
            if it["prompt_id"] in used_ids:
                continue
            if exact_match(arm2b3_states[idx]["curr_ans"], it["gold_spans"]) == 0 and exact_match(arm3_states[idx]["curr_ans"], it["gold_spans"]) == 1:
                selected.append(_pack_trace(idx, "2_Arm2b_error_prevented_by_Arm3_Kalman_gating"))
                break

    # 3. True y_cover / y_ground multi-turn catch (t=0 FAIL -> revision turn -> final PASS)
    for idx, it in enumerate(eval_items):
        if it["prompt_id"] in used_ids:
            continue
        for arm_label, st_list in (("Arm3", arm3_states), ("Arm2b", arm2b3_states)):
            st = st_list[idx]
            if (
                len(st["turns"]) >= 2
                and exact_match(st["t0_ans"], it["gold_spans"]) == 0
                and exact_match(st["curr_ans"], it["gold_spans"]) == 1
                and not st["turns"][0]["exec_schema_err"]
            ):
                selected.append(_pack_trace(idx, f"3_True_y_ground_or_y_cover_multiturn_catch ({arm_label})"))
                break
        if len(selected) >= 3:
            break

    # 4. Stagnation covariance inflation (P_1 <- 0.85) or Cohort A multi-ledger resolution
    for idx, it in enumerate(eval_items):
        if it["prompt_id"] in used_ids:
            continue
        st3 = arm3_states[idx]
        has_infl = any(
            t.get("kalman_decision", {}).get("covariance_inflated", False) for t in st3["turns"]
        )
        if has_infl:
            selected.append(_pack_trace(idx, "4_Turn1_stagnation_covariance_inflation_reset"))
            break

    # Fill up to 4 traces deterministically if any rare bucket had 0 occurrences
    for idx, it in enumerate(eval_items):
        if len(selected) >= 4:
            break
        if it["prompt_id"] not in used_ids and arm0_ems[idx] == 0 and exact_match(arm3_states[idx]["curr_ans"], it["gold_spans"]) == 1:
            selected.append(_pack_trace(idx, f"4_Additional_unforced_error_recovery_{len(selected)+1}"))

    return selected[:4]


def render_report_md(results: dict[str, Any]) -> str:
    cal = results["calibration_fit"]
    k_match = results["matched_budget_lock"]
    s200 = results["eval_200_metrics"]
    sb60 = results["eval_boundary_60_metrics"]
    su140 = results["eval_unbiased_140_metrics"]
    verdict = results["stage_c_verdict"]

    arm_order = [
        ("Arm_0", "Arm 0 (Open-Loop 1-Pass Prose CoT)"),
        ("Arm_1_at_K_star", f"Arm 1@K*={k_match['k_star']} (Matched-Budget Prose Vote)"),
        ("Arm_2a_1pass", "Arm 2a_1pass (1-Init Exact Symbolic y_exec Only)"),
        ("Arm_2a_ens", "Arm 2a_ens (m=3 Pool Exact Symbolic y_exec Vote)"),
        ("Arm_2b_1init", "Arm 2b_1init (1-Init Naive All-Sensor Retry K=1)"),
        ("Arm_2b_3init", "Arm 2b_3init (m=3 Pool Naive All-Sensor Retry K=1)"),
        ("Arm_3", "Arm 3 (Calibrated Kalman-Gain Gated Loop)"),
    ]

    lines = [
        "# Exp CL-01 — Closed-Loop Typed-Ledger Symbolic Verification & Calibrated Kalman-Gain Gating",
        "",
        f"- **Primary Pre-Registered Verdict**: **`{verdict['primary_verdict']}`**",
        f"- **Backbone**: `{results['model_id']}` (`bfloat16`, `SEED = {results['seed']}`)",
        f"- **Calibrated on `Cal_40` ONLY (Frozen Before `N_eval = 200`)**: `R_exec = {cal['R_exec']}`, `R_schema = {cal['R_schema']}`, `R_ground = {cal['R_ground']}`, `R_cover = {cal['R_cover']}`, `tau* = {cal['tau_star']}`",
        f"- **Matched-Budget Lock (`Arm 1@K*`)**: `K* = {k_match['k_star']}` (`{k_match['arm1_gen_tokens_at_k_star']:,}` gen tokens >= heaviest closed-loop `{k_match['heaviest_closed_loop_arm']}` at `{k_match['max_closed_loop_gen_tokens']:,}` gen tokens)",
        "",
        "## 1. Primary Scorecard — `N_eval = 200` (`Eval_Boundary_60` + `Eval_Unbiased_140`)",
        "",
        "| Arm | Exact Match [95% CI] | Token F1 [95% CI] | Gen Tokens (Mean/Item) | `FAIL_0 -> PASS` Recovery | `PASS_0 -> FAIL` Thrashing | Within-Loop `t0 -> final` Thrash |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, label in arm_order:
        m = s200[key]
        em = m["em"]
        f1 = m["f1"]
        rec = m["fail0_to_pass_recovery"]
        thr = m["pass0_to_fail_thrashing"]
        wl = m.get("within_loop_t0_to_final")
        wl_str = (
            f"`{wl['loop_thrashed']}/{wl['total_t0_pass']}` (`{wl['loop_thrashing_rate']*100:.1f}%`)"
            if wl
            else "—"
        )
        lines.append(
            f"| **{label}** | **`{em['mean']*100:.2f}%`** [`{em['ci95_low']*100:.1f}%, {em['ci95_high']*100:.1f}%`] | "
            f"`{f1['mean']*100:.2f}%` [`{f1['ci95_low']*100:.1f}%, {f1['ci95_high']*100:.1f}%`] | "
            f"`{m['total_gen_tokens']:,}` (`{m['mean_gen_tokens_per_item']:.1f}`) | "
            f"`{rec['recovered']}/{rec['total_fail0']}` (`{rec['rate']*100:.1f}%`) | "
            f"`{thr['thrashed']}/{thr['total_pass0']}` (`{thr['rate']*100:.1f}%`) | {wl_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. Sub-Cohort Breakdown — `Eval_Boundary_60` (`Exp SAE-04` Cohort A) vs. `Eval_Unbiased_140`",
            "",
            "| Arm | `Eval_Boundary_60` EM [95% CI] | `Boundary_60` `FAIL_0->PASS` | `Boundary_60` `PASS_0->FAIL` | `Eval_Unbiased_140` EM [95% CI] | `Unbiased_140` `PASS_0->FAIL` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for key, label in arm_order:
        mb = sb60[key]
        mu = su140[key]
        lines.append(
            f"| **{label}** | **`{mb['em']['mean']*100:.2f}%`** [`{mb['em']['ci95_low']*100:.1f}%, {mb['em']['ci95_high']*100:.1f}%`] | "
            f"`{mb['fail0_to_pass_recovery']['recovered']}/{mb['fail0_to_pass_recovery']['total_fail0']}` (`{mb['fail0_to_pass_recovery']['rate']*100:.1f}%`) | "
            f"`{mb['pass0_to_fail_thrashing']['thrashed']}/{mb['pass0_to_fail_thrashing']['total_pass0']}` (`{mb['pass0_to_fail_thrashing']['rate']*100:.1f}%`) | "
            f"**`{mu['em']['mean']*100:.2f}%`** [`{mu['em']['ci95_low']*100:.1f}%, {mu['em']['ci95_high']*100:.1f}%`] | "
            f"`{mu['pass0_to_fail_thrashing']['thrashed']}/{mu['pass0_to_fail_thrashing']['total_pass0']}` (`{mu['pass0_to_fail_thrashing']['rate']*100:.1f}%`) |"
        )

    lines.extend(
        [
            "",
            "## 3. Open-Loop Majority-Vote Scaling Curve (`Arm 1`, `K = 1..K_max` on `N_eval = 200`)",
            "",
            "| `K` Rollouts | `N_eval = 200` EM | `Eval_Boundary_60` EM | `Eval_Unbiased_140` EM | Cumulative Generated Tokens |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in results["arm1_scaling_curve"]:
        mark = " *(K*)*" if row["k"] == k_match["k_star"] else ""
        lines.append(
            f"| `{row['k']}`{mark} | `{row['eval_200_em']*100:.2f}%` | `{row['boundary_60_em']*100:.2f}%` | "
            f"`{row['unbiased_140_em']*100:.2f}%` | `{row['eval_200_gen_tokens']:,}` |"
        )

    kg1 = verdict["kill_gate_1_verifier_beats_matched_sampling"]
    kg2 = verdict["kill_gate_2_kalman_beats_naive_and_symbolic_only"]
    lines.extend(
        [
            "",
            "## 4. Pre-Registered Verdict Gates",
            "",
            f"- **Kill Gate 1 (Closed-Loop Symbolic Verifier vs. Matched-Budget Sampling)**: **`{'PASS' if kg1['passed'] else 'FAIL'}`** — Best closed-loop arm `{kg1['best_closed_loop_arm_eval200']}` (`{kg1['best_closed_loop_em_eval200']*100:.2f}%`) minus `Arm 1@K*` (`{kg1['arm1_k_star_em_eval200']*100:.2f}%`) = **`{kg1['lift_over_arm1_k_star_eval200']*100:+.2f}%`** (gate `>= +5.00%`); `Eval_Boundary_60` lift over `Arm 0` = **`{kg1['lift_over_arm0_boundary60']*100:+.2f}%`** (gate `>= +10.00%`).",
            f"- **Kill Gate 2 (Kalman Gain Gating vs. Naive Retry & Symbolic-Only Floor)**: **`{'PASS' if kg2['passed'] else 'FAIL'}`** — `Arm 3` (`{kg2['arm3_em_eval200']*100:.2f}%`) minus `Arm 2b_3init` (`{kg2['arm2b_3init_em_eval200']*100:.2f}%`) = **`{kg2['arm3_minus_arm2b_3init_em']*100:+.2f}%`** (gate `>= +3.00%`, lower thrashing=`{kg2['lower_thrashing_than_arm2b_3init']}`); `Arm 3` minus `Arm 2a_ens` (`{kg2['arm2a_ens_em_eval200']*100:.2f}%`) = **`{kg2['arm3_minus_arm2a_ens_em']*100:+.2f}%`** (gate `>= +1.50%`).",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(SEED)

    bundle = torch.load(args.dataset, weights_only=False)
    cal_items: list[dict[str, Any]] = bundle["cal_40"]
    b60_items: list[dict[str, Any]] = bundle["eval_boundary_60"]
    u140_items: list[dict[str, Any]] = bundle["eval_unbiased_140"]
    eval_items: list[dict[str, Any]] = b60_items + u140_items
    all_items: list[dict[str, Any]] = cal_items + eval_items
    assert len(cal_items) == 40 and len(b60_items) == 60 and len(u140_items) == 140

    model_id = str(bundle.get("model_id", "google/gemma-2-9b-it"))
    print(f"[cl01_gpu] Loading tokenizer & model `{model_id}` in bfloat16...", flush=True)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="eager",
    )
    model.eval()
    print(
        f"[cl01_gpu] Model loaded in {time.time() - t_start:.1f}s | VRAM={torch.cuda.memory_allocated() / (1024**3):.2f} GiB",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 1: Arm 0 — Open-Loop Single-Pass Prose CoT (T = 0.2, max_new = 96)
    # ------------------------------------------------------------------
    t_s1 = time.time()
    arm0_outs = batched_generate_from_prompt_ids(
        model=model,
        tok=tok,
        prompt_ids_list=[it["prose_prompt_ids"] for it in all_items],
        max_new_tokens=96,
        temperature=0.2,
        micro_batch_size=24,
        seed_offset=1000,
    )
    eval_arm0_outs = arm0_outs[40:]
    eval_arm0_preds = [parse_prose_cot_answer(g["text"]) for g in eval_arm0_outs]
    eval_arm0_ems = [exact_match(p, it["gold_spans"]) for p, it in zip(eval_arm0_preds, eval_items)]
    eval_arm0_f1s = [max_f1(p, it["gold_spans"]) for p, it in zip(eval_arm0_preds, eval_items)]
    print(
        f"[cl01_gpu] Step 1 Arm 0 done in {time.time() - t_s1:.1f}s | "
        f"Eval200 EM={np.mean(eval_arm0_ems)*100:.2f}% | Boundary60 EM={np.mean(eval_arm0_ems[:60])*100:.2f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 2: Initial Typed-Ledger Proposal Pool (t = 0, m = 3: 1x T=0.2 + 2x T=0.7)
    # ------------------------------------------------------------------
    t_s2 = time.time()
    ledger_pids_all = [it["ledger_prompt_ids"] for it in all_items]
    l0_primary = batched_generate_from_prompt_ids(
        model=model,
        tok=tok,
        prompt_ids_list=ledger_pids_all,
        max_new_tokens=220,
        temperature=0.2,
        micro_batch_size=16,
        seed_offset=2000,
    )
    l0_probe1 = batched_generate_from_prompt_ids(
        model=model,
        tok=tok,
        prompt_ids_list=ledger_pids_all,
        max_new_tokens=220,
        temperature=0.7,
        micro_batch_size=16,
        seed_offset=3000,
    )
    l0_probe2 = batched_generate_from_prompt_ids(
        model=model,
        tok=tok,
        prompt_ids_list=ledger_pids_all,
        max_new_tokens=220,
        temperature=0.7,
        micro_batch_size=16,
        seed_offset=4000,
    )
    torch.cuda.empty_cache()

    flat_pids = ledger_pids_all * 3
    flat_gids = [g["gen_ids"] for g in l0_primary] + [g["gen_ids"] for g in l0_probe1] + [g["gen_ids"] for g in l0_probe2]
    flat_feats = extract_nll_and_layer20_mean(
        model=model,
        tok=tok,
        prompt_ids_list=flat_pids,
        gen_ids_list=flat_gids,
        target_layer=20,
        micro_batch_size=8,
    )
    feats_0 = flat_feats[:240]
    feats_1 = flat_feats[240:480]
    feats_2 = flat_feats[480:]

    init_states_all: list[dict[str, Any]] = []
    for idx, it in enumerate(all_items):
        gens_3 = [l0_primary[idx], l0_probe1[idx], l0_probe2[idx]]
        f_3 = [feats_0[idx], feats_1[idx], feats_2[idx]]
        reps_3 = [run_all_sensors(it["passage"], it["question"], g["text"]) for g in gens_3]
        modal_info = select_modal_initial_ledger(reps_3, [f["mean_nll"] for f in f_3])
        init_states_all.append(
            {
                "gens_3": gens_3,
                "feats_3": f_3,
                "reports_3": reps_3,
                "modal_info": modal_info,
                "sum3_prompt_tokens": sum(g["n_prompt_tokens"] for g in gens_3),
                "sum3_gen_tokens": sum(g["n_gen_tokens"] for g in gens_3),
            }
        )

    cal_init_states = init_states_all[:40]
    eval_init_states = init_states_all[40:]
    schema_valid_rate = np.mean(
        [not st["reports_3"][0]["y_exec"]["exec_schema_err"] for st in eval_init_states]
    )
    print(
        f"[cl01_gpu] Step 2 Initial m=3 ledgers + Layer-20 NLL/residuals done in {time.time() - t_s2:.1f}s | "
        f"L0^(0) parse/schema-valid={schema_valid_rate*100:.1f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 3: Closed-Loop Arms 2a_1pass, 2a_ens, 2b_1init, 2b_3init on N_eval = 200
    # ------------------------------------------------------------------
    t_s3 = time.time()
    shared_lowtemp_cache: dict[str, dict[str, Any]] = {}

    arm2a1_eval_states = run_naive_retry_arm_on_subset(
        items=eval_items,
        init_states=eval_init_states,
        use_3init_modal=False,
        schema_only=True,
        model=model,
        tok=tok,
        shared_gen_cache=shared_lowtemp_cache,
        seed_base=10000,
    )

    # Arm 2a_ens: majority vote over m=3 initial y_exec answers (+ Arm 2a_1pass fallback ONLY if 0/3 parsed)
    arm2a_ens_preds: list[str] = []
    arm2a_ens_prompt_toks = 0
    arm2a_ens_gen_toks = 0
    for idx, st0 in enumerate(eval_init_states):
        if st0["modal_info"]["n_valid_initial_ledgers"] >= 1:
            arm2a_ens_preds.append(st0["modal_info"]["modal_exec_answer"])
            arm2a_ens_prompt_toks += st0["sum3_prompt_tokens"]
            arm2a_ens_gen_toks += st0["sum3_gen_tokens"]
        else:
            arm2a_ens_preds.append(arm2a1_eval_states[idx]["curr_ans"])
            extra_p = arm2a1_eval_states[idx]["prompt_tokens"] - st0["gens_3"][0]["n_prompt_tokens"]
            extra_g = arm2a1_eval_states[idx]["gen_tokens"] - st0["gens_3"][0]["n_gen_tokens"]
            arm2a_ens_prompt_toks += st0["sum3_prompt_tokens"] + max(0, extra_p)
            arm2a_ens_gen_toks += st0["sum3_gen_tokens"] + max(0, extra_g)

    arm2b1_eval_states = run_naive_retry_arm_on_subset(
        items=eval_items,
        init_states=eval_init_states,
        use_3init_modal=False,
        schema_only=False,
        model=model,
        tok=tok,
        shared_gen_cache=shared_lowtemp_cache,
        seed_base=20000,
    )
    arm2b3_eval_states = run_naive_retry_arm_on_subset(
        items=eval_items,
        init_states=eval_init_states,
        use_3init_modal=True,
        schema_only=False,
        model=model,
        tok=tok,
        shared_gen_cache=shared_lowtemp_cache,
        seed_base=30000,
    )
    print(f"[cl01_gpu] Step 3 Arms 2a & 2b done in {time.time() - t_s3:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # STEP 4: Calibrate (R_ground, R_cover, tau*) Strictly on Cal_40, Freeze, Then Run Arm 3
    # ------------------------------------------------------------------
    t_s4 = time.time()
    cal_t0_records: list[dict[str, Any]] = []
    for it, st0 in zip(cal_items, cal_init_states):
        for k in range(3):
            rep_k = st0["reports_3"][k]
            ans_k = project_ledger_final_answer(rep_k)
            is_ok = exact_match(ans_k, it["gold_spans"]) == 1
            cal_t0_records.append(
                {
                    "prompt_id": it["prompt_id"],
                    "sample_k": k,
                    "is_correct_t0": is_ok,
                    "exec_schema_err": rep_k["y_exec"]["exec_schema_err"],
                    "ground_unverified": rep_k["y_ground"]["ground_unverified"],
                    "cover_unaccounted": rep_k["y_cover"]["cover_unaccounted"],
                }
            )

    init_noise = calibrate_kalman_params(cal_t0_records)
    cal_gen_cache: dict[tuple[str, int, float], dict[str, Any]] = {}
    cal_tau_em: dict[float, list[int]] = {}
    cal_tau_toks: dict[float, int] = {}

    for tau_cand in TAU_CANDIDATES:
        cal_states_tau = run_arm3_on_subset(
            items=cal_items,
            init_states=cal_init_states,
            r_params=init_noise,
            tau_star=float(tau_cand),
            model=model,
            tok=tok,
            gen_cache=cal_gen_cache,
            seed_base=40000,
        )
        cal_tau_em[float(tau_cand)] = [
            exact_match(st["curr_ans"], it["gold_spans"])
            for st, it in zip(cal_states_tau, cal_items)
        ]
        cal_tau_toks[float(tau_cand)] = sum(st["gen_tokens"] for st in cal_states_tau)

    frozen_cal = calibrate_kalman_params(
        cal_t0_records=cal_t0_records,
        cal_tau_em_by_tau=cal_tau_em,
        cal_tau_tokens_by_tau=cal_tau_toks,
    )
    (args.out_dir / "calibration_fit.json").write_text(
        json.dumps(frozen_cal, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[cl01_gpu] Frozen Cal_40 fit: R_ground={frozen_cal['R_ground']}, "
        f"R_cover={frozen_cal['R_cover']}, tau*={frozen_cal['tau_star']}",
        flush=True,
    )

    arm3_eval_states = run_arm3_on_subset(
        items=eval_items,
        init_states=eval_init_states,
        r_params=frozen_cal,
        tau_star=float(frozen_cal["tau_star"]),
        model=model,
        tok=tok,
        gen_cache=None,
        seed_base=50000,
    )
    print(f"[cl01_gpu] Step 4 Cal_40 fit + Arm 3 Eval200 done in {time.time() - t_s4:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # STEP 5: Arm 1 — Open-Loop Prose Majority Vote (K = 1..max(10, K*))
    # ------------------------------------------------------------------
    t_s5 = time.time()
    cl_gen_budgets_200 = {
        "Arm_2a_1pass": sum(st["gen_tokens"] for st in arm2a1_eval_states),
        "Arm_2a_ens": arm2a_ens_gen_toks,
        "Arm_2b_1init": sum(st["gen_tokens"] for st in arm2b1_eval_states),
        "Arm_2b_3init": sum(st["gen_tokens"] for st in arm2b3_eval_states),
        "Arm_3": sum(st["gen_tokens"] for st in arm3_eval_states),
    }
    max_cl_gen_200 = max(cl_gen_budgets_200.values())

    eval_prose_pids = [it["prose_prompt_ids"] for it in eval_items]
    arm1_rollouts_by_k: list[list[dict[str, Any]]] = []
    cum_arm1_gen = 0
    k_curr = 0
    k_hard_cap = 24

    while k_curr < 10 or (cum_arm1_gen < max_cl_gen_200 and k_curr < k_hard_cap):
        k_curr += 1
        k_outs = batched_generate_from_prompt_ids(
            model=model,
            tok=tok,
            prompt_ids_list=eval_prose_pids,
            max_new_tokens=96,
            temperature=0.7,
            top_p=0.95,
            micro_batch_size=24,
            seed_offset=60000 + k_curr * 500,
        )
        for g in k_outs:
            g["parsed_ans"] = parse_prose_cot_answer(g["text"])
        arm1_rollouts_by_k.append(k_outs)
        cum_arm1_gen += sum(g["n_gen_tokens"] for g in k_outs)

    arm1_cum_gen_by_k: dict[int, int] = {}
    arm1_cum_prompt_by_k: dict[int, int] = {}
    arm1_scaling_curve: list[dict[str, Any]] = []
    running_gen = 0
    running_prompt = 0

    for k_val in range(1, k_curr + 1):
        running_gen += sum(g["n_gen_tokens"] for g in arm1_rollouts_by_k[k_val - 1])
        running_prompt += sum(g["n_prompt_tokens"] for g in arm1_rollouts_by_k[k_val - 1])
        arm1_cum_gen_by_k[k_val] = running_gen
        arm1_cum_prompt_by_k[k_val] = running_prompt

        voted_k = [
            majority_vote_answers([arm1_rollouts_by_k[r][i]["parsed_ans"] for r in range(k_val)])
            for i in range(len(eval_items))
        ]
        ems_k = [exact_match(p, it["gold_spans"]) for p, it in zip(voted_k, eval_items)]
        arm1_scaling_curve.append(
            {
                "k": k_val,
                "eval_200_em": round(float(np.mean(ems_k)), 6),
                "boundary_60_em": round(float(np.mean(ems_k[:60])), 6),
                "unbiased_140_em": round(float(np.mean(ems_k[60:])), 6),
                "eval_200_gen_tokens": running_gen,
                "eval_200_prompt_tokens": running_prompt,
            }
        )

    matched_lock = select_matched_budget_k_star(arm1_cum_gen_by_k, cl_gen_budgets_200)
    k_star = int(matched_lock["k_star"])
    print(
        f"[cl01_gpu] Step 5 Arm 1 sampled up to K={k_curr} in {time.time() - t_s5:.1f}s | "
        f"Locked K*={k_star} ({matched_lock['arm1_gen_tokens_at_k_star']:,} >= {max_cl_gen_200:,})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 6: Stage C Scoring, Bootstrap CIs, Verdicts & Artifact Export
    # ------------------------------------------------------------------
    arm1_kstar_preds = [
        majority_vote_answers([arm1_rollouts_by_k[r][i]["parsed_ans"] for r in range(k_star)])
        for i in range(len(eval_items))
    ]

    arm_preds_200: dict[str, list[str]] = {
        "Arm_0": eval_arm0_preds,
        "Arm_1_at_K_star": arm1_kstar_preds,
        "Arm_2a_1pass": [st["curr_ans"] for st in arm2a1_eval_states],
        "Arm_2a_ens": arm2a_ens_preds,
        "Arm_2b_1init": [st["curr_ans"] for st in arm2b1_eval_states],
        "Arm_2b_3init": [st["curr_ans"] for st in arm2b3_eval_states],
        "Arm_3": [st["curr_ans"] for st in arm3_eval_states],
    }

    arm_t0_preds_200: dict[str, list[str] | None] = {
        "Arm_0": None,
        "Arm_1_at_K_star": None,
        "Arm_2a_1pass": [st["t0_ans"] for st in arm2a1_eval_states],
        "Arm_2a_ens": None,
        "Arm_2b_1init": [st["t0_ans"] for st in arm2b1_eval_states],
        "Arm_2b_3init": [st["t0_ans"] for st in arm2b3_eval_states],
        "Arm_3": [st["t0_ans"] for st in arm3_eval_states],
    }

    def _per_item_tok_pairs(arm_key: str) -> list[tuple[int, int]]:
        if arm_key == "Arm_0":
            return [(g["n_prompt_tokens"], g["n_gen_tokens"]) for g in eval_arm0_outs]
        if arm_key == "Arm_1_at_K_star":
            return [
                (
                    sum(arm1_rollouts_by_k[r][i]["n_prompt_tokens"] for r in range(k_star)),
                    sum(arm1_rollouts_by_k[r][i]["n_gen_tokens"] for r in range(k_star)),
                )
                for i in range(len(eval_items))
            ]
        if arm_key == "Arm_2a_1pass":
            return [(st["prompt_tokens"], st["gen_tokens"]) for st in arm2a1_eval_states]
        if arm_key == "Arm_2a_ens":
            out_pairs: list[tuple[int, int]] = []
            for idx, st0 in enumerate(eval_init_states):
                if st0["modal_info"]["n_valid_initial_ledgers"] >= 1:
                    out_pairs.append((st0["sum3_prompt_tokens"], st0["sum3_gen_tokens"]))
                else:
                    ep = max(0, arm2a1_eval_states[idx]["prompt_tokens"] - st0["gens_3"][0]["n_prompt_tokens"])
                    eg = max(0, arm2a1_eval_states[idx]["gen_tokens"] - st0["gens_3"][0]["n_gen_tokens"])
                    out_pairs.append((st0["sum3_prompt_tokens"] + ep, st0["sum3_gen_tokens"] + eg))
            return out_pairs
        if arm_key == "Arm_2b_1init":
            return [(st["prompt_tokens"], st["gen_tokens"]) for st in arm2b1_eval_states]
        if arm_key == "Arm_2b_3init":
            return [(st["prompt_tokens"], st["gen_tokens"]) for st in arm2b3_eval_states]
        if arm_key == "Arm_3":
            return [(st["prompt_tokens"], st["gen_tokens"]) for st in arm3_eval_states]
        raise KeyError(arm_key)

    def _score_slice(sl: slice) -> dict[str, dict[str, Any]]:
        sub_items = eval_items[sl]
        sub_a0_em = eval_arm0_ems[sl]
        summaries: dict[str, dict[str, Any]] = {}
        for akey, preds in arm_preds_200.items():
            sub_preds = preds[sl]
            ems = [exact_match(p, it["gold_spans"]) for p, it in zip(sub_preds, sub_items)]
            f1s = [max_f1(p, it["gold_spans"]) for p, it in zip(sub_preds, sub_items)]
            tok_pairs = _per_item_tok_pairs(akey)[sl]
            p_sum = sum(t[0] for t in tok_pairs)
            g_sum = sum(t[1] for t in tok_pairs)
            t0_p = arm_t0_preds_200[akey]
            t0_ems = (
                [exact_match(p, it["gold_spans"]) for p, it in zip(t0_p[sl], sub_items)]
                if t0_p is not None
                else None
            )
            summaries[akey] = summarize_arm_metrics(
                em_list=ems,
                f1_list=f1s,
                arm0_em_list=sub_a0_em,
                prompt_tokens=p_sum,
                gen_tokens=g_sum,
                t0_init_em_list=t0_ems,
            )
        return summaries

    eval200_summaries = _score_slice(slice(0, 200))
    b60_summaries = _score_slice(slice(0, 60))
    u140_summaries = _score_slice(slice(60, 200))

    # Assert Gate A4 budget invariant on live Stage B numbers
    assert (
        eval200_summaries["Arm_1_at_K_star"]["total_gen_tokens"]
        >= max(eval200_summaries[k]["total_gen_tokens"] for k in ("Arm_2a_1pass", "Arm_2a_ens", "Arm_2b_1init", "Arm_2b_3init", "Arm_3"))
    )

    em_vectors_200 = {
        akey: [exact_match(p, it["gold_spans"]) for p, it in zip(preds, eval_items)]
        for akey, preds in arm_preds_200.items()
    }
    em_vectors_b60 = {akey: vec[:60] for akey, vec in em_vectors_200.items()}

    paired_diffs = {
        "eval_200": {
            "Arm_3_minus_Arm_1_at_K_star": paired_bootstrap_em_diff(em_vectors_200["Arm_3"], em_vectors_200["Arm_1_at_K_star"]),
            "Arm_2a_ens_minus_Arm_1_at_K_star": paired_bootstrap_em_diff(em_vectors_200["Arm_2a_ens"], em_vectors_200["Arm_1_at_K_star"]),
            "Arm_2a_1pass_minus_Arm_1_at_K_star": paired_bootstrap_em_diff(em_vectors_200["Arm_2a_1pass"], em_vectors_200["Arm_1_at_K_star"]),
            "Arm_3_minus_Arm_2b_3init": paired_bootstrap_em_diff(em_vectors_200["Arm_3"], em_vectors_200["Arm_2b_3init"]),
            "Arm_3_minus_Arm_2a_ens": paired_bootstrap_em_diff(em_vectors_200["Arm_3"], em_vectors_200["Arm_2a_ens"]),
            "Arm_3_minus_Arm_0": paired_bootstrap_em_diff(em_vectors_200["Arm_3"], em_vectors_200["Arm_0"]),
        },
        "eval_boundary_60": {
            "Arm_3_minus_Arm_0": paired_bootstrap_em_diff(em_vectors_b60["Arm_3"], em_vectors_b60["Arm_0"]),
            "Arm_2a_ens_minus_Arm_0": paired_bootstrap_em_diff(em_vectors_b60["Arm_2a_ens"], em_vectors_b60["Arm_0"]),
            "Arm_3_minus_Arm_1_at_K_star": paired_bootstrap_em_diff(em_vectors_b60["Arm_3"], em_vectors_b60["Arm_1_at_K_star"]),
            "Arm_3_minus_Arm_2b_3init": paired_bootstrap_em_diff(em_vectors_b60["Arm_3"], em_vectors_b60["Arm_2b_3init"]),
        },
    }

    verdict = evaluate_stage_c_verdict(eval200_summaries, b60_summaries)

    # Export per_item_metrics.csv across N_eval = 200
    csv_fields = [
        "prompt_id",
        "split",
        "answer_type",
        "gold_norm",
        "p0_prior",
        "disagreement_d0",
        "arm0_pred",
        "arm0_em",
        "arm1_kstar_pred",
        "arm1_kstar_em",
        "arm2a_1pass_pred",
        "arm2a_1pass_em",
        "arm2a_ens_pred",
        "arm2a_ens_em",
        "arm2b_1init_pred",
        "arm2b_1init_em",
        "arm2b_3init_t0_pred",
        "arm2b_3init_pred",
        "arm2b_3init_em",
        "arm2b_3init_turns",
        "arm3_t0_pred",
        "arm3_pred",
        "arm3_em",
        "arm3_turns",
        "arm3_damped_t0",
        "arm3_cov_inflated",
    ]
    with (args.out_dir / "per_item_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for i, it in enumerate(eval_items):
            st0 = eval_init_states[i]
            st3 = arm3_eval_states[i]
            st2b3 = arm2b3_eval_states[i]
            writer.writerow(
                {
                    "prompt_id": it["prompt_id"],
                    "split": it["split"],
                    "answer_type": it["answer_type"],
                    "gold_norm": it["gold_norm"],
                    "p0_prior": st0["modal_info"]["p0"],
                    "disagreement_d0": st0["modal_info"]["disagreement_d0"],
                    "arm0_pred": arm_preds_200["Arm_0"][i],
                    "arm0_em": em_vectors_200["Arm_0"][i],
                    "arm1_kstar_pred": arm_preds_200["Arm_1_at_K_star"][i],
                    "arm1_kstar_em": em_vectors_200["Arm_1_at_K_star"][i],
                    "arm2a_1pass_pred": arm_preds_200["Arm_2a_1pass"][i],
                    "arm2a_1pass_em": em_vectors_200["Arm_2a_1pass"][i],
                    "arm2a_ens_pred": arm_preds_200["Arm_2a_ens"][i],
                    "arm2a_ens_em": em_vectors_200["Arm_2a_ens"][i],
                    "arm2b_1init_pred": arm_preds_200["Arm_2b_1init"][i],
                    "arm2b_1init_em": em_vectors_200["Arm_2b_1init"][i],
                    "arm2b_3init_t0_pred": st2b3["t0_ans"],
                    "arm2b_3init_pred": arm_preds_200["Arm_2b_3init"][i],
                    "arm2b_3init_em": em_vectors_200["Arm_2b_3init"][i],
                    "arm2b_3init_turns": len(st2b3["turns"]) - 1,
                    "arm3_t0_pred": st3["t0_ans"],
                    "arm3_pred": arm_preds_200["Arm_3"][i],
                    "arm3_em": em_vectors_200["Arm_3"][i],
                    "arm3_turns": len(st3["turns"]) - 1,
                    "arm3_damped_t0": bool(
                        st3["turns"][0].get("kalman_decision", {}).get("damped_alarm", False)
                    ),
                    "arm3_cov_inflated": any(
                        t.get("kalman_decision", {}).get("covariance_inflated", False)
                        for t in st3["turns"]
                    ),
                }
            )

    decoded_4 = select_4_decoded_traces(
        eval_items=eval_items,
        arm0_preds=eval_arm0_preds,
        arm0_ems=eval_arm0_ems,
        arm2a1_states=arm2a1_eval_states,
        arm2b3_states=arm2b3_eval_states,
        arm3_states=arm3_eval_states,
    )
    (args.out_dir / "decoded_closed_loop_traces.json").write_text(
        json.dumps(decoded_4, indent=2) + "\n", encoding="utf-8"
    )

    arm3_loop_diagnostics = {
        "n_eval_items": len(eval_items),
        "t0_any_alarm_count": sum(
            1 for st in arm3_eval_states if st["turns"][0].get("kalman_decision", {}).get("active_sensors")
        ),
        "t0_damped_count": sum(
            1 for st in arm3_eval_states if st["turns"][0].get("kalman_decision", {}).get("damped_alarm")
        ),
        "turn1_executed_count": sum(1 for st in arm3_eval_states if len(st["turns"]) >= 2),
        "turn2_executed_count": sum(1 for st in arm3_eval_states if len(st["turns"]) >= 3),
        "turn1_stagnation_covariance_inflated_count": sum(
            1
            for st in arm3_eval_states
            if any(t.get("kalman_decision", {}).get("covariance_inflated") for t in st["turns"])
        ),
        "arm2b_3init_turn1_executed_count": sum(1 for st in arm2b3_eval_states if len(st["turns"]) >= 2),
        "arm2b_3init_turn2_executed_count": sum(1 for st in arm2b3_eval_states if len(st["turns"]) >= 3),
        "t0_y_exec_claimed_override_count_modal": sum(
            1 for st in arm3_eval_states if st["turns"][0].get("exec_mismatch")
        ),
    }

    results_obj = {
        "experiment": "Exp_CL_01",
        "seed": SEED,
        "model_id": model_id,
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_vram_gib": round(float(torch.cuda.max_memory_allocated() / (1024**3)), 3)
        if torch.cuda.is_available()
        else 0.0,
        "gpu_runner_wall_time_sec": round(time.time() - t_start, 2),
        "primary_verdict": verdict["primary_verdict"],
        "stage_c_verdict": verdict,
        "calibration_fit": frozen_cal,
        "matched_budget_lock": matched_lock,
        "arm3_loop_diagnostics": arm3_loop_diagnostics,
        "eval_200_metrics": eval200_summaries,
        "eval_boundary_60_metrics": b60_summaries,
        "eval_unbiased_140_metrics": u140_summaries,
        "paired_bootstrap_em_diffs": paired_diffs,
        "arm1_scaling_curve": arm1_scaling_curve,
    }
    (args.out_dir / "results.json").write_text(
        json.dumps(results_obj, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "report.md").write_text(render_report_md(results_obj), encoding="utf-8")
    print(
        f"[cl01_gpu] FINISHED in {results_obj['gpu_runner_wall_time_sec']:.1f}s | "
        f"VERDICT = {verdict['primary_verdict']} | Peak VRAM = {results_obj['peak_vram_gib']:.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
