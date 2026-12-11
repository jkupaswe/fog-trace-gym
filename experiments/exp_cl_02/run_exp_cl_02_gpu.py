#!/usr/bin/env python3
"""Exp CL-02 Stage B GPU Runner: Kalman-Gain Gated & Metropolis-Accepted Code Repair vs. MBR-Exec.

Evaluates `google/gemma-2-9b-it` (`bfloat16`, `attn_implementation="eager"`, `SEED = 20261210`)
across `250` verified `evalplus/mbppplus` tasks (`Cal_50` + `Eval_200`) with zero test-set peeking:
- `Arm 0`: Open-loop 1-pass Python generation (`T = 0.2, max_new_tokens = 256`)
- `Arm 2a_1pass`: 1-init exact `y_public` repair only (`0` noisy sensors, `0` `y_spec` tokens)
- `Arm 2a_ens`: `m = 3` initial pool behavioral modal `C_0*` + `y_public`-only fallback if `0/3` pass
- `Arm 2b`: Naive infinite-gain all-sensor retry (`K_t = 1`, no Metropolis gate; includes `y_spec` tokens)
- `Arm 3`: Calibrated Kalman-gain gated + Metropolis energy-accepted loop (`R_fuzz, R_spec, tau*` fit
  strictly on `Cal_50` and frozen; includes `y_spec` tokens; persists all intermediate `t=0, t=1, t=2` states)
- `Arm 1_PublicFirst@K*` & `Arm 1_MBR_Exec@K*`: Open-loop `T = 0.7` sampling up to `K*` where
  `total_gen_tokens(Arm 1@K*) >= max(gen_tokens(Arm 2a_*), gen_tokens(Arm 2b), gen_tokens(Arm 3))`,
  persisting the full `[200 x K*]` pass matrix.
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

from cl02_controller import (  # noqa: E402
    TAU_CANDIDATES,
    compute_sensor_energy,
    kalman_code_step,
    metropolis_accept,
    select_matched_budget_k_star,
    select_mbr_exec_candidate,
    select_modal_code_candidate,
    select_public_first_candidate,
)
from cl02_ground_truth_eval import evaluate_ground_truth  # noqa: E402
from cl02_sandbox import get_sandbox  # noqa: E402
from cl02_scoring import (  # noqa: E402
    SEED,
    calibrate_cl02_params,
    evaluate_stage_c_code_verdict,
    paired_bootstrap_pass_diff,
    summarize_code_arm_metrics,
)
from cl02_sensors import (  # noqa: E402
    build_code_repair_prompt,
    evaluate_candidate_sensors,
    extract_python_code,
    parse_blind_spec_asserts,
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


def trim_generated_ids(gen_ids: list[int], stop_ids: set[int]) -> list[int]:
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
    micro_batch_size: int = 32,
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
def extract_sequence_mean_nll(
    model: Any,
    tok: Any,
    prompt_ids_list: list[list[int]],
    gen_ids_list: list[list[int]],
    micro_batch_size: int = 16,
) -> list[float]:
    """Teacher-forced pass extracting generated-token mean negative log-likelihood (nats/token)."""
    n = len(prompt_ids_list)
    assert len(gen_ids_list) == n
    if n == 0:
        return []

    device = next(model.parameters()).device
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    full_seqs = [p + (g if len(g) > 0 else [int(tok.eos_token_id)]) for p, g in zip(prompt_ids_list, gen_ids_list)]
    p_lens = [len(p) for p in prompt_ids_list]
    order = sorted(range(n), key=lambda i: len(full_seqs[i]))
    nlls: list[float] = [0.0] * n

    for start in range(0, n, micro_batch_size):
        b_idx = order[start : start + micro_batch_size]
        b_seqs = [full_seqs[i] for i in b_idx]
        max_len = max(len(s) for s in b_seqs)

        inp = torch.full((len(b_idx), max_len), pad_id, dtype=torch.long, device=device)
        attn = torch.zeros((len(b_idx), max_len), dtype=torch.long, device=device)
        for r_i, seq in enumerate(b_seqs):
            inp[r_i, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            attn[r_i, : len(seq)] = 1

        out = model(input_ids=inp, attention_mask=attn, use_cache=False)
        logits = out.logits

        for r_i, orig_i in enumerate(b_idx):
            plen = p_lens[orig_i]
            tot_len = len(full_seqs[orig_i])
            r_start = max(1, plen)
            r_end = max(r_start + 1, tot_len)
            pred_logits = logits[r_i, r_start - 1 : r_end - 1, :].float()
            targets = inp[r_i, r_start:r_end]
            tok_nll = F.cross_entropy(pred_logits, targets, reduction="none")
            nlls[orig_i] = float(tok_nll.mean().item()) if tok_nll.numel() > 0 else 0.0

        del inp, attn, out, logits
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return nlls


def run_public_only_repair_on_subset(
    tasks: list[dict[str, Any]],
    start_codes: list[str],
    start_reps: list[dict[str, Any]],
    init_prompt_toks: list[int],
    init_gen_toks: list[int],
    only_indices: set[int] | None,
    model: Any,
    tok: Any,
    seed_base: int,
) -> list[dict[str, Any]]:
    """Run up to 2 `y_public`-only repair turns (`T = 0.2`, `0` noisy sensors, `0` `y_spec` tokens)."""
    states: list[dict[str, Any]] = []
    for i, t in enumerate(tasks):
        states.append(
            {
                "task_id": t["task_id"],
                "t0_code": start_codes[i],
                "curr_code": start_codes[i],
                "curr_rep": start_reps[i],
                "prompt_tokens": int(init_prompt_toks[i]),
                "gen_tokens": int(init_gen_toks[i]),
                "turns_executed": 0,
            }
        )

    for turn_num in (1, 2):
        active_idx: list[int] = []
        active_pids: list[list[int]] = []
        for i, (t, st) in enumerate(zip(tasks, states)):
            if only_indices is not None and i not in only_indices:
                continue
            if st["turns_executed"] != turn_num - 1:
                continue
            if st["curr_rep"]["public_fail"]:
                diag = st["curr_rep"]["public_diag"] or "[PUBLIC_FAIL] Failed visible example test."
                p_txt = build_code_repair_prompt(
                    prompt=t["prompt"],
                    entry_point=t["entry_point"],
                    candidate_code=st["curr_code"],
                    clearing_diagnostics=[diag],
                    is_reset_turn=False,
                )
                active_idx.append(i)
                active_pids.append(encode_user_prompt(tok, p_txt))

        if not active_idx:
            break

        gens = batched_generate_from_prompt_ids(
            model=model,
            tok=tok,
            prompt_ids_list=active_pids,
            max_new_tokens=256,
            temperature=0.2,
            micro_batch_size=24,
            seed_offset=seed_base + turn_num * 500,
        )
        for i, g in zip(active_idx, gens):
            t = tasks[i]
            rep_next = evaluate_candidate_sensors(
                prompt=t["prompt"],
                entry_point=t["entry_point"],
                public_assert=t["public_assert"],
                candidate_code=g["text"],
                blind_spec_asserts=[],
            )
            st = states[i]
            if rep_next["clean_code"]:
                st["curr_code"] = rep_next["clean_code"]
                st["curr_rep"] = rep_next
            st["prompt_tokens"] += g["n_prompt_tokens"]
            st["gen_tokens"] += g["n_gen_tokens"]
            st["turns_executed"] = turn_num

    return states


def run_arm2b_naive_on_subset(
    tasks: list[dict[str, Any]],
    init_states: list[dict[str, Any]],
    model: Any,
    tok: Any,
    seed_base: int = 20000,
) -> list[dict[str, Any]]:
    """`Arm 2b`: Naive infinite-gain all-sensor retry (`K_t = 1`, no Metropolis gate, charges `y_spec` tokens)."""
    import ast as _ast

    states: list[dict[str, Any]] = []
    for i, (t, st0) in enumerate(zip(tasks, init_states)):
        k_mod = st0["modal_info"]["chosen_idx"]
        rep0 = st0["reports_3"][k_mod]
        code0 = rep0["clean_code"]
        states.append(
            {
                "task_id": t["task_id"],
                "t0_code": code0,
                "curr_code": code0,
                "curr_rep": rep0,
                "prompt_tokens": int(st0["sum3_prompt_tokens"] + st0["yspec_prompt_tokens"]),
                "gen_tokens": int(st0["sum3_gen_tokens"] + st0["yspec_gen_tokens"]),
                "yspec_gen_tokens": int(st0["yspec_gen_tokens"]),
                "turns": [
                    {
                        "turn": 0,
                        "code": code0,
                        "public_fail": rep0["public_fail"],
                        "fuzz_fail": rep0["fuzz_fail"],
                        "spec_fail": rep0["spec_fail"],
                    }
                ],
            }
        )

    for turn_num in (1, 2):
        active_idx: list[int] = []
        active_pids: list[list[int]] = []
        for i, (t, st) in enumerate(zip(tasks, states)):
            if len(st["turns"]) != turn_num:
                continue
            rep = st["curr_rep"]
            diags: list[str] = []
            if rep["public_fail"] and rep["public_diag"]:
                diags.append(rep["public_diag"])
            if rep["fuzz_fail"]:
                diags.extend(rep["fuzz_diags"])
            if rep["spec_fail"]:
                diags.extend(rep["spec_diags"])
            if diags:
                p_txt = build_code_repair_prompt(
                    prompt=t["prompt"],
                    entry_point=t["entry_point"],
                    candidate_code=st["curr_code"],
                    clearing_diagnostics=diags,
                    is_reset_turn=False,
                )
                active_idx.append(i)
                active_pids.append(encode_user_prompt(tok, p_txt))

        if not active_idx:
            break

        gens = batched_generate_from_prompt_ids(
            model=model,
            tok=tok,
            prompt_ids_list=active_pids,
            max_new_tokens=256,
            temperature=0.2,
            micro_batch_size=24,
            seed_offset=seed_base + turn_num * 1000,
        )
        for i, g in zip(active_idx, gens):
            t = tasks[i]
            st = states[i]
            rep_prop = evaluate_candidate_sensors(
                prompt=t["prompt"],
                entry_point=t["entry_point"],
                public_assert=t["public_assert"],
                candidate_code=g["text"],
                blind_spec_asserts=st0_specs(init_states[i]),
            )
            # Naive overwrite rule: overwrite as long as non-empty valid Python syntax
            parses_ok = False
            if rep_prop["clean_code"]:
                try:
                    _ast.parse(rep_prop["clean_code"])
                    parses_ok = True
                except SyntaxError:
                    parses_ok = False
            if parses_ok:
                st["curr_code"] = rep_prop["clean_code"]
                st["curr_rep"] = rep_prop
            st["prompt_tokens"] += g["n_prompt_tokens"]
            st["gen_tokens"] += g["n_gen_tokens"]
            st["turns"].append(
                {
                    "turn": turn_num,
                    "overwrote": parses_ok,
                    "code": st["curr_code"],
                    "public_fail": st["curr_rep"]["public_fail"],
                    "fuzz_fail": st["curr_rep"]["fuzz_fail"],
                    "spec_fail": st["curr_rep"]["spec_fail"],
                }
            )

    return states


def st0_specs(st0: dict[str, Any]) -> list[str]:
    return list(st0["blind_spec_asserts"])


def run_arm3_code_loop(
    tasks: list[dict[str, Any]],
    init_states: list[dict[str, Any]],
    r_params: dict[str, float],
    tau_star: float,
    model: Any,
    tok: Any,
    gen_cache: dict[tuple[str, int, float], dict[str, Any]] | None = None,
    seed_base: int = 40000,
) -> list[dict[str, Any]]:
    """`Arm 3`: Calibrated Kalman-gain gated + Metropolis energy-accepted code repair loop."""
    states: list[dict[str, Any]] = []
    for i, (t, st0) in enumerate(zip(tasks, init_states)):
        k_mod = st0["modal_info"]["chosen_idx"]
        rep0 = st0["reports_3"][k_mod]
        code0 = rep0["clean_code"]
        e0 = compute_sensor_energy(rep0, r_params)
        states.append(
            {
                "task_id": t["task_id"],
                "d0_functional": st0["modal_info"]["d0_functional"],
                "p0": st0["modal_info"]["p0"],
                "p_curr": st0["modal_info"]["p0"],
                "t0_code": code0,
                "t1_code": code0,
                "t2_proposal_code": None,
                "curr_code": code0,
                "t0_rep": rep0,
                "prev_rep_for_t2": rep0,
                "last_proposal_rep": None,
                "curr_rep": rep0,
                "curr_energy": e0,
                "metropolis_rejects": 0,
                "cov_inflated": False,
                "damped_t0": False,
                "prompt_tokens": int(st0["sum3_prompt_tokens"] + st0["yspec_prompt_tokens"]),
                "gen_tokens": int(st0["sum3_gen_tokens"] + st0["yspec_gen_tokens"]),
                "yspec_gen_tokens": int(st0["yspec_gen_tokens"]),
                "turns": [
                    {
                        "turn": 0,
                        "chosen_idx": k_mod,
                        "d0_functional": st0["modal_info"]["d0_functional"],
                        "p0": st0["modal_info"]["p0"],
                        "energy": round(e0, 6),
                        "code": code0,
                        "public_fail": rep0["public_fail"],
                        "fuzz_fail": rep0["fuzz_fail"],
                        "fuzz_fail_frac": rep0["fuzz_fail_frac"],
                        "spec_fail": rep0["spec_fail"],
                        "spec_fail_frac": rep0["spec_fail_frac"],
                    }
                ],
            }
        )

    # --- Turn 1 (t = 0 -> 1, T = 0.2) ---
    t1_indices: list[int] = []
    t1_texts: list[str] = []
    t1_pids: list[list[int]] = []
    t1_ksteps: dict[int, dict[str, Any]] = {}

    for i, (t, st) in enumerate(zip(tasks, states)):
        ks0 = kalman_code_step(
            p_t=st["p_curr"],
            d0_functional=st["d0_functional"],
            curr_rep=st["curr_rep"],
            r_params=r_params,
            tau_star=tau_star,
            step_idx=0,
        )
        st["turns"][0]["kalman_decision"] = ks0
        st["damped_t0"] = bool(ks0["damped_alarm"])
        if ks0["should_revise"]:
            p_txt = build_code_repair_prompt(
                prompt=t["prompt"],
                entry_point=t["entry_point"],
                candidate_code=st["curr_code"],
                clearing_diagnostics=ks0["clearing_diagnostics"],
                is_reset_turn=False,
            )
            t1_indices.append(i)
            t1_texts.append(p_txt)
            t1_pids.append(encode_user_prompt(tok, p_txt))
            t1_ksteps[i] = ks0

    if t1_indices:
        uncached1: list[int] = []
        t1_outs: list[dict[str, Any] | None] = [None] * len(t1_indices)
        for pos, idx_i in enumerate(t1_indices):
            ck = (f"{tasks[idx_i]['task_id']}::{t1_texts[pos]}", 1, 0.2)
            if gen_cache is not None and ck in gen_cache:
                t1_outs[pos] = gen_cache[ck]
            else:
                uncached1.append(pos)

        if uncached1:
            sub_gens1 = batched_generate_from_prompt_ids(
                model=model,
                tok=tok,
                prompt_ids_list=[t1_pids[pos] for pos in uncached1],
                max_new_tokens=256,
                temperature=0.2,
                micro_batch_size=24,
                seed_offset=seed_base + 100,
            )
            for pos, g1 in zip(uncached1, sub_gens1):
                idx_i = t1_indices[pos]
                t = tasks[idx_i]
                rep1 = evaluate_candidate_sensors(
                    prompt=t["prompt"],
                    entry_point=t["entry_point"],
                    public_assert=t["public_assert"],
                    candidate_code=g1["text"],
                    blind_spec_asserts=st0_specs(init_states[idx_i]),
                )
                packed1 = {"gen": g1, "rep": rep1}
                t1_outs[pos] = packed1
                if gen_cache is not None:
                    ck = (f"{t['task_id']}::{t1_texts[pos]}", 1, 0.2)
                    gen_cache[ck] = packed1

        for pos, idx_i in enumerate(t1_indices):
            packed1 = t1_outs[pos]
            assert packed1 is not None
            g1 = packed1["gen"]
            rep1 = packed1["rep"]
            st = states[idx_i]
            ks0 = t1_ksteps[idx_i]

            e_prop1 = compute_sensor_energy(rep1, r_params)
            accepted1 = bool(rep1["clean_code"]) and metropolis_accept(st["curr_energy"], e_prop1)

            st["prev_rep_for_t2"] = st["curr_rep"]
            st["last_proposal_rep"] = rep1
            if accepted1:
                st["curr_code"] = rep1["clean_code"]
                st["curr_rep"] = rep1
                st["curr_energy"] = e_prop1
            else:
                st["metropolis_rejects"] += 1

            st["t1_code"] = st["curr_code"]
            st["p_curr"] = ks0["p_next"]
            st["prompt_tokens"] += g1["n_prompt_tokens"]
            st["gen_tokens"] += g1["n_gen_tokens"]
            st["turns"].append(
                {
                    "turn": 1,
                    "proposal_code": rep1["clean_code"],
                    "proposal_energy": round(e_prop1, 6),
                    "accepted": accepted1,
                    "active_code_after_turn": st["curr_code"],
                    "energy_after_turn": round(st["curr_energy"], 6),
                    "public_fail": st["curr_rep"]["public_fail"],
                    "fuzz_fail": st["curr_rep"]["fuzz_fail"],
                    "spec_fail": st["curr_rep"]["spec_fail"],
                }
            )

    # --- Turn 2 (t = 1 -> 2, ONLY among tasks that executed Turn 1) ---
    t2_low_idx: list[int] = []
    t2_low_texts: list[str] = []
    t2_low_pids: list[list[int]] = []

    t2_reset_idx: list[int] = []
    t2_reset_texts: list[str] = []
    t2_reset_pids: list[list[int]] = []

    for idx_i in t1_indices:
        t = tasks[idx_i]
        st = states[idx_i]
        ks1 = kalman_code_step(
            p_t=st["p_curr"],
            d0_functional=st["d0_functional"],
            curr_rep=st["curr_rep"],
            r_params=r_params,
            tau_star=tau_star,
            step_idx=1,
            prev_rep=st["prev_rep_for_t2"],
            last_proposal_rep=st["last_proposal_rep"],
        )
        st["turns"][-1]["kalman_decision"] = ks1
        if ks1["covariance_inflated"]:
            st["cov_inflated"] = True
        if ks1["should_revise"]:
            is_reset = bool(ks1["use_reset_temp"])
            p2_txt = build_code_repair_prompt(
                prompt=t["prompt"],
                entry_point=t["entry_point"],
                candidate_code=st["curr_code"],
                clearing_diagnostics=ks1["clearing_diagnostics"],
                is_reset_turn=is_reset,
            )
            pids2 = encode_user_prompt(tok, p2_txt)
            if is_reset:
                t2_reset_idx.append(idx_i)
                t2_reset_texts.append(p2_txt)
                t2_reset_pids.append(pids2)
            else:
                t2_low_idx.append(idx_i)
                t2_low_texts.append(p2_txt)
                t2_low_pids.append(pids2)

    for temp_val, idxs2, texts2, pids2, s_off in (
        (0.2, t2_low_idx, t2_low_texts, t2_low_pids, seed_base + 200),
        (0.6, t2_reset_idx, t2_reset_texts, t2_reset_pids, seed_base + 300),
    ):
        if not idxs2:
            continue
        uncached2: list[int] = []
        t2_outs: list[dict[str, Any] | None] = [None] * len(idxs2)
        for pos, idx_i in enumerate(idxs2):
            ck = (f"{tasks[idx_i]['task_id']}::{texts2[pos]}", 2, temp_val)
            if gen_cache is not None and ck in gen_cache:
                t2_outs[pos] = gen_cache[ck]
            else:
                uncached2.append(pos)

        if uncached2:
            sub_gens2 = batched_generate_from_prompt_ids(
                model=model,
                tok=tok,
                prompt_ids_list=[pids2[pos] for pos in uncached2],
                max_new_tokens=256,
                temperature=temp_val,
                micro_batch_size=24,
                seed_offset=s_off,
            )
            for pos, g2 in zip(uncached2, sub_gens2):
                idx_i = idxs2[pos]
                t = tasks[idx_i]
                rep2 = evaluate_candidate_sensors(
                    prompt=t["prompt"],
                    entry_point=t["entry_point"],
                    public_assert=t["public_assert"],
                    candidate_code=g2["text"],
                    blind_spec_asserts=st0_specs(init_states[idx_i]),
                )
                packed2 = {"gen": g2, "rep": rep2}
                t2_outs[pos] = packed2
                if gen_cache is not None:
                    ck = (f"{t['task_id']}::{texts2[pos]}", 2, temp_val)
                    gen_cache[ck] = packed2

        for pos, idx_i in enumerate(idxs2):
            packed2 = t2_outs[pos]
            assert packed2 is not None
            g2 = packed2["gen"]
            rep2 = packed2["rep"]
            st = states[idx_i]

            e_prop2 = compute_sensor_energy(rep2, r_params)
            accepted2 = bool(rep2["clean_code"]) and metropolis_accept(st["curr_energy"], e_prop2)
            st["t2_proposal_code"] = rep2["clean_code"]
            if accepted2:
                st["curr_code"] = rep2["clean_code"]
                st["curr_rep"] = rep2
                st["curr_energy"] = e_prop2
            else:
                st["metropolis_rejects"] += 1

            st["prompt_tokens"] += g2["n_prompt_tokens"]
            st["gen_tokens"] += g2["n_gen_tokens"]
            st["turns"].append(
                {
                    "turn": 2,
                    "temperature": temp_val,
                    "proposal_code": rep2["clean_code"],
                    "proposal_energy": round(e_prop2, 6),
                    "accepted": accepted2,
                    "active_code_after_turn": st["curr_code"],
                    "energy_after_turn": round(st["curr_energy"], 6),
                    "public_fail": st["curr_rep"]["public_fail"],
                    "fuzz_fail": st["curr_rep"]["fuzz_fail"],
                    "spec_fail": st["curr_rep"]["spec_fail"],
                }
            )

    return states


def select_4_decoded_code_traces(
    eval_tasks: list[dict[str, Any]],
    eval_init_states: list[dict[str, Any]],
    arm0_plus: list[int],
    arm1_mbr_codes: list[str],
    arm1_mbr_plus: list[int],
    arm2a_ens_codes: list[str],
    arm2a_ens_plus: list[int],
    arm2b_states: list[dict[str, Any]],
    arm2b_plus: list[int],
    arm3_states: list[dict[str, Any]],
    arm3_t0_plus: list[int],
    arm3_final_plus: list[int],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used: set[str] = set()

    def _pack(idx: int, category: str) -> dict[str, Any]:
        t = eval_tasks[idx]
        used.add(t["task_id"])
        return {
            "trace_category": category,
            "task_id": t["task_id"],
            "entry_point": t["entry_point"],
            "prompt": t["prompt"],
            "blind_spec_asserts": eval_init_states[idx]["blind_spec_asserts"],
            "arm0_mbpp_plus": arm0_plus[idx],
            "arm1_mbr_exec_mbpp_plus": arm1_mbr_plus[idx],
            "arm1_mbr_exec_code": arm1_mbr_codes[idx],
            "arm2a_ens_mbpp_plus": arm2a_ens_plus[idx],
            "arm2a_ens_code": arm2a_ens_codes[idx],
            "arm2b_mbpp_plus": arm2b_plus[idx],
            "arm2b_turns": arm2b_states[idx]["turns"],
            "arm3_t0_mbpp_plus": arm3_t0_plus[idx],
            "arm3_final_mbpp_plus": arm3_final_plus[idx],
            "arm3_metropolis_rejects": arm3_states[idx]["metropolis_rejects"],
            "arm3_turns": arm3_states[idx]["turns"],
        }

    # 1. Arm 3 edge-case FAIL -> PASS rescue missed by Arm 2a_ens (t0 failed MBPP+ despite passing or repairing y_public)
    for i, t in enumerate(eval_tasks):
        if arm2a_ens_plus[i] == 0 and arm3_t0_plus[i] == 0 and arm3_final_plus[i] == 1:
            selected.append(_pack(i, "1_Arm3_edge_case_FAIL_to_PASS_rescue_missed_by_Arm2a_ens"))
            break

    # 2. Arm 2b hallucinated-y_spec / noisy-sensor PASS -> FAIL thrash blocked by Arm 3 gain damping or Metropolis gate
    for i, t in enumerate(eval_tasks):
        if t["task_id"] in used:
            continue
        if arm3_t0_plus[i] == 1 and arm2b_plus[i] == 0 and arm3_final_plus[i] == 1:
            reason = (
                "Kalman_damping"
                if arm3_states[i]["damped_t0"]
                else "Metropolis_energy_rejection"
            )
            selected.append(_pack(i, f"2_Arm2b_PASS_to_FAIL_thrash_blocked_by_Arm3_{reason}"))
            break

    # 3. MBR-Exec@K* vs Arm 3 comparison (Arm 3 passes MBPP+ while MBR-Exec@K* fails, or vice versa)
    for i, t in enumerate(eval_tasks):
        if t["task_id"] in used:
            continue
        if arm1_mbr_plus[i] == 0 and arm3_final_plus[i] == 1:
            selected.append(_pack(i, "3_Arm3_rescues_systematic_edge_case_missed_by_MBR_Exec_at_K_star"))
            break

    # 4. Metropolis energy gate explicitly rejecting a regression proposal (metropolis_rejects >= 1)
    for i, t in enumerate(eval_tasks):
        if t["task_id"] in used:
            continue
        if arm3_states[i]["metropolis_rejects"] >= 1 and arm3_final_plus[i] == 1:
            selected.append(_pack(i, "4_Metropolis_energy_gate_rejects_degraded_proposal_preserving_PASS"))
            break

    for i, t in enumerate(eval_tasks):
        if len(selected) >= 4:
            break
        if t["task_id"] not in used and (arm3_final_plus[i] != arm2b_plus[i] or arm3_final_plus[i] != arm0_plus[i]):
            selected.append(_pack(i, f"4_Additional_diagnostic_trace_{len(selected)+1}"))

    return selected[:4]


def render_report_md(results: dict[str, Any]) -> str:
    cal = results["calibration_fit"]
    k_match = results["matched_budget_lock"]
    s200 = results["eval_200_metrics"]
    verdict = results["stage_c_verdict"]

    arm_rows = [
        ("Arm_0", "Arm 0 (Open-Loop 1-Pass Python, T=0.2)"),
        ("Arm_1_PublicFirst_at_K_star", f"Arm 1_PublicFirst@K*={k_match['k_star']} (Exec-Filtered Retry)"),
        ("Arm_1_MBR_Exec_at_K_star", f"Arm 1_MBR_Exec@K*={k_match['k_star']} (Behavioral Cluster Vote)"),
        ("Arm_2a_1pass", "Arm 2a_1pass (1-Init Exact y_public Only)"),
        ("Arm_2a_ens", "Arm 2a_ens (m=3 Modal Exact y_public Only)"),
        ("Arm_2b", "Arm 2b (m=3 Naive All-Sensor Retry K=1 + y_spec)"),
        ("Arm_3", "Arm 3 (Kalman-Gated + Metropolis Code Control + y_spec)"),
    ]

    lines = [
        "# Exp CL-02 — Closed-Loop Kalman-Gain & Metropolis Code Control vs. Matched-Budget `MBR-Exec` (`MBPP+`)",
        "",
        f"- **Primary Pre-Registered Verdict**: **`{verdict['primary_verdict']}`**",
        f"- **Backbone & Benchmark**: `{results['model_id']}` (`bfloat16`, `SEED = {results['seed']}`) on `evalplus/mbppplus` (`Cal_50` + `Eval_200`)",
        f"- **Calibrated Strictly on `Cal_50` (Frozen)**: `R_public = 0.0`, `R_fuzz = {cal['R_fuzz']}`, `R_spec = {cal['R_spec']}`, `tau* = {cal['tau_star']}`",
        f"- **Matched-Budget Lock (`Arm 1@K*`)**: `K* = {k_match['k_star']}` (`{k_match['arm1_gen_tokens_at_k_star']:,}` gen tokens >= heaviest closed-loop `{k_match['heaviest_closed_loop_arm']}` at `{k_match['max_closed_loop_gen_tokens']:,}` gen tokens, explicitly including `y_spec` tokens)",
        "",
        "## 1. Primary Scorecard — `Eval_200` (`MBPP+` `35x` Adversarial Hidden Suite & `MBPP-base`)",
        "",
        "| Arm | `MBPP+` Pass [95% CI] | `MBPP-base` Pass | `Base->Plus` Drop | Gen Tokens (`y_spec` incl.) | `FAIL_0->PASS` | `PASS_0->FAIL` | Within-Loop `t0->final` Thrash |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key, label in arm_rows:
        m = s200[key]
        mp = m["mbpp_plus"]
        mb = m["mbpp_base"]
        gap = m["base_pass_to_plus_fail_gap"]
        rec = m["fail0_to_pass_recovery"]
        thr = m["pass0_to_fail_thrashing"]
        wl = m.get("within_loop_t0_to_final")
        wl_str = (
            f"`{wl['loop_thrashed']}/{wl['total_t0_pass']}` (`{wl['loop_thrashing_rate']*100:.1f}%`)"
            if wl
            else "—"
        )
        ys_note = f" (`{m['yspec_gen_tokens_included']:,}`)" if m["yspec_gen_tokens_included"] > 0 else ""
        lines.append(
            f"| **{label}** | **`{mp['mean']*100:.2f}%`** [`{mp['ci95_low']*100:.1f}%, {mp['ci95_high']*100:.1f}%`] | "
            f"`{mb['mean']*100:.2f}%` | `{gap['count']}/200` (`{gap['rate_over_all']*100:.1f}%`) | "
            f"`{m['total_gen_tokens']:,}`{ys_note} | "
            f"`{rec['recovered']}/{rec['total_fail0']}` (`{rec['rate']*100:.1f}%`) | "
            f"`{thr['thrashed']}/{thr['total_pass0']}` (`{thr['rate']*100:.1f}%`) | {wl_str} |"
        )

    lines.extend(
        [
            "",
            "## 2. Open-Loop Sampling Scaling Curve (`Arm 1`, `K = 1..K*` on `Eval_200`)",
            "",
            "| `K` Samples | `PublicFirst@K` `MBPP+` | `MBR-Exec@K` `MBPP+` | `MBR-Exec@K` `MBPP-base` | Cumulative Generated Tokens |",
            "| :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in results["arm1_scaling_curve"]:
        mark = " *(K*)*" if row["k"] == k_match["k_star"] else ""
        lines.append(
            f"| `{row['k']}`{mark} | `{row['public_first_mbpp_plus']*100:.2f}%` | "
            f"**`{row['mbr_exec_mbpp_plus']*100:.2f}%`** | `{row['mbr_exec_mbpp_base']*100:.2f}%` | "
            f"`{row['eval_200_gen_tokens']:,}` |"
        )

    kg1 = verdict["kill_gate_1_beats_matched_mbr_exec_and_public_first"]
    kg2 = verdict["kill_gate_2_beats_public_only_and_naive_all_sensor"]
    lines.extend(
        [
            "",
            "## 3. Pre-Registered Stage C Verdict Gates",
            "",
            f"- **Kill Gate 1 (`Arm 3` vs. Token-Matched `max(MBR-Exec@K*, PublicFirst@K*)`)**: **`{'PASS' if kg1['passed'] else 'FAIL'}`** — `Arm 3` (`{kg1['arm3_mbpp_plus']*100:.2f}%`) minus `{kg1['best_open_loop_arm']}` (`{kg1['best_open_loop_mbpp_plus']*100:.2f}%`) = **`{kg1['arm3_minus_best_arm1']*100:+.2f}%`** (gate `>= +4.00%`).",
            f"- **Kill Gate 2 (`Arm 3` vs. `Arm 2a_ens` & Naive `Arm 2b`)**: **`{'PASS' if kg2['passed'] else 'FAIL'}`** — `Arm 3` minus `Arm 2a_ens` (`{kg2['arm2a_ens_mbpp_plus']*100:.2f}%`) = **`{kg2['arm3_minus_arm2a_ens']*100:+.2f}%`** (gate `>= +2.50%`); `Arm 3` minus `Arm 2b` (`{kg2['arm2b_mbpp_plus']*100:.2f}%`) = **`{kg2['arm3_minus_arm2b']*100:+.2f}%`** (gate `>= +3.00%`, strictly lower thrashing=`{kg2['strictly_lower_thrashing']}`).",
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

    # Pre-spawn pure-CPU fork-server sandbox BEFORE initializing CUDA so forked workers are lightweight!
    _ = get_sandbox()

    bundle = torch.load(args.dataset, weights_only=False)
    cal_tasks: list[dict[str, Any]] = bundle["cal_50"]
    eval_tasks: list[dict[str, Any]] = bundle["eval_200"]
    all_tasks: list[dict[str, Any]] = cal_tasks + eval_tasks
    assert len(cal_tasks) == 50 and len(eval_tasks) == 200

    model_id = str(bundle.get("model_id", "google/gemma-2-9b-it"))
    print(f"[cl02_gpu] Loading tokenizer & model `{model_id}` in bfloat16 (eager attention)...", flush=True)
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
        f"[cl02_gpu] Model loaded in {time.time() - t_start:.1f}s | VRAM={torch.cuda.memory_allocated() / (1024**3):.2f} GiB",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 1: Shared t=0 Pool (C_0^(0) @ T=0.2 == Arm 0, C_0^(1,2) @ T=0.7) + Blinded y_spec
    # ------------------------------------------------------------------
    t_s1 = time.time()
    code_pids_all = [t["code_prompt_ids"] for t in all_tasks]
    spec_pids_all = [t["blind_spec_prompt_ids"] for t in all_tasks]

    c0_primary = batched_generate_from_prompt_ids(
        model=model,
        tok=tok,
        prompt_ids_list=code_pids_all,
        max_new_tokens=256,
        temperature=0.2,
        micro_batch_size=32,
        seed_offset=1000,
    )
    c0_probe1 = batched_generate_from_prompt_ids(
        model=model,
        tok=tok,
        prompt_ids_list=code_pids_all,
        max_new_tokens=256,
        temperature=0.7,
        micro_batch_size=32,
        seed_offset=2000,
    )
    c0_probe2 = batched_generate_from_prompt_ids(
        model=model,
        tok=tok,
        prompt_ids_list=code_pids_all,
        max_new_tokens=256,
        temperature=0.7,
        micro_batch_size=32,
        seed_offset=3000,
    )
    yspec_outs = batched_generate_from_prompt_ids(
        model=model,
        tok=tok,
        prompt_ids_list=spec_pids_all,
        max_new_tokens=128,
        temperature=0.2,
        micro_batch_size=48,
        seed_offset=4000,
    )

    flat_nlls = extract_sequence_mean_nll(
        model=model,
        tok=tok,
        prompt_ids_list=code_pids_all * 3,
        gen_ids_list=[g["gen_ids"] for g in c0_primary] + [g["gen_ids"] for g in c0_probe1] + [g["gen_ids"] for g in c0_probe2],
        micro_batch_size=16,
    )
    nlls_0 = flat_nlls[:250]
    nlls_1 = flat_nlls[250:500]
    nlls_2 = flat_nlls[500:]

    init_states_all: list[dict[str, Any]] = []
    for idx, t in enumerate(all_tasks):
        blind_asserts = parse_blind_spec_asserts(
            raw_spec_output=yspec_outs[idx]["text"],
            entry_point=t["entry_point"],
            public_assert=t["public_assert"],
        )
        gens_3 = [c0_primary[idx], c0_probe1[idx], c0_probe2[idx]]
        t_nlls = [nlls_0[idx], nlls_1[idx], nlls_2[idx]]
        reps_3 = [
            evaluate_candidate_sensors(
                prompt=t["prompt"],
                entry_point=t["entry_point"],
                public_assert=t["public_assert"],
                candidate_code=g["text"],
                blind_spec_asserts=blind_asserts,
            )
            for g in gens_3
        ]
        modal_info = select_modal_code_candidate(reps_3, t_nlls)
        init_states_all.append(
            {
                "gens_3": gens_3,
                "nlls_3": t_nlls,
                "reports_3": reps_3,
                "blind_spec_asserts": blind_asserts,
                "yspec_prompt_tokens": yspec_outs[idx]["n_prompt_tokens"],
                "yspec_gen_tokens": yspec_outs[idx]["n_gen_tokens"],
                "sum3_prompt_tokens": sum(g["n_prompt_tokens"] for g in gens_3),
                "sum3_gen_tokens": sum(g["n_gen_tokens"] for g in gens_3),
                "modal_info": modal_info,
            }
        )

    cal_init_states = init_states_all[:50]
    eval_init_states = init_states_all[50:]

    # Score Arm 0 (`C_0^(0)` on Eval_200)
    arm0_codes_200 = [st["reports_3"][0]["clean_code"] for st in eval_init_states]
    arm0_gt_200 = [
        evaluate_ground_truth(c, t["mbpp_base_script"], t["mbpp_plus_script"])
        for c, t in zip(arm0_codes_200, eval_tasks)
    ]
    arm0_plus_200 = [int(g["plus_pass"]) for g in arm0_gt_200]
    arm0_base_200 = [int(g["base_pass"]) for g in arm0_gt_200]
    print(
        f"[cl02_gpu] Step 1 Shared t=0 pool + y_spec done in {time.time() - t_s1:.1f}s | "
        f"Arm 0 Eval200: MBPP+={np.mean(arm0_plus_200)*100:.2f}%, MBPP-base={np.mean(arm0_base_200)*100:.2f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 2: Closed-Loop Arms 2a_1pass, 2a_ens, and 2b on Eval_200
    # ------------------------------------------------------------------
    t_s2 = time.time()
    arm2a1_states = run_public_only_repair_on_subset(
        tasks=eval_tasks,
        start_codes=[st["reports_3"][0]["clean_code"] for st in eval_init_states],
        start_reps=[st["reports_3"][0] for st in eval_init_states],
        init_prompt_toks=[st["gens_3"][0]["n_prompt_tokens"] for st in eval_init_states],
        init_gen_toks=[st["gens_3"][0]["n_gen_tokens"] for st in eval_init_states],
        only_indices=None,
        model=model,
        tok=tok,
        seed_base=10000,
    )

    # Arm 2a_ens: starts from modal C_0*, repairs up to 2 turns ONLY if 0/3 initial candidates passed y_public
    zero_valid_indices = {
        i for i, st in enumerate(eval_init_states) if st["modal_info"]["n_public_valid"] == 0
    }
    arm2a_ens_states = run_public_only_repair_on_subset(
        tasks=eval_tasks,
        start_codes=[st["reports_3"][st["modal_info"]["chosen_idx"]]["clean_code"] for st in eval_init_states],
        start_reps=[st["reports_3"][st["modal_info"]["chosen_idx"]] for st in eval_init_states],
        init_prompt_toks=[st["sum3_prompt_tokens"] for st in eval_init_states],
        init_gen_toks=[st["sum3_gen_tokens"] for st in eval_init_states],
        only_indices=zero_valid_indices,
        model=model,
        tok=tok,
        seed_base=15000,
    )

    arm2b_states = run_arm2b_naive_on_subset(
        tasks=eval_tasks,
        init_states=eval_init_states,
        model=model,
        tok=tok,
        seed_base=20000,
    )
    print(f"[cl02_gpu] Step 2 Arms 2a_1pass, 2a_ens & 2b done in {time.time() - t_s2:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # STEP 3: Calibrate (R_fuzz, R_spec, tau*) Strictly on Cal_50, Freeze, Run Arm 3
    # ------------------------------------------------------------------
    t_s3 = time.time()
    cal_t0_records: list[dict[str, Any]] = []
    for t, st0 in zip(cal_tasks, cal_init_states):
        for k in range(3):
            rep_k = st0["reports_3"][k]
            gt_k = evaluate_ground_truth(rep_k["clean_code"], t["mbpp_base_script"], t["mbpp_plus_script"])
            cal_t0_records.append(
                {
                    "task_id": t["task_id"],
                    "sample_k": k,
                    "public_fail": rep_k["public_fail"],
                    "fuzz_fail": rep_k["fuzz_fail"],
                    "spec_fail": rep_k["spec_fail"],
                    "mbpp_plus_pass": gt_k["plus_pass"],
                }
            )

    init_noise = calibrate_cl02_params(cal_t0_records)
    cal_gen_cache: dict[tuple[str, int, float], dict[str, Any]] = {}
    cal_tau_plus: dict[float, list[int]] = {}
    cal_tau_toks: dict[float, int] = {}

    for tau_cand in TAU_CANDIDATES:
        cal_st_tau = run_arm3_code_loop(
            tasks=cal_tasks,
            init_states=cal_init_states,
            r_params=init_noise,
            tau_star=float(tau_cand),
            model=model,
            tok=tok,
            gen_cache=cal_gen_cache,
            seed_base=30000,
        )
        cal_tau_plus[float(tau_cand)] = [
            int(evaluate_ground_truth(st["curr_code"], t["mbpp_base_script"], t["mbpp_plus_script"])["plus_pass"])
            for st, t in zip(cal_st_tau, cal_tasks)
        ]
        cal_tau_toks[float(tau_cand)] = sum(st["gen_tokens"] for st in cal_st_tau)

    frozen_cal = calibrate_cl02_params(
        cal_t0_records=cal_t0_records,
        cal_tau_plus_by_tau=cal_tau_plus,
        cal_tau_tokens_by_tau=cal_tau_toks,
    )
    (args.out_dir / "calibration_fit.json").write_text(
        json.dumps(frozen_cal, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[cl02_gpu] Frozen Cal_50 fit: R_fuzz={frozen_cal['R_fuzz']}, "
        f"R_spec={frozen_cal['R_spec']}, tau*={frozen_cal['tau_star']}",
        flush=True,
    )

    arm3_states = run_arm3_code_loop(
        tasks=eval_tasks,
        init_states=eval_init_states,
        r_params=frozen_cal,
        tau_star=float(frozen_cal["tau_star"]),
        model=model,
        tok=tok,
        gen_cache=None,
        seed_base=40000,
    )
    print(f"[cl02_gpu] Step 3 Cal_50 fit + Arm 3 Eval200 done in {time.time() - t_s3:.1f}s", flush=True)

    # ------------------------------------------------------------------
    # STEP 4: Arm 1 — Matched-Budget Open-Loop Sampling (`PublicFirst@K*` & `MBR-Exec@K*`)
    # ------------------------------------------------------------------
    t_s4 = time.time()
    cl_gen_budgets_200 = {
        "Arm_2a_1pass": sum(st["gen_tokens"] for st in arm2a1_states),
        "Arm_2a_ens": sum(st["gen_tokens"] for st in arm2a_ens_states),
        "Arm_2b": sum(st["gen_tokens"] for st in arm2b_states),
        "Arm_3": sum(st["gen_tokens"] for st in arm3_states),
    }
    max_cl_gen_200 = max(cl_gen_budgets_200.values())

    eval_code_pids = [t["code_prompt_ids"] for t in eval_tasks]
    arm1_gens_by_k: list[list[dict[str, Any]]] = []
    arm1_nlls_by_k: list[list[float]] = []
    arm1_reps_by_k: list[list[dict[str, Any]]] = []
    arm1_gt_by_k: list[list[dict[str, Any]]] = []

    cum_arm1_gen = 0
    k_curr = 0
    k_min_curve = 8
    k_hard_cap = 20

    while k_curr < k_min_curve or (cum_arm1_gen < max_cl_gen_200 and k_curr < k_hard_cap):
        k_curr += 1
        k_gens = batched_generate_from_prompt_ids(
            model=model,
            tok=tok,
            prompt_ids_list=eval_code_pids,
            max_new_tokens=256,
            temperature=0.7,
            top_p=0.95,
            micro_batch_size=32,
            seed_offset=60000 + k_curr * 500,
        )
        k_nlls = extract_sequence_mean_nll(
            model=model,
            tok=tok,
            prompt_ids_list=eval_code_pids,
            gen_ids_list=[g["gen_ids"] for g in k_gens],
            micro_batch_size=16,
        )
        k_reps = [
            evaluate_candidate_sensors(
                prompt=t["prompt"],
                entry_point=t["entry_point"],
                public_assert=t["public_assert"],
                candidate_code=g["text"],
                blind_spec_asserts=[],
            )
            for t, g in zip(eval_tasks, k_gens)
        ]
        k_gt = [
            evaluate_ground_truth(r["clean_code"], t["mbpp_base_script"], t["mbpp_plus_script"])
            for r, t in zip(k_reps, eval_tasks)
        ]
        arm1_gens_by_k.append(k_gens)
        arm1_nlls_by_k.append(k_nlls)
        arm1_reps_by_k.append(k_reps)
        arm1_gt_by_k.append(k_gt)
        cum_arm1_gen += sum(g["n_gen_tokens"] for g in k_gens)

    arm1_cum_gen_by_k: dict[int, int] = {}
    arm1_cum_prompt_by_k: dict[int, int] = {}
    arm1_scaling_curve: list[dict[str, Any]] = []
    run_g = 0
    run_p = 0

    for kv in range(1, k_curr + 1):
        run_g += sum(g["n_gen_tokens"] for g in arm1_gens_by_k[kv - 1])
        run_p += sum(g["n_prompt_tokens"] for g in arm1_gens_by_k[kv - 1])
        arm1_cum_gen_by_k[kv] = run_g
        arm1_cum_prompt_by_k[kv] = run_p

        pf_plus_k: list[int] = []
        mbr_plus_k: list[int] = []
        mbr_base_k: list[int] = []
        for i in range(len(eval_tasks)):
            reps_ik = [arm1_reps_by_k[r][i] for r in range(kv)]
            nlls_ik = [arm1_nlls_by_k[r][i] for r in range(kv)]
            pf_idx = select_public_first_candidate(reps_ik)
            mbr_idx = select_mbr_exec_candidate(reps_ik, nlls_ik)
            pf_plus_k.append(int(arm1_gt_by_k[pf_idx][i]["plus_pass"]))
            mbr_plus_k.append(int(arm1_gt_by_k[mbr_idx][i]["plus_pass"]))
            mbr_base_k.append(int(arm1_gt_by_k[mbr_idx][i]["base_pass"]))

        arm1_scaling_curve.append(
            {
                "k": kv,
                "public_first_mbpp_plus": round(float(np.mean(pf_plus_k)), 6),
                "mbr_exec_mbpp_plus": round(float(np.mean(mbr_plus_k)), 6),
                "mbr_exec_mbpp_base": round(float(np.mean(mbr_base_k)), 6),
                "eval_200_gen_tokens": run_g,
                "eval_200_prompt_tokens": run_p,
            }
        )

    matched_lock = select_matched_budget_k_star(arm1_cum_gen_by_k, cl_gen_budgets_200)
    k_star = int(matched_lock["k_star"])
    print(
        f"[cl02_gpu] Step 4 Arm 1 sampled up to K={k_curr} in {time.time() - t_s4:.1f}s | "
        f"Locked K*={k_star} ({matched_lock['arm1_gen_tokens_at_k_star']:,} >= {max_cl_gen_200:,})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # STEP 5: Ground-Truth Scoring of All Arms & Per-Turn Intermediate Telemetry
    # ------------------------------------------------------------------
    arm1_pf_codes: list[str] = []
    arm1_pf_plus: list[int] = []
    arm1_pf_base: list[int] = []
    arm1_mbr_codes: list[str] = []
    arm1_mbr_plus: list[int] = []
    arm1_mbr_base: list[int] = []

    for i in range(len(eval_tasks)):
        reps_ik = [arm1_reps_by_k[r][i] for r in range(k_star)]
        nlls_ik = [arm1_nlls_by_k[r][i] for r in range(k_star)]
        pf_i = select_public_first_candidate(reps_ik)
        mbr_i = select_mbr_exec_candidate(reps_ik, nlls_ik)
        arm1_pf_codes.append(reps_ik[pf_i]["clean_code"])
        arm1_pf_plus.append(int(arm1_gt_by_k[pf_i][i]["plus_pass"]))
        arm1_pf_base.append(int(arm1_gt_by_k[pf_i][i]["base_pass"]))
        arm1_mbr_codes.append(reps_ik[mbr_i]["clean_code"])
        arm1_mbr_plus.append(int(arm1_gt_by_k[mbr_i][i]["plus_pass"]))
        arm1_mbr_base.append(int(arm1_gt_by_k[mbr_i][i]["base_pass"]))

    def _score_codes(codes: list[str]) -> tuple[list[int], list[int]]:
        gts = [
            evaluate_ground_truth(c, t["mbpp_base_script"], t["mbpp_plus_script"])
            for c, t in zip(codes, eval_tasks)
        ]
        return [int(g["plus_pass"]) for g in gts], [int(g["base_pass"]) for g in gts]

    arm2a1_plus, arm2a1_base = _score_codes([st["curr_code"] for st in arm2a1_states])
    arm2a1_t0_plus, _ = _score_codes([st["t0_code"] for st in arm2a1_states])

    arm2a_ens_codes = [st["curr_code"] for st in arm2a_ens_states]
    arm2a_ens_plus, arm2a_ens_base = _score_codes(arm2a_ens_codes)
    arm2a_ens_t0_plus, _ = _score_codes([st["t0_code"] for st in arm2a_ens_states])

    arm2b_plus, arm2b_base = _score_codes([st["curr_code"] for st in arm2b_states])
    # Note: Arm 2b and Arm 3 share the exact same t=0 modal candidate C_0*!
    arm3_t0_plus = list(arm2a_ens_t0_plus)
    arm3_t1_plus, _ = _score_codes([st["t1_code"] for st in arm3_states])
    arm3_t2_prop_plus = [
        int(evaluate_ground_truth(st["t2_proposal_code"], t["mbpp_base_script"], t["mbpp_plus_script"])["plus_pass"])
        if st["t2_proposal_code"] is not None
        else -1
        for st, t in zip(arm3_states, eval_tasks)
    ]
    arm3_final_plus, arm3_final_base = _score_codes([st["curr_code"] for st in arm3_states])

    yspec_gen_200 = sum(st["yspec_gen_tokens"] for st in eval_init_states)

    eval200_summaries = {
        "Arm_0": summarize_code_arm_metrics(
            arm0_plus_200,
            arm0_base_200,
            arm0_plus_200,
            prompt_tokens=sum(st["gens_3"][0]["n_prompt_tokens"] for st in eval_init_states),
            gen_tokens=sum(st["gens_3"][0]["n_gen_tokens"] for st in eval_init_states),
        ),
        "Arm_1_PublicFirst_at_K_star": summarize_code_arm_metrics(
            arm1_pf_plus,
            arm1_pf_base,
            arm0_plus_200,
            prompt_tokens=arm1_cum_prompt_by_k[k_star],
            gen_tokens=arm1_cum_gen_by_k[k_star],
        ),
        "Arm_1_MBR_Exec_at_K_star": summarize_code_arm_metrics(
            arm1_mbr_plus,
            arm1_mbr_base,
            arm0_plus_200,
            prompt_tokens=arm1_cum_prompt_by_k[k_star],
            gen_tokens=arm1_cum_gen_by_k[k_star],
        ),
        "Arm_2a_1pass": summarize_code_arm_metrics(
            arm2a1_plus,
            arm2a1_base,
            arm0_plus_200,
            prompt_tokens=sum(st["prompt_tokens"] for st in arm2a1_states),
            gen_tokens=sum(st["gen_tokens"] for st in arm2a1_states),
            t0_plus_list=arm2a1_t0_plus,
        ),
        "Arm_2a_ens": summarize_code_arm_metrics(
            arm2a_ens_plus,
            arm2a_ens_base,
            arm0_plus_200,
            prompt_tokens=sum(st["prompt_tokens"] for st in arm2a_ens_states),
            gen_tokens=sum(st["gen_tokens"] for st in arm2a_ens_states),
            t0_plus_list=arm2a_ens_t0_plus,
        ),
        "Arm_2b": summarize_code_arm_metrics(
            arm2b_plus,
            arm2b_base,
            arm0_plus_200,
            prompt_tokens=sum(st["prompt_tokens"] for st in arm2b_states),
            gen_tokens=sum(st["gen_tokens"] for st in arm2b_states),
            yspec_gen_tokens_included=yspec_gen_200,
            t0_plus_list=arm3_t0_plus,
        ),
        "Arm_3": summarize_code_arm_metrics(
            arm3_final_plus,
            arm3_final_base,
            arm0_plus_200,
            prompt_tokens=sum(st["prompt_tokens"] for st in arm3_states),
            gen_tokens=sum(st["gen_tokens"] for st in arm3_states),
            yspec_gen_tokens_included=yspec_gen_200,
            t0_plus_list=arm3_t0_plus,
        ),
    }

    assert (
        eval200_summaries["Arm_1_MBR_Exec_at_K_star"]["total_gen_tokens"]
        >= max(
            eval200_summaries[k]["total_gen_tokens"]
            for k in ("Arm_2a_1pass", "Arm_2a_ens", "Arm_2b", "Arm_3")
        )
    )

    paired_diffs = {
        "Arm_3_minus_Arm_1_MBR_Exec_at_K_star": paired_bootstrap_pass_diff(arm3_final_plus, arm1_mbr_plus),
        "Arm_3_minus_Arm_1_PublicFirst_at_K_star": paired_bootstrap_pass_diff(arm3_final_plus, arm1_pf_plus),
        "Arm_3_minus_Arm_2a_ens": paired_bootstrap_pass_diff(arm3_final_plus, arm2a_ens_plus),
        "Arm_3_minus_Arm_2b": paired_bootstrap_pass_diff(arm3_final_plus, arm2b_plus),
        "Arm_3_minus_Arm_0": paired_bootstrap_pass_diff(arm3_final_plus, arm0_plus_200),
    }
    verdict = evaluate_stage_c_code_verdict(eval200_summaries)

    # Persist complete per-turn intermediate telemetry in per_task_metrics.csv
    csv_cols = [
        "task_id",
        "entry_point",
        "d0_functional",
        "p0_prior",
        "n_blind_spec_asserts",
        "t0_public_fail",
        "t0_fuzz_fail",
        "t0_fuzz_fail_frac",
        "t0_spec_fail",
        "t0_spec_fail_frac",
        "arm0_base",
        "arm0_plus",
        "arm1_public_first_plus",
        "arm1_mbr_exec_base",
        "arm1_mbr_exec_plus",
        "arm2a_1pass_plus",
        "arm2a_ens_plus",
        "arm2b_plus",
        "arm2b_turns",
        "arm3_t0_plus",
        "arm3_t1_plus",
        "arm3_t2_proposal_plus",
        "arm3_final_base",
        "arm3_final_plus",
        "arm3_turns",
        "arm3_damped_t0",
        "arm3_cov_inflated",
        "arm3_metropolis_rejects",
        "arm3_gen_tokens_with_yspec",
    ]
    with (args.out_dir / "per_task_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols)
        writer.writeheader()
        for i, t in enumerate(eval_tasks):
            st3 = arm3_states[i]
            rep0 = st3["t0_rep"]
            writer.writerow(
                {
                    "task_id": t["task_id"],
                    "entry_point": t["entry_point"],
                    "d0_functional": st3["d0_functional"],
                    "p0_prior": st3["p0"],
                    "n_blind_spec_asserts": len(eval_init_states[i]["blind_spec_asserts"]),
                    "t0_public_fail": rep0["public_fail"],
                    "t0_fuzz_fail": rep0["fuzz_fail"],
                    "t0_fuzz_fail_frac": rep0["fuzz_fail_frac"],
                    "t0_spec_fail": rep0["spec_fail"],
                    "t0_spec_fail_frac": rep0["spec_fail_frac"],
                    "arm0_base": arm0_base_200[i],
                    "arm0_plus": arm0_plus_200[i],
                    "arm1_public_first_plus": arm1_pf_plus[i],
                    "arm1_mbr_exec_base": arm1_mbr_base[i],
                    "arm1_mbr_exec_plus": arm1_mbr_plus[i],
                    "arm2a_1pass_plus": arm2a1_plus[i],
                    "arm2a_ens_plus": arm2a_ens_plus[i],
                    "arm2b_plus": arm2b_plus[i],
                    "arm2b_turns": len(arm2b_states[i]["turns"]) - 1,
                    "arm3_t0_plus": arm3_t0_plus[i],
                    "arm3_t1_plus": arm3_t1_plus[i],
                    "arm3_t2_proposal_plus": arm3_t2_prop_plus[i],
                    "arm3_final_base": arm3_final_base[i],
                    "arm3_final_plus": arm3_final_plus[i],
                    "arm3_turns": len(st3["turns"]) - 1,
                    "arm3_damped_t0": st3["damped_t0"],
                    "arm3_cov_inflated": st3["cov_inflated"],
                    "arm3_metropolis_rejects": st3["metropolis_rejects"],
                    "arm3_gen_tokens_with_yspec": st3["gen_tokens"],
                }
            )

    # Persist full [200 x K_max] pass matrix for offline post-hoc analysis
    arm1_pass_matrix = {
        "k_sampled_total": k_curr,
        "k_star": k_star,
        "task_ids": [t["task_id"] for t in eval_tasks],
        "public_pass_matrix_200xK": [
            [int(not arm1_reps_by_k[r][i]["public_fail"]) for r in range(k_curr)]
            for i in range(len(eval_tasks))
        ],
        "mbpp_base_pass_matrix_200xK": [
            [int(arm1_gt_by_k[r][i]["base_pass"]) for r in range(k_curr)]
            for i in range(len(eval_tasks))
        ],
        "mbpp_plus_pass_matrix_200xK": [
            [int(arm1_gt_by_k[r][i]["plus_pass"]) for r in range(k_curr)]
            for i in range(len(eval_tasks))
        ],
        "mean_nll_matrix_200xK": [
            [round(float(arm1_nlls_by_k[r][i]), 5) for r in range(k_curr)]
            for i in range(len(eval_tasks))
        ],
    }

    decoded_4 = select_4_decoded_code_traces(
        eval_tasks=eval_tasks,
        eval_init_states=eval_init_states,
        arm0_plus=arm0_plus_200,
        arm1_mbr_codes=arm1_mbr_codes,
        arm1_mbr_plus=arm1_mbr_plus,
        arm2a_ens_codes=arm2a_ens_codes,
        arm2a_ens_plus=arm2a_ens_plus,
        arm2b_states=arm2b_states,
        arm2b_plus=arm2b_plus,
        arm3_states=arm3_states,
        arm3_t0_plus=arm3_t0_plus,
        arm3_final_plus=arm3_final_plus,
    )
    (args.out_dir / "decoded_code_traces.json").write_text(
        json.dumps(decoded_4, indent=2) + "\n", encoding="utf-8"
    )

    arm3_loop_diagnostics = {
        "n_eval_tasks": len(eval_tasks),
        "t0_public_fail_count": sum(1 for st in arm3_states if st["t0_rep"]["public_fail"]),
        "t0_fuzz_fail_count": sum(1 for st in arm3_states if st["t0_rep"]["fuzz_fail"]),
        "t0_spec_fail_count": sum(1 for st in arm3_states if st["t0_rep"]["spec_fail"]),
        "t0_damped_count": sum(1 for st in arm3_states if st["damped_t0"]),
        "turn1_executed_count": sum(1 for st in arm3_states if len(st["turns"]) >= 2),
        "turn2_executed_count": sum(1 for st in arm3_states if len(st["turns"]) >= 3),
        "cov_inflated_count": sum(1 for st in arm3_states if st["cov_inflated"]),
        "total_metropolis_rejections": sum(st["metropolis_rejects"] for st in arm3_states),
        "tasks_with_metropolis_rejection": sum(1 for st in arm3_states if st["metropolis_rejects"] >= 1),
    }

    results_obj = {
        "experiment": "Exp_CL_02",
        "seed": SEED,
        "model_id": model_id,
        "benchmark": "evalplus/mbppplus",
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
        "paired_bootstrap_mbpp_plus_diffs": paired_diffs,
        "arm1_scaling_curve": arm1_scaling_curve,
        "arm1_pass_matrix": arm1_pass_matrix,
    }
    (args.out_dir / "results.json").write_text(
        json.dumps(results_obj, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "report.md").write_text(render_report_md(results_obj), encoding="utf-8")
    print(
        f"[cl02_gpu] FINISHED in {results_obj['gpu_runner_wall_time_sec']:.1f}s | "
        f"VERDICT = {verdict['primary_verdict']} | Peak VRAM = {results_obj['peak_vram_gib']:.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
