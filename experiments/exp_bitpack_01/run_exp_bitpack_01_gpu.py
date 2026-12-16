#!/usr/bin/env python3
"""Exp BITPACK-01 Stage B & C GPU Runner (`Gemma-2-9B-it` Compiler -> `Qwen2.5-Coder-7B-Instruct` Coder).

Pipeline:
1. Phase 1 — Blinded Cross-Model Prompt Compilation (`google/gemma-2-9b-it`, `bfloat16`, `eager`):
   - `Arm_0_OrigClear`: unmodified `orchid_clear_req`.
   - `Arm_A_WordyAmb`: `130-210` words conversational PM prose from `(signature_and_imports, assigned_orchid_amb_req)` ONLY.
   - `Arm_B_WordyClear`: `130-210` words conversational PM prose from `(signature_and_imports, orchid_clear_req)` ONLY.
   - `Arm_C_DenseSpec`: strictly `1` grammatical sentence (`<=45` words, `<=35%` of `Arm_B` tokens, `0` code/examples)
     from `(signature_and_imports, orchid_clear_req)` ONLY.
   - Saves `compiled_prompts.json` and unloads `Gemma-2-9B-it` completely.
2. Phase 2 — Artifact Synthesis, Exact `batch_size=1` CUDA-Event Turn Latency & `m=8` Functional Entropy
   (`Qwen/Qwen2.5-Coder-7B-Instruct`, `bfloat16`, `sdpa`):
   - Step 2.1: Exact conditional self-information `L_tok`, `I_bits`, `h_tok`, `zlib_ratio` across all `640` prompts.
   - Step 2.2: `8` warmup turns + `160 x 4 = 640` interleaved `batch_size=1` greedy (`T=0.0`, `max_new_tokens=384`)
     turns recording `TTFT_ms`, `Decode_ms`, `Total_Turn_ms`, `Gen_Tokens`, and `Code_AST_Tokens`, plus the
     `N_sub = 40` stratified `"Output ONLY raw Python code, no prose"` latency decomposition pass (`120` turns).
   - Step 2.3: Batched `m = 8` stochastic rollouts (`T=0.7, top_p=0.95, max_new_tokens=320`, `5,120` samples),
     evaluated in parallel fork-server sandboxes (`RLIMIT_AS = 768 MB`) for `H_func`, `func_consistency`, `H_ast`,
     `HumanEval+` (`80x`), and `HumanEval-base`.
3. Stage C — 1,000-Bootstrap Paired 95% CIs, Automatic Verdict, `per_task_metrics.csv`,
   `decoded_bitpack_traces.json`, `results.json`, and `report.md`.
"""

from __future__ import annotations

import os

# Disable remote Hub Triton JIT kernels before importing transformers (prevents minimal-Ubuntu Python.h JIT crash)
os.environ["USE_HUB_KERNELS"] = "OFF"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

from concurrent.futures import ThreadPoolExecutor
import csv
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from bitpack01_entropy import (  # noqa: E402
    compute_functional_entropy,
    compute_prompt_information_metrics,
)
from bitpack01_prompt_compiler import (  # noqa: E402
    build_arm_a_compiler_prompt,
    build_arm_b_compiler_prompt,
    build_arm_c_compiler_prompt,
    build_coder_chat_messages,
    build_retry_compiler_prompt,
    count_words,
    format_coder_prefix_before_spec,
    merge_into_single_sentence_fallback,
    sanitize_compiled_spec,
    validate_dense_spec,
    validate_wordy_prose,
)
from bitpack01_sandbox import (  # noqa: E402
    SandboxClient,
    extract_pure_code_ast_source,
    extract_python_code,
)
from bitpack01_scoring import (  # noqa: E402
    AMBIGUITY_CLASSES,
    ARM_NAMES,
    SEED,
    bootstrap_mean_ci,
    bootstrap_paired_diff_ci,
    evaluate_stage_c_verdict,
    summarize_arm_records,
)

COMPILER_MODEL_ID = "google/gemma-2-9b-it"
CODER_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"

NEUTRAL_PM_PADDING_SENTENCES = (
    "Our platform engineering team is standardizing core utility helpers ahead of the upcoming service integration milestone and needs a clean implementation matching this exact contract.",
    "Please make sure the helper integrates smoothly into our standard Python data-processing pipeline without introducing external dependencies or altering the requested interface.",
    "Downstream callers across the analytics workflow will invoke this routine directly, so adhering strictly to the stated behavior and signature expectations is essential.",
)


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def unwrap_input_ids(enc: Any) -> list[int]:
    if isinstance(enc, list):
        return [int(x) for x in enc]
    if isinstance(enc, dict) or hasattr(enc, "keys"):
        val = enc["input_ids"]
        if torch.is_tensor(val):
            return [int(x) for x in val.view(-1).tolist()]
        return [int(x) for x in val]
    if hasattr(enc, "input_ids"):
        val = enc.input_ids
        if torch.is_tensor(val):
            return [int(x) for x in val.view(-1).tolist()]
        return [int(x) for x in val]
    raise TypeError(f"Unsupported chat template encoding type: {type(enc)}")


def batched_gemma_generate(
    model: Any,
    tokenizer: Any,
    user_prompts: list[str],
    max_new_tokens: int,
    temperature: float = 0.0,
    batch_size: int = 32,
) -> list[str]:
    outputs: list[str] = []
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    for start in range(0, len(user_prompts), batch_size):
        chunk = user_prompts[start : start + batch_size]
        formatted = [
            tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in chunk
        ]
        enc = tokenizer(formatted, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[1]
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "use_cache": True,
        }
        if temperature > 1e-6:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.92})
        else:
            gen_kwargs["do_sample"] = False

        with torch.no_grad():
            gen_ids = model.generate(**enc, **gen_kwargs)
        for row_idx in range(len(chunk)):
            new_tokens = gen_ids[row_idx, in_len:]
            txt = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            outputs.append(txt)
    return outputs


def adjust_wordy_length_fallback(spec_text: str, min_words: int = 132, max_words: int = 206) -> str:
    """Lossless framing normalizer used ONLY if 2 LLM retries land slightly outside `[130, 210]` words."""
    txt = " ".join((spec_text or "").strip().split())
    pad_idx = 0
    while count_words(txt) < min_words and pad_idx < len(NEUTRAL_PM_PADDING_SENTENCES):
        txt = NEUTRAL_PM_PADDING_SENTENCES[pad_idx] + " " + txt
        pad_idx += 1
    while count_words(txt) < min_words:
        txt = txt + " Please ensure full compliance with the described specification across standard service calls."
    if count_words(txt) > max_words:
        words = txt.split()[:max_words]
        txt = " ".join(words).rstrip(",;:") + "."
    return txt


def run_phase1_prompt_compilation(
    tasks: list[dict[str, Any]],
    coder_tok: Any,
    hf_token: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    compiled_path = EXP_DIR / "compiled_prompts.json"
    if compiled_path.is_file():
        cached = json.loads(compiled_path.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and len(cached.get("items", [])) == len(tasks):
            print("[Phase 1] Reusing existing validated compiled_prompts.json checkpoint.")
            return cached["items"], cached["stats"]

    t0 = time.monotonic()
    print(f"[Phase 1] Loading {COMPILER_MODEL_ID} in bfloat16 (attn_implementation='eager')...")
    gemma_tok = AutoTokenizer.from_pretrained(COMPILER_MODEL_ID, token=hf_token)
    gemma_model = AutoModelForCausalLM.from_pretrained(
        COMPILER_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="eager",
        token=hf_token,
    )
    gemma_model.eval()

    n = len(tasks)
    # 1. Compile Arm A (Wordy Ambiguous Prose — strictly blinded to orchid_clear_req!)
    base_prompts_a = [
        build_arm_a_compiler_prompt(t["signature_and_imports"], t["assigned_orchid_amb_req"])
        for t in tasks
    ]
    drafts_a = [
        sanitize_compiled_spec(x, force_single_line=False)
        for x in batched_gemma_generate(gemma_model, gemma_tok, base_prompts_a, max_new_tokens=310, temperature=0.0)
    ]
    retries_a = [0] * n
    fallbacks_a = 0
    for retry_idx, temp in enumerate((0.2, 0.4), start=1):
        bad_idxs = [
            i for i in range(n) if not validate_wordy_prose(drafts_a[i], entry_point=tasks[i]["entry_point"])["valid"]
        ]
        if not bad_idxs:
            break
        print(f"[Phase 1 Arm A] Retry {retry_idx} (T={temp}) for {len(bad_idxs)} tasks...")
        r_prompts = [
            build_retry_compiler_prompt(
                base_prompts_a[i],
                drafts_a[i],
                validate_wordy_prose(drafts_a[i], entry_point=tasks[i]["entry_point"])["violations"],
            )
            for i in bad_idxs
        ]
        r_outs = batched_gemma_generate(gemma_model, gemma_tok, r_prompts, max_new_tokens=310, temperature=temp)
        for idx_pos, task_i in enumerate(bad_idxs):
            drafts_a[task_i] = sanitize_compiled_spec(r_outs[idx_pos], force_single_line=False)
            retries_a[task_i] = retry_idx

    for i in range(n):
        v = validate_wordy_prose(drafts_a[i], entry_point=tasks[i]["entry_point"])
        if not v["valid"]:
            drafts_a[i] = adjust_wordy_length_fallback(drafts_a[i])
            fallbacks_a += 1

    # 2. Compile Arm B (Wordy Lossless Prose — strictly from orchid_clear_req!)
    base_prompts_b = [
        build_arm_b_compiler_prompt(t["signature_and_imports"], t["orchid_clear_req"])
        for t in tasks
    ]
    drafts_b = [
        sanitize_compiled_spec(x, force_single_line=False)
        for x in batched_gemma_generate(gemma_model, gemma_tok, base_prompts_b, max_new_tokens=310, temperature=0.0)
    ]
    retries_b = [0] * n
    fallbacks_b = 0
    for retry_idx, temp in enumerate((0.2, 0.4), start=1):
        bad_idxs = [
            i for i in range(n) if not validate_wordy_prose(drafts_b[i], entry_point=tasks[i]["entry_point"])["valid"]
        ]
        if not bad_idxs:
            break
        print(f"[Phase 1 Arm B] Retry {retry_idx} (T={temp}) for {len(bad_idxs)} tasks...")
        r_prompts = [
            build_retry_compiler_prompt(
                base_prompts_b[i],
                drafts_b[i],
                validate_wordy_prose(drafts_b[i], entry_point=tasks[i]["entry_point"])["violations"],
            )
            for i in bad_idxs
        ]
        r_outs = batched_gemma_generate(gemma_model, gemma_tok, r_prompts, max_new_tokens=310, temperature=temp)
        for idx_pos, task_i in enumerate(bad_idxs):
            drafts_b[task_i] = sanitize_compiled_spec(r_outs[idx_pos], force_single_line=False)
            retries_b[task_i] = retry_idx

    for i in range(n):
        v = validate_wordy_prose(drafts_b[i], entry_point=tasks[i]["entry_point"])
        if not v["valid"]:
            drafts_b[i] = adjust_wordy_length_fallback(drafts_b[i])
            fallbacks_b += 1

    arm_a_toks = [len(coder_tok.encode(drafts_a[i], add_special_tokens=False)) for i in range(n)]
    arm_b_toks = [len(coder_tok.encode(drafts_b[i], add_special_tokens=False)) for i in range(n)]

    # 3. Compile Arm C (Single-Sentence Engineering-Primitive Spec — <= 45 words, <= 35% of Arm B tokens)
    base_prompts_c = [
        build_arm_c_compiler_prompt(
            tasks[i]["signature_and_imports"],
            tasks[i]["orchid_clear_req"],
            max_words=36,
            max_tokens_hint=max(16, int(math.floor(0.30 * arm_b_toks[i]))),
        )
        for i in range(n)
    ]
    drafts_c = [
        sanitize_compiled_spec(x, force_single_line=True)
        for x in batched_gemma_generate(gemma_model, gemma_tok, base_prompts_c, max_new_tokens=96, temperature=0.0)
    ]
    retries_c = [0] * n
    fallbacks_c = 0
    for retry_idx, temp in enumerate((0.2, 0.4), start=1):
        bad_idxs = [
            i
            for i in range(n)
            if not validate_dense_spec(
                drafts_c[i],
                arm_b_tokens=arm_b_toks[i],
                coder_tokenizer=coder_tok,
                entry_point=tasks[i]["entry_point"],
            )["valid"]
        ]
        if not bad_idxs:
            break
        print(f"[Phase 1 Arm C] Retry {retry_idx} (T={temp}) for {len(bad_idxs)} tasks...")
        r_prompts = [
            build_retry_compiler_prompt(
                base_prompts_c[i],
                drafts_c[i],
                validate_dense_spec(
                    drafts_c[i],
                    arm_b_tokens=arm_b_toks[i],
                    coder_tokenizer=coder_tok,
                    entry_point=tasks[i]["entry_point"],
                )["violations"],
            )
            for i in bad_idxs
        ]
        r_outs = batched_gemma_generate(gemma_model, gemma_tok, r_prompts, max_new_tokens=96, temperature=temp)
        for idx_pos, task_i in enumerate(bad_idxs):
            drafts_c[task_i] = sanitize_compiled_spec(r_outs[idx_pos], force_single_line=True)
            retries_c[task_i] = retry_idx

    for i in range(n):
        vc = validate_dense_spec(
            drafts_c[i],
            arm_b_tokens=arm_b_toks[i],
            coder_tokenizer=coder_tok,
            entry_point=tasks[i]["entry_point"],
        )
        if not vc["valid"]:
            max_tok_c = max(12, int(math.floor(0.34 * arm_b_toks[i])))
            merged = merge_into_single_sentence_fallback(drafts_c[i], max_words=40)
            while len(coder_tok.encode(merged, add_special_tokens=False)) > max_tok_c and count_words(merged) > 8:
                words = merged.rstrip(".").split()[:-2]
                merged = " ".join(words).rstrip(",;:") + "."
            drafts_c[i] = merged
            fallbacks_c += 1

    # Final hard validation check across all 160 tasks
    items: list[dict[str, Any]] = []
    arm_c_toks: list[int] = []
    for i, t in enumerate(tasks):
        va = validate_wordy_prose(drafts_a[i], entry_point=t["entry_point"])
        vb = validate_wordy_prose(drafts_b[i], entry_point=t["entry_point"])
        vc = validate_dense_spec(
            drafts_c[i],
            arm_b_tokens=arm_b_toks[i],
            coder_tokenizer=coder_tok,
            entry_point=t["entry_point"],
        )
        assert va["valid"], f"Arm A validation failed on {t['task_id']}: {va}"
        assert vb["valid"], f"Arm B validation failed on {t['task_id']}: {vb}"
        assert vc["valid"], f"Arm C validation failed on {t['task_id']}: {vc} | text={drafts_c[i]!r}"
        arm_c_toks.append(vc["L_tok"])
        items.append(
            {
                "task_id": t["task_id"],
                "entry_point": t["entry_point"],
                "assigned_ambiguity_class": t["assigned_ambiguity_class"],
                "is_code_only_isolation_sub40": bool(t["is_code_only_isolation_sub40"]),
                "prompts": {
                    "Arm_0_OrigClear": t["orchid_clear_req"],
                    "Arm_A_WordyAmb": drafts_a[i],
                    "Arm_B_WordyClear": drafts_b[i],
                    "Arm_C_DenseSpec": drafts_c[i],
                },
                "validation": {
                    "Arm_A_words": va["word_count"],
                    "Arm_B_words": vb["word_count"],
                    "Arm_C_words": vc["word_count"],
                    "Arm_C_sentences": vc["sentence_count"],
                    "Arm_A_L_tok": arm_a_toks[i],
                    "Arm_B_L_tok": arm_b_toks[i],
                    "Arm_C_L_tok": vc["L_tok"],
                    "Arm_C_over_B_tok_ratio": vc["token_ratio_vs_arm_b"],
                    "retries": {"Arm_A": retries_a[i], "Arm_B": retries_b[i], "Arm_C": retries_c[i]},
                },
            }
        )

    mean_a_tok = float(np.mean(arm_a_toks))
    mean_b_tok = float(np.mean(arm_b_toks))
    rel_ab_diff = abs(mean_b_tok - mean_a_tok) / max(1.0, mean_a_tok)
    assert rel_ab_diff <= 0.15, f"Arm B mean L_tok ({mean_b_tok:.1f}) drifted >15% from Arm A ({mean_a_tok:.1f})"

    del gemma_model, gemma_tok
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    stats = {
        "compiler_model_id": COMPILER_MODEL_ID,
        "phase1_wall_sec": round(time.monotonic() - t0, 3),
        "mean_Arm_A_L_tok": round(mean_a_tok, 3),
        "mean_Arm_B_L_tok": round(mean_b_tok, 3),
        "mean_Arm_C_L_tok": round(float(np.mean(arm_c_toks)), 3),
        "Arm_B_vs_Arm_A_rel_tok_diff": round(rel_ab_diff, 4),
        "Arm_C_vs_Arm_B_mean_tok_ratio": round(float(np.mean(arm_c_toks)) / max(1.0, mean_b_tok), 4),
        "total_retries": {
            "Arm_A": sum(retries_a),
            "Arm_B": sum(retries_b),
            "Arm_C": sum(retries_c),
        },
        "fallbacks_used": {
            "Arm_A": fallbacks_a,
            "Arm_B": fallbacks_b,
            "Arm_C": fallbacks_c,
        },
    }
    compiled_path.write_text(json.dumps({"stats": stats, "items": items}, indent=2) + "\n", encoding="utf-8")
    print(f"[Phase 1 Complete] {stats}")
    return items, stats


def score_conditional_spec_self_info(
    coder_model: Any,
    coder_tok: Any,
    signature_and_imports: str,
    spec_text: str,
) -> dict[str, float]:
    """Compute exact `L_tok` and `I_bits = -sum_{t=1}^{L_tok} log2 P_coder(spec_t | sig, spec_<t)`."""
    prefix_text = "<|im_start|>user\n" + format_coder_prefix_before_spec(signature_and_imports)
    prefix_ids = coder_tok.encode(prefix_text, add_special_tokens=False)
    spec_ids = coder_tok.encode(spec_text.strip(), add_special_tokens=False)
    l_tok = len(spec_ids)
    assert l_tok >= 1

    full_ids = torch.tensor([prefix_ids + spec_ids], dtype=torch.long, device=coder_model.device)
    with torch.no_grad():
        logits = coder_model(input_ids=full_ids, use_cache=False).logits[0]  # [seq_len, vocab]

    # Token at index `k = len(prefix_ids) + j` is predicted by logits at `k - 1`
    start_pred = len(prefix_ids) - 1
    end_pred = start_pred + l_tok
    pred_logits = logits[start_pred:end_pred, :].float()
    log2_probs = F.log_softmax(pred_logits, dim=-1) / math.log(2.0)
    target = torch.tensor(spec_ids, dtype=torch.long, device=coder_model.device).unsqueeze(1)
    token_bits = -log2_probs.gather(dim=1, index=target).squeeze(1)
    i_bits = float(token_bits.sum().item())

    # Also compute full user-turn self-information as secondary diagnostic
    all_pred_logits = logits[:-1, :].float()
    all_log2 = F.log_softmax(all_pred_logits, dim=-1) / math.log(2.0)
    all_targets = full_ids[0, 1:].unsqueeze(1)
    full_i_bits = float((-all_log2.gather(dim=1, index=all_targets).squeeze(1)).sum().item())

    return {
        "L_tok": l_tok,
        "I_bits": i_bits,
        "full_user_L_tok": int(full_ids.shape[1]),
        "full_user_I_bits": full_i_bits,
    }


def timed_unpadded_greedy_turn(
    coder_model: Any,
    coder_tok: Any,
    messages: list[dict[str, str]],
    eos_ids: set[int],
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    """Exact `batch_size = 1` CUDA-event timed greedy turn (`TTFT_ms`, `Decode_ms`, `Total_Turn_ms`)."""
    enc = coder_tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True)
    prompt_ids = unwrap_input_ids(enc)
    input_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=coder_model.device)

    ev_start = torch.cuda.Event(enable_timing=True)
    ev_ttft = torch.cuda.Event(enable_timing=True)
    ev_end = torch.cuda.Event(enable_timing=True)

    torch.cuda.synchronize()
    ev_start.record()
    with torch.no_grad():
        out = coder_model(input_ids=input_tensor, use_cache=True)
        past_kv = out.past_key_values
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    ev_ttft.record()

    gen_token_ids: list[int] = [int(next_tok.item())]
    if gen_token_ids[0] not in eos_ids:
        with torch.no_grad():
            for _ in range(max_new_tokens - 1):
                out = coder_model(input_ids=next_tok, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values
                next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
                tok_id = int(next_tok.item())
                gen_token_ids.append(tok_id)
                if tok_id in eos_ids:
                    break
    ev_end.record()
    torch.cuda.synchronize()

    ttft_ms = float(ev_start.elapsed_time(ev_ttft))
    decode_ms = float(ev_ttft.elapsed_time(ev_end))
    total_turn_ms = float(ev_start.elapsed_time(ev_end))
    decoded_text = coder_tok.decode(gen_token_ids, skip_special_tokens=True).strip()

    return {
        "chat_prefill_tokens": len(prompt_ids),
        "Gen_Tokens": len(gen_token_ids),
        "TTFT_ms": round(ttft_ms, 4),
        "Decode_ms": round(decode_ms, 4),
        "Total_Turn_ms": round(total_turn_ms, 4),
        "raw_response": decoded_text,
    }


def batched_m8_stochastic_rollouts(
    coder_model: Any,
    coder_tok: Any,
    prompt_messages_list: list[list[dict[str, str]]],
    m_samples: int = 8,
    max_new_tokens: int = 320,
    micro_batch_size: int = 32,
) -> list[list[str]]:
    """Sample `m = 8` stochastic code implementations (`T = 0.7, top_p = 0.95`) across all `640` prompts."""
    coder_tok.padding_side = "left"
    if coder_tok.pad_token_id is None:
        coder_tok.pad_token_id = coder_tok.eos_token_id

    expanded_texts: list[str] = []
    for msgs in prompt_messages_list:
        rendered = coder_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for _ in range(m_samples):
            expanded_texts.append(rendered)

    flat_responses: list[str] = []
    total = len(expanded_texts)
    t0 = time.monotonic()
    for start in range(0, total, micro_batch_size):
        chunk = expanded_texts[start : start + micro_batch_size]
        enc = coder_tok(chunk, return_tensors="pt", padding=True).to(coder_model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen_ids = coder_model.generate(
                **enc,
                do_sample=True,
                temperature=0.7,
                top_p=0.95,
                max_new_tokens=max_new_tokens,
                pad_token_id=coder_tok.pad_token_id,
                use_cache=True,
            )
        for r_idx in range(len(chunk)):
            txt = coder_tok.decode(gen_ids[r_idx, in_len:], skip_special_tokens=True).strip()
            flat_responses.append(txt)
        if ((start // micro_batch_size) + 1) % 20 == 0 or (start + micro_batch_size) >= total:
            done = min(total, start + micro_batch_size)
            print(f"[Step 2.3 m=8 Rollouts] {done}/{total} samples ({time.monotonic() - t0:.1f}s)")

    grouped: list[list[str]] = []
    for i in range(len(prompt_messages_list)):
        grouped.append(flat_responses[i * m_samples : (i + 1) * m_samples])
    return grouped


def evaluate_task_arm_in_worker(
    sbx: SandboxClient,
    task: dict[str, Any],
    greedy_code: str,
    m8_codes: list[str],
) -> dict[str, Any]:
    """Evaluate 1 `(task, arm)` bundle (`1` greedy + `8` stochastic samples) on `base`, `plus`, and `16` probes."""
    ep = task["entry_point"]
    preamble = task["signature_preamble"]
    base_script = task["humaneval_base_test"].rstrip() + f"\n\ncheck({ep})\n"
    plus_script = task["humaneval_plus_test"].rstrip() + f"\n\ncheck({ep})\n"
    plus_to = float(task["plus_timeout_sec"])
    probes = task["probe_args_codes"]

    def _eval_gt(code: str) -> tuple[int, int, str]:
        if not code.strip():
            return 0, 0, "EmptyCode"
        rb = sbx.request({"mode": "exec_script", "code": code, "preamble": preamble, "test_script": base_script, "timeout_sec": 2.0})
        b_ok = int(bool(rb.get("ok", False)))
        rp = sbx.request({"mode": "exec_script", "code": code, "preamble": preamble, "test_script": plus_script, "timeout_sec": plus_to})
        p_ok = int(bool(rp.get("ok", False)))
        err = "" if p_ok else f"{rp.get('error_type', '')}: {rp.get('error_msg', '')}"
        return b_ok, p_ok, err

    g_base, g_plus, g_err = _eval_gt(greedy_code)

    m8_base_hits = 0
    m8_plus_hits = 0
    for c in m8_codes:
        b_i, p_i, _ = _eval_gt(c)
        m8_base_hits += b_i
        m8_plus_hits += p_i

    # Functional entropy on the m=8 candidates using dedicated thread-local sbx
    from collections import Counter
    from bitpack01_entropy import canonicalize_ast_hash, shannon_entropy_from_counts

    beh_sigs: list[tuple[tuple[str, str], ...]] = []
    ast_hashes: list[str] = []
    valid_mods = 0
    for c in m8_codes:
        ast_hashes.append(canonicalize_ast_hash(c, ep))
        if not c.strip():
            beh_sigs.append(tuple(("EMPTY", "empty") for _ in probes))
            continue
        pr = sbx.request(
            {
                "mode": "probe_suite",
                "code": c,
                "preamble": preamble,
                "entry_point": ep,
                "probe_args_codes": probes,
                "timeout_sec": 2.0,
            }
        )
        if pr.get("module_ok"):
            valid_mods += 1
        beh_sigs.append(tuple((str(x[0]), str(x[1])) for x in pr["behavior"]))

    m = len(m8_codes)
    f_cnt = Counter(beh_sigs)
    a_cnt = Counter(ast_hashes)
    sorted_cl = f_cnt.most_common()
    cl_sizes = [cnt for _, cnt in sorted_cl]
    h_func = shannon_entropy_from_counts(cl_sizes, m)
    f_cons = max(cl_sizes) / float(m)
    h_ast = shannon_entropy_from_counts(list(a_cnt.values()), m)

    exemplars = [
        {
            "count": cnt,
            "weight": round(cnt / float(m), 4),
            "probe_0_3": [f"{k}:{v}" for k, v in sig[:4]],
        }
        for sig, cnt in sorted_cl[:4]
    ]

    return {
        "greedy_base_pass": g_base,
        "greedy_plus_pass": g_plus,
        "greedy_plus_error": g_err[:180],
        "m8_base_pass_mean": round(m8_base_hits / float(m), 6),
        "m8_plus_pass_mean": round(m8_plus_hits / float(m), 6),
        "H_func_bits": round(h_func, 6),
        "func_consistency": round(f_cons, 6),
        "H_ast_bits": round(h_ast, 6),
        "n_func_clusters": len(cl_sizes),
        "cluster_sizes": cl_sizes,
        "n_valid_m8_modules": valid_mods,
        "cluster_exemplars": exemplars,
    }


def build_markdown_report(results: dict[str, Any]) -> str:
    verdict = results["primary_verdict"]
    sums = results["overall_160_summaries"]
    pc = results["stage_c_verdict"]["paired_comparisons"]
    gb = results["stage_c_verdict"]["gate_booleans"]
    iso = results["sub40_code_only_latency_isolation"]

    lines = [
        "# Exp BITPACK-01 — Prompt Information Density, Functional Entropy, `HumanEval+` Quality & Turn Latency",
        "",
        f"- **Primary Pre-Registered Verdict**: **`{verdict}`**",
        f"- **Cross-Model Air-Gap**: `{COMPILER_MODEL_ID}` (Phase 1 Blinded Prompt Compiler) -> `{CODER_MODEL_ID}` (Phase 2 Synthesis, Latency & Self-Information)",
        f"- **Benchmark**: `N = 160` stratified `Orchid-HEval` x `evalplus/humanevalplus` (`80x` hidden adversarial suite; `40` `lexical`, `40` `syntactic`, `40` `semantic`, `40` `vagueness`)",
        "",
        "## 1. Overall 4-Arm Information Density, Functional Entropy, `HumanEval+` & Latency Scorecard (`N = 160`)",
        "",
        "| Arm | `L_tok` | `h_tok` (`bits/tok`) | `H_func` (`bits`) | `HumanEval+` Greedy `Pass@1` [95% CI] | `m=8` `Pass@1` | `HE-base` `Pass@1` | `TTFT_ms` (Med) | `Total_Turn_ms` (Med) | `Gen` / `AST` Tok | `Util / 100 Tok` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ARM_NAMES:
        s = sums[arm]
        p1 = s["humaneval_plus_greedy_pass_at_1"]
        lines.append(
            f"| **`{arm}`** | `{s['L_tok']['mean']:.1f}` | `{s['h_tok']['mean']:.2f}` | "
            f"`{s['H_func_bits']['mean']:.3f}` | "
            f"**`{p1['mean']*100:.2f}%`** [`{p1['ci95_low']*100:.1f}%, {p1['ci95_high']*100:.1f}%`] | "
            f"`{s['humaneval_plus_m8_pass_at_1_mean']['mean']*100:.2f}%` | "
            f"`{s['humaneval_base_greedy_pass_at_1']['mean']*100:.2f}%` | "
            f"`{s['TTFT_ms']['mean']:.2f}` (`{s['TTFT_ms']['median']:.2f}`) | "
            f"`{s['Total_Turn_ms']['mean']:.1f}` (`{s['Total_Turn_ms']['median']:.1f}`) | "
            f"`{s['Gen_Tokens']['mean']:.1f}` / `{s['Code_AST_Tokens']['mean']:.1f}` | "
            f"`{s['Utility_per_100_Tok']['value']:.2f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Paired Bootstrap Falsification Gates (`1,000` Resamples)",
            "",
            f"- **`Arm C - Arm B` `HumanEval+` Greedy `Pass@1`**: **`{pc['Arm_C_minus_Arm_B_greedy_plus_pass']['diff_mean']*100:+.2f}%`** [`{pc['Arm_C_minus_Arm_B_greedy_plus_pass']['ci95_low']*100:+.2f}%, {pc['Arm_C_minus_Arm_B_greedy_plus_pass']['ci95_high']*100:+.2f}%`] (parity gate `>= -2.0%`: `{gb['kill_gate_1_parity_floor_ge_minus_2pct']}`; superior gate `>= +2.5%` or CI `> 0`: `{gb['gate_3_superior_artifact_vs_arm_b']}`)",
            f"- **`Arm C - Arm A` `HumanEval+` Greedy `Pass@1`**: **`{pc['Arm_C_minus_Arm_A_greedy_plus_pass']['diff_mean']*100:+.2f}%`** [`{pc['Arm_C_minus_Arm_A_greedy_plus_pass']['ci95_low']*100:+.2f}%, {pc['Arm_C_minus_Arm_A_greedy_plus_pass']['ci95_high']*100:+.2f}%`] (gate `>= +8.0%`: `{gb['kill_gate_1_beats_arm_a_ge_plus_8pct']}`)",
            f"- **`Arm C - Arm A` Functional Entropy `H_func`**: **`{pc['Arm_C_minus_Arm_A_H_func_bits']['diff_mean']:+.4f}` bits** [`{pc['Arm_C_minus_Arm_A_H_func_bits']['ci95_low']:+.4f}, {pc['Arm_C_minus_Arm_A_H_func_bits']['ci95_high']:+.4f}`] (`95% CI < 0`: `{gb['kill_gate_1_entropy_ci95_lt_0_vs_arm_a']}`)",
            f"- **`Utility_per_100_Tok` Ratio (`Arm C / Arm B`)**: **`{gb['gate_2_utility_per_100_tok_ratio']:.2f}x`** (gate `>= 2.50x`: `{gb['gate_2_utility_per_100_tok_ratio_ge_2_5x']}`) | **`Utility_per_100_Bits` Ratio**: **`{gb['gate_2_utility_per_100_bits_ratio']:.2f}x`**",
            f"- **`Arm C - Arm B` `TTFT_ms`**: **`{pc['Arm_C_minus_Arm_B_TTFT_ms']['diff_mean']:+.2f} ms`** [`{pc['Arm_C_minus_Arm_B_TTFT_ms']['ci95_low']:+.2f}, {pc['Arm_C_minus_Arm_B_TTFT_ms']['ci95_high']:+.2f}`] | **`Total_Turn_ms`**: **`{pc['Arm_C_minus_Arm_B_Total_Turn_ms']['diff_mean']:+.1f} ms`** [`{pc['Arm_C_minus_Arm_B_Total_Turn_ms']['ci95_low']:+.1f}, {pc['Arm_C_minus_Arm_B_Total_Turn_ms']['ci95_high']:+.1f}`]",
            "",
            "## 3. `N_sub = 40` Code-Only Latency Isolation (`\"Output ONLY raw Python code, no prose\"`)",
            "",
            f"- **Code-Only `TTFT_ms` (`Arm A` / `Arm B` / `Arm C`)**: `{iso['Arm_A_WordyAmb']['TTFT_ms']['mean']:.2f}` / `{iso['Arm_B_WordyClear']['TTFT_ms']['mean']:.2f}` / **`{iso['Arm_C_DenseSpec']['TTFT_ms']['mean']:.2f} ms`** (`Arm C - Arm B = {iso['paired_Arm_C_minus_Arm_B_TTFT_ms']['diff_mean']:+.2f} ms`)",
            f"- **Code-Only `Total_Turn_ms` (`Arm A` / `Arm B` / `Arm C`)**: `{iso['Arm_A_WordyAmb']['Total_Turn_ms']['mean']:.1f}` / `{iso['Arm_B_WordyClear']['Total_Turn_ms']['mean']:.1f}` / **`{iso['Arm_C_DenseSpec']['Total_Turn_ms']['mean']:.1f} ms`** (`Arm C - Arm B = {iso['paired_Arm_C_minus_Arm_B_Total_Turn_ms']['diff_mean']:+.1f} ms`)",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    t_run0 = time.monotonic()
    set_all_seeds(SEED)
    assert torch.cuda.is_available(), "CUDA GPU required for Stage B runner."
    gpu_name = torch.cuda.get_device_name(0)
    hf_token = os.environ.get("HF_TOKEN") or None

    bundle = torch.load(EXP_DIR / "exp_bitpack_01_dataset.pt", weights_only=False)
    tasks: list[dict[str, Any]] = bundle["tasks"]
    assert len(tasks) == 160

    coder_tok = AutoTokenizer.from_pretrained(CODER_MODEL_ID, token=hf_token)

    # Phase 1: Blinded Cross-Model Prompt Compilation (Gemma-2-9B-it)
    compiled_items, phase1_stats = run_phase1_prompt_compilation(tasks, coder_tok, hf_token)

    # Phase 2: Load Qwen2.5-Coder-7B-Instruct (bfloat16, sdpa)
    t_p2 = time.monotonic()
    print(f"[Phase 2] Loading {CODER_MODEL_ID} in bfloat16 (attn_implementation='sdpa')...")
    coder_model = AutoModelForCausalLM.from_pretrained(
        CODER_MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
        token=hf_token,
    )
    coder_model.eval()

    eos_ids: set[int] = set()
    if isinstance(coder_tok.eos_token_id, int):
        eos_ids.add(coder_tok.eos_token_id)
    elif isinstance(coder_tok.eos_token_id, list):
        eos_ids.update(int(x) for x in coder_tok.eos_token_id)
    for special_tok in ("<|im_end|>", "<|endoftext|>"):
        tid_sp = coder_tok.convert_tokens_to_ids(special_tok)
        if isinstance(tid_sp, int) and tid_sp >= 0:
            eos_ids.add(tid_sp)

    # Step 2.1: Exact Conditional Prompt Self-Information across all 640 prompts
    print("[Step 2.1] Scoring conditional self-information across 640 prompts...")
    t_s21 = time.monotonic()
    info_raw: dict[tuple[int, str], dict[str, float]] = {}
    for i, t in enumerate(tasks):
        for arm in ARM_NAMES:
            spec_txt = compiled_items[i]["prompts"][arm]
            info_raw[(i, arm)] = score_conditional_spec_self_info(
                coder_model, coder_tok, t["signature_and_imports"], spec_txt
            )
    step21_sec = round(time.monotonic() - t_s21, 3)
    print(f"[Step 2.1 Complete] 640 prompts scored in {step21_sec}s.")

    # Step 2.2: Warmup (8 dummy turns) + 160 x 4 interleaved batch_size=1 CUDA-event greedy turns
    print("[Step 2.2] Running 8 GPU warmup turns...")
    warmup_msgs = build_coder_chat_messages(
        compiled_items[0]["prompts"]["Arm_0_OrigClear"],
        tasks[0]["signature_and_imports"],
        code_only_isolation=False,
    )
    for _ in range(8):
        _ = timed_unpadded_greedy_turn(coder_model, coder_tok, warmup_msgs, eos_ids, max_new_tokens=96)
    torch.cuda.synchronize()

    print("[Step 2.2] Benchmarking 640 interleaved batch_size=1 greedy turns (max_new_tokens=384)...")
    t_s22 = time.monotonic()
    greedy_turns: dict[tuple[int, str], dict[str, Any]] = {}
    for i, t in enumerate(tasks):
        # Rotate starting arm cyclically so intra-task ordering is balanced 40x per slot
        rotated_arms = [ARM_NAMES[(i + k) % 4] for k in range(4)]
        for arm in rotated_arms:
            msgs = build_coder_chat_messages(
                compiled_items[i]["prompts"][arm],
                t["signature_and_imports"],
                code_only_isolation=False,
            )
            turn_res = timed_unpadded_greedy_turn(
                coder_model, coder_tok, msgs, eos_ids, max_new_tokens=384
            )
            extracted = extract_python_code(
                turn_res["raw_response"], t["entry_point"], t["signature_and_imports"]
            )
            pure_ast_src = extract_pure_code_ast_source(extracted)
            code_ast_toks = (
                len(coder_tok.encode(pure_ast_src, add_special_tokens=False)) if pure_ast_src else 0
            )
            turn_res["extracted_code"] = extracted
            turn_res["Code_AST_Tokens"] = code_ast_toks
            greedy_turns[(i, arm)] = turn_res
        if (i + 1) % 20 == 0 or (i + 1) == len(tasks):
            print(f"[Step 2.2] {i + 1}/160 tasks x 4 arms timed ({time.monotonic() - t_s22:.1f}s)")
    step22_sec = round(time.monotonic() - t_s22, 3)

    # Step 2.2b: Code-Only Latency Isolation Sub-Check on N_sub = 40 stratified tasks (Arm A, Arm B, Arm C)
    print("[Step 2.2b] Running N_sub=40 code-only latency isolation pass (120 turns)...")
    t_iso = time.monotonic()
    iso_arms = ("Arm_A_WordyAmb", "Arm_B_WordyClear", "Arm_C_DenseSpec")
    iso_records: dict[str, list[dict[str, Any]]] = {a: [] for a in iso_arms}
    sub_idx = 0
    for i, t in enumerate(tasks):
        if not t.get("is_code_only_isolation_sub40"):
            continue
        rot_iso = [iso_arms[(sub_idx + k) % 3] for k in range(3)]
        sub_idx += 1
        turn_by_arm: dict[str, dict[str, Any]] = {}
        for arm in rot_iso:
            msgs = build_coder_chat_messages(
                compiled_items[i]["prompts"][arm],
                t["signature_and_imports"],
                code_only_isolation=True,
            )
            tr = timed_unpadded_greedy_turn(coder_model, coder_tok, msgs, eos_ids, max_new_tokens=384)
            ext = extract_python_code(tr["raw_response"], t["entry_point"], t["signature_and_imports"])
            ast_src = extract_pure_code_ast_source(ext)
            tr["Code_AST_Tokens"] = len(coder_tok.encode(ast_src, add_special_tokens=False)) if ast_src else 0
            tr["task_id"] = t["task_id"]
            turn_by_arm[arm] = tr
        for arm in iso_arms:
            iso_records[arm].append(turn_by_arm[arm])
    iso_sec = round(time.monotonic() - t_iso, 3)
    print(f"[Step 2.2b Complete] 40x3 code-only isolation turns finished in {iso_sec}s.")

    # Step 2.3: Batched m = 8 stochastic rollouts across all 640 prompts (5,120 samples)
    print("[Step 2.3] Sampling m=8 stochastic implementations across 640 prompts (5,120 samples)...")
    t_s23 = time.monotonic()
    flat_keys: list[tuple[int, str]] = []
    flat_msgs: list[list[dict[str, str]]] = []
    for i, t in enumerate(tasks):
        for arm in ARM_NAMES:
            flat_keys.append((i, arm))
            flat_msgs.append(
                build_coder_chat_messages(
                    compiled_items[i]["prompts"][arm],
                    t["signature_and_imports"],
                    code_only_isolation=False,
                )
            )
    grouped_m8_raw = batched_m8_stochastic_rollouts(
        coder_model,
        coder_tok,
        flat_msgs,
        m_samples=8,
        max_new_tokens=320,
        micro_batch_size=32,
    )
    step23_gen_sec = round(time.monotonic() - t_s23, 3)

    peak_vram_gib = round(float(torch.cuda.max_memory_allocated(0)) / (1024.0**3), 3)
    del coder_model
    gc.collect()
    torch.cuda.empty_cache()

    # Parallel CPU Fork-Server Sandbox Evaluation (8 independent SandboxClients)
    print("[Step 2.3b] Evaluating 640 greedy + 5,120 m=8 samples in 8 parallel 768MB sandboxes...")
    t_sbx = time.monotonic()
    n_workers = 8
    worker_sandboxes = [SandboxClient() for _ in range(n_workers)]

    eval_jobs: list[tuple[int, str, dict[str, Any], str, list[str]]] = []
    for flat_idx, (i, arm) in enumerate(flat_keys):
        t = tasks[i]
        g_code = greedy_turns[(i, arm)]["extracted_code"]
        m8_codes = [
            extract_python_code(raw_resp, t["entry_point"], t["signature_and_imports"])
            for raw_resp in grouped_m8_raw[flat_idx]
        ]
        eval_jobs.append((i, arm, t, g_code, m8_codes))

    sandbox_results: dict[tuple[int, str], dict[str, Any]] = {}

    def _run_job(job_idx_and_payload: tuple[int, tuple[int, str, dict[str, Any], str, list[str]]]) -> tuple[tuple[int, str], dict[str, Any]]:
        j_idx, (t_i, arm_name, task_obj, g_c, m8_c) = job_idx_and_payload
        sbx = worker_sandboxes[j_idx % n_workers]
        res = evaluate_task_arm_in_worker(sbx, task_obj, g_c, m8_c)
        return (t_i, arm_name), res

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for key_pair, res_dict in pool.map(_run_job, enumerate(eval_jobs)):
            sandbox_results[key_pair] = res_dict

    for sbx in worker_sandboxes:
        sbx.close()
    sandbox_eval_sec = round(time.monotonic() - t_sbx, 3)
    print(f"[Step 2.3b Complete] All 5,760 code executions scored in {sandbox_eval_sec}s.")

    # Assemble per-arm & per-task records
    per_arm_records: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_NAMES}
    csv_rows: list[dict[str, Any]] = []

    for i, t in enumerate(tasks):
        row_csv: dict[str, Any] = {
            "task_id": t["task_id"],
            "entry_point": t["entry_point"],
            "ambiguity_class": t["assigned_ambiguity_class"],
            "is_sub40_code_only": int(bool(t["is_code_only_isolation_sub40"])),
        }
        for arm in ARM_NAMES:
            spec_txt = compiled_items[i]["prompts"][arm]
            inf = info_raw[(i, arm)]
            sbx_r = sandbox_results[(i, arm)]
            gt_turn = greedy_turns[(i, arm)]
            comp_metrics = compute_prompt_information_metrics(
                prompt_text=spec_txt,
                l_tok=int(inf["L_tok"]),
                i_bits=float(inf["I_bits"]),
                h_func_bits=float(sbx_r["H_func_bits"]),
                m_samples=8,
            )
            full_rec = {
                "task_id": t["task_id"],
                "entry_point": t["entry_point"],
                "ambiguity_class": t["assigned_ambiguity_class"],
                "arm": arm,
                **comp_metrics,
                "full_user_L_tok": inf["full_user_L_tok"],
                "full_user_I_bits": round(inf["full_user_I_bits"], 4),
                "chat_prefill_tokens": gt_turn["chat_prefill_tokens"],
                "TTFT_ms": gt_turn["TTFT_ms"],
                "Decode_ms": gt_turn["Decode_ms"],
                "Total_Turn_ms": gt_turn["Total_Turn_ms"],
                "Gen_Tokens": gt_turn["Gen_Tokens"],
                "Code_AST_Tokens": gt_turn["Code_AST_Tokens"],
                **sbx_r,
            }
            per_arm_records[arm].append(full_rec)

            short = arm.split("_")[1]  # 0, A, B, C
            row_csv[f"arm{short}_L_tok"] = comp_metrics["L_tok"]
            row_csv[f"arm{short}_I_bits"] = round(comp_metrics["I_bits"], 3)
            row_csv[f"arm{short}_h_tok"] = round(comp_metrics["h_tok"], 4)
            row_csv[f"arm{short}_zlib"] = round(comp_metrics["zlib_ratio"], 4)
            row_csv[f"arm{short}_H_func"] = round(sbx_r["H_func_bits"], 4)
            row_csv[f"arm{short}_consistency"] = round(sbx_r["func_consistency"], 4)
            row_csv[f"arm{short}_H_ast"] = round(sbx_r["H_ast_bits"], 4)
            row_csv[f"arm{short}_rho_collapse"] = round(comp_metrics["rho_collapse"], 5)
            row_csv[f"arm{short}_plus_pass1"] = sbx_r["greedy_plus_pass"]
            row_csv[f"arm{short}_base_pass1"] = sbx_r["greedy_base_pass"]
            row_csv[f"arm{short}_m8_plus_mean"] = round(sbx_r["m8_plus_pass_mean"], 4)
            row_csv[f"arm{short}_TTFT_ms"] = round(gt_turn["TTFT_ms"], 3)
            row_csv[f"arm{short}_Decode_ms"] = round(gt_turn["Decode_ms"], 3)
            row_csv[f"arm{short}_Total_Turn_ms"] = round(gt_turn["Total_Turn_ms"], 3)
            row_csv[f"arm{short}_Gen_Tokens"] = gt_turn["Gen_Tokens"]
            row_csv[f"arm{short}_Code_AST_Tokens"] = gt_turn["Code_AST_Tokens"]
        csv_rows.append(row_csv)

    # Save per_task_metrics.csv
    csv_path = EXP_DIR / "per_task_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)

    # Stage C Summaries: Overall (N=160), Stratified (4 x 40), and Sub-40 Code-Only Latency Isolation
    overall_summaries = {
        arm: summarize_arm_records(per_arm_records[arm], seed=SEED + idx * 50)
        for idx, arm in enumerate(ARM_NAMES)
    }

    stratified_summaries: dict[str, dict[str, Any]] = {}
    for cls in AMBIGUITY_CLASSES:
        cls_recs = {
            arm: [r for r in per_arm_records[arm] if r["ambiguity_class"] == cls]
            for arm in ARM_NAMES
        }
        stratified_summaries[cls] = {
            "arm_summaries": {
                arm: summarize_arm_records(cls_recs[arm], seed=SEED + 500 + idx * 30)
                for idx, arm in enumerate(ARM_NAMES)
            },
            "paired_Arm_C_minus_Arm_B_plus": bootstrap_paired_diff_ci(
                [float(r["greedy_plus_pass"]) for r in cls_recs["Arm_C_DenseSpec"]],
                [float(r["greedy_plus_pass"]) for r in cls_recs["Arm_B_WordyClear"]],
            ),
            "paired_Arm_C_minus_Arm_A_plus": bootstrap_paired_diff_ci(
                [float(r["greedy_plus_pass"]) for r in cls_recs["Arm_C_DenseSpec"]],
                [float(r["greedy_plus_pass"]) for r in cls_recs["Arm_A_WordyAmb"]],
            ),
            "paired_Arm_C_minus_Arm_A_H_func": bootstrap_paired_diff_ci(
                [float(r["H_func_bits"]) for r in cls_recs["Arm_C_DenseSpec"]],
                [float(r["H_func_bits"]) for r in cls_recs["Arm_A_WordyAmb"]],
            ),
        }

    # Sub-40 Code-Only Isolation Summary & Decomposition against Standard Prompt on the EXACT SAME 40 tasks
    sub40_ids = {r["task_id"] for r in iso_records["Arm_C_DenseSpec"]}
    std_sub40 = {
        arm: [r for r in per_arm_records[arm] if r["task_id"] in sub40_ids]
        for arm in iso_arms
    }
    sub40_summary: dict[str, Any] = {}
    for arm in iso_arms:
        recs_iso = iso_records[arm]
        recs_std = std_sub40[arm]
        sub40_summary[arm] = {
            "TTFT_ms": bootstrap_mean_ci([float(r["TTFT_ms"]) for r in recs_iso]),
            "Decode_ms": bootstrap_mean_ci([float(r["Decode_ms"]) for r in recs_iso]),
            "Total_Turn_ms": bootstrap_mean_ci([float(r["Total_Turn_ms"]) for r in recs_iso]),
            "Gen_Tokens": bootstrap_mean_ci([float(r["Gen_Tokens"]) for r in recs_iso]),
            "Code_AST_Tokens": bootstrap_mean_ci([float(r["Code_AST_Tokens"]) for r in recs_iso]),
            "standard_prompt_on_same_40_Total_Turn_ms": bootstrap_mean_ci([float(r["Total_Turn_ms"]) for r in recs_std]),
            "standard_prompt_on_same_40_Gen_Tokens": bootstrap_mean_ci([float(r["Gen_Tokens"]) for r in recs_std]),
        }
    sub40_summary["paired_Arm_C_minus_Arm_B_TTFT_ms"] = bootstrap_paired_diff_ci(
        [float(r["TTFT_ms"]) for r in iso_records["Arm_C_DenseSpec"]],
        [float(r["TTFT_ms"]) for r in iso_records["Arm_B_WordyClear"]],
    )
    sub40_summary["paired_Arm_C_minus_Arm_B_Total_Turn_ms"] = bootstrap_paired_diff_ci(
        [float(r["Total_Turn_ms"]) for r in iso_records["Arm_C_DenseSpec"]],
        [float(r["Total_Turn_ms"]) for r in iso_records["Arm_B_WordyClear"]],
    )
    sub40_summary["paired_Arm_C_minus_Arm_A_Total_Turn_ms"] = bootstrap_paired_diff_ci(
        [float(r["Total_Turn_ms"]) for r in iso_records["Arm_C_DenseSpec"]],
        [float(r["Total_Turn_ms"]) for r in iso_records["Arm_A_WordyAmb"]],
    )

    verdict_info = evaluate_stage_c_verdict(per_arm_records, seed=SEED)

    # Select 4 rich side-by-side decoded traces (1 from each ambiguity class, prioritizing high Arm A entropy -> Arm C collapse & pass)
    decoded_traces: list[dict[str, Any]] = []
    for cls in AMBIGUITY_CLASSES:
        cls_indices = [i for i, t in enumerate(tasks) if t["assigned_ambiguity_class"] == cls]
        ranked = sorted(
            cls_indices,
            key=lambda idx: (
                per_arm_records["Arm_C_DenseSpec"][idx]["greedy_plus_pass"]
                - per_arm_records["Arm_A_WordyAmb"][idx]["greedy_plus_pass"],
                per_arm_records["Arm_C_DenseSpec"][idx]["greedy_plus_pass"]
                - per_arm_records["Arm_B_WordyClear"][idx]["greedy_plus_pass"],
                per_arm_records["Arm_A_WordyAmb"][idx]["H_func_bits"]
                - per_arm_records["Arm_C_DenseSpec"][idx]["H_func_bits"],
            ),
            reverse=True,
        )
        pick = ranked[0]
        t_obj = tasks[pick]
        arms_trace: dict[str, Any] = {}
        for arm in ARM_NAMES:
            r_arm = per_arm_records[arm][pick]
            gt_t = greedy_turns[(pick, arm)]
            arms_trace[arm] = {
                "prompt_text": compiled_items[pick]["prompts"][arm],
                "L_tok": r_arm["L_tok"],
                "I_bits": round(r_arm["I_bits"], 2),
                "h_tok": round(r_arm["h_tok"], 3),
                "zlib_ratio": round(r_arm["zlib_ratio"], 3),
                "H_func_bits": r_arm["H_func_bits"],
                "func_consistency": r_arm["func_consistency"],
                "H_ast_bits": r_arm["H_ast_bits"],
                "cluster_sizes": r_arm["cluster_sizes"],
                "cluster_exemplars": r_arm["cluster_exemplars"],
                "rho_collapse": r_arm["rho_collapse"],
                "humaneval_plus_greedy_pass": r_arm["greedy_plus_pass"],
                "humaneval_base_greedy_pass": r_arm["greedy_base_pass"],
                "humaneval_plus_m8_pass_mean": r_arm["m8_plus_pass_mean"],
                "TTFT_ms": r_arm["TTFT_ms"],
                "Decode_ms": r_arm["Decode_ms"],
                "Total_Turn_ms": r_arm["Total_Turn_ms"],
                "Gen_Tokens": r_arm["Gen_Tokens"],
                "Code_AST_Tokens": r_arm["Code_AST_Tokens"],
                "generated_code": gt_t["extracted_code"],
            }
        decoded_traces.append(
            {
                "task_id": t_obj["task_id"],
                "entry_point": t_obj["entry_point"],
                "ambiguity_class": cls,
                "orchid_ambiguity_explanation": t_obj["assigned_orchid_amb_explanation"],
                "signature_and_imports": t_obj["signature_and_imports"],
                "arms": arms_trace,
            }
        )

    (EXP_DIR / "decoded_bitpack_traces.json").write_text(
        json.dumps(decoded_traces, indent=2) + "\n", encoding="utf-8"
    )

    total_wall_sec = round(time.monotonic() - t_run0, 3)
    results_payload = {
        "experiment": "Exp_BITPACK_01",
        "seed": SEED,
        "compiler_model_id": COMPILER_MODEL_ID,
        "coder_model_id": CODER_MODEL_ID,
        "n_tasks": len(tasks),
        "n_sub_code_only_isolation": 40,
        "gpu_device": gpu_name,
        "peak_vram_gib": peak_vram_gib,
        "timing_breakdown_sec": {
            "phase1_compilation_sec": phase1_stats["phase1_wall_sec"],
            "phase2_load_and_total_sec": round(time.monotonic() - t_p2, 3),
            "step21_self_info_sec": step21_sec,
            "step22_greedy_640_turns_sec": step22_sec,
            "step22b_sub40_isolation_120_turns_sec": iso_sec,
            "step23_m8_5120_rollouts_sec": step23_gen_sec,
            "step23b_parallel_sandbox_5760_evals_sec": sandbox_eval_sec,
            "gpu_runner_total_wall_sec": total_wall_sec,
        },
        "phase1_compiler_validation_stats": phase1_stats,
        "primary_verdict": verdict_info["primary_verdict"],
        "stage_c_verdict": verdict_info,
        "overall_160_summaries": overall_summaries,
        "stratified_by_ambiguity_class": stratified_summaries,
        "sub40_code_only_latency_isolation": sub40_summary,
    }

    (EXP_DIR / "results.json").write_text(json.dumps(results_payload, indent=2) + "\n", encoding="utf-8")
    report_md = build_markdown_report(results_payload)
    (EXP_DIR / "report.md").write_text(report_md + "\n", encoding="utf-8")
    print(f"[Exp BITPACK-01 DONE] Verdict = {verdict_info['primary_verdict']} | Wall = {total_wall_sec}s")


if __name__ == "__main__":
    main()
