#!/usr/bin/env python3
"""Exp BITPACK-02 Stage B & C GPU Runner (`Gemma-2-9B-it` Compiler -> `Qwen2.5-Coder-7B-Instruct` Coder).

STRICT ZERO-LEAKAGE INVARIANT (Enforced by Gate A1):
- Phase 1 compiles `Arm_D_CADSlot` (5-slot orthogonal CAD flange spec) and `Arm_C2_Prose50`
  (rate-matched 2-3 sentence technical prose control) strictly from `(signature_and_imports, orchid_clear_req)`.
- Phase 2 evaluates self-information, exact `batch_size=1` CUDA-event greedy turn latency (`TTFT_ms`,
  `Decode_ms`, `Total_Turn_ms`), and length-sorted `m=8` stochastic functional entropy rollouts.
- Ground-truth `HumanEval+` (`80x`) scoring is isolated post-hoc inside `bitpack02_gt_worker.py`
  after both LLM checkpoints have been unloaded from GPU memory.
"""

from __future__ import annotations

import os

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
BP1_FALLBACK_DIR = EXP_DIR.parent / "exp_bitpack_01"
for _p in (EXP_DIR, BP1_FALLBACK_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bitpack01_entropy import compute_prompt_information_metrics  # noqa: E402
from bitpack01_sandbox import (  # noqa: E402
    SandboxClient,
    extract_pure_code_ast_source,
    extract_python_code,
)
from bitpack02_gt_worker import evaluate_task_arm_posthoc  # noqa: E402
from bitpack02_prompt_compiler import (  # noqa: E402
    build_arm_c2_prose50_compiler_prompt,
    build_arm_d_cadslot_compiler_prompt,
    build_coder_chat_messages,
    build_retry_compiler_prompt,
    format_coder_prefix_before_spec,
    repair_cad_slot_fallback,
    repair_prose50_fallback,
    sanitize_cad_slot_output,
    sanitize_prose50_output,
    validate_cad_slot_spec,
    validate_prose50_spec,
)
from bitpack02_scoring import (  # noqa: E402
    AMBIGUITY_CLASSES,
    ARM_NAMES_V2,
    SAME_GPU_FULL160_ARMS,
    SEED,
    bootstrap_mean_ci,
    bootstrap_paired_diff_ci,
    evaluate_stage_c_verdict_v2,
    summarize_arm_records,
)

COMPILER_MODEL_ID = "google/gemma-2-9b-it"
CODER_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"

ARM_SHORT_MAP: dict[str, str] = {
    "Arm_0_OrigClear": "0",
    "Arm_A_WordyAmb": "A",
    "Arm_B_WordyClear": "B",
    "Arm_C_DenseSpec": "C",
    "Arm_C2_Prose50": "C2",
    "Arm_D_CADSlot": "D",
}


def resolve_bp1_artifact(filename: str) -> Path:
    local_p = EXP_DIR / filename
    if local_p.is_file():
        return local_p
    fallback_p = BP1_FALLBACK_DIR / filename
    if fallback_p.is_file():
        return fallback_p
    raise FileNotFoundError(f"Could not locate locked BITPACK-01 artifact `{filename}`")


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
    max_new_tokens: int = 136,
    temperature: float = 0.0,
    batch_size: int = 32,
) -> list[str]:
    """Length-sorted batched generation on Gemma-2-9B-it (eliminating padding waste, restoring exact order)."""
    n = len(user_prompts)
    if n == 0:
        return []
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    formatted = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for p in user_prompts
    ]
    order = sorted(range(n), key=lambda idx: len(formatted[idx]))
    outputs: list[str] = [""] * n

    for start in range(0, n, batch_size):
        chunk_idxs = order[start : start + batch_size]
        chunk_texts = [formatted[idx] for idx in chunk_idxs]
        enc = tokenizer(chunk_texts, return_tensors="pt", padding=True).to(model.device)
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
        for row_pos, orig_idx in enumerate(chunk_idxs):
            new_tokens = gen_ids[row_pos, in_len:]
            outputs[orig_idx] = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return outputs


def run_phase1_prompt_compilation_v2(
    tasks: list[dict[str, Any]],
    locked_cp1_items: list[dict[str, Any]],
    coder_tok: Any,
    hf_token: str | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    compiled_v2_path = EXP_DIR / "compiled_prompts_v2.json"
    if compiled_v2_path.is_file():
        cached = json.loads(compiled_v2_path.read_text(encoding="utf-8"))
        if isinstance(cached, dict) and len(cached.get("items", [])) == len(tasks):
            print("[Phase 1] Reusing existing validated compiled_prompts_v2.json checkpoint.")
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
    arm_b_toks = [int(it["validation"]["Arm_B_L_tok"]) for it in locked_cp1_items]

    # 1. Compile Arm_D_CADSlot (Orthogonal 5-Slot CAD Flange Specification)
    base_prompts_d = [
        build_arm_d_cadslot_compiler_prompt(
            tasks[i]["signature_and_imports"],
            tasks[i]["orchid_clear_req"],
            target_min_tok=36,
            target_max_tok=min(66, max(42, int(math.floor(0.38 * arm_b_toks[i])))),
        )
        for i in range(n)
    ]
    drafts_d = [
        sanitize_cad_slot_output(x)
        for x in batched_gemma_generate(
            gemma_model, gemma_tok, base_prompts_d, max_new_tokens=136, temperature=0.0, batch_size=32
        )
    ]
    retries_d = [0] * n
    fallbacks_d = 0
    for retry_idx, temp in enumerate((0.2, 0.4), start=1):
        bad_idxs = [
            i
            for i in range(n)
            if not validate_cad_slot_spec(
                drafts_d[i],
                coder_tokenizer=coder_tok,
                entry_point=tasks[i]["entry_point"],
                arm_b_tokens=arm_b_toks[i],
            )["valid"]
        ]
        if not bad_idxs:
            break
        print(f"[Phase 1 Arm D_CADSlot] Retry {retry_idx} (T={temp}) for {len(bad_idxs)} tasks...")
        r_prompts = [
            build_retry_compiler_prompt(
                base_prompts_d[i],
                drafts_d[i],
                validate_cad_slot_spec(
                    drafts_d[i],
                    coder_tokenizer=coder_tok,
                    entry_point=tasks[i]["entry_point"],
                    arm_b_tokens=arm_b_toks[i],
                )["violations"],
            )
            for i in bad_idxs
        ]
        r_outs = batched_gemma_generate(
            gemma_model, gemma_tok, r_prompts, max_new_tokens=136, temperature=temp, batch_size=32
        )
        for pos, task_i in enumerate(bad_idxs):
            drafts_d[task_i] = sanitize_cad_slot_output(r_outs[pos])
            retries_d[task_i] = retry_idx

    for i in range(n):
        vd = validate_cad_slot_spec(
            drafts_d[i],
            coder_tokenizer=coder_tok,
            entry_point=tasks[i]["entry_point"],
            arm_b_tokens=arm_b_toks[i],
        )
        if not vd["valid"]:
            drafts_d[i] = repair_cad_slot_fallback(
                drafts_d[i],
                tasks[i]["orchid_clear_req"],
                coder_tokenizer=coder_tok,
                entry_point=tasks[i]["entry_point"],
            )
            fallbacks_d += 1

    arm_d_toks = [
        validate_cad_slot_spec(
            drafts_d[i],
            coder_tokenizer=coder_tok,
            entry_point=tasks[i]["entry_point"],
            arm_b_tokens=arm_b_toks[i],
        )["L_tok"]
        for i in range(n)
    ]

    # 2. Compile Arm_C2_Prose50 (Occam's Razor Rate-Matched 2-3 Sentence Technical Prose Control)
    base_prompts_c2 = [
        build_arm_c2_prose50_compiler_prompt(
            tasks[i]["signature_and_imports"],
            tasks[i]["orchid_clear_req"],
            target_tokens=min(68, max(36, arm_d_toks[i])),
        )
        for i in range(n)
    ]
    drafts_c2 = [
        sanitize_prose50_output(x)
        for x in batched_gemma_generate(
            gemma_model, gemma_tok, base_prompts_c2, max_new_tokens=136, temperature=0.0, batch_size=32
        )
    ]
    retries_c2 = [0] * n
    fallbacks_c2 = 0
    for retry_idx, temp in enumerate((0.2, 0.4), start=1):
        bad_idxs = [
            i
            for i in range(n)
            if not validate_prose50_spec(
                drafts_c2[i],
                coder_tokenizer=coder_tok,
                entry_point=tasks[i]["entry_point"],
                arm_b_tokens=arm_b_toks[i],
            )["valid"]
        ]
        if not bad_idxs:
            break
        print(f"[Phase 1 Arm C2_Prose50] Retry {retry_idx} (T={temp}) for {len(bad_idxs)} tasks...")
        r_prompts = [
            build_retry_compiler_prompt(
                base_prompts_c2[i],
                drafts_c2[i],
                validate_prose50_spec(
                    drafts_c2[i],
                    coder_tokenizer=coder_tok,
                    entry_point=tasks[i]["entry_point"],
                    arm_b_tokens=arm_b_toks[i],
                )["violations"],
            )
            for i in bad_idxs
        ]
        r_outs = batched_gemma_generate(
            gemma_model, gemma_tok, r_prompts, max_new_tokens=136, temperature=temp, batch_size=32
        )
        for pos, task_i in enumerate(bad_idxs):
            drafts_c2[task_i] = sanitize_prose50_output(r_outs[pos])
            retries_c2[task_i] = retry_idx

    for i in range(n):
        vc2 = validate_prose50_spec(
            drafts_c2[i],
            coder_tokenizer=coder_tok,
            entry_point=tasks[i]["entry_point"],
            arm_b_tokens=arm_b_toks[i],
        )
        if not vc2["valid"]:
            drafts_c2[i] = repair_prose50_fallback(
                drafts_c2[i],
                tasks[i]["orchid_clear_req"],
                coder_tokenizer=coder_tok,
                entry_point=tasks[i]["entry_point"],
            )
            fallbacks_c2 += 1

    # Hard programmatic verification across all 160 tasks
    items_v2: list[dict[str, Any]] = []
    final_d_toks: list[int] = []
    final_c2_toks: list[int] = []
    non_none_counts: list[int] = []

    for i, t in enumerate(tasks):
        locked = locked_cp1_items[i]
        assert locked["task_id"] == t["task_id"]
        vd = validate_cad_slot_spec(
            drafts_d[i],
            coder_tokenizer=coder_tok,
            entry_point=t["entry_point"],
            arm_b_tokens=arm_b_toks[i],
        )
        vc2 = validate_prose50_spec(
            drafts_c2[i],
            coder_tokenizer=coder_tok,
            entry_point=t["entry_point"],
            arm_b_tokens=arm_b_toks[i],
        )
        assert vd["valid"], f"Arm_D_CADSlot validation failed on {t['task_id']}: {vd} | text={drafts_d[i]!r}"
        assert vc2["valid"], f"Arm_C2_Prose50 validation failed on {t['task_id']}: {vc2} | text={drafts_c2[i]!r}"

        final_d_toks.append(int(vd["L_tok"]))
        final_c2_toks.append(int(vc2["L_tok"]))
        non_none_counts.append(int(vd["non_none_slot_count"]))

        merged_prompts = {
            "Arm_0_OrigClear": locked["prompts"]["Arm_0_OrigClear"],
            "Arm_A_WordyAmb": locked["prompts"]["Arm_A_WordyAmb"],
            "Arm_B_WordyClear": locked["prompts"]["Arm_B_WordyClear"],
            "Arm_C_DenseSpec": locked["prompts"]["Arm_C_DenseSpec"],
            "Arm_C2_Prose50": drafts_c2[i],
            "Arm_D_CADSlot": drafts_d[i],
        }
        merged_val = dict(locked["validation"])
        merged_val.update(
            {
                "Arm_C2_words": vc2["word_count"],
                "Arm_C2_sentences": vc2["sentence_count"],
                "Arm_C2_L_tok": vc2["L_tok"],
                "Arm_C2_over_B_tok_ratio": vc2["token_ratio_vs_arm_b"],
                "Arm_D_words": vd["word_count"],
                "Arm_D_L_tok": vd["L_tok"],
                "Arm_D_non_none_slots": vd["non_none_slot_count"],
                "Arm_D_over_B_tok_ratio": vd["token_ratio_vs_arm_b"],
                "retries_v2": {"Arm_C2_Prose50": retries_c2[i], "Arm_D_CADSlot": retries_d[i]},
            }
        )
        items_v2.append(
            {
                "task_id": t["task_id"],
                "entry_point": t["entry_point"],
                "assigned_ambiguity_class": t["assigned_ambiguity_class"],
                "is_code_only_isolation_sub40": bool(t["is_code_only_isolation_sub40"]),
                "prompts": merged_prompts,
                "validation": merged_val,
            }
        )

    mean_b = float(np.mean(arm_b_toks))
    mean_d = float(np.mean(final_d_toks))
    mean_c2 = float(np.mean(final_c2_toks))
    rel_c2_vs_d = abs(mean_c2 - mean_d) / max(1.0, mean_d)
    d_over_b = mean_d / max(1.0, mean_b)

    assert d_over_b <= 0.42 + 1e-9, f"Arm D mean L_tok ({mean_d:.1f}) exceeded 42% of Arm B ({mean_b:.1f})"
    assert rel_c2_vs_d <= 0.15 + 1e-9, (
        f"Arm C2 mean L_tok ({mean_c2:.1f}) drifted >15% from Arm D ({mean_d:.1f})"
    )

    del gemma_model, gemma_tok
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    stats = {
        "compiler_model_id": COMPILER_MODEL_ID,
        "phase1_wall_sec": round(time.monotonic() - t0, 3),
        "mean_Arm_B_L_tok_locked": round(mean_b, 3),
        "mean_Arm_C_L_tok_locked": round(
            float(np.mean([int(it["validation"]["Arm_C_L_tok"]) for it in locked_cp1_items])), 3
        ),
        "mean_Arm_C2_L_tok": round(mean_c2, 3),
        "mean_Arm_D_L_tok": round(mean_d, 3),
        "mean_Arm_D_non_none_slots": round(float(np.mean(non_none_counts)), 3),
        "Arm_D_vs_Arm_B_mean_tok_ratio": round(d_over_b, 4),
        "Arm_C2_vs_Arm_B_mean_tok_ratio": round(mean_c2 / max(1.0, mean_b), 4),
        "Arm_C2_vs_Arm_D_rel_tok_diff": round(rel_c2_vs_d, 4),
        "total_retries": {
            "Arm_C2_Prose50": int(sum(retries_c2)),
            "Arm_D_CADSlot": int(sum(retries_d)),
        },
        "fallbacks_used": {
            "Arm_C2_Prose50": int(fallbacks_c2),
            "Arm_D_CADSlot": int(fallbacks_d),
        },
    }
    compiled_v2_path.write_text(json.dumps({"stats": stats, "items": items_v2}, indent=2) + "\n", encoding="utf-8")
    print(f"[Phase 1 Complete] {stats}")
    return items_v2, stats


def score_conditional_spec_self_info(
    coder_model: Any,
    coder_tok: Any,
    signature_and_imports: str,
    spec_text: str,
) -> dict[str, float]:
    prefix_text = "<|im_start|>user\n" + format_coder_prefix_before_spec(signature_and_imports)
    prefix_ids = coder_tok.encode(prefix_text, add_special_tokens=False)
    spec_ids = coder_tok.encode(spec_text.strip(), add_special_tokens=False)
    l_tok = len(spec_ids)
    assert l_tok >= 1

    full_ids = torch.tensor([prefix_ids + spec_ids], dtype=torch.long, device=coder_model.device)
    with torch.no_grad():
        logits = coder_model(input_ids=full_ids, use_cache=False).logits[0]

    start_pred = len(prefix_ids) - 1
    end_pred = start_pred + l_tok
    pred_logits = logits[start_pred:end_pred, :].float()
    log2_probs = F.log_softmax(pred_logits, dim=-1) / math.log(2.0)
    target = torch.tensor(spec_ids, dtype=torch.long, device=coder_model.device).unsqueeze(1)
    token_bits = -log2_probs.gather(dim=1, index=target).squeeze(1)
    i_bits = float(token_bits.sum().item())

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
        out = coder_model(input_ids=input_tensor, use_cache=True, logits_to_keep=1)
        past_kv = out.past_key_values
        next_tok = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
    ev_ttft.record()

    gen_token_ids: list[int] = [int(next_tok.item())]
    if gen_token_ids[0] not in eos_ids:
        with torch.no_grad():
            for _ in range(max_new_tokens - 1):
                out = coder_model(
                    input_ids=next_tok,
                    past_key_values=past_kv,
                    use_cache=True,
                    logits_to_keep=1,
                )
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
        "latency_measured_bs1": True,
        "chat_prefill_tokens": len(prompt_ids),
        "Gen_Tokens": len(gen_token_ids),
        "TTFT_ms": round(ttft_ms, 4),
        "Decode_ms": round(decode_ms, 4),
        "Total_Turn_ms": round(total_turn_ms, 4),
        "raw_response": decoded_text,
    }


def batched_greedy_generate_sorted(
    coder_model: Any,
    coder_tok: Any,
    prompt_messages_list: list[list[dict[str, str]]],
    eos_ids: set[int],
    max_new_tokens: int = 384,
    batch_size: int = 48,
) -> list[dict[str, Any]]:
    """Length-sorted batched `T = 0.0` greedy code generation for non-`sub40` accuracy & token-count tasks."""
    n = len(prompt_messages_list)
    if n == 0:
        return []
    coder_tok.padding_side = "left"
    if coder_tok.pad_token_id is None:
        coder_tok.pad_token_id = coder_tok.eos_token_id

    rendered = [
        coder_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in prompt_messages_list
    ]
    prompt_lens = [len(coder_tok.encode(txt, add_special_tokens=False)) for txt in rendered]
    order = sorted(range(n), key=lambda idx: prompt_lens[idx])
    results: list[dict[str, Any]] = [{} for _ in range(n)]

    for start in range(0, n, batch_size):
        chunk_idxs = order[start : start + batch_size]
        chunk_texts = [rendered[idx] for idx in chunk_idxs]
        enc = coder_tok(chunk_texts, return_tensors="pt", padding=True).to(coder_model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen_ids = coder_model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=coder_tok.pad_token_id,
                use_cache=True,
            )
        for r_pos, orig_idx in enumerate(chunk_idxs):
            seq = gen_ids[r_pos, in_len:].tolist()
            trimmed: list[int] = []
            for tid in seq:
                trimmed.append(int(tid))
                if int(tid) in eos_ids:
                    break
            decoded = coder_tok.decode(trimmed, skip_special_tokens=True).strip()
            results[orig_idx] = {
                "latency_measured_bs1": False,
                "chat_prefill_tokens": prompt_lens[orig_idx],
                "Gen_Tokens": len(trimmed),
                "TTFT_ms": None,
                "Decode_ms": None,
                "Total_Turn_ms": None,
                "raw_response": decoded,
            }
    return results


def batched_m8_stochastic_rollouts_sorted(
    coder_model: Any,
    coder_tok: Any,
    prompt_messages_list: list[list[dict[str, str]]],
    m_samples: int = 8,
    max_new_tokens: int = 320,
    micro_batch_size: int = 64,
) -> list[list[str]]:
    """Length-sorted batched `m = 8` stochastic code generation (`T = 0.7, top_p = 0.95`), restoring exact prompt order."""
    coder_tok.padding_side = "left"
    if coder_tok.pad_token_id is None:
        coder_tok.pad_token_id = coder_tok.eos_token_id

    expanded_texts: list[str] = []
    for msgs in prompt_messages_list:
        rendered = coder_tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for _ in range(m_samples):
            expanded_texts.append(rendered)

    total = len(expanded_texts)
    order = sorted(range(total), key=lambda idx: len(expanded_texts[idx]))
    flat_responses: list[str] = [""] * total

    t0 = time.monotonic()
    for start in range(0, total, micro_batch_size):
        chunk_idxs = order[start : start + micro_batch_size]
        chunk_texts = [expanded_texts[idx] for idx in chunk_idxs]
        enc = coder_tok(chunk_texts, return_tensors="pt", padding=True).to(coder_model.device)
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
        for r_pos, orig_idx in enumerate(chunk_idxs):
            flat_responses[orig_idx] = coder_tok.decode(
                gen_ids[r_pos, in_len:], skip_special_tokens=True
            ).strip()
        done = min(total, start + micro_batch_size)
        if ((start // micro_batch_size) + 1) % 10 == 0 or done >= total:
            print(f"[Step 2.3 m=8 Rollouts] {done}/{total} samples ({time.monotonic() - t0:.1f}s)")

    return [
        flat_responses[i * m_samples : (i + 1) * m_samples]
        for i in range(len(prompt_messages_list))
    ]


def build_markdown_report_v2(results: dict[str, Any]) -> str:
    verdict = results["primary_verdict"]
    sums = results["overall_160_summaries"]
    sc = results["stage_c_verdict"]
    pc = sc["paired_comparisons_overall_160"]
    sl = sc["syntactic_lexical_80_cohort"]
    cl19 = sc["cliff_19_b_pass_c_fail_recovery"]
    rm = sc["rate_matching_and_efficiency"]
    sub40 = results["sub40_same_gpu_6arm_latency_anchor"]

    lines = [
        "# Exp BITPACK-02 — Orthogonal 5-Slot CAD Flange Specs vs. Rate-Matched Dense Prose (`Orchid-HEval` x `HumanEval+`)",
        "",
        f"- **Primary Pre-Registered Verdict**: **`{verdict}`**",
        f"- **Cross-Model Air-Gap**: `{COMPILER_MODEL_ID}` (Phase 1 Blinded Compiler) -> `{CODER_MODEL_ID}` (Phase 2 Synthesis, Same-GPU Latency & Functional Entropy)",
        f"- **Locked Benchmark**: `N = 160` stratified `Orchid-HEval` x `evalplus/humanevalplus` (`80x` hidden adversarial suite; `40` `lexical`, `40` `syntactic`, `40` `semantic`, `40` `vagueness`)",
        "",
        "## 1. Overall 6-Arm Information Density, Functional Entropy, `HumanEval+` & Latency Scorecard (`N = 160`, Same-GPU `batch_size=1` Latency on `N_sub=40`)",
        "",
        "| Arm | `L_tok` | `h_tok` (`bits/tok`) | `H_func` (`bits`) | `HumanEval+` Greedy `Pass@1` [95% CI] | `m=8` `Pass@1` | `HE-base` `Pass@1` | `TTFT_ms` (Med) | `Total_Turn_ms` (Med) | `Gen` / `AST` Tok | `Util / 100 Tok` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ARM_NAMES_V2:
        s = sums[arm]
        p1 = s["humaneval_plus_greedy_pass_at_1"]
        note = "" if arm in SAME_GPU_FULL160_ARMS else " *(BP-01)*"
        lines.append(
            f"| **`{arm}`**{note} | `{s['L_tok']['mean']:.1f}` | `{s['h_tok']['mean']:.2f}` | "
            f"`{s['H_func_bits']['mean']:.3f}` | "
            f"**`{p1['mean']*100:.2f}%`** (`{s['humaneval_plus_greedy_pass_count']}/160`) [`{p1['ci95_low']*100:.1f}%, {p1['ci95_high']*100:.1f}%`] | "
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
            "## 2. Key Paired Falsification Comparisons (`1,000` Bootstrap Resamples)",
            "",
            f"- **`Arm D_CADSlot - Arm B_WordyClear` (`N = 160` Same-GPU `HumanEval+` Greedy `Pass@1`)**: **`{pc['Arm_D_minus_Arm_B_greedy_plus_pass']['diff_mean']*100:+.2f}%`** [`{pc['Arm_D_minus_Arm_B_greedy_plus_pass']['ci95_low']*100:+.2f}%, {pc['Arm_D_minus_Arm_B_greedy_plus_pass']['ci95_high']*100:+.2f}%`]",
            f"- **`Arm D_CADSlot - Arm C_DenseSpec` (1-Sentence Cliff Recovery, `N = 160`)**: **`{pc['Arm_D_minus_Arm_C_greedy_plus_pass']['diff_mean']*100:+.2f}%`** [`{pc['Arm_D_minus_Arm_C_greedy_plus_pass']['ci95_low']*100:+.2f}%, {pc['Arm_D_minus_Arm_C_greedy_plus_pass']['ci95_high']*100:+.2f}%`]",
            f"- **`Arm D_CADSlot - Arm C2_Prose50` (Structure vs. Rate-Matched Prose, `N = 160`)**: **`{pc['Arm_D_minus_Arm_C2_greedy_plus_pass']['diff_mean']*100:+.2f}%`** [`{pc['Arm_D_minus_Arm_C2_greedy_plus_pass']['ci95_low']*100:+.2f}%, {pc['Arm_D_minus_Arm_C2_greedy_plus_pass']['ci95_high']*100:+.2f}%`] (`m=8`: **`{pc['Arm_D_minus_Arm_C2_m8_plus_pass_mean']['diff_mean']*100:+.2f}%`**)",
            f"- **`Arm C2_Prose50 - Arm B_WordyClear` (`N = 160`)**: **`{pc['Arm_C2_minus_Arm_B_greedy_plus_pass']['diff_mean']*100:+.2f}%`** | **`Arm C2_Prose50 - Arm C_DenseSpec`**: **`{pc['Arm_C2_minus_Arm_C_greedy_plus_pass']['diff_mean']*100:+.2f}%`**",
            f"- **`Syntactic + Lexical` (`N = 80`) Recovery**: `D - C` = **`{sl['Arm_D_minus_Arm_C_greedy_plus_pass']['diff_mean']*100:+.2f}%`**, `C2 - C` = **`{sl['Arm_C2_minus_Arm_C_greedy_plus_pass']['diff_mean']*100:+.2f}%`**, `D - C2` = **`{sl['Arm_D_minus_Arm_C2_greedy_plus_pass']['diff_mean']*100:+.2f}%`**",
            f"- **`19` `B-Pass / C-Fail` Cliff Recovery**: `Arm D_CADSlot` recovered **`{cl19['Arm_D_CADSlot_recovered_count']}/19` (`{cl19['Arm_D_CADSlot_recovery_rate']*100:.1f}%`)** vs. `Arm C2_Prose50` **`{cl19['Arm_C2_Prose50_recovered_count']}/19` (`{cl19['Arm_C2_Prose50_recovery_rate']*100:.1f}%`)** (`Arm 0_OrigClear`: `{cl19['Arm_0_OrigClear_pass_count']}/19`)",
            f"- **Token-Rate Matching (`Arm C2` vs. `Arm D`)**: `{rm['Arm_C2_vs_Arm_D_rel_tok_diff']*100:.2f}%` relative diff (`D/B = {rm['Arm_D_over_Arm_B_mean_tok_ratio']*100:.1f}%`, `Util/100Tok` ratio `D/B = {rm['Utility_per_100_Tok_ratio_D_over_B']:.2f}x`)",
            f"- **Same-GPU `batch_size=1` Latency (`Arm D - Arm B`)**: `TTFT_ms` = **`{pc['Arm_D_minus_Arm_B_same_gpu_TTFT_ms']['diff_mean']:+.2f} ms`** [`{pc['Arm_D_minus_Arm_B_same_gpu_TTFT_ms']['ci95_low']:+.2f}, {pc['Arm_D_minus_Arm_B_same_gpu_TTFT_ms']['ci95_high']:+.2f}`] | `Total_Turn_ms` = **`{pc['Arm_D_minus_Arm_B_same_gpu_Total_Turn_ms']['diff_mean']:+.1f} ms`** [`{pc['Arm_D_minus_Arm_B_same_gpu_Total_Turn_ms']['ci95_low']:+.1f}, {pc['Arm_D_minus_Arm_B_same_gpu_Total_Turn_ms']['ci95_high']:+.1f}`]",
            "",
            "## 3. Same-GPU Latency Anchor on `N_sub = 40` Stratified Tasks",
            "",
            "| Arm | `L_tok` | `TTFT_ms` | `Decode_ms` | `Total_Turn_ms` | `Gen_Tokens` | `Code_AST_Tokens` | `HumanEval+` `Pass@1` |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in ARM_NAMES_V2:
        sa = sub40["arms"][arm]
        lines.append(
            f"| **`{arm}`** | `{sa['L_tok']['mean']:.1f}` | `{sa['TTFT_ms']['mean']:.2f}` | "
            f"`{sa['Decode_ms']['mean']:.1f}` | **`{sa['Total_Turn_ms']['mean']:.1f}`** | "
            f"`{sa['Gen_Tokens']['mean']:.1f}` | `{sa['Code_AST_Tokens']['mean']:.1f}` | "
            f"`{sa['humaneval_plus_greedy_pass_at_1']['mean']*100:.2f}%` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    import warnings

    warnings.filterwarnings("ignore", category=FutureWarning)
    t_run0 = time.monotonic()
    set_all_seeds(SEED)
    assert torch.cuda.is_available(), "CUDA GPU required for Stage B runner."
    gpu_name = torch.cuda.get_device_name(0)
    hf_token = os.environ.get("HF_TOKEN") or None

    manifest = json.loads((EXP_DIR / "manifest.json").read_text(encoding="utf-8"))
    cliff_19_ids = {x["task_id"] for x in manifest["cohorts"]["cliff_19_b_pass_c_fail"]}

    bundle = torch.load(resolve_bp1_artifact("exp_bitpack_01_dataset.pt"), weights_only=False)
    tasks: list[dict[str, Any]] = bundle["tasks"]
    assert len(tasks) == 160

    locked_cp1 = json.loads(resolve_bp1_artifact("compiled_prompts.json").read_text(encoding="utf-8"))
    locked_cp1_items: list[dict[str, Any]] = locked_cp1["items"]
    with resolve_bp1_artifact("per_task_metrics.csv").open("r", encoding="utf-8") as f:
        bp1_csv_rows = list(csv.DictReader(f))
    assert len(locked_cp1_items) == 160 and len(bp1_csv_rows) == 160

    coder_tok = AutoTokenizer.from_pretrained(CODER_MODEL_ID, token=hf_token)

    from huggingface_hub import snapshot_download

    _qwen_allow = ["model-*.safetensors", "*.json", "tokenizer*", "vocab*", "merges*"]
    _prefetch_pool = ThreadPoolExecutor(max_workers=1)
    _qwen_future = _prefetch_pool.submit(
        snapshot_download,
        repo_id=CODER_MODEL_ID,
        token=hf_token,
        allow_patterns=_qwen_allow,
        max_workers=8,
    )
    if not (EXP_DIR / "compiled_prompts_v2.json").is_file():
        print(f"[Prefetch] Fast-fetching {COMPILER_MODEL_ID} shards (max_workers=8)...")
        snapshot_download(
            repo_id=COMPILER_MODEL_ID,
            token=hf_token,
            allow_patterns=_qwen_allow,
            max_workers=8,
        )

    # Phase 1: Blinded Cross-Model Compilation (loads cached compiled_prompts_v2.json in 0.01s if pre-compiled)
    compiled_items_v2, phase1_stats = run_phase1_prompt_compilation_v2(
        tasks, locked_cp1_items, coder_tok, hf_token
    )

    _qwen_future.result()
    _prefetch_pool.shutdown(wait=True)

    # Phase 2: Qwen2.5-Coder-7B-Instruct (bfloat16, sdpa)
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

    # Step 2.1: Exact Conditional Self-Information across all 160 x 6 = 960 prompts
    print("[Step 2.1] Scoring conditional self-information across 960 prompts (160 x 6 arms)...")
    t_s21 = time.monotonic()
    info_raw: dict[tuple[int, str], dict[str, float]] = {}
    for i, t in enumerate(tasks):
        for arm in ARM_NAMES_V2:
            spec_txt = compiled_items_v2[i]["prompts"][arm]
            info_raw[(i, arm)] = score_conditional_spec_self_info(
                coder_model, coder_tok, t["signature_and_imports"], spec_txt
            )
    step21_sec = round(time.monotonic() - t_s21, 3)
    print(f"[Step 2.1 Complete] 960 prompts scored in {step21_sec}s.")

    # Step 2.2a: 8 GPU warmup turns + exact batch_size=1 CUDA-event greedy timing across all 5 clear arms on sub40 U {HE/12, 63, 74}
    print("[Step 2.2a] Running 8 GPU warmup turns...")
    warmup_msgs = build_coder_chat_messages(
        compiled_items_v2[0]["prompts"]["Arm_0_OrigClear"],
        tasks[0]["signature_and_imports"],
        code_only_isolation=False,
    )
    for _ in range(8):
        _ = timed_unpadded_greedy_turn(coder_model, coder_tok, warmup_msgs, eos_ids, max_new_tokens=96)
    torch.cuda.synchronize()

    featured_cliff_trace_ids = {"HumanEval/12", "HumanEval/63", "HumanEval/74"}
    clear_5_arms = (
        "Arm_0_OrigClear",
        "Arm_B_WordyClear",
        "Arm_C_DenseSpec",
        "Arm_C2_Prose50",
        "Arm_D_CADSlot",
    )
    bs1_timed_indices = [
        i
        for i, t in enumerate(tasks)
        if bool(t.get("is_code_only_isolation_sub40")) or (t["task_id"] in featured_cliff_trace_ids)
    ]
    bs1_timed_set = set(bs1_timed_indices)
    print(
        f"[Step 2.2a] Benchmarking {len(bs1_timed_indices)} x 5 = {len(bs1_timed_indices) * 5} "
        "interleaved unpadded batch_size=1 CUDA-event greedy turns (sub40 U featured_cliffs)..."
    )
    t_s22 = time.monotonic()
    greedy_turns: dict[tuple[int, str], dict[str, Any]] = {}
    for rot_pos, i in enumerate(bs1_timed_indices):
        t = tasks[i]
        rotated_5 = [clear_5_arms[(rot_pos + k) % 5] for k in range(5)]
        for arm in rotated_5:
            msgs = build_coder_chat_messages(
                compiled_items_v2[i]["prompts"][arm],
                t["signature_and_imports"],
                code_only_isolation=False,
            )
            tr = timed_unpadded_greedy_turn(coder_model, coder_tok, msgs, eos_ids, max_new_tokens=384)
            extracted = extract_python_code(tr["raw_response"], t["entry_point"], t["signature_and_imports"])
            pure_ast = extract_pure_code_ast_source(extracted)
            tr["extracted_code"] = extracted
            tr["Code_AST_Tokens"] = (
                len(coder_tok.encode(pure_ast, add_special_tokens=False)) if pure_ast else 0
            )
            greedy_turns[(i, arm)] = tr
        if (rot_pos + 1) % 10 == 0 or (rot_pos + 1) == len(bs1_timed_indices):
            print(
                f"[Step 2.2a] {rot_pos + 1}/{len(bs1_timed_indices)} tasks x 5 clear arms timed "
                f"({time.monotonic() - t_s22:.1f}s)"
            )
    step22_sec = round(time.monotonic() - t_s22, 3)

    # Step 2.2b: Fast length-sorted batched T=0.0 greedy generation for remaining non-sub40 tasks on (Arm_B, Arm_C2, Arm_D)
    rem_indices = [i for i in range(len(tasks)) if i not in bs1_timed_set]
    print(
        f"[Step 2.2b] Running batched greedy (T=0.0, batch=48) across remaining "
        f"{len(rem_indices)} x 3 = {len(rem_indices) * 3} prompts..."
    )
    t_s22b = time.monotonic()
    batch_greedy_keys: list[tuple[int, str]] = []
    batch_greedy_msgs: list[list[dict[str, str]]] = []
    for i in rem_indices:
        t = tasks[i]
        for arm in SAME_GPU_FULL160_ARMS:
            batch_greedy_keys.append((i, arm))
            batch_greedy_msgs.append(
                build_coder_chat_messages(
                    compiled_items_v2[i]["prompts"][arm],
                    t["signature_and_imports"],
                    code_only_isolation=False,
                )
            )
    batch_greedy_outs = batched_greedy_generate_sorted(
        coder_model, coder_tok, batch_greedy_msgs, eos_ids, max_new_tokens=384, batch_size=48
    )
    for pos, (i, arm) in enumerate(batch_greedy_keys):
        t = tasks[i]
        tr = batch_greedy_outs[pos]
        extracted = extract_python_code(tr["raw_response"], t["entry_point"], t["signature_and_imports"])
        pure_ast = extract_pure_code_ast_source(extracted)
        tr["extracted_code"] = extracted
        tr["Code_AST_Tokens"] = (
            len(coder_tok.encode(pure_ast, add_special_tokens=False)) if pure_ast else 0
        )
        greedy_turns[(i, arm)] = tr
    step22b_sec = round(time.monotonic() - t_s22b, 3)
    print(f"[Step 2.2b Complete] {len(batch_greedy_keys)} greedy prompts finished in {step22b_sec}s.")

    # Step 2.3: Length-sorted batched m = 8 stochastic rollouts on Arm_C2_Prose50 and Arm_D_CADSlot (2,560 samples)
    total_vram_gib = float(torch.cuda.get_device_properties(0).total_memory) / (1024.0**3)
    m8_batch_sz = 80 if total_vram_gib >= 70.0 else 56
    m8_target_arms = ("Arm_C2_Prose50", "Arm_D_CADSlot")
    print(
        f"[Step 2.3] Sampling m=8 stochastic implementations across 320 prompts (2,560 samples, batch={m8_batch_sz})..."
    )
    t_s23 = time.monotonic()
    flat_m8_keys: list[tuple[int, str]] = []
    flat_m8_msgs: list[list[dict[str, str]]] = []
    for i, t in enumerate(tasks):
        for arm in m8_target_arms:
            flat_m8_keys.append((i, arm))
            flat_m8_msgs.append(
                build_coder_chat_messages(
                    compiled_items_v2[i]["prompts"][arm],
                    t["signature_and_imports"],
                    code_only_isolation=False,
                )
            )
    grouped_m8_raw = batched_m8_stochastic_rollouts_sorted(
        coder_model,
        coder_tok,
        flat_m8_msgs,
        m_samples=8,
        max_new_tokens=320,
        micro_batch_size=m8_batch_sz,
    )
    step23_gen_sec = round(time.monotonic() - t_s23, 3)

    peak_vram_gib = round(float(torch.cuda.max_memory_allocated(0)) / (1024.0**3), 3)
    del coder_model
    gc.collect()
    torch.cuda.empty_cache()

    # Step 2.3b: Parallel CPU Fork-Server Sandbox Evaluation (isolated post-hoc inside bitpack02_gt_worker)
    n_workers = min(16, max(4, os.cpu_count() or 8))
    print(f"[Step 2.3b] Launching {n_workers} parallel 768MB fork-server sandboxes...")
    t_sbx = time.monotonic()
    worker_sandboxes = [SandboxClient() for _ in range(n_workers)]

    m8_map: dict[tuple[int, str], list[str]] = {}
    for flat_idx, (i, arm) in enumerate(flat_m8_keys):
        t = tasks[i]
        m8_map[(i, arm)] = [
            extract_python_code(raw_resp, t["entry_point"], t["signature_and_imports"])
            for raw_resp in grouped_m8_raw[flat_idx]
        ]

    eval_jobs: list[tuple[int, str, dict[str, Any], str, list[str] | None]] = []
    for (i, arm), tr in greedy_turns.items():
        eval_jobs.append((i, arm, tasks[i], tr["extracted_code"], m8_map.get((i, arm))))

    sandbox_results: dict[tuple[int, str], dict[str, Any]] = {}

    def _run_sbx_job(
        idx_and_job: tuple[int, tuple[int, str, dict[str, Any], str, list[str] | None]],
    ) -> tuple[tuple[int, str], dict[str, Any]]:
        j_idx, (t_i, arm_name, task_obj, g_code, m8_codes) = idx_and_job
        sbx = worker_sandboxes[j_idx % n_workers]
        return (t_i, arm_name), evaluate_task_arm_posthoc(sbx, task_obj, g_code, m8_codes)

    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        for key_pair, res_dict in pool.map(_run_sbx_job, enumerate(eval_jobs)):
            sandbox_results[key_pair] = res_dict

    for sbx in worker_sandboxes:
        sbx.close()
    sandbox_eval_sec = round(time.monotonic() - t_sbx, 3)
    print(f"[Step 2.3b Complete] Scored {len(eval_jobs)} (task, arm) bundles in {sandbox_eval_sec}s.")

    # Assemble complete 6-arm per-task records & verify Arm B cross-run reproducibility
    per_arm_records: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_NAMES_V2}
    csv_rows_v2: list[dict[str, Any]] = []
    arm_b_bp1_matches = 0

    for i, t in enumerate(tasks):
        bp1_row = bp1_csv_rows[i]
        is_cliff19 = int(t["task_id"] in cliff_19_ids)
        row_csv: dict[str, Any] = {
            "task_id": t["task_id"],
            "entry_point": t["entry_point"],
            "ambiguity_class": t["assigned_ambiguity_class"],
            "is_sub40_anchor": int(bool(t["is_code_only_isolation_sub40"])),
            "is_cliff19_b_pass_c_fail": is_cliff19,
        }

        for arm in ARM_NAMES_V2:
            short = ARM_SHORT_MAP[arm]
            spec_txt = compiled_items_v2[i]["prompts"][arm]
            inf = info_raw[(i, arm)]

            if arm in ("Arm_C2_Prose50", "Arm_D_CADSlot"):
                sbx_r = sandbox_results[(i, arm)]
                gt_turn = greedy_turns[(i, arm)]
                lat_bs1 = bool(gt_turn.get("latency_measured_bs1", False))
                h_func_val = float(sbx_r["H_func_bits"])
                f_cons_val = float(sbx_r["func_consistency"])
                h_ast_val = float(sbx_r["H_ast_bits"])
                g_plus = int(sbx_r["greedy_plus_pass"])
                g_base = int(sbx_r["greedy_base_pass"])
                m8_plus = float(sbx_r["m8_plus_pass_mean"])
                m8_base = float(sbx_r["m8_base_pass_mean"])
                ttft_v = float(gt_turn["TTFT_ms"]) if gt_turn["TTFT_ms"] is not None else None
                dec_v = float(gt_turn["Decode_ms"]) if gt_turn["Decode_ms"] is not None else None
                turn_v = float(gt_turn["Total_Turn_ms"]) if gt_turn["Total_Turn_ms"] is not None else None
                gen_v = int(gt_turn["Gen_Tokens"])
                ast_v = int(gt_turn["Code_AST_Tokens"])
                extra_sbx = sbx_r
            elif arm == "Arm_B_WordyClear":
                sbx_r = sandbox_results[(i, arm)]
                gt_turn = greedy_turns[(i, arm)]
                lat_bs1 = bool(gt_turn.get("latency_measured_bs1", False))
                bp1_b_plus = int(bp1_row["armB_plus_pass1"])
                g_plus = int(sbx_r["greedy_plus_pass"])
                g_base = int(sbx_r["greedy_base_pass"])
                if g_plus == bp1_b_plus:
                    arm_b_bp1_matches += 1
                h_func_val = float(bp1_row["armB_H_func"])
                f_cons_val = float(bp1_row["armB_consistency"])
                h_ast_val = float(bp1_row["armB_H_ast"])
                m8_plus = float(bp1_row["armB_m8_plus_mean"])
                m8_base = float(g_base)
                ttft_v = float(gt_turn["TTFT_ms"]) if gt_turn["TTFT_ms"] is not None else None
                dec_v = float(gt_turn["Decode_ms"]) if gt_turn["Decode_ms"] is not None else None
                turn_v = float(gt_turn["Total_Turn_ms"]) if gt_turn["Total_Turn_ms"] is not None else None
                gen_v = int(gt_turn["Gen_Tokens"])
                ast_v = int(gt_turn["Code_AST_Tokens"])
                extra_sbx = {
                    **sbx_r,
                    "bitpack01_plus_pass": bp1_b_plus,
                }
            else:
                # Locked BITPACK-01 accuracy/entropy across N=160; use same-GPU batch_size=1 latency when measured on sub40/cliff
                gt_opt = greedy_turns.get((i, arm))
                lat_bs1 = bool(gt_opt and gt_opt.get("latency_measured_bs1", False))
                h_func_val = float(bp1_row[f"arm{short}_H_func"])
                f_cons_val = float(bp1_row[f"arm{short}_consistency"])
                h_ast_val = float(bp1_row[f"arm{short}_H_ast"])
                g_plus = int(bp1_row[f"arm{short}_plus_pass1"])
                g_base = int(bp1_row[f"arm{short}_base_pass1"])
                m8_plus = float(bp1_row[f"arm{short}_m8_plus_mean"])
                m8_base = float(g_base)
                if lat_bs1 and gt_opt is not None:
                    ttft_v = float(gt_opt["TTFT_ms"])
                    dec_v = float(gt_opt["Decode_ms"])
                    turn_v = float(gt_opt["Total_Turn_ms"])
                else:
                    # Keep Arm_A_WordyAmb BP-01 reference latency on its sub40 rows only
                    is_arm_a_sub40 = (arm == "Arm_A_WordyAmb") and bool(t.get("is_code_only_isolation_sub40"))
                    lat_bs1 = is_arm_a_sub40
                    ttft_v = float(bp1_row[f"arm{short}_TTFT_ms"]) if is_arm_a_sub40 else None
                    dec_v = float(bp1_row[f"arm{short}_Decode_ms"]) if is_arm_a_sub40 else None
                    turn_v = float(bp1_row[f"arm{short}_Total_Turn_ms"]) if is_arm_a_sub40 else None
                gen_v = int(bp1_row[f"arm{short}_Gen_Tokens"])
                ast_v = int(bp1_row[f"arm{short}_Code_AST_Tokens"])
                extra_sbx = {}

            comp_metrics = compute_prompt_information_metrics(
                prompt_text=spec_txt,
                l_tok=int(inf["L_tok"]),
                i_bits=float(inf["I_bits"]),
                h_func_bits=h_func_val,
                m_samples=8,
            )
            full_rec = {
                "task_id": t["task_id"],
                "entry_point": t["entry_point"],
                "ambiguity_class": t["assigned_ambiguity_class"],
                "arm": arm,
                "latency_measured_bs1": lat_bs1,
                **comp_metrics,
                "full_user_L_tok": inf["full_user_L_tok"],
                "full_user_I_bits": round(inf["full_user_I_bits"], 4),
                "H_func_bits": h_func_val,
                "func_consistency": f_cons_val,
                "H_ast_bits": h_ast_val,
                "greedy_plus_pass": g_plus,
                "greedy_base_pass": g_base,
                "m8_plus_pass_mean": m8_plus,
                "m8_base_pass_mean": m8_base,
                "TTFT_ms": ttft_v,
                "Decode_ms": dec_v,
                "Total_Turn_ms": turn_v,
                "Gen_Tokens": gen_v,
                "Code_AST_Tokens": ast_v,
                **extra_sbx,
            }
            per_arm_records[arm].append(full_rec)

            row_csv[f"arm{short}_L_tok"] = comp_metrics["L_tok"]
            row_csv[f"arm{short}_I_bits"] = round(comp_metrics["I_bits"], 3)
            row_csv[f"arm{short}_h_tok"] = round(comp_metrics["h_tok"], 4)
            row_csv[f"arm{short}_zlib"] = round(comp_metrics["zlib_ratio"], 4)
            row_csv[f"arm{short}_H_func"] = round(h_func_val, 4)
            row_csv[f"arm{short}_consistency"] = round(f_cons_val, 4)
            row_csv[f"arm{short}_H_ast"] = round(h_ast_val, 4)
            row_csv[f"arm{short}_rho_collapse"] = round(comp_metrics["rho_collapse"], 5)
            row_csv[f"arm{short}_plus_pass1"] = g_plus
            row_csv[f"arm{short}_base_pass1"] = g_base
            row_csv[f"arm{short}_m8_plus_mean"] = round(m8_plus, 4)
            row_csv[f"arm{short}_TTFT_ms"] = round(ttft_v, 3) if ttft_v is not None else ""
            row_csv[f"arm{short}_Decode_ms"] = round(dec_v, 3) if dec_v is not None else ""
            row_csv[f"arm{short}_Total_Turn_ms"] = round(turn_v, 3) if turn_v is not None else ""
            row_csv[f"arm{short}_Gen_Tokens"] = gen_v
            row_csv[f"arm{short}_Code_AST_Tokens"] = ast_v
        row_csv["armB_bp1_plus_pass1"] = int(bp1_row["armB_plus_pass1"])
        csv_rows_v2.append(row_csv)

    csv_v2_path = EXP_DIR / "per_task_metrics_v2.csv"
    with csv_v2_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows_v2[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows_v2)

    # Stage C Summaries: Overall (N=160), Stratified (4 x 40), Syntactic+Lexical (N=80), and Sub-40 Same-GPU 6-Arm Anchor
    overall_summaries = {
        arm: summarize_arm_records(per_arm_records[arm], seed=SEED + idx * 50)
        for idx, arm in enumerate(ARM_NAMES_V2)
    }

    stratified_summaries: dict[str, dict[str, Any]] = {}
    for cls in AMBIGUITY_CLASSES:
        cls_recs = {
            arm: [r for r in per_arm_records[arm] if r["ambiguity_class"] == cls]
            for arm in ARM_NAMES_V2
        }
        stratified_summaries[cls] = {
            "arm_summaries": {
                arm: summarize_arm_records(cls_recs[arm], seed=SEED + 500 + idx * 30)
                for idx, arm in enumerate(ARM_NAMES_V2)
            },
            "paired_Arm_D_minus_Arm_B_plus": bootstrap_paired_diff_ci(
                [float(r["greedy_plus_pass"]) for r in cls_recs["Arm_D_CADSlot"]],
                [float(r["greedy_plus_pass"]) for r in cls_recs["Arm_B_WordyClear"]],
            ),
            "paired_Arm_D_minus_Arm_C_plus": bootstrap_paired_diff_ci(
                [float(r["greedy_plus_pass"]) for r in cls_recs["Arm_D_CADSlot"]],
                [float(r["greedy_plus_pass"]) for r in cls_recs["Arm_C_DenseSpec"]],
            ),
            "paired_Arm_D_minus_Arm_C2_plus": bootstrap_paired_diff_ci(
                [float(r["greedy_plus_pass"]) for r in cls_recs["Arm_D_CADSlot"]],
                [float(r["greedy_plus_pass"]) for r in cls_recs["Arm_C2_Prose50"]],
            ),
            "paired_Arm_C2_minus_Arm_C_plus": bootstrap_paired_diff_ci(
                [float(r["greedy_plus_pass"]) for r in cls_recs["Arm_C2_Prose50"]],
                [float(r["greedy_plus_pass"]) for r in cls_recs["Arm_C_DenseSpec"]],
            ),
        }

    synlex_summaries = {
        arm: summarize_arm_records(
            [r for r in per_arm_records[arm] if r["ambiguity_class"] in ("lexical", "syntactic")],
            seed=SEED + 800 + idx * 25,
        )
        for idx, arm in enumerate(ARM_NAMES_V2)
    }

    # Same-GPU Latency Anchor on N_sub = 40 (direct same-GPU turns on all 5 clear arms + locked Arm_A)
    sub40_indices = [i for i, t in enumerate(tasks) if bool(t.get("is_code_only_isolation_sub40"))]
    sub40_arms_summary: dict[str, Any] = {}
    sub40_turns_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_NAMES_V2}
    for i in sub40_indices:
        for arm in ARM_NAMES_V2:
            tr = greedy_turns.get((i, arm))
            sr = sandbox_results.get((i, arm))
            rec_fallback = per_arm_records[arm][i]
            inf = info_raw[(i, arm)]
            sub40_turns_by_arm[arm].append(
                {
                    "L_tok": float(inf["L_tok"]),
                    "TTFT_ms": float(tr["TTFT_ms"]) if tr is not None else float(rec_fallback["TTFT_ms"]),
                    "Decode_ms": float(tr["Decode_ms"]) if tr is not None else float(rec_fallback["Decode_ms"]),
                    "Total_Turn_ms": float(tr["Total_Turn_ms"]) if tr is not None else float(rec_fallback["Total_Turn_ms"]),
                    "Gen_Tokens": float(tr["Gen_Tokens"]) if tr is not None else float(rec_fallback["Gen_Tokens"]),
                    "Code_AST_Tokens": float(tr["Code_AST_Tokens"]) if tr is not None else float(rec_fallback["Code_AST_Tokens"]),
                    "greedy_plus_pass": float(sr["greedy_plus_pass"]) if sr is not None else float(rec_fallback["greedy_plus_pass"]),
                }
            )
    for arm in ARM_NAMES_V2:
        recs40 = sub40_turns_by_arm[arm]
        sub40_arms_summary[arm] = {
            "n_tasks": len(recs40),
            "L_tok": bootstrap_mean_ci([r["L_tok"] for r in recs40]),
            "TTFT_ms": bootstrap_mean_ci([r["TTFT_ms"] for r in recs40]),
            "Decode_ms": bootstrap_mean_ci([r["Decode_ms"] for r in recs40]),
            "Total_Turn_ms": bootstrap_mean_ci([r["Total_Turn_ms"] for r in recs40]),
            "Gen_Tokens": bootstrap_mean_ci([r["Gen_Tokens"] for r in recs40]),
            "Code_AST_Tokens": bootstrap_mean_ci([r["Code_AST_Tokens"] for r in recs40]),
            "humaneval_plus_greedy_pass_at_1": bootstrap_mean_ci([r["greedy_plus_pass"] for r in recs40]),
        }

    sub40_anchor_payload = {
        "n_tasks": len(sub40_indices),
        "arms": sub40_arms_summary,
        "paired_Arm_D_minus_Arm_0_Total_Turn_ms": bootstrap_paired_diff_ci(
            [r["Total_Turn_ms"] for r in sub40_turns_by_arm["Arm_D_CADSlot"]],
            [r["Total_Turn_ms"] for r in sub40_turns_by_arm["Arm_0_OrigClear"]],
        ),
        "paired_Arm_D_minus_Arm_C_Total_Turn_ms": bootstrap_paired_diff_ci(
            [r["Total_Turn_ms"] for r in sub40_turns_by_arm["Arm_D_CADSlot"]],
            [r["Total_Turn_ms"] for r in sub40_turns_by_arm["Arm_C_DenseSpec"]],
        ),
        "paired_Arm_D_minus_Arm_B_Total_Turn_ms": bootstrap_paired_diff_ci(
            [r["Total_Turn_ms"] for r in sub40_turns_by_arm["Arm_D_CADSlot"]],
            [r["Total_Turn_ms"] for r in sub40_turns_by_arm["Arm_B_WordyClear"]],
        ),
    }

    verdict_info = evaluate_stage_c_verdict_v2(
        per_arm_records, cliff_19_task_ids=cliff_19_ids, seed=SEED
    )

    # Build decoded_cadslot_traces.json including mandatory cliff tasks HumanEval/12, HumanEval/63, HumanEval/74 + all 19 cliff tasks!
    priority_cliff_ids = ["HumanEval/12", "HumanEval/74", "HumanEval/63"]
    ordered_trace_indices: list[int] = []
    idx_by_tid = {t["task_id"]: idx for idx, t in enumerate(tasks)}
    for ptid in priority_cliff_ids:
        if ptid in idx_by_tid:
            ordered_trace_indices.append(idx_by_tid[ptid])
    for i, t in enumerate(tasks):
        if t["task_id"] in cliff_19_ids and i not in ordered_trace_indices:
            ordered_trace_indices.append(i)

    decoded_traces: list[dict[str, Any]] = []
    for pick in ordered_trace_indices:
        t_obj = tasks[pick]
        arms_trace: dict[str, Any] = {}
        for arm in ARM_NAMES_V2:
            r_arm = per_arm_records[arm][pick]
            gt_t = greedy_turns.get((pick, arm), {})
            sbx_t = sandbox_results.get((pick, arm), {})
            arms_trace[arm] = {
                "prompt_text": compiled_items_v2[pick]["prompts"][arm],
                "L_tok": r_arm["L_tok"],
                "I_bits": round(r_arm["I_bits"], 2),
                "h_tok": round(r_arm["h_tok"], 3),
                "H_func_bits": r_arm["H_func_bits"],
                "func_consistency": r_arm["func_consistency"],
                "H_ast_bits": r_arm["H_ast_bits"],
                "humaneval_plus_greedy_pass": r_arm["greedy_plus_pass"],
                "humaneval_base_greedy_pass": r_arm["greedy_base_pass"],
                "same_gpu_greedy_plus_pass": sbx_t.get("greedy_plus_pass", r_arm["greedy_plus_pass"]),
                "greedy_plus_error": sbx_t.get("greedy_plus_error", ""),
                "humaneval_plus_m8_pass_mean": r_arm["m8_plus_pass_mean"],
                "TTFT_ms": gt_t.get("TTFT_ms", r_arm["TTFT_ms"]),
                "Decode_ms": gt_t.get("Decode_ms", r_arm["Decode_ms"]),
                "Total_Turn_ms": gt_t.get("Total_Turn_ms", r_arm["Total_Turn_ms"]),
                "Gen_Tokens": gt_t.get("Gen_Tokens", r_arm["Gen_Tokens"]),
                "Code_AST_Tokens": gt_t.get("Code_AST_Tokens", r_arm["Code_AST_Tokens"]),
                "generated_code": gt_t.get("extracted_code", ""),
            }
        decoded_traces.append(
            {
                "task_id": t_obj["task_id"],
                "entry_point": t_obj["entry_point"],
                "ambiguity_class": t_obj["assigned_ambiguity_class"],
                "is_cliff19_b_pass_c_fail": t_obj["task_id"] in cliff_19_ids,
                "signature_and_imports": t_obj["signature_and_imports"],
                "arms": arms_trace,
            }
        )

    (EXP_DIR / "decoded_cadslot_traces.json").write_text(
        json.dumps(decoded_traces, indent=2) + "\n", encoding="utf-8"
    )

    arm_b_bp1_count = sum(int(r["armB_plus_pass1"]) for r in bp1_csv_rows)
    arm_b_v2_count = overall_summaries["Arm_B_WordyClear"]["humaneval_plus_greedy_pass_count"]

    total_wall_sec = round(time.monotonic() - t_run0, 3)
    results_payload = {
        "experiment": "Exp_BITPACK_02",
        "seed": SEED,
        "compiler_model_id": COMPILER_MODEL_ID,
        "coder_model_id": CODER_MODEL_ID,
        "n_tasks": len(tasks),
        "n_syntactic_plus_lexical": 80,
        "n_cliff19_b_pass_c_fail": len(cliff_19_ids),
        "n_sub40_same_gpu_anchor": len(sub40_indices),
        "gpu_device": gpu_name,
        "peak_vram_gib": peak_vram_gib,
        "arm_b_cross_run_parity": {
            "bitpack_01_greedy_plus_pass_count": arm_b_bp1_count,
            "bitpack_02_same_gpu_greedy_plus_pass_count": arm_b_v2_count,
            "exact_task_level_agreement_out_of_160": arm_b_bp1_matches,
            "pass_count_delta": arm_b_v2_count - arm_b_bp1_count,
        },
        "timing_breakdown_sec": {
            "phase1_compilation_v2_sec": phase1_stats["phase1_wall_sec"],
            "phase2_load_and_total_sec": round(time.monotonic() - t_p2, 3),
            "step21_self_info_960_sec": step21_sec,
            "step22_greedy_480_turns_sec": step22_sec,
            "step22b_anchor_cliff_turns_sec": step22b_sec,
            "step23_m8_2560_rollouts_sec": step23_gen_sec,
            "step23b_parallel_sandbox_evals_sec": sandbox_eval_sec,
            "gpu_runner_total_wall_sec": total_wall_sec,
        },
        "phase1_compiler_validation_stats": phase1_stats,
        "primary_verdict": verdict_info["primary_verdict"],
        "stage_c_verdict": verdict_info,
        "overall_160_summaries": overall_summaries,
        "syntactic_lexical_80_summaries": synlex_summaries,
        "stratified_by_ambiguity_class": stratified_summaries,
        "sub40_same_gpu_6arm_latency_anchor": sub40_anchor_payload,
    }

    (EXP_DIR / "results.json").write_text(json.dumps(results_payload, indent=2) + "\n", encoding="utf-8")
    report_md = build_markdown_report_v2(results_payload)
    (EXP_DIR / "report.md").write_text(report_md + "\n", encoding="utf-8")
    print(f"[Exp BITPACK-02 DONE] Verdict = {verdict_info['primary_verdict']} | Wall = {total_wall_sec}s")


if __name__ == "__main__":
    main()
