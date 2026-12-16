#!/usr/bin/env python3
"""Exp SWARM-01 Stage B & C Hardware-Timed GPU Runner (`Qwen/Qwen2.5-Coder-7B-Instruct`).

STRICT ZERO-LEAKAGE & TEMPORAL SEPARATION:
1. Phase 1 loads ONLY `bundle["public_tasks"]` (`N = 40` classes: `20` Stratum M + `20` Stratum L)
   and executes all 5 coordination arms (`Arm 0..Arm 4`) cyclically (`batch_size = 1`, `bfloat16`,
   `sdpa`, `T = 0.0` greedy, CUDA-event timed `TTFT_ms`, `Decode_ms`, `Total_Turn_ms`) against
   visible `y_ci` smoke tests ONLY, flushing `checkpoint_swarm01.jsonl` after every class.
2. Phase 2 unloads `Qwen2.5-Coder-7B-Instruct` completely from GPU memory, and ONLY THEN evaluates
   committed final class implementations against 100% held-out `bundle["heldout_oracle"]`
   (`778` held-out unit tests + `46` class-level `Main` integration tests).
"""

from __future__ import annotations

import os
import warnings

os.environ["USE_HUB_KERNELS"] = "OFF"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

import csv
import gc
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

from huggingface_hub import snapshot_download
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from swarm01_protocols import (  # noqa: E402
    ARM_NAMES,
    run_arm0_solo_seq,
    run_arm1_prose_swarm,
    run_arm2_paraphrase_exec,
    run_arm3_sqlite_verbatim,
    run_arm4_sqlite_zeroprose,
)
from swarm01_sandbox import SwarmSandboxClient  # noqa: E402
from swarm01_scoring import (  # noqa: E402
    aggregate_all_swarm01_results,
    evaluate_class_on_hidden_oracle,
)

SEED = 20261216
CODER_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
DATASET_PT = EXP_DIR / "exp_swarm_01_dataset.pt"
CHECKPOINT_JSONL = EXP_DIR / "checkpoint_swarm01.jsonl"
PER_CLASS_CSV = EXP_DIR / "per_class_metrics.csv"
DECODED_TRACES_JSON = EXP_DIR / "decoded_swarm_traces.json"
RESULTS_JSON = EXP_DIR / "results.json"
REPORT_MD = EXP_DIR / "report.md"

ARM_RUNNER_MAP = {
    "Arm_0_Solo_Seq": run_arm0_solo_seq,
    "Arm_1_Prose_Swarm": run_arm1_prose_swarm,
    "Arm_2_Paraphrase_Exec": run_arm2_paraphrase_exec,
    "Arm_3_SQLite_Verbatim": run_arm3_sqlite_verbatim,
    "Arm_4_SQLite_ZeroProse": run_arm4_sqlite_zeroprose,
}


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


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
    raise TypeError(f"Unsupported chat encoding type: {type(enc)}")


def collect_eos_ids(tokenizer: Any, model: Any) -> set[int]:
    eos: set[int] = set()
    if tokenizer.eos_token_id is not None:
        if isinstance(tokenizer.eos_token_id, int):
            eos.add(int(tokenizer.eos_token_id))
        else:
            eos.update(int(x) for x in tokenizer.eos_token_id)
    gen_eos = getattr(model.generation_config, "eos_token_id", None)
    if gen_eos is not None:
        if isinstance(gen_eos, int):
            eos.add(int(gen_eos))
        else:
            eos.update(int(x) for x in gen_eos)
    for special_tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(special_tok)
        if isinstance(tid, int) and tid >= 0:
            eos.add(tid)
    return eos


def timed_unpadded_greedy_turn(
    coder_model: Any,
    coder_tok: Any,
    messages: list[dict[str, str]],
    eos_ids: set[int],
    max_new_tokens: int,
) -> dict[str, Any]:
    """Exact `batch_size = 1` CUDA-event timed `T = 0.0` greedy turn (`ttft_ms`, `decode_ms`, `turn_ms`)."""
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
    turn_ms = float(ev_start.elapsed_time(ev_end))
    # Exclude trailing EOS token from decoded string
    clean_ids = [t for t in gen_token_ids if t not in eos_ids]
    decoded_text = coder_tok.decode(clean_ids, skip_special_tokens=True).strip()

    return {
        "text": decoded_text,
        "prompt_tokens": len(prompt_ids),
        "gen_tokens": len(gen_token_ids),
        "ttft_ms": round(ttft_ms, 4),
        "decode_ms": round(decode_ms, 4),
        "turn_ms": round(turn_ms, 4),
    }


def load_completed_checkpoints() -> dict[str, dict[str, Any]]:
    completed: dict[str, dict[str, Any]] = {}
    if not CHECKPOINT_JSONL.is_file():
        return completed
    for line in CHECKPOINT_JSONL.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            tid = str(obj["task_id"])
            if isinstance(obj.get("arms"), dict) and all(a in obj["arms"] for a in ARM_NAMES):
                completed[tid] = obj
        except Exception:
            continue
    return completed


def build_report_markdown(
    agg: dict[str, Any],
    gpu_meta: dict[str, Any],
    wall_sec: float,
) -> str:
    v_info = agg["verdict_info"]
    ov = agg["overall"]
    sm = agg["stratum_M_3_4_workers"]
    sl = agg["stratum_L_5_8_workers"]

    lines = [
        "# Exp SWARM-01 — Multi-Agent Coordination, Prose Bureaucracy & Transactional `sqlite3` Ledgers",
        "",
        f"- **Pre-Registered Verdict**: **`{v_info['verdict']}`**",
        f"- **Rationale**: {v_info['rationale']}",
        f"- **Coder Model**: `{CODER_MODEL_ID}` (`bfloat16`, `sdpa`, `T = 0.0` greedy, `batch_size = 1` CUDA-event timed turns)",
        f"- **Hardware**: `{gpu_meta.get('gpu_name', 'CUDA GPU')}` (`{gpu_meta.get('vram_gb', 0)} GiB` VRAM), runner wall time `{wall_sec / 60.0:.2f} min`",
        "- **Benchmark**: `FudanSELab/ClassEval` (`N = 40` coupled classes: `20` Stratum M `3-4` workers + `20` Stratum L `5-8` workers; `184` target methods, `184` visible `y_ci` smoke tests vs. `824` held-out `y_eval_hidden` tests [`778` unit + `46` integration], `0%` overlap)",
        "",
        "## 1. Overall 5-Arm Scorecard (`N = 40` Classes, `184` Methods)",
        "",
        "| Arm | Visible `y_ci` Method % | Held-Out Method % | Held-Out Integration `Pass@1` | Held-Out Class `Pass@1` [95% CI] | `CI -> Hidden` Drop | Mean `T_crit` (ms) | Team Scaling Factor | Mean Gen Tok | Bureaucracy Ratio | Oracle Yield (`/1k` tok) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ARM_NAMES:
        s = ov[arm]
        ci_m = 100.0 * s["ci_method_pass_rate"]["value"]
        hi_m = 100.0 * s["heldout_method_pass_rate"]["value"]
        hi_int = 100.0 * s["heldout_integration_pass_at_1"]["mean"]
        hi_cls = 100.0 * s["heldout_class_pass_at_1"]["mean"]
        hi_lo = 100.0 * s["heldout_class_pass_at_1"]["ci95_low"]
        hi_hi = 100.0 * s["heldout_class_pass_at_1"]["ci95_high"]
        drop = 100.0 * s["ci_to_hidden_method_gen_drop"]["value"]
        tcrit = s["t_crit_ms"]["mean"]
        tsf = s["team_scaling_factor"]["value"]
        gtok = s["mean_gen_tokens"]
        bur = 100.0 * s["bureaucracy_ratio"]["value"]
        yld = s["oracle_innovation_yield_per_1k_gen_tok"]["value"]
        lines.append(
            f"| `{arm}` | `{ci_m:.2f}%` | `{hi_m:.2f}%` | `{hi_int:.2f}%` | **`{hi_cls:.2f}%`** [`{hi_lo:.1f}%, {hi_hi:.1f}%`] | `{drop:+.2f}%` | `{tcrit:.1f}` | **`{tsf:.2f}x`** | `{gtok:.1f}` | `{bur:.1f}%` | `{yld:.2f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Team-Size Scaling Breakdown: Stratum M (`3-4` Workers, `N = 20`) vs. Stratum L (`5-8` Workers, `N = 20`)",
            "",
            "| Arm | Stratum M Held-Out Class `Pass@1` | Stratum M `T_crit` (ms) | Stratum M Scaling | Stratum L Held-Out Class `Pass@1` | Stratum L `T_crit` (ms) | Stratum L Scaling |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in ARM_NAMES:
        m_s = sm[arm]
        l_s = sl[arm]
        lines.append(
            f"| `{arm}` | `{100.0 * m_s['heldout_class_pass_at_1']['mean']:.2f}%` | `{m_s['t_crit_ms']['mean']:.1f}` | `{m_s['team_scaling_factor']['value']:.2f}x` | "
            f"`{100.0 * l_s['heldout_class_pass_at_1']['mean']:.2f}%` | `{l_s['t_crit_ms']['mean']:.1f}` | **`{l_s['team_scaling_factor']['value']:.2f}x`** |"
        )

    lines.extend(
        [
            "",
            "## 3. Control-Theory Hygiene (`Metropolis`, `Reviewer False Alarms`, `Within-Loop Thrash`)",
            "",
            "| Arm | Mean LLM Calls/Class | Mean Repair Rounds | Reviewer False Alarms (`E=0` Rejected) | SQL/Metropolis Rejections | Within-Loop `y_ci` Method Thrash |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in ARM_NAMES:
        s = ov[arm]
        lines.append(
            f"| `{arm}` | `{s['mean_llm_calls_per_class']:.2f}` | `{s['mean_repair_rounds_used']:.2f}` | "
            f"`{s['reviewer_false_alarms']}/{s['reviewer_checks']}` (`{100.0 * s['reviewer_false_alarm_rate']:.1f}%`) | "
            f"`{s['sql_metropolis_rejections']}` | `{s['within_loop_thrash_num']}/{s['within_loop_thrash_den']}` (`{100.0 * s['within_loop_thrash_rate']:.2f}%`) |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t_job_start = time.monotonic()
    set_all_seeds(SEED)

    # Spawn fork-server sandbox BEFORE initializing CUDA contexts!
    sbx = SwarmSandboxClient()
    try:
        assert torch.cuda.is_available(), "CUDA GPU required for Stage B execution!"
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
        gpu_meta = {
            "gpu_name": gpu_name,
            "vram_gb": vram_gb,
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
        }
        print(f"[SWARM-01] Initialized fork-server sandbox. GPU: {gpu_name} ({vram_gb} GiB)", flush=True)

        # Load ONLY `public_tasks` during Phase 1 (heldout_oracle stays untouched until model unload!)
        raw_bundle = torch.load(DATASET_PT, weights_only=False)
        public_tasks: list[dict[str, Any]] = list(raw_bundle["public_tasks"])
        del raw_bundle

        completed_by_tid = load_completed_checkpoints()
        print(
            f"[SWARM-01] Loaded N={len(public_tasks)} public ClassEval tasks "
            f"(resuming with {len(completed_by_tid)} already checkpointed).",
            flush=True,
        )

        hf_token = os.environ.get("HF_TOKEN") or None
        if len(completed_by_tid) < len(public_tasks):
            t_dl = time.monotonic()
            print(f"[Phase 1] Downloading {CODER_MODEL_ID} weights (safetensors shards only)...", flush=True)
            local_model_dir = snapshot_download(
                repo_id=CODER_MODEL_ID,
                token=hf_token,
                allow_patterns=["model-*.safetensors", "*.json", "tokenizer*", "vocab*", "merges*"],
            )
            print(
                f"[Phase 1] Snapshot ready in {time.monotonic() - t_dl:.1f}s. Loading model in bfloat16 (sdpa)...",
                flush=True,
            )
            coder_tok = AutoTokenizer.from_pretrained(local_model_dir)
            coder_model = AutoModelForCausalLM.from_pretrained(
                local_model_dir,
                torch_dtype=torch.bfloat16,
                device_map="cuda:0",
                attn_implementation="sdpa",
            )
            coder_model.eval()
            eos_ids = collect_eos_ids(coder_tok, coder_model)

            # 8 GPU warmup turns so CUDA allocator & Triton/cuBLAS kernels stabilize before timing
            print("[Phase 1] Running 8 GPU warmup turns...", flush=True)
            for w_idx in range(8):
                _ = timed_unpadded_greedy_turn(
                    coder_model,
                    coder_tok,
                    [
                        {"role": "system", "content": "Output Python code only."},
                        {"role": "user", "content": f"def warmup_{w_idx}(x: int) -> int:"},
                    ],
                    eos_ids=eos_ids,
                    max_new_tokens=24,
                )
            print("[Phase 1] GPU warmup complete. Starting cyclic 5-arm evaluation...", flush=True)

            def llm_cb(messages: list[dict[str, str]], max_new_tokens: int) -> dict[str, Any]:
                return timed_unpadded_greedy_turn(
                    coder_model=coder_model,
                    coder_tok=coder_tok,
                    messages=messages,
                    eos_ids=eos_ids,
                    max_new_tokens=max_new_tokens,
                )

            with CHECKPOINT_JSONL.open("a", encoding="utf-8") as ckpt_f:
                for idx, p_task in enumerate(public_tasks):
                    tid = str(p_task["task_id"])
                    if tid in completed_by_tid:
                        continue

                    t_cls0 = time.monotonic()
                    rot = idx % len(ARM_NAMES)
                    cyclic_arms = ARM_NAMES[rot:] + ARM_NAMES[:rot]

                    def ci_cb(assembled_src: str, _task: dict[str, Any] = p_task) -> dict[str, Any]:
                        return sbx.run_unittest(
                            assembled_src,
                            str(_task["y_ci_code"]),
                            str(_task["class_name"]),
                            timeout_sec=2.5,
                        )

                    arm_outputs: dict[str, dict[str, Any]] = {}
                    for arm_name in cyclic_arms:
                        runner_fn = ARM_RUNNER_MAP[arm_name]
                        arm_res = runner_fn(
                            public_task=p_task,
                            llm_call_fn=llm_cb,
                            ci_eval_fn=ci_cb,
                            tokenizer=coder_tok,
                            max_repair_rounds=2,
                        )
                        # Drop bulky `all_r0_sql_prompts` except on first 6 classes to keep checkpoint compact
                        if idx >= 6 and isinstance(arm_res.get("trace_artifacts"), dict):
                            arm_res["trace_artifacts"].pop("all_r0_sql_prompts", None)
                        arm_outputs[arm_name] = arm_res

                    rec_obj = {
                        "eval_order_idx": idx,
                        "task_id": tid,
                        "class_name": p_task["class_name"],
                        "stratum": p_task["stratum"],
                        "num_methods": p_task["num_methods"],
                        "arms": arm_outputs,
                    }
                    ckpt_f.write(json.dumps(rec_obj) + "\n")
                    ckpt_f.flush()
                    os.fsync(ckpt_f.fileno())
                    completed_by_tid[tid] = rec_obj

                    dt_cls = time.monotonic() - t_cls0
                    elapsed = time.monotonic() - t_job_start
                    e3 = arm_outputs["Arm_3_SQLite_Verbatim"]["final_ci_energy"]
                    e4 = arm_outputs["Arm_4_SQLite_ZeroProse"]["final_ci_energy"]
                    t0_ms = arm_outputs["Arm_0_Solo_Seq"]["t_crit_ms"]
                    t3_ms = arm_outputs["Arm_3_SQLite_Verbatim"]["t_crit_ms"]
                    print(
                        f"[{len(completed_by_tid):02d}/{len(public_tasks):02d} | {elapsed:.0f}s] "
                        f"{tid} ({p_task['class_name']}, Stratum={p_task['stratum']}, K={p_task['num_methods']}) "
                        f"done in {dt_cls:.1f}s | CI_E(Arm3={e3:.0f}, Arm4={e4:.0f}) | "
                        f"T_crit(Arm0={t0_ms:.0f}ms vs Arm3={t3_ms:.0f}ms)",
                        flush=True,
                    )

            # Unload LLM completely BEFORE touching heldout_oracle!
            del coder_model
            del coder_tok
            gc.collect()
            torch.cuda.empty_cache()

        print("[Phase 2] Model unloaded. Running post-hoc Stage C held-out oracle evaluation...", flush=True)
        full_bundle = torch.load(DATASET_PT, weights_only=False)
        heldout_oracle: dict[str, dict[str, Any]] = dict(full_bundle["heldout_oracle"])

        per_class_rows: list[dict[str, Any]] = []
        enriched_by_tid: dict[str, dict[str, Any]] = {}

        for p_task in public_tasks:
            tid = str(p_task["task_id"])
            ckpt_rec = completed_by_tid[tid]
            ora_rec = heldout_oracle[tid]
            enriched_arms: dict[str, dict[str, Any]] = {}

            for arm_name in ARM_NAMES:
                ares = ckpt_rec["arms"][arm_name]
                hid_scores = evaluate_class_on_hidden_oracle(
                    assembled_code=str(ares["final_code"]),
                    ci_res=dict(ares["final_ci_res"]),
                    oracle_rec=ora_rec,
                    sandbox=sbx,
                )
                row = {
                    "eval_order_idx": int(p_task["eval_order_idx"]),
                    "task_id": tid,
                    "class_name": str(p_task["class_name"]),
                    "stratum": str(p_task["stratum"]),
                    "n_methods": int(p_task["num_methods"]),
                    "arm": arm_name,
                    "ci_methods_passed": hid_scores["ci_methods_passed"],
                    "ci_method_pass_rate": round(hid_scores["ci_method_pass_rate"], 6),
                    "ci_class_pass": hid_scores["ci_class_pass"],
                    "heldout_methods_passed": hid_scores["heldout_methods_passed"],
                    "heldout_method_pass_rate": round(hid_scores["heldout_method_pass_rate"], 6),
                    "heldout_integration_pass": hid_scores["heldout_integration_pass"],
                    "heldout_class_pass": hid_scores["heldout_class_pass"],
                    "full_suite_class_pass": hid_scores["full_suite_class_pass"],
                    "t_crit_ms": float(ares["t_crit_ms"]),
                    "total_compute_ms": float(ares["total_compute_ms"]),
                    "total_prefill_tokens": int(ares["total_prefill_tokens"]),
                    "total_gen_tokens": int(ares["total_gen_tokens"]),
                    "total_code_ast_tokens": int(ares["total_code_ast_tokens"]),
                    "total_non_ast_prose_tokens": int(ares["total_non_ast_prose_tokens"]),
                    "bureaucracy_ratio": float(ares["bureaucracy_ratio"]),
                    "llm_calls": int(ares["llm_calls"]),
                    "repair_rounds_used": int(ares["repair_rounds_used"]),
                    "metropolis_rejections": int(ares["metropolis_rejections"]),
                    "reviewer_false_alarms": int(ares["reviewer_false_alarms"]),
                    "reviewer_checks": int(ares["reviewer_checks"]),
                    "within_loop_method_thrash_num": int(ares["within_loop_method_thrash_num"]),
                    "within_loop_method_thrash_den": int(ares["within_loop_method_thrash_den"]),
                }
                per_class_rows.append(row)
                enriched_arms[arm_name] = {**ares, "hidden_eval": hid_scores}
            enriched_by_tid[tid] = {
                "task_id": tid,
                "class_name": p_task["class_name"],
                "stratum": p_task["stratum"],
                "num_methods": p_task["num_methods"],
                "arms": enriched_arms,
            }

        # Write per_class_metrics.csv
        csv_fields = list(per_class_rows[0].keys())
        with PER_CLASS_CSV.open("w", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=csv_fields)
            writer.writeheader()
            writer.writerows(per_class_rows)

        # Select 3 diagnostic classes for decoded_swarm_traces.json:
        # 1) A class where Arm_3_SQLite_Verbatim > Arm_4_SQLite_ZeroProse or Arm_2_Paraphrase_Exec on heldout
        # 2) A Stratum L (5-8 worker) class where Arm_1 had reviewer activity / long bureaucracy
        # 3) Another distinct class showing repair/Metropolis or Arm_4 contrast
        chosen_tids: list[str] = []
        for tid, rec in enriched_by_tid.items():
            h3 = rec["arms"]["Arm_3_SQLite_Verbatim"]["hidden_eval"]["heldout_methods_passed"]
            h4 = rec["arms"]["Arm_4_SQLite_ZeroProse"]["hidden_eval"]["heldout_methods_passed"]
            if h3 > h4 and tid not in chosen_tids:
                chosen_tids.append(tid)
                break
        for tid, rec in enriched_by_tid.items():
            if (
                rec["stratum"] == "L"
                and rec["arms"]["Arm_1_Prose_Swarm"]["reviewer_false_alarms"] >= 1
                and tid not in chosen_tids
            ):
                chosen_tids.append(tid)
                break
        for tid, rec in enriched_by_tid.items():
            h3 = rec["arms"]["Arm_3_SQLite_Verbatim"]["hidden_eval"]["heldout_methods_passed"]
            h2 = rec["arms"]["Arm_2_Paraphrase_Exec"]["hidden_eval"]["heldout_methods_passed"]
            if h3 > h2 and tid not in chosen_tids:
                chosen_tids.append(tid)
                break
        for tid in enriched_by_tid:
            if len(chosen_tids) >= 3:
                break
            if tid not in chosen_tids:
                chosen_tids.append(tid)

        decoded_traces: list[dict[str, Any]] = []
        for tid in chosen_tids[:3]:
            rec = enriched_by_tid[tid]
            arms_trace = {}
            for arm_name in ARM_NAMES:
                ar = rec["arms"][arm_name]
                ta = dict(ar.get("trace_artifacts", {}))
                ta.pop("all_r0_sql_prompts", None)
                arms_trace[arm_name] = {
                    "t_crit_ms": ar["t_crit_ms"],
                    "total_compute_ms": ar["total_compute_ms"],
                    "total_gen_tokens": ar["total_gen_tokens"],
                    "bureaucracy_ratio": ar["bureaucracy_ratio"],
                    "llm_calls": ar["llm_calls"],
                    "repair_rounds_used": ar["repair_rounds_used"],
                    "metropolis_rejections": ar["metropolis_rejections"],
                    "reviewer_false_alarms": ar["reviewer_false_alarms"],
                    "hidden_eval": ar["hidden_eval"],
                    "trace_artifacts": ta,
                    "final_code": ar["final_code"],
                }
            decoded_traces.append(
                {
                    "task_id": tid,
                    "class_name": rec["class_name"],
                    "stratum": rec["stratum"],
                    "num_methods": rec["num_methods"],
                    "arms": arms_trace,
                }
            )
        DECODED_TRACES_JSON.write_text(json.dumps(decoded_traces, indent=2) + "\n", encoding="utf-8")

        agg = aggregate_all_swarm01_results(per_class_rows, n_boot=1000, seed=SEED)
        wall_sec = round(time.monotonic() - t_job_start, 2)

        results_payload = {
            "experiment": "Exp SWARM-01",
            "seed": SEED,
            "coder_model": CODER_MODEL_ID,
            "verdict": agg["verdict_info"]["verdict"],
            "verdict_rationale": agg["verdict_info"]["rationale"],
            "verdict_gates": agg["verdict_info"]["gates"],
            "hardware": gpu_meta,
            "runner_wall_seconds": wall_sec,
            "overall_N40": agg["overall"],
            "stratum_M_3_4_workers_N20": agg["stratum_M_3_4_workers"],
            "stratum_L_5_8_workers_N20": agg["stratum_L_5_8_workers"],
            "paired_contrasts": agg["paired_contrasts"],
        }
        RESULTS_JSON.write_text(json.dumps(results_payload, indent=2) + "\n", encoding="utf-8")

        report_md = build_report_markdown(agg, gpu_meta, wall_sec)
        REPORT_MD.write_text(report_md, encoding="utf-8")

        print(
            f"[SWARM-01 COMPLETE] Verdict={results_payload['verdict']} | Wall={wall_sec / 60.0:.2f} min",
            flush=True,
        )
    finally:
        sbx.close()


if __name__ == "__main__":
    main()
