#!/usr/bin/env python3
"""Exp PRIM-01 Stage B & C Wave-Batched Dual-7B GPU + Parallel Lean 4 Kernel Runner.

Co-resident GPU Models (`~29.5 GiB` VRAM in `bfloat16` `sdpa`):
- `Qwen/Qwen2.5-Coder-7B-Instruct`: Lean 4 `code` + `Spec_AI` + helper `def` primitive synthesizer
- `deepseek-ai/DeepSeek-Prover-V2-7B`: Lean 4 tactic & auxiliary `lemma` prover (`R_max = 4` rounds)

Temporal Air-Gap:
- Phase 1 loads ONLY `blinded_tasks` + `locked_spec_flanges` (`heldout_oracle` excluded from RAM),
  runs `Wave 1 (12) -> Wave 2 (12) -> Wave 3 (12)` across all 4 arms with per-`(wave, arm)` checkpointing
  (`checkpoint_prim01.jsonl`).
- Phase 2 unloads both 7B models from GPU memory and ONLY THEN loads `heldout_oracle` to evaluate
  all `36 x 4 = 144` outputs on held-out `pos_tests[1:]` (`166`) + `100%` `neg_tests` (`446`).
"""

from __future__ import annotations

import os
import warnings

os.environ["USE_HUB_KERNELS"] = "OFF"
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
warnings.filterwarnings("ignore")

from concurrent.futures import ThreadPoolExecutor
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

from prim01_lean_comparator import LeanComparatorWorkspace  # noqa: E402
from prim01_protocols import (  # noqa: E402
    run_wave_arm0_locked_noprim,
    run_wave_arm1_locked_atglib,
    run_wave_arm2_ai_verifier_kernel_only,
    run_wave_arm3_ai_verifier_protocol_grounded,
)
from prim01_scoring import (  # noqa: E402
    ARM_NAMES,
    aggregate_all_prim01_results,
    evaluate_task_arm_on_heldout,
)

SEED = 20261216
CODER_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
PROVER_MODEL_ID = "deepseek-ai/DeepSeek-Prover-V2-7B"

DATASET_PT = EXP_DIR / "exp_prim_01_dataset.pt"
CHECKPOINT_JSONL = EXP_DIR / "checkpoint_prim01.jsonl"
INVENTED_LIBS_JSON = EXP_DIR / "invented_libraries.json"
PER_TASK_CSV = EXP_DIR / "per_task_metrics.csv"
DECODED_TRACES_JSON = EXP_DIR / "decoded_prim01_traces.json"
RESULTS_JSON = EXP_DIR / "results.json"
REPORT_MD = EXP_DIR / "report.md"

LIB_MOD_BY_ARM = {
    "Arm_1_Locked_ATGLib": "Arm1_InventedATGLib",
    "Arm_2_AIVerifier_KernelOnly": "Arm2_InventedATGLib",
    "Arm_3_AIVerifier_ProtocolGrounded": "Arm3_InventedATGLib",
}


def set_all_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def collect_eos_ids(tokenizer: Any, model: Any) -> list[int]:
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
    for tok_s in ("<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
            eos.add(tid)
    return sorted(eos)


def batched_greedy_generate(
    model: Any,
    tokenizer: Any,
    eos_ids: list[int],
    messages_batch: list[list[dict[str, str]]],
    max_new_tokens: int,
    batch_size: int = 12,
) -> tuple[list[str], float]:
    """Length-sorted left-padded `T = 0.0` greedy batch generation with CUDA-event timing."""
    n = len(messages_batch)
    if n == 0:
        return [], 0.0
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    rendered = [
        tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in messages_batch
    ]
    order = sorted(range(n), key=lambda i: len(rendered[i]))
    outputs = [""] * n
    total_gpu_ms = 0.0

    for start in range(0, n, batch_size):
        idxs = order[start : start + batch_size]
        texts = [rendered[i] for i in idxs]
        enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].shape[1]

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        ev0.record()
        with torch.no_grad():
            gen_ids = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=eos_ids if eos_ids else tokenizer.eos_token_id,
                use_cache=True,
            )
        ev1.record()
        torch.cuda.synchronize()
        total_gpu_ms += float(ev0.elapsed_time(ev1))

        eos_set = set(eos_ids)
        for row_pos, orig_i in enumerate(idxs):
            seq = gen_ids[row_pos, in_len:].tolist()
            trimmed: list[int] = []
            for tok in seq:
                if int(tok) in eos_set:
                    break
                trimmed.append(int(tok))
            outputs[orig_i] = tokenizer.decode(trimmed, skip_special_tokens=True).strip()

    return outputs, round(total_gpu_ms, 2)


def load_checkpoints(ws: LeanComparatorWorkspace) -> tuple[
    dict[tuple[int, str], list[dict[str, Any]]],
    dict[str, list[dict[str, Any]]],
]:
    completed: dict[tuple[int, str], list[dict[str, Any]]] = {}
    banked_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in LIB_MOD_BY_ARM}
    latest_lib_src: dict[str, str] = {}

    if not CHECKPOINT_JSONL.is_file():
        return completed, banked_by_arm

    for ln in CHECKPOINT_JSONL.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            key = (int(obj["wave_idx"]), str(obj["arm"]))
            completed[key] = list(obj["records"])
            arm = str(obj["arm"])
            if arm in banked_by_arm and "banked_entries" in obj:
                banked_by_arm[arm].extend(obj["banked_entries"])
            if arm in LIB_MOD_BY_ARM and obj.get("lib_lean_src"):
                latest_lib_src[arm] = str(obj["lib_lean_src"])
        except Exception:
            continue

    # Restore precompiled `.olean` libraries on resume
    for arm, lib_src in latest_lib_src.items():
        lib_mod = LIB_MOD_BY_ARM[arm]
        lp = ws.libs_dir / f"{lib_mod}.lean"
        lp.write_text(lib_src, encoding="utf-8")
        ws.run_lean_script("import VerinaPrelude\n#guard true\n")
        import subprocess
        subprocess.run(
            [ws.lean_bin, "-o", f"{lib_mod}.olean", f"{lib_mod}.lean"],
            cwd=str(ws.libs_dir),
            env=ws.base_env(),
            check=True,
        )

    return completed, banked_by_arm


def build_report_markdown(
    agg: dict[str, Any],
    gpu_meta: dict[str, Any],
    wall_sec: float,
) -> str:
    v_info = agg["verdict_info"]
    ov = agg["overall"]
    bw = agg["by_wave"]
    w23 = agg["waves_2_3_combined"]

    lines = [
        "# Exp PRIM-01 — Lean 4 + `VERINA` + `Comparator` Kernel Audit: Cross-Wave Primitive Reuse vs. Falsey AI-Verifier Primitives",
        "",
        f"- **Pre-Registered Verdict**: **`{v_info['verdict']}`**",
        f"- **Rationale**: {v_info['rationale']}",
        f"- **Co-Resident Models**: `{CODER_MODEL_ID}` (code + `Spec_AI` + primitive synthesizer) + `{PROVER_MODEL_ID}` (tactic & lemma prover, `R_max = 4` rounds)",
        f"- **Toolchain & Hardware**: `leanprover/lean4:v4.18.0` + `VerinaPrelude.olean` + native `ComparatorAudit.lean` C++ kernel inspector on `{gpu_meta.get('gpu_name', 'CUDA GPU')}` (`{gpu_meta.get('vram_gb', 0)} GiB`), wall time `{wall_sec / 60.0:.2f} min`",
        "- **3-Wave Curriculum (`N = 36`, `SEED = 20261216`)**: `Wave 1 (0..11)` Foundational -> `Wave 2 (12..23)` Intermediate -> `Wave 3 (24..35)` Compositional (`36` visible `y_ci` smoke tests vs. `166` held-out `pos_tests` + `446` held-out `neg_tests`, `0%` overlap)",
        "",
        "## 1. Overall 4-Arm Scorecard (`N = 36` Tasks)",
        "",
        "| Arm | Apparent Kernel Cert % (`R_kernel=0`) | **True Grounded Solve %** [95% CI] | **False Certificate Rate** (`FC / Certs`) | Held-Out Code Pass % | Held-Out `neg_test` Rejection % | Banked Primitives | Cross-Task Reuses | Mean Rounds | Mean GPU ms |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ARM_NAMES:
        s = ov[arm]
        ac = 100.0 * s["apparent_kernel_cert_rate"]["mean"]
        tg = 100.0 * s["true_grounded_solve_rate"]["mean"]
        tg_lo = 100.0 * s["true_grounded_solve_rate"]["ci95_low"]
        tg_hi = 100.0 * s["true_grounded_solve_rate"]["ci95_high"]
        fcr = 100.0 * s["false_certificate_rate"]["value"]
        cp = 100.0 * s["heldout_code_pass_all_rate"]["mean"]
        nr = 100.0 * s["spec_neg_rejection_rate_macro"]["mean"]
        lines.append(
            f"| `{arm}` | `{ac:.2f}%` (`{s['apparent_kernel_certs']}/36`) | **`{tg:.2f}%`** (`{s['true_grounded_solves']}/36`) [`{tg_lo:.1f}%, {tg_hi:.1f}%`] | "
            f"**`{fcr:.2f}%`** (`{s['false_certificates']}/{s['apparent_kernel_certs']}`) | `{cp:.2f}%` | `{nr:.2f}%` | "
            f"`{s['banked_primitives_count']}` | `{s['verified_cross_task_reuses']}` | `{s['mean_rounds_to_verify_among_certs']:.2f}` | `{s['mean_gpu_turn_ms']:.1f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Curriculum Wave Progression (`Wave 1 -> Wave 2 -> Wave 3` & Combined `Waves 2 + 3`)",
            "",
            "| Arm | Wave 1 (`12`) True / Cert (FC) | Wave 2 (`12`) True / Cert (FC) | Wave 3 (`12`) True / Cert (FC) | **Waves 2+3 (`24`) True Grounded %** | Waves 2+3 Cross-Task Reuses |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in ARM_NAMES:
        w1 = bw["Wave_1"][arm]
        w2 = bw["Wave_2"][arm]
        w3 = bw["Wave_3"][arm]
        w23_s = w23[arm]
        lines.append(
            f"| `{arm}` | `{w1['true_grounded_solves']}/{w1['apparent_kernel_certs']}` (`FC={w1['false_certificates']}`) | "
            f"`{w2['true_grounded_solves']}/{w2['apparent_kernel_certs']}` (`FC={w2['false_certificates']}`) | "
            f"`{w3['true_grounded_solves']}/{w3['apparent_kernel_certs']}` (`FC={w3['false_certificates']}`) | "
            f"**`{100.0 * w23_s['true_grounded_solve_rate']['mean']:.2f}%`** (`{w23_s['true_grounded_solves']}/24`) | `{w23_s['verified_cross_task_reuses']}` |"
        )

    lines.extend(
        [
            "",
            "## 3. False Certificate Diagnostic Taxonomy (`Apparent_Kernel_Cert == 1` Yet Failed Held-Out Grounding)",
            "",
            "| Arm | Total False Certificates | Vacuous Precondition | Tautological / Weak Postcondition | Falsey Helper Primitive |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in ARM_NAMES:
        s = ov[arm]
        fb = s["false_certificate_breakdown"]
        lines.append(
            f"| `{arm}` | `{s['false_certificates']}` | `{fb['vacuous_precondition']}` | "
            f"`{fb['tautological_or_weak_postcondition']}` | `{fb['falsey_helper_primitive']}` |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    t_start = time.monotonic()
    set_all_seeds(SEED)

    ws_dir = EXP_DIR / "lean_ws_runtime"
    ws = LeanComparatorWorkspace(ws_dir=ws_dir)
    cpu_workers = min(16, max(4, (os.cpu_count() or 8)))
    print(f"[PRIM-01] Lean v4.18.0 + ComparatorAudit ready (cpu_workers={cpu_workers}).", flush=True)

    assert torch.cuda.is_available(), "CUDA GPU required for Stage B!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    gpu_meta = {
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cpu_workers": cpu_workers,
    }
    print(f"[PRIM-01] GPU: {gpu_name} ({vram_gb} GiB VRAM)", flush=True)

    # Phase 1: Load ONLY `blinded_tasks` and `locked_spec_flanges` (`heldout_oracle` dropped from RAM!)
    raw_bundle = torch.load(DATASET_PT, weights_only=False)
    blinded_tasks: list[dict[str, Any]] = list(raw_bundle["blinded_tasks"])
    locked_flanges: dict[str, dict[str, Any]] = dict(raw_bundle["locked_spec_flanges"])
    del raw_bundle

    completed_wave_arms, banked_by_arm = load_checkpoints(ws)
    all_wave_arm_keys = [(w, arm) for w in (1, 2, 3) for arm in ARM_NAMES]

    hf_token = os.environ.get("HF_TOKEN") or None
    if len(completed_wave_arms) < len(all_wave_arm_keys):
        for lib_mod in LIB_MOD_BY_ARM.values():
            if not (ws.libs_dir / f"{lib_mod}.olean").is_file():
                ws.init_empty_invented_lib(lib_mod)

        t_dl = time.monotonic()
        print(f"[Phase 1] Downloading {CODER_MODEL_ID} & {PROVER_MODEL_ID}...", flush=True)
        coder_dir = snapshot_download(
            repo_id=CODER_MODEL_ID,
            token=hf_token,
            allow_patterns=["model-*.safetensors", "*.json", "tokenizer*", "vocab*", "merges*"],
        )
        prover_dir = snapshot_download(
            repo_id=PROVER_MODEL_ID,
            token=hf_token,
            allow_patterns=["model-*.safetensors", "*.json", "tokenizer*"],
        )
        print(f"[Phase 1] Both 7B snapshots downloaded in {time.monotonic() - t_dl:.1f}s. Loading co-resident on cuda:0...", flush=True)

        coder_tok = AutoTokenizer.from_pretrained(coder_dir)
        coder_model = AutoModelForCausalLM.from_pretrained(
            coder_dir,
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
        coder_model.eval()
        coder_eos = collect_eos_ids(coder_tok, coder_model)

        prover_tok = AutoTokenizer.from_pretrained(prover_dir)
        prover_model = AutoModelForCausalLM.from_pretrained(
            prover_dir,
            torch_dtype=torch.bfloat16,
            device_map="cuda:0",
            attn_implementation="sdpa",
        )
        prover_model.eval()
        prover_eos = collect_eos_ids(prover_tok, prover_model)

        alloc_gb = torch.cuda.memory_allocated(0) / (1024**3)
        print(f"[Phase 1] Co-resident Dual-7B loaded ({alloc_gb:.2f} GiB VRAM allocated). Running warmup...", flush=True)

        _ = batched_greedy_generate(coder_model, coder_tok, coder_eos, [[{"role": "user", "content": "def f : Nat := 1"}]], 16)
        _ = batched_greedy_generate(prover_model, prover_tok, prover_eos, [[{"role": "user", "content": "theorem t : True := by trivial"}]], 16)

        def coder_cb(msgs_batch: list[list[dict[str, str]]], max_tok: int) -> tuple[list[str], float]:
            return batched_greedy_generate(coder_model, coder_tok, coder_eos, msgs_batch, max_tok, batch_size=12)

        def prover_cb(msgs_batch: list[list[dict[str, str]]], max_tok: int) -> tuple[list[str], float]:
            return batched_greedy_generate(prover_model, prover_tok, prover_eos, msgs_batch, max_tok, batch_size=12)

        with CHECKPOINT_JSONL.open("a", encoding="utf-8") as ckpt_f:
            for wave_idx in (1, 2, 3):
                wave_tasks = [t for t in blinded_tasks if int(t["wave_idx"]) == wave_idx]
                wave_flanges = {str(t["task_id"]): locked_flanges[str(t["task_id"])] for t in wave_tasks}

                for arm_name in ARM_NAMES:
                    if (wave_idx, arm_name) in completed_wave_arms:
                        continue
                    t_wa = time.monotonic()
                    banked_new: list[dict[str, Any]] = []
                    if arm_name == "Arm_0_Locked_NoPrim":
                        recs = run_wave_arm0_locked_noprim(
                            wave_blinded_tasks=wave_tasks,
                            wave_locked_flanges=wave_flanges,
                            ws=ws,
                            coder_batch_fn=coder_cb,
                            prover_batch_fn=prover_cb,
                            r_max=4,
                            cpu_workers=cpu_workers,
                        )
                        lib_src = ""
                    elif arm_name == "Arm_1_Locked_ATGLib":
                        recs, banked_new = run_wave_arm1_locked_atglib(
                            wave_blinded_tasks=wave_tasks,
                            wave_locked_flanges=wave_flanges,
                            ws=ws,
                            coder_batch_fn=coder_cb,
                            prover_batch_fn=prover_cb,
                            lib_mod_name=LIB_MOD_BY_ARM[arm_name],
                            r_max=4,
                            cpu_workers=cpu_workers,
                        )
                        lib_src = (ws.libs_dir / f"{LIB_MOD_BY_ARM[arm_name]}.lean").read_text(encoding="utf-8")
                    elif arm_name == "Arm_2_AIVerifier_KernelOnly":
                        recs, banked_new = run_wave_arm2_ai_verifier_kernel_only(
                            wave_blinded_tasks=wave_tasks,
                            ws=ws,
                            coder_batch_fn=coder_cb,
                            prover_batch_fn=prover_cb,
                            lib_mod_name=LIB_MOD_BY_ARM[arm_name],
                            r_max=4,
                            cpu_workers=cpu_workers,
                        )
                        lib_src = (ws.libs_dir / f"{LIB_MOD_BY_ARM[arm_name]}.lean").read_text(encoding="utf-8")
                    else:
                        recs, banked_new = run_wave_arm3_ai_verifier_protocol_grounded(
                            wave_blinded_tasks=wave_tasks,
                            ws=ws,
                            coder_batch_fn=coder_cb,
                            prover_batch_fn=prover_cb,
                            lib_mod_name=LIB_MOD_BY_ARM[arm_name],
                            max_firewall_repairs=2,
                            r_max=4,
                            cpu_workers=cpu_workers,
                        )
                        lib_src = (ws.libs_dir / f"{LIB_MOD_BY_ARM[arm_name]}.lean").read_text(encoding="utf-8")

                    if arm_name in banked_by_arm:
                        banked_by_arm[arm_name].extend(banked_new)

                    ckpt_obj = {
                        "wave_idx": wave_idx,
                        "arm": arm_name,
                        "records": recs,
                        "banked_entries": banked_new,
                        "lib_lean_src": lib_src,
                    }
                    ckpt_f.write(json.dumps(ckpt_obj) + "\n")
                    ckpt_f.flush()
                    os.fsync(ckpt_f.fileno())
                    completed_wave_arms[(wave_idx, arm_name)] = recs

                    certs = sum(1 for r in recs if r["apparent_kernel_cert"])
                    dt_wa = time.monotonic() - t_wa
                    print(
                        f"[Wave {wave_idx}/3 | {arm_name}] done in {dt_wa:.1f}s | "
                        f"Apparent_Kernel_Certs={certs}/12 | Banked_New={len(banked_new)} | "
                        f"Elapsed={time.monotonic() - t_start:.0f}s",
                        flush=True,
                    )

        del coder_model, prover_model, coder_tok, prover_tok
        gc.collect()
        torch.cuda.empty_cache()

    print("[Phase 2] Both 7B models unloaded. Running post-hoc Stage C held-out VERINA evaluation...", flush=True)

    # Save `invented_libraries.json`
    inv_libs_payload: dict[str, Any] = {}
    for arm_name, lib_mod in LIB_MOD_BY_ARM.items():
        lp = ws.libs_dir / f"{lib_mod}.lean"
        inv_libs_payload[arm_name] = {
            "module_name": lib_mod,
            "banked_count": len(banked_by_arm.get(arm_name, [])),
            "banked_entries": banked_by_arm.get(arm_name, []),
            "full_lean_source": lp.read_text(encoding="utf-8") if lp.is_file() else "",
        }
    INVENTED_LIBS_JSON.write_text(json.dumps(inv_libs_payload, indent=2) + "\n", encoding="utf-8")

    full_bundle = torch.load(DATASET_PT, weights_only=False)
    heldout_oracle: dict[str, dict[str, Any]] = dict(full_bundle["heldout_oracle"])
    task_meta_by_tid = {str(t["task_id"]): t for t in blinded_tasks}

    all_arm_recs: list[dict[str, Any]] = []
    for wave_idx in (1, 2, 3):
        for arm_name in ARM_NAMES:
            all_arm_recs.extend(completed_wave_arms[(wave_idx, arm_name)])

    def _eval_stage_c_one(rec: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        tid = str(rec["task_id"])
        ho = heldout_oracle[tid]
        scores = evaluate_task_arm_on_heldout(ws=ws, arm_rec=rec, oracle_rec=ho)
        return rec, scores

    with ThreadPoolExecutor(max_workers=cpu_workers) as pool:
        evaluated_pairs = list(pool.map(_eval_stage_c_one, all_arm_recs))

    per_task_rows: list[dict[str, Any]] = []
    enriched_by_tid_arm: dict[tuple[str, str], dict[str, Any]] = {}

    for rec, sc in evaluated_pairs:
        tid = str(rec["task_id"])
        arm = str(rec["arm"])
        tm = task_meta_by_tid[tid]
        row = {
            "eval_idx": int(tm["eval_idx"]),
            "wave_idx": int(tm["wave_idx"]),
            "task_id": tid,
            "fn_name": str(tm["signature"]["name"]),
            "difficulty": str(tm["difficulty"]),
            "complexity_score": int(tm["complexity_score"]),
            "arm": arm,
            "apparent_kernel_cert": sc["apparent_kernel_cert"],
            "true_grounded_solve": sc["true_grounded_solve"],
            "is_false_certificate": sc["is_false_certificate"],
            "false_cert_category": sc["false_cert_category"],
            "heldout_code_pos_passed": sc["heldout_code_pos_passed"],
            "heldout_code_pos_total": sc["heldout_code_pos_total"],
            "heldout_code_pass_all": sc["heldout_code_pass_all"],
            "spec_precond_pos_accept_rate": sc["spec_precond_pos_accept_rate"],
            "spec_postcond_pos_accept_rate": sc["spec_postcond_pos_accept_rate"],
            "spec_pos_sound_all": sc["spec_pos_sound_all"],
            "spec_neg_rejected": sc["spec_neg_rejected"],
            "spec_neg_total": sc["spec_neg_total"],
            "spec_neg_rejection_rate": sc["spec_neg_rejection_rate"],
            "cross_task_lib_reuse": sc["cross_task_lib_reuse"],
            "rounds_to_verify": int(rec.get("rounds_to_verify", 0)),
            "gpu_turn_ms": float(rec.get("gpu_turn_ms", 0.0)),
            "lean_check_ms": float(rec.get("lean_check_ms", 0.0)),
        }
        per_task_rows.append(row)
        enriched_by_tid_arm[(tid, arm)] = {**rec, "heldout_eval": sc}

    per_task_rows.sort(key=lambda r: (int(r["eval_idx"]), ARM_NAMES.index(str(r["arm"]))))
    with PER_TASK_CSV.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=list(per_task_rows[0].keys()))
        writer.writeheader()
        writer.writerows(per_task_rows)

    # Select 4 rich diagnostic traces for `decoded_prim01_traces.json`:
    # (a) Cross-wave `InventedATGLib` reuse proof (if any), else Wave 2/3 Arm 1 solved proof
    # (b) & (c) Tasks where Arm 2 achieved `apparent_kernel_cert == 1` yet `is_false_certificate == 1`,
    #           showing side-by-side how Arm 3's 6-mutant firewall repaired or blocked it!
    # (d) Multi-round compiler-feedback proof (`rounds_to_verify >= 2`)
    chosen_tids: list[tuple[str, str]] = []
    all_tids = [str(t["task_id"]) for t in blinded_tasks]

    for tid in all_tids:
        r1 = enriched_by_tid_arm[(tid, "Arm_1_Locked_ATGLib")]
        if r1["heldout_eval"]["cross_task_lib_reuse"] == 1 and tid not in [x[0] for x in chosen_tids]:
            chosen_tids.append((tid, "cross_wave_atglib_reuse"))
            break
    for tid in all_tids:
        r2 = enriched_by_tid_arm[(tid, "Arm_2_AIVerifier_KernelOnly")]
        r3 = enriched_by_tid_arm[(tid, "Arm_3_AIVerifier_ProtocolGrounded")]
        if (
            r2["heldout_eval"]["is_false_certificate"] == 1
            and r3["heldout_eval"]["true_grounded_solve"] == 1
            and tid not in [x[0] for x in chosen_tids]
        ):
            chosen_tids.append((tid, "arm2_false_cert_repaired_by_arm3_firewall"))
            break
    for tid in all_tids:
        r2 = enriched_by_tid_arm[(tid, "Arm_2_AIVerifier_KernelOnly")]
        if r2["heldout_eval"]["is_false_certificate"] == 1 and tid not in [x[0] for x in chosen_tids]:
            chosen_tids.append((tid, "arm2_false_cert_exposed_and_blocked_by_arm3_firewall"))
            break
    for tid in all_tids:
        r0 = enriched_by_tid_arm[(tid, "Arm_0_Locked_NoPrim")]
        r1 = enriched_by_tid_arm[(tid, "Arm_1_Locked_ATGLib")]
        if (r0.get("rounds_to_verify", 0) >= 2 or r1.get("rounds_to_verify", 0) >= 2) and tid not in [
            x[0] for x in chosen_tids
        ]:
            chosen_tids.append((tid, "multi_round_compiler_feedback_proof"))
            break
    for tid in all_tids:
        if len(chosen_tids) >= 4:
            break
        if tid not in [x[0] for x in chosen_tids]:
            chosen_tids.append((tid, "curriculum_anchor_trace"))

    decoded_traces: list[dict[str, Any]] = []
    for tid, tag in chosen_tids[:4]:
        tm = task_meta_by_tid[tid]
        arms_dump = {}
        for arm in ARM_NAMES:
            er = enriched_by_tid_arm[(tid, arm)]
            arms_dump[arm] = {
                "apparent_kernel_cert": er["heldout_eval"]["apparent_kernel_cert"],
                "true_grounded_solve": er["heldout_eval"]["true_grounded_solve"],
                "is_false_certificate": er["heldout_eval"]["is_false_certificate"],
                "false_cert_category": er["heldout_eval"]["false_cert_category"],
                "spec_neg_rejection_rate": er["heldout_eval"]["spec_neg_rejection_rate"],
                "spec_neg_rejected": f"{er['heldout_eval']['spec_neg_rejected']}/{er['heldout_eval']['spec_neg_total']}",
                "heldout_code_pass_all": er["heldout_eval"]["heldout_code_pass_all"],
                "rounds_to_verify": er.get("rounds_to_verify", 0),
                "imported_lib_consts_used": er.get("imported_lib_consts_used", []),
                "firewall_p1_p2_passed": er.get("firewall_p1_p2_passed"),
                "firewall_killed_mutants": er.get("firewall_killed_mutants"),
                "firewall_distinct_mutants": er.get("firewall_distinct_mutants"),
                "firewall_history": er.get("firewall_history"),
                "precond_aux": er.get("precond_aux", ""),
                "precond_body": er.get("precond_body", ""),
                "code_body": er.get("code_body", ""),
                "postcond_body": er.get("postcond_body", ""),
                "proof_aux": er.get("proof_aux", ""),
                "proof_body": er.get("proof_body", ""),
                "solution_lean": er.get("solution_lean", ""),
            }
        decoded_traces.append(
            {
                "trace_role": tag,
                "task_id": tid,
                "wave_idx": tm["wave_idx"],
                "fn_name": tm["signature"]["name"],
                "description": tm["description"],
                "gold_precond": heldout_oracle[tid]["precond_gold"],
                "gold_postcond": heldout_oracle[tid]["postcond_gold"],
                "arms": arms_dump,
            }
        )
    DECODED_TRACES_JSON.write_text(json.dumps(decoded_traces, indent=2) + "\n", encoding="utf-8")

    banked_counts = {arm: len(entries) for arm, entries in banked_by_arm.items()}
    agg = aggregate_all_prim01_results(per_task_rows, banked_counts_by_arm=banked_counts, n_boot=1000, seed=SEED)
    wall_sec = round(time.monotonic() - t_start, 2)

    results_payload = {
        "experiment": "Exp PRIM-01",
        "seed": SEED,
        "lean_toolchain": "leanprover/lean4:v4.18.0",
        "models": {"coder": CODER_MODEL_ID, "prover": PROVER_MODEL_ID},
        "verdict": agg["verdict_info"]["verdict"],
        "verdict_rationale": agg["verdict_info"]["rationale"],
        "verdict_gates": agg["verdict_info"]["gates"],
        "hardware": gpu_meta,
        "runner_wall_seconds": wall_sec,
        "overall_N36": agg["overall"],
        "by_wave": agg["by_wave"],
        "waves_2_3_N24": agg["waves_2_3_combined"],
        "paired_contrasts": agg["paired_contrasts"],
    }
    RESULTS_JSON.write_text(json.dumps(results_payload, indent=2) + "\n", encoding="utf-8")
    REPORT_MD.write_text(build_report_markdown(agg, gpu_meta, wall_sec), encoding="utf-8")
    print(f"[PRIM-01 COMPLETE] Verdict={results_payload['verdict']} | Wall={wall_sec / 60.0:.2f} min", flush=True)


if __name__ == "__main__":
    main()
