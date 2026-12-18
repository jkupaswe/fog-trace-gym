#!/usr/bin/env python3
"""Exp SKYDIVE-01 Stage B Single-GPU Co-Resident Runner (`Qwen2.5-VL-7B` + `Qwen2.5-Coder-7B`).

Executes all 5 competing arms (`Arm_0` .. `Arm_4`) cyclically interleaved across `N = 32` (`4 x 8`)
live workspaces (`32 x 5 = 160` episodes, `batch_size = 1`, `T = 0.0`, `max_repair_rounds = 3`) with:
- Exact `past_key_values` `bfloat16` KV-cache byte measurement (`Peak_KV_Cache_MiB`, `Cumulative_KV_MiB_Turns`)
  and prefill token decomposition (`VLM_Visual_Tokens`, `VLM_Text_Tokens`, `Coder_Prefill_Tokens`).
- Per-episode `os.fsync` checkpointing (`checkpoint_skydive01.jsonl`) for zero-loss resume.
- Air-gapped post-episode `evaluate_y_eval_hidden` Playwright + HTTP + subprocess oracle evaluation.
- Outputs: `per_task_metrics.csv`, `decoded_skydive_traces.json`, `results.json`, and `report.md`.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

from PIL import Image
from playwright.sync_api import sync_playwright
from qwen_vl_utils import process_vision_info
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    Qwen2_5_VLForConditionalGeneration,
)

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from skydive01_benchmark import SEED, evaluate_y_eval_hidden, get_blinded_tasks, materialize_workspace
from skydive01_delta_sensor import KVCacheTelemetryRecorder, LiveEpisodeSandbox
from skydive01_protocols import ARM_NAMES, run_episode_arm
from skydive01_scoring import score_skydive01_experiment

CODER_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
VLM_MODEL_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
VLM_MIN_PIXELS = 256 * 28 * 28
VLM_MAX_PIXELS = 512 * 28 * 28
MAX_REPAIR_ROUNDS = 3

CSV_COLUMNS = (
    "eval_idx",
    "task_id",
    "stratum",
    "major_stratum",
    "arm",
    "heldout_pass",
    "heldout_reason",
    "vlm_visual_tokens",
    "vlm_text_tokens",
    "coder_prefill_tokens",
    "cumulative_kv_prefill_tokens",
    "vlm_gen_tokens",
    "coder_gen_tokens",
    "total_gen_tokens",
    "peak_kv_cache_mib",
    "cumulative_kv_mib_turns",
    "vlm_calls",
    "coder_calls",
    "sensor_wakeups",
    "ui_world_alert_count",
    "time_to_hang_interrupt_ms",
    "gpu_ms",
    "env_wall_ms",
    "t_crit_ms",
    "repair_rounds_used",
)


def _collect_eos_ids(tokenizer: Any, model: Any) -> list[int]:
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
    for tok_s in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tokenizer, "unk_token_id", -1):
            eos.add(tid)
    return sorted(eos)


class CoResidentModels:
    """Co-resident `Qwen2.5-Coder-7B-Instruct` + `Qwen2.5-VL-7B-Instruct` (`bfloat16`, `sdpa`, `cuda:0`)."""

    def __init__(self) -> None:
        assert torch.cuda.is_available(), "CUDA GPU required for Stage B runner"
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

        t0 = time.monotonic()
        print(f"[GPU] Loading Coder `{CODER_MODEL_ID}` in bfloat16 (sdpa) on cuda:0...", flush=True)
        self.coder_tok = AutoTokenizer.from_pretrained(CODER_MODEL_ID)
        self.coder_model = AutoModelForCausalLM.from_pretrained(
            CODER_MODEL_ID,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="cuda:0",
        ).eval()
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(self.coder_model.generation_config, attr):
                setattr(self.coder_model.generation_config, attr, None)
        self.coder_eos_ids = _collect_eos_ids(self.coder_tok, self.coder_model)

        print(f"[GPU] Loading VLM `{VLM_MODEL_ID}` in bfloat16 (sdpa) on cuda:0...", flush=True)
        self.vlm_proc = AutoProcessor.from_pretrained(
            VLM_MODEL_ID,
            min_pixels=VLM_MIN_PIXELS,
            max_pixels=VLM_MAX_PIXELS,
        )
        self.vlm_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            VLM_MODEL_ID,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            device_map="cuda:0",
        ).eval()
        for attr in ("temperature", "top_p", "top_k"):
            if hasattr(self.vlm_model.generation_config, attr):
                setattr(self.vlm_model.generation_config, attr, None)
        self.vlm_eos_ids = _collect_eos_ids(self.vlm_proc.tokenizer, self.vlm_model)

        self.image_token_id = int(getattr(self.vlm_model.config, "image_token_id", 151655))
        self.load_wall_sec = round(time.monotonic() - t0, 2)
        self.vram_after_load_gib = round(torch.cuda.memory_allocated(0) / float(1024**3), 3)
        print(
            f"[GPU] Co-resident models ready in {self.load_wall_sec}s "
            f"(allocated VRAM = {self.vram_after_load_gib} GiB).",
            flush=True,
        )

    @torch.inference_mode()
    def call_coder(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        telemetry: KVCacheTelemetryRecorder,
    ) -> str:
        prompt_text = self.coder_tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.coder_tok(prompt_text, return_tensors="pt").to("cuda:0")
        prefill_len = int(inputs["input_ids"].shape[1])

        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        ev_start.record()
        out = self.coder_model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            use_cache=True,
            return_dict_in_generate=True,
            eos_token_id=self.coder_eos_ids,
            pad_token_id=self.coder_tok.eos_token_id,
        )
        ev_end.record()
        torch.cuda.synchronize()
        gpu_ms = float(ev_start.elapsed_time(ev_end))

        gen_ids = out.sequences[0][prefill_len:]
        gen_len = int(gen_ids.shape[0])
        telemetry.record_coder_call(
            prefill_tokens=prefill_len,
            gen_tokens=gen_len,
            past_key_values=out.past_key_values,
            gpu_elapsed_ms=gpu_ms,
        )
        decoded = self.coder_tok.decode(gen_ids, skip_special_tokens=True)
        del out, inputs, gen_ids
        return decoded

    @torch.inference_mode()
    def call_vlm(
        self,
        images: list[Image.Image],
        prompt: str,
        max_new_tokens: int,
        telemetry: KVCacheTelemetryRecorder,
    ) -> str:
        content: list[dict[str, Any]] = [
            {
                "type": "image",
                "image": im,
                "min_pixels": VLM_MIN_PIXELS,
                "max_pixels": VLM_MAX_PIXELS,
            }
            for im in images
        ]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]

        chat_text = self.vlm_proc.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.vlm_proc(
            text=[chat_text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to("cuda:0")

        input_ids = inputs["input_ids"]
        total_prefill = int(input_ids.shape[1])
        visual_tokens = int((input_ids == self.image_token_id).sum().item())
        text_tokens = max(0, total_prefill - visual_tokens)

        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        ev_start.record()
        out = self.vlm_model.generate(
            **inputs,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            use_cache=True,
            return_dict_in_generate=True,
            eos_token_id=self.vlm_eos_ids,
        )
        ev_end.record()
        torch.cuda.synchronize()
        gpu_ms = float(ev_start.elapsed_time(ev_end))

        gen_ids = out.sequences[0][total_prefill:]
        gen_len = int(gen_ids.shape[0])
        telemetry.record_vlm_call(
            visual_tokens=visual_tokens,
            text_tokens=text_tokens,
            gen_tokens=gen_len,
            past_key_values=out.past_key_values,
            gpu_elapsed_ms=gpu_ms,
        )
        decoded = self.vlm_proc.tokenizer.decode(gen_ids, skip_special_tokens=True)
        del out, inputs, gen_ids
        return decoded


def load_checkpoint(ckpt_path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    done: dict[tuple[str, str], dict[str, Any]] = {}
    if not ckpt_path.is_file():
        return done
    for line in ckpt_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            rec = json.loads(s)
            done[(rec["row"]["task_id"], rec["row"]["arm"])] = rec
        except Exception:
            continue
    return done


def select_representative_traces(
    all_records: dict[tuple[str, str], dict[str, Any]],
    tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Select 4 verbatim cross-arm traces (`Stratum A`, `B1`, `B2`, `B3`) contrasting VLM vs ZeroVLM delta."""

    def _pick_task(stratum_name: str, prefer_arm4_win: bool) -> str:
        cands = [t["task_id"] for t in tasks if t["stratum"] == stratum_name]
        if prefer_arm4_win:
            for tid in cands:
                p4 = all_records[(tid, "Arm_4_ZeroVLM_Delta_SQLite")]["row"]["heldout_pass"]
                p0 = all_records[(tid, "Arm_0_CLI_Coder_OOB")]["row"]["heldout_pass"]
                if p4 == 1 and p0 == 0:
                    return tid
        for tid in cands:
            if all_records[(tid, "Arm_4_ZeroVLM_Delta_SQLite")]["row"]["heldout_pass"] == 1:
                return tid
        return cands[0]

    chosen = {
        "trace_1_stratum_a_kv_silence": _pick_task("A_Backend", prefer_arm4_win=False),
        "trace_2_stratum_b1_css_click_occlusion": _pick_task("B1_UI_HitTest", prefer_arm4_win=True),
        "trace_3_stratum_b2_multipane_daemon_cors": _pick_task("B2_MultiPane_CORS", prefer_arm4_win=True),
        "trace_4_stratum_b3_temporal_pty_stall_interrupt": _pick_task("B3_Temporal_Stall", prefer_arm4_win=True),
    }

    task_map = {t["task_id"]: t for t in tasks}
    bundle: dict[str, Any] = {}
    for label, tid in chosen.items():
        tspec = task_map[tid]
        arms_detail = {}
        for arm in ARM_NAMES:
            rec = all_records[(tid, arm)]
            arms_detail[arm] = {
                "metrics": rec["row"],
                "round_traces": rec["round_traces"],
            }
        bundle[label] = {
            "task_id": tid,
            "stratum": tspec["stratum"],
            "title": tspec["title"],
            "user_goal_prompt": tspec["user_goal_prompt"],
            "arms": arms_detail,
        }
    return bundle


def render_report_md(
    results: dict[str, Any],
    traces: dict[str, Any],
) -> str:
    scored = results["scoring"]
    arms_s = scored["arm_summaries"]
    eff = scored["efficiency_ratios"]
    pc = scored["paired_contrasts"]

    lines = [
        "# Exp SKYDIVE-01 — Live-Observability & KV-Cache Falsification Report",
        "",
        f"- **Pre-Registered Verdict**: **`{scored['verdict']}`**",
        f"- **Timestamp (UTC)**: `{results['completed_at_utc']}`",
        f"- **Hardware**: `{results['gpu_info']['gpu_name']}` (`{results['gpu_info']['total_vram_gib']} GiB`, co-resident allocated `{results['gpu_info']['vram_after_load_gib']} GiB`)",
        f"- **Models**: Coder `{CODER_MODEL_ID}` + VLM `{VLM_MODEL_ID}` (`bfloat16`, `sdpa`, `T = 0.0`, `max_repair_rounds = 3`)",
        f"- **Benchmark**: `N = 32` (`8` Stratum A Backend Controls + `24` Stratum B World-Coupled Live Bugs across `B1` UI Hit-Test, `B2` Multi-Pane/CORS, `B3` Temporal PTY Stalls; `160` total live episodes)",
        f"- **Wall Runtime**: `{results['total_wall_sec']} s` (`{round(results['total_wall_sec'] / 60.0, 2)} min`)",
        "",
        "## 1. Overall & Stratum Solve-Rate Scorecard (`HeldOut_Pass@1 %` [95% Bootstrap CI])",
        "",
        "| Arm | Overall (`N=32`) | Stratum A (`8` Controls) | Stratum B (`24` World) | `B1` UI (`8`) | `B2` Multi-Pane (`8`) | `B3` Stall (`8`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARM_NAMES:
        ov = arms_s[arm]["overall"]
        sa = arms_s[arm]["stratum_a"]
        sb = arms_s[arm]["stratum_b"]
        b1 = arms_s[arm]["sub_strata"]["B1_UI_HitTest"]
        b2 = arms_s[arm]["sub_strata"]["B2_MultiPane_CORS"]
        b3 = arms_s[arm]["sub_strata"]["B3_Temporal_Stall"]
        lines.append(
            f"| `{arm}` | **{ov['heldout_pass_at_1_pct']:.2f}%** (`{ov['solved_count']}/32`) `[{ov['heldout_pass_ci95'][0]:.1f}, {ov['heldout_pass_ci95'][1]:.1f}]` "
            f"| {sa['heldout_pass_at_1_pct']:.2f}% (`{sa['solved_count']}/8`) "
            f"| **{sb['heldout_pass_at_1_pct']:.2f}%** (`{sb['solved_count']}/24`) `[{sb['heldout_pass_ci95'][0]:.1f}, {sb['heldout_pass_ci95'][1]:.1f}]` "
            f"| {b1['heldout_pass_at_1_pct']:.2f}% (`{b1['solved_count']}/8`) "
            f"| {b2['heldout_pass_at_1_pct']:.2f}% (`{b2['solved_count']}/8`) "
            f"| {b3['heldout_pass_at_1_pct']:.2f}% (`{b3['solved_count']}/8`) |"
        )

    lines.extend(
        [
            "",
            "## 2. KV-Cache Footprint, Token Tax & Critical-Path Latency (`N = 32` Mean/Episode)",
            "",
            "| Arm | Cum. KV Prefill Tok (`VLM Vis` + `VLM Txt` + `Coder`) | KV Cut vs `Arm 2` | Mean Peak KV (`MiB`) | Cum. KV (`MiB-Turns`) | `KV_Efficiency_Yield` (`/10k tok`) | Mean `T_crit_ms` | `B3` Hang Interrupt (`ms`) | Stratum A UI False Alarm |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for arm in ARM_NAMES:
        ov = arms_s[arm]["overall"]
        b3 = arms_s[arm]["sub_strata"]["B3_Temporal_Stall"]
        er = eff[arm]
        lines.append(
            f"| `{arm}` | **{ov['mean_cumulative_kv_prefill_tokens']:.1f}** (`{ov['mean_vlm_visual_tokens']:.1f}` + `{ov['mean_vlm_text_tokens']:.1f}` + `{ov['mean_coder_prefill_tokens']:.1f}`) "
            f"| `{er['kv_prefill_reduction_vs_arm2_overall_pct']:+.2f}%` "
            f"| `{ov['mean_peak_kv_cache_mib']:.2f}` "
            f"| `{ov['mean_cumulative_kv_mib_turns']:.2f}` "
            f"| **{ov['kv_efficiency_yield_per_10k_tok']:.4f}** "
            f"| `{ov['mean_t_crit_ms']:.1f}` "
            f"| `{b3['mean_time_to_hang_interrupt_ms']:.1f}` (`{er['b3_hang_interrupt_speedup_vs_arm0_x']:.2f}x`) "
            f"| `{ov['sensor_false_alarm_rate_stratum_a_pct']:.1f}%` |"
        )

    lines.extend(
        [
            "",
            "## 3. Paired 1,000-Bootstrap Contrasts (`HeldOut_Pass@1` Delta % [95% CI])",
            "",
            "| Contrast | Overall (`N=32`) | Stratum A (`N=8`) | Stratum B (`N=24`) |",
            "|---|---:|---:|---:|",
        ]
    )
    for key in (
        "Arm_4_vs_Arm_0",
        "Arm_3_vs_Arm_0",
        "Arm_2_vs_Arm_0",
        "Arm_1_vs_Arm_0",
        "Arm_4_vs_Arm_2",
        "Arm_4_vs_Arm_3",
        "Arm_3_vs_Arm_4",
    ):
        co = pc["overall"][key]
        ca = pc["stratum_a"][key]
        cb = pc["stratum_b"][key]
        lines.append(
            f"| `{key}` | `{co['diff']:+.2f}%` `[{co['ci95_lo']:+.2f}, {co['ci95_hi']:+.2f}]` "
            f"| `{ca['diff']:+.2f}%` `[{ca['ci95_lo']:+.2f}, {ca['ci95_hi']:+.2f}]` "
            f"| **{cb['diff']:+.2f}%** `[{cb['ci95_lo']:+.2f}, {cb['ci95_hi']:+.2f}]` |"
        )

    lines.extend(
        [
            "",
            "## 4. Verdict Gate Evaluation",
            "",
            "```json",
            json.dumps({"verdict": scored["verdict"], "gates": scored["verdict_gates"]}, indent=2),
            "```",
            "",
            "## 5. Selected Verbatim Trace Index (`decoded_skydive_traces.json`)",
            "",
        ]
    )
    for k, v in traces.items():
        lines.append(f"- **`{k}`**: `{v['task_id']}` (*{v['title']}*, `{v['stratum']}`)")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=EXP_DIR / "checkpoint_skydive01.jsonl",
    )
    args = parser.parse_args()

    t0_all = time.monotonic()
    manifest_path = EXP_DIR / "manifest.json"
    assert manifest_path.is_file(), "manifest.json missing — Stage A must pass first!"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest.get("stage_a_gates", {}).get("all_passed") is True, "Stage A gates did not pass!"

    models = CoResidentModels()
    tasks = get_blinded_tasks()
    assert len(tasks) == 32

    done_records = load_checkpoint(args.checkpoint)
    print(f"[Runner] Loaded {len(done_records)} / {len(tasks) * len(ARM_NAMES)} completed episodes from checkpoint.", flush=True)

    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    ckpt_fp = open(args.checkpoint, "a", encoding="utf-8")

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            try:
                sandbox = LiveEpisodeSandbox(browser=browser)

                for t_spec in tasks:
                    tid = t_spec["task_id"]
                    for arm in ARM_NAMES:
                        if (tid, arm) in done_records:
                            continue

                        ep_t0 = time.monotonic()
                        with tempfile.TemporaryDirectory(prefix=f"skydive01_{tid}_{arm[:5]}_") as w_tmp:
                            w_dir = Path(w_tmp) / "ws"
                            materialize_workspace(t_spec, w_dir)

                            ep_out = run_episode_arm(
                                arm_name=arm,
                                task_spec=t_spec,
                                workspace_dir=w_dir,
                                sandbox=sandbox,
                                coder_fn=models.call_coder,
                                vlm_fn=models.call_vlm,
                                max_repair_rounds=MAX_REPAIR_ROUNDS,
                            )

                            # Strictly post-episode air-gapped evaluation on held-out integration oracle
                            eval_res = evaluate_y_eval_hidden(tid, w_dir, browser)

                        tel = ep_out["telemetry"]
                        row: dict[str, Any] = {
                            "eval_idx": int(t_spec["eval_idx"]),
                            "task_id": tid,
                            "stratum": t_spec["stratum"],
                            "major_stratum": t_spec["major_stratum"],
                            "arm": arm,
                            "heldout_pass": int(eval_res["passed"]),
                            "heldout_reason": str(eval_res["reason"]),
                            **tel,
                        }
                        rec = {
                            "row": row,
                            "round_traces": ep_out["round_traces"],
                        }
                        done_records[(tid, arm)] = rec
                        ckpt_fp.write(json.dumps(rec) + "\n")
                        ckpt_fp.flush()
                        os.fsync(ckpt_fp.fileno())

                        gc.collect()
                        torch.cuda.empty_cache()

                        ep_sec = time.monotonic() - ep_t0
                        print(
                            f"[{len(done_records):3d}/160] {tid} | {arm:<28s} | "
                            f"pass={row['heldout_pass']} ({row['heldout_reason'][:36]}) | "
                            f"kv_tok={row['cumulative_kv_prefill_tokens']:5d} (vis={row['vlm_visual_tokens']:4d}) | "
                            f"peak_kv={row['peak_kv_cache_mib']:6.2f}MiB | "
                            f"t_crit={row['t_crit_ms']:7.1f}ms | wall={ep_sec:.1f}s",
                            flush=True,
                        )
            finally:
                browser.close()
    finally:
        ckpt_fp.close()

    assert len(done_records) == 160, f"Expected 160 completed records, got {len(done_records)}"

    ordered_rows: list[dict[str, Any]] = []
    for t_spec in tasks:
        for arm in ARM_NAMES:
            ordered_rows.append(done_records[(t_spec["task_id"], arm)]["row"])

    # 1. Write per_task_metrics.csv (160 rows)
    csv_path = EXP_DIR / "per_task_metrics.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=list(CSV_COLUMNS))
        writer.writeheader()
        for r in ordered_rows:
            writer.writerow({k: r[k] for k in CSV_COLUMNS})

    # 2. Write decoded_skydive_traces.json (4 verbatim representative traces)
    traces = select_representative_traces(done_records, tasks)
    (EXP_DIR / "decoded_skydive_traces.json").write_text(
        json.dumps(traces, indent=2) + "\n", encoding="utf-8"
    )

    # 3. Compute Stage C aggregates & automatic verdict
    scored = score_skydive01_experiment(ordered_rows)
    total_wall_sec = round(time.monotonic() - t0_all, 2)
    dev_props = torch.cuda.get_device_properties(0)
    gpu_info = {
        "gpu_name": torch.cuda.get_device_name(0),
        "total_vram_gib": round(dev_props.total_memory / float(1024**3), 2),
        "vram_after_load_gib": models.vram_after_load_gib,
        "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated(0) / float(1024**3), 3),
        "model_load_wall_sec": models.load_wall_sec,
        "torch_version": torch.__version__,
    }

    results = {
        "experiment_id": "EXP-SKYDIVE-01",
        "seed": SEED,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "models": {
            "coder": CODER_MODEL_ID,
            "vlm": VLM_MODEL_ID,
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
            "temperature": 0.0,
            "vlm_min_pixels": VLM_MIN_PIXELS,
            "vlm_max_pixels": VLM_MAX_PIXELS,
            "max_repair_rounds": MAX_REPAIR_ROUNDS,
        },
        "gpu_info": gpu_info,
        "total_episodes": len(ordered_rows),
        "total_wall_sec": total_wall_sec,
        "verdict": scored["verdict"],
        "scoring": scored,
    }
    (EXP_DIR / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # 4. Write report.md
    report_txt = render_report_md(results, traces)
    (EXP_DIR / "report.md").write_text(report_txt, encoding="utf-8")
    print(f"[Runner] Stage B + Stage C COMPLETE. Verdict: {scored['verdict']}", flush=True)


if __name__ == "__main__":
    main()
