#!/usr/bin/env python3
"""Stage 2B-2 Unified Stage-Resumable Orchestrator (KV Parity + Path A A2-LoRA + Path B RLVR Valve).

Executes all three Stage 2B-2 stages sequentially in a single GPU allocation (or CPU `--backend mock`
for local pre-flight smoke verification) with per-stage verified `done.marker` skip/resume and
optional immediate Google Drive synchronization:

  - Stage 1 (`stage1_kv_and_spectral_eval`):
      * Enforces 1-episode KV parity (`max_abs_mean_nll_diff <= 0.05` AND `kv_cache_hits > 0`).
      * Evaluates Stage 2B-1 `A4-Spectral-LoRA` on canonical `3000..3039` (`n=40`, `max_seq_len=16384`)
        and OOD `SNR=0.98` `4000..4023` (`n=24`, `max_seq_len=24576`).
  - Stage 2 (`stage2_path_a_baseline_a2_lora`):
      * Builds disjoint `baseline_a2` Oracle SFT data (`1000..1159` train, `1200..1219` val).
      * Trains same-budget 2-epoch `Qwen3-4B` LoRA (`r=16, alpha=32`, `--max-train-seq-len 8192`).
      * Evaluates `A2-LoRA` on canonical `3000..3039` (`n=40`) and OOD `SNR=0.98` (`4000..4023`, `n=24`).
  - Stage 3 (`stage3_path_b_rlvr_valve`):
      * Trains strictly label-free GRPO `TwoScaleSpectralSynapticValve` (`1,059` params) jointly on
        `lhopital_gym` (`1000..1199`) and live KV-cached `FogRepoEnv` (`1000..1079`, `SNR 0.50..0.98`).
      * Evaluates `A4-RLVR-Valve-LoRA` on unseen `lhopital_gym` (`0..299`), canonical `FogRepoEnv`
        (`3000..3039`), and OOD `SNR=0.98` (`4000..4023`).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any

# Ensure repo root is importable when invoked as ./scripts/run_stage2b2_unified.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fog_gym.contracts import ObservationArm
from fog_gym.runner.harness import _read_contracts_sha256, build_balanced_schedule

from a4_memory.backend import load_shared_hf_model
from a4_memory.sensor import HFOnlineTraceScorer, MockOnlineTraceScorer, OnlineTraceScorer
from scripts.build_stage2b1_sft_data import (
    build_stage2b1_sft_dataset,
    verify_incremental_kv_parity,
)
from scripts.run_a4_stage2a import parse_seed_range, run_stage2a_benchmark
from scripts.train_stage2b1_sft import train_stage2b1_lora
from scripts.train_stage2b2_rlvr_valve import train_stage2b2_rlvr_valve

VALID_STAGES: tuple[int, ...] = (1, 2, 3)


def parse_stages(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("--stages must specify at least one of 1,2,3")
    resolved: list[int] = []
    for p in parts:
        try:
            val = int(p)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid stage number {p!r}") from exc
        if val not in VALID_STAGES:
            raise argparse.ArgumentTypeError(f"Stage must be in {VALID_STAGES}, got {val}")
        if val not in resolved:
            resolved.append(val)
    return tuple(resolved)


def stage_is_complete(stage_dir: Path, required_files: Sequence[str]) -> bool:
    """Return True iff `done.marker` AND every required relative file exist and are non-empty."""
    marker = stage_dir / "done.marker"
    if not marker.is_file() or marker.stat().st_size == 0:
        return False
    for rel in required_files:
        p = stage_dir / rel
        if not p.is_file() or p.stat().st_size == 0:
            return False
    return True


def write_done_marker(
    stage_dir: Path,
    *,
    stage_name: str,
    required_files: Sequence[str],
    elapsed_seconds: float,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Verify all required artifacts exist and atomically write `done.marker`."""
    missing = [
        rel
        for rel in required_files
        if not (stage_dir / rel).is_file() or (stage_dir / rel).stat().st_size == 0
    ]
    if missing:
        raise RuntimeError(
            f"Cannot mark {stage_name} complete; missing/empty required artifacts: {missing}"
        )
    payload: dict[str, Any] = {
        "stage": stage_name,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": float(elapsed_seconds),
        "required_files": list(required_files),
        "contracts_sha256": _read_contracts_sha256(),
    }
    if extra:
        payload["extra"] = dict(extra)
    marker_path = stage_dir / "done.marker"
    marker_path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return marker_path


def _sync_stage_from_drive_if_available(stage_dir: Path, drive_sync_dir: Path | None) -> None:
    if drive_sync_dir is None:
        return
    remote_dir = drive_sync_dir / stage_dir.name
    if (not (stage_dir / "done.marker").is_file()) and (remote_dir / "done.marker").is_file():
        shutil.copytree(remote_dir, stage_dir, dirs_exist_ok=True)
        print(f"[Resume] Restored completed stage from Drive: {remote_dir} -> {stage_dir}", flush=True)


def _sync_stage_to_drive(stage_dir: Path, drive_sync_dir: Path | None) -> None:
    if drive_sync_dir is None:
        return
    remote_dir = drive_sync_dir / stage_dir.name
    remote_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(stage_dir, remote_dir, dirs_exist_ok=True)
    print(f"[Persist] Synced {stage_dir} -> {remote_dir}", flush=True)


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def format_unified_stage2b2_table(output_root: Path) -> str:
    """Render consolidated Stage 2B-2 comparison Markdown across Canonical, OOD-0.98, and lhopital_gym."""
    s1 = output_root / "stage1_kv_and_spectral_eval"
    s2 = output_root / "stage2_path_a_baseline_a2_lora"
    s3 = output_root / "stage3_path_b_rlvr_valve"

    def _fog_row(label: str, path: Path) -> str:
        rep = _load_json_if_exists(path)
        if rep is None:
            return f"| {label} | *(not run)* | — | — | — | — | — | — | — |"
        pr = rep["pass_rates"]
        mr = rep["mean_rewards"]
        cm = rep["episode_confusion"]
        ta = rep["stage2a_metrics"]["token_accounting"]
        tf = rep["stage2a_metrics"]["trace_filtering"]
        arch = rep["sft_decision_gate"]["archetype_short_pass_rates"]
        arch_s = f"{arch['config']*100:.0f}/{arch['lock']*100:.0f}/{arch['worker']*100:.0f}/{arch['diag']*100:.0f}%"
        ret_s = f"{tf['trace_line_retention_rate']*100:.2f}%" if tf.get("sensor_enabled", True) else "N/A"
        kv_s = str(tf.get("kv_cache_hits", 0)) if tf.get("sensor_enabled", True) else "N/A"
        return (
            f"| {label} | **{pr['overall']*100:.1f}%** ({pr['clear']*100:.0f}/{pr['foggy']*100:.0f}%) | "
            f"{mr['overall']:.3f} | {cm['fpr']*100:.1f}% | `{arch_s}` | "
            f"{ta['policy_total_tokens']:,} | {ta['sensor_prefill_tokens']:,} | {ret_s} | {kv_s} |"
        )

    kv_rep = _load_json_if_exists(s1 / "kv_parity_report.json")
    rlvr_rep = _load_json_if_exists(s3 / "rlvr_valve" / "rlvr_train_metrics.json")

    lines: list[str] = [
        "# Stage 2B-2 Unified Comparison Report",
        "",
    ]
    if kv_rep is not None:
        lines.append(
            f"- **Incremental KV Parity (`seed={kv_rep['seed']}`):** "
            f"`passed={kv_rep['passed']}`, `kv_cache_hits={kv_rep['kv_cache_hits']}` "
            f"(crop_hits={kv_rep.get('kv_cache_crop_hits', 0)}), "
            f"`prefill={kv_rep['kv_prefill_tokens']:,}/{kv_rep['full_prefill_tokens']:,}` "
            f"(`-{kv_rep.get('kv_prefill_reduction_pct', 0.0):.1f}%`), "
            f"`max_abs_mean_nll_diff={kv_rep['max_abs_mean_nll_diff']:.6f}`"
        )
        lines.append("")

    lines.extend(
        [
            "## 1. Canonical Unseen Split (`FogRepoEnv`, seeds `3000..3039`, `n=40`, `SNR 0.50/0.80/0.95`)",
            "| Arm | Pass All (Clr/Fog) | Mean Reward | Clear FPR | Arch (`c/l/w/d`) | Policy Tok | Sensor Prefill | Ret % | KV Hits |",
            "| :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: |",
            _fog_row("A2-LoRA (Path A Control)", s2 / "eval_a2_lora_canonical" / "summary.json"),
            _fog_row("A4-Spectral-LoRA (Stage 2B-1)", s1 / "eval_a4_spectral_canonical" / "summary.json"),
            _fog_row("A4-RLVR-Valve-LoRA (Path B)", s3 / "eval_a4_rlvr_canonical" / "summary.json"),
            "",
            "## 2. OOD High-Noise Split (`FogRepoEnv`, seeds `4000..4023`, `n=24`, `SNR=0.98`)",
            "| Arm | Pass All (Clr/Fog) | Mean Reward | Clear FPR | Arch (`c/l/w/d`) | Policy Tok | Sensor Prefill | Ret % | KV Hits |",
            "| :--- | :---: | :---: | :---: | :---: | ---: | ---: | :---: | :---: |",
            _fog_row("A2-LoRA (Path A Control)", s2 / "eval_a2_lora_ood98" / "summary.json"),
            _fog_row("A4-Spectral-LoRA (Stage 2B-1)", s1 / "eval_a4_spectral_ood98" / "summary.json"),
            _fog_row("A4-RLVR-Valve-LoRA (Path B)", s3 / "eval_a4_rlvr_ood98" / "summary.json"),
            "",
        ]
    )

    if rlvr_rep is not None and "lhopital_gym" in rlvr_rep.get("final_eval", {}):
        il = rlvr_rep["initial_eval"]["lhopital_gym"]
        fl = rlvr_rep["final_eval"]["lhopital_gym"]
        lines.extend(
            [
                f"## 3. `lhopital_gym` Unseen Canonical Split (seeds `0..299`, `n={fl['num_episodes']}`)",
                "| Stage | Pass Rate | Mean Reward | Fog Recall | Precond FPR | Osc FPR | Clear FPR | Ep CM |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
                f"| Initial (Random Valve) | {il['overall_pass_rate']*100:.1f}% | {il['mean_reward']:.3f} | {il['coupled_drift_recall']*100:.1f}% | {il['precondition_fpr']*100:.1f}% | {il['oscillation_fpr']*100:.1f}% | {il['fpr']*100:.1f}% | `TP={il['tp']} TN={il['tn']} FP={il['fp']} FN={il['fn']}` |",
                f"| **Final (Label-Free RLVR)** | **{fl['overall_pass_rate']*100:.1f}%** | **{fl['mean_reward']:.3f}** | **{fl['coupled_drift_recall']*100:.1f}%** | **{fl['precondition_fpr']*100:.1f}%** | **{fl['oscillation_fpr']*100:.1f}%** | **{fl['fpr']*100:.1f}%** | `TP={fl['tp']} TN={fl['tn']} FP={fl['fp']} FN={fl['fn']}` |",
                "",
            ]
        )

    return "\n".join(lines)


def run_stage2b2_unified(
    *,
    output_root: Path | str = Path("runs/stage2b2_unified"),
    backend: str = "hf",
    model_id: str = "Qwen/Qwen3-4B",
    stage2b1_adapter_dir: Path | str | None = Path("runs/stage2b1_qwen3_4b_lora/adapter"),
    stage2b1_data_dir: Path | str | None = Path("runs/stage2b1_sft_data"),
    drive_sync_dir: Path | str | None = None,
    stages: Sequence[int] = (1, 2, 3),
    force_rerun: bool = False,
    canonical_episodes: int = 40,
    ood_episodes: int = 24,
    a2_train_episodes: int = 160,
    a2_val_episodes: int = 20,
    canonical_max_seq_len: int = 16384,
    ood_max_seq_len: int = 24576,
    a2_max_train_seq_len: int = 8192,
    max_new_tokens: int = 384,
    rlvr_epochs: int = 6,
    rlvr_group_size: int = 8,
    rlvr_fog_train_seeds: tuple[int, int] = (1000, 1031),
    rlvr_lhopital_train_seeds: tuple[int, int] = (1000, 1199),
    seed: int = 42,
    on_stage_complete: Callable[[int, Path], None] | None = None,
) -> dict[str, Any]:
    """Execute requested Stage 2B-2 stages with per-stage verified `done.marker` skip/resume."""
    if backend not in ("hf", "mock"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'hf' or 'mock'")

    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(drive_sync_dir) if drive_sync_dir is not None else None
    adapter_2b1 = Path(stage2b1_adapter_dir) if stage2b1_adapter_dir is not None else None
    data_2b1 = Path(stage2b1_data_dir) if stage2b1_data_dir is not None else None

    stage_status: dict[str, str] = {}

    # Shared Stage 2B-1 HF model cache (reused across Stage 1 & Stage 3 when --backend hf)
    shared_2b1_model: Any | None = None
    shared_2b1_tok: Any | None = None

    def _get_shared_2b1_hf() -> tuple[Any, Any]:  # pragma: no cover
        nonlocal shared_2b1_model, shared_2b1_tok
        if shared_2b1_model is None or shared_2b1_tok is None:
            shared_2b1_model, shared_2b1_tok = load_shared_hf_model(
                model_id,
                adapter_path=adapter_2b1 if (adapter_2b1 is not None and adapter_2b1.exists()) else None,
            )
        return shared_2b1_model, shared_2b1_tok

    # ------------------------------------------------------------------
    # Stage 1: Verify Incremental KV Parity + Spectral Eval (Canonical + OOD-0.98)
    # ------------------------------------------------------------------
    s1_dir = root / "stage1_kv_and_spectral_eval"
    s1_required = (
        "kv_parity_report.json",
        "eval_a4_spectral_canonical/summary.json",
        "eval_a4_spectral_ood98/summary.json",
    )
    if 1 in stages:
        _sync_stage_from_drive_if_available(s1_dir, drive_dir)
        if (not force_rerun) and stage_is_complete(s1_dir, s1_required):
            print(f"[Stage 1] Verified done.marker present at {s1_dir} -> SKIP", flush=True)
            stage_status["stage1"] = "skipped_done_marker"
        else:
            t1 = time.perf_counter()
            s1_dir.mkdir(parents=True, exist_ok=True)
            print("\n=== [Stage 1] KV Parity Verification + A4-Spectral-LoRA Eval ===", flush=True)

            # Resolve or build spectral_gate.json (auto-builds on mock CPU if missing)
            spectral_json = (data_2b1 / "spectral_gate.json") if data_2b1 is not None else None
            if spectral_json is None or not spectral_json.is_file():
                if backend == "mock":
                    mock_2b1_dir = s1_dir / "mock_stage2b1_data"
                    build_stage2b1_sft_dataset(
                        output_dir=mock_2b1_dir,
                        cal_seed_start=960,
                        cal_episodes=8,
                        train_seed_start=1000,
                        train_episodes=16,
                        val_seed_start=1200,
                        val_episodes=4,
                        sensor_backend="mock",
                        a4_modes=("latched_trace",),
                        gate_type="spectral",
                        verify_kv_parity=True,
                    )
                    spectral_json = mock_2b1_dir / "spectral_gate.json"
                    data_2b1 = mock_2b1_dir
                else:  # pragma: no cover
                    raise FileNotFoundError(
                        f"Stage 1 requires existing Stage 2B-1 spectral_gate.json at {spectral_json}"
                    )

            parity_cfg = build_balanced_schedule(
                num_episodes=1,
                clear_ratio=0.0,
                snr_levels=(0.80,),
                arm=ObservationArm.A2_RAW_MICRO_TRACE,
                seed_start=960,
                max_steps=12,
            )[0]

            scorer: OnlineTraceScorer
            if backend == "hf":  # pragma: no cover
                m, tok = _get_shared_2b1_hf()
                scorer = HFOnlineTraceScorer(
                    model_id=model_id,
                    model=m,
                    tokenizer=tok,
                    max_seq_len=canonical_max_seq_len,
                    use_incremental_kv=True,
                )
            else:
                m, tok = None, None
                scorer = MockOnlineTraceScorer(
                    max_seq_len=canonical_max_seq_len,
                    use_incremental_kv=True,
                )

            kv_report = verify_incremental_kv_parity(
                scorer,
                parity_cfg,
                max_abs_diff_tolerance=0.05,
                require_kv_hits=True,
            )
            (s1_dir / "kv_parity_report.json").write_text(
                json.dumps(kv_report, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )

            eff_adapter = adapter_2b1 if (backend == "hf" and adapter_2b1 is not None) else None
            run_stage2a_benchmark(
                a4_mode="latched_trace",
                policy_backend=backend,
                model_id=model_id,
                adapter_path=eff_adapter,
                gate_type="spectral",
                spectral_gate_json=spectral_json,
                use_incremental_kv=True,
                episodes=canonical_episodes,
                clear_ratio=0.5,
                snr_levels=(0.50, 0.80, 0.95),
                seed_start=3000,
                max_steps=12,
                max_seq_len=canonical_max_seq_len,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                output_dir=s1_dir / "eval_a4_spectral_canonical",
                shared_hf_model=m,
                shared_hf_tokenizer=tok,
            )
            run_stage2a_benchmark(
                a4_mode="latched_trace",
                policy_backend=backend,
                model_id=model_id,
                adapter_path=eff_adapter,
                gate_type="spectral",
                spectral_gate_json=spectral_json,
                use_incremental_kv=True,
                episodes=ood_episodes,
                clear_ratio=0.5,
                snr_levels=(0.98,),
                seed_start=4000,
                max_steps=12,
                max_seq_len=ood_max_seq_len,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                output_dir=s1_dir / "eval_a4_spectral_ood98",
                shared_hf_model=m,
                shared_hf_tokenizer=tok,
            )

            write_done_marker(
                s1_dir,
                stage_name="stage1_kv_and_spectral_eval",
                required_files=s1_required,
                elapsed_seconds=max(0.0, time.perf_counter() - t1),
                extra={"kv_cache_hits": kv_report["kv_cache_hits"]},
            )
            _sync_stage_to_drive(s1_dir, drive_dir)
            if on_stage_complete is not None:
                on_stage_complete(1, s1_dir)
            stage_status["stage1"] = "completed"

    # ------------------------------------------------------------------
    # Stage 2 (Path A): Same-Budget baseline_a2 LoRA Control
    # ------------------------------------------------------------------
    s2_dir = root / "stage2_path_a_baseline_a2_lora"
    s2_required = (
        "a2_sft_data/dataset_manifest.json",
        "a2_lora/train_metrics.json",
        "eval_a2_lora_canonical/summary.json",
        "eval_a2_lora_ood98/summary.json",
    )
    if 2 in stages:
        _sync_stage_from_drive_if_available(s2_dir, drive_dir)
        if (not force_rerun) and stage_is_complete(s2_dir, s2_required):
            print(f"[Stage 2] Verified done.marker present at {s2_dir} -> SKIP", flush=True)
            stage_status["stage2"] = "skipped_done_marker"
        else:
            t2 = time.perf_counter()
            s2_dir.mkdir(parents=True, exist_ok=True)
            print("\n=== [Stage 2] Path A: Same-Budget baseline_a2 LoRA Control ===", flush=True)

            # Release Stage 1 shared model before LoRA training to maximize GPU VRAM headroom
            if shared_2b1_model is not None:  # pragma: no cover
                del shared_2b1_model, shared_2b1_tok
                shared_2b1_model, shared_2b1_tok = None, None
                try:
                    import gc
                    import torch

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass

            a2_data_dir = s2_dir / "a2_sft_data"
            build_stage2b1_sft_dataset(
                output_dir=a2_data_dir,
                cal_seed_start=960,
                cal_episodes=0,
                train_seed_start=1000,
                train_episodes=a2_train_episodes,
                val_seed_start=1200,
                val_episodes=a2_val_episodes,
                clear_ratio=0.5,
                snr_levels=(0.50, 0.80, 0.95),
                max_steps=12,
                sensor_backend="mock",
                a4_modes=("baseline_a2",),
            )

            a2_lora_dir = s2_dir / "a2_lora"
            train_stage2b1_lora(
                train_jsonl=a2_data_dir / "train_sft.jsonl",
                val_jsonl=a2_data_dir / "val_sft.jsonl",
                output_dir=a2_lora_dir,
                model_id=model_id,
                epochs=2,
                lr=1e-4,
                warmup_ratio=0.1,
                grad_accum=8,
                max_train_seq_len=a2_max_train_seq_len,
                lora_r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                seed=seed,
                dry_run=(backend == "mock"),
            )

            a2_adapter = (a2_lora_dir / "adapter") if backend == "hf" else None
            a2_m: Any | None = None
            a2_tok: Any | None = None
            if backend == "hf":  # pragma: no cover
                a2_m, a2_tok = load_shared_hf_model(model_id, adapter_path=a2_adapter)

            run_stage2a_benchmark(
                a4_mode="baseline_a2",
                policy_backend=backend,
                model_id=model_id,
                adapter_path=a2_adapter,
                episodes=canonical_episodes,
                clear_ratio=0.5,
                snr_levels=(0.50, 0.80, 0.95),
                seed_start=3000,
                max_steps=12,
                max_seq_len=canonical_max_seq_len,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                output_dir=s2_dir / "eval_a2_lora_canonical",
                shared_hf_model=a2_m,
                shared_hf_tokenizer=a2_tok,
            )
            run_stage2a_benchmark(
                a4_mode="baseline_a2",
                policy_backend=backend,
                model_id=model_id,
                adapter_path=a2_adapter,
                episodes=ood_episodes,
                clear_ratio=0.5,
                snr_levels=(0.98,),
                seed_start=4000,
                max_steps=12,
                max_seq_len=ood_max_seq_len,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                output_dir=s2_dir / "eval_a2_lora_ood98",
                shared_hf_model=a2_m,
                shared_hf_tokenizer=a2_tok,
            )

            if a2_m is not None:  # pragma: no cover
                del a2_m, a2_tok
                try:
                    import gc
                    import torch

                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass

            write_done_marker(
                s2_dir,
                stage_name="stage2_path_a_baseline_a2_lora",
                required_files=s2_required,
                elapsed_seconds=max(0.0, time.perf_counter() - t2),
            )
            _sync_stage_to_drive(s2_dir, drive_dir)
            if on_stage_complete is not None:
                on_stage_complete(2, s2_dir)
            stage_status["stage2"] = "completed"

    # ------------------------------------------------------------------
    # Stage 3 (Path B): Label-Free RLVR Two-Scale Spectral Synaptic Valve
    # ------------------------------------------------------------------
    s3_dir = root / "stage3_path_b_rlvr_valve"
    s3_required = (
        "rlvr_valve/synaptic_valve.json",
        "rlvr_valve/rlvr_train_metrics.json",
        "eval_a4_rlvr_canonical/summary.json",
        "eval_a4_rlvr_ood98/summary.json",
    )
    if 3 in stages:
        _sync_stage_from_drive_if_available(s3_dir, drive_dir)
        if (not force_rerun) and stage_is_complete(s3_dir, s3_required):
            print(f"[Stage 3] Verified done.marker present at {s3_dir} -> SKIP", flush=True)
            stage_status["stage3"] = "skipped_done_marker"
        else:
            t3 = time.perf_counter()
            s3_dir.mkdir(parents=True, exist_ok=True)
            print("\n=== [Stage 3] Path B: Label-Free RLVR Synaptic Valve ===", flush=True)

            prior_json = (data_2b1 / "positional_prior.json") if data_2b1 is not None else None
            if prior_json is not None and not prior_json.is_file():
                prior_json = None

            if backend == "hf":  # pragma: no cover
                m, tok = _get_shared_2b1_hf()
                eff_adapter = adapter_2b1
            else:
                m, tok = None, None
                eff_adapter = None

            rlvr_dir = s3_dir / "rlvr_valve"
            train_stage2b2_rlvr_valve(
                env_mode="joint",
                output_dir=rlvr_dir,
                policy_backend=backend,
                model_id=model_id,
                adapter_path=eff_adapter,
                prior_json=prior_json,
                lhopital_train_range=rlvr_lhopital_train_seeds,
                fog_train_range=rlvr_fog_train_seeds,
                fog_eval_episodes=canonical_episodes,
                fog_snr_levels=(0.50, 0.80, 0.95, 0.98),
                a4_mode="latched_trace",
                max_seq_len=ood_max_seq_len,
                max_new_tokens=min(int(max_new_tokens), 192),
                group_size=rlvr_group_size,
                epochs=rlvr_epochs,
                lr=5e-3,
                seed=seed,
                use_incremental_kv=True,
                shared_hf_model=m,
                shared_hf_tokenizer=tok,
                evaluate_unseen=True,
                evaluate_fog_unseen=False,
            )

            valve_json = rlvr_dir / "synaptic_valve.json"
            run_stage2a_benchmark(
                a4_mode="latched_trace",
                policy_backend=backend,
                model_id=model_id,
                adapter_path=eff_adapter,
                gate_type="synaptic_valve",
                synaptic_valve_json=valve_json,
                use_incremental_kv=True,
                episodes=canonical_episodes,
                clear_ratio=0.5,
                snr_levels=(0.50, 0.80, 0.95),
                seed_start=3000,
                max_steps=12,
                max_seq_len=canonical_max_seq_len,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                output_dir=s3_dir / "eval_a4_rlvr_canonical",
                shared_hf_model=m,
                shared_hf_tokenizer=tok,
            )
            run_stage2a_benchmark(
                a4_mode="latched_trace",
                policy_backend=backend,
                model_id=model_id,
                adapter_path=eff_adapter,
                gate_type="synaptic_valve",
                synaptic_valve_json=valve_json,
                use_incremental_kv=True,
                episodes=ood_episodes,
                clear_ratio=0.5,
                snr_levels=(0.98,),
                seed_start=4000,
                max_steps=12,
                max_seq_len=ood_max_seq_len,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                output_dir=s3_dir / "eval_a4_rlvr_ood98",
                shared_hf_model=m,
                shared_hf_tokenizer=tok,
            )

            write_done_marker(
                s3_dir,
                stage_name="stage3_path_b_rlvr_valve",
                required_files=s3_required,
                elapsed_seconds=max(0.0, time.perf_counter() - t3),
            )
            _sync_stage_to_drive(s3_dir, drive_dir)
            if on_stage_complete is not None:
                on_stage_complete(3, s3_dir)
            stage_status["stage3"] = "completed"

    report_md = format_unified_stage2b2_table(root)
    (root / "unified_report.md").write_text(report_md + "\n", encoding="utf-8")
    summary_payload = {
        "output_root": str(root),
        "backend": backend,
        "model": model_id,
        "stages_requested": list(stages),
        "stage_status": stage_status,
        "contracts_sha256": _read_contracts_sha256(),
    }
    (root / "unified_summary.json").write_text(
        json.dumps(summary_payload, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(root / "unified_report.md", drive_dir / "unified_report.md")
        shutil.copy2(root / "unified_summary.json", drive_dir / "unified_summary.json")
    return summary_payload


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2B-2 Unified Resumable Orchestrator (KV Parity + Path A A2-LoRA + Path B RLVR Valve)."
    )
    parser.add_argument("--output-root", type=Path, default=Path("runs/stage2b2_unified"))
    parser.add_argument("--backend", choices=("hf", "mock"), default="hf")
    parser.add_argument("--model", default="Qwen/Qwen3-4B")
    parser.add_argument(
        "--stage2b1-adapter-dir",
        type=Path,
        default=Path("runs/stage2b1_qwen3_4b_lora/adapter"),
    )
    parser.add_argument(
        "--stage2b1-data-dir",
        type=Path,
        default=Path("runs/stage2b1_sft_data"),
    )
    parser.add_argument("--drive-sync-dir", type=Path, default=None)
    parser.add_argument("--stages", type=parse_stages, default=(1, 2, 3))
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--canonical-episodes", type=int, default=40)
    parser.add_argument("--ood-episodes", type=int, default=24)
    parser.add_argument("--a2-train-episodes", type=int, default=160)
    parser.add_argument("--a2-val-episodes", type=int, default=20)
    parser.add_argument("--canonical-max-seq-len", type=int, default=16384)
    parser.add_argument("--ood-max-seq-len", type=int, default=24576)
    parser.add_argument("--a2-max-train-seq-len", type=int, default=8192)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--rlvr-epochs", type=int, default=6)
    parser.add_argument("--rlvr-group-size", type=int, default=8)
    parser.add_argument("--rlvr-fog-train-seeds", type=parse_seed_range, default=(1000, 1031))
    parser.add_argument("--rlvr-lhopital-train-seeds", type=parse_seed_range, default=(1000, 1199))
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    run_stage2b2_unified(
        output_root=args.output_root,
        backend=args.backend,
        model_id=args.model,
        stage2b1_adapter_dir=args.stage2b1_adapter_dir,
        stage2b1_data_dir=args.stage2b1_data_dir,
        drive_sync_dir=args.drive_sync_dir,
        stages=args.stages,
        force_rerun=args.force_rerun,
        canonical_episodes=args.canonical_episodes,
        ood_episodes=args.ood_episodes,
        a2_train_episodes=args.a2_train_episodes,
        a2_val_episodes=args.a2_val_episodes,
        canonical_max_seq_len=args.canonical_max_seq_len,
        ood_max_seq_len=args.ood_max_seq_len,
        a2_max_train_seq_len=args.a2_max_train_seq_len,
        max_new_tokens=args.max_new_tokens,
        rlvr_epochs=args.rlvr_epochs,
        rlvr_group_size=args.rlvr_group_size,
        rlvr_fog_train_seeds=args.rlvr_fog_train_seeds,
        rlvr_lhopital_train_seeds=args.rlvr_lhopital_train_seeds,
        seed=args.seed,
    )
    print(format_unified_stage2b2_table(args.output_root))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
