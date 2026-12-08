#!/usr/bin/env python3
"""Modal 1.x On-Demand GPU Runner for Unified Stage 2B-2 (`scripts/run_stage2b2_unified.py`).

Features:
- Pure-stdlib atomic provider lockfile arbitration (`O_CREAT | O_EXCL` at
  `scratch/stage2b2_provider.lock`) so Modal and the Colab standby daemon can NEVER
  execute GPU training simultaneously.
- Modal 1.x container image (`debian_slim`, Python 3.11) with PyTorch CUDA,
  `transformers`, `peft`, `accelerate`, `numpy`, `huggingface_hub`, `safetensors`,
  and local repo mounted at `/workspace/fog-trace-gym` (excluding `.git`, `runs`,
  `scratch`, `.modal.toml`, caches).
- Two persistent Modal Volumes (v2):
  - `memfog-hf-cache` mounted at `/cache/huggingface` (`HF_HOME=/cache/huggingface`)
  - `memfog-runs` mounted at `/vol/runs` (committed after every Stage 1 / 2 / 3 completion)
- Ordered GPU fallback list `["A100-80GB", "RTX-PRO-6000", "H100"]` with NO region pin
  (avoids region pricing multipliers), `timeout=14400`, `retries=0`.
- Dedicated fast 5-second `probe_gpu` function (`--probe-only`) to validate auth, billing,
  and instant GPU allocation before stopping the Colab standby daemon.

Usage:
    # Fast 5-second GPU & auth probe (does not claim lockfile or disturb Colab standby)
    modal run scripts/modal_stage2b2.py --probe-only

    # Full unified Stage 2B-2 run (claims lockfile, uploads Stage 2B-1 warm-start artifacts,
    # runs Stages 1->2->3 with per-stage Volume commits, downloads runs/stage2b2_unified/)
    modal run scripts/modal_stage2b2.py --run-stage2b2
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import modal

APP_NAME = "memfog-stage2b2"
REMOTE_REPO_PATH = "/workspace/fog-trace-gym"
HF_CACHE_VOL_NAME = "memfog-hf-cache"
RUNS_VOL_NAME = "memfog-runs"
HF_CACHE_MOUNT = "/cache/huggingface"
RUNS_VOL_MOUNT = "/vol/runs"

_LOCAL_CANDIDATE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = (
    Path(REMOTE_REPO_PATH)
    if (not (_LOCAL_CANDIDATE_ROOT / "a4_memory").is_dir() and Path(REMOTE_REPO_PATH).is_dir())
    else _LOCAL_CANDIDATE_ROOT
)
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from a4_memory.provider_lock import (
    DEFAULT_PROVIDER_LOCK_PATH as DEFAULT_LOCK_PATH,
    ensure_provider_lock,
    read_provider_lock,
    try_claim_provider_lock,
)

# ---------------------------------------------------------------------------
# Constants & Atomic Provider Lock Arbiter (`O_CREAT | O_EXCL`)
# ---------------------------------------------------------------------------

# Ordered GPU fallback lists with NO region pinning (zero region surcharge)
STAGE2B2_GPU_FALLBACK: list[str] = ["A100-80GB", "RTX-PRO-6000", "H100"]
P132_GPU_FALLBACK: list[str] = ["RTX-PRO-6000", "A100-80GB", "H100"]
EXP22B_GPU_FALLBACK: list[str] = ["A100-80GB", "RTX-PRO-6000", "H100"]
DEFAULT_P132_OUTPUT_SUBDIR = "stage2b2_p132_fog_rlvr"
DEFAULT_EXP21_OUTPUT_SUBDIR = "stage2b2_exp21_asymmetric_ear"
DEFAULT_EXP21B_OUTPUT_SUBDIR = "stage2b2_exp21b_foveal_cascade"
DEFAULT_EXP22_OUTPUT_SUBDIR = "stage2b2_exp22_rcaeval_bitter_lesson"
DEFAULT_EXP22B_OUTPUT_SUBDIR = "stage2b2_exp22b_rcaeval_surgical"
DEFAULT_RCAEVAL_CACHE_SUBDIR = "datasets/rcaeval_cache"

LOCAL_IMAGE_IGNORE: list[str] = [
    ".git",
    "runs",
    "scratch",
    "__pycache__",
    ".pytest_cache",
    ".venv",
    ".modal.toml",
    "*.pyc",
]

REQUIRED_2B1_LOCAL_FILES: tuple[str, ...] = (
    "stage2b1_sft_data/positional_prior.json",
    "stage2b1_sft_data/spectral_gate.json",
    "stage2b1_qwen3_4b_lora/adapter/adapter_config.json",
)


# ---------------------------------------------------------------------------
# Modal App, Image & Persistent Volumes (v2) — Purely Declarative on Import
# ---------------------------------------------------------------------------

app = modal.App(APP_NAME)

hf_cache_vol = modal.Volume.from_name(
    HF_CACHE_VOL_NAME,
    create_if_missing=True,
    version=2,
)
runs_vol = modal.Volume.from_name(
    RUNS_VOL_NAME,
    create_if_missing=True,
    version=2,
)

_base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers",
        "peft",
        "accelerate",
        "numpy",
        "huggingface_hub",
        "safetensors",
    )
    .env(
        {
            "HF_HOME": HF_CACHE_MOUNT,
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
)

image = _base_image.add_local_dir(
    str(REPO_ROOT),
    remote_path=REMOTE_REPO_PATH,
    ignore=LOCAL_IMAGE_IGNORE,
)

exp22_image = _base_image.pip_install("pyarrow", "pandas").add_local_dir(
    str(REPO_ROOT),
    remote_path=REMOTE_REPO_PATH,
    ignore=LOCAL_IMAGE_IGNORE,
)


def _parse_stages_csv(raw: str) -> list[int]:
    stages: list[int] = []
    for part in str(raw).split(","):
        s = part.strip()
        if not s:
            continue
        val = int(s)
        if val not in (1, 2, 3):
            raise ValueError(f"Invalid stage number {val}; expected subset of 1,2,3")
        if val not in stages:
            stages.append(val)
    if not stages:
        raise ValueError("stages must contain at least one of 1,2,3")
    return stages


def _verify_contracts_in_container() -> str:
    res = subprocess.run(
        ["sha256sum", "-c", "CONTRACTS.sha256"],
        cwd=REMOTE_REPO_PATH,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


# ---------------------------------------------------------------------------
# Fast 5-Second GPU & Environment Probe
# ---------------------------------------------------------------------------


@app.function(
    image=image,
    gpu=STAGE2B2_GPU_FALLBACK,
    volumes={
        HF_CACHE_MOUNT: hf_cache_vol,
        RUNS_VOL_MOUNT: runs_vol,
    },
    timeout=300,
    retries=0,
)
def probe_gpu() -> dict[str, Any]:
    """Verify Modal GPU allocation, CUDA/bfloat16 stack, and repo contract integrity."""
    import accelerate
    import peft
    import torch
    import transformers

    os.chdir(REMOTE_REPO_PATH)
    if REMOTE_REPO_PATH not in sys.path:
        sys.path.insert(0, REMOTE_REPO_PATH)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is NOT available inside Modal GPU container!")

    device_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    bf16_ok = bool(torch.cuda.is_bf16_supported())
    contracts_out = _verify_contracts_in_container()

    info = {
        "status": "OK",
        "gpu": device_name,
        "vram_gb": vram_gb,
        "bf16_supported": bf16_ok,
        "cuda": str(torch.version.cuda),
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "peft": str(peft.__version__),
        "accelerate": str(accelerate.__version__),
        "contracts": contracts_out,
        "hf_home": os.environ.get("HF_HOME"),
        "runs_mount_exists": Path(RUNS_VOL_MOUNT).is_dir(),
    }
    print(f"[modal-probe] {json.dumps(info, sort_keys=True)}", flush=True)
    return info


# ---------------------------------------------------------------------------
# Unified Stage 2B-2 GPU Execution Function
# ---------------------------------------------------------------------------


@app.function(
    image=image,
    gpu=STAGE2B2_GPU_FALLBACK,
    volumes={
        HF_CACHE_MOUNT: hf_cache_vol,
        RUNS_VOL_MOUNT: runs_vol,
    },
    timeout=14400,
    retries=0,
)
def run_stage2b2_remote(
    *,
    stages: list[int] | None = None,
    force_rerun: bool = False,
    model_id: str = "Qwen/Qwen3-4B",
    output_subdir: str = "stage2b2_unified",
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
) -> dict[str, Any]:
    """Run Unified Stage 2B-2 (Stages 1, 2, 3) on Modal with per-stage Volume commits."""
    import accelerate
    import peft
    import torch
    import transformers

    t0 = time.perf_counter()
    os.chdir(REMOTE_REPO_PATH)
    if REMOTE_REPO_PATH not in sys.path:
        sys.path.insert(0, REMOTE_REPO_PATH)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is NOT available inside Modal GPU container!")

    device_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    contracts_out = _verify_contracts_in_container()
    print(
        f"[modal-stage2b2] GPU={device_name} ({vram_gb} GB) | "
        f"torch={torch.__version__} transformers={transformers.__version__} "
        f"peft={peft.__version__} accelerate={accelerate.__version__} | {contracts_out}",
        flush=True,
    )

    runs_vol.reload()
    hf_cache_vol.reload()

    vol_runs = Path(RUNS_VOL_MOUNT)
    stage2b1_adapter_dir = vol_runs / "stage2b1_qwen3_4b_lora" / "adapter"
    stage2b1_data_dir = vol_runs / "stage2b1_sft_data"
    output_root = vol_runs / output_subdir

    for rel in REQUIRED_2B1_LOCAL_FILES:
        p = vol_runs / rel
        if not p.is_file():
            raise FileNotFoundError(
                f"Required Stage 2B-1 warm-start artifact missing on Modal volume '{RUNS_VOL_NAME}': {p}"
            )

    import scripts.run_a4_stage2a as s2a_mod
    from scripts.run_stage2b2_unified import (
        format_unified_stage2b2_table,
        run_stage2b2_unified,
    )

    # Stream lightweight per-episode progress lines for real-time visibility
    orig_run_episode = s2a_mod.run_episode
    ep_counter = [0]

    def _logged_run_episode(env: Any, backend_obj: Any, cfg: Any) -> dict[str, Any]:
        t_ep = time.perf_counter()
        traj = orig_run_episode(env, backend_obj, cfg)
        ep_counter[0] += 1
        summ = traj.get("episode_summary") or {}
        steps = traj.get("steps") or []
        s_prefill = sum(
            int(((st.get("backend_meta") or {}).get("sensor") or {}).get("prefill_tokens", 0) or 0)
            for st in steps
        )
        kv_hits = sum(
            1 for st in steps if ((st.get("backend_meta") or {}).get("sensor") or {}).get("kv_cache_hit")
        )
        latched = max(
            (int(((st.get("backend_meta") or {}).get("latch") or {}).get("latched_count", 0) or 0) for st in steps),
            default=0,
        )
        perr = sum(1 for st in steps if (st.get("backend_meta") or {}).get("parse_error"))
        print(
            f"[ep #{ep_counter[0]}] seed={cfg.seed} regime={cfg.regime.value} "
            f"arch={cfg.archetype.value} snr={cfg.snr_noise_ratio:.2f} "
            f"pass={summ.get('passed')} cm={summ.get('episode_confusion_cell')} "
            f"steps={summ.get('total_steps')} pol_tok={summ.get('total_tokens')} "
            f"sens_tok={s_prefill} kv_hits={kv_hits} latched={latched} perr={perr} "
            f"dt={time.perf_counter() - t_ep:.1f}s",
            flush=True,
        )
        return traj

    stop_hb = threading.Event()

    def _heartbeat() -> None:
        while not stop_hb.wait(60.0):
            try:
                smi = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader",
                    ],
                    text=True,
                ).strip()
            except Exception as exc:
                smi = f"smi_err={exc}"
            print(
                f"[modal-heartbeat] elapsed={time.perf_counter() - t0:.0f}s | gpu={smi}",
                flush=True,
            )

    def _on_stage_complete(stage_num: int, stage_dir: Path) -> None:
        print(
            f"[modal-stage2b2] Stage {stage_num} complete ({stage_dir}); committing Modal volumes...",
            flush=True,
        )
        runs_vol.commit()
        hf_cache_vol.commit()
        print(f"[modal-stage2b2] Modal volumes committed after Stage {stage_num}.", flush=True)

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()
    s2a_mod.run_episode = _logged_run_episode
    try:
        summary = run_stage2b2_unified(
            output_root=output_root,
            backend="hf",
            model_id=model_id,
            stage2b1_adapter_dir=stage2b1_adapter_dir,
            stage2b1_data_dir=stage2b1_data_dir,
            stages=tuple(stages or [1, 2, 3]),
            force_rerun=force_rerun,
            canonical_episodes=canonical_episodes,
            ood_episodes=ood_episodes,
            a2_train_episodes=a2_train_episodes,
            a2_val_episodes=a2_val_episodes,
            canonical_max_seq_len=canonical_max_seq_len,
            ood_max_seq_len=ood_max_seq_len,
            a2_max_train_seq_len=a2_max_train_seq_len,
            max_new_tokens=max_new_tokens,
            rlvr_epochs=rlvr_epochs,
            rlvr_group_size=rlvr_group_size,
            rlvr_fog_train_seeds=rlvr_fog_train_seeds,
            rlvr_lhopital_train_seeds=rlvr_lhopital_train_seeds,
            seed=seed,
            on_stage_complete=_on_stage_complete,
        )
    finally:
        s2a_mod.run_episode = orig_run_episode
        stop_hb.set()
        hb_thread.join(timeout=5)
        # Always persist any partial files/cache before container exits
        try:
            runs_vol.commit()
            hf_cache_vol.commit()
        except Exception as exc:
            print(f"[modal-stage2b2] Warning during final volume commit: {exc}", flush=True)

    report_md = format_unified_stage2b2_table(output_root)
    print("\n" + report_md, flush=True)

    summary["provider"] = "modal"
    summary["gpu_device"] = device_name
    summary["gpu_vram_gb"] = vram_gb
    summary["elapsed_seconds"] = round(time.perf_counter() - t0, 2)
    (output_root / "modal_run_metadata.json").write_text(
        json.dumps(summary, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    runs_vol.commit()
    return summary


# ---------------------------------------------------------------------------
# Standalone P1.3.2 (`fog_repo` Label-Free RLVR) + T1.1.1b Matched-GPU Audit
# ---------------------------------------------------------------------------


def _compact_eval_telemetry(rep: dict[str, Any]) -> dict[str, Any]:
    pr = rep["pass_rates"]
    mr = rep["mean_rewards"]
    cm = rep["episode_confusion"]
    ta = rep["stage2a_metrics"]["token_accounting"]
    tf = rep["stage2a_metrics"]["trace_filtering"]
    arch = rep["sft_decision_gate"]["archetype_short_pass_rates"]
    rt = rep.get("runtime") or {}
    return {
        "arm": rep.get("arm"),
        "a4_mode": rep.get("a4_mode"),
        "gate_type": (rep.get("gate_config") or {}).get("gate_type"),
        "num_episodes": int(rep["num_episodes"]),
        "pass_all": float(pr["overall"]),
        "pass_clear": float(pr["clear"]),
        "pass_foggy": float(pr["foggy"]),
        "mean_reward": float(mr["overall"]),
        "clear_fpr": float(cm["fpr"]),
        "fog_recall": float(cm["recall"]),
        "arch_pass": {
            "config": float(arch["config"]),
            "lock": float(arch["lock"]),
            "worker": float(arch["worker"]),
            "diag": float(arch["diag"]),
        },
        "policy_total_tokens": int(ta["policy_total_tokens"]),
        "sensor_prefill_tokens": int(ta["sensor_prefill_tokens"]),
        "combined_forward_tokens": int(ta["combined_forward_tokens"]),
        "trace_line_retention_rate": float(tf["trace_line_retention_rate"]),
        "kv_cache_hits": int(tf.get("kv_cache_hits", 0)),
        "mean_episode_wall_seconds": float(
            rep.get("mean_episode_wall_seconds", rt.get("mean_episode_wall_seconds", 0.0))
        ),
        "median_episode_wall_seconds": float(rt.get("median_episode_wall_seconds", 0.0)),
        "total_eval_wall_seconds": float(
            rep.get("total_eval_wall_seconds", rep.get("elapsed_seconds", 0.0))
        ),
        "peak_cuda_memory_mb": float(
            rep.get("peak_cuda_memory_mb", rt.get("peak_cuda_memory_mb", 0.0))
        ),
        "peak_cuda_reserved_mb": float(rt.get("peak_cuda_reserved_mb", 0.0)),
    }


@app.function(
    image=image,
    gpu=P132_GPU_FALLBACK,
    volumes={
        HF_CACHE_MOUNT: hf_cache_vol,
        RUNS_VOL_MOUNT: runs_vol,
    },
    timeout=14400,
    retries=0,
)
def run_p132_fog_rlvr_remote(
    *,
    model_id: str = "Qwen/Qwen3-4B",
    output_subdir: str = DEFAULT_P132_OUTPUT_SUBDIR,
    fog_train_seeds: tuple[int, int] = (1000, 1031),
    fog_snr_levels: tuple[float, ...] = (0.50, 0.80, 0.95, 0.98),
    rlvr_epochs: int = 6,
    rlvr_group_size: int = 8,
    rlvr_batch_episodes: int = 8,
    rlvr_lr: float = 5e-3,
    lambda_ret: float = 2.0,
    beta_ent: float = 0.03,
    min_entropy: float = 0.10,
    write_bias_init: float = -1.5,
    max_latched_per_rollout: int = 12,
    sparsity_ramp_low: float = 0.65,
    sparsity_ramp_high: float = 0.90,
    rlvr_max_new_tokens: int = 192,
    eval_max_new_tokens: int = 384,
    canonical_episodes: int = 40,
    ood_episodes: int = 24,
    t111b_slice_episodes: int = 12,
    run_t111b_benchmark: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run standalone P1.3.2 (`env_mode='fog_repo'`) label-free RLVR + Canon/OOD98 evals + T1.1.1b audit."""
    import accelerate
    import peft
    import torch
    import transformers

    if output_subdir.strip("/") == "stage2b2_unified":
        raise ValueError(
            "Refusing to write P1.3.2 outputs into 'stage2b2_unified'; use a dedicated subdir."
        )

    t0 = time.perf_counter()
    os.chdir(REMOTE_REPO_PATH)
    if REMOTE_REPO_PATH not in sys.path:
        sys.path.insert(0, REMOTE_REPO_PATH)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is NOT available inside Modal GPU container!")

    device_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    contracts_out = _verify_contracts_in_container()
    print(
        f"[modal-p132] GPU={device_name} ({vram_gb} GB) | "
        f"torch={torch.__version__} transformers={transformers.__version__} "
        f"peft={peft.__version__} accelerate={accelerate.__version__} | {contracts_out}",
        flush=True,
    )

    runs_vol.reload()
    hf_cache_vol.reload()

    vol_runs = Path(RUNS_VOL_MOUNT)
    stage2b1_adapter_dir = vol_runs / "stage2b1_qwen3_4b_lora" / "adapter"
    stage2b1_data_dir = vol_runs / "stage2b1_sft_data"
    prior_json = stage2b1_data_dir / "positional_prior.json"
    spectral_gate_json = stage2b1_data_dir / "spectral_gate.json"
    a2_lora_adapter_dir = (
        vol_runs / "stage2b2_unified" / "stage2_path_a_baseline_a2_lora" / "a2_lora" / "adapter"
    )
    output_root = vol_runs / output_subdir
    output_root.mkdir(parents=True, exist_ok=True)

    for rel in REQUIRED_2B1_LOCAL_FILES:
        p = vol_runs / rel
        if not p.is_file():
            raise FileNotFoundError(
                f"Required Stage 2B-1 warm-start artifact missing on Modal volume '{RUNS_VOL_NAME}': {p}"
            )

    from a4_memory.backend import load_shared_hf_model
    import scripts.run_a4_stage2a as s2a_mod
    from scripts.run_a4_stage2a import format_stage2a_summary, run_stage2a_benchmark
    from scripts.train_stage2b2_rlvr_valve import train_stage2b2_rlvr_valve

    stop_hb = threading.Event()

    def _heartbeat() -> None:
        while not stop_hb.wait(60.0):
            try:
                smi = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader",
                    ],
                    text=True,
                ).strip()
            except Exception as exc:
                smi = f"smi_err={exc}"
            print(
                f"[modal-p132-heartbeat] elapsed={time.perf_counter() - t0:.0f}s | gpu={smi}",
                flush=True,
            )

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()

    orig_run_episode = s2a_mod.run_episode
    eval_ep_counter = [0]

    def _logged_eval_episode(env: Any, backend_obj: Any, cfg: Any) -> dict[str, Any]:
        t_ep = time.perf_counter()
        traj = orig_run_episode(env, backend_obj, cfg)
        eval_ep_counter[0] += 1
        summ = traj.get("episode_summary") or {}
        steps = traj.get("steps") or []
        s_prefill = sum(
            int(((st.get("backend_meta") or {}).get("sensor") or {}).get("prefill_tokens", 0) or 0)
            for st in steps
        )
        kv_hits = sum(
            1 for st in steps if ((st.get("backend_meta") or {}).get("sensor") or {}).get("kv_cache_hit")
        )
        latched = max(
            (int(((st.get("backend_meta") or {}).get("latch") or {}).get("latched_count", 0) or 0) for st in steps),
            default=0,
        )
        print(
            f"[p132-eval #{eval_ep_counter[0]}] seed={cfg.seed} regime={cfg.regime.value} "
            f"arch={cfg.archetype.value} snr={cfg.snr_noise_ratio:.2f} "
            f"pass={summ.get('passed')} cm={summ.get('episode_confusion_cell')} "
            f"steps={summ.get('total_steps')} pol_tok={summ.get('total_tokens')} "
            f"sens_tok={s_prefill} kv_hits={kv_hits} latched={latched} "
            f"dt={time.perf_counter() - t_ep:.1f}s",
            flush=True,
        )
        return traj

    hf_model: Any | None = None
    hf_tok: Any | None = None
    a2_model: Any | None = None
    a2_tok: Any | None = None

    try:
        print(
            f"[modal-p132] Loading shared {model_id} + Stage 2B-1 LoRA from {stage2b1_adapter_dir}...",
            flush=True,
        )
        hf_model, hf_tok = load_shared_hf_model(
            model_id,
            adapter_path=stage2b1_adapter_dir,
        )

        # ------------------------------------------------------------------
        # Phase 1: Isolated `fog_repo` Label-Free RLVR Valve Training
        # ------------------------------------------------------------------
        t_train = time.perf_counter()
        rlvr_dir = output_root / "rlvr_fog_repo"
        print(
            f"[modal-p132] Phase 1: Standalone fog_repo RLVR training "
            f"(seeds={fog_train_seeds}, snr={fog_snr_levels}, G={rlvr_group_size}, "
            f"epochs={rlvr_epochs}, lr={rlvr_lr}, lam={lambda_ret}, beta_ent={beta_ent}, "
            f"min_ent={min_entropy}, bias={write_bias_init}, cap={max_latched_per_rollout}, "
            f"ramp={sparsity_ramp_low}->{sparsity_ramp_high})...",
            flush=True,
        )
        rlvr_metrics = train_stage2b2_rlvr_valve(
            env_mode="fog_repo",
            output_dir=rlvr_dir,
            policy_backend="hf",
            model_id=model_id,
            adapter_path=stage2b1_adapter_dir,
            prior_json=prior_json,
            fog_train_range=fog_train_seeds,
            fog_snr_levels=fog_snr_levels,
            a4_mode="latched_trace",
            max_seq_len=24576,
            max_new_tokens=rlvr_max_new_tokens,
            group_size=rlvr_group_size,
            epochs=rlvr_epochs,
            batch_episodes=rlvr_batch_episodes,
            ppo_epochs=4,
            clip_eps=0.2,
            beta_ent=beta_ent,
            min_entropy=min_entropy,
            lambda_ret=lambda_ret,
            sparsity_ramp_low=sparsity_ramp_low,
            sparsity_ramp_high=sparsity_ramp_high,
            write_bias_init=write_bias_init,
            max_latched_per_rollout=max_latched_per_rollout,
            lr=rlvr_lr,
            seed=seed,
            use_incremental_kv=True,
            shared_hf_model=hf_model,
            shared_hf_tokenizer=hf_tok,
            evaluate_unseen=False,
        )
        train_elapsed = round(time.perf_counter() - t_train, 2)
        valve_json = rlvr_dir / "synaptic_valve.json"
        if not valve_json.is_file():
            raise FileNotFoundError(f"Expected trained valve checkpoint at {valve_json}")
        runs_vol.commit()
        hf_cache_vol.commit()
        print(
            f"[modal-p132] Phase 1 complete ({train_elapsed:.1f}s) | "
            f"best_epoch={rlvr_metrics['best_epoch']} best_det_obj={rlvr_metrics['best_det_obj']:.3f} "
            f"best_det_pass={(rlvr_metrics.get('best_det_fog_pass_rate') or 0.0) * 100:.1f}% | "
            f"Modal volume committed.",
            flush=True,
        )

        # Hook concise per-episode logging for evaluation phases only
        s2a_mod.run_episode = _logged_eval_episode

        # ------------------------------------------------------------------
        # Phase 2: Canonical Unseen Evaluation (`3000..3039`, n=40)
        # ------------------------------------------------------------------
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[modal-p132] Phase 2: Canonical unseen eval (`3000..{3000 + canonical_episodes - 1}`, n={canonical_episodes})...",
            flush=True,
        )
        eval_canon = run_stage2a_benchmark(
            a4_mode="latched_trace",
            policy_backend="hf",
            model_id=model_id,
            adapter_path=stage2b1_adapter_dir,
            gate_type="synaptic_valve",
            synaptic_valve_json=valve_json,
            use_incremental_kv=True,
            episodes=canonical_episodes,
            clear_ratio=0.5,
            snr_levels=(0.50, 0.80, 0.95),
            seed_start=3000,
            max_steps=12,
            max_seq_len=16384,
            temperature=0.0,
            max_new_tokens=eval_max_new_tokens,
            shared_hf_model=hf_model,
            shared_hf_tokenizer=hf_tok,
            output_dir=output_root / "eval_canon_p132",
        )
        print("\n" + format_stage2a_summary(eval_canon), flush=True)
        runs_vol.commit()
        print("[modal-p132] Phase 2 committed to Modal volume.", flush=True)

        # ------------------------------------------------------------------
        # Phase 3: OOD SNR=0.98 Unseen Evaluation (`4000..4023`, n=24)
        # ------------------------------------------------------------------
        gc.collect()
        torch.cuda.empty_cache()
        print(
            f"[modal-p132] Phase 3: OOD SNR=0.98 unseen eval (`4000..{4000 + ood_episodes - 1}`, n={ood_episodes})...",
            flush=True,
        )
        eval_ood98 = run_stage2a_benchmark(
            a4_mode="latched_trace",
            policy_backend="hf",
            model_id=model_id,
            adapter_path=stage2b1_adapter_dir,
            gate_type="synaptic_valve",
            synaptic_valve_json=valve_json,
            use_incremental_kv=True,
            episodes=ood_episodes,
            clear_ratio=0.5,
            snr_levels=(0.98,),
            seed_start=4000,
            max_steps=12,
            max_seq_len=24576,
            temperature=0.0,
            max_new_tokens=eval_max_new_tokens,
            shared_hf_model=hf_model,
            shared_hf_tokenizer=hf_tok,
            output_dir=output_root / "eval_ood98_p132",
        )
        print("\n" + format_stage2a_summary(eval_ood98), flush=True)
        runs_vol.commit()
        print("[modal-p132] Phase 3 committed to Modal volume.", flush=True)

        # ------------------------------------------------------------------
        # Phase 4: T1.1.1b Matched-GPU Wall-Clock & Peak CUDA VRAM Audit
        # ------------------------------------------------------------------
        t111b_report: dict[str, Any] = {"enabled": bool(run_t111b_benchmark)}
        if run_t111b_benchmark:
            print(
                f"[modal-p132] Phase 4 (T1.1.1b): Matched-GPU latency & peak VRAM benchmark "
                f"on {device_name} (n={t111b_slice_episodes} eps/slice at SNR=0.95 & SNR=0.98)...",
                flush=True,
            )
            bench_dir = output_root / "t111b_benchmark"
            bench_dir.mkdir(parents=True, exist_ok=True)
            slices_spec = (
                ("snr_095", 3000, (0.95,), 16384),
                ("snr_098", 4000, (0.98,), 24576),
            )
            slice_results: dict[str, dict[str, Any]] = {name: {} for name, _, _, _ in slices_spec}

            # Arm 1 & Arm 2 share Stage 2B-1 LoRA model (single model instance in VRAM)
            for slice_name, s_start, s_snrs, s_max_seq in slices_spec:
                gc.collect()
                torch.cuda.empty_cache()
                rep_spec = run_stage2a_benchmark(
                    a4_mode="latched_trace",
                    policy_backend="hf",
                    model_id=model_id,
                    adapter_path=stage2b1_adapter_dir,
                    gate_type="spectral",
                    spectral_gate_json=spectral_gate_json,
                    use_incremental_kv=True,
                    episodes=t111b_slice_episodes,
                    clear_ratio=0.5,
                    snr_levels=s_snrs,
                    seed_start=s_start,
                    max_steps=12,
                    max_seq_len=s_max_seq,
                    temperature=0.0,
                    max_new_tokens=eval_max_new_tokens,
                    shared_hf_model=hf_model,
                    shared_hf_tokenizer=hf_tok,
                    output_dir=bench_dir / f"a4_spectral_{slice_name}",
                )
                slice_results[slice_name]["kv_fixed_a4_spectral"] = _compact_eval_telemetry(rep_spec)

                gc.collect()
                torch.cuda.empty_cache()
                rep_valve = run_stage2a_benchmark(
                    a4_mode="latched_trace",
                    policy_backend="hf",
                    model_id=model_id,
                    adapter_path=stage2b1_adapter_dir,
                    gate_type="synaptic_valve",
                    synaptic_valve_json=valve_json,
                    use_incremental_kv=True,
                    episodes=t111b_slice_episodes,
                    clear_ratio=0.5,
                    snr_levels=s_snrs,
                    seed_start=s_start,
                    max_steps=12,
                    max_seq_len=s_max_seq,
                    temperature=0.0,
                    max_new_tokens=eval_max_new_tokens,
                    shared_hf_model=hf_model,
                    shared_hf_tokenizer=hf_tok,
                    output_dir=bench_dir / f"p132_rlvr_valve_{slice_name}",
                )
                slice_results[slice_name]["p132_rlvr_valve"] = _compact_eval_telemetry(rep_valve)

            # Release Stage 2B-1 LoRA model cleanly before loading A2-LoRA so VRAM is 1:1 comparable
            del hf_model, hf_tok
            hf_model = None
            hf_tok = None
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

            if a2_lora_adapter_dir.is_dir():
                print(
                    f"[modal-p132] Phase 4 (T1.1.1b): Loading A2-LoRA control from {a2_lora_adapter_dir}...",
                    flush=True,
                )
                a2_model, a2_tok = load_shared_hf_model(
                    model_id,
                    adapter_path=a2_lora_adapter_dir,
                )
                for slice_name, s_start, s_snrs, s_max_seq in slices_spec:
                    gc.collect()
                    torch.cuda.empty_cache()
                    rep_a2 = run_stage2a_benchmark(
                        a4_mode="baseline_a2",
                        policy_backend="hf",
                        model_id=model_id,
                        adapter_path=a2_lora_adapter_dir,
                        use_incremental_kv=False,
                        episodes=t111b_slice_episodes,
                        clear_ratio=0.5,
                        snr_levels=s_snrs,
                        seed_start=s_start,
                        max_steps=12,
                        max_seq_len=s_max_seq,
                        temperature=0.0,
                        max_new_tokens=eval_max_new_tokens,
                        shared_hf_model=a2_model,
                        shared_hf_tokenizer=a2_tok,
                        output_dir=bench_dir / f"a2_lora_{slice_name}",
                    )
                    slice_results[slice_name]["baseline_a2_lora"] = _compact_eval_telemetry(rep_a2)
            else:
                print(
                    f"[modal-p132] WARNING: A2-LoRA adapter not found at {a2_lora_adapter_dir}; skipping A2 arm.",
                    flush=True,
                )

            t111b_report = {
                "enabled": True,
                "gpu_device": device_name,
                "gpu_vram_gb": vram_gb,
                "episodes_per_slice": int(t111b_slice_episodes),
                "slices": slice_results,
            }
            (output_root / "t111b_latency_vram_benchmark.json").write_text(
                json.dumps(t111b_report, sort_keys=True, indent=2) + "\n",
                encoding="utf-8",
            )
            runs_vol.commit()
            print("[modal-p132] Phase 4 (T1.1.1b) committed to Modal volume.", flush=True)

        summary: dict[str, Any] = {
            "task": "P1.3.2_and_T1.1.1b",
            "provider": "modal",
            "gpu_device": device_name,
            "gpu_vram_gb": vram_gb,
            "model_id": model_id,
            "output_subdir": output_subdir,
            "train_elapsed_seconds": train_elapsed,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "rlvr_best_epoch": int(rlvr_metrics["best_epoch"]),
            "rlvr_best_det_obj": float(rlvr_metrics["best_det_obj"]),
            "rlvr_best_det_fog_pass_rate": rlvr_metrics.get("best_det_fog_pass_rate"),
            "rlvr_memoization_stats": rlvr_metrics.get("memoization_stats"),
            "eval_canon_p132": _compact_eval_telemetry(eval_canon),
            "eval_ood98_p132": _compact_eval_telemetry(eval_ood98),
            "t111b_benchmark": t111b_report,
            "contracts": contracts_out,
        }
        (output_root / "modal_p132_metadata.json").write_text(
            json.dumps(summary, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        runs_vol.commit()
        return summary
    finally:
        s2a_mod.run_episode = orig_run_episode
        stop_hb.set()
        hb_thread.join(timeout=5)
        del hf_model, hf_tok, a2_model, a2_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            runs_vol.commit()
            hf_cache_vol.commit()
        except Exception as exc:
            print(f"[modal-p132] Warning during final volume commit: {exc}", flush=True)


@app.function(
    image=image,
    gpu=P132_GPU_FALLBACK,
    volumes={
        HF_CACHE_MOUNT: hf_cache_vol,
        RUNS_VOL_MOUNT: runs_vol,
    },
    timeout=14400,
    retries=0,
)
def run_exp21_asymmetric_ear_remote(
    *,
    policy_model_id: str = "Qwen/Qwen3-4B",
    ear_models: tuple[str, ...] = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"),
    output_subdir: str = DEFAULT_EXP21_OUTPUT_SUBDIR,
    spectral_episodes: int = 160,
    canonical_episodes: int = 40,
    ood_episodes: int = 24,
    rlvr_epochs: int = 6,
    rlvr_group_size: int = 8,
    benchmark_slice_episodes: int = 12,
    force_rerun: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Greenfield Experiment 2.1 (Asymmetric 0.6B/1.7B Ears -> 4B Cortex) on Modal GPU."""
    import accelerate
    import peft
    import torch
    import transformers

    cleaned_subdir = output_subdir.strip("/")
    if cleaned_subdir in {"stage2b2_unified", "stage2b2_p132_fog_rlvr"}:
        raise ValueError(
            f"Refusing to write Experiment 2.1 outputs into protected subdir '{cleaned_subdir}'."
        )

    t0 = time.perf_counter()
    os.chdir(REMOTE_REPO_PATH)
    if REMOTE_REPO_PATH not in sys.path:
        sys.path.insert(0, REMOTE_REPO_PATH)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is NOT available inside Modal GPU container!")

    device_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    contracts_out = _verify_contracts_in_container()
    print(
        f"[modal-exp21] GPU={device_name} ({vram_gb} GB) | "
        f"torch={torch.__version__} transformers={transformers.__version__} "
        f"peft={peft.__version__} accelerate={accelerate.__version__} | {contracts_out}",
        flush=True,
    )

    runs_vol.reload()
    hf_cache_vol.reload()

    vol_runs = Path(RUNS_VOL_MOUNT)
    stage2b1_adapter_dir = vol_runs / "stage2b1_qwen3_4b_lora" / "adapter"
    a2_lora_adapter_dir = (
        vol_runs / "stage2b2_unified" / "stage2_path_a_baseline_a2_lora" / "a2_lora" / "adapter"
    )
    p132_4b_valve_json = vol_runs / "stage2b2_p132_fog_rlvr" / "rlvr_fog_repo" / "synaptic_valve.json"
    output_root = vol_runs / cleaned_subdir
    output_root.mkdir(parents=True, exist_ok=True)

    for label, req_path, is_dir in (
        ("Stage 2B-1 4B LoRA adapter", stage2b1_adapter_dir, True),
        ("A2-LoRA baseline adapter", a2_lora_adapter_dir, True),
        ("P1.3.2 4B RLVR valve", p132_4b_valve_json, False),
    ):
        ok_exists = req_path.is_dir() if is_dir else req_path.is_file()
        if not ok_exists:
            raise FileNotFoundError(
                f"Required warm-start artifact ({label}) missing on Modal volume '{RUNS_VOL_NAME}': {req_path}"
            )

    import scripts.run_a4_stage2a as s2a_mod
    from scripts.exp21_asymmetric_ear import run_exp21_asymmetric_ear

    stop_hb = threading.Event()

    def _heartbeat() -> None:
        while not stop_hb.wait(60.0):
            try:
                smi = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader",
                    ],
                    text=True,
                ).strip()
            except Exception as exc:
                smi = f"smi_err={exc}"
            print(
                f"[modal-exp21-heartbeat] elapsed={time.perf_counter() - t0:.0f}s | gpu={smi}",
                flush=True,
            )

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()

    orig_run_episode = s2a_mod.run_episode
    eval_ep_counter = [0]

    def _logged_eval_episode(env: Any, backend_obj: Any, cfg: Any) -> dict[str, Any]:
        t_ep = time.perf_counter()
        traj = orig_run_episode(env, backend_obj, cfg)
        eval_ep_counter[0] += 1
        summ = traj.get("episode_summary") or {}
        steps = traj.get("steps") or []
        s_prefill = sum(
            int(((st.get("backend_meta") or {}).get("sensor") or {}).get("prefill_tokens", 0) or 0)
            for st in steps
        )
        s_wall = sum(
            float(((st.get("backend_meta") or {}).get("timing") or {}).get("sensor_wall_seconds", 0.0) or 0.0)
            for st in steps
        )
        p_wall = sum(
            float(((st.get("backend_meta") or {}).get("timing") or {}).get("policy_wall_seconds", 0.0) or 0.0)
            for st in steps
        )
        kv_hits = sum(
            1 for st in steps if ((st.get("backend_meta") or {}).get("sensor") or {}).get("kv_cache_hit")
        )
        latched = max(
            (int(((st.get("backend_meta") or {}).get("latch") or {}).get("latched_count", 0) or 0) for st in steps),
            default=0,
        )
        print(
            f"[exp21-eval #{eval_ep_counter[0]}] seed={cfg.seed} regime={cfg.regime.value} "
            f"snr={cfg.snr_noise_ratio:.2f} pass={summ.get('passed')} "
            f"cm={summ.get('episode_confusion_cell')} pol_tok={summ.get('total_tokens')} "
            f"sens_tok={s_prefill} kv_hits={kv_hits} latched={latched} "
            f"sens_s={s_wall:.2f} pol_s={p_wall:.2f} dt={time.perf_counter() - t_ep:.2f}s",
            flush=True,
        )
        return traj

    def _on_phase_complete(phase_num: int, phase_dir: Path) -> None:
        runs_vol.commit()
        hf_cache_vol.commit()
        print(
            f"[modal-exp21] Phase {phase_num} ({phase_dir.name}) committed to Modal volumes "
            f"(elapsed={time.perf_counter() - t0:.1f}s).",
            flush=True,
        )

    s2a_mod.run_episode = _logged_eval_episode
    try:
        summary = run_exp21_asymmetric_ear(
            output_root=output_root,
            backend="hf",
            policy_model_id=policy_model_id,
            ear_models=ear_models,
            stage2b1_adapter_dir=stage2b1_adapter_dir,
            a2_lora_adapter_dir=a2_lora_adapter_dir,
            p132_4b_valve_json=p132_4b_valve_json,
            spectral_episodes=spectral_episodes,
            canonical_episodes=canonical_episodes,
            ood_episodes=ood_episodes,
            rlvr_epochs=rlvr_epochs,
            rlvr_group_size=rlvr_group_size,
            benchmark_slice_episodes=benchmark_slice_episodes,
            force_rerun=force_rerun,
            seed=seed,
            on_phase_complete=_on_phase_complete,
        )
        metadata: dict[str, Any] = {
            "experiment": "exp21_asymmetric_sensory_ear",
            "provider": "modal",
            "gpu_device": device_name,
            "gpu_vram_gb": vram_gb,
            "policy_model_id": policy_model_id,
            "ear_models": list(ear_models),
            "output_subdir": cleaned_subdir,
            "winning_ear_model_id": summary["winning_ear_model_id"],
            "cleared_phase1_gate": bool(summary["phase1"]["selection"]["cleared_gate"]),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "contracts": contracts_out,
        }
        (output_root / "modal_exp21_metadata.json").write_text(
            json.dumps(metadata, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        runs_vol.commit()
        hf_cache_vol.commit()
        return metadata
    finally:
        s2a_mod.run_episode = orig_run_episode
        stop_hb.set()
        hb_thread.join(timeout=5)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            runs_vol.commit()
            hf_cache_vol.commit()
        except Exception as exc:
            print(f"[modal-exp21] Warning during final volume commit: {exc}", flush=True)


@app.function(
    image=image,
    gpu=P132_GPU_FALLBACK,
    volumes={
        HF_CACHE_MOUNT: hf_cache_vol,
        RUNS_VOL_MOUNT: runs_vol,
    },
    timeout=14400,
    retries=0,
)
def run_exp21b_foveal_cascade_remote(
    *,
    periph_model_id: str = "Qwen/Qwen3-0.6B",
    policy_model_id: str = "Qwen/Qwen3-4B",
    output_subdir: str = DEFAULT_EXP21B_OUTPUT_SUBDIR,
    rlvr_epochs: int = 6,
    rlvr_group_size: int = 8,
    lambda_zoom: float = 0.25,
    canonical_episodes: int = 40,
    ood_episodes: int = 24,
    benchmark_slice_episodes: int = 12,
    force_rerun: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Greenfield Experiment 2.1b (0.6B->4B Anchor-Cached Foveal Cascade) on Modal GPU."""
    import accelerate
    import peft
    import torch
    import transformers

    cleaned_subdir = output_subdir.strip("/")
    if cleaned_subdir in {
        "stage2b2_unified",
        "stage2b2_p132_fog_rlvr",
        "stage2b2_exp21_asymmetric_ear",
    }:
        raise ValueError(
            f"Refusing to write Experiment 2.1b outputs into protected subdir '{cleaned_subdir}'."
        )

    t0 = time.perf_counter()
    os.chdir(REMOTE_REPO_PATH)
    if REMOTE_REPO_PATH not in sys.path:
        sys.path.insert(0, REMOTE_REPO_PATH)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is NOT available inside Modal GPU container!")

    device_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    contracts_out = _verify_contracts_in_container()
    print(
        f"[modal-exp21b] GPU={device_name} ({vram_gb} GB) | "
        f"torch={torch.__version__} transformers={transformers.__version__} "
        f"peft={peft.__version__} accelerate={accelerate.__version__} | {contracts_out}",
        flush=True,
    )

    runs_vol.reload()
    hf_cache_vol.reload()

    vol_runs = Path(RUNS_VOL_MOUNT)
    stage2b1_adapter_dir = vol_runs / "stage2b1_qwen3_4b_lora" / "adapter"
    a2_lora_adapter_dir = (
        vol_runs / "stage2b2_unified" / "stage2_path_a_baseline_a2_lora" / "a2_lora" / "adapter"
    )
    four_b_prior_json = vol_runs / "stage2b1_sft_data" / "positional_prior.json"
    p132_4b_valve_json = vol_runs / "stage2b2_p132_fog_rlvr" / "rlvr_fog_repo" / "synaptic_valve.json"
    exp21_0p6b_prior_json = (
        vol_runs
        / "stage2b2_exp21_asymmetric_ear"
        / "phase1_dual_ear_screening"
        / "qwen3_0p6b"
        / "positional_prior_qwen3_0p6b.json"
    )
    exp21_0p6b_valve_json = (
        vol_runs
        / "stage2b2_exp21_asymmetric_ear"
        / "phase2_winning_ear_rlvr"
        / "rlvr_qwen3_0p6b"
        / "synaptic_valve.json"
    )
    output_root = vol_runs / cleaned_subdir
    output_root.mkdir(parents=True, exist_ok=True)

    for label, req_path, is_dir in (
        ("Stage 2B-1 4B LoRA adapter", stage2b1_adapter_dir, True),
        ("A2-LoRA adapter", a2_lora_adapter_dir, True),
        ("4B positional prior", four_b_prior_json, False),
        ("P1.3.2 4B RLVR valve", p132_4b_valve_json, False),
        ("Exp 2.1 0.6B positional prior", exp21_0p6b_prior_json, False),
        ("Exp 2.1 0.6B RLVR valve", exp21_0p6b_valve_json, False),
    ):
        ok_exists = req_path.is_dir() if is_dir else req_path.is_file()
        if not ok_exists:
            raise FileNotFoundError(
                f"Required warm-start artifact ({label}) missing on Modal volume '{RUNS_VOL_NAME}': {req_path}"
            )

    from scripts.exp21b_foveal_cascade import run_exp21b_foveal_cascade

    stop_hb = threading.Event()

    def _heartbeat() -> None:
        while not stop_hb.wait(60.0):
            try:
                smi = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader",
                    ],
                    text=True,
                ).strip()
            except Exception as exc:
                smi = f"smi_err={exc}"
            print(
                f"[modal-exp21b-heartbeat] elapsed={time.perf_counter() - t0:.0f}s | gpu={smi}",
                flush=True,
            )

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()

    def _on_phase_complete(phase_num: int, phase_dir: Path) -> None:
        runs_vol.commit()
        hf_cache_vol.commit()
        print(
            f"[modal-exp21b] Phase {phase_num} ({phase_dir.name}) committed to Modal volumes "
            f"(elapsed={time.perf_counter() - t0:.1f}s).",
            flush=True,
        )

    try:
        summary = run_exp21b_foveal_cascade(
            output_root=output_root,
            backend="hf",
            periph_model_id=periph_model_id,
            policy_model_id=policy_model_id,
            stage2b1_adapter_dir=stage2b1_adapter_dir,
            a2_lora_adapter_dir=a2_lora_adapter_dir,
            four_b_prior_json=four_b_prior_json,
            p132_4b_valve_json=p132_4b_valve_json,
            exp21_0p6b_prior_json=exp21_0p6b_prior_json,
            exp21_0p6b_valve_json=exp21_0p6b_valve_json,
            rlvr_epochs=rlvr_epochs,
            rlvr_group_size=rlvr_group_size,
            rlvr_lambda_zoom=lambda_zoom,
            canonical_episodes=canonical_episodes,
            ood_episodes=ood_episodes,
            benchmark_slice_episodes=benchmark_slice_episodes,
            force_rerun=force_rerun,
            seed=seed,
            on_phase_complete=_on_phase_complete,
        )
        metadata: dict[str, Any] = {
            "experiment": "exp21b_foveal_cascade",
            "provider": "modal",
            "gpu_device": device_name,
            "gpu_vram_gb": vram_gb,
            "periph_model_id": periph_model_id,
            "policy_model_id": policy_model_id,
            "output_subdir": cleaned_subdir,
            "cascade_best_epoch": int(summary["phase1"]["cascade_rlvr"]["best_epoch"]),
            "solo_conf_best_epoch": int(summary["phase1"]["solo_0p6b_conf_rlvr"]["best_epoch"]),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "contracts": contracts_out,
        }
        (output_root / "modal_exp21b_metadata.json").write_text(
            json.dumps(metadata, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        runs_vol.commit()
        hf_cache_vol.commit()
        return metadata
    finally:
        stop_hb.set()
        hb_thread.join(timeout=5)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            runs_vol.commit()
            hf_cache_vol.commit()
        except Exception as exc:
            print(f"[modal-exp21b] Warning during final volume commit: {exc}", flush=True)


@app.function(
    image=exp22_image,
    gpu=P132_GPU_FALLBACK,
    volumes={
        HF_CACHE_MOUNT: hf_cache_vol,
        RUNS_VOL_MOUNT: runs_vol,
    },
    timeout=14400,
    retries=0,
)
def run_exp22_rcaeval_bitter_lesson_remote(
    *,
    ear_model_id: str = "Qwen/Qwen3-0.6B",
    cortex_model_id: str = "Qwen/Qwen3-4B",
    output_subdir: str = DEFAULT_EXP22_OUTPUT_SUBDIR,
    dataset_cache_subdir: str = DEFAULT_RCAEVAL_CACHE_SUBDIR,
    rlvr_epochs: int = 4,
    rlvr_group_size: int = 4,
    force_rerun: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Greenfield Experiment 2.2 (Bitter-Lesson Baseline on Blind RCAEval RE2/RE3) on Modal GPU."""
    import accelerate
    import pyarrow
    import torch
    import transformers

    cleaned_subdir = output_subdir.strip("/")
    if cleaned_subdir in {
        "stage2b2_unified",
        "stage2b2_p132_fog_rlvr",
        "stage2b2_exp21_asymmetric_ear",
        "stage2b2_exp21b_foveal_cascade",
    }:
        raise ValueError(
            f"Refusing to write Experiment 2.2 outputs into protected subdir '{cleaned_subdir}'."
        )

    t0 = time.perf_counter()
    os.chdir(REMOTE_REPO_PATH)
    if REMOTE_REPO_PATH not in sys.path:
        sys.path.insert(0, REMOTE_REPO_PATH)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is NOT available inside Modal GPU container!")

    device_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    contracts_out = _verify_contracts_in_container()
    print(
        f"[modal-exp22] GPU={device_name} ({vram_gb} GB) | "
        f"torch={torch.__version__} transformers={transformers.__version__} "
        f"accelerate={accelerate.__version__} pyarrow={pyarrow.__version__} | {contracts_out}",
        flush=True,
    )

    runs_vol.reload()
    hf_cache_vol.reload()

    vol_runs = Path(RUNS_VOL_MOUNT)
    output_root = vol_runs / cleaned_subdir
    output_root.mkdir(parents=True, exist_ok=True)
    dataset_cache_dir = vol_runs / dataset_cache_subdir.strip("/")
    dataset_cache_dir.mkdir(parents=True, exist_ok=True)

    from scripts.exp22_rcaeval_bitter_lesson import run_exp22_rcaeval_bitter_lesson

    stop_hb = threading.Event()

    def _heartbeat() -> None:
        while not stop_hb.wait(60.0):
            try:
                smi = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader",
                    ],
                    text=True,
                ).strip()
            except Exception as exc:
                smi = f"smi_err={exc}"
            print(
                f"[modal-exp22-heartbeat] elapsed={time.perf_counter() - t0:.0f}s | gpu={smi}",
                flush=True,
            )

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()

    def _on_phase_complete(phase_num: int, phase_dir: Path) -> None:
        runs_vol.commit()
        hf_cache_vol.commit()
        print(
            f"[modal-exp22] Phase {phase_num} ({phase_dir.name}) committed to Modal volumes "
            f"(elapsed={time.perf_counter() - t0:.1f}s).",
            flush=True,
        )

    try:
        summary = run_exp22_rcaeval_bitter_lesson(
            output_root=output_root,
            dataset_cache_dir=dataset_cache_dir,
            backend="hf",
            ear_model_id=ear_model_id,
            cortex_model_id=cortex_model_id,
            rlvr_epochs=rlvr_epochs,
            rlvr_group_size=rlvr_group_size,
            force_rerun=force_rerun,
            seed=seed,
            on_phase_complete=_on_phase_complete,
        )
        scoreboard = summary["phase4"]["scoreboard"]
        metadata: dict[str, Any] = {
            "experiment": "exp22_rcaeval_bitter_lesson",
            "provider": "modal",
            "gpu_device": device_name,
            "gpu_vram_gb": vram_gb,
            "ear_model_id": ear_model_id,
            "cortex_model_id": cortex_model_id,
            "output_subdir": cleaned_subdir,
            "dataset_cache_subdir": dataset_cache_subdir.strip("/"),
            "arm_d_best_epoch": int(summary["phase2"]["best_epoch"]),
            "overall_ac1": {
                arm: float(scoreboard[arm]["overall"]["AC@1"]) for arm in scoreboard
            },
            "overall_avg5": {
                arm: float(scoreboard[arm]["overall"]["Avg@5"]) for arm in scoreboard
            },
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "contracts": contracts_out,
        }
        (output_root / "modal_exp22_metadata.json").write_text(
            json.dumps(metadata, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        runs_vol.commit()
        hf_cache_vol.commit()
        return metadata
    finally:
        stop_hb.set()
        hb_thread.join(timeout=5)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            runs_vol.commit()
            hf_cache_vol.commit()
        except Exception as exc:
            print(f"[modal-exp22] Warning during final volume commit: {exc}", flush=True)


@app.function(
    image=exp22_image,
    gpu=EXP22B_GPU_FALLBACK,
    volumes={
        HF_CACHE_MOUNT: hf_cache_vol,
        RUNS_VOL_MOUNT: runs_vol,
    },
    timeout=14400,
    retries=0,
)
def run_exp22b_rcaeval_surgical_remote(
    *,
    ear_model_id: str = "Qwen/Qwen3-0.6B",
    cortex_model_id: str = "Qwen/Qwen3-4B",
    output_subdir: str = DEFAULT_EXP22B_OUTPUT_SUBDIR,
    dataset_cache_subdir: str = DEFAULT_RCAEVAL_CACHE_SUBDIR,
    exp22_baseline_subdir: str = DEFAULT_EXP22_OUTPUT_SUBDIR,
    rlvr_epochs: int = 4,
    rlvr_group_size: int = 6,
    rlvr_temperature: float = 0.20,
    force_rerun: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run Greenfield Experiment 2.2b (Surgical Per-Service Hidden+Spectral Gate on RCAEval) on Modal GPU."""
    import accelerate
    import pyarrow
    import torch
    import transformers

    cleaned_subdir = output_subdir.strip("/")
    if cleaned_subdir in {
        "stage2b2_unified",
        "stage2b2_p132_fog_rlvr",
        "stage2b2_exp21_asymmetric_ear",
        "stage2b2_exp21b_foveal_cascade",
        "stage2b2_exp22_rcaeval_bitter_lesson",
    }:
        raise ValueError(
            f"Refusing to write Experiment 2.2b outputs into protected subdir '{cleaned_subdir}'."
        )

    t0 = time.perf_counter()
    os.chdir(REMOTE_REPO_PATH)
    if REMOTE_REPO_PATH not in sys.path:
        sys.path.insert(0, REMOTE_REPO_PATH)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is NOT available inside Modal GPU container!")

    device_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    contracts_out = _verify_contracts_in_container()
    print(
        f"[modal-exp22b] GPU={device_name} ({vram_gb} GB) | "
        f"torch={torch.__version__} transformers={transformers.__version__} "
        f"accelerate={accelerate.__version__} pyarrow={pyarrow.__version__} | {contracts_out}",
        flush=True,
    )

    runs_vol.reload()
    hf_cache_vol.reload()

    vol_runs = Path(RUNS_VOL_MOUNT)
    output_root = vol_runs / cleaned_subdir
    output_root.mkdir(parents=True, exist_ok=True)
    dataset_cache_dir = vol_runs / dataset_cache_subdir.strip("/")
    dataset_cache_dir.mkdir(parents=True, exist_ok=True)
    exp22_baseline_dir = vol_runs / exp22_baseline_subdir.strip("/")

    from scripts.exp22b_rcaeval_surgical import run_exp22b_rcaeval_surgical

    stop_hb = threading.Event()

    def _heartbeat() -> None:
        while not stop_hb.wait(60.0):
            try:
                smi = subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used,memory.total",
                        "--format=csv,noheader",
                    ],
                    text=True,
                ).strip()
            except Exception as exc:
                smi = f"smi_err={exc}"
            print(
                f"[modal-exp22b-heartbeat] elapsed={time.perf_counter() - t0:.0f}s | gpu={smi}",
                flush=True,
            )

    hb_thread = threading.Thread(target=_heartbeat, daemon=True)
    hb_thread.start()

    def _on_phase_complete(phase_num: int, phase_dir: Path) -> None:
        runs_vol.commit()
        hf_cache_vol.commit()
        print(
            f"[modal-exp22b] Phase {phase_num} ({phase_dir.name}) committed to Modal volumes "
            f"(elapsed={time.perf_counter() - t0:.1f}s).",
            flush=True,
        )

    try:
        summary = run_exp22b_rcaeval_surgical(
            output_root=output_root,
            dataset_cache_dir=dataset_cache_dir,
            exp22_baseline_dir=exp22_baseline_dir if exp22_baseline_dir.is_dir() else None,
            backend="hf",
            ear_model_id=ear_model_id,
            cortex_model_id=cortex_model_id,
            rlvr_epochs=rlvr_epochs,
            rlvr_group_size=rlvr_group_size,
            rlvr_temperature=rlvr_temperature,
            force_rerun=force_rerun,
            seed=seed,
            on_phase_complete=_on_phase_complete,
        )
        sb_m1 = summary["phase6"]["scoreboard_logs_traces_only"]
        sb_m2 = summary["phase6"]["scoreboard_full_toolkit"]
        metadata: dict[str, Any] = {
            "experiment": "exp22b_rcaeval_surgical",
            "provider": "modal",
            "gpu_device": device_name,
            "gpu_vram_gb": vram_gb,
            "ear_model_id": ear_model_id,
            "cortex_model_id": cortex_model_id,
            "output_subdir": cleaned_subdir,
            "dataset_cache_subdir": dataset_cache_subdir.strip("/"),
            "exp22_baseline_subdir": exp22_baseline_subdir.strip("/"),
            "arm_d2_best_epoch": int(summary["phase2"]["best_epoch"]),
            "arm_d2_best_det_mrr5": float(summary["phase2"]["best_det_mrr5"]),
            "mode1_overall_avg5": {arm: float(sb_m1[arm]["overall"]["Avg@5"]) for arm in sb_m1},
            "mode2_overall_avg5": {arm: float(sb_m2[arm]["overall"]["Avg@5"]) for arm in sb_m2},
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "contracts": contracts_out,
        }
        (output_root / "modal_exp22b_metadata.json").write_text(
            json.dumps(metadata, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )
        runs_vol.commit()
        hf_cache_vol.commit()
        return metadata
    finally:
        stop_hb.set()
        hb_thread.join(timeout=5)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        try:
            runs_vol.commit()
            hf_cache_vol.commit()
        except Exception as exc:
            print(f"[modal-exp22b] Warning during final volume commit: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Local Helpers: Warm-Start Upload & Artifact Download
# ---------------------------------------------------------------------------


def _remote_volume_paths(volume: modal.Volume, remote_dir: str) -> set[str]:
    try:
        entries = volume.listdir(remote_dir, recursive=True)
    except Exception:
        return set()
    return {str(e.path).lstrip("/") for e in entries}


def upload_stage2b1_warmstart_to_volume(
    *,
    local_runs_dir: Path = REPO_ROOT / "runs",
    volume: modal.Volume = runs_vol,
    force: bool = False,
) -> list[str]:
    """Upload Stage 2B-1 LoRA adapter + positional prior + spectral gate via `batch_upload`."""
    for rel in REQUIRED_2B1_LOCAL_FILES:
        local_p = local_runs_dir / rel
        if not local_p.is_file():
            raise FileNotFoundError(f"Required local Stage 2B-1 warm-start file missing: {local_p}")

    existing_data = _remote_volume_paths(volume, "stage2b1_sft_data")
    existing_adapter = _remote_volume_paths(volume, "stage2b1_qwen3_4b_lora/adapter")

    need_prior = force or ("stage2b1_sft_data/positional_prior.json" not in existing_data)
    need_gate = force or ("stage2b1_sft_data/spectral_gate.json" not in existing_data)
    need_adapter = force or (
        "stage2b1_qwen3_4b_lora/adapter/adapter_config.json" not in existing_adapter
        or not any(
            p.endswith((".safetensors", ".bin")) for p in existing_adapter
        )
    )

    uploaded: list[str] = []
    if not (need_prior or need_gate or need_adapter):
        print(
            f"[modal-upload] Stage 2B-1 warm-start artifacts already present on volume '{RUNS_VOL_NAME}'; skipping upload.",
            flush=True,
        )
        return uploaded

    with volume.batch_upload(force=True) as batch:
        if need_prior:
            src = local_runs_dir / "stage2b1_sft_data" / "positional_prior.json"
            batch.put_file(src, "stage2b1_sft_data/positional_prior.json")
            uploaded.append("stage2b1_sft_data/positional_prior.json")
        if need_gate:
            src = local_runs_dir / "stage2b1_sft_data" / "spectral_gate.json"
            batch.put_file(src, "stage2b1_sft_data/spectral_gate.json")
            uploaded.append("stage2b1_sft_data/spectral_gate.json")
        if need_adapter:
            src_dir = local_runs_dir / "stage2b1_qwen3_4b_lora" / "adapter"
            batch.put_directory(src_dir, "stage2b1_qwen3_4b_lora/adapter")
            uploaded.append("stage2b1_qwen3_4b_lora/adapter/")

    print(
        f"[modal-upload] Uploaded to volume '{RUNS_VOL_NAME}': {uploaded}",
        flush=True,
    )
    return uploaded


def ensure_p132_valve_on_volume(
    *,
    local_runs_dir: Path = REPO_ROOT / "runs",
    volume: modal.Volume = runs_vol,
    force: bool = False,
) -> list[str]:
    """Ensure `stage2b2_p132_fog_rlvr/rlvr_fog_repo/synaptic_valve.json` is present on Modal volume."""
    rel = "stage2b2_p132_fog_rlvr/rlvr_fog_repo/synaptic_valve.json"
    existing = _remote_volume_paths(volume, "stage2b2_p132_fog_rlvr/rlvr_fog_repo")
    if (not force) and (rel in existing):
        print(
            f"[modal-upload] P1.3.2 4B RLVR valve already present on volume '{RUNS_VOL_NAME}'; skipping upload.",
            flush=True,
        )
        return []
    local_p = local_runs_dir / rel
    if not local_p.is_file():
        raise FileNotFoundError(
            f"P1.3.2 4B RLVR valve missing on both Modal volume and local disk: {local_p}"
        )
    with volume.batch_upload(force=True) as batch:
        batch.put_file(local_p, rel)
    print(f"[modal-upload] Uploaded P1.3.2 4B RLVR valve to volume '{RUNS_VOL_NAME}': {rel}", flush=True)
    return [rel]


def ensure_exp21_0p6b_artifacts_on_volume(
    *,
    local_runs_dir: Path = REPO_ROOT / "runs",
    volume: modal.Volume = runs_vol,
    force: bool = False,
) -> list[str]:
    """Ensure Exp 2.1 0.6B prior & RLVR valve exist on Modal volume `memfog-runs`."""
    rels = (
        "stage2b2_exp21_asymmetric_ear/phase1_dual_ear_screening/qwen3_0p6b/positional_prior_qwen3_0p6b.json",
        "stage2b2_exp21_asymmetric_ear/phase2_winning_ear_rlvr/rlvr_qwen3_0p6b/synaptic_valve.json",
    )
    existing = _remote_volume_paths(volume, "stage2b2_exp21_asymmetric_ear")
    missing = [rel for rel in rels if force or (rel not in existing)]
    if not missing:
        print(
            f"[modal-upload] Exp 2.1 0.6B warm-start artifacts already present on volume '{RUNS_VOL_NAME}'; skipping upload.",
            flush=True,
        )
        return []
    for rel in missing:
        local_p = local_runs_dir / rel
        if not local_p.is_file():
            raise FileNotFoundError(
                f"Exp 2.1 0.6B artifact missing on both Modal volume and local disk: {local_p}"
            )
    with volume.batch_upload(force=True) as batch:
        for rel in missing:
            batch.put_file(local_runs_dir / rel, rel)
    print(f"[modal-upload] Uploaded Exp 2.1 0.6B artifacts to volume '{RUNS_VOL_NAME}': {missing}", flush=True)
    return missing


def download_stage2b2_artifacts(
    *,
    output_subdir: str = "stage2b2_unified",
    local_runs_dir: Path = REPO_ROOT / "runs",
) -> Path:
    """Download completed Stage 2B-2 outputs locally via `modal volume get`."""
    local_runs_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "modal",
        "volume",
        "get",
        "--force",
        RUNS_VOL_NAME,
        output_subdir,
        str(local_runs_dir),
    ]
    print(f"[modal-download] Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)
    local_out = local_runs_dir / output_subdir
    print(f"[modal-download] Downloaded Stage 2B-2 artifacts -> {local_out}", flush=True)
    return local_out


# ---------------------------------------------------------------------------
# Local Entrypoint (`modal run scripts/modal_stage2b2.py ...`)
# ---------------------------------------------------------------------------


@app.local_entrypoint()
def main(
    probe_only: bool = False,
    run_stage2b2: bool = False,
    run_p132_fog_rlvr: bool = False,
    run_exp21_asymmetric_ear: bool = False,
    run_exp21b_foveal_cascade: bool = False,
    run_exp22_rcaeval_bitter_lesson: bool = False,
    run_exp22b_rcaeval_surgical: bool = False,
    stages: str = "1,2,3",
    force_rerun: bool = False,
    skip_upload: bool = False,
    skip_download: bool = False,
    output_subdir: str = "",
    lock_file: str = str(DEFAULT_LOCK_PATH),
    model_id: str = "Qwen/Qwen3-4B",
    periph_model_id: str = "Qwen/Qwen3-0.6B",
    ear_models: str = "Qwen/Qwen3-0.6B,Qwen/Qwen3-1.7B",
    spectral_episodes: int = 160,
    canonical_episodes: int = 40,
    ood_episodes: int = 24,
    a2_train_episodes: int = 160,
    a2_val_episodes: int = 20,
    rlvr_epochs: int = 6,
    rlvr_group_size: int = 8,
    exp22_rlvr_epochs: int = 4,
    exp22_rlvr_group_size: int = 4,
    exp22b_rlvr_epochs: int = 4,
    exp22b_rlvr_group_size: int = 6,
    exp22b_rlvr_temperature: float = 0.20,
    lambda_zoom: float = 0.25,
    t111b_slice_episodes: int = 12,
    skip_t111b: bool = False,
) -> None:
    modes_selected = sum(
        bool(flag)
        for flag in (
            probe_only,
            run_stage2b2,
            run_p132_fog_rlvr,
            run_exp21_asymmetric_ear,
            run_exp21b_foveal_cascade,
            run_exp22_rcaeval_bitter_lesson,
            run_exp22b_rcaeval_surgical,
        )
    )
    if modes_selected > 1:
        raise ValueError(
            "Pass strictly ONE mode: --probe-only, --run-stage2b2, --run-p132-fog-rlvr, "
            "--run-exp21-asymmetric-ear, --run-exp21b-foveal-cascade, "
            "--run-exp22-rcaeval-bitter-lesson, or --run-exp22b-rcaeval-surgical."
        )
    if modes_selected == 0:
        raise ValueError(
            "Explicit mode required: pass --probe-only, --run-stage2b2, --run-p132-fog-rlvr, "
            "--run-exp21-asymmetric-ear, --run-exp21b-foveal-cascade, "
            "--run-exp22-rcaeval-bitter-lesson, or --run-exp22b-rcaeval-surgical."
        )

    if probe_only:
        info = probe_gpu.remote()
        print("MODAL_PROBE_OK:" + json.dumps(info, sort_keys=True), flush=True)
        return

    if run_exp22b_rcaeval_surgical:
        resolved_subdir = output_subdir.strip() or DEFAULT_EXP22B_OUTPUT_SUBDIR
        if resolved_subdir.strip("/") in {
            "stage2b2_unified",
            "stage2b2_p132_fog_rlvr",
            "stage2b2_exp21_asymmetric_ear",
            "stage2b2_exp21b_foveal_cascade",
            "stage2b2_exp22_rcaeval_bitter_lesson",
        }:
            raise ValueError(
                f"Refusing to overwrite protected subdir '{resolved_subdir}' in --run-exp22b-rcaeval-surgical mode."
            )
        ok, holder = ensure_provider_lock(
            lock_file,
            "modal",
            metadata={
                "app": APP_NAME,
                "mode": "exp22b_rcaeval_surgical",
                "output_subdir": resolved_subdir,
                "ear_model_id": periph_model_id,
                "cortex_model_id": model_id,
            },
        )
        if not ok:
            raise RuntimeError(
                f"Refusing to start Modal Experiment 2.2b: provider lockfile {lock_file} is already held by "
                f"{json.dumps(holder, sort_keys=True)}"
            )
        print(
            f"[modal-arbiter] Lockfile acquired/verified for Modal Experiment 2.2b: {lock_file}",
            flush=True,
        )

        summary = run_exp22b_rcaeval_surgical_remote.remote(
            ear_model_id=periph_model_id,
            cortex_model_id=model_id,
            output_subdir=resolved_subdir,
            dataset_cache_subdir=DEFAULT_RCAEVAL_CACHE_SUBDIR,
            exp22_baseline_subdir=DEFAULT_EXP22_OUTPUT_SUBDIR,
            rlvr_epochs=exp22b_rlvr_epochs,
            rlvr_group_size=exp22b_rlvr_group_size,
            rlvr_temperature=exp22b_rlvr_temperature,
            force_rerun=force_rerun,
        )
        print("MODAL_EXP22B_SUMMARY:" + json.dumps(summary, sort_keys=True), flush=True)

        if not skip_download:
            download_stage2b2_artifacts(
                output_subdir=resolved_subdir,
                local_runs_dir=REPO_ROOT / "runs",
            )
        return

    if run_exp22_rcaeval_bitter_lesson:
        resolved_subdir = output_subdir.strip() or DEFAULT_EXP22_OUTPUT_SUBDIR
        if resolved_subdir.strip("/") in {
            "stage2b2_unified",
            "stage2b2_p132_fog_rlvr",
            "stage2b2_exp21_asymmetric_ear",
            "stage2b2_exp21b_foveal_cascade",
        }:
            raise ValueError(
                f"Refusing to overwrite protected subdir '{resolved_subdir}' in --run-exp22-rcaeval-bitter-lesson mode."
            )
        ok, holder = ensure_provider_lock(
            lock_file,
            "modal",
            metadata={
                "app": APP_NAME,
                "mode": "exp22_rcaeval_bitter_lesson",
                "output_subdir": resolved_subdir,
                "ear_model_id": periph_model_id,
                "cortex_model_id": model_id,
            },
        )
        if not ok:
            raise RuntimeError(
                f"Refusing to start Modal Experiment 2.2: provider lockfile {lock_file} is already held by "
                f"{json.dumps(holder, sort_keys=True)}"
            )
        print(
            f"[modal-arbiter] Lockfile acquired/verified for Modal Experiment 2.2: {lock_file}",
            flush=True,
        )

        summary = run_exp22_rcaeval_bitter_lesson_remote.remote(
            ear_model_id=periph_model_id,
            cortex_model_id=model_id,
            output_subdir=resolved_subdir,
            dataset_cache_subdir=DEFAULT_RCAEVAL_CACHE_SUBDIR,
            rlvr_epochs=exp22_rlvr_epochs,
            rlvr_group_size=exp22_rlvr_group_size,
            force_rerun=force_rerun,
        )
        print("MODAL_EXP22_SUMMARY:" + json.dumps(summary, sort_keys=True), flush=True)

        if not skip_download:
            download_stage2b2_artifacts(
                output_subdir=resolved_subdir,
                local_runs_dir=REPO_ROOT / "runs",
            )
        return

    if run_exp21b_foveal_cascade:
        resolved_subdir = output_subdir.strip() or DEFAULT_EXP21B_OUTPUT_SUBDIR
        if resolved_subdir.strip("/") in {
            "stage2b2_unified",
            "stage2b2_p132_fog_rlvr",
            "stage2b2_exp21_asymmetric_ear",
        }:
            raise ValueError(
                f"Refusing to overwrite protected subdir '{resolved_subdir}' in --run-exp21b-foveal-cascade mode."
            )
        ok, holder = ensure_provider_lock(
            lock_file,
            "modal",
            metadata={
                "app": APP_NAME,
                "mode": "exp21b_foveal_cascade",
                "output_subdir": resolved_subdir,
                "periph_model_id": periph_model_id,
                "policy_model_id": model_id,
            },
        )
        if not ok:
            raise RuntimeError(
                f"Refusing to start Modal Experiment 2.1b: provider lockfile {lock_file} is already held by "
                f"{json.dumps(holder, sort_keys=True)}"
            )
        print(
            f"[modal-arbiter] Lockfile acquired/verified for Modal Experiment 2.1b: {lock_file}",
            flush=True,
        )

        if not skip_upload:
            upload_stage2b1_warmstart_to_volume(local_runs_dir=REPO_ROOT / "runs", volume=runs_vol)
            ensure_p132_valve_on_volume(local_runs_dir=REPO_ROOT / "runs", volume=runs_vol)
            ensure_exp21_0p6b_artifacts_on_volume(local_runs_dir=REPO_ROOT / "runs", volume=runs_vol)

        summary = run_exp21b_foveal_cascade_remote.remote(
            periph_model_id=periph_model_id,
            policy_model_id=model_id,
            output_subdir=resolved_subdir,
            rlvr_epochs=rlvr_epochs,
            rlvr_group_size=rlvr_group_size,
            lambda_zoom=lambda_zoom,
            canonical_episodes=canonical_episodes,
            ood_episodes=ood_episodes,
            benchmark_slice_episodes=t111b_slice_episodes,
            force_rerun=force_rerun,
        )
        print("MODAL_EXP21B_SUMMARY:" + json.dumps(summary, sort_keys=True), flush=True)

        if not skip_download:
            download_stage2b2_artifacts(
                output_subdir=resolved_subdir,
                local_runs_dir=REPO_ROOT / "runs",
            )
        return

    if run_exp21_asymmetric_ear:
        resolved_subdir = output_subdir.strip() or DEFAULT_EXP21_OUTPUT_SUBDIR
        if resolved_subdir.strip("/") in {"stage2b2_unified", "stage2b2_p132_fog_rlvr"}:
            raise ValueError(
                f"Refusing to overwrite protected subdir '{resolved_subdir}' in --run-exp21-asymmetric-ear mode."
            )
        parsed_ears = tuple(s.strip() for s in str(ear_models).split(",") if s.strip())
        if not parsed_ears:
            raise ValueError("--ear-models must specify at least one HF model ID.")
        ok, holder = ensure_provider_lock(
            lock_file,
            "modal",
            metadata={
                "app": APP_NAME,
                "mode": "exp21_asymmetric_ear",
                "output_subdir": resolved_subdir,
                "ear_models": list(parsed_ears),
            },
        )
        if not ok:
            raise RuntimeError(
                f"Refusing to start Modal Experiment 2.1: provider lockfile {lock_file} is already held by "
                f"{json.dumps(holder, sort_keys=True)}"
            )
        print(
            f"[modal-arbiter] Lockfile acquired/verified for Modal Experiment 2.1: {lock_file}",
            flush=True,
        )

        if not skip_upload:
            upload_stage2b1_warmstart_to_volume(local_runs_dir=REPO_ROOT / "runs", volume=runs_vol)
            ensure_p132_valve_on_volume(local_runs_dir=REPO_ROOT / "runs", volume=runs_vol)

        summary = run_exp21_asymmetric_ear_remote.remote(
            policy_model_id=model_id,
            ear_models=parsed_ears,
            output_subdir=resolved_subdir,
            spectral_episodes=spectral_episodes,
            canonical_episodes=canonical_episodes,
            ood_episodes=ood_episodes,
            rlvr_epochs=rlvr_epochs,
            rlvr_group_size=rlvr_group_size,
            benchmark_slice_episodes=t111b_slice_episodes,
            force_rerun=force_rerun,
        )
        print("MODAL_EXP21_SUMMARY:" + json.dumps(summary, sort_keys=True), flush=True)

        if not skip_download:
            download_stage2b2_artifacts(
                output_subdir=resolved_subdir,
                local_runs_dir=REPO_ROOT / "runs",
            )
        return

    if run_p132_fog_rlvr:
        resolved_subdir = output_subdir.strip() or DEFAULT_P132_OUTPUT_SUBDIR
        if resolved_subdir.strip("/") == "stage2b2_unified":
            raise ValueError(
                "Refusing to overwrite 'stage2b2_unified' in --run-p132-fog-rlvr mode."
            )
        ok, holder = ensure_provider_lock(
            lock_file,
            "modal",
            metadata={"app": APP_NAME, "mode": "p132_fog_rlvr", "output_subdir": resolved_subdir},
        )
        if not ok:
            raise RuntimeError(
                f"Refusing to start Modal P1.3.2 RLVR: provider lockfile {lock_file} is already held by "
                f"{json.dumps(holder, sort_keys=True)}"
            )
        print(f"[modal-arbiter] Lockfile acquired/verified for Modal P1.3.2: {lock_file}", flush=True)

        if not skip_upload:
            upload_stage2b1_warmstart_to_volume(local_runs_dir=REPO_ROOT / "runs", volume=runs_vol)

        summary = run_p132_fog_rlvr_remote.remote(
            model_id=model_id,
            output_subdir=resolved_subdir,
            rlvr_epochs=rlvr_epochs,
            rlvr_group_size=rlvr_group_size,
            canonical_episodes=canonical_episodes,
            ood_episodes=ood_episodes,
            t111b_slice_episodes=t111b_slice_episodes,
            run_t111b_benchmark=not skip_t111b,
        )
        print("MODAL_P132_SUMMARY:" + json.dumps(summary, sort_keys=True), flush=True)

        if not skip_download:
            download_stage2b2_artifacts(
                output_subdir=resolved_subdir,
                local_runs_dir=REPO_ROOT / "runs",
            )
        return

    # Full Stage 2B-2 execution: enforce strict atomic provider lockfile arbitration
    resolved_subdir = output_subdir.strip() or "stage2b2_unified"
    ok, holder = ensure_provider_lock(
        lock_file,
        "modal",
        metadata={"app": APP_NAME, "output_subdir": resolved_subdir},
    )
    if not ok:
        raise RuntimeError(
            f"Refusing to start Modal Stage 2B-2: provider lockfile {lock_file} is already held by "
            f"{json.dumps(holder, sort_keys=True)}"
        )
    print(f"[modal-arbiter] Lockfile acquired/verified for Modal: {lock_file}", flush=True)

    stage_list = _parse_stages_csv(stages)
    if not skip_upload:
        upload_stage2b1_warmstart_to_volume(local_runs_dir=REPO_ROOT / "runs", volume=runs_vol)

    summary = run_stage2b2_remote.remote(
        stages=stage_list,
        force_rerun=force_rerun,
        model_id=model_id,
        output_subdir=resolved_subdir,
        canonical_episodes=canonical_episodes,
        ood_episodes=ood_episodes,
        a2_train_episodes=a2_train_episodes,
        a2_val_episodes=a2_val_episodes,
        rlvr_epochs=rlvr_epochs,
        rlvr_group_size=rlvr_group_size,
    )
    print("MODAL_STAGE2B2_SUMMARY:" + json.dumps(summary, sort_keys=True), flush=True)

    if not skip_download:
        download_stage2b2_artifacts(
            output_subdir=resolved_subdir,
            local_runs_dir=REPO_ROOT / "runs",
        )
