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

# Ordered GPU fallback list with NO region pinning (zero region surcharge)
STAGE2B2_GPU_FALLBACK: list[str] = ["A100-80GB", "RTX-PRO-6000", "H100"]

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

image = (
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
    .add_local_dir(
        str(REPO_ROOT),
        remote_path=REMOTE_REPO_PATH,
        ignore=LOCAL_IMAGE_IGNORE,
    )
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
    stages: str = "1,2,3",
    force_rerun: bool = False,
    skip_upload: bool = False,
    skip_download: bool = False,
    output_subdir: str = "stage2b2_unified",
    lock_file: str = str(DEFAULT_LOCK_PATH),
    model_id: str = "Qwen/Qwen3-4B",
    canonical_episodes: int = 40,
    ood_episodes: int = 24,
    a2_train_episodes: int = 160,
    a2_val_episodes: int = 20,
    rlvr_epochs: int = 6,
    rlvr_group_size: int = 8,
) -> None:
    if probe_only and run_stage2b2:
        raise ValueError("Pass either --probe-only OR --run-stage2b2, not both.")
    if not probe_only and not run_stage2b2:
        raise ValueError(
            "Explicit mode required: pass --probe-only (5s GPU check) or --run-stage2b2 (full run)."
        )

    if probe_only:
        info = probe_gpu.remote()
        print("MODAL_PROBE_OK:" + json.dumps(info, sort_keys=True), flush=True)
        return

    # Full Stage 2B-2 execution: enforce strict atomic provider lockfile arbitration
    ok, holder = ensure_provider_lock(
        lock_file,
        "modal",
        metadata={"app": APP_NAME, "output_subdir": output_subdir},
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
        output_subdir=output_subdir,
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
            output_subdir=output_subdir,
            local_runs_dir=REPO_ROOT / "runs",
        )
