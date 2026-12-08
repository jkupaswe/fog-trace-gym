"""Unit tests for Modal 1.x Stage 2B-2 runner, atomic lock arbiter, and .gitignore safety."""

from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from a4_memory.provider_lock import (
    ensure_provider_lock,
    read_provider_lock,
    try_claim_provider_lock,
)
from scripts.run_stage2b2_unified import run_stage2b2_unified

REPO_ROOT = Path(__file__).resolve().parents[1]
MODAL_SCRIPT = REPO_ROOT / "scripts" / "modal_stage2b2.py"


def _find_python_with_modal() -> str | None:
    if importlib.util.find_spec("modal") is not None:
        return sys.executable
    for candidate in (shutil.which("python3"), "/opt/pyenv/shims/python3"):
        if not candidate:
            continue
        res = subprocess.run(
            [candidate, "-c", "import modal"],
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            return candidate
    return None


def test_modal_stage2b2_syntax_and_imports_cleanly_without_credentials() -> None:
    """`scripts/modal_stage2b2.py` must parse cleanly and import with zero active Modal credentials."""
    src = MODAL_SCRIPT.read_text(encoding="utf-8")
    ast.parse(src, filename=str(MODAL_SCRIPT))

    py = _find_python_with_modal()
    if py is None:
        # Fallback structural check when Modal is not installed in an isolated test venv
        assert 'APP_NAME = "memfog-stage2b2"' in src
        assert '["A100-80GB", "RTX-PRO-6000", "H100"]' in src
        assert '".modal.toml"' in src
        return

    clean_env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("MODAL_TOKEN") and k != "MODAL_PROFILE"
    }
    clean_env["PYTHONPATH"] = str(REPO_ROOT)
    code = """
import json
from scripts import modal_stage2b2 as m
assert m.APP_NAME == "memfog-stage2b2"
assert m.STAGE2B2_GPU_FALLBACK == ["A100-80GB", "RTX-PRO-6000", "H100"]
assert m.P132_GPU_FALLBACK == ["RTX-PRO-6000", "A100-80GB", "H100"]
assert m.EXP22B_GPU_FALLBACK == ["A100-80GB", "RTX-PRO-6000", "H100"]
assert m.DEFAULT_P132_OUTPUT_SUBDIR == "stage2b2_p132_fog_rlvr"
assert m.DEFAULT_EXP21_OUTPUT_SUBDIR == "stage2b2_exp21_asymmetric_ear"
assert m.DEFAULT_EXP21B_OUTPUT_SUBDIR == "stage2b2_exp21b_foveal_cascade"
assert m.DEFAULT_EXP22_OUTPUT_SUBDIR == "stage2b2_exp22_rcaeval_bitter_lesson"
assert m.DEFAULT_EXP22B_OUTPUT_SUBDIR == "stage2b2_exp22b_rcaeval_surgical"
assert m.DEFAULT_RCAEVAL_CACHE_SUBDIR == "datasets/rcaeval_cache"
assert m.HF_CACHE_VOL_NAME == "memfog-hf-cache"
assert m.RUNS_VOL_NAME == "memfog-runs"
assert m.HF_CACHE_MOUNT == "/cache/huggingface"
assert m.RUNS_VOL_MOUNT == "/vol/runs"
for pat in (".modal.toml", ".git", "runs", "scratch"):
    assert pat in m.LOCAL_IMAGE_IGNORE, f"missing {pat} in LOCAL_IMAGE_IGNORE"
assert m.probe_gpu is not None
assert m.run_stage2b2_remote is not None
assert m.run_p132_fog_rlvr_remote is not None
assert m.run_exp21_asymmetric_ear_remote is not None
assert m.run_exp21b_foveal_cascade_remote is not None
assert m.run_exp22_rcaeval_bitter_lesson_remote is not None
assert m.run_exp22b_rcaeval_surgical_remote is not None
assert m._parse_stages_csv("1,2,3") == [1, 2, 3]
assert m._parse_stages_csv(" 2, 3, 2 ") == [2, 3]
print(json.dumps({"ok": True}))
"""
    res = subprocess.run(
        [py, "-c", code],
        cwd=str(REPO_ROOT),
        env=clean_env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(res.stdout.strip())["ok"] is True


def test_gitignore_excludes_modal_secrets_and_scratch() -> None:
    """Ensure `.modal.toml` and `scratch/` are ignored by git so secrets/locks are never committed."""
    gitignore_lines = {
        ln.strip()
        for ln in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    }
    assert ".modal.toml" in gitignore_lines
    assert "scratch/" in gitignore_lines


def test_atomic_provider_lock_exclusivity_and_concurrency(tmp_path: Path) -> None:
    """`O_CREAT | O_EXCL` lockfile guarantees strictly one provider claims Stage 2B-2."""
    lock_path = tmp_path / "scratch" / "stage2b2_provider.lock"
    assert read_provider_lock(lock_path) is None

    def _race(provider: str) -> tuple[bool, dict]:
        return try_claim_provider_lock(lock_path, provider, metadata={"slot": provider})

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_race, ["modal", "colab", "modal", "colab", "modal", "colab"]))

    winners = [res for res in results if res[0]]
    losers = [res for res in results if not res[0]]
    assert len(winners) == 1
    assert len(losers) == 5

    winner_provider = winners[0][1]["provider"]
    assert winner_provider in {"modal", "colab"}
    on_disk = json.loads(lock_path.read_text(encoding="utf-8"))
    assert on_disk["provider"] == winner_provider

    # ensure_provider_lock allows the winning provider, rejects the competing provider
    ok_same, _ = ensure_provider_lock(lock_path, winner_provider)
    assert ok_same is True
    other = "colab" if winner_provider == "modal" else "modal"
    ok_other, holder = ensure_provider_lock(lock_path, other)
    assert ok_other is False
    assert holder["provider"] == winner_provider


def test_unified_runner_on_stage_complete_callback(tmp_path: Path) -> None:
    """Verify `on_stage_complete` fires after each completed stage (used for Modal Volume commits)."""
    committed: list[tuple[int, str]] = []

    def _on_complete(stage_num: int, stage_dir: Path) -> None:
        assert (stage_dir / "done.marker").is_file()
        committed.append((stage_num, stage_dir.name))

    run_stage2b2_unified(
        output_root=tmp_path / "unified",
        backend="mock",
        stage2b1_adapter_dir=None,
        stage2b1_data_dir=None,
        stages=(1,),
        canonical_episodes=2,
        ood_episodes=2,
        on_stage_complete=_on_complete,
    )
    assert committed == [(1, "stage1_kv_and_spectral_eval")]
