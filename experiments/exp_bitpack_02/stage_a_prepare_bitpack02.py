#!/usr/bin/env python3
"""Exp BITPACK-02 Stage A ($0.00 Local CPU): 1-to-1 Lock Against Exp BITPACK-01 & Manifest Freeze.

Verifies:
1. Zero Verda GPU/volume spend (`verda --agent vm list -o json == []`, `volume list == []`).
2. HTTP 206 access to `google/gemma-2-9b-it` and `Qwen/Qwen2.5-Coder-7B-Instruct`.
3. 1-to-1 task alignment (`N = 160`, `SEED = 20261216`, `40 x 4` strata) and SHA-256 immutability lock
   against `experiments/exp_bitpack_01/` (`manifest.json`, `compiled_prompts.json`, `per_task_metrics.csv`,
   `results.json`, `report.md`, `exp_bitpack_01_dataset.pt`).
4. Extraction of exact `19` `B-Pass / C-Fail` cliff cohort tasks (confirming `HumanEval/12`, `63`, `74`),
   `11` `C-Pass / B-Fail` tasks, `80` `Syntactic + Lexical` tasks, and `40` `N_sub = 40` anchor tasks.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any
import urllib.request

import torch

SEED = 20261216
REPO_ROOT = Path("/home/antigravity/jkupaswe/fog-trace-gym")
BP1_DIR = REPO_ROOT / "experiments" / "exp_bitpack_01"
EXP_DIR = REPO_ROOT / "experiments" / "exp_bitpack_02"

COMPILER_MODEL_ID = "google/gemma-2-9b-it"
CODER_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"

LOCKED_BP1_FILES: tuple[str, ...] = (
    "manifest.json",
    "compiled_prompts.json",
    "per_task_metrics.csv",
    "results.json",
    "report.md",
    "exp_bitpack_01_dataset.pt",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verda_env_quietly() -> None:
    for p in (
        Path.home() / ".gemini/antigravity/mcp_config.json",
        Path.home() / ".gemini/config/mcp_config.json",
    ):
        if p.is_file():
            cfg = json.loads(p.read_text(encoding="utf-8"))
            for k, v in (cfg.get("mcpServers", {}).get("verda", {}).get("env") or {}).items():
                if v:
                    os.environ[k] = str(v)
            return


def load_hf_token_quietly() -> str:
    env_p = REPO_ROOT / ".env.verda"
    for line in env_p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("export "):
            s = s[7:].strip()
        if s.startswith("HF_TOKEN="):
            return s.split("=", 1)[1].strip().strip("'").strip('"')
    raise RuntimeError("HF_TOKEN not found in .env.verda")


def check_hf_http_206(repo_id: str, filename: str, hf_token: str) -> int:
    url = f"https://huggingface.co/{repo_id}/resolve/main/{filename}"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {hf_token}",
            "Range": "bytes=0-63",
            "User-Agent": "fog-trace-gym-bitpack02/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return int(resp.status)


def main() -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    load_verda_env_quietly()

    vms = json.loads(
        subprocess.check_output(["verda", "--agent", "vm", "list", "-o", "json"], text=True)
    )
    vols = json.loads(
        subprocess.check_output(["verda", "--agent", "volume", "list", "-o", "json"], text=True)
    )
    running = json.loads(
        subprocess.check_output(["verda", "--agent", "cost", "running", "-o", "json"], text=True)
    )
    balance = json.loads(
        subprocess.check_output(["verda", "--agent", "cost", "balance", "-o", "json"], text=True)
    )
    assert vms == [], f"Expected 0 active Verda VMs in Stage A, found: {vms}"
    assert vols == [], f"Expected 0 active Verda volumes in Stage A, found: {vols}"
    assert float(running.get("total", {}).get("hourly", 0.0)) == 0.0

    hf_token = load_hf_token_quietly()
    http_checks = {
        f"{COMPILER_MODEL_ID}/config.json": check_hf_http_206(COMPILER_MODEL_ID, "config.json", hf_token),
        f"{COMPILER_MODEL_ID}/model.safetensors.index.json": check_hf_http_206(
            COMPILER_MODEL_ID, "model.safetensors.index.json", hf_token
        ),
        f"{CODER_MODEL_ID}/config.json": check_hf_http_206(CODER_MODEL_ID, "config.json", hf_token),
        f"{CODER_MODEL_ID}/model.safetensors.index.json": check_hf_http_206(
            CODER_MODEL_ID, "model.safetensors.index.json", hf_token
        ),
    }
    for key, code in http_checks.items():
        assert code in (200, 206), f"HF preflight failed for {key}: HTTP {code}"

    # Compute immutable SHA-256 lock on exp_bitpack_01
    bp1_hashes: dict[str, dict[str, Any]] = {}
    for fname in LOCKED_BP1_FILES:
        fpath = BP1_DIR / fname
        assert fpath.is_file(), f"Missing required Exp BITPACK-01 artifact: {fpath}"
        bp1_hashes[fname] = {
            "size_bytes": fpath.stat().st_size,
            "sha256": sha256_file(fpath),
        }

    bundle = torch.load(BP1_DIR / "exp_bitpack_01_dataset.pt", weights_only=False)
    tasks: list[dict[str, Any]] = bundle["tasks"]
    cp1 = json.loads((BP1_DIR / "compiled_prompts.json").read_text(encoding="utf-8"))
    cp_items = cp1["items"]
    with (BP1_DIR / "per_task_metrics.csv").open("r", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))

    assert len(tasks) == 160 and len(cp_items) == 160 and len(csv_rows) == 160

    strata_counts: dict[str, int] = {}
    cliff_19_b_pass_c_fail: list[dict[str, Any]] = []
    c_pass_b_fail_11: list[str] = []
    syn_lex_80_ids: list[str] = []
    sub40_anchor_ids: list[str] = []

    for idx in range(160):
        t = tasks[idx]
        ci = cp_items[idx]
        cr = csv_rows[idx]
        assert t["task_id"] == ci["task_id"] == cr["task_id"], f"Task ID mismatch at {idx}"
        assert t["entry_point"] == ci["entry_point"] == cr["entry_point"]
        cls = t["assigned_ambiguity_class"]
        strata_counts[cls] = strata_counts.get(cls, 0) + 1
        if cls in ("lexical", "syntactic"):
            syn_lex_80_ids.append(t["task_id"])
        if bool(t.get("is_code_only_isolation_sub40")):
            sub40_anchor_ids.append(t["task_id"])

        b_p = int(cr["armB_plus_pass1"])
        c_p = int(cr["armC_plus_pass1"])
        if b_p == 1 and c_p == 0:
            cliff_19_b_pass_c_fail.append(
                {
                    "index": idx,
                    "task_id": t["task_id"],
                    "entry_point": t["entry_point"],
                    "ambiguity_class": cls,
                    "arm0_plus_pass1": int(cr["arm0_plus_pass1"]),
                    "armB_L_tok": int(cr["armB_L_tok"]),
                    "armC_L_tok": int(cr["armC_L_tok"]),
                }
            )
        elif c_p == 1 and b_p == 0:
            c_pass_b_fail_11.append(t["task_id"])

    assert strata_counts == {"lexical": 40, "syntactic": 40, "semantic": 40, "vagueness": 40}
    assert len(syn_lex_80_ids) == 80
    assert len(sub40_anchor_ids) == 40
    assert len(cliff_19_b_pass_c_fail) == 19, f"Expected 19 cliff tasks, found {len(cliff_19_b_pass_c_fail)}"
    cliff_id_set = {x["task_id"] for x in cliff_19_b_pass_c_fail}
    for expected_tid in ("HumanEval/12", "HumanEval/63", "HumanEval/74"):
        assert expected_tid in cliff_id_set, f"Expected cliff diagnostic {expected_tid} in cliff_19"

    manifest = {
        "experiment": "Exp_BITPACK_02",
        "title": "Orthogonal 5-Slot CAD Flange Specs vs. Rate-Matched Dense Prose, 1-Sentence Bottlenecked Specs, and Verbose Stakeholder Prose",
        "seed": SEED,
        "compiler_model_id": COMPILER_MODEL_ID,
        "coder_model_id": CODER_MODEL_ID,
        "n_tasks": 160,
        "strata_counts": strata_counts,
        "n_syntactic_plus_lexical": len(syn_lex_80_ids),
        "n_sub40_same_gpu_anchor": len(sub40_anchor_ids),
        "stage_a_verda_preflight": {
            "active_vms": vms,
            "active_volumes": vols,
            "running_hourly_usd": 0.0,
            "balance_usd": balance.get("amount"),
            "hf_http_206_checks": http_checks,
        },
        "exp_bitpack_01_immutability_lock": bp1_hashes,
        "cohorts": {
            "cliff_19_b_pass_c_fail": cliff_19_b_pass_c_fail,
            "c_pass_b_fail_11_task_ids": c_pass_b_fail_11,
            "syntactic_lexical_80_task_ids": syn_lex_80_ids,
            "sub40_same_gpu_anchor_task_ids": sub40_anchor_ids,
        },
        "stage_a_gates": {
            "all_passed": False,
        },
    }
    (EXP_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Stage A Prepare OK] Locked 160 tasks (40x4 strata), 19 B-Pass/C-Fail cliff tasks, "
        f"80 Syntactic+Lexical tasks, 0 Verda VMs/volumes, balance=${balance.get('amount')}."
    )


if __name__ == "__main__":
    main()
