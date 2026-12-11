#!/usr/bin/env python3
"""Exp CL-02 Stage A ($0.00 Local CPU): `evalplus/mbppplus` Canonical Verification & Frozen Split Builder.

Executes strictly on local CPU with ZERO Verda provisioning:
1. Confirms `verda --agent vm list -o json` and `verda --agent volume list -o json` are `[]`.
2. Loads `/home/antigravity/.cache/mbppplus_cl02/data/test-00000-of-00001-d5781c9c51e02795.parquet`
   and `google/gemma-2-9b-it` tokenizer (`local_files_only=True`).
3. Extracts `entry_point`, visible `public_assert` (`test_imports + test_list[0]`), `mbpp_base_script`,
   and `mbpp_plus_script` (`35x` EvalPlus hidden adversarial test suite), verifying `ast.parse(public_assert)`
   and running every `canonical_solution` through both `y_public` and `cl02_ground_truth_eval` (`timeout = 1.5s`).
4. Filters strictly to verified tasks passing `y_public`, `mbpp_base`, and `mbpp_plus` within `1.5s`
   with `n_prompt <= 320` tokens under `google/gemma-2-9b-it` chat template, deduplicating by `entry_point`
   so ZERO tasks share `task_id` or `entry_point` function name.
5. Deterministically partitions `250` verified tasks (`SEED = 20261210`):
   - `Cal_50` (`N_cal = 50`)
   - `Eval_200` (`N_eval = 200`)
   and writes `exp_cl_02_dataset.pt` and `manifest.json`.
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from cl02_ground_truth_eval import evaluate_ground_truth  # noqa: E402
from cl02_scoring import SEED  # noqa: E402
from cl02_sensors import (  # noqa: E402
    build_blind_spec_prompt,
    build_code_initial_prompt,
    extract_public_call_args,
    synthesize_fuzz_probes,
    y_public,
)

MBPP_PARQUET_PATH = Path(
    "/home/antigravity/.cache/mbppplus_cl02/data/test-00000-of-00001-d5781c9c51e02795.parquet"
)
_ENTRY_RE = re.compile(r"assertion\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(\*inp\)")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def unwrap_chat_ids(enc: Any) -> list[int]:
    if isinstance(enc, list):
        return [int(x) for x in enc]
    if isinstance(enc, dict) or hasattr(enc, "keys"):
        return [int(x) for x in enc["input_ids"]]
    if hasattr(enc, "input_ids"):
        return [int(x) for x in enc.input_ids]
    raise TypeError(f"Unsupported chat template output: {type(enc)}")


def verify_zero_verda_resources() -> dict[str, int]:
    vms = json.loads(
        subprocess.check_output(["verda", "--agent", "vm", "list", "-o", "json"], text=True, timeout=15)
    )
    vols = json.loads(
        subprocess.check_output(["verda", "--agent", "volume", "list", "-o", "json"], text=True, timeout=15)
    )
    assert vms == [], f"Expected 0 active Verda VMs during Stage A, found: {vms}"
    assert vols == [], f"Expected 0 active Verda volumes during Stage A, found: {vols}"
    return {"active_vms": 0, "active_volumes": 0}


def main() -> None:
    t0 = time.time()
    verda_zero = verify_zero_verda_resources()
    print(f"[stage_a_cl02] Verda zero-resource check: {verda_zero}")

    assert MBPP_PARQUET_PATH.is_file(), f"Missing MBPP+ parquet at {MBPP_PARQUET_PATH}"
    tok = AutoTokenizer.from_pretrained("google/gemma-2-9b-it", local_files_only=True)
    tbl = pq.read_table(MBPP_PARQUET_PATH)

    total_rows = tbl.num_rows
    verified_by_ep: dict[str, dict[str, Any]] = {}
    rejected_counts = {
        "missing_entry_point": 0,
        "invalid_public_assert_ast": 0,
        "prompt_over_320_tokens": 0,
        "canonical_failed_public_or_plus_1_5s": 0,
        "duplicate_entry_point_name": 0,
    }

    for i in range(total_rows):
        task_id = int(tbl["task_id"][i].as_py())
        raw_docstring = str(tbl["prompt"][i].as_py()).strip()
        canonical_code = str(tbl["code"][i].as_py()).strip()
        test_imports = [str(x).strip() for x in (tbl["test_imports"][i].as_py() or []) if str(x).strip()]
        test_list = [str(x).strip() for x in (tbl["test_list"][i].as_py() or []) if str(x).strip()]
        mbpp_plus_script = str(tbl["test"][i].as_py())

        m_ep = _ENTRY_RE.search(mbpp_plus_script)
        if not m_ep or not test_list:
            rejected_counts["missing_entry_point"] += 1
            continue
        entry_point = m_ep.group(1)

        import_block = ("\n".join(test_imports) + "\n") if test_imports else ""
        public_assert = (import_block + test_list[0]).strip()
        mbpp_base_script = (import_block + "\n".join(test_list)).strip()

        try:
            pub_tree = ast.parse(public_assert)
            has_ep_call = any(
                isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == entry_point
                for n in ast.walk(pub_tree)
            )
            if not has_ep_call:
                rejected_counts["invalid_public_assert_ast"] += 1
                continue
        except SyntaxError:
            rejected_counts["invalid_public_assert_ast"] += 1
            continue

        # Standard EvalPlus visible prompt embedding the single public example assertion
        visible_prompt = f"{raw_docstring}\n\nExample:\n{public_assert}"
        code_user_msg = build_code_initial_prompt(visible_prompt, entry_point, public_assert)
        spec_user_msg = build_blind_spec_prompt(visible_prompt, entry_point)

        code_prompt_ids = unwrap_chat_ids(
            tok.apply_chat_template(
                [{"role": "user", "content": code_user_msg}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        spec_prompt_ids = unwrap_chat_ids(
            tok.apply_chat_template(
                [{"role": "user", "content": spec_user_msg}],
                tokenize=True,
                add_generation_prompt=True,
            )
        )
        if len(code_prompt_ids) > 320:
            rejected_counts["prompt_over_320_tokens"] += 1
            continue

        # Verify canonical_solution passes y_public, mbpp_base, and mbpp_plus within 1.5s
        pub_check = y_public(visible_prompt, entry_point, public_assert, canonical_code)
        gt_check = evaluate_ground_truth(
            canonical_code,
            mbpp_base_script=mbpp_base_script,
            mbpp_plus_script=mbpp_plus_script,
            timeout_sec=1.5,
        )
        if pub_check["public_fail"] or (not gt_check["base_pass"]) or (not gt_check["plus_pass"]):
            rejected_counts["canonical_failed_public_or_plus_1_5s"] += 1
            continue

        if entry_point in verified_by_ep:
            rejected_counts["duplicate_entry_point_name"] += 1
            continue

        has_args, _, probe_codes = synthesize_fuzz_probes(public_assert, entry_point, target_max=10)
        verified_by_ep[entry_point] = {
            "task_id": f"Mbpp/{task_id}",
            "task_id_int": task_id,
            "entry_point": entry_point,
            "prompt": visible_prompt,
            "raw_docstring": raw_docstring,
            "public_assert": public_assert,
            "has_extractable_public_args": bool(has_args),
            "n_fuzz_probes": len(probe_codes),
            "canonical_solution": canonical_code,
            "mbpp_base_script": mbpp_base_script,
            "mbpp_plus_script": mbpp_plus_script,
            "code_prompt_ids": code_prompt_ids,
            "n_prompt_code": len(code_prompt_ids),
            "blind_spec_prompt_ids": spec_prompt_ids,
            "n_prompt_blind_spec": len(spec_prompt_ids),
        }

    verified_pool = sorted(verified_by_ep.values(), key=lambda d: d["task_id_int"])
    print(
        f"[stage_a_cl02] Canonical verification finished in {time.time() - t0:.2f}s | "
        f"Verified unique-entry_point pool = {len(verified_pool)}/{total_rows} | Rejections = {rejected_counts}"
    )
    assert len(verified_pool) >= 250, f"Need >=250 verified tasks, got {len(verified_pool)}"

    rng = random.Random(SEED)
    sampled_250 = rng.sample(verified_pool, 250)
    rng.shuffle(sampled_250)

    cal_50 = sorted(sampled_250[:50], key=lambda d: d["task_id_int"])
    eval_200 = sorted(sampled_250[50:], key=lambda d: d["task_id_int"])
    for d in cal_50:
        d["split"] = "Cal_50"
    for d in eval_200:
        d["split"] = "Eval_200"

    cal_ids = {d["task_id"] for d in cal_50}
    eval_ids = {d["task_id"] for d in eval_200}
    cal_eps = {d["entry_point"] for d in cal_50}
    eval_eps = {d["entry_point"] for d in eval_200}
    assert len(cal_ids & eval_ids) == 0
    assert len(cal_eps & eval_eps) == 0

    bundle_path = EXP_DIR / "exp_cl_02_dataset.pt"
    torch.save(
        {
            "experiment": "Exp_CL_02",
            "seed": SEED,
            "model_id": "google/gemma-2-9b-it",
            "cal_50": cal_50,
            "eval_200": eval_200,
        },
        bundle_path,
    )

    def _summarize_split(items: list[dict[str, Any]]) -> dict[str, Any]:
        np_c = [d["n_prompt_code"] for d in items]
        np_s = [d["n_prompt_blind_spec"] for d in items]
        probes = [d["n_fuzz_probes"] for d in items]
        digest = sha256_bytes(
            "\n".join(f"{d['task_id']}:{d['entry_point']}" for d in items).encode("utf-8")
        )
        return {
            "n_tasks": len(items),
            "n_unique_task_ids": len({d["task_id"] for d in items}),
            "n_unique_entry_points": len({d["entry_point"] for d in items}),
            "extractable_public_args_rate": round(
                float(np.mean([d["has_extractable_public_args"] for d in items])), 6
            ),
            "fuzz_probes_min_med_max": [int(min(probes)), float(np.median(probes)), int(max(probes))],
            "code_prompt_tokens_min_med_max": [int(min(np_c)), float(np.median(np_c)), int(max(np_c))],
            "blind_spec_prompt_tokens_min_med_max": [int(min(np_s)), float(np.median(np_s)), int(max(np_s))],
            "split_manifest_sha256": digest,
        }

    manifest = {
        "experiment": "Exp_CL_02",
        "title": "Kalman-Gain Gated & Metropolis-Accepted Code Repair vs. Matched-Budget MBR-Exec Sampling on evalplus/mbppplus",
        "seed": SEED,
        "model_id": "google/gemma-2-9b-it",
        "source_dataset": "evalplus/mbppplus",
        "source_parquet_path": str(MBPP_PARQUET_PATH),
        "source_parquet_sha256": sha256_file(MBPP_PARQUET_PATH),
        "dataset_bundle_path": str(bundle_path),
        "dataset_bundle_sha256": sha256_file(bundle_path),
        "dataset_bundle_bytes": bundle_path.stat().st_size,
        "canonical_verification_census": {
            "total_parquet_rows": total_rows,
            "verified_unique_pool": len(verified_pool),
            "rejected_counts": rejected_counts,
        },
        "overlap_checks": {
            "Cal_50_vs_Eval_200_task_id_overlap": len(cal_ids & eval_ids),
            "Cal_50_vs_Eval_200_entry_point_overlap": len(cal_eps & eval_eps),
        },
        "splits": {
            "Cal_50": _summarize_split(cal_50),
            "Eval_200": _summarize_split(eval_200),
        },
        "stage_a_verda_check": verda_zero,
        "stage_a_gates": {},
    }
    (EXP_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[stage_a_cl02] Saved exp_cl_02_dataset.pt ({bundle_path.stat().st_size / 1024:.1f} KB) | "
        f"Cal_50={len(cal_50)}, Eval_200={len(eval_200)} | Overlaps: task_id=0, entry_point=0"
    )


if __name__ == "__main__":
    main()
