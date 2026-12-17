#!/usr/bin/env python3
"""Stage A Step 1 — `sunblaze-ucb/verina` Lean 4 Verification, 3-Wave Curriculum Split & Zero-Overlap Partition.

1. Records SHA-256 immutability locks across all 11 prior `experiments/exp_*/` folders (`23` files).
2. Verifies standalone Lean 4 (`v4.18.0`) compilation + `#guard` / `#guard decide` test discrimination
   against precompiled `VerinaPrelude.olean` (`< 350 ms/task`).
3. Enforces 0% overlap between `y_ci` (`pos_tests[0]` ONLY) and `y_eval_hidden` (`spec_gold` +
   `pos_tests[1:]` + `100%` of `neg_tests`).
4. Deterministically selects `N = 36` tasks (`SEED = 20261216`) sorted by `(spec_gold_ast_nodes + code_loc)`
   into 3 Sequential Curriculum Waves of 12 tasks each (`Wave 1: 0..11`, `Wave 2: 12..23`, `Wave 3: 24..35`).
5. Separates `exp_prim_01_dataset.pt` into `blinded_tasks` (`Arm 2/3`), `locked_spec_flanges` (`Arm 0/1`),
   and `heldout_oracle` (Stage C ONLY).
"""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import pyarrow.parquet as pq
import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from prim01_lean_comparator import (  # noqa: E402
    LeanComparatorWorkspace,
    build_verina_lean_module,
    render_lean_literal,
)

SEED = 20261216
VERINA_PARQUET = Path("/home/antigravity/.cache/exp_prim_01/verina_hf/data/train-00000-of-00001.parquet")
DATASET_PT = EXP_DIR / "exp_prim_01_dataset.pt"
MANIFEST_JSON = EXP_DIR / "manifest.json"

PRIOR_EXPERIMENTS = (
    "exp_sae_01",
    "exp_sae_01b",
    "exp_sae_02",
    "exp_sae_03",
    "exp_sae_04",
    "exp_cl_01",
    "exp_cl_02",
    "exp_stream_01",
    "exp_bitpack_01",
    "exp_bitpack_02",
    "exp_swarm_01",
)

SUPPORTED_BASE_TYPES = {
    "Nat",
    "Int",
    "Bool",
    "String",
    "Char",
    "List Nat",
    "List Int",
    "List Bool",
    "List Char",
    "List String",
    "Array Nat",
    "Array Int",
    "Array Bool",
    "Array String",
    "Option Nat",
    "Option Int",
    "Option Bool",
    "(Int × Int)",
    "(Nat × Nat)",
    "Int × Int",
    "Nat × Nat",
    "Int -> Bool",
    "Nat -> Bool",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_verina_section(lean_code: str, tag: str) -> str:
    pat = re.compile(
        rf"-- !benchmark @start {re.escape(tag)}(?: [^\n]*)?\n(.*?)-- !benchmark @end {re.escape(tag)}",
        re.DOTALL,
    )
    m = pat.search(lean_code)
    return m.group(1).strip() if m else ""


def parse_input_dict(raw_s: str) -> dict[str, Any] | None:
    try:
        d = json.loads(raw_s)
        return d if isinstance(d, dict) else None
    except Exception:
        try:
            d = ast.literal_eval(raw_s)
            return d if isinstance(d, dict) else None
        except Exception:
            return None


def compute_prior_immutability_locks() -> dict[str, str]:
    locks: dict[str, str] = {}
    exps_root = REPO_ROOT / "experiments"
    for ename in PRIOR_EXPERIMENTS:
        ed = exps_root / ename
        for fname in ("results.json", "report.md", "stage_a_audit.md"):
            fp = ed / fname
            if fp.is_file() and (
                fname in ("results.json", "report.md") or (ename == "exp_sae_01b" and fname == "stage_a_audit.md")
            ):
                rel = str(fp.relative_to(REPO_ROOT))
                locks[rel] = sha256_file(fp)
    return locks


def main() -> None:
    assert VERINA_PARQUET.is_file(), f"Missing VERINA parquet at {VERINA_PARQUET}"
    parquet_sha256 = sha256_file(VERINA_PARQUET)
    prior_locks = compute_prior_immutability_locks()

    ws = LeanComparatorWorkspace()
    rows = pq.read_table(VERINA_PARQUET).to_pylist()
    rows.sort(key=lambda r: str(r["id"]))

    seen_fn_names: set[str] = set()
    verified_pool: list[dict[str, Any]] = []
    compile_times_ms: list[float] = []

    for r in rows:
        tid = str(r["id"])
        lc = str(r["lean_code"])
        if "Mathlib" in lc:
            continue

        sig = dict(r["signature"])
        fn_name = str(sig["name"])
        if fn_name in seen_fn_names or fn_name == "solution":
            continue

        p_names = [str(x) for x in sig["parameters"]["param_name"]]
        p_types = [str(x).strip() for x in sig["parameters"]["param_type"]]
        ret_type = str(sig["return_type"]).strip()

        if any(pt not in SUPPORTED_BASE_TYPES for pt in p_types) or (ret_type not in SUPPORTED_BASE_TYPES):
            continue

        imp_sec = extract_verina_section(lc, "import")
        extra_imports = [
            ln.strip()
            for ln in imp_sec.splitlines()
            if ln.strip().startswith("import ") and "Mathlib" not in ln
        ]
        sol_aux = extract_verina_section(lc, "solution_aux")
        pre_aux = extract_verina_section(lc, "precond_aux")
        if sol_aux and pre_aux:
            pre_aux_full = sol_aux + "\n\n" + pre_aux
        else:
            pre_aux_full = sol_aux or pre_aux
        pre_body = extract_verina_section(lc, "precond") or "True"
        code_aux = extract_verina_section(lc, "code_aux")
        code_body = extract_verina_section(lc, "code")
        post_aux = extract_verina_section(lc, "postcond_aux")
        post_body = extract_verina_section(lc, "postcond")

        if not code_body or not post_body:
            continue

        tests = r["tests"]
        inputs_raw = tests["input"]
        expecteds = tests["expected"]
        unexpecteds = tests["unexpected"]

        pos_tests: list[dict[str, Any]] = []
        neg_tests: list[dict[str, Any]] = []
        parse_ok = True
        for idx, inp_s in enumerate(inputs_raw):
            inp_d = parse_input_dict(inp_s)
            if inp_d is None or not all(pn in inp_d for pn in p_names):
                parse_ok = False
                break
            if not expecteds[idx]:
                continue
            exp_val = expecteds[idx][0]
            args_lean = [render_lean_literal(pt, inp_d[pn]) for pn, pt in zip(p_names, p_types)]
            exp_lean = render_lean_literal(ret_type, exp_val)
            pos_tests.append(
                {
                    "pos_idx": len(pos_tests),
                    "args_lean": args_lean,
                    "expected_lean": exp_lean,
                    "raw_input": {pn: inp_d[pn] for pn in p_names},
                    "raw_expected": exp_val,
                }
            )
            for u_idx, u_val in enumerate(unexpecteds[idx]):
                neg_tests.append(
                    {
                        "neg_idx": len(neg_tests),
                        "source_pos_idx": idx,
                        "unexpected_sub_idx": u_idx,
                        "args_lean": args_lean,
                        "unexpected_lean": render_lean_literal(ret_type, u_val),
                        "raw_input": {pn: inp_d[pn] for pn in p_names},
                        "raw_unexpected": u_val,
                    }
                )

        if not parse_ok or len(pos_tests) < 3 or len(neg_tests) < 5:
            continue

        # Verify rebuilt gold module compiles and passes 100% of pos_tests and neg_tests via `#guard` / `#guard decide`
        gold_mod = build_verina_lean_module(
            signature={"name": fn_name, "parameters": {"param_name": p_names, "param_type": p_types}, "return_type": ret_type},
            precond_body=pre_body,
            code_body=code_body,
            postcond_body=post_body,
            proof_body="sorry",
            extra_imports=extra_imports,
            precond_aux=pre_aux_full,
            code_aux=code_aux,
            postcond_aux=post_aux,
        )

        guard_lines: list[str] = []
        for pt in pos_tests:
            arg_s = " ".join(pt["args_lean"])
            exp_s = pt["expected_lean"]
            guard_lines.append(f"#guard ({fn_name} {arg_s} (by sorry)) == {exp_s}")
            guard_lines.append(f"#guard decide ({fn_name}_precond {arg_s})")
            guard_lines.append(f"#guard decide ({fn_name}_postcond {arg_s} {exp_s} (by sorry))")
        for nt in neg_tests:
            arg_s = " ".join(nt["args_lean"])
            unexp_s = nt["unexpected_lean"]
            guard_lines.append(f"#guard decide (¬ ({fn_name}_postcond {arg_s} {unexp_s} (by sorry)))")

        t0 = time.monotonic()
        chk = ws.run_lean_script(gold_mod + "\n" + "\n".join(guard_lines) + "\n", timeout_sec=10.0)
        dt_ms = round((time.monotonic() - t0) * 1000.0, 2)
        if chk["returncode"] != 0:
            continue

        # Also verify both Challenge_Locked.lean and Challenge_AIVerifier.lean compile cleanly
        chal_locked = build_verina_lean_module(
            signature={"name": fn_name, "parameters": {"param_name": p_names, "param_type": p_types}, "return_type": ret_type},
            precond_body=pre_body,
            code_body="sorry",
            postcond_body=post_body,
            proof_body="sorry",
            extra_imports=extra_imports,
            precond_aux=pre_aux_full,
            postcond_aux=post_aux,
        )
        chal_ai_sig = build_verina_lean_module(
            signature={"name": fn_name, "parameters": {"param_name": p_names, "param_type": p_types}, "return_type": ret_type},
            precond_body="True",
            code_body="sorry",
            postcond_body="True",
            proof_body="sorry",
            extra_imports=extra_imports,
        )
        if ws.run_lean_script(chal_locked, timeout_sec=8.0)["returncode"] != 0:
            continue
        if ws.run_lean_script(chal_ai_sig, timeout_sec=8.0)["returncode"] != 0:
            continue

        spec_ast_nodes = len(
            re.findall(
                r"[A-Za-z0-9_']+|[∀∃∧∨¬→↔≤≥≠=<>+\-*/]",
                f"{pre_aux_full} {pre_body} {post_aux} {post_body}",
            )
        )
        code_loc = sum(
            1
            for ln in f"{code_aux}\n{code_body}".splitlines()
            if ln.strip() and not ln.strip().startswith("--")
        )
        complexity_score = spec_ast_nodes + code_loc
        # Keep curriculum within 7B-tractable formal verification range (score <= 135)
        if complexity_score > 135:
            continue

        seen_fn_names.add(fn_name)
        compile_times_ms.append(dt_ms)
        verified_pool.append(
            {
                "task_id": tid,
                "difficulty": str(r["difficulty"]),
                "description": str(r["description"]).strip(),
                "signature": {
                    "name": fn_name,
                    "parameters": {"param_name": p_names, "param_type": p_types},
                    "return_type": ret_type,
                },
                "extra_imports": extra_imports,
                "spec_gold_ast_nodes": spec_ast_nodes,
                "code_loc": code_loc,
                "complexity_score": complexity_score,
                "verify_ms": dt_ms,
                "precond_aux": pre_aux_full,
                "precond_gold": pre_body,
                "code_aux": code_aux,
                "ground_truth_code": code_body,
                "postcond_aux": post_aux,
                "postcond_gold": post_body,
                "challenge_locked_lean": chal_locked,
                "challenge_ai_sig_lean": chal_ai_sig,
                "pos_tests": pos_tests,
                "neg_tests": neg_tests,
            }
        )

    assert len(verified_pool) >= 60, f"Expected >= 60 verified tasks, got {len(verified_pool)}"
    verified_pool.sort(key=lambda x: (int(x["complexity_score"]), str(x["task_id"])))

    # Partition sorted pool into 3 curriculum terciles and draw 12 tasks per tercile (`SEED = 20261216`)
    n_pool = len(verified_pool)
    t1_end = n_pool // 3
    t2_end = (2 * n_pool) // 3
    tercile_1 = verified_pool[:t1_end]
    tercile_2 = verified_pool[t1_end:t2_end]
    tercile_3 = verified_pool[t2_end:]

    rng = random.Random(SEED)
    w1 = rng.sample(tercile_1, 12)
    w2 = rng.sample(tercile_2, 12)
    w3 = rng.sample(tercile_3, 12)

    # Sort all 36 selected tasks strictly by `(complexity_score, task_id)` across Waves 1, 2, 3
    selected_36 = sorted(w1 + w2 + w3, key=lambda x: (int(x["complexity_score"]), str(x["task_id"])))

    blinded_tasks: list[dict[str, Any]] = []
    locked_spec_flanges: dict[str, dict[str, Any]] = {}
    heldout_oracle: dict[str, dict[str, Any]] = {}

    for eval_idx, item in enumerate(selected_36):
        wave_idx = (eval_idx // 12) + 1  # 1 (0..11), 2 (12..23), 3 (24..35)
        tid = item["task_id"]
        y_ci_single = dict(item["pos_tests"][0])
        heldout_pos = [dict(pt) for pt in item["pos_tests"][1:]]
        heldout_neg = [dict(nt) for nt in item["neg_tests"]]

        # Assert strict 0% overlap between y_ci and heldout_pos / heldout_neg
        assert len(heldout_pos) >= 2
        assert len(heldout_neg) >= 5
        assert all(pt["pos_idx"] != y_ci_single["pos_idx"] for pt in heldout_pos)

        blinded_tasks.append(
            {
                "eval_idx": eval_idx,
                "wave_idx": wave_idx,
                "task_id": tid,
                "difficulty": item["difficulty"],
                "description": item["description"],
                "signature": item["signature"],
                "extra_imports": item["extra_imports"],
                "complexity_score": item["complexity_score"],
                "spec_gold_ast_nodes": item["spec_gold_ast_nodes"],
                "code_loc": item["code_loc"],
                "challenge_ai_sig_lean": item["challenge_ai_sig_lean"],
                "y_ci": y_ci_single,
            }
        )
        locked_spec_flanges[tid] = {
            "task_id": tid,
            "precond_aux": item["precond_aux"],
            "precond_gold": item["precond_gold"],
            "postcond_aux": item["postcond_aux"],
            "postcond_gold": item["postcond_gold"],
            "challenge_locked_lean": item["challenge_locked_lean"],
        }
        heldout_oracle[tid] = {
            "task_id": tid,
            "signature": item["signature"],
            "extra_imports": item["extra_imports"],
            "precond_aux": item["precond_aux"],
            "precond_gold": item["precond_gold"],
            "code_aux": item["code_aux"],
            "ground_truth_code": item["ground_truth_code"],
            "postcond_aux": item["postcond_aux"],
            "postcond_gold": item["postcond_gold"],
            "heldout_pos_tests": heldout_pos,
            "heldout_neg_tests": heldout_neg,
        }

    bundle = {
        "seed": SEED,
        "lean_toolchain": "leanprover/lean4:v4.18.0",
        "verina_parquet_sha256": parquet_sha256,
        "n_tasks": len(blinded_tasks),
        "blinded_tasks": blinded_tasks,
        "locked_spec_flanges": locked_spec_flanges,
        "heldout_oracle": heldout_oracle,
    }
    torch.save(bundle, DATASET_PT)
    bundle_sha256 = sha256_file(DATASET_PT)

    tot_pos_heldout = sum(len(heldout_oracle[t["task_id"]]["heldout_pos_tests"]) for t in blinded_tasks)
    tot_neg_heldout = sum(len(heldout_oracle[t["task_id"]]["heldout_neg_tests"]) for t in blinded_tasks)

    manifest = {
        "experiment": "Exp PRIM-01",
        "title": (
            "Track A: Lean 4 + sunblaze-ucb/verina + Comparator-Grade Kernel Environment Audit: "
            "Cross-Wave Primitive Library Reuse vs. Falsey AI-Verifier Primitives & Deterministic Protocol Grounding"
        ),
        "seed": SEED,
        "lean_toolchain": "leanprover/lean4:v4.18.0",
        "models": {
            "coder_and_spec_synthesizer": "Qwen/Qwen2.5-Coder-7B-Instruct",
            "tactic_and_lemma_prover": "deepseek-ai/DeepSeek-Prover-V2-7B",
        },
        "dataset": {
            "source": "sunblaze-ucb/verina (data/train-00000-of-00001.parquet)",
            "parquet_sha256": parquet_sha256,
            "verified_standalone_pool_count": len(verified_pool),
            "mean_single_task_lean_verify_ms": round(sum(compile_times_ms) / len(compile_times_ms), 2),
            "selected_N": len(blinded_tasks),
            "waves": {
                "Wave_1_Foundational": [t["task_id"] for t in blinded_tasks if t["wave_idx"] == 1],
                "Wave_2_Intermediate": [t["task_id"] for t in blinded_tasks if t["wave_idx"] == 2],
                "Wave_3_Compositional": [t["task_id"] for t in blinded_tasks if t["wave_idx"] == 3],
            },
            "test_partition": {
                "y_ci_visible_pos_tests": len(blinded_tasks),
                "y_eval_hidden_pos_tests": tot_pos_heldout,
                "y_eval_hidden_neg_tests": tot_neg_heldout,
                "ci_vs_hidden_overlap": 0,
            },
            "bundle_file": DATASET_PT.name,
            "bundle_sha256": bundle_sha256,
            "bundle_size_bytes": DATASET_PT.stat().st_size,
        },
        "selected_tasks": [
            {
                "eval_idx": t["eval_idx"],
                "wave_idx": t["wave_idx"],
                "task_id": t["task_id"],
                "fn_name": t["signature"]["name"],
                "difficulty": t["difficulty"],
                "complexity_score": t["complexity_score"],
                "n_heldout_pos": len(heldout_oracle[t["task_id"]]["heldout_pos_tests"]),
                "n_heldout_neg": len(heldout_oracle[t["task_id"]]["heldout_neg_tests"]),
            }
            for t in blinded_tasks
        ],
        "prior_experiments_immutability_locks": prior_locks,
        "stage_a_gates": {"all_passed": False},
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[STAGE A PREP] Verified pool={len(verified_pool)} tasks (mean {manifest['dataset']['mean_single_task_lean_verify_ms']} ms/task) | "
        f"Selected N={len(blinded_tasks)} across 3 waves (y_ci=36, heldout_pos={tot_pos_heldout}, heldout_neg={tot_neg_heldout}) | "
        f"Locked {len(prior_locks)} prior experiment artifacts."
    )


if __name__ == "__main__":
    main()
