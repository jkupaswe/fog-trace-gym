#!/usr/bin/env python3
"""Exp BITPACK-01 Stage A ($0.00 Local CPU): `Orchid-HEval` + `HumanEval+` Alignment & Frozen Bundle Builder.

Executes strictly on local CPU with ZERO Verda provisioning:
1. Confirms `verda --agent vm list -o json` and `verda --agent volume list -o json` are `[]`.
2. Verifies HTTP 206 read access to `Qwen/Qwen2.5-Coder-7B-Instruct` and `google/gemma-2-9b-it`.
3. Joins `SII-YDD/Orchid` (`Orchid-HEval`, `164` tasks x `4` ambiguity classes) 1-to-1 with
   `evalplus/humanevalplus` (`80x` hidden adversarial test suite) and `openai/openai_humaneval` (`base`).
4. Strips all docstrings, comments, `>>>` doctests, and concrete I/O return examples from
   `signature_and_imports`, `orchid_clear_req`, and `orchid_amb_reqs`.
5. Evaluates all `164` `canonical_solution`s inside `bitpack01_sandbox.py` (`RLIMIT_AS = 768 MB`),
   deterministically selects `N = 160` canonically passing tasks (`SEED = 20261216`) stratified evenly
   (`40` each across `lexical`, `syntactic`, `semantic`, `vagueness`) plus `N_sub = 40` (`10` per class)
   for the code-only latency isolation check, precomputes `16` blinded probe argument tuples per task,
   and writes `exp_bitpack_01_dataset.pt` + `manifest.json`.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any
import urllib.request

import pyarrow.parquet as pq
import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
CACHE_DIR = Path("/home/antigravity/.cache/exp_bitpack_01")
sys.path.insert(0, str(EXP_DIR))

from bitpack01_entropy import synthesize_probe_inputs  # noqa: E402
from bitpack01_sandbox import evaluate_humaneval_ground_truth, run_probe_suite  # noqa: E402
from bitpack01_scoring import AMBIGUITY_CLASSES, SEED  # noqa: E402

ORCHID_PATH = CACHE_DIR / "SII-YDD__Orchid/Orchid-HEval/data.jsonl"
HEP_PARQUET_PATH = CACHE_DIR / "evalplus__humanevalplus/data/test-00000-of-00001-5973903632b82d40.parquet"
HE_BASE_PARQUET_PATH = next((CACHE_DIR / "openai__openai_humaneval").rglob("*.parquet"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_hf_token() -> str | None:
    env_file = REPO_ROOT / ".env.verda"
    if not env_file.exists():
        return None
    for line in env_file.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("export "):
            s = s[7:].strip()
        if s.startswith("HF_TOKEN="):
            return s.split("=", 1)[1].strip().strip("'").strip('"')
    return None


def load_verda_env() -> None:
    for cfg_path in (
        Path.home() / ".gemini/antigravity/mcp_config.json",
        Path.home() / ".gemini/config/mcp_config.json",
    ):
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            for k, v in (cfg.get("mcpServers", {}).get("verda", {}).get("env") or {}).items():
                if v:
                    os.environ[k] = v
            return


def verify_zero_verda_resources() -> dict[str, int]:
    load_verda_env()
    vms = json.loads(
        subprocess.check_output(["verda", "--agent", "vm", "list", "-o", "json"], text=True, timeout=15)
    )
    vols = json.loads(
        subprocess.check_output(["verda", "--agent", "volume", "list", "-o", "json"], text=True, timeout=15)
    )
    assert vms == [], f"Expected 0 active Verda VMs during Stage A, found: {vms}"
    assert vols == [], f"Expected 0 active Verda volumes during Stage A, found: {vols}"
    return {"active_vms": 0, "active_volumes": 0}


def verify_http_206_models(hf_token: str | None) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    for model_id in ("Qwen/Qwen2.5-Coder-7B-Instruct", "google/gemma-2-9b-it"):
        statuses: dict[str, int] = {}
        for fname in ("config.json", "tokenizer_config.json", "model.safetensors.index.json"):
            url = f"https://huggingface.co/{model_id}/resolve/main/{fname}"
            headers = {"Range": "bytes=0-63"}
            if hf_token:
                headers["Authorization"] = f"Bearer {hf_token}"
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=15) as resp:
                statuses[fname] = int(resp.status)
                assert resp.status in (200, 206), f"Unexpected HTTP {resp.status} for {model_id}/{fname}"
        out[model_id] = statuses
    return out


def strip_signature_and_imports(raw_prompt: str, entry_point: str) -> tuple[str, str]:
    """Extract docstring/comment-free `(signature_and_imports, preamble_before_entry)` via Python AST."""
    src = raw_prompt.rstrip() + "\n    pass\n"
    tree = ast.parse(src)
    preamble_parts: list[str] = []
    sig_header = ""
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Assign, ast.AnnAssign)):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "FIX" for t in node.targets
            ):
                continue
            preamble_parts.append(ast.unparse(node))
        elif isinstance(node, ast.FunctionDef):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body = node.body[1:]
            if node.name == entry_point:
                node.body = [ast.Pass()]
                hdr_lines = [ln for ln in ast.unparse(node).splitlines() if ln.strip() != "pass"]
                sig_header = "\n".join(hdr_lines)
            else:
                if not node.body:
                    node.body = [ast.Pass()]
                preamble_parts.append(ast.unparse(node))
    if not sig_header:
        raise ValueError(f"Missing `def {entry_point}` in prompt.")
    preamble = "\n\n".join(preamble_parts).strip()
    full_sig = (preamble + "\n\n" + sig_header).strip() if preamble else sig_header
    return full_sig, preamble


def extract_clean_orchid_requirement(raw_orchid_prompt: str, entry_point: str) -> str:
    """Extract natural-language requirement from `Orchid-HEval` prompt and strip residual doctests / I/O examples."""
    txt = raw_orchid_prompt
    def_idx = txt.find(f"def {entry_point}")
    if def_idx >= 0:
        after_def = txt[def_idx:]
        # Locate opening triple-quote of entry_point's docstring
        m_open = re.search(r'("""|\'\'\')', after_def)
        if m_open:
            q = m_open.group(1)
            body_start = m_open.end()
            end_idx = after_def.rfind(q)
            doc = after_def[body_start:end_idx] if end_idx > body_start else after_def[body_start:]
        else:
            nl = after_def.find("\n")
            doc = after_def[nl + 1 :] if nl >= 0 else ""
    else:
        doc = txt

    # Truncate from first `>>>` doctest onward if Orchid left one (e.g., HumanEval/17, 113)
    if ">>>" in doc:
        doc = doc.split(">>>", 1)[0]

    # Filter line-by-line for residual literal I/O call examples or trailing `Example(s):` blocks
    cleaned_lines: list[str] = []
    skip_example_tail = False
    call_io_re = re.compile(
        rf"^\s*{re.escape(entry_point)}\s*\((.*?)\)\s*(?:==|=|=>|➞|->)\s*(.+)$"
    )

    for raw_ln in doc.splitlines():
        ln = raw_ln.strip()
        if not ln:
            if cleaned_lines and cleaned_lines[-1] != "":
                cleaned_lines.append("")
            continue

        if re.match(r"^(?:for\s+example|examples?)\s*:?\s*$", ln, re.IGNORECASE):
            skip_example_tail = True
            continue

        if skip_example_tail:
            continue

        # Strip inline `E.g. (()()) has maximum two levels...` literal I/O example on HumanEval/6
        if re.match(r"^e\.g\.\s*\(\(\)\(\)\)", ln, re.IGNORECASE):
            continue

        # Normalize HumanEval/108 signed-digit definition without `e.g. -123` literal
        if re.match(r"^e\.g\.\s*-123\s+has\s+signed\s+digits", ln, re.IGNORECASE):
            cleaned_lines.append(
                "Specifically, for a negative integer only its leading most-significant digit is negative while all remaining digits are positive."
            )
            continue

        # Distinguish recurrence definitions (`fib4(n)`, `fibfib(n)` base cases) from concrete test examples
        m_call = call_io_re.match(ln)
        if m_call:
            arg_str, rhs_str = m_call.group(1).strip(), m_call.group(2).strip()
            if entry_point in ("fib4", "fibfib") and re.match(r"^(?:\d+|n)$", arg_str):
                # Rewrite mathematical sequence recurrence without `==` or `entry_point(k)` call syntax
                rhs_clean = rhs_str.replace(f"{entry_point}(", "F(")
                cleaned_lines.append(f"Sequence term F({arg_str}) equals {rhs_clean}")
                continue
            # Concrete I/O example line (e.g. `next_smallest([1, 2, 3, 4, 5]) == 2`, `is_nested('[[]]') ➞ True`) -> strip
            continue

        if ln.startswith("assert "):
            continue

        cleaned_lines.append(ln)

    out = "\n".join(cleaned_lines).strip()
    out = re.sub(r"\n{3,}", "\n\n", out)
    if not out:
        raise ValueError(f"Empty requirement after cleaning for `{entry_point}`.")
    return out


def main() -> None:
    t0 = time.time()
    verda_zero = verify_zero_verda_resources()
    print(f"[stage_a_bitpack01] Verda zero-resource check: {verda_zero}")

    hf_token = load_hf_token()
    http_check = verify_http_206_models(hf_token)
    print(f"[stage_a_bitpack01] HTTP 206 model check: {http_check}")

    assert ORCHID_PATH.is_file(), f"Missing {ORCHID_PATH}"
    assert HEP_PARQUET_PATH.is_file(), f"Missing {HEP_PARQUET_PATH}"
    assert HE_BASE_PARQUET_PATH.is_file(), f"Missing {HE_BASE_PARQUET_PATH}"

    file_hashes = {
        "SII-YDD/Orchid:Orchid-HEval/data.jsonl": sha256_file(ORCHID_PATH),
        f"evalplus/humanevalplus:{HEP_PARQUET_PATH.name}": sha256_file(HEP_PARQUET_PATH),
        f"openai/openai_humaneval:{HE_BASE_PARQUET_PATH.name}": sha256_file(HE_BASE_PARQUET_PATH),
    }

    orchid_rows = [
        json.loads(line)
        for line in ORCHID_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    hep_tbl = pq.read_table(HEP_PARQUET_PATH)
    base_tbl = pq.read_table(HE_BASE_PARQUET_PATH)

    assert len(orchid_rows) == 164 and hep_tbl.num_rows == 164 and base_tbl.num_rows == 164

    orchid_by_id = {r["name"]: r for r in orchid_rows}
    hep_by_id = {
        hep_tbl["task_id"][i].as_py(): {c: hep_tbl[c][i].as_py() for c in hep_tbl.column_names}
        for i in range(hep_tbl.num_rows)
    }
    base_by_id = {
        base_tbl["task_id"][i].as_py(): {c: base_tbl[c][i].as_py() for c in base_tbl.column_names}
        for i in range(base_tbl.num_rows)
    }

    all_records: list[dict[str, Any]] = []
    excluded_tasks: list[dict[str, Any]] = []

    for idx in range(164):
        tid = f"HumanEval/{idx}"
        o_row = orchid_by_id[tid]
        h_row = hep_by_id[tid]
        b_row = base_by_id[tid]
        ep = h_row["entry_point"]
        assert ep == o_row["entry_point"] == b_row["entry_point"], f"Entry point mismatch on {tid}"

        sig_and_imports, sig_preamble = strip_signature_and_imports(h_row["prompt"], ep)
        clear_req = extract_clean_orchid_requirement(o_row["prompt"], ep)
        amb_reqs = {
            "lexical": extract_clean_orchid_requirement(o_row["Lexical_prompt"], ep),
            "syntactic": extract_clean_orchid_requirement(o_row["Syntactic_prompt"], ep),
            "semantic": extract_clean_orchid_requirement(o_row["Semantic_prompt"], ep),
            "vagueness": extract_clean_orchid_requirement(o_row["Vagueness_prompt"], ep),
        }
        amb_explanations = {
            "lexical": str(o_row.get("Lexical_ambiguity_explanation", "")).strip(),
            "syntactic": str(o_row.get("Syntactic_ambiguity_explanation", "")).strip(),
            "semantic": str(o_row.get("Semantic_ambiguity_explanation", "")).strip(),
            "vagueness": str(o_row.get("Vagueness_ambiguity_explanation", "")).strip(),
        }

        canonical_full = sig_and_imports.rstrip() + "\n" + h_row["canonical_solution"].lstrip("\n")
        t_eval0 = time.monotonic()
        # Allow up to 5.5s when measuring canonical_plus_sec so we filter out >5.5s extreme bigint tasks (15, 130, 139)
        gt_res = evaluate_humaneval_ground_truth(
            candidate_code=canonical_full,
            signature_preamble=sig_preamble,
            entry_point=ep,
            humaneval_base_test=b_row["test"],
            humaneval_plus_test=h_row["test"],
            base_timeout_sec=2.0,
            plus_timeout_sec=5.5,
        )
        eval_sec = time.monotonic() - t_eval0

        if not (gt_res["base_pass"] and gt_res["plus_pass"]):
            excluded_tasks.append(
                {
                    "task_id": tid,
                    "entry_point": ep,
                    "eval_sec": round(eval_sec, 3),
                    "base_pass": gt_res["base_pass"],
                    "plus_pass": gt_res["plus_pass"],
                    "plus_error": gt_res["plus_error"],
                }
            )
            continue

        # Set task-specific plus_timeout_sec: 2.0s default (156/160 tasks), 6.0s for the 4 heavy EvalPlus loops
        plus_timeout_sec = 2.0 if eval_sec <= 1.4 else 6.0
        probe_args_codes = synthesize_probe_inputs(sig_and_imports, ep, n_probes=16)
        probe_diag = run_probe_suite(canonical_full, sig_preamble, ep, probe_args_codes, timeout_sec=2.0)

        all_records.append(
            {
                "task_id": tid,
                "task_num": idx,
                "entry_point": ep,
                "signature_and_imports": sig_and_imports,
                "signature_preamble": sig_preamble,
                "orchid_clear_req": clear_req,
                "orchid_amb_reqs": amb_reqs,
                "orchid_amb_explanations": amb_explanations,
                "probe_args_codes": probe_args_codes,
                "canonical_probe_ret_count": int(probe_diag.get("ret_count", 0)),
                "canonical_eval_sec": round(eval_sec, 4),
                "plus_timeout_sec": plus_timeout_sec,
                "canonical_solution": canonical_full,
                "humaneval_base_test": b_row["test"],
                "humaneval_plus_test": h_row["test"],
            }
        )

    print(
        f"[stage_a_bitpack01] Canonical pass check: {len(all_records)}/164 passed, "
        f"{len(excluded_tasks)} excluded: {[x['task_id'] for x in excluded_tasks]}"
    )
    assert len(all_records) >= 160, f"Expected >= 160 canonically passing tasks, got {len(all_records)}"

    # Deterministic selection of N = 160 tasks + even 40-per-class stratification (SEED = 20261216)
    rng = random.Random(SEED)
    all_records_sorted = sorted(all_records, key=lambda r: int(r["task_num"]))
    if len(all_records_sorted) > 160:
        selected_160 = sorted(rng.sample(all_records_sorted, 160), key=lambda r: int(r["task_num"]))
    else:
        selected_160 = all_records_sorted

    # Shuffle a balanced pool of 40 * 4 = 160 ambiguity class labels
    class_assignments = list(AMBIGUITY_CLASSES) * 40
    rng.shuffle(class_assignments)

    by_class_indices: dict[str, list[int]] = {c: [] for c in AMBIGUITY_CLASSES}
    for i, rec in enumerate(selected_160):
        cls = class_assignments[i]
        rec["assigned_ambiguity_class"] = cls
        rec["assigned_orchid_amb_req"] = rec["orchid_amb_reqs"][cls]
        rec["assigned_orchid_amb_explanation"] = rec["orchid_amb_explanations"][cls]
        rec["is_code_only_isolation_sub40"] = False
        by_class_indices[cls].append(i)

    # Deterministically mark N_sub = 40 stratified tasks (10 per ambiguity class) for Step 2.2 code-only isolation
    sub40_task_ids: list[str] = []
    for cls in AMBIGUITY_CLASSES:
        chosen_idxs = sorted(rng.sample(by_class_indices[cls], 10))
        for idx in chosen_idxs:
            selected_160[idx]["is_code_only_isolation_sub40"] = True
            sub40_task_ids.append(selected_160[idx]["task_id"])

    bundle_path = EXP_DIR / "exp_bitpack_01_dataset.pt"
    bundle_payload = {
        "seed": SEED,
        "n_tasks": len(selected_160),
        "n_sub_isolation": len(sub40_task_ids),
        "tasks": selected_160,
        "excluded_tasks": excluded_tasks,
    }
    torch.save(bundle_payload, bundle_path)
    bundle_sha = sha256_file(bundle_path)

    verda_zero_after = verify_zero_verda_resources()
    ret_counts = [r["canonical_probe_ret_count"] for r in selected_160]

    manifest = {
        "experiment": "Exp_BITPACK_01",
        "seed": SEED,
        "created_at_epoch": round(time.time(), 3),
        "elapsed_stage_a_prep_sec": round(time.time() - t0, 3),
        "verda_zero_spend_before": verda_zero,
        "verda_zero_spend_after": verda_zero_after,
        "http_206_model_preflight": http_check,
        "upstream_sha256": file_hashes,
        "bundle_file": bundle_path.name,
        "bundle_bytes": bundle_path.stat().st_size,
        "bundle_sha256": bundle_sha,
        "total_upstream_tasks": 164,
        "canonical_passing_tasks_total": len(all_records),
        "selected_n_tasks": len(selected_160),
        "excluded_tasks": excluded_tasks,
        "ambiguity_class_counts": {c: len(by_class_indices[c]) for c in AMBIGUITY_CLASSES},
        "code_only_isolation_sub40_count": len(sub40_task_ids),
        "code_only_isolation_sub40_task_ids": sub40_task_ids,
        "blinded_probe_canonical_ret_stats": {
            "n_probes_per_task": 16,
            "mean_valid_ret_probes": round(sum(ret_counts) / len(ret_counts), 3),
            "tasks_with_ge_4_valid_ret_probes": sum(1 for c in ret_counts if c >= 4),
        },
        "selected_task_ids": [r["task_id"] for r in selected_160],
    }
    (EXP_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[stage_a_bitpack01] Saved {bundle_path.name} ({bundle_path.stat().st_size} bytes, sha256={bundle_sha[:16]}...) "
        f"with {len(selected_160)} tasks ({manifest['ambiguity_class_counts']}) and mean valid RET probes = "
        f"{manifest['blinded_probe_canonical_ret_stats']['mean_valid_ret_probes']}/16."
    )


if __name__ == "__main__":
    main()
