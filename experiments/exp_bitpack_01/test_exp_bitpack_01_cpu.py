#!/usr/bin/env python3
"""Exp BITPACK-01 Stage A ($0.00 Local CPU): Pre-Provisioning Anti-Leakage & Entropy Calibration Gates.

Asserts all 4 mandatory gates locally before any Verda GPU VM can be provisioned:
- Gate A1: AST + `inspect.signature` Anti-Leakage & Zero-Doctest/Example Audit across all 160 tasks.
- Gate A2: `100.0%` (`160/160`) Canonical `HumanEval-base` & `HumanEval+` (`80x`) Sandbox Pass + `40x4` Stratification.
- Gate A3: Functional Entropy Calibration (`H_func == 0.000` w/ `H_ast > 0`, `H_func == 1.000`, `H_func == 3.000` bits).
- Gate A4: Programmatic Prompt Validator Guard (`Arm C` 1-sentence / `<=35%` tok / `0` code; `Arm A/B` `130-210` words / `0` code) + Stage C verdict unit test.
"""

from __future__ import annotations

import ast
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

import torch
from transformers import AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

import bitpack01_entropy  # noqa: E402
import bitpack01_prompt_compiler  # noqa: E402
from bitpack01_entropy import compute_functional_entropy, synthesize_probe_inputs  # noqa: E402
from bitpack01_prompt_compiler import (  # noqa: E402
    check_zero_code_and_examples,
    merge_into_single_sentence_fallback,
    validate_dense_spec,
    validate_wordy_prose,
)
from bitpack01_sandbox import evaluate_humaneval_ground_truth  # noqa: E402
from bitpack01_scoring import AMBIGUITY_CLASSES, evaluate_stage_c_verdict  # noqa: E402

FORBIDDEN_IDENTIFIERS = (
    "canonical_solution",
    "plus_input",
    "base_input",
    "humaneval_plus_test",
    "humaneval_base_test",
    "evaluate_humaneval_ground_truth",
)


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


def gate_a1_anti_leakage_and_doctest_audit(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    audited_modules = (
        ("bitpack01_entropy.py", bitpack01_entropy),
        ("bitpack01_prompt_compiler.py", bitpack01_prompt_compiler),
    )
    total_ast_nodes = 0
    total_callables = 0
    leak_hits: list[str] = []

    for fname, mod in audited_modules:
        src = (EXP_DIR / fname).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            total_ast_nodes += 1
            if isinstance(node, ast.Name):
                if node.id in FORBIDDEN_IDENTIFIERS or node.id == "test":
                    leak_hits.append(f"{fname}:Name:{node.id}")
            elif isinstance(node, ast.Attribute):
                if node.attr in FORBIDDEN_IDENTIFIERS or node.attr == "test":
                    leak_hits.append(f"{fname}:Attr:{node.attr}")
            elif isinstance(node, ast.arg):
                if node.arg in FORBIDDEN_IDENTIFIERS or node.arg == "test":
                    leak_hits.append(f"{fname}:Arg:{node.arg}")
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bad in FORBIDDEN_IDENTIFIERS:
                    if bad in node.value:
                        leak_hits.append(f"{fname}:StrConst:{bad}")

        for obj_name, obj in inspect.getmembers(mod):
            if inspect.isfunction(obj) and obj.__module__ == mod.__name__:
                total_callables += 1
                sig = inspect.signature(obj)
                for p_name in sig.parameters:
                    if p_name in FORBIDDEN_IDENTIFIERS or p_name == "test":
                        leak_hits.append(f"{fname}:Sig:{obj_name}({p_name})")

    assert len(leak_hits) == 0, f"Gate A1 AST leak detected: {leak_hits}"

    # Verify 0/160 tasks leak docstrings, `>>>`, `assert `, or example return literals
    sig_leaks: list[str] = []
    clear_leaks: list[str] = []
    amb_leaks: list[str] = []

    for t in tasks:
        tid = t["task_id"]
        ep = t["entry_point"]
        sig_txt = t["signature_and_imports"]
        if any(tok in sig_txt for tok in (">>>", '"""', "'''", "assert ", "#")):
            sig_leaks.append(tid)

        clear_v = check_zero_code_and_examples(t["orchid_clear_req"], entry_point=ep)
        # Note: `orchid_clear_req` may never have `>>>`, `assert `, or example return literals
        if any(
            v in clear_v
            for v in (
                "contains_doctest_arrows",
                "contains_assert_statement",
                "contains_explicit_example_block",
                "contains_entry_point_io_literal",
                "contains_code_fence",
            )
        ):
            clear_leaks.append(f"{tid}:{clear_v}")

        amb_v = check_zero_code_and_examples(t["assigned_orchid_amb_req"], entry_point=ep)
        if any(
            v in amb_v
            for v in (
                "contains_doctest_arrows",
                "contains_assert_statement",
                "contains_explicit_example_block",
                "contains_entry_point_io_literal",
                "contains_code_fence",
            )
        ):
            amb_leaks.append(f"{tid}:{amb_v}")

    assert len(sig_leaks) == 0, f"Gate A1 signature leaks: {sig_leaks}"
    assert len(clear_leaks) == 0, f"Gate A1 orchid_clear_req leaks: {clear_leaks}"
    assert len(amb_leaks) == 0, f"Gate A1 assigned_orchid_amb_req leaks: {amb_leaks}"

    return {
        "passed": True,
        "ast_nodes_audited": total_ast_nodes,
        "callables_audited": total_callables,
        "forbidden_identifier_hits": 0,
        "signature_doctest_or_comment_leaks": 0,
        "orchid_clear_req_example_leaks": 0,
        "orchid_amb_req_example_leaks": 0,
    }


def gate_a2_canonical_humaneval_plus_pass(tasks: list[dict[str, Any]]) -> dict[str, Any]:
    assert len(tasks) == 160, f"Expected 160 tasks, got {len(tasks)}"
    t0 = time.monotonic()
    base_passes = 0
    plus_passes = 0
    failures: list[str] = []
    class_counts = {c: 0 for c in AMBIGUITY_CLASSES}
    sub40_counts = {c: 0 for c in AMBIGUITY_CLASSES}

    for t in tasks:
        cls = t["assigned_ambiguity_class"]
        class_counts[cls] += 1
        if t.get("is_code_only_isolation_sub40"):
            sub40_counts[cls] += 1
        res = evaluate_humaneval_ground_truth(
            candidate_code=t["canonical_solution"],
            signature_preamble=t["signature_preamble"],
            entry_point=t["entry_point"],
            humaneval_base_test=t["humaneval_base_test"],
            humaneval_plus_test=t["humaneval_plus_test"],
            base_timeout_sec=2.0,
            plus_timeout_sec=float(t["plus_timeout_sec"]),
        )
        if res["base_pass"]:
            base_passes += 1
        if res["plus_pass"]:
            plus_passes += 1
        if not (res["base_pass"] and res["plus_pass"]):
            failures.append(f"{t['task_id']}:{res}")

    assert base_passes == 160 and plus_passes == 160, f"Gate A2 canonical failure: {failures}"
    assert all(class_counts[c] == 40 for c in AMBIGUITY_CLASSES), f"Uneven ambiguity strata: {class_counts}"
    assert all(sub40_counts[c] == 10 for c in AMBIGUITY_CLASSES), f"Uneven sub40 strata: {sub40_counts}"

    return {
        "passed": True,
        "n_tasks": 160,
        "canonical_base_pass": f"{base_passes}/160 (100.0%)",
        "canonical_plus_pass": f"{plus_passes}/160 (100.0%)",
        "ambiguity_strata_counts": class_counts,
        "sub40_isolation_counts": sub40_counts,
        "sandbox_verification_sec": round(time.monotonic() - t0, 3),
    }


def gate_a3_functional_entropy_calibration() -> dict[str, Any]:
    sig = "from typing import List\n\ndef sum_above(nums: List[int], threshold: int) -> int:"
    preamble = "from typing import List"
    ep = "sum_above"
    probes = synthesize_probe_inputs(sig, ep, n_probes=16)
    assert len(probes) == 16

    # (a) 8 syntactically distinct implementations of the EXACT same function (`sum(x for x in nums if x > threshold)`)
    pool_equivalent_8 = [
        "def sum_above(nums, threshold):\n    return sum(x for x in nums if x > threshold)\n",
        "def sum_above(arr, t):\n    acc = 0\n    for v in arr:\n        if v > t:\n            acc += v\n    return acc\n",
        "def sum_above(xs, lim):\n    i, tot = 0, 0\n    while i < len(xs):\n        tot += xs[i] if xs[i] > lim else 0\n        i += 1\n    return tot\n",
        "def sum_above(nums, threshold):\n    filtered = list(filter(lambda z: z > threshold, nums))\n    return sum(filtered)\n",
        "import functools\ndef sum_above(nums, threshold):\n    return functools.reduce(lambda a, b: a + (b if b > threshold else 0), nums, 0)\n",
        "def sum_above(nums, threshold):\n    def rec(idx):\n        if idx == len(nums):\n            return 0\n        return (nums[idx] if nums[idx] > threshold else 0) + rec(idx + 1)\n    return rec(0)\n",
        "def sum_above(nums, threshold):\n    pos = [v for v in sorted(nums) if not (v <= threshold)]\n    return 0 if not pos else sum(pos)\n",
        "def sum_above(nums, threshold):\n    s = 0\n    for _, item in enumerate(nums):\n        if threshold < item:\n            s = s + item\n    return int(s)\n",
    ]
    res_a = compute_functional_entropy(pool_equivalent_8, preamble, ep, probes)
    assert abs(res_a["H_func_bits"] - 0.0) < 1e-6, f"Expected H_func == 0.0, got {res_a}"
    assert abs(res_a["func_consistency"] - 1.0) < 1e-6, f"Expected consistency == 1.0, got {res_a}"
    assert res_a["H_ast_bits"] > 2.5, f"Expected H_ast > 2.5 bits across 8 distinct ASTs, got {res_a}"

    # (b) 4 vs 4 threshold ambiguity (`>` vs `>=`)
    pool_split_4_4 = [
        "def sum_above(nums, threshold):\n    return sum(x for x in nums if x > threshold)\n"
    ] * 4 + [
        "def sum_above(nums, threshold):\n    return sum(x for x in nums if x >= threshold)\n"
    ] * 4
    res_b = compute_functional_entropy(pool_split_4_4, preamble, ep, probes)
    assert abs(res_b["H_func_bits"] - 1.0) < 1e-6, f"Expected H_func == 1.000 bit, got {res_b}"
    assert abs(res_b["func_consistency"] - 0.5) < 1e-6, f"Expected consistency == 0.5, got {res_b}"

    # (c) 8 mutually incompatible behaviors
    pool_distinct_8 = [
        f"def sum_above(nums, threshold):\n    return sum(nums) + {k} * (len(nums) + 1)\n"
        for k in range(8)
    ]
    res_c = compute_functional_entropy(pool_distinct_8, preamble, ep, probes)
    assert abs(res_c["H_func_bits"] - 3.0) < 1e-6, f"Expected H_func == 3.000 bits, got {res_c}"
    assert abs(res_c["func_consistency"] - 0.125) < 1e-6, f"Expected consistency == 0.125, got {res_c}"

    return {
        "passed": True,
        "case_a_8_equiv_distinct_ast": {
            "H_func_bits": res_a["H_func_bits"],
            "func_consistency": res_a["func_consistency"],
            "H_ast_bits": res_a["H_ast_bits"],
        },
        "case_b_4v4_threshold_ambiguity": {
            "H_func_bits": res_b["H_func_bits"],
            "func_consistency": res_b["func_consistency"],
            "cluster_sizes": res_b["cluster_sizes"],
        },
        "case_c_8_incompatible": {
            "H_func_bits": res_c["H_func_bits"],
            "func_consistency": res_c["func_consistency"],
            "cluster_sizes": res_c["cluster_sizes"],
        },
    }


def gate_a4_validator_and_verdict_unit_tests() -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct", local_files_only=True)

    valid_wordy = " ".join(["stakeholder"] * 160) + " returns True when any distinct pair differs by strictly less than the positive float threshold and False otherwise."
    v_ok = validate_wordy_prose(valid_wordy, entry_point="has_close_elements")
    assert v_ok["valid"], f"Expected valid wordy prose, got {v_ok}"

    v_short = validate_wordy_prose("Too short stakeholder summary.", entry_point="has_close_elements")
    assert not v_short["valid"] and any("too_few_words" in x for x in v_short["violations"])

    v_long = validate_wordy_prose(" ".join(["word"] * 225), entry_point="has_close_elements")
    assert not v_long["valid"] and any("too_many_words" in x for x in v_long["violations"])

    v_code = validate_wordy_prose(valid_wordy + " ```python\ndef has_close_elements(x): pass\n```", entry_point="has_close_elements")
    assert not v_code["valid"] and "contains_code_fence" in v_code["violations"]

    v_doc = validate_wordy_prose(valid_wordy + " >>> has_close_elements([1.0], 0.5)", entry_point="has_close_elements")
    assert not v_doc["valid"] and "contains_doctest_arrows" in v_doc["violations"]

    arm_b_toks = len(tok.encode(valid_wordy, add_special_tokens=False))
    valid_dense = (
        "Return True iff there exist indices i != j in numbers with abs(numbers[i] - numbers[j]) < threshold "
        "(tolerating decimals like 0.5), else False."
    )
    c_ok = validate_dense_spec(valid_dense, arm_b_tokens=arm_b_toks, coder_tokenizer=tok, entry_point="has_close_elements")
    assert c_ok["valid"], f"Expected valid 1-sentence dense spec, got {c_ok}"

    two_sent = "Return True if any two distinct elements differ by less than threshold. Return False for empty or singleton inputs."
    c_two = validate_dense_spec(two_sent, arm_b_tokens=arm_b_toks, coder_tokenizer=tok, entry_point="has_close_elements")
    assert not c_two["valid"] and any("sentence_count" in x for x in c_two["violations"])

    repaired_one = merge_into_single_sentence_fallback(two_sent)
    c_rep = validate_dense_spec(repaired_one, arm_b_tokens=arm_b_toks, coder_tokenizer=tok, entry_point="has_close_elements")
    assert c_rep["valid"], f"Expected fallback sentence merger to pass validator, got {c_rep} on {repaired_one!r}"

    c_budget = validate_dense_spec(valid_dense, arm_b_tokens=40, coder_tokenizer=tok, entry_point="has_close_elements")
    assert not c_budget["valid"] and any("token_budget_exceeded" in x for x in c_budget["violations"])

    # Unit-test Stage C verdict engine across all 3 branches
    def _mk_rec(plus: int, hf: float, l_tok: int, ttft: float, turn: float) -> dict[str, Any]:
        return {
            "L_tok": l_tok,
            "I_bits": l_tok * 3.5,
            "h_tok": 3.5,
            "zlib_ratio": 0.65,
            "H_func_bits": hf,
            "func_consistency": 1.0 if hf == 0 else 0.5,
            "H_ast_bits": 1.0,
            "rho_collapse": (3.0 - hf) / l_tok,
            "greedy_plus_pass": plus,
            "greedy_base_pass": plus,
            "m8_plus_pass_mean": float(plus),
            "m8_base_pass_mean": float(plus),
            "TTFT_ms": ttft,
            "Decode_ms": turn - ttft,
            "Total_Turn_ms": turn,
            "Gen_Tokens": 90,
            "Code_AST_Tokens": 70,
        }

    # Branch 3: Superior artifact & latency (`Arm C = 80%`, `Arm B = 75%` -> `+5.0% >= +2.5%`, `Arm A = 55%`)
    recs_sup = {
        "Arm_0_OrigClear": [_mk_rec(1 if i < 120 else 0, 0.4, 70, 22.0, 900.0) for i in range(160)],
        "Arm_A_WordyAmb": [_mk_rec(1 if i < 88 else 0, 1.4, 210, 35.0, 1400.0) for i in range(160)],
        "Arm_B_WordyClear": [_mk_rec(1 if i < 120 else 0, 0.5, 215, 36.0, 1380.0) for i in range(160)],
        "Arm_C_DenseSpec": [_mk_rec(1 if i < 128 else 0, 0.35, 45, 19.0, 880.0) for i in range(160)],
    }
    v_sup = evaluate_stage_c_verdict(recs_sup)
    assert v_sup["primary_verdict"] == "GO_DENSE_PRIMITIVES_SUPERIOR_ARTIFACT_AND_LATENCY", v_sup

    # Branch 2: Parity & latency speedup (`Arm C = 75%`, `Arm B = 75%` -> `0.0%`)
    recs_par = dict(recs_sup)
    recs_par["Arm_C_DenseSpec"] = [_mk_rec(1 if i < 120 else 0, 0.35, 45, 19.0, 880.0) for i in range(160)]
    v_par = evaluate_stage_c_verdict(recs_par)
    assert v_par["primary_verdict"] == "GO_PARITY_AND_LATENCY_SPEEDUP_VALIDATED", v_par

    # Branch 1: Fidelity loss (`Arm C = 70%`, `Arm B = 75%` -> `-5.0% < -2.0%`)
    recs_fail = dict(recs_sup)
    recs_fail["Arm_C_DenseSpec"] = [_mk_rec(1 if i < 112 else 0, 0.35, 45, 19.0, 880.0) for i in range(160)]
    v_fail = evaluate_stage_c_verdict(recs_fail)
    assert v_fail["primary_verdict"] == "NO_GO_COMPRESSION_LOSES_FIDELITY", v_fail

    return {
        "passed": True,
        "valid_dense_L_tok": c_ok["L_tok"],
        "valid_arm_b_L_tok": arm_b_toks,
        "valid_dense_ratio": c_ok["token_ratio_vs_arm_b"],
        "verdict_branches_tested": [
            v_fail["primary_verdict"],
            v_par["primary_verdict"],
            v_sup["primary_verdict"],
        ],
    }


def main() -> None:
    load_verda_env()
    vms = json.loads(subprocess.check_output(["verda", "--agent", "vm", "list", "-o", "json"], text=True))
    vols = json.loads(subprocess.check_output(["verda", "--agent", "volume", "list", "-o", "json"], text=True))
    assert vms == [] and vols == [], f"Non-zero Verda resources during Stage A: vms={vms}, vols={vols}"

    bundle = torch.load(EXP_DIR / "exp_bitpack_01_dataset.pt", weights_only=False)
    tasks = bundle["tasks"]

    g1 = gate_a1_anti_leakage_and_doctest_audit(tasks)
    print(f"[Gate A1 PASS] {g1}")
    g2 = gate_a2_canonical_humaneval_plus_pass(tasks)
    print(f"[Gate A2 PASS] {g2}")
    g3 = gate_a3_functional_entropy_calibration()
    print(f"[Gate A3 PASS] {g3}")
    g4 = gate_a4_validator_and_verdict_unit_tests()
    print(f"[Gate A4 PASS] {g4}")

    vms_after = json.loads(subprocess.check_output(["verda", "--agent", "vm", "list", "-o", "json"], text=True))
    vols_after = json.loads(subprocess.check_output(["verda", "--agent", "volume", "list", "-o", "json"], text=True))
    assert vms_after == [] and vols_after == []

    manifest_path = EXP_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["stage_a_gates"] = {
        "all_passed": True,
        "gate_a1_anti_leakage": g1,
        "gate_a2_canonical_pass": g2,
        "gate_a3_entropy_calibration": g3,
        "gate_a4_validators_and_verdict": g4,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    audit_md = f"""# Exp BITPACK-01 — Stage A Zero-Spend (`$0.00`) CPU Anti-Leakage, Canonical `HumanEval+` & Functional Entropy Audit

- **Verda Cloud Spend**: **`$0.0000`** (`0` active VMs, `0` block volumes confirmed before & after Stage A)
- **Models Preflighted (HTTP 206)**: `google/gemma-2-9b-it` (Phase 1 Blinded Prompt Compiler) & `Qwen/Qwen2.5-Coder-7B-Instruct` (Phase 2 Artifact Synthesis, Turn Latency & Self-Information)
- **Aligned Public Benchmarks (`SEED = 20261216`)**:
  - `SII-YDD/Orchid` (`Orchid-HEval/data.jsonl`, SHA-256 `{manifest['upstream_sha256']['SII-YDD/Orchid:Orchid-HEval/data.jsonl']}`)
  - `evalplus/humanevalplus` (`80x` hidden adversarial suite, SHA-256 `{list(manifest['upstream_sha256'].values())[1]}`)
  - `openai/openai_humaneval` (`base` suite, SHA-256 `{list(manifest['upstream_sha256'].values())[2]}`)
- **Selected Stratified Cohort**: **`N = 160`** canonically passing tasks (`40` `lexical`, `40` `syntactic`, `40` `semantic`, `40` `vagueness`; `N_sub = 40` = `10/class` for code-only latency decomposition; `4` tasks excluded: `{[x['task_id'] for x in manifest['excluded_tasks']]}`)

## Pre-Registered Stage A CPU Gate Scorecard

| Gate | Verification Scope | Key Evidence | Status |
| :--- | :--- | :--- | :---: |
| **Gate A1** | AST + `inspect.signature` Anti-Leakage & Doctest-Strip Audit | Audited `{g1['ast_nodes_audited']}` AST nodes & `{g1['callables_audited']}` callables in `bitpack01_entropy.py` and `bitpack01_prompt_compiler.py` (`0` ground-truth hits); `0/160` `signature_and_imports`, `orchid_clear_req`, or `assigned_orchid_amb_req` strings contain `>>>`, `assert `, or example I/O literals | **PASS** |
| **Gate A2** | `100.0%` Canonical `HumanEval-base` & `HumanEval+` (`80x`) Pass | `{g2['canonical_base_pass']}` base & `{g2['canonical_plus_pass']}` `80x` `HumanEval+` inside `768 MB` `RLIMIT_AS` fork-server sandbox (`{g2['sandbox_verification_sec']}s`); strata `{g2['ambiguity_strata_counts']}` | **PASS** |
| **Gate A3** | Posterior Functional Entropy $H_{{\\text{{func}}}}$ Calibration (`m = 8`, `16` probes) | (a) `8` distinct-AST equivalent fns: `H_func = {g3['case_a_8_equiv_distinct_ast']['H_func_bits']:.3f}` bits (`consistency = 1.000`, `H_ast = {g3['case_a_8_equiv_distinct_ast']['H_ast_bits']:.3f}` bits); (b) `4v4` `>` vs `>=`: `H_func = {g3['case_b_4v4_threshold_ambiguity']['H_func_bits']:.3f}` bit; (c) `8` incompatible fns: `H_func = {g3['case_c_8_incompatible']['H_func_bits']:.3f}` bits | **PASS** |
| **Gate A4** | Programmatic Prompt Validators & Stage C Verdict Engine | `Arm C` enforces strictly `1` grammatical sentence (`<=45` words, `<=35%` of `Arm B` tokens, `0` code/examples; tested ratio `{g4['valid_dense_ratio']}`); `Arm A/B` enforce `130-210` words (`0` code/examples); all 3 Stage C verdict branches verified | **PASS** |
"""
    (EXP_DIR / "stage_a_audit.md").write_text(audit_md, encoding="utf-8")
    print("[stage_a_bitpack01] All 4 Stage A gates PASSED at $0.00 GPU spend. Wrote stage_a_audit.md.")


if __name__ == "__main__":
    main()
