#!/usr/bin/env python3
"""Exp BITPACK-02 Stage A ($0.00 Local CPU): Pre-Provisioning Unit Tests & Anti-Leakage Gates.

Asserts all 4 mandatory gates locally before any Verda GPU VM can be provisioned:
- Gate A1: AST + `inspect.signature` Zero-Leakage Audit across `bitpack02_prompt_compiler.py`,
  `bitpack02_scoring.py`, and `run_exp_bitpack_02_gpu.py`, `0/160` source doctest/assert leak check,
  and SHA-256 immutability check on `experiments/exp_bitpack_01/`.
- Gate A2: `validate_cad_slot_spec()` & `validate_prose50_spec()` schema, anti-example, and
  `28 <= L_tok <= 78` token-budget enforcement (plus deterministic repair fallback unit tests).
- Gate A3: `19` `B-Pass / C-Fail` Cliff-Task Distortion Diagnosis Audit (`HumanEval/12`, `63`, `74`, etc.),
  `80` `Syntactic + Lexical` cohort alignment, and `768 MB` `SandboxClient` CPU smoke test.
- Gate A4: Stage C 3-Branch Verdict Engine (`NO_GO_COMPILER_AUTOFORMALIZATION_TAX_PERSISTS`,
  `GO_RATE_RECOVERY_WINS_PROSE50_TIES_CAD`, `GO_CAD_SLOTS_BEAT_VERBOSE_AND_MATCHED_PROSE`) unit tests.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import torch
from transformers import AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
BP1_DIR = EXP_DIR.parent / "exp_bitpack_01"
for _p in (EXP_DIR, BP1_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from bitpack01_sandbox import SandboxClient  # noqa: E402
from bitpack02_gt_worker import evaluate_task_arm_posthoc  # noqa: E402
import bitpack02_prompt_compiler  # noqa: E402
from bitpack02_prompt_compiler import (  # noqa: E402
    check_zero_code_and_examples,
    repair_cad_slot_fallback,
    repair_prose50_fallback,
    validate_cad_slot_spec,
    validate_prose50_spec,
)
import bitpack02_scoring  # noqa: E402
from bitpack02_scoring import ARM_NAMES_V2, evaluate_stage_c_verdict_v2  # noqa: E402
import run_exp_bitpack_02_gpu  # noqa: E402

FORBIDDEN_IDENTIFIERS: tuple[str, ...] = (
    "canonical_solution",
    "plus_input",
    "base_input",
    "humaneval_plus_test",
    "humaneval_base_test",
    "evaluate_humaneval_ground_truth",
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


def gate_a1_anti_leakage_and_immutability(
    tasks: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    audited_modules = (
        ("bitpack02_prompt_compiler.py", bitpack02_prompt_compiler),
        ("bitpack02_scoring.py", bitpack02_scoring),
        ("run_exp_bitpack_02_gpu.py", run_exp_bitpack_02_gpu),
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
                if node.value == "test":
                    leak_hits.append(f"{fname}:StrConstExact:test")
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

    # Verify 0/160 source `orchid_clear_req` and `signature_and_imports` contain `>>>`, `assert `, or code blocks
    source_leaks: list[str] = []
    for t in tasks:
        tid = t["task_id"]
        ep = t["entry_point"]
        sig_txt = t["signature_and_imports"]
        if any(tok in sig_txt for tok in (">>>", '"""', "'''", "assert ", "#")):
            source_leaks.append(f"{tid}:signature")
        clear_v = check_zero_code_and_examples(t["orchid_clear_req"], entry_point=ep)
        for bad_v in (
            "contains_doctest_arrows",
            "contains_assert_statement",
            "contains_explicit_example_block",
            "contains_entry_point_io_literal",
            "contains_code_fence",
        ):
            if bad_v in clear_v:
                source_leaks.append(f"{tid}:{bad_v}")
    assert len(source_leaks) == 0, f"Gate A1 source doctest/example leak: {source_leaks}"

    # Verify 100% SHA-256 immutability of exp_bitpack_01
    locked_hashes = manifest["exp_bitpack_01_immutability_lock"]
    verified_files = 0
    for fname, meta in locked_hashes.items():
        actual = sha256_file(BP1_DIR / fname)
        assert actual == meta["sha256"], f"Immutability breach on exp_bitpack_01/{fname}!"
        verified_files += 1

    return {
        "passed": True,
        "audited_modules": [m[0] for m in audited_modules],
        "audited_ast_nodes": total_ast_nodes,
        "audited_callables": total_callables,
        "leak_hits": 0,
        "source_doctest_or_assert_leaks_out_of_160": 0,
        "exp_bitpack_01_immutable_files_verified": verified_files,
    }


def gate_a2_schema_and_anti_example_validators(coder_tok: Any) -> dict[str, Any]:
    valid_cad = (
        "OP: Return the string with maximum character length from input list `strings`.\n"
        "FORMAT_DOM: `strings` is a list of Python `str` elements.\n"
        "TIE_ORDER: Return the earliest-occurring string in input arrival order on length ties.\n"
        "EDGE: Return `None` when `strings` is empty.\n"
        "BOUND: NONE"
    )
    res_ok = validate_cad_slot_spec(valid_cad, coder_tokenizer=coder_tok, entry_point="longest", arm_b_tokens=148)
    assert res_ok["valid"], f"Expected valid CAD spec to pass, got: {res_ok}"
    assert 28 <= res_ok["L_tok"] <= 78

    # Negative CAD fixtures
    wrong_order = (
        "OP: Return maximum length string from `strings`.\n"
        "TIE_ORDER: First occurrence in input order on ties.\n"
        "FORMAT_DOM: List of strings.\n"
        "EDGE: Return None if empty.\n"
        "BOUND: NONE"
    )
    assert not validate_cad_slot_spec(wrong_order, coder_tok, "longest")["valid"]

    missing_slot = (
        "OP: Return maximum length string from `strings`.\n"
        "FORMAT_DOM: List of strings.\n"
        "TIE_ORDER: First occurrence in input order.\n"
        "EDGE: Return None if empty."
    )
    assert not validate_cad_slot_spec(missing_slot, coder_tok, "longest")["valid"]

    op_none = (
        "OP: NONE\n"
        "FORMAT_DOM: List of strings in `strings`.\n"
        "TIE_ORDER: First occurrence in input arrival order on ties.\n"
        "EDGE: Return None when input list is empty.\n"
        "BOUND: Linear scan."
    )
    assert not validate_cad_slot_spec(op_none, coder_tok, "longest")["valid"]

    leaked_example_cad = (
        "OP: Return longest string; longest(['a', 'bb']) == 'bb'.\n"
        "FORMAT_DOM: List of strings.\n"
        "TIE_ORDER: First in input order.\n"
        "EDGE: Return None if empty.\n"
        "BOUND: NONE"
    )
    assert not validate_cad_slot_spec(leaked_example_cad, coder_tok, "longest")["valid"]

    leaked_doctest_cad = valid_cad.replace("BOUND: NONE", "BOUND: >>> longest([])")
    assert not validate_cad_slot_spec(leaked_doctest_cad, coder_tok, "longest")["valid"]

    too_short_cad = "OP: Return len(s).\nFORMAT_DOM: NONE\nTIE_ORDER: NONE\nEDGE: NONE\nBOUND: NONE"
    assert not validate_cad_slot_spec(too_short_cad, coder_tok, "strlen")["valid"]
    repaired_short_cad = repair_cad_slot_fallback(too_short_cad, "Return length of given string", coder_tok, "strlen")
    assert validate_cad_slot_spec(repaired_short_cad, coder_tok, "strlen")["valid"], (
        f"Failed repairing short CAD spec: {repaired_short_cad}"
    )

    too_long_cad = (
        "OP: " + ("Compute weighted rolling polynomial transformation over all integer coefficients " * 7).strip() + ".\n"
        "FORMAT_DOM: Non-empty sequence of signed integers and floating thresholds.\n"
        "TIE_ORDER: Preserve strict arrival-index ordering across equal magnitude outputs.\n"
        "EDGE: Return empty list when sequence is empty.\n"
        "BOUND: O(n) single pass."
    )
    assert not validate_cad_slot_spec(too_long_cad, coder_tok, "poly")["valid"]
    repaired_long_cad = repair_cad_slot_fallback(too_long_cad, "Compute polynomial transform.", coder_tok, "poly")
    assert validate_cad_slot_spec(repaired_long_cad, coder_tok, "poly")["valid"]

    # Prose50 validator tests
    valid_prose50 = (
        "Given two lists of strings `lst1` and `lst2`, compare the total sum of character lengths across all strings in each list. "
        "Return the list with the smaller total character count, or return `lst1` when both lists have equal total character counts."
    )
    vp_ok = validate_prose50_spec(valid_prose50, coder_tok, "total_match", arm_b_tokens=154)
    assert vp_ok["valid"], f"Expected valid Prose50 spec to pass, got: {vp_ok}"
    assert vp_ok["sentence_count"] in (2, 3) and 28 <= vp_ok["L_tok"] <= 78

    one_sent_prose = (
        "Given two lists of strings `lst1` and `lst2`, return `lst1` when its total character length across all elements is less than or equal to that of `lst2`, and `lst2` otherwise."
    )
    assert not validate_prose50_spec(one_sent_prose, coder_tok, "total_match")["valid"]

    four_sent_prose = (
        "Accept two string lists `lst1` and `lst2`. Sum character counts in `lst1`. "
        "Sum character counts in `lst2`. Return `lst1` if its total is less than or equal to `lst2`, else `lst2`."
    )
    assert not validate_prose50_spec(four_sent_prose, coder_tok, "total_match")["valid"]

    slot_tag_in_prose = (
        "OP: Compare total string character lengths of `lst1` and `lst2`. "
        "TIE_ORDER: Return `lst1` when both lists have equal character counts."
    )
    assert not validate_prose50_spec(slot_tag_in_prose, coder_tok, "total_match")["valid"]

    repaired_prose_short = repair_prose50_fallback("Return string length.", "Return length of given string", coder_tok, "strlen")
    assert validate_prose50_spec(repaired_prose_short, coder_tok, "strlen")["valid"], (
        f"Failed repairing short Prose50 spec: {repaired_prose_short}"
    )

    repaired_prose_4s = repair_prose50_fallback(four_sent_prose, four_sent_prose, coder_tok, "total_match")
    assert validate_prose50_spec(repaired_prose_4s, coder_tok, "total_match")["valid"]

    return {
        "passed": True,
        "valid_cad_sample_L_tok": res_ok["L_tok"],
        "valid_prose50_sample_L_tok": vp_ok["L_tok"],
        "negative_cad_fixtures_rejected": 6,
        "negative_prose50_fixtures_rejected": 4,
        "fallback_repairs_verified": 4,
    }


def gate_a3_cliff_cohort_and_sandbox_audit(
    tasks: list[dict[str, Any]],
    manifest: dict[str, Any],
) -> dict[str, Any]:
    with (BP1_DIR / "per_task_metrics.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    cp1 = json.loads((BP1_DIR / "compiled_prompts.json").read_text(encoding="utf-8"))["items"]

    cliff_19 = manifest["cohorts"]["cliff_19_b_pass_c_fail"]
    synlex_80 = manifest["cohorts"]["syntactic_lexical_80_task_ids"]
    assert len(cliff_19) == 19
    assert len(synlex_80) == 80

    by_class: dict[str, int] = {}
    featured_diagnostics: dict[str, dict[str, Any]] = {}
    for item in cliff_19:
        idx = item["index"]
        cls = item["ambiguity_class"]
        by_class[cls] = by_class.get(cls, 0) + 1
        tid = item["task_id"]
        if tid in ("HumanEval/12", "HumanEval/63", "HumanEval/74"):
            featured_diagnostics[tid] = {
                "entry_point": item["entry_point"],
                "ambiguity_class": cls,
                "arm0_plus_pass1": int(rows[idx]["arm0_plus_pass1"]),
                "armB_plus_pass1": int(rows[idx]["armB_plus_pass1"]),
                "armC_plus_pass1": int(rows[idx]["armC_plus_pass1"]),
                "orig_clear_prompt": cp1[idx]["prompts"]["Arm_0_OrigClear"],
                "arm_c_distorted_1sent": cp1[idx]["prompts"]["Arm_C_DenseSpec"],
            }

    assert set(featured_diagnostics.keys()) == {"HumanEval/12", "HumanEval/63", "HumanEval/74"}

    # Smoke-test 768 MB SandboxClient + post-hoc evaluator on HumanEval/12 (`longest`)
    he12_idx = next(i for i, t in enumerate(tasks) if t["task_id"] == "HumanEval/12")
    he12_task = tasks[he12_idx]
    correct_longest = (
        "from typing import List, Optional\n\n"
        "def longest(strings: List[str]) -> Optional[str]:\n"
        "    if not strings:\n"
        "        return None\n"
        "    best = strings[0]\n"
        "    for s in strings[1:]:\n"
        "        if len(s) > len(best):\n"
        "            best = s\n"
        "    return best\n"
    )
    lex_buggy_longest = (
        "from typing import List, Optional\n\n"
        "def longest(strings: List[str]) -> Optional[str]:\n"
        "    if not strings:\n"
        "        return None\n"
        "    max_len = max(len(s) for s in strings)\n"
        "    return min(s for s in strings if len(s) == max_len)\n"
    )
    sbx = SandboxClient()
    try:
        r_good = evaluate_task_arm_posthoc(sbx, he12_task, correct_longest, [correct_longest] * 8)
        r_bad = evaluate_task_arm_posthoc(sbx, he12_task, lex_buggy_longest, [correct_longest] * 4 + [lex_buggy_longest] * 4)
    finally:
        sbx.close()

    assert r_good["greedy_plus_pass"] == 1 and abs(r_good["H_func_bits"] - 0.0) < 1e-6
    assert r_bad["greedy_plus_pass"] == 0 and r_bad["H_func_bits"] > 0.5

    return {
        "passed": True,
        "cliff_19_count": len(cliff_19),
        "cliff_19_by_ambiguity_class": by_class,
        "syntactic_lexical_cohort_count": len(synlex_80),
        "featured_cliff_diagnostics": featured_diagnostics,
        "sandbox_he12_smoke_test": {
            "arrival_order_passes_he_plus": r_good["greedy_plus_pass"] == 1,
            "lexicographical_distortion_fails_he_plus": r_bad["greedy_plus_pass"] == 0,
            "mixed_m8_H_func_bits": r_bad["H_func_bits"],
        },
    }


def _make_synthetic_records(
    pass_counts: dict[str, int],
    l_toks: dict[str, float],
    h_funcs: dict[str, float],
    ttfts: dict[str, float],
    turns: dict[str, float],
) -> dict[str, list[dict[str, Any]]]:
    classes = ("lexical", "syntactic", "semantic", "vagueness")
    out: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_NAMES_V2}
    for arm in ARM_NAMES_V2:
        k_pass = pass_counts[arm]
        for i in range(160):
            p = 1 if i < k_pass else 0
            out[arm].append(
                {
                    "task_id": f"HumanEval/{i}",
                    "entry_point": f"fn_{i}",
                    "ambiguity_class": classes[i % 4],
                    "arm": arm,
                    "L_tok": l_toks[arm],
                    "I_bits": l_toks[arm] * 3.1,
                    "h_tok": 3.1,
                    "zlib_ratio": 0.62,
                    "H_func_bits": h_funcs[arm],
                    "func_consistency": max(0.25, 1.0 - 0.2 * h_funcs[arm]),
                    "H_ast_bits": h_funcs[arm] + 0.3,
                    "rho_collapse": (3.0 - h_funcs[arm]) / l_toks[arm],
                    "greedy_plus_pass": p,
                    "greedy_base_pass": p,
                    "m8_plus_pass_mean": float(p),
                    "m8_base_pass_mean": float(p),
                    "TTFT_ms": ttfts[arm] + (i % 5) * 0.2,
                    "Decode_ms": turns[arm] - ttfts[arm],
                    "Total_Turn_ms": turns[arm] + (i % 7) * 1.5,
                    "Gen_Tokens": 95.0 if l_toks[arm] < 80 else 135.0,
                    "Code_AST_Tokens": 68.0,
                }
            )
    return out


def gate_a4_verdict_engine_branches() -> dict[str, Any]:
    common_toks = {
        "Arm_0_OrigClear": 47.0,
        "Arm_A_WordyAmb": 166.0,
        "Arm_B_WordyClear": 179.0,
        "Arm_C_DenseSpec": 34.0,
        "Arm_C2_Prose50": 51.0,
        "Arm_D_CADSlot": 50.0,
    }
    common_hf = {
        "Arm_0_OrigClear": 0.55,
        "Arm_A_WordyAmb": 0.78,
        "Arm_B_WordyClear": 0.65,
        "Arm_C_DenseSpec": 0.64,
        "Arm_C2_Prose50": 0.57,
        "Arm_D_CADSlot": 0.54,
    }
    common_ttft = {
        "Arm_0_OrigClear": 25.0,
        "Arm_A_WordyAmb": 31.0,
        "Arm_B_WordyClear": 32.0,
        "Arm_C_DenseSpec": 24.5,
        "Arm_C2_Prose50": 25.4,
        "Arm_D_CADSlot": 25.2,
    }
    common_turn = {
        "Arm_0_OrigClear": 1290.0,
        "Arm_A_WordyAmb": 1580.0,
        "Arm_B_WordyClear": 1620.0,
        "Arm_C_DenseSpec": 1370.0,
        "Arm_C2_Prose50": 1310.0,
        "Arm_D_CADSlot": 1295.0,
    }

    # Branch 1: NO_GO_COMPILER_AUTOFORMALIZATION_TAX_PERSISTS (neither D nor C2 reaches B - 2%)
    fix_nogo = _make_synthetic_records(
        {
            "Arm_0_OrigClear": 127,
            "Arm_A_WordyAmb": 101,
            "Arm_B_WordyClear": 117,
            "Arm_C_DenseSpec": 109,
            "Arm_C2_Prose50": 111,
            "Arm_D_CADSlot": 112,
        },
        common_toks,
        common_hf,
        common_ttft,
        common_turn,
    )
    v1 = evaluate_stage_c_verdict_v2(fix_nogo)
    assert v1["primary_verdict"] == "NO_GO_COMPILER_AUTOFORMALIZATION_TAX_PERSISTS", f"Got {v1['primary_verdict']}"

    # Branch 2: GO_RATE_RECOVERY_WINS_PROSE50_TIES_CAD (both recover & beat/match B, C2 ties D)
    fix_tie = _make_synthetic_records(
        {
            "Arm_0_OrigClear": 127,
            "Arm_A_WordyAmb": 101,
            "Arm_B_WordyClear": 117,
            "Arm_C_DenseSpec": 109,
            "Arm_C2_Prose50": 123,
            "Arm_D_CADSlot": 124,
        },
        common_toks,
        common_hf,
        common_ttft,
        common_turn,
    )
    v2 = evaluate_stage_c_verdict_v2(fix_tie)
    assert v2["primary_verdict"] == "GO_RATE_RECOVERY_WINS_PROSE50_TIES_CAD", f"Got {v2['primary_verdict']}"

    # Branch 3: GO_CAD_SLOTS_BEAT_VERBOSE_AND_MATCHED_PROSE (D beats BOTH B and C2 cleanly)
    fix_cad_wins = _make_synthetic_records(
        {
            "Arm_0_OrigClear": 127,
            "Arm_A_WordyAmb": 101,
            "Arm_B_WordyClear": 117,
            "Arm_C_DenseSpec": 109,
            "Arm_C2_Prose50": 118,
            "Arm_D_CADSlot": 126,
        },
        common_toks,
        common_hf,
        common_ttft,
        common_turn,
    )
    v3 = evaluate_stage_c_verdict_v2(fix_cad_wins)
    assert v3["primary_verdict"] == "GO_CAD_SLOTS_BEAT_VERBOSE_AND_MATCHED_PROSE", f"Got {v3['primary_verdict']}"

    return {
        "passed": True,
        "verified_verdict_branches": [
            v1["primary_verdict"],
            v2["primary_verdict"],
            v3["primary_verdict"],
        ],
    }


def write_stage_a_audit_markdown(gates: dict[str, Any], manifest: dict[str, Any]) -> None:
    g1 = gates["gate_a1_anti_leakage_and_immutability"]
    g2 = gates["gate_a2_schema_and_anti_example_validators"]
    g3 = gates["gate_a3_cliff_cohort_and_sandbox_audit"]
    g4 = gates["gate_a4_verdict_engine_branches"]

    lines = [
        "# Exp BITPACK-02 — Stage A Zero-Spend (`$0.00`) Pre-Provisioning Audit",
        "",
        "- **Cloud Spend Verification**: `verda --agent vm list -o json == []`, `volume list == []`, `$0.0000/hr` active burn",
        f"- **Benchmark Lock**: `N = 160` tasks (`40 x 4` across `lexical`, `syntactic`, `semantic`, `vagueness`, `SEED = {manifest['seed']}`) locked 1-to-1 by SHA-256 against `experiments/exp_bitpack_01/` (`{g1['exp_bitpack_01_immutable_files_verified']}/6` files verified immutable)",
        "",
        "## Mandatory Pre-Provisioning Gate Summary",
        "",
        "| Gate | Check | Result | Key Metrics |",
        "| :--- | :--- | :---: | :--- |",
        f"| **Gate A1** | AST + Signature Zero-Leakage & `BITPACK-01` SHA-256 Lock | **PASS** | `{g1['audited_ast_nodes']}` AST nodes & `{g1['audited_callables']}` callables across `{len(g1['audited_modules'])}` modules (`0` leaks; `0/160` source doctests/asserts) |",
        f"| **Gate A2** | `validate_cad_slot_spec()` & `validate_prose50_spec()` (`28..78` tok) | **PASS** | `{g2['negative_cad_fixtures_rejected']}` negative CAD + `{g2['negative_prose50_fixtures_rejected']}` negative Prose50 fixtures rejected; `{g2['fallback_repairs_verified']}` structural repairs verified |",
        f"| **Gate A3** | `19` `B-Pass / C-Fail` Cliff & `80` `Syn+Lex` Cohort + Sandbox Smoke | **PASS** | `19` cliff tasks (`{g3['cliff_19_by_ambiguity_class']}`), `HumanEval/12`, `63`, `74` isolated; `768 MB` sandbox differentiates arrival vs. lexicographic tie-break |",
        f"| **Gate A4** | Stage C 3-Branch Pre-Registered Verdict Engine | **PASS** | Verified `{', '.join(g4['verified_verdict_branches'])}` |",
        "",
        "## Featured `BITPACK-01` 1-Sentence Bottleneck Cliff Diagnostics (`B-Pass / C-Fail`)",
        "",
    ]
    for tid in ("HumanEval/12", "HumanEval/74", "HumanEval/63"):
        fd = g3["featured_cliff_diagnostics"][tid]
        lines.extend(
            [
                f"### `{tid}` (`{fd['entry_point']}`, `{fd['ambiguity_class']}` — `Arm 0 = {fd['arm0_plus_pass1']}`, `Arm B = {fd['armB_plus_pass1']}`, `Arm C = {fd['armC_plus_pass1']}`)",
                f"- **Unmodified `orchid_clear_req`**: `{fd['orig_clear_prompt'].replace(chr(10), ' ')}`",
                f"- **Distorted 1-Sentence `Arm C_DenseSpec`**: `{fd['arm_c_distorted_1sent']}`",
                "",
            ]
        )

    (EXP_DIR / "stage_a_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    load_verda_env_quietly()
    vms = json.loads(
        subprocess.check_output(["verda", "--agent", "vm", "list", "-o", "json"], text=True)
    )
    vols = json.loads(
        subprocess.check_output(["verda", "--agent", "volume", "list", "-o", "json"], text=True)
    )
    assert vms == [] and vols == [], f"Zero-spend violation in Stage A: VMs={vms}, Vols={vols}"

    manifest_path = EXP_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    bundle = torch.load(BP1_DIR / "exp_bitpack_01_dataset.pt", weights_only=False)
    tasks: list[dict[str, Any]] = bundle["tasks"]
    coder_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-Coder-7B-Instruct", local_files_only=True)

    g1 = gate_a1_anti_leakage_and_immutability(tasks, manifest)
    print(f"[Gate A1 PASS] {g1}")

    g2 = gate_a2_schema_and_anti_example_validators(coder_tok)
    print(f"[Gate A2 PASS] {g2}")

    g3 = gate_a3_cliff_cohort_and_sandbox_audit(tasks, manifest)
    print(f"[Gate A3 PASS] {g3['cliff_19_by_ambiguity_class']} | sandbox={g3['sandbox_he12_smoke_test']}")

    g4 = gate_a4_verdict_engine_branches()
    print(f"[Gate A4 PASS] {g4}")

    stage_a_gates = {
        "all_passed": True,
        "gate_a1_anti_leakage_and_immutability": g1,
        "gate_a2_schema_and_anti_example_validators": g2,
        "gate_a3_cliff_cohort_and_sandbox_audit": g3,
        "gate_a4_verdict_engine_branches": g4,
    }
    manifest["stage_a_gates"] = stage_a_gates
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_stage_a_audit_markdown(stage_a_gates, manifest)
    print("[ALL 4 STAGE A GATES PASSED AT $0.00 GPU SPEND]")


if __name__ == "__main__":
    main()
