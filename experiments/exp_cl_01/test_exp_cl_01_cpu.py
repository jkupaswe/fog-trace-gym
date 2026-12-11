#!/usr/bin/env python3
"""Exp CL-01 Hard Stage A ($0.00 Local CPU) Unit Tests & Anti-Leakage Gate Verifier.

Verifies and asserts all 4 pre-registered Stage A CPU gates before ANY Verda API call:
- Gate A1 (Strict Anti-Leakage Signature & Split Disjointness):
  Inspects `cl01_verifiers.py` via `inspect.signature` and Python `ast` to prove ZERO functions
  or parameters accept `gold` / `ground_truth` / `label` / `target_answer`, and asserts `0`
  overlapping passage SHA-256 hashes across `Cal_40`, `Eval_Boundary_60`, and `Eval_Unbiased_140`.
- Gate A2 (Cohort A Failure Recovery & Natural False-Alarm Unit Tests):
  Tests `y_exec`, `y_ground`, and `y_cover` on `Exp SAE-04` Cohort A Pair 0 (Lions-Jaguars
  `field_goal` mixed into `touchdown` sum -> `y_exec` computes `"6"` overriding `"7"`),
  Pair 1 (Harlem crime `(4800-1700)/4800*100 = 64.58` safe AST + `y_cover` missing `74.2` +
  `argmin` returning `"Rape"`), and natural false-alarm cases (`"scored twice"`,
  `"14-yard touchdown in the 3rd quarter"`).
- Gate A3 (Kalman Calibration & Stagnation Unit Test):
  Verifies `R_cover > R_ground > R_schema > R_exec = 0`, `K_t in [0, 1]`, posterior damping
  `P_{t+1} = (1 - K_t) P_t + Q_proc`, and covariance inflation `P_t <- 0.85` when innovation
  persists under stagnant answers or Layer-20 cosine drift `< 0.02`.
- Gate A4 (Token-Budget Accounting Check):
  Verifies exact prompt + generated token tracking across all arms and enforces
  `total_gen_tokens(Arm 1 @ K*) >= max_closed_loop_gen_tokens`.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import torch

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

import cl01_verifiers  # noqa: E402
from cl01_kalman_and_eval import (  # noqa: E402
    calibrate_kalman_params,
    evaluate_stage_c_verdict,
    kalman_step,
    select_matched_budget_k_star,
    select_modal_initial_ledger,
    summarize_arm_metrics,
)
from cl01_verifiers import (  # noqa: E402
    eval_safe_arith_ast,
    run_all_sensors,
    y_cover,
    y_exec,
    y_ground,
)

FORBIDDEN_PARAM_SUBSTRINGS = (
    "gold",
    "ground_truth",
    "target_ans",
    "ref_ans",
    "true_ans",
    "label",
)


def run_gate_a1_anti_leakage_and_disjointness() -> dict[str, Any]:
    verifier_path = EXP_DIR / "cl01_verifiers.py"
    src = verifier_path.read_text(encoding="utf-8")
    tree = ast.parse(src)

    # 1. Inspect AST function definitions & parameters across entire `cl01_verifiers.py`
    ast_functions_checked: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            ast_functions_checked.append(node.name)
            all_args = (
                list(node.args.posonlyargs)
                + list(node.args.args)
                + list(node.args.kwonlyargs)
            )
            if node.args.vararg:
                all_args.append(node.args.vararg)
            if node.args.kwarg:
                all_args.append(node.args.kwarg)
            for arg in all_args:
                aname = arg.arg.lower()
                for bad in FORBIDDEN_PARAM_SUBSTRINGS:
                    assert bad not in aname, (
                        f"Anti-leakage violation in {node.name}({arg.arg}): contains `{bad}`"
                    )
                assert aname not in ("answer", "answers"), (
                    f"Anti-leakage violation in {node.name}({arg.arg}): ambiguous `answer` parameter"
                )

    # 2. Inspect exact live runtime signatures of the 3 external sensors + `run_all_sensors`
    expected_sig = ("passage", "question", "raw_model_output")
    sensor_sigs: dict[str, list[str]] = {}
    for fn in (y_exec, y_ground, y_cover, run_all_sensors):
        params = tuple(inspect.signature(fn).parameters.keys())
        assert params == expected_sig, f"Expected {fn.__name__}{expected_sig}, got {params}"
        sensor_sigs[fn.__name__] = list(params)

    # Also verify every callable exported by `cl01_verifiers`
    for name, obj in inspect.getmembers(cl01_verifiers, inspect.isfunction):
        for p in inspect.signature(obj).parameters:
            pl = p.lower()
            for bad in FORBIDDEN_PARAM_SUBSTRINGS:
                assert bad not in pl, f"Exported function {name}({p}) violated anti-leakage!"

    # 3. Verify 0 overlapping passage SHA-256 hashes across Cal_40, Eval_Boundary_60, Eval_Unbiased_140
    bundle = torch.load(EXP_DIR / "exp_cl_01_dataset.pt", weights_only=False)
    cal_40 = bundle["cal_40"]
    b60 = bundle["eval_boundary_60"]
    u140 = bundle["eval_unbiased_140"]
    assert len(cal_40) == 40 and len(b60) == 60 and len(u140) == 140

    h_cal = {d["passage_sha256"] for d in cal_40}
    h_b60 = {d["passage_sha256"] for d in b60}
    h_u140 = {d["passage_sha256"] for d in u140}
    assert len(h_cal & h_b60) == 0, "Passage leak between Cal_40 and Eval_Boundary_60!"
    assert len(h_cal & h_u140) == 0, "Passage leak between Cal_40 and Eval_Unbiased_140!"
    assert len(h_b60 & h_u140) == 0, "Passage leak between Eval_Boundary_60 and Eval_Unbiased_140!"

    return {
        "passed": True,
        "ast_functions_checked": len(ast_functions_checked),
        "sensor_signatures": sensor_sigs,
        "split_counts": {
            "Cal_40": len(cal_40),
            "Eval_Boundary_60": len(b60),
            "Eval_Unbiased_140": len(u140),
        },
        "unique_passages": {
            "Cal_40": len(h_cal),
            "Eval_Boundary_60": len(h_b60),
            "Eval_Unbiased_140": len(h_u140),
        },
        "cross_split_passage_overlaps": 0,
    }


def run_gate_a2_cohort_a_recovery_and_false_alarms() -> dict[str, Any]:
    bundle = torch.load(EXP_DIR / "exp_cl_01_dataset.pt", weights_only=False)
    b60_by_id = {d["prompt_id"]: d for d in bundle["eval_boundary_60"]}

    # --- Case 1: Exp SAE-04 Cohort A Pair 0 (Lions-Jaguars touchdowns vs field goal) ---
    p0 = b60_by_id["23057dbd-a603-4154-9972-f3da6d1704f7"]
    ledger_pair0 = json.dumps(
        {
            "target_category": "touchdown",
            "operation": "sum",
            "entries": [
                {
                    "entity": "Mikel Leshoure",
                    "category": "rushing_touchdown",
                    "expr": "3",
                    "quote": "ran in three consecutive touchdowns",
                },
                {
                    "entity": "Jason Hanson",
                    "category": "field_goal",
                    "expr": "1",
                    "quote": "Jason Hanson kicked a 42-yard field goal",
                },
                {
                    "entity": "Micheal Spurlock",
                    "category": "passing_touchdown",
                    "expr": "1",
                    "quote": "Micheal Spurlock caught a 5-yard touchdown pass",
                },
                {
                    "entity": "Joique Bell",
                    "category": "rushing_touchdown",
                    "expr": "1",
                    "quote": "10-yard touchdown run from Joique Bell",
                },
                {
                    "entity": "Justin Blackmon",
                    "category": "passing_touchdown",
                    "expr": "1",
                    "quote": "6-yard touchdown catch from Blaine Gabbert to Justin Blackmon",
                },
            ],
            "claimed_answer": "7",
        }
    )
    rep0 = run_all_sensors(p0["passage"], p0["question"], ledger_pair0)
    assert rep0["y_exec"]["exec_schema_err"] is False
    assert rep0["y_exec"]["exec_mismatch"] is True
    assert rep0["y_exec"]["exec_answer"] == "6", f"Expected '6', got {rep0['y_exec']}"
    assert rep0["y_ground"]["ground_unverified"] is False, f"Unexpected y_ground alarm: {rep0['y_ground']}"

    # --- Case 2: Exp SAE-04 Cohort A Pair 1 (Harlem crime drop: safe AST + y_cover + argmin -> "Rape") ---
    p1 = b60_by_id["91fddb15-6c0e-405c-bc27-b6dee3d04072"]
    ok_ast, val_ast, lits_ast, _ = eval_safe_arith_ast("(4800 - 1700) / 4800 * 100")
    assert ok_ast and abs(val_ast - 64.583333) < 1e-4 and lits_ast == [4800.0, 1700.0, 4800.0, 100.0]

    # 2a) Incomplete ledger using 1990->2000 count formula (4800->1700 = 64.58%) while omitting 74.2% rate sentence:
    # y_cover catches unaccounted `74.2` in the 1990-2013 precinct rate sentence!
    incomplete_pair1 = json.dumps(
        {
            "target_category": "crime_drop_percent",
            "operation": "argmin",
            "entries": [
                {
                    "entity": "Robbery",
                    "category": "crime_drop_percent",
                    "expr": "(4800 - 1700) / 4800 * 100",
                    "quote": "robberies dropped to 4,800 in 1990",
                },
                {
                    "entity": "Rape",
                    "category": "crime_drop_percent",
                    "expr": "67.5",
                    "quote": "the rape rate dropped 67.5%",
                },
            ],
            "claimed_answer": "Robbery",
        }
    )
    rep1_inc = run_all_sensors(p1["passage"], p1["question"], incomplete_pair1)
    assert rep1_inc["y_ground"]["ground_unverified"] is False
    assert rep1_inc["y_cover"]["cover_unaccounted"] is True
    flagged_nums_1 = {c["number"] for c in rep1_inc["y_cover"]["candidates"]}
    assert "74.2" in flagged_nums_1 or "89.4" in flagged_nums_1

    # 2b) Compare-matched rate ledger (Rape 67.5% vs Robbery 74.2%, or Rape 67.5% vs 1981->2000 Robbery (6500-1700)/6500*100=73.85%):
    # Safe AST + argmin deterministically overrides `claimed_answer="Robbery"` -> `"Rape"`!
    corrected_pair1 = json.dumps(
        {
            "target_category": "crime_drop_percent",
            "operation": "argmin",
            "entries": [
                {
                    "entity": "Rape",
                    "category": "crime_drop_percent",
                    "expr": "67.5",
                    "quote": "the rape rate dropped 67.5%",
                },
                {
                    "entity": "Robbery",
                    "category": "crime_drop_percent",
                    "expr": "74.2",
                    "quote": "the robbery rate dropped 74.2%",
                },
            ],
            "claimed_answer": "Robbery",
        }
    )
    rep1_fix = run_all_sensors(p1["passage"], p1["question"], corrected_pair1)
    assert rep1_fix["y_exec"]["exec_schema_err"] is False
    assert rep1_fix["y_exec"]["exec_mismatch"] is True
    assert rep1_fix["y_exec"]["exec_answer"] == "Rape"

    # Also test safe AST blocking unsafe Python expressions (`__import__('os')`, function calls, etc.)
    ok_bad, _, _, err_bad = eval_safe_arith_ast("__import__('os').system('echo pwn')")
    assert ok_bad is False and "disallowed AST node" in err_bad

    # --- Case 3: Natural word/false-alarm behaviors ("scored twice", "14-yard touchdown in the 3rd quarter") ---
    fa_passage = (
        "In the first half, receiver Calvin Johnson scored twice for Detroit. "
        "Later, Golden Tate caught a 14-yard touchdown in the 3rd quarter."
    )
    fa_question = "How many touchdowns did Detroit score?"
    fa_ledger = json.dumps(
        {
            "target_category": "touchdown",
            "operation": "sum",
            "entries": [
                {
                    "entity": "Calvin Johnson",
                    "category": "touchdown",
                    "expr": "2",
                    "quote": "Calvin Johnson scored twice",
                },
                {
                    "entity": "Golden Tate",
                    "category": "touchdown",
                    "expr": "1",
                    "quote": "caught a 14-yard touchdown",
                },
            ],
            "claimed_answer": "3",
        }
    )
    rep_fa = run_all_sensors(fa_passage, fa_question, fa_ledger)
    # "scored twice" grounds `2` cleanly, and "first" grounds `1`, so y_exec == "3" and y_ground == False,
    # WHILE "in the 3rd quarter" triggers a natural `y_cover` false alarm on `3` (unaccounted ordinal in a TD sentence)!
    assert rep_fa["y_exec"]["exec_answer"] == "3"
    assert rep_fa["y_ground"]["ground_unverified"] is False
    assert rep_fa["y_cover"]["cover_unaccounted"] is True
    assert any(c["number"] == "3" for c in rep_fa["y_cover"]["candidates"])

    return {
        "passed": True,
        "pair0_lions_jaguars_override": {
            "claimed": "7",
            "y_exec_override": rep0["y_exec"]["exec_answer"],
        },
        "pair1_harlem_crime": {
            "ast_4800_1700_pct": round(val_ast, 4),
            "incomplete_y_cover_flagged": sorted(flagged_nums_1),
            "argmin_override": rep1_fix["y_exec"]["exec_answer"],
        },
        "natural_false_alarm_test": {
            "scored_twice_grounded": not rep_fa["y_ground"]["ground_unverified"],
            "third_quarter_y_cover_false_alarm": rep_fa["y_cover"]["cover_unaccounted"],
        },
    }


def run_gate_a3_kalman_calibration_and_stagnation() -> dict[str, Any]:
    # Synthetic calibration records reflecting low schema noise, moderate ground noise, higher cover noise
    synth_cal: list[dict[str, Any]] = []
    # 20 already-correct items: cover fires 12 false alarms, ground fires 3 false alarms, schema fires 0
    for i in range(20):
        synth_cal.append(
            {
                "is_correct_t0": True,
                "exec_schema_err": False,
                "ground_unverified": i < 3,
                "cover_unaccounted": i < 12,
            }
        )
    # 20 wrong items: schema catches 5, ground catches 6, cover catches 5
    for i in range(20):
        synth_cal.append(
            {
                "is_correct_t0": False,
                "exec_schema_err": i < 5,
                "ground_unverified": i < 6,
                "cover_unaccounted": i < 5,
            }
        )

    tau_em_grid = {
        0.20: [1] * 27 + [0] * 13,
        0.35: [1] * 31 + [0] * 9,
        0.50: [1] * 29 + [0] * 11,
        0.65: [1] * 28 + [0] * 12,
    }
    tau_tok_grid = {0.20: 9800, 0.35: 7600, 0.50: 6200, 0.65: 5500}
    cal = calibrate_kalman_params(synth_cal, tau_em_grid, tau_tok_grid)

    assert (
        cal["R_cover"] > cal["R_ground"] > cal["R_schema"] > cal["R_exec"] == 0.0
    ), f"Unexpected noise hierarchy: {cal}"
    assert cal["tau_star"] == 0.35

    # Test low-P0 damping of noisy y_cover alarm (blocks PASS -> FAIL thrashing)
    dummy_cover_only = {
        "y_exec": {"exec_schema_err": False, "diagnostic": ""},
        "y_ground": {"ground_unverified": False, "diagnostic": ""},
        "y_cover": {"cover_unaccounted": True, "diagnostic": "[COVER_UNACCOUNTED] `3` in 3rd quarter"},
    }
    step_damp = kalman_step(
        p_t=0.075,
        sensor_report=dummy_cover_only,
        r_params=cal,
        tau_star=cal["tau_star"],
        step_idx=0,
    )
    assert 0.0 <= step_damp["k_gain"] <= 1.0
    assert step_damp["damped_alarm"] is True and step_damp["should_revise"] is False

    # Test high-P0 acceptance + posterior damping P_{t+1} = (1 - K_t) P_t + Q_proc
    dummy_ground = {
        "y_exec": {"exec_schema_err": False, "diagnostic": ""},
        "y_ground": {"ground_unverified": True, "diagnostic": "[GROUND_UNVERIFIED] missing quote"},
        "y_cover": {"cover_unaccounted": False, "diagnostic": ""},
    }
    step_act = kalman_step(
        p_t=0.65,
        sensor_report=dummy_ground,
        r_params=cal,
        tau_star=cal["tau_star"],
        step_idx=0,
    )
    assert 0.0 <= step_act["k_gain"] <= 1.0
    assert step_act["should_revise"] is True
    expected_p1 = (1.0 - step_act["k_gain"]) * 0.65 + 0.05
    assert abs(step_act["p_next"] - expected_p1) < 1e-4

    # Test Turn-1 stagnation covariance inflation (P_1 <- 0.85) via BOTH same-answer AND cosine drift < 0.02
    step_stag_ans = kalman_step(
        p_t=step_act["p_next"],
        sensor_report=dummy_ground,
        r_params=cal,
        tau_star=cal["tau_star"],
        step_idx=1,
        prev_exec_answer="7",
        curr_exec_answer="7",
        layer20_cosine_drift=0.09,
    )
    assert step_stag_ans["covariance_inflated"] is True
    assert abs(step_stag_ans["p_effective"] - 0.85) < 1e-6
    assert step_stag_ans["use_decomposition_reset"] is True

    step_stag_cos = kalman_step(
        p_t=0.12,
        sensor_report=dummy_ground,
        r_params=cal,
        tau_star=cal["tau_star"],
        step_idx=1,
        prev_exec_answer="7",
        curr_exec_answer="8",
        layer20_cosine_drift=0.011,
    )
    assert step_stag_cos["covariance_inflated"] is True
    assert abs(step_stag_cos["p_effective"] - 0.85) < 1e-6
    assert step_stag_cos["use_decomposition_reset"] is True

    # Also test modal initial ledger selection & P_0 bounds
    m_res = select_modal_initial_ledger(
        [
            {"y_exec": {"exec_schema_err": False, "exec_answer": "6"}},
            {"y_exec": {"exec_schema_err": False, "exec_answer": "6"}},
            {"y_exec": {"exec_schema_err": False, "exec_answer": "7"}},
        ],
        seq_nlls=[0.41, 0.44, 0.72],
    )
    assert m_res["modal_exec_answer"] == "6" and 0.05 <= m_res["p0"] <= 1.00

    return {
        "passed": True,
        "calibrated_noise": {
            "R_exec": cal["R_exec"],
            "R_schema": cal["R_schema"],
            "R_ground": cal["R_ground"],
            "R_cover": cal["R_cover"],
            "tau_star": cal["tau_star"],
        },
        "low_p0_cover_damped_k": step_damp["k_gain"],
        "high_p0_ground_active_k": step_act["k_gain"],
        "posterior_p_next": step_act["p_next"],
        "stagnation_inflated_p": step_stag_cos["p_effective"],
    }


def run_gate_a4_token_budget_and_verdict_accounting() -> dict[str, Any]:
    arm1_by_k = {k: k * 9200 for k in range(1, 17)}  # e.g. 9.2k gen tokens per sample across N=200
    cl_budgets = {
        "Arm_2a_1pass": 24500,
        "Arm_2a_ens": 69800,
        "Arm_2b_1init": 48200,
        "Arm_2b_3init": 106400,
        "Arm_3": 81500,
    }
    match = select_matched_budget_k_star(arm1_by_k, cl_budgets)
    assert match["k_star"] == 12
    assert match["arm1_gen_tokens_at_k_star"] >= match["max_closed_loop_gen_tokens"]

    # Verify insufficient K raises AssertionError cleanly
    raised = False
    try:
        select_matched_budget_k_star({k: k * 5000 for k in range(1, 11)}, cl_budgets)
    except AssertionError:
        raised = True
    assert raised, "select_matched_budget_k_star must fail loudly if Arm 1 budget < max closed-loop budget!"

    # Verify Stage C summary + verdict gate branches
    a0 = [0, 1] * 100
    s_base = summarize_arm_metrics(a0, [float(x) for x in a0], a0, prompt_tokens=90000, gen_tokens=9000)
    assert s_base["total_tokens"] == 99000
    assert s_base["em"]["mean"] == 0.50

    # Branch check: GO_KALMAN_GAIN_GATING_VALIDATED
    dummy_200 = {
        "Arm_0": summarize_arm_metrics([1] * 100 + [0] * 100, [1.0] * 100 + [0.0] * 100, [1] * 100 + [0] * 100, 90000, 9000),
        "Arm_1_at_K_star": summarize_arm_metrics([1] * 116 + [0] * 84, [1.0] * 116 + [0.0] * 84, [1] * 100 + [0] * 100, 1080000, 110400),
        "Arm_2a_1pass": summarize_arm_metrics([1] * 124 + [0] * 76, [1.0] * 124 + [0.0] * 76, [1] * 100 + [0] * 100, 130000, 24500),
        "Arm_2a_ens": summarize_arm_metrics([1] * 130 + [0] * 70, [1.0] * 130 + [0.0] * 70, [1] * 100 + [0] * 100, 380000, 69800),
        "Arm_2b_1init": summarize_arm_metrics([1] * 118 + [0] * 82, [1.0] * 118 + [0.0] * 82, [1] * 100 + [0] * 100, 250000, 48200),
        "Arm_2b_3init": summarize_arm_metrics(
            [1] * 90 + [0] * 10 + [1] * 36 + [0] * 64,
            [1.0] * 90 + [0.0] * 10 + [1.0] * 36 + [0.0] * 64,
            [1] * 100 + [0] * 100,
            510000,
            106400,
            t0_init_em_list=[1] * 100 + [1] * 30 + [0] * 70,
        ),
        "Arm_3": summarize_arm_metrics(
            [1] * 97 + [0] * 3 + [1] * 38 + [0] * 62,
            [1.0] * 97 + [0.0] * 3 + [1.0] * 38 + [0.0] * 62,
            [1] * 100 + [0] * 100,
            440000,
            81500,
            t0_init_em_list=[1] * 100 + [1] * 30 + [0] * 70,
        ),
    }
    dummy_60 = {k: v for k, v in dummy_200.items()}
    v_go = evaluate_stage_c_verdict(dummy_200, dummy_60)
    assert v_go["primary_verdict"] == "GO_KALMAN_GAIN_GATING_VALIDATED"

    return {
        "passed": True,
        "matched_k_star_test": match,
        "underbudget_assertion_tested": True,
        "verdict_engine_unit_test": v_go["primary_verdict"],
    }


def write_stage_a_audit_markdown(manifest: dict[str, Any], gate_results: dict[str, Any]) -> None:
    sp = manifest["splits"]
    g1 = gate_results["Gate_A1"]
    g2 = gate_results["Gate_A2"]
    g3 = gate_results["Gate_A3"]
    g4 = gate_results["Gate_A4"]

    lines = [
        "# Exp CL-01 — Stage A Zero-Spend ($0.00) CPU Harness & Anti-Leakage Audit",
        "",
        "- **Verda Resources Active**: `0 VMs`, `0 Volumes` (`$0.0000` GPU spend)",
        f"- **Model & Tokenizer**: `{manifest['model_id']}` (`local_files_only=True`, `SEED = {manifest['seed']}`)",
        f"- **Dataset Bundle**: `exp_cl_01_dataset.pt` (`{manifest['dataset_bundle_bytes'] / 1024:.1f} KB`, SHA-256 `{manifest['dataset_bundle_sha256'][:16]}...`)",
        "",
        "## 1. Passage-Disjoint Split Census (`0` Cross-Split Passage Overlap)",
        "",
        "| Split | Items (`N`) | Unique Passages | `number` / `span` | Prose Prompt Tokens (min / med / max) | Ledger Prompt Tokens (min / med / max) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sname in ("Cal_40", "Eval_Boundary_60", "Eval_Unbiased_140", "N_eval_200_combined"):
        s = sp[sname]
        pp = s["prose_prompt_tokens_min_med_max"]
        lp = s["ledger_prompt_tokens_min_med_max"]
        lines.append(
            f"| **`{sname}`** | `{s['n_items']}` | `{s['n_unique_passages']}` | "
            f"`{s['number_items']}` / `{s['span_items']}` | "
            f"`{pp[0]}` / `{pp[1]:.1f}` / `{pp[2]}` | "
            f"`{lp[0]}` / `{lp[1]:.1f}` / `{lp[2]}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Hard Stage A CPU Unit-Test Gates",
            "",
            f"- **Gate A1 (Anti-Leakage AST/Signature & Passage Disjointness)**: **PASS** — Checked `{g1['ast_functions_checked']}` AST function defs in `cl01_verifiers.py`; sensor signatures locked to `(passage, question, raw_model_output)` with zero `gold`/`answer`/`label` args; cross-split passage overlaps = `{g1['cross_split_passage_overlaps']}`.",
            f"- **Gate A2 (Cohort A Failure Recovery & Natural False Alarms)**: **PASS** — Pair 0 Lions–Jaguars (`field_goal` filtered out -> `y_exec` overrides `'7'` -> `'{g2['pair0_lions_jaguars_override']['y_exec_override']}'`); Pair 1 Harlem crime (`(4800-1700)/4800*100 = {g2['pair1_harlem_crime']['ast_4800_1700_pct']}`, `y_cover` catches `{g2['pair1_harlem_crime']['incomplete_y_cover_flagged']}`, `argmin` overrides `'Robbery'` -> `'{g2['pair1_harlem_crime']['argmin_override']}'`); `'scored twice'` grounded=`{g2['natural_false_alarm_test']['scored_twice_grounded']}`, `'3rd quarter'` `y_cover` natural false alarm=`{g2['natural_false_alarm_test']['third_quarter_y_cover_false_alarm']}`.",
            f"- **Gate A3 (Kalman Noise Hierarchy, Posterior Damping & Stagnation Inflation)**: **PASS** — Synthetic `Cal_40` fit `R_cover={g3['calibrated_noise']['R_cover']} > R_ground={g3['calibrated_noise']['R_ground']} > R_schema={g3['calibrated_noise']['R_schema']} > R_exec={g3['calibrated_noise']['R_exec']}`, `tau*={g3['calibrated_noise']['tau_star']}`; low-`P0` damped `K_0={g3['low_p0_cover_damped_k']}`; high-`P0` active `K_0={g3['high_p0_ground_active_k']} -> P_1={g3['posterior_p_next']}`; stagnation `cos_drift < 0.02` inflated `P_1 <- {g3['stagnation_inflated_p']}`.",
            f"- **Gate A4 (Matched-Budget Token Accounting & Verdict Engine)**: **PASS** — Enforces `gen_tokens(Arm 1 @ K*) >= max_closed_loop_gen_tokens` (`K*={g4['matched_k_star_test']['k_star']}`, `{g4['matched_k_star_test']['arm1_gen_tokens_at_k_star']} >= {g4['matched_k_star_test']['max_closed_loop_gen_tokens']}`) and raises `AssertionError` on under-budget `Arm 1`.",
            "",
        ]
    )
    (EXP_DIR / "stage_a_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    vms = json.loads(
        subprocess.check_output(["verda", "--agent", "vm", "list", "-o", "json"], text=True)
    )
    vols = json.loads(
        subprocess.check_output(["verda", "--agent", "volume", "list", "-o", "json"], text=True)
    )
    assert vms == [] and vols == [], f"Expected 0 Verda resources, found VMs={vms}, Vols={vols}"

    g1 = run_gate_a1_anti_leakage_and_disjointness()
    print(f"[test_cl01] Gate A1 PASS: {json.dumps(g1)}")
    g2 = run_gate_a2_cohort_a_recovery_and_false_alarms()
    print(f"[test_cl01] Gate A2 PASS: {json.dumps(g2)}")
    g3 = run_gate_a3_kalman_calibration_and_stagnation()
    print(f"[test_cl01] Gate A3 PASS: {json.dumps(g3)}")
    g4 = run_gate_a4_token_budget_and_verdict_accounting()
    print(f"[test_cl01] Gate A4 PASS: {json.dumps(g4)}")

    manifest_path = EXP_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["stage_a_gates"] = {
        "Gate_A1_Anti_Leakage_and_Passage_Disjointness_PASS": True,
        "Gate_A2_Cohort_A_Recovery_and_False_Alarms_PASS": True,
        "Gate_A3_Kalman_Calibration_and_Stagnation_PASS": True,
        "Gate_A4_Token_Budget_Accounting_PASS": True,
        "details": {
            "Gate_A1": g1,
            "Gate_A2": g2,
            "Gate_A3": g3,
            "Gate_A4": g4,
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_stage_a_audit_markdown(manifest, manifest["stage_a_gates"]["details"])
    print("[test_cl01] ALL 4 STAGE A GATES PASSED ($0.00 GPU spend). Ready for Stage B.")


if __name__ == "__main__":
    main()
