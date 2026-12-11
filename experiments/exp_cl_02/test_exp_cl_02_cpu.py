#!/usr/bin/env python3
"""Exp CL-02 Stage A ($0.00 Local CPU): Mandatory 4-Gate Zero-Leakage & Controller Unit Test Suite.

Asserts all 4 pre-registered Stage A CPU gates before ANY Verda API call:
- Gate A1 (AST Anti-Leakage & Split Disjointness):
  Walks `cl02_sensors.py`, `cl02_controller.py`, and `cl02_sandbox.py` via Python `ast` +
  `inspect.signature` asserting zero references to `canonical_solution`, `plus_input`,
  `base_input`, `cl02_ground_truth_eval`, `mbpp_plus`, or `mbpp_base`, and confirms `0`
  `task_id` or `entry_point` overlap between `Cal_50` and `Eval_200`.
- Gate A2 (Canonical Ground-Truth & Sensor Discrimination Unit Tests):
  Confirms `100.0%` (`250/250`) of `Cal_50 + Eval_200` `canonical_solution`s pass `mbpp_plus`,
  `mbpp_base`, and `y_public` within `1.5s` (`RLIMIT_AS = 768 MB`); tests `y_fuzz` and `y_spec`
  on synthetic buggy functions (passes `public_assert`, crashes/mutates/fails on boundary) and
  synthetic false alarms (valid domain `ValueError` and hallucinated `y_spec`), plus timeout &
  memory-cap isolation tests.
- Gate A3 (Kalman Gain + Metropolis Energy Gate Unit Test):
  Verifies observable energy `E(C)`, Metropolis acceptance `E(C_{t+1}) < E(C_t) - 1e-6`,
  and non-stationary covariance inflation (`P_1 <- 0.85` ONLY on persistent `public_fail` or
  changing/crashing failure under `D_0 > 0`, NEVER on unchanged static `y_spec`-only alarms).
- Gate A4 (Eager `Gemma2ForCausalLM` Dry Run & Token Accounting):
  Dry-runs batched generation, markdown-fence stripping, NLL extraction, `run_arm3_code_loop`
  (explicitly charging `y_spec` tokens), and `select_matched_budget_k_star` on a miniature
  `Gemma2ForCausalLM(_attn_implementation="eager")` on local CPU.
"""

from __future__ import annotations

import ast
import inspect
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import torch
from transformers import Gemma2Config, Gemma2ForCausalLM

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

import cl02_controller  # noqa: E402
from cl02_controller import (  # noqa: E402
    INFLATED_P,
    PUBLIC_FAIL_PENALTY,
    Q_PROC,
    compute_sensor_energy,
    kalman_code_step,
    metropolis_accept,
    select_matched_budget_k_star,
    select_mbr_exec_candidate,
    select_modal_code_candidate,
)
from cl02_ground_truth_eval import evaluate_ground_truth  # noqa: E402
from cl02_scoring import calibrate_cl02_params, evaluate_stage_c_code_verdict, summarize_code_arm_metrics  # noqa: E402
import cl02_sensors  # noqa: E402
from cl02_sensors import (  # noqa: E402
    evaluate_candidate_sensors,
    extract_python_code,
    parse_blind_spec_asserts,
    y_fuzz,
    y_public,
    y_spec,
)
from run_exp_cl_02_gpu import (  # noqa: E402
    batched_generate_from_prompt_ids,
    extract_sequence_mean_nll,
    run_arm3_code_loop,
)

FORBIDDEN_TOKENS = (
    "canonical_solution",
    "plus_input",
    "base_input",
    "cl02_ground_truth_eval",
    "mbpp_plus",
    "mbpp_base",
    "gold_answer",
)


class DummyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return 2 if tok_str == "<end_of_turn>" else 3

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = True,
        add_generation_prompt: bool = True,
    ) -> list[int]:
        _ = (tokenize, add_generation_prompt)
        txt = messages[0]["content"]
        return [10 + (ord(ch) % 40) for ch in txt[:48]]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        _ = (token_ids, skip_special_tokens)
        return "```python\ndef dummy_fn(x):\n    return x + 1\n```"


def verify_zero_verda_resources() -> None:
    vms = json.loads(
        subprocess.check_output(["verda", "--agent", "vm", "list", "-o", "json"], text=True, timeout=15)
    )
    vols = json.loads(
        subprocess.check_output(["verda", "--agent", "volume", "list", "-o", "json"], text=True, timeout=15)
    )
    assert vms == [], f"Expected 0 active Verda VMs during Stage A, found {vms}"
    assert vols == [], f"Expected 0 active Verda volumes during Stage A, found {vols}"


def test_gate_a1_anti_leakage_and_disjointness() -> dict[str, Any]:
    audited_files = [
        EXP_DIR / "cl02_sensors.py",
        EXP_DIR / "cl02_controller.py",
        EXP_DIR / "cl02_sandbox.py",
    ]
    ast_node_counts: dict[str, int] = {}

    for fpath in audited_files:
        src = fpath.read_text(encoding="utf-8")
        src_low = src.lower()
        for bad in FORBIDDEN_TOKENS:
            assert bad not in src_low, f"Forbidden token `{bad}` found in {fpath.name}!"

        tree = ast.parse(src, filename=str(fpath))
        n_nodes = 0
        for node in ast.walk(tree):
            n_nodes += 1
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for bad in FORBIDDEN_TOKENS:
                        assert bad not in alias.name.lower()
            elif isinstance(node, ast.ImportFrom):
                mod_name = (node.module or "").lower()
                for bad in FORBIDDEN_TOKENS:
                    assert bad not in mod_name
                for alias in node.names:
                    for bad in FORBIDDEN_TOKENS:
                        assert bad not in alias.name.lower()
            elif isinstance(node, ast.Name):
                for bad in FORBIDDEN_TOKENS:
                    assert bad not in node.id.lower()
            elif isinstance(node, ast.Attribute):
                for bad in FORBIDDEN_TOKENS:
                    assert bad not in node.attr.lower()
            elif isinstance(node, ast.arg):
                for bad in FORBIDDEN_TOKENS:
                    assert bad not in node.arg.lower()
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                for bad in FORBIDDEN_TOKENS:
                    assert bad not in node.value.lower()
        ast_node_counts[fpath.name] = n_nodes

    allowed_sensor_params = {
        "prompt",
        "entry_point",
        "public_assert",
        "candidate_code",
        "blind_spec_asserts",
        "clearing_diagnostics",
        "is_reset_turn",
        "raw_spec_output",
        "target_max",
    }
    checked_sensor_sigs: dict[str, list[str]] = {}
    for name, fn in inspect.getmembers(cl02_sensors, inspect.isfunction):
        if name.startswith("_") or fn.__module__ != cl02_sensors.__name__:
            continue
        params = list(inspect.signature(fn).parameters.keys())
        checked_sensor_sigs[name] = params
        for p in params:
            assert p in allowed_sensor_params, f"Disallowed sensor parameter `{p}` in `{name}`"
            for bad in FORBIDDEN_TOKENS:
                assert bad not in p.lower()

    checked_ctrl_sigs: dict[str, list[str]] = {}
    for name, fn in inspect.getmembers(cl02_controller, inspect.isfunction):
        if name.startswith("_") or fn.__module__ != cl02_controller.__name__:
            continue
        params = list(inspect.signature(fn).parameters.keys())
        checked_ctrl_sigs[name] = params
        for p in params:
            for bad in FORBIDDEN_TOKENS:
                assert bad not in p.lower(), f"Forbidden controller param `{p}` in `{name}`"

    bundle = torch.load(EXP_DIR / "exp_cl_02_dataset.pt", weights_only=False)
    cal_50 = bundle["cal_50"]
    eval_200 = bundle["eval_200"]
    assert len(cal_50) == 50, f"Expected 50 Cal_50 tasks, got {len(cal_50)}"
    assert len(eval_200) == 200, f"Expected 200 Eval_200 tasks, got {len(eval_200)}"

    cal_ids = {t["task_id"] for t in cal_50}
    eval_ids = {t["task_id"] for t in eval_200}
    cal_eps = {t["entry_point"] for t in cal_50}
    eval_eps = {t["entry_point"] for t in eval_200}
    assert len(cal_ids) == 50 and len(eval_ids) == 200
    assert len(cal_eps) == 50 and len(eval_eps) == 200
    assert len(cal_ids & eval_ids) == 0, "Task ID overlap detected between Cal_50 and Eval_200!"
    assert len(cal_eps & eval_eps) == 0, "Entry-point overlap detected between Cal_50 and Eval_200!"

    max_prompt_toks = max(t["n_prompt_code"] for t in cal_50 + eval_200)
    assert max_prompt_toks <= 320, f"Prompt exceeded 320 tokens: {max_prompt_toks}"

    return {
        "passed": True,
        "ast_nodes_audited": ast_node_counts,
        "sensor_signatures_verified": checked_sensor_sigs,
        "controller_signatures_verified": checked_ctrl_sigs,
        "cal_50_count": len(cal_50),
        "eval_200_count": len(eval_200),
        "task_id_overlap": 0,
        "entry_point_overlap": 0,
        "max_code_prompt_tokens": max_prompt_toks,
    }


def test_gate_a2_canonical_and_sensor_discrimination() -> dict[str, Any]:
    t0 = time.time()
    bundle = torch.load(EXP_DIR / "exp_cl_02_dataset.pt", weights_only=False)
    all_250 = bundle["cal_50"] + bundle["eval_200"]
    assert len(all_250) == 250

    pub_pass_cnt = 0
    base_pass_cnt = 0
    plus_pass_cnt = 0
    for t in all_250:
        yp = y_public(t["prompt"], t["entry_point"], t["public_assert"], t["canonical_solution"])
        gt = evaluate_ground_truth(
            t["canonical_solution"],
            mbpp_base_script=t["mbpp_base_script"],
            mbpp_plus_script=t["mbpp_plus_script"],
            timeout_sec=1.5,
        )
        if not yp["public_fail"]:
            pub_pass_cnt += 1
        if gt["base_pass"]:
            base_pass_cnt += 1
        if gt["plus_pass"]:
            plus_pass_cnt += 1

    assert pub_pass_cnt == 250, f"Canonical y_public pass={pub_pass_cnt}/250"
    assert base_pass_cnt == 250, f"Canonical mbpp_base pass={base_pass_cnt}/250"
    assert plus_pass_cnt == 250, f"Canonical mbpp_plus pass={plus_pass_cnt}/250"

    # Synthetic Bug 1: passes public_assert on non-empty list, crashes on empty list `[]` (`ZeroDivisionError`)
    buggy_empty = "def mean_val(xs):\n    return sum(xs) / len(xs)\n"
    pub_assert_1 = "assert mean_val([2, 4, 6]) == 4.0"
    rep_bug1_pub = y_public("Compute mean", "mean_val", pub_assert_1, buggy_empty)
    rep_bug1_fuzz = y_fuzz("Compute mean", "mean_val", pub_assert_1, buggy_empty)
    assert rep_bug1_pub["public_fail"] is False
    assert rep_bug1_fuzz["fuzz_fail"] is True and rep_bug1_fuzz["fuzz_fail_frac"] > 0.0
    assert any("ZeroDivisionError" in d for d in rep_bug1_fuzz["fuzz_diags"])

    # Synthetic Bug 2: passes public_assert, mutates input list in-place while returning a value
    buggy_mut = "def pop_last_and_sum(xs):\n    xs.pop()\n    return sum(xs)\n"
    pub_assert_2 = "assert pop_last_and_sum([1, 2, 10]) == 3"
    rep_bug2 = evaluate_candidate_sensors("Sum all but last", "pop_last_and_sum", pub_assert_2, buggy_mut, [])
    assert rep_bug2["public_fail"] is False
    assert rep_bug2["fuzz_fail"] is True
    assert any(
        ("mutated input container" in d) or ("IndexError" in d) for d in rep_bug2["fuzz_diags"]
    )

    # Synthetic Bug 3: off-by-one boundary bug passing `y_public` and `y_fuzz`, caught by blinded `y_spec`
    buggy_off_by_one = "def clamp_nonneg(x):\n    return x if x > 1 else 0\n"
    pub_assert_3 = "assert clamp_nonneg(5) == 5"
    spec_3 = parse_blind_spec_asserts(
        "assert clamp_nonneg(5) == 5\nassert clamp_nonneg(1) == 1\nassert clamp_nonneg(-4) == 0",
        "clamp_nonneg",
        pub_assert_3,
    )
    assert len(spec_3) == 2  # duplicate of public_assert filtered out!
    rep_bug3 = evaluate_candidate_sensors("Clamp at 0", "clamp_nonneg", pub_assert_3, buggy_off_by_one, spec_3)
    assert rep_bug3["public_fail"] is False and rep_bug3["fuzz_fail"] is False
    assert rep_bug3["spec_fail"] is True and abs(rep_bug3["spec_fail_frac"] - 0.5) < 1e-6

    # Synthetic False Alarm 1 (`y_fuzz` natural noise on domain-restricted function raising valid `ValueError` on `-1`)
    valid_domain_fn = (
        "def factorial_pos(n):\n"
        "    if n < 0:\n"
        "        raise ValueError('negative domain')\n"
        "    out = 1\n"
        "    for i in range(2, n + 1):\n"
        "        out *= i\n"
        "    return out\n"
    )
    rep_fa_fuzz = y_fuzz("Factorial for n>=0", "factorial_pos", "assert factorial_pos(4) == 24", valid_domain_fn)
    assert rep_fa_fuzz["fuzz_fail"] is True

    # Synthetic False Alarm 2 (`y_spec` hallucinated wrong expected value on valid function)
    valid_double = "def double_num(x):\n    return x * 2\n"
    rep_fa_spec = y_spec(
        "Double x",
        "double_num",
        "assert double_num(3) == 6",
        valid_double,
        ["assert double_num(0) == 999"],
    )
    assert rep_fa_spec["spec_fail"] is True and rep_fa_spec["spec_fail_frac"] == 1.0

    # Sandbox Isolation Tests: Infinite Loop Timeout (`1.5s`) & `768 MB` Memory Bomb
    t_inf = time.time()
    rep_inf = y_public("Infinite", "hang_fn", "assert hang_fn(1) == 1", "def hang_fn(x):\n    while True:\n        pass\n")
    inf_elapsed = time.time() - t_inf
    assert rep_inf["public_fail"] is True and "TimeoutError" in rep_inf["public_diag"]
    assert inf_elapsed < 3.0

    rep_oom = y_public(
        "Memory bomb",
        "oom_fn",
        "assert oom_fn(1) == 1",
        "def oom_fn(x):\n    buf = bytearray(900 * 1024 * 1024)\n    return len(buf)\n",
    )
    assert rep_oom["public_fail"] is True

    # Confirm sandbox fork-server stayed completely healthy after timeout & OOM
    rep_after = y_public("Healthy check", "double_num", "assert double_num(3) == 6", valid_double)
    assert rep_after["public_fail"] is False

    return {
        "passed": True,
        "canonical_250_y_public_pass": f"{pub_pass_cnt}/250 (100.0%)",
        "canonical_250_mbpp_base_pass": f"{base_pass_cnt}/250 (100.0%)",
        "canonical_250_mbpp_plus_pass": f"{plus_pass_cnt}/250 (100.0%)",
        "canonical_verification_wall_sec": round(time.time() - t0, 2),
        "synthetic_bug_catches_verified": [
            "empty_list_ZeroDivisionError_caught_by_y_fuzz",
            "in_place_input_mutation_caught_by_y_fuzz",
            "boundary_off_by_one_caught_by_y_spec",
        ],
        "synthetic_false_alarms_verified": [
            "valid_domain_ValueError_triggers_natural_y_fuzz_noise",
            "hallucinated_y_spec_expected_value_triggers_natural_y_spec_noise",
        ],
        "sandbox_timeout_and_768MB_rlimit_verified": True,
    }


def test_gate_a3_kalman_and_metropolis_energy() -> dict[str, Any]:
    # 1. Verify emergent calibration noise hierarchy R_spec > R_fuzz > R_public = 0.0
    synth_cal_records = (
        # fuzz: 2 FA, 9 TC => (2.5)/(9.5) = 0.263158
        [{"public_fail": False, "fuzz_fail": True, "spec_fail": False, "mbpp_plus_pass": True}] * 2
        + [{"public_fail": False, "fuzz_fail": True, "spec_fail": False, "mbpp_plus_pass": False}] * 9
        # spec: 11 FA, 4 TC => (11.5)/(4.5) = 2.555556
        + [{"public_fail": False, "fuzz_fail": False, "spec_fail": True, "mbpp_plus_pass": True}] * 11
        + [{"public_fail": False, "fuzz_fail": False, "spec_fail": True, "mbpp_plus_pass": False}] * 4
        + [{"public_fail": False, "fuzz_fail": False, "spec_fail": False, "mbpp_plus_pass": True}] * 24
    )
    cal_fit = calibrate_cl02_params(synth_cal_records)
    r_fuzz = cal_fit["R_fuzz"]
    r_spec = cal_fit["R_spec"]
    assert cal_fit["R_public"] == 0.0 < r_fuzz < r_spec

    # 2. Verify observable energy formula E(C) & strict Metropolis gate
    rep_clean = {"public_fail": False, "fuzz_fail_frac": 0.0, "spec_fail_frac": 0.0}
    rep_spec1 = {"public_fail": False, "fuzz_fail_frac": 0.0, "spec_fail_frac": 1.0 / 3.0}
    rep_fuzz1 = {"public_fail": False, "fuzz_fail_frac": 0.2, "spec_fail_frac": 0.0}
    rep_pub_fail = {"public_fail": True, "fuzz_fail_frac": 0.0, "spec_fail_frac": 0.0}

    e_clean = compute_sensor_energy(rep_clean, cal_fit)
    e_spec1 = compute_sensor_energy(rep_spec1, cal_fit)
    e_fuzz1 = compute_sensor_energy(rep_fuzz1, cal_fit)
    e_pub_fail = compute_sensor_energy(rep_pub_fail, cal_fit)

    assert e_clean == 0.0
    assert abs(e_spec1 - ((1.0 / 3.0) / r_spec)) < 1e-6
    assert abs(e_fuzz1 - (0.2 / r_fuzz)) < 1e-6
    assert e_pub_fail == PUBLIC_FAIL_PENALTY >= 10000.0

    # A y_public-failing proposal NEVER overwrites a y_public-passing state
    assert metropolis_accept(e_fuzz1, e_pub_fail) is False
    assert metropolis_accept(e_spec1, e_pub_fail) is False
    # Equal energy NEVER overwrites (prevents neutral random-walk drift)
    assert metropolis_accept(e_spec1, e_spec1) is False
    # Strictly lower energy DOES overwrite
    assert metropolis_accept(e_pub_fail, e_fuzz1) is True
    assert metropolis_accept(e_fuzz1, e_spec1) is True
    assert metropolis_accept(e_spec1, e_clean) is True

    # 3. Verify Kalman gain damping at low prior uncertainty (unanimous modal cluster D_0 = 0 => P_0 = 0.05)
    rep_only_spec = {
        "public_fail": False,
        "fuzz_fail": False,
        "fuzz_fail_frac": 0.0,
        "fuzz_diags": [],
        "spec_fail": True,
        "spec_fail_frac": 0.333333,
        "spec_diags": ["[SPEC_FAIL] hallucinated assert"],
        "failure_signature": ("", (), ("assert f(0) == 999",)),
    }
    ks_damped = kalman_code_step(
        p_t=0.05,
        d0_functional=0.0,
        curr_rep=rep_only_spec,
        r_params=cal_fit,
        tau_star=0.25,
        step_idx=0,
    )
    assert ks_damped["should_revise"] is False and ks_damped["damped_alarm"] is True
    assert ks_damped["k_gain"] < 0.25

    # 4. Verify non-stationary covariance inflation at Turn 1 -> Turn 2:
    # Case 4a: Static unchanged `y_spec`-only disagreement MUST NOT inflate P_1 even when D_0 = 0.667 > 0!
    ks_static_spec = kalman_code_step(
        p_t=0.12,
        d0_functional=0.666667,
        curr_rep=rep_only_spec,
        r_params=cal_fit,
        tau_star=0.25,
        step_idx=1,
        prev_rep=rep_only_spec,
        last_proposal_rep=rep_only_spec,
    )
    assert ks_static_spec["covariance_inflated"] is False
    assert ks_static_spec["use_reset_temp"] is False
    assert ks_static_spec["should_revise"] is False  # 0.12 / (0.12 + 2.555) = 0.0448 < 0.25!

    # Case 4b: Persistent `public_fail` MUST inflate P_1 <- 0.85 and enable reset temp
    rep_pub_err = {
        "public_fail": True,
        "public_diag": "[PUBLIC_FAIL] AssertionError",
        "fuzz_fail": False,
        "spec_fail": False,
        "failure_signature": ("AssertionError", (), ()),
    }
    ks_pub_persist = kalman_code_step(
        p_t=Q_PROC,
        d0_functional=0.666667,
        curr_rep=rep_pub_err,
        r_params=cal_fit,
        tau_star=0.25,
        step_idx=1,
        prev_rep=rep_pub_err,
        last_proposal_rep=rep_pub_err,
    )
    assert ks_pub_persist["covariance_inflated"] is True
    assert ks_pub_persist["p_effective"] == INFLATED_P
    assert ks_pub_persist["use_reset_temp"] is True
    assert ks_pub_persist["should_revise"] is True

    # Case 4c: Active `fuzz_fail` crash or changed failure signature under D_0 > 0 MUST inflate P_1 <- 0.85
    rep_fuzz_crash = {
        "public_fail": False,
        "fuzz_fail": True,
        "fuzz_fail_frac": 0.2,
        "fuzz_diags": ["[FUZZ_FAIL] ZeroDivisionError"],
        "spec_fail": False,
        "failure_signature": ("", ("Probe raised ZeroDivisionError",), ()),
    }
    ks_fuzz_nonstat = kalman_code_step(
        p_t=0.10,
        d0_functional=0.666667,
        curr_rep=rep_fuzz_crash,
        r_params=cal_fit,
        tau_star=0.25,
        step_idx=1,
        prev_rep=rep_only_spec,
        last_proposal_rep=rep_fuzz_crash,
    )
    assert ks_fuzz_nonstat["covariance_inflated"] is True
    assert ks_fuzz_nonstat["p_effective"] == INFLATED_P
    assert ks_fuzz_nonstat["should_revise"] is True

    return {
        "passed": True,
        "synthetic_calibrated_R_fuzz": r_fuzz,
        "synthetic_calibrated_R_spec": r_spec,
        "energy_ordering": [e_clean, round(e_spec1, 4), round(e_fuzz1, 4), e_pub_fail],
        "static_yspec_inflation_blocked": True,
        "nonstationary_crash_inflation_triggered": True,
    }


def test_gate_a4_eager_gemma2_dry_run_and_budget_lock() -> dict[str, Any]:
    # 1. Markdown fence & trailing top-level self-test assert/print stripping
    fenced_raw = (
        "Here is the implementation:\n"
        "```python\n"
        "def dummy_fn(x):\n"
        "    return x + 1\n\n"
        "print(dummy_fn(2))\n"
        "assert dummy_fn(2) == 3\n"
        "```\n"
    )
    stripped = extract_python_code(fenced_raw, "dummy_fn")
    assert "```" not in stripped
    assert "print(" not in stripped and "assert " not in stripped
    assert "def dummy_fn(x):" in stripped

    # 2. Miniature eager Gemma2ForCausalLM CPU dry run
    cfg = Gemma2Config(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
        attn_logit_softcapping=50.0,
        final_logit_softcapping=30.0,
        _attn_implementation="eager",
    )
    tiny_model = Gemma2ForCausalLM(cfg).eval()
    tok = DummyTokenizer()

    prompts = [[11, 12, 13, 14, 15], [16, 17, 18, 19, 20, 21, 22]]
    gens = batched_generate_from_prompt_ids(
        model=tiny_model,
        tok=tok,
        prompt_ids_list=prompts,
        max_new_tokens=8,
        temperature=0.2,
        micro_batch_size=2,
        seed_offset=1,
    )
    assert len(gens) == 2 and all(g["n_gen_tokens"] >= 1 for g in gens)

    nlls = extract_sequence_mean_nll(
        model=tiny_model,
        tok=tok,
        prompt_ids_list=prompts,
        gen_ids_list=[g["gen_ids"] for g in gens],
        micro_batch_size=2,
    )
    assert len(nlls) == 2 and all(x > 0.0 for x in nlls)

    # 3. End-to-end Arm 3 loop dry run verifying y_spec tokens are explicitly charged in Arm 3 budget
    dummy_tasks = [
        {
            "task_id": "Mbpp/999001",
            "entry_point": "dummy_fn",
            "prompt": "Write dummy_fn(x) returning x + 1.\n\nExample:\nassert dummy_fn(2) == 3",
            "public_assert": "assert dummy_fn(2) == 3",
        },
        {
            "task_id": "Mbpp/999002",
            "entry_point": "dummy_fn",
            "prompt": "Write dummy_fn(x) returning x + 2.\n\nExample:\nassert dummy_fn(2) == 4",
            "public_assert": "assert dummy_fn(2) == 4",
        },
    ]
    dummy_init_states = []
    for i, t in enumerate(dummy_tasks):
        reps_3 = [
            evaluate_candidate_sensors(t["prompt"], t["entry_point"], t["public_assert"], gens[i]["text"], [])
            for _ in range(3)
        ]
        modal_info = select_modal_code_candidate(reps_3, [nlls[i], nlls[i] + 0.1, nlls[i] + 0.2])
        mbr_idx = select_mbr_exec_candidate(reps_3, [nlls[i], nlls[i] + 0.1, nlls[i] + 0.2])
        assert 0 <= mbr_idx < 3
        dummy_init_states.append(
            {
                "gens_3": [gens[i]] * 3,
                "nlls_3": [nlls[i]] * 3,
                "reports_3": reps_3,
                "blind_spec_asserts": [],
                "yspec_prompt_tokens": 55,
                "yspec_gen_tokens": 37,
                "sum3_prompt_tokens": gens[i]["n_prompt_tokens"] * 3,
                "sum3_gen_tokens": gens[i]["n_gen_tokens"] * 3,
                "modal_info": modal_info,
            }
        )

    arm3_dry = run_arm3_code_loop(
        tasks=dummy_tasks,
        init_states=dummy_init_states,
        r_params={"R_fuzz": 0.4, "R_spec": 1.6},
        tau_star=0.25,
        model=tiny_model,
        tok=tok,
    )
    assert len(arm3_dry) == 2
    # Task 0 passes y_public immediately (0 repair turns) -> gen_tokens MUST equal sum3_gen + yspec_gen (37)
    assert arm3_dry[0]["gen_tokens"] == dummy_init_states[0]["sum3_gen_tokens"] + 37
    # Task 1 fails y_public -> executes Turn 1 & Turn 2 -> gen_tokens > sum3_gen + 37
    assert arm3_dry[1]["gen_tokens"] > dummy_init_states[1]["sum3_gen_tokens"] + 37

    # 4. Verify matched-budget K* lock & Stage C verdict engine
    arm1_cum = {k: k * 14500 for k in range(1, 11)}
    cl_budgets = {
        "Arm_2a_1pass": 21000,
        "Arm_2a_ens": 44000,
        "Arm_2b": 69500,
        "Arm_3": 61200,
    }
    lock = select_matched_budget_k_star(arm1_cum, cl_budgets)
    assert lock["k_star"] == 5
    assert lock["arm1_gen_tokens_at_k_star"] == 72500 >= max(cl_budgets.values())

    # Smoke-test Stage C verdict boundary
    s_mock = {
        "Arm_0": summarize_code_arm_metrics([1] * 120 + [0] * 80, [1] * 140 + [0] * 60, [1] * 120 + [0] * 80, 1000, 14000),
        "Arm_1_PublicFirst_at_K_star": summarize_code_arm_metrics([1] * 136 + [0] * 64, [1] * 155 + [0] * 45, [1] * 120 + [0] * 80, 5000, 72500),
        "Arm_1_MBR_Exec_at_K_star": summarize_code_arm_metrics([1] * 140 + [0] * 60, [1] * 158 + [0] * 42, [1] * 120 + [0] * 80, 5000, 72500),
        "Arm_2a_1pass": summarize_code_arm_metrics([1] * 130 + [0] * 70, [1] * 150 + [0] * 50, [1] * 120 + [0] * 80, 2000, 21000, t0_plus_list=[1] * 120 + [0] * 80),
        "Arm_2a_ens": summarize_code_arm_metrics([1] * 142 + [0] * 58, [1] * 160 + [0] * 40, [1] * 120 + [0] * 80, 3000, 44000, t0_plus_list=[1] * 140 + [0] * 60),
        "Arm_2b": summarize_code_arm_metrics([0] * 10 + [1] * 132 + [0] * 58, [1] * 156 + [0] * 44, [1] * 120 + [0] * 80, 4500, 69500, yspec_gen_tokens_included=8000, t0_plus_list=[1] * 140 + [0] * 60),
        "Arm_3": summarize_code_arm_metrics([1] * 150 + [0] * 50, [1] * 166 + [0] * 34, [1] * 120 + [0] * 80, 4000, 61200, yspec_gen_tokens_included=8000, t0_plus_list=[1] * 140 + [0] * 60),
    }
    v_go = evaluate_stage_c_code_verdict(s_mock)
    assert v_go["primary_verdict"] == "GO_KALMAN_CODE_CONTROL_VALIDATED"

    return {
        "passed": True,
        "eager_gemma2_cpu_forward_and_generate_ok": True,
        "markdown_fence_and_selftest_strip_ok": True,
        "yspec_token_charging_verified": True,
        "matched_budget_lock_test": lock,
        "stage_c_verdict_smoke_test": v_go["primary_verdict"],
    }


def write_stage_a_audit_md(manifest: dict[str, Any], gate_details: dict[str, Any]) -> None:
    census = manifest["canonical_verification_census"]
    cal_s = manifest["splits"]["Cal_50"]
    ev_s = manifest["splits"]["Eval_200"]
    g1 = gate_details["Gate_A1"]
    g2 = gate_details["Gate_A2"]
    g3 = gate_details["Gate_A3"]
    g4 = gate_details["Gate_A4"]

    md = [
        "# Exp CL-02 — Stage A Zero-Spend (`$0.00`) CPU Anti-Leakage & Canonical Sandbox Audit",
        "",
        "- **Verda Cloud Spend**: **`$0.0000`** (`0` active VMs, `0` block volumes confirmed before & after Stage A)",
        f"- **Benchmark Source**: `evalplus/mbppplus` (`test` parquet SHA-256 `{manifest['source_parquet_sha256']}`)",
        f"- **Frozen Dataset Bundle**: `exp_cl_02_dataset.pt` (`{manifest['dataset_bundle_bytes']:,}` bytes, SHA-256 `{manifest['dataset_bundle_sha256']}`)",
        "",
        "## 1. Canonical Ground-Truth Verification & Disjoint Split Summary (`SEED = 20261210`)",
        "",
        f"- **Parquet Rows Audited**: `{census['total_parquet_rows']}` -> **`{census['verified_unique_pool']}`** unique-`entry_point` tasks passing `y_public`, `MBPP-base`, and `MBPP+` (`35x` adversarial suite) within `1.5s` (`RLIMIT_AS = 768 MB`, `n_prompt <= 320` tokens; rejections: `{census['rejected_counts']}`).",
        f"- **`Cal_50` (`N = {cal_s['n_tasks']}`)**: `{cal_s['n_unique_entry_points']}` unique entry points, prompt tokens min/med/max = `{cal_s['code_prompt_tokens_min_med_max']}`, fuzz probes min/med/max = `{cal_s['fuzz_probes_min_med_max']}`.",
        f"- **`Eval_200` (`N = {ev_s['n_tasks']}`)**: `{ev_s['n_unique_entry_points']}` unique entry points, prompt tokens min/med/max = `{ev_s['code_prompt_tokens_min_med_max']}`, fuzz probes min/med/max = `{ev_s['fuzz_probes_min_med_max']}`.",
        f"- **Cross-Split Disjointness**: `task_id` overlap = **`{g1['task_id_overlap']}`**, `entry_point` overlap = **`{g1['entry_point_overlap']}`**.",
        "",
        "## 2. Pre-Registered Stage A CPU Gate Scorecard",
        "",
        "| Gate | Verification Scope | Key Evidence | Status |",
        "| :--- | :--- | :--- | :---: |",
        f"| **Gate A1** | AST + `inspect.signature` Anti-Leakage & Split Disjointness | Audited `{g1['ast_nodes_audited']}` AST nodes across `cl02_sensors.py`, `cl02_controller.py`, `cl02_sandbox.py`; `0` references to `canonical_solution`/`plus_input`/`base_input`/`cl02_ground_truth_eval`; `0` `task_id` or `entry_point` overlaps | **PASS** |",
        f"| **Gate A2** | `250/250` Canonical `MBPP+` Pass & Sensor Discrimination | `y_public`=`{g2['canonical_250_y_public_pass']}`, `MBPP-base`=`{g2['canonical_250_mbpp_base_pass']}`, `MBPP+`=`{g2['canonical_250_mbpp_plus_pass']}` in `{g2['canonical_verification_wall_sec']}s`; caught empty-list `ZeroDivisionError`, in-place mutation, & off-by-one bugs; verified natural false alarms, `1.5s` timeout, & `768 MB` memory cap | **PASS** |",
        f"| **Gate A3** | Kalman Gain + Metropolis Energy & Non-Stationary Inflation | "f"Verified `0 = R_public < R_fuzz ({g3['synthetic_calibrated_R_fuzz']}) < R_spec ({g3['synthetic_calibrated_R_spec']})`, ""strict `E(C_{t+1}) < E(C_t) - 1e-6` (`y_public`-fail `10^4` never overwrites `y_public`-pass), ""and static `y_spec`-only inflation blocked (`False`) | **PASS** |",
        f"| **Gate A4** | Eager `Gemma2ForCausalLM` CPU Dry Run & `y_spec` Budget Lock | Verified `Gemma2ForCausalLM(_attn_implementation='eager')` batched generation + NLL extraction, markdown/self-test stripping, explicit `y_spec` token charging in `Arm 3`, and `Arm 1@K*` budget lock (`72,500 >= 69,500`) | **PASS** |",
        "",
    ]
    (EXP_DIR / "stage_a_audit.md").write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    verify_zero_verda_resources()

    g1 = test_gate_a1_anti_leakage_and_disjointness()
    print(f"[test_cl02_cpu] Gate A1 PASS: {g1['ast_nodes_audited']} | overlaps=0")

    g2 = test_gate_a2_canonical_and_sensor_discrimination()
    print(
        f"[test_cl02_cpu] Gate A2 PASS: canonical MBPP+={g2['canonical_250_mbpp_plus_pass']} "
        f"({g2['canonical_verification_wall_sec']}s) | bugs + false alarms + 768MB sandbox OK"
    )

    g3 = test_gate_a3_kalman_and_metropolis_energy()
    print(
        f"[test_cl02_cpu] Gate A3 PASS: R_fuzz={g3['synthetic_calibrated_R_fuzz']} < "
        f"R_spec={g3['synthetic_calibrated_R_spec']} | Metropolis + static-spec inflation block OK"
    )

    g4 = test_gate_a4_eager_gemma2_dry_run_and_budget_lock()
    print(f"[test_cl02_cpu] Gate A4 PASS: eager Gemma2 dry run + y_spec budget lock OK")

    verify_zero_verda_resources()

    manifest_path = EXP_DIR / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["stage_a_gates"] = {
        "Gate_A1_AST_Anti_Leakage_and_Split_Disjointness_PASS": True,
        "Gate_A2_Canonical_250_MBPP_Plus_and_Sensor_Discrimination_PASS": True,
        "Gate_A3_Kalman_Gain_Metropolis_and_NonStationary_Inflation_PASS": True,
        "Gate_A4_Eager_Gemma2_Dry_Run_and_Token_Budget_Lock_PASS": True,
        "gate_details": {
            "Gate_A1": g1,
            "Gate_A2": g2,
            "Gate_A3": g3,
            "Gate_A4": g4,
        },
        "unit_test_wall_sec": round(time.time() - t0, 2),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_stage_a_audit_md(manifest, manifest["stage_a_gates"]["gate_details"])
    print(f"[test_cl02_cpu] ALL 4 STAGE A GATES PASSED in {time.time() - t0:.2f}s ($0.00 Verda spend).")


if __name__ == "__main__":
    main()
