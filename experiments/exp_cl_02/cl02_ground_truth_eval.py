#!/usr/bin/env python3
"""Isolated Official `MBPP-base` & `MBPP+` (`35x` EvalPlus) Ground-Truth Evaluator for Exp CL-02.

STRICT AIR-GAP RULE (Verified by Gate A1):
This module is NEVER imported by `cl02_sensors.py` or `cl02_controller.py`. It is used
ONLY for:
1. Stage A verification that `100.0%` (`250/250`) of `canonical_solution`s pass `mbpp_plus` within `1.5s`,
2. `Cal_50` sensor noise calibration (`R_fuzz, R_spec, tau*`), and
3. Stage C final post-loop scoring of frozen candidate outputs on `Eval_200`.
"""

from __future__ import annotations

from typing import Any

from cl02_sandbox import run_sandbox_script


def evaluate_ground_truth(
    candidate_code: str,
    mbpp_base_script: str,
    mbpp_plus_script: str,
    timeout_sec: float = 2.0,
) -> dict[str, Any]:
    """Score `candidate_code` independently on `mbpp_base` and `mbpp_plus` (`RLIMIT_AS = 768 MB`)."""
    if not str(candidate_code).strip():
        return {
            "base_pass": False,
            "plus_pass": False,
            "base_error": "EmptyCode",
            "plus_error": "EmptyCode",
        }

    base_res = run_sandbox_script(candidate_code, mbpp_base_script, timeout_sec=timeout_sec)
    plus_res = run_sandbox_script(candidate_code, mbpp_plus_script, timeout_sec=timeout_sec)

    base_ok = bool(base_res.get("ok", False))
    plus_ok = bool(plus_res.get("ok", False))
    return {
        "base_pass": base_ok,
        "plus_pass": plus_ok,
        "base_error": "" if base_ok else f"{base_res.get('error_type')}: {base_res.get('error_msg')}",
        "plus_error": "" if plus_ok else f"{plus_res.get('error_type')}: {plus_res.get('error_msg')}",
    }
