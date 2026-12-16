#!/usr/bin/env python3
"""Post-Generation Fork-Server Ground-Truth & Functional Entropy Worker for Exp BITPACK-02.

Strictly isolated from `bitpack02_prompt_compiler.py` and `run_exp_bitpack_02_gpu.py` so neither
the prompt compiler nor the LLM coder runner touches hidden `HumanEval+` evaluation fields.
Invoked ONLY after all Phase 1 and Phase 2 LLM generations have completed and unloaded from GPU.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from bitpack01_entropy import canonicalize_ast_hash, shannon_entropy_from_counts
from bitpack01_sandbox import SandboxClient


def evaluate_task_arm_posthoc(
    sbx: SandboxClient,
    task: dict[str, Any],
    greedy_code: str,
    m8_codes: list[str] | None,
) -> dict[str, Any]:
    """Score `greedy_code` (and optional `m8_codes`) in isolated 768MB sandbox."""
    ep = task["entry_point"]
    preamble = task["signature_preamble"]
    base_suite = task["humaneval_base_test"].rstrip() + f"\n\ncheck({ep})\n"
    plus_suite = task["humaneval_plus_test"].rstrip() + f"\n\ncheck({ep})\n"
    plus_to = float(task["plus_timeout_sec"])
    probes = task["probe_args_codes"]

    def _run_gt(code: str) -> tuple[int, int, str]:
        if not code.strip():
            return 0, 0, "EmptyCode"
        rb = sbx.request(
            {
                "mode": "exec_script",
                "code": code,
                "preamble": preamble,
                "test_script": base_suite,
                "timeout_sec": 2.0,
            }
        )
        b_ok = int(bool(rb.get("ok", False)))
        rp = sbx.request(
            {
                "mode": "exec_script",
                "code": code,
                "preamble": preamble,
                "test_script": plus_suite,
                "timeout_sec": plus_to,
            }
        )
        p_ok = int(bool(rp.get("ok", False)))
        err = "" if p_ok else f"{rp.get('error_type', '')}: {rp.get('error_msg', '')}"
        return b_ok, p_ok, err

    g_base, g_plus, g_err = _run_gt(greedy_code)
    result: dict[str, Any] = {
        "greedy_base_pass": g_base,
        "greedy_plus_pass": g_plus,
        "greedy_plus_error": g_err[:180],
    }

    if m8_codes is None:
        return result

    m = len(m8_codes)
    m8_base_hits = 0
    m8_plus_hits = 0
    beh_sigs: list[tuple[tuple[str, str], ...]] = []
    ast_hashes: list[str] = []
    valid_mods = 0

    for c in m8_codes:
        b_i, p_i, _ = _run_gt(c)
        m8_base_hits += b_i
        m8_plus_hits += p_i
        ast_hashes.append(canonicalize_ast_hash(c, ep))
        if not c.strip():
            beh_sigs.append(tuple(("EMPTY", "empty") for _ in probes))
            continue
        pr = sbx.request(
            {
                "mode": "probe_suite",
                "code": c,
                "preamble": preamble,
                "entry_point": ep,
                "probe_args_codes": probes,
                "timeout_sec": 2.0,
            }
        )
        if pr.get("module_ok"):
            valid_mods += 1
        beh_sigs.append(tuple((str(x[0]), str(x[1])) for x in pr["behavior"]))

    f_cnt = Counter(beh_sigs)
    a_cnt = Counter(ast_hashes)
    sorted_cl = f_cnt.most_common()
    cl_sizes = [cnt for _, cnt in sorted_cl]
    h_func = shannon_entropy_from_counts(cl_sizes, m)
    f_cons = max(cl_sizes) / float(m)
    h_ast = shannon_entropy_from_counts(list(a_cnt.values()), m)

    exemplars = [
        {
            "count": cnt,
            "weight": round(cnt / float(m), 4),
            "probe_0_3": [f"{k}:{v}" for k, v in sig[:4]],
        }
        for sig, cnt in sorted_cl[:4]
    ]

    result.update(
        {
            "m8_base_pass_mean": round(m8_base_hits / float(m), 6),
            "m8_plus_pass_mean": round(m8_plus_hits / float(m), 6),
            "H_func_bits": round(h_func, 6),
            "func_consistency": round(f_cons, 6),
            "H_ast_bits": round(h_ast, 6),
            "n_func_clusters": len(cl_sizes),
            "cluster_sizes": cl_sizes,
            "n_valid_m8_modules": valid_mods,
            "cluster_exemplars": exemplars,
        }
    )
    return result
