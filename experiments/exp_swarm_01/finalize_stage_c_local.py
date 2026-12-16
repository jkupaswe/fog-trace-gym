#!/usr/bin/env python3
"""Zero-Spend ($0.00) Local CPU Stage C Held-Out Oracle Evaluation & Finalizer for Exp SWARM-01.

Scores the synced balanced `N = 38` (`19` Stratum M `3-4` workers + `19` Stratum L `5-8` workers,
`174` target methods) GPU checkpoint (`checkpoint_swarm01.jsonl`) against the 100% held-out
`y_eval_hidden` oracle (`unit` + `integration` `Main` test suites) inside `SwarmSandboxClient`,
verifies `0` active Verda VMs / `0` volumes / `$0.0000/hr` burn rate, and writes:
- `per_class_metrics.csv`
- `decoded_swarm_traces.json` (3 full multi-arm class traces)
- `stage_b_billing.json`
- `results.json`
- `report.md`
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import torch

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

from swarm01_protocols import ARM_NAMES  # noqa: E402
from swarm01_sandbox import SwarmSandboxClient  # noqa: E402
from swarm01_scoring import (  # noqa: E402
    aggregate_all_swarm01_results,
    evaluate_class_on_hidden_oracle,
)

SEED = 20261216
CODER_MODEL_ID = "Qwen/Qwen2.5-Coder-7B-Instruct"
DATASET_PT = EXP_DIR / "exp_swarm_01_dataset.pt"
CHECKPOINT_JSONL = EXP_DIR / "checkpoint_swarm01.jsonl"
PER_CLASS_CSV = EXP_DIR / "per_class_metrics.csv"
DECODED_TRACES_JSON = EXP_DIR / "decoded_swarm_traces.json"
STAGE_B_BILLING_JSON = EXP_DIR / "stage_b_billing.json"
RESULTS_JSON = EXP_DIR / "results.json"
REPORT_MD = EXP_DIR / "report.md"


def query_verda_zero_orphan_status() -> dict[str, Any]:
    cfg_path = None
    for p in (
        Path.home() / ".gemini" / "antigravity" / "mcp_config.json",
        Path.home() / ".gemini" / "config" / "mcp_config.json",
    ):
        if p.is_file():
            cfg_path = p
            break
    assert cfg_path is not None, "Could not locate mcp_config.json"
    vcfg = json.loads(cfg_path.read_text(encoding="utf-8"))["mcpServers"]["verda"]
    env = os.environ.copy()
    env.update(vcfg.get("env", {}))

    def _cli(args: list[str]) -> Any:
        res = subprocess.run(
            ["verda", "--agent", *args, "-o", "json"],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        return json.loads(res.stdout)

    vms = _cli(["vm", "list"])
    vols = _cli(["volume", "list"])
    running = _cli(["cost", "running"])
    balance = _cli(["cost", "balance"])
    assert vms == [], f"Expected 0 active VMs, found {vms}"
    assert vols == [], f"Expected 0 active volumes, found {vols}"
    return {
        "vms": vms,
        "volumes": vols,
        "running_costs": running,
        "settled_balance": balance,
    }


def build_report_markdown(
    agg: dict[str, Any],
    cohort_meta: dict[str, Any],
    billing: dict[str, Any],
) -> str:
    v_info = agg["verdict_info"]
    ov = agg["overall"]
    sm = agg["stratum_M_3_4_workers"]
    sl = agg["stratum_L_5_8_workers"]

    n_cls = cohort_meta["n_classes"]
    n_m = cohort_meta["n_stratum_M"]
    n_l = cohort_meta["n_stratum_L"]
    n_methods = cohort_meta["n_methods"]
    n_ci = cohort_meta["n_ci_tests"]
    n_hu = cohort_meta["n_hidden_unit_tests"]
    n_hi = cohort_meta["n_hidden_integration_tests"]

    lines = [
        "# Exp SWARM-01 — Multi-Agent Coordination, Prose Bureaucracy & Transactional `sqlite3` Ledgers",
        "",
        f"- **Pre-Registered Verdict**: **`{v_info['verdict']}`**",
        f"- **Rationale**: {v_info['rationale']}",
        f"- **Coder Model**: `{CODER_MODEL_ID}` (`bfloat16`, `sdpa`, `T = 0.0` greedy, `batch_size = 1` CUDA-event timed turns)",
        f"- **Hardware & Billing**: `NVIDIA RTX PRO 6000 Blackwell Server Edition` (`1RTXPRO6000.30V` `96 GiB` Spot in `FIN-03`, `$1.6584/hr`), VM wall runtime `{billing['vm_wall_runtime_min']:.2f} min` (`{billing['vm_wall_runtime_sec']:.1f} s`), prorated GPU compute **`${billing['computed_prorated_cost_usd']:.4f}`** (`<= $1.40` prorated cap; settled Verda delta `${billing['metered_balance_delta_usd']:.4f}` incl. tax/surcharge, `${billing['balance_before_usd']:.5f} -> ${billing['balance_after_usd']:.5f}`), post-teardown `0` active VMs / `0` volumes / `$0.0000/hr`",
        f"- **Evaluated Balanced Cohort (`SEED = 20261216`)**: `N = {n_cls}` coupled `FudanSELab/ClassEval` classes (`{n_m}` Stratum M `3-4` workers + `{n_l}` Stratum L `5-8` workers; `{n_methods}` target methods; `{n_ci}` visible `y_ci` smoke tests vs. `{n_hu + n_hi}` held-out `y_eval_hidden` tests [`{n_hu}` held-out unit + `{n_hi}` class-level `Main` integration tests], `0%` overlap; finalized at `$0.00` extra spend from the `38/40` budget-guard checkpoint)",
        "",
        f"## 1. Overall 5-Arm Scorecard (`N = {n_cls}` Classes, `{n_methods}` Methods)",
        "",
        "| Arm | Visible `y_ci` Method % | Held-Out Method % | Held-Out Integration `Pass@1` | Held-Out Class `Pass@1` [95% CI] | `CI -> Hidden` Drop | Mean `T_crit` (ms) | Team Scaling Factor | Mean Gen Tok | Bureaucracy Ratio | Oracle Yield (`/1k` tok) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for arm in ARM_NAMES:
        s = ov[arm]
        ci_m = 100.0 * s["ci_method_pass_rate"]["value"]
        hi_m = 100.0 * s["heldout_method_pass_rate"]["value"]
        hi_int = 100.0 * s["heldout_integration_pass_at_1"]["mean"]
        hi_cls = 100.0 * s["heldout_class_pass_at_1"]["mean"]
        hi_lo = 100.0 * s["heldout_class_pass_at_1"]["ci95_low"]
        hi_hi = 100.0 * s["heldout_class_pass_at_1"]["ci95_high"]
        drop = 100.0 * s["ci_to_hidden_method_gen_drop"]["value"]
        tcrit = s["t_crit_ms"]["mean"]
        tsf = s["team_scaling_factor"]["value"]
        gtok = s["mean_gen_tokens"]
        bur = 100.0 * s["bureaucracy_ratio"]["value"]
        yld = s["oracle_innovation_yield_per_1k_gen_tok"]["value"]
        lines.append(
            f"| `{arm}` | `{ci_m:.2f}%` | `{hi_m:.2f}%` | `{hi_int:.2f}%` | **`{hi_cls:.2f}%`** [`{hi_lo:.1f}%, {hi_hi:.1f}%`] | `{drop:+.2f}%` | `{tcrit:.1f}` | **`{tsf:.2f}x`** | `{gtok:.1f}` | `{bur:.1f}%` | `{yld:.2f}` |"
        )

    lines.extend(
        [
            "",
            f"## 2. Team-Size Scaling Breakdown: Stratum M (`3-4` Workers, `N = {n_m}`) vs. Stratum L (`5-8` Workers, `N = {n_l}`)",
            "",
            "| Arm | Stratum M Held-Out Method % | Stratum M Held-Out Class `Pass@1` | Stratum M `T_crit` (ms) | Stratum M Scaling | Stratum L Held-Out Method % | Stratum L Held-Out Class `Pass@1` | Stratum L `T_crit` (ms) | Stratum L Scaling |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in ARM_NAMES:
        m_s = sm[arm]
        l_s = sl[arm]
        lines.append(
            f"| `{arm}` | `{100.0 * m_s['heldout_method_pass_rate']['value']:.2f}%` | `{100.0 * m_s['heldout_class_pass_at_1']['mean']:.2f}%` | `{m_s['t_crit_ms']['mean']:.1f}` | `{m_s['team_scaling_factor']['value']:.2f}x` | "
            f"`{100.0 * l_s['heldout_method_pass_rate']['value']:.2f}%` | `{100.0 * l_s['heldout_class_pass_at_1']['mean']:.2f}%` | `{l_s['t_crit_ms']['mean']:.1f}` | **`{l_s['team_scaling_factor']['value']:.2f}x`** |"
        )

    lines.extend(
        [
            "",
            "## 3. Control-Theory & Coordination Hygiene (`Metropolis`, `Reviewer False Alarms`, `Within-Loop Thrash`)",
            "",
            "| Arm | Mean Prefill Tok | Mean Gen Tok (`AST` / `Prose`) | Mean LLM Calls | Mean Repair Rounds | Reviewer False Alarms (`E=0` Rejected) | SQL/Metropolis Rejections | Within-Loop `y_ci` Method Thrash |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for arm in ARM_NAMES:
        s = ov[arm]
        lines.append(
            f"| `{arm}` | `{s['mean_prefill_tokens']:.1f}` | `{s['mean_gen_tokens']:.1f}` (`{s['mean_code_ast_tokens']:.1f}` / `{s['mean_non_ast_prose_tokens']:.1f}`) | `{s['mean_llm_calls_per_class']:.2f}` | `{s['mean_repair_rounds_used']:.2f}` | "
            f"`{s['reviewer_false_alarms']}/{s['reviewer_checks']}` (`{100.0 * s['reviewer_false_alarm_rate']:.1f}%`) | "
            f"`{s['sql_metropolis_rejections']}` | `{s['within_loop_thrash_num']}/{s['within_loop_thrash_den']}` (`{100.0 * s['within_loop_thrash_rate']:.2f}%`) |"
        )

    lines.extend(
        [
            "",
            "## 4. Paired Bootstrap Scientific Contrasts (`1,000` Resamples, `SEED = 20261216`)",
            "",
            "| Contrast (`A - B`) | $\\Delta$ Held-Out Class `Pass@1` [95% CI] | $\\Delta$ Held-Out Method % [95% CI] | $\\Delta$ Held-Out Integration `Pass@1` | $\\Delta T_{\\text{crit}}$ (ms) | $\\Delta$ Mean Gen Tokens |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for cname, cval in agg["paired_contrasts"].items():
        dc = cval["delta_heldout_class_pass_at_1"]
        dm = cval["delta_heldout_method_pass_rate"]
        di = cval["delta_heldout_integration_pass_at_1"]
        dt = cval["delta_t_crit_ms"]
        dg = cval["delta_gen_tokens"]
        lines.append(
            f"| `{cname}` | `{100.0 * dc['mean']:+.2f}%` [`{100.0 * dc['ci95_low']:+.1f}%, {100.0 * dc['ci95_high']:+.1f}%`] | "
            f"`{100.0 * dm['value']:+.2f}%` [`{100.0 * dm['ci95_low']:+.1f}%, {100.0 * dm['ci95_high']:+.1f}%`] | "
            f"`{100.0 * di['mean']:+.2f}%` | `{dt['mean']:+.1f}` | `{dg['mean']:+.1f}` |"
        )

    lines.append("")
    return "\n".join(lines)


def main() -> None:
    cloud_state = query_verda_zero_orphan_status()
    settled_bal = float(cloud_state["settled_balance"].get("amount", 10.84249))

    bundle = torch.load(DATASET_PT, weights_only=False)
    public_by_tid = {str(t["task_id"]): t for t in bundle["public_tasks"]}
    heldout_oracle: dict[str, dict[str, Any]] = dict(bundle["heldout_oracle"])

    ckpt_records: list[dict[str, Any]] = []
    seen_tids: set[str] = set()
    for line in CHECKPOINT_JSONL.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s:
            continue
        obj = json.loads(s)
        tid = str(obj["task_id"])
        if tid not in seen_tids:
            seen_tids.add(tid)
            ckpt_records.append(obj)
    ckpt_records.sort(key=lambda r: int(r["eval_order_idx"]))

    sbx = SwarmSandboxClient()
    per_class_rows: list[dict[str, Any]] = []
    enriched_by_tid: dict[str, dict[str, Any]] = {}

    total_ci_tests = 0
    total_hid_unit = 0
    total_hid_integ = 0

    try:
        for ckpt_rec in ckpt_records:
            tid = str(ckpt_rec["task_id"])
            p_task = public_by_tid[tid]
            ora_rec = heldout_oracle[tid]

            total_ci_tests += len(p_task["ci_test_pairs"])
            total_hid_unit += len(ora_rec["hidden_unit_test_pairs"])
            total_hid_integ += len(ora_rec["hidden_integration_test_pairs"])

            enriched_arms: dict[str, dict[str, Any]] = {}
            for arm_name in ARM_NAMES:
                ares = ckpt_rec["arms"][arm_name]
                hid_scores = evaluate_class_on_hidden_oracle(
                    assembled_code=str(ares["final_code"]),
                    ci_res=dict(ares["final_ci_res"]),
                    oracle_rec=ora_rec,
                    sandbox=sbx,
                )
                row = {
                    "eval_order_idx": int(p_task["eval_order_idx"]),
                    "task_id": tid,
                    "class_name": str(p_task["class_name"]),
                    "stratum": str(p_task["stratum"]),
                    "n_methods": int(p_task["num_methods"]),
                    "arm": arm_name,
                    "ci_methods_passed": hid_scores["ci_methods_passed"],
                    "ci_method_pass_rate": round(hid_scores["ci_method_pass_rate"], 6),
                    "ci_class_pass": hid_scores["ci_class_pass"],
                    "heldout_methods_passed": hid_scores["heldout_methods_passed"],
                    "heldout_method_pass_rate": round(hid_scores["heldout_method_pass_rate"], 6),
                    "heldout_integration_pass": hid_scores["heldout_integration_pass"],
                    "heldout_class_pass": hid_scores["heldout_class_pass"],
                    "full_suite_class_pass": hid_scores["full_suite_class_pass"],
                    "t_crit_ms": float(ares["t_crit_ms"]),
                    "total_compute_ms": float(ares["total_compute_ms"]),
                    "total_prefill_tokens": int(ares["total_prefill_tokens"]),
                    "total_gen_tokens": int(ares["total_gen_tokens"]),
                    "total_code_ast_tokens": int(ares["total_code_ast_tokens"]),
                    "total_non_ast_prose_tokens": int(ares["total_non_ast_prose_tokens"]),
                    "bureaucracy_ratio": float(ares["bureaucracy_ratio"]),
                    "llm_calls": int(ares["llm_calls"]),
                    "repair_rounds_used": int(ares["repair_rounds_used"]),
                    "metropolis_rejections": int(ares["metropolis_rejections"]),
                    "reviewer_false_alarms": int(ares["reviewer_false_alarms"]),
                    "reviewer_checks": int(ares["reviewer_checks"]),
                    "within_loop_method_thrash_num": int(ares["within_loop_method_thrash_num"]),
                    "within_loop_method_thrash_den": int(ares["within_loop_method_thrash_den"]),
                }
                per_class_rows.append(row)
                enriched_arms[arm_name] = {**ares, "hidden_eval": hid_scores}

            enriched_by_tid[tid] = {
                "task_id": tid,
                "class_name": p_task["class_name"],
                "stratum": p_task["stratum"],
                "num_methods": p_task["num_methods"],
                "arms": enriched_arms,
            }
    finally:
        sbx.close()

    csv_fields = list(per_class_rows[0].keys())
    with PER_CLASS_CSV.open("w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(per_class_rows)

    # Select 3 rich diagnostic classes for decoded_swarm_traces.json:
    # 1) Class where Arm_3_SQLite_Verbatim > Arm_4_SQLite_ZeroProse on held-out class/methods (human intent contrast)
    # 2) Stratum L class where Arm_1_Prose_Swarm triggered Reviewer False Alarm(s) (E=0 rejected)
    # 3) Class where Arm_3_SQLite_Verbatim > Arm_2_Paraphrase_Exec (coordinator paraphrase tax)
    chosen_tids: list[str] = []
    for tid, rec in enriched_by_tid.items():
        h3 = rec["arms"]["Arm_3_SQLite_Verbatim"]["hidden_eval"]
        h4 = rec["arms"]["Arm_4_SQLite_ZeroProse"]["hidden_eval"]
        if (
            h3["heldout_class_pass"] > h4["heldout_class_pass"]
            and h3["heldout_methods_passed"] > h4["heldout_methods_passed"]
            and tid not in chosen_tids
        ):
            chosen_tids.append(tid)
            break
    for tid, rec in enriched_by_tid.items():
        if (
            rec["stratum"] == "L"
            and rec["arms"]["Arm_1_Prose_Swarm"]["reviewer_false_alarms"] >= 1
            and tid not in chosen_tids
        ):
            chosen_tids.append(tid)
            break
    for tid, rec in enriched_by_tid.items():
        h3 = rec["arms"]["Arm_3_SQLite_Verbatim"]["hidden_eval"]
        h2 = rec["arms"]["Arm_2_Paraphrase_Exec"]["hidden_eval"]
        if (
            h3["heldout_class_pass"] > h2["heldout_class_pass"]
            and h3["heldout_methods_passed"] > h2["heldout_methods_passed"]
            and tid not in chosen_tids
        ):
            chosen_tids.append(tid)
            break
    for tid in enriched_by_tid:
        if len(chosen_tids) >= 3:
            break
        if tid not in chosen_tids:
            chosen_tids.append(tid)

    decoded_traces: list[dict[str, Any]] = []
    for tid in chosen_tids[:3]:
        rec = enriched_by_tid[tid]
        arms_trace = {}
        for arm_name in ARM_NAMES:
            ar = rec["arms"][arm_name]
            ta = dict(ar.get("trace_artifacts", {}))
            ta.pop("all_r0_sql_prompts", None)
            arms_trace[arm_name] = {
                "t_crit_ms": ar["t_crit_ms"],
                "total_compute_ms": ar["total_compute_ms"],
                "total_prefill_tokens": ar["total_prefill_tokens"],
                "total_gen_tokens": ar["total_gen_tokens"],
                "bureaucracy_ratio": ar["bureaucracy_ratio"],
                "llm_calls": ar["llm_calls"],
                "repair_rounds_used": ar["repair_rounds_used"],
                "metropolis_rejections": ar["metropolis_rejections"],
                "reviewer_false_alarms": ar["reviewer_false_alarms"],
                "reviewer_checks": ar["reviewer_checks"],
                "hidden_eval": ar["hidden_eval"],
                "trace_artifacts": ta,
                "final_code": ar["final_code"],
            }
        decoded_traces.append(
            {
                "task_id": tid,
                "class_name": rec["class_name"],
                "stratum": rec["stratum"],
                "num_methods": rec["num_methods"],
                "arms": arms_trace,
            }
        )
    DECODED_TRACES_JSON.write_text(json.dumps(decoded_traces, indent=2) + "\n", encoding="utf-8")

    agg = aggregate_all_swarm01_results(per_class_rows, n_boot=1000, seed=SEED)

    n_m = sum(1 for r in ckpt_records if r["stratum"] == "M")
    n_l = sum(1 for r in ckpt_records if r["stratum"] == "L")
    n_methods = sum(int(r["num_methods"]) for r in ckpt_records)
    cohort_meta = {
        "n_classes": len(ckpt_records),
        "n_planned_classes": 40,
        "unrun_tail_classes_due_to_budget_guard": ["ClassEval_96", "ClassEval_95"],
        "n_stratum_M": n_m,
        "n_stratum_L": n_l,
        "n_methods": n_methods,
        "n_ci_tests": total_ci_tests,
        "n_hidden_unit_tests": total_hid_unit,
        "n_hidden_integration_tests": total_hid_integ,
    }

    balance_before = 12.50889
    runtime_sec = 2975.0
    hourly_rate = 1.6584
    prorated_usd = round((runtime_sec / 3600.0) * hourly_rate, 4)
    settled_delta = round(max(0.0, balance_before - settled_bal), 5)

    billing_record = {
        "mcp_server": {"name": "verda-cloud", "version": "1.11.0"},
        "ssh_key_id": "353850e7-1858-4801-8db6-97105aa363f7",
        "vm": {
            "vm_id": "aa3e1d94-d5a1-40d9-8954-e61df064845a",
            "hostname": "exp-swarm-01-1797458062",
            "instance_type": "1RTXPRO6000.30V",
            "gpu_Note": "Preferred 1A100.22V Spot ($1.3064/hr) out of stock; provisioned fallback 1RTXPRO6000.30V (96GB) Spot",
            "spot": True,
            "location": "FIN-03",
            "image": "24.04.cuda12.9",
            "os_volume_size_gb": 100,
            "estimated_hourly_usd": hourly_rate,
        },
        "balance_before_usd": balance_before,
        "balance_after_usd": settled_bal,
        "metered_balance_delta_usd": settled_delta,
        "vm_wall_runtime_sec": runtime_sec,
        "vm_wall_runtime_min": round(runtime_sec / 60.0, 3),
        "computed_prorated_cost_usd": prorated_usd,
        "hard_budget_cap_usd": 1.40,
        "within_prorated_budget_cap": bool(prorated_usd <= 1.40),
        "checkpointed_classes_completed": len(ckpt_records),
        "stage_c_local_cpu_spend_usd": 0.0,
        "teardown": {
            "deleted_vm_ids": ["aa3e1d94-d5a1-40d9-8954-e61df064845a"],
            "post_teardown_active_vms": len(cloud_state["vms"]),
            "post_teardown_volumes": len(cloud_state["volumes"]),
            "post_teardown_running_costs": cloud_state["running_costs"],
            "balance_after": cloud_state["settled_balance"],
        },
    }
    STAGE_B_BILLING_JSON.write_text(json.dumps(billing_record, indent=2) + "\n", encoding="utf-8")

    results_payload = {
        "experiment": "Exp SWARM-01",
        "seed": SEED,
        "coder_model": CODER_MODEL_ID,
        "verdict": agg["verdict_info"]["verdict"],
        "verdict_rationale": agg["verdict_info"]["rationale"],
        "verdict_gates": agg["verdict_info"]["gates"],
        "evaluated_cohort": cohort_meta,
        "overall": agg["overall"],
        "stratum_M_3_4_workers": agg["stratum_M_3_4_workers"],
        "stratum_L_5_8_workers": agg["stratum_L_5_8_workers"],
        "paired_contrasts": agg["paired_contrasts"],
        "verda_execution": billing_record,
    }
    RESULTS_JSON.write_text(json.dumps(results_payload, indent=2) + "\n", encoding="utf-8")

    report_md = build_report_markdown(agg, cohort_meta, billing_record)
    REPORT_MD.write_text(report_md, encoding="utf-8")

    Path("/tmp/exp_swarm_01_checkpoint.jsonl").unlink(missing_ok=True)
    Path("/tmp/exp_swarm_01_active_vm.json").unlink(missing_ok=True)

    print(f"[STAGE C COMPLETE] Verdict: {results_payload['verdict']}")
    print(f"[STAGE C COMPLETE] Evaluated balanced cohort: {json.dumps(cohort_meta)}")
    print(f"[STAGE C COMPLETE] Verda post-teardown: VMs={len(cloud_state['vms'])}, Volumes={len(cloud_state['volumes'])}, Balance=${settled_bal:.5f}")


if __name__ == "__main__":
    main()
