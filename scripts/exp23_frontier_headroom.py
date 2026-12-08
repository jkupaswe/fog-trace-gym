#!/usr/bin/env python3
"""Greenfield Experiment 2.3: Third-Party Frontier Headroom & Multi-Incident Stale-Context Shift.

100% local CPU runner (`$0.00` Modal GPU; pure Python stdlib + local cached Exp 2.2b artifacts):
  - Part A (`18` stratified blind `RCAEval` cases, fixed indices `[0, 3, 6]`/suite, `Logs+Traces-Only`):
      * `$0` local reference slice: Exp 2.2b `Qwen3-4B` (`Raw`, `grep`, `C2`),
      * `Arm F0`: Frontier single-shot long-context raw dump (up to `48,000` tokens),
      * `Arm F1`: Frontier + Raw toolkit (`max_steps = 5`),
      * `Arm F2`: Frontier + 1973 SRE `grep` toolkit (`max_steps = 5`),
      * `Arm F3`: Frontier + MemFog `0.6B` Hidden+Spectral Anti-UUID toolkit
        (`Arm C2-Uncapped`: `2`-block EMA burn-in + uncapped all-service triage).
  - Part B (`6` real `3`-incident same-system continuous on-call chains = `18` windows / `12`
    post-shift transitions, `Logs+Traces-Only`, ZERO oracle reset):
      * `Policy S1`: Append-only rolling Raw session,
      * `Policy S2`: Append-only rolling `grep` session,
      * `Policy S3`: MemFog `Arm C2-Uncapped` + unsupervised `shift_t = 1 - cos(v_k, v_{k-1})`
        subspace-shift eviction (`tau_shift` calibrated solely on `2` calibration chains).
  - Hard live OpenRouter USD circuit-breaker (`--max-usd 3.50`), deterministic disk response cache
    (`api_cache/<sha256>.json`), bounded concurrency (`--max-workers 4`), and 4 unspun falsification
    tables written to `runs/stage2b2_exp23_frontier_headroom/exp23_summary.json` & `exp23_report.md`.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from a4_memory.neural_gate import CachedPerServiceEarCase
from eval_adapters.openrouter_frontier import (
    BudgetExceededError,
    DEFAULT_BURNIN_BLOCKS,
    DEFAULT_F0_MAX_STREAM_TOKENS,
    DEFAULT_MAX_USD,
    DEFAULT_PART_A_MAX_TOOL_CHARS,
    DEFAULT_PART_B_MAX_STEPS_PER_WINDOW,
    DEFAULT_PART_B_MAX_TOOL_CHARS,
    DEFAULT_SKIM_BLOCKS_PER_SERVICE,
    FrontierModelSpec,
    IncidentChain,
    MockDaemonDiagnosisGenerator,
    MockFrontierSingleShotGenerator,
    OpenRouterFrontierClient,
    build_calibration_chains,
    build_part_b_blind_chains,
    calibrate_tau_shift,
    discover_openrouter_frontier_model,
    run_arm_f0_single_shot,
    run_arm_f3_uncapped_case,
    run_continuous_oncall_chain,
    score_part_b_policy,
    select_exp23_blind_subset,
)
from eval_adapters.rcaeval_bridge import (
    BlindCaseView,
    CaseGroundTruth,
    DEFAULT_MAX_AGENT_STEPS,
    MockSurgicalDiagnosisGenerator,
    assert_blind_view_clean,
    partition_blind_stream_by_service,
    run_surgical_diagnosis_case,
    score_blind_predictions,
    to_service,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(json.dumps(r, sort_keys=True) for r in rows) + ("\n" if rows else "")
    path.write_text(text, encoding="utf-8")


def _load_exp22b_local_bundle(exp22b_dir: Path) -> dict[str, Any]:
    phase0 = exp22b_dir / "phase0_split_and_export"
    phase1 = exp22b_dir / "phase1_persvc_ear_cache"
    phase3 = exp22b_dir / "phase3_logs_traces_only_4arms"

    split_manifest = json.loads((phase0 / "split_manifest.json").read_text(encoding="utf-8"))
    blind_answers = {
        str(r["case_id"]): CaseGroundTruth.from_dict(r)
        for r in _read_jsonl(phase0 / "blind_answers.jsonl")
    }
    cal_answers = {
        str(r["case_id"]): CaseGroundTruth.from_dict(r)
        for r in _read_jsonl(phase0 / "cal_answers.jsonl")
    }

    sub18_ids = select_exp23_blind_subset(split_manifest, blind_answers, indices=(0, 3, 6))

    blind_views: dict[str, BlindCaseView] = {}
    blind_ears: dict[str, CachedPerServiceEarCase] = {}
    for cid in sub18_ids:
        bv_data = json.loads((phase0 / "blind_views" / f"{cid}.json").read_text(encoding="utf-8"))
        bv = BlindCaseView.from_dict(bv_data)
        assert_blind_view_clean(bv, blind_answers[cid])
        blind_views[cid] = bv
        blind_ears[cid] = CachedPerServiceEarCase.load(phase1, cid, load_delta_h=False)

    cal_chains = build_calibration_chains(cal_answers)
    cal_ears: dict[str, CachedPerServiceEarCase] = {}
    for ch in cal_chains:
        for cid in ch.case_ids:
            if cid not in cal_ears:
                cal_ears[cid] = CachedPerServiceEarCase.load(phase1, cid, load_delta_h=False)

    # Slice Exp 2.2b Qwen3-4B Logs+Traces-Only reference predictions on exact 18 blind IDs ($0 local)
    qwen4b_ref: dict[str, dict[str, Any]] = {}
    sub18_answers = [blind_answers[cid] for cid in sub18_ids]
    if phase3.is_dir():
        for arm_key, label in (
            ("arm_a_raw_telemetry", "qwen4b_ref_raw"),
            ("arm_b_sre_regex", "qwen4b_ref_grep"),
            ("arm_c2_persvc_zero_train", "qwen4b_ref_c2"),
        ):
            p_file = phase3 / arm_key / "predictions.jsonl"
            if p_file.is_file():
                preds = {
                    str(r["case_id"]): r
                    for r in _read_jsonl(p_file)
                    if str(r["case_id"]) in set(sub18_ids)
                }
                if len(preds) == len(sub18_ids):
                    qwen4b_ref[label] = score_blind_predictions(
                        answers=sub18_answers,
                        predictions_by_case=preds,
                        ear_params_b=0.6 if "c2" in label else 0.0,
                    )

    return {
        "split_manifest": split_manifest,
        "blind_answers": blind_answers,
        "cal_answers": cal_answers,
        "sub18_ids": sub18_ids,
        "sub18_answers": sub18_answers,
        "blind_views": blind_views,
        "blind_ears": blind_ears,
        "cal_chains": cal_chains,
        "cal_ears": cal_ears,
        "qwen4b_ref": qwen4b_ref,
    }


def _run_concurrent_items(
    items: Sequence[Any],
    fn: Any,
    *,
    max_workers: int,
) -> list[dict[str, Any]]:
    """Run items with bounded concurrency, preserving deterministic input order and halting cleanly on BudgetExceededError."""
    n = len(items)
    if n == 0:
        return []
    workers = max(1, min(int(max_workers), n))
    if workers == 1:
        return [fn(item) for item in items]

    results: list[dict[str, Any] | None] = [None] * n
    with ThreadPoolExecutor(max_workers=workers) as pool:
        fut_to_idx = {pool.submit(fn, item): i for i, item in enumerate(items)}
        for fut in as_completed(fut_to_idx):
            idx = fut_to_idx[fut]
            try:
                results[idx] = fut.result()
            except BudgetExceededError:
                for pending in fut_to_idx:
                    pending.cancel()
                raise
    return [r for r in results if r is not None]


def _build_case_forensics(
    sub18_answers: Sequence[CaseGroundTruth],
    part_a_scores: Mapping[str, Mapping[str, Any]],
    qwen4b_ref: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build Table 3 case-by-case static failure forensics across all 18 blind cases."""
    arm_rows: dict[str, dict[str, Mapping[str, Any]]] = {}
    for arm_k, sc in part_a_scores.items():
        arm_rows[arm_k] = {str(r["case_id"]): r for r in sc.get("per_case", [])}
    q_c2 = {
        str(r["case_id"]): r
        for r in (qwen4b_ref.get("qwen4b_ref_c2") or {}).get("per_case", [])
    }

    rows: list[dict[str, Any]] = []
    for gt in sub18_answers:
        cid = gt.case_id
        entry: dict[str, Any] = {
            "case_id": cid,
            "dataset": gt.dataset,
            "suite": gt.suite,
            "system": gt.system_short,
            "fault_type": gt.fault_type,
            "root_cause": gt.root_cause_service,
            "qwen4b_c2_rank": q_c2.get(cid, {}).get("service_rank"),
        }
        for arm_k in (
            "arm_f0_long_context_raw_dump",
            "arm_f1_raw_toolkit",
            "arm_f2_sre_grep_toolkit",
            "arm_f3_memfog_c2_uncapped",
        ):
            r = arm_rows.get(arm_k, {}).get(cid)
            entry[f"{arm_k}_rank"] = r.get("service_rank") if r else None
            entry[f"{arm_k}_top1"] = (r.get("ranks") or [None])[0] if r else None
            entry[f"{arm_k}_inspected_root"] = bool(r.get("inspected_root")) if r else False
        rows.append(entry)
    return rows


def _compute_honest_verdict(
    part_a_scores: Mapping[str, Mapping[str, Any]],
    part_b_scores: Mapping[str, Mapping[str, Any]],
    qwen4b_ref: Mapping[str, Mapping[str, Any]],
    billing: Mapping[str, Any],
) -> dict[str, Any]:
    """Produce an unspun scientific Go/No-Go falsification verdict directly from measured metrics."""
    def _ov(d: Mapping[str, Any], key: str) -> float:
        return float((d.get("overall") or {}).get(key, 0.0))

    f0 = part_a_scores.get("arm_f0_long_context_raw_dump") or {}
    f1 = part_a_scores.get("arm_f1_raw_toolkit") or {}
    f2 = part_a_scores.get("arm_f2_sre_grep_toolkit") or {}
    f3 = part_a_scores.get("arm_f3_memfog_c2_uncapped") or {}
    qc2 = qwen4b_ref.get("qwen4b_ref_c2") or {}

    f0_avg5, f1_avg5, f2_avg5, f3_avg5 = (
        _ov(f0, "Avg@5"),
        _ov(f1, "Avg@5"),
        _ov(f2, "Avg@5"),
        _ov(f3, "Avg@5"),
    )
    f0_ac1, f2_ac1, f3_ac1 = _ov(f0, "AC@1"), _ov(f2, "AC@1"), _ov(f3, "AC@1")
    qc2_avg5 = _ov(qc2, "Avg@5")

    s1_p = (part_b_scores.get("policy_s1_append_raw") or {}).get("post_shift_windows_2_3") or {}
    s2_p = (part_b_scores.get("policy_s2_append_grep") or {}).get("post_shift_windows_2_3") or {}
    s3_p = (part_b_scores.get("policy_s3_memfog_shift_eviction") or {}).get("post_shift_windows_2_3") or {}

    s1_stale1 = float(s1_p.get("Stale_Anchor@1", 0.0))
    s2_stale1 = float(s2_p.get("Stale_Anchor@1", 0.0))
    s3_stale1 = float(s3_p.get("Stale_Anchor@1", 0.0))
    s1_avg5 = float(s1_p.get("Avg@5", 0.0))
    s2_avg5 = float(s2_p.get("Avg@5", 0.0))
    s3_avg5 = float(s3_p.get("Avg@5", 0.0))

    # Pre-registered honest falsification checks
    static_headroom_over_4b = round(max(f0_avg5, f1_avg5, f2_avg5, f3_avg5) - qc2_avg5, 4)
    f3_beats_f0_avg5 = round(f3_avg5 - f0_avg5, 4)
    f3_beats_f2_avg5 = round(f3_avg5 - f2_avg5, 4)
    f3_beats_f2_ac1 = round(f3_ac1 - f2_ac1, 4)
    s3_reduces_stale_vs_s1 = round(s1_stale1 - s3_stale1, 4)
    s3_post_shift_gain_vs_s1 = round(s3_avg5 - s1_avg5, 4)
    s3_post_shift_gain_vs_s2 = round(s3_avg5 - s2_avg5, 4)

    part_a_memfog_wins = (f3_avg5 > f2_avg5 + 0.02) and (f3_avg5 >= f0_avg5 - 0.02)
    part_b_shift_wins = (s3_avg5 > max(s1_avg5, s2_avg5) + 0.02) or (
        s3_reduces_stale_vs_s1 >= 0.08 and s3_avg5 >= s1_avg5
    )

    if billing.get("budget_tripped"):
        verdict = "INCOMPLETE_BUDGET_HALT"
        summary = "Live USD circuit-breaker halted execution before all arms/policies completed."
    elif part_a_memfog_wins and part_b_shift_wins:
        verdict = "GO_FRONTIER_STATIC_AND_SHIFT_WIN"
        summary = (
            "MemFog 0.6B uncapped anti-UUID gating + unsupervised shift eviction beats both raw "
            "and 1973 grep on static headroom AND post-shift continuous on-call stability."
        )
    elif part_b_shift_wins and not part_a_memfog_wins:
        verdict = "CONDITIONAL_GO_SHIFT_MEMORY_ONLY"
        summary = (
            "Static single-incident frontier headroom shows MemFog does NOT decisively beat long-context "
            "or grep, BUT unsupervised subspace-shift eviction delivers a real post-shift advantage in "
            "continuous multi-incident daemon sessions."
        )
    elif part_a_memfog_wins and not part_b_shift_wins:
        verdict = "CONDITIONAL_GO_STATIC_TRIAGE_ONLY"
        summary = (
            "Uncapped 0.6B anti-UUID triage beats grep on static single-incident frontier headroom, "
            "but continuous multi-incident shift eviction does not outperform append-only baselines."
        )
    else:
        verdict = "NO_GO_FALSIFIED_ON_FRONTIER"
        summary = (
            "On a current flagship frontier cortex, neither static 0.6B anti-UUID triage nor "
            "unsupervised subspace-shift eviction cleared the pre-registered win bars over raw/grep."
        )

    return {
        "verdict": verdict,
        "summary": summary,
        "static_headroom_over_qwen4b_avg5": static_headroom_over_4b,
        "f3_minus_f0_avg5": f3_beats_f0_avg5,
        "f3_minus_f2_avg5": f3_beats_f2_avg5,
        "f3_minus_f2_ac1": f3_beats_f2_ac1,
        "s3_post_shift_minus_s1_avg5": s3_post_shift_gain_vs_s1,
        "s3_post_shift_minus_s2_avg5": s3_post_shift_gain_vs_s2,
        "s1_minus_s3_stale_anchor1": s3_reduces_stale_vs_s1,
        "s2_stale_anchor1": s2_stale1,
        "s3_stale_anchor1": s3_stale1,
    }


def render_markdown_report(summary: Mapping[str, Any]) -> str:
    """Render the 4 Unspun Falsification Tables directly from `exp23_summary.json`."""
    lines: list[str] = [
        "# Greenfield Experiment 2.3 — Frontier Headroom & Multi-Incident Stale-Context Shift",
        "",
        f"- **Resolved Model:** `{summary['model_spec']['model_id']}` "
        f"(`ctx={summary['model_spec']['context_length']:,}`, "
        f"`in=${summary['model_spec']['pricing_prompt_usd_per_1m']:.2f}/1M`, "
        f"`out=${summary['model_spec']['pricing_completion_usd_per_1m']:.2f}/1M`, "
        f"`cache_read=${summary['model_spec']['pricing_cache_read_usd_per_1m']:.3f}/1M`)",
        f"- **Blind Subset (`R2`):** `{len(summary['sub18_ids'])}` stratified cases (`[0, 3, 6]`/suite, `Logs+Traces-Only`, ZERO OS metrics)",
        f"- **Calibration `tau_shift`:** `{summary['tau_shift_calibration']['tau_shift']:.4f}` "
        f"(calibrated strictly on `{summary['tau_shift_calibration']['num_calibration_chains']}` cal chains; "
        f"median stationary=`{summary['tau_shift_calibration']['median_stationary_shift']:.4f}`, "
        f"min cross-incident=`{summary['tau_shift_calibration']['min_cross_incident_shift']:.4f}`)",
        "",
        "## Table 1: Part A — Static Single-Incident Frontier Headroom (`18` Blind Cases, `Logs+Traces-Only`)",
        "",
        "| Arm | AC@1 | AC@3 | AC@5 | Avg@5 | Lift@5 | RE2 Avg@5 | RE3 Avg@5 | OB / SS / TT Avg@5 | Cortex Tok/Case | 0.6B Ear Tok/Case | USD |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]

    by_tag = (summary.get("billing_ledger") or {}).get("by_tag") or {}

    def _fmt_part_a_row(label: str, sc: Mapping[str, Any], usd_str: str) -> str:
        ov = sc.get("overall") or {}
        bs = sc.get("by_suite") or {}
        by_sys = sc.get("by_system") or {}
        eff = sc.get("efficiency") or {}
        t_ob = (by_sys.get("OB") or {}).get("Avg@5", 0.0) * 100.0
        t_ss = (by_sys.get("SS") or {}).get("Avg@5", 0.0) * 100.0
        t_tt = (by_sys.get("TT") or {}).get("Avg@5", 0.0) * 100.0
        return (
            f"| {label} | {ov.get('AC@1', 0)*100:.1f}% | {ov.get('AC@3', 0)*100:.1f}% | "
            f"{ov.get('AC@5', 0)*100:.1f}% | {ov.get('Avg@5', 0)*100:.1f}% | "
            f"{ov.get('Lift@5', 0)*100:+.1f}pp | "
            f"{(bs.get('RE2') or {}).get('Avg@5', 0)*100:.1f}% | "
            f"{(bs.get('RE3') or {}).get('Avg@5', 0)*100:.1f}% | "
            f"{t_ob:.1f}% / {t_ss:.1f}% / {t_tt:.1f}% | "
            f"{eff.get('mean_cortex_tokens_per_case', 0):,.0f} | "
            f"{eff.get('mean_ear_prefill_tokens_per_case', 0):,.0f} | {usd_str} |"
        )

    for ref_k, ref_lbl in (
        ("qwen4b_ref_raw", "Ref: Qwen3-4B Raw ($0 local)"),
        ("qwen4b_ref_grep", "Ref: Qwen3-4B grep ($0 local)"),
        ("qwen4b_ref_c2", "Ref: Qwen3-4B C2 ($0 local)"),
    ):
        if ref_k in (summary.get("qwen4b_reference_18") or {}):
            lines.append(_fmt_part_a_row(ref_lbl, summary["qwen4b_reference_18"][ref_k], "$0.00"))

    for arm_k, arm_lbl in (
        ("arm_f0_long_context_raw_dump", "Arm F0: Frontier 48k Raw Dump"),
        ("arm_f1_raw_toolkit", "Arm F1: Frontier + Raw Toolkit"),
        ("arm_f2_sre_grep_toolkit", "Arm F2: Frontier + grep Toolkit"),
        ("arm_f3_memfog_c2_uncapped", "Arm F3: Frontier + MemFog C2-Uncapped"),
    ):
        if arm_k in (summary.get("part_a_scores") or {}):
            usd = float((by_tag.get(arm_k) or {}).get("total_cost_equivalent_usd", 0.0))
            lines.append(_fmt_part_a_row(arm_lbl, summary["part_a_scores"][arm_k], f"${usd:.4f}"))

    lines.extend(
        [
            "",
            "## Table 2: Part B — Multi-Incident Continuous On-Call Drift & Stale-Anchor Scoreboard (`6` Chains / `12` Post-Shift Transitions)",
            "",
            "| Policy | W1 AC@1 / Avg@5 | Post-Shift AC@1 | Post-Shift AC@3 | Post-Shift Avg@5 | Stale_Anchor@1 | Stale_Anchor@3 | Shift Trigger Rate | Mean Sess Cortex Tok | Mean Sess 0.6B Ear Tok | USD |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for pol_k, pol_lbl in (
        ("policy_s1_append_raw", "Policy S1: Append-Only Raw"),
        ("policy_s2_append_grep", "Policy S2: Append-Only grep"),
        ("policy_s3_memfog_shift_eviction", "Policy S3: MemFog C2 + Shift Eviction"),
    ):
        ps = (summary.get("part_b_scores") or {}).get(pol_k)
        if not ps:
            continue
        w1 = ps["window1_clean_start"]
        p23 = ps["post_shift_windows_2_3"]
        usd = float((by_tag.get(pol_k) or {}).get("total_cost_equivalent_usd", 0.0))
        lines.append(
            f"| {pol_lbl} | {w1['AC@1']*100:.1f}% / {w1['Avg@5']*100:.1f}% | "
            f"{p23['AC@1']*100:.1f}% | {p23['AC@3']*100:.1f}% | {p23['Avg@5']*100:.1f}% | "
            f"{p23['Stale_Anchor@1']*100:.1f}% | {p23['Stale_Anchor@3']*100:.1f}% | "
            f"{p23['Shift_Trigger_Rate']*100:.1f}% | "
            f"{ps['mean_session_cortex_tokens']:,.0f} | {ps['mean_session_ear_tokens']:,.0f} | ${usd:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Table 3: Case-by-Case Static Forensics (`18` Blind Cases)",
            "",
            "| Case ID | Dataset | Fault | Root Cause | Qwen4B C2 Rk | F0 Rk | F1 Rk | F2 grep Rk | F3 C2-Uncapped Rk |",
            "|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for r in summary.get("part_a_case_forensics", []):
        def _rk(v: Any) -> str:
            return f"#{v}" if v is not None else "miss"

        lines.append(
            f"| `{r['case_id']}` | {r['dataset']} | {r['fault_type']} | `{r['root_cause']}` | "
            f"{_rk(r['qwen4b_c2_rank'])} | {_rk(r['arm_f0_long_context_raw_dump_rank'])} | "
            f"{_rk(r['arm_f1_raw_toolkit_rank'])} | {_rk(r['arm_f2_sre_grep_toolkit_rank'])} | "
            f"{_rk(r['arm_f3_memfog_c2_uncapped_rank'])} |"
        )

    lines.extend(
        [
            "",
            "## Table 4: Honest Go/No-Go Verdict & OpenRouter Billing Ledger",
            "",
            f"- **Verdict:** `{summary['verdict']['verdict']}`",
            f"- **Assessment:** {summary['verdict']['summary']}",
            f"- **Live Spend:** `${summary['billing_ledger']['total_live_cost_usd']:.4f}` "
            f"(cap `${summary['billing_ledger']['max_usd_cap']:.2f}`, "
            f"tripped=`{summary['billing_ledger']['budget_tripped']}`, "
            f"live_calls=`{summary['billing_ledger']['live_api_calls']}`, "
            f"disk_cache_hits=`{summary['billing_ledger']['disk_cache_hits']}`, "
            f"prompt_cache_hit_rate=`{summary['billing_ledger']['prompt_cache_hit_rate']*100:.1f}%`)",
            f"- **Total Tokens:** `prompt={summary['billing_ledger']['total_prompt_tokens']:,}` "
            f"(`cached={summary['billing_ledger']['total_cached_prompt_tokens']:,}`), "
            f"`completion={summary['billing_ledger']['total_completion_tokens']:,}`, "
            f"`reasoning={summary['billing_ledger']['total_reasoning_tokens']:,}`",
            "",
        ]
    )
    return "\n".join(lines)


def run_exp23(
    *,
    exp22b_dir: Path,
    out_dir: Path,
    requested_model: str = "auto",
    max_usd: float = DEFAULT_MAX_USD,
    max_workers: int = 4,
    f0_max_tokens: int = DEFAULT_F0_MAX_STREAM_TOKENS,
    part_a_max_tool_chars: int = DEFAULT_PART_A_MAX_TOOL_CHARS,
    part_b_max_tool_chars: int = DEFAULT_PART_B_MAX_TOOL_CHARS,
    reasoning_effort: str = "low",
    use_mock: bool = False,
    transport: Any = None,
    models_fetcher: Any = None,
) -> dict[str, Any]:
    """Execute Greenfield Experiment 2.3 cleanly on CPU (live OpenRouter or `--mock`)."""
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "api_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    bundle = _load_exp22b_local_bundle(exp22b_dir)
    sub18_ids: list[str] = bundle["sub18_ids"]
    sub18_answers: list[CaseGroundTruth] = bundle["sub18_answers"]
    blind_answers: dict[str, CaseGroundTruth] = bundle["blind_answers"]
    blind_views: dict[str, BlindCaseView] = bundle["blind_views"]
    blind_ears: dict[str, CachedPerServiceEarCase] = bundle["blind_ears"]

    # Step 0: Calibrate tau_shift strictly on 2 calibration chains (R2)
    tau_cal = calibrate_tau_shift(
        bundle["cal_chains"],
        bundle["cal_ears"],
        burnin_blocks=DEFAULT_BURNIN_BLOCKS,
    )
    tau_shift = float(tau_cal["tau_shift"])
    blind_chains: list[IncidentChain] = build_part_b_blind_chains(sub18_ids, blind_answers)

    print(
        f"[exp23] Loaded 18 stratified blind cases + 6 chains | tau_shift={tau_shift:.4f} "
        f"(cal median_stat={tau_cal['median_stationary_shift']:.4f}, min_cross={tau_cal['min_cross_incident_shift']:.4f})",
        flush=True,
    )

    # Step 1: Discover and verify OpenRouter model BEFORE firing any requests
    client: OpenRouterFrontierClient | None = None
    if use_mock and transport is None:
        model_spec = FrontierModelSpec(
            model_id="mock/frontier-flagship",
            name="Mock Frontier Flagship",
            context_length=1_000_000,
            prompt_price_per_token=1.0e-6,
            completion_price_per_token=5.0e-6,
            cache_read_price_per_token=5.0e-8,
            supported_parameters=("max_tokens", "reasoning", "seed", "temperature", "tools"),
        )
    else:
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key and transport is None:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set in environment. Save your OpenRouter key or pass --mock."
            )
        model_spec = discover_openrouter_frontier_model(
            requested_model=requested_model,
            fetcher=models_fetcher,
        )
        client = OpenRouterFrontierClient(
            model_spec=model_spec,
            api_key=api_key or "mock-key",
            cache_dir=cache_dir,
            max_usd=max_usd,
            temperature=0.0,
            seed=42,
            max_tokens=1600,
            reasoning_effort=(None if reasoning_effort.lower() in ("", "off", "disabled") else reasoning_effort),
            transport=transport,
        )

    print(
        f"[exp23] Resolved Frontier Model: {model_spec.model_id} | "
        f"ctx={model_spec.context_length:,} | "
        f"in=${model_spec.prompt_usd_per_1m:.2f}/1M | out=${model_spec.completion_usd_per_1m:.2f}/1M | "
        f"cache_read=${model_spec.cache_read_usd_per_1m:.3f}/1M | "
        f"hard_cap=${max_usd:.2f}",
        flush=True,
    )

    # Pre-compute per-service blind streams & spans once for Part A
    per_svc_streams_by_id = {
        cid: partition_blind_stream_by_service(blind_views[cid].stream_text)
        for cid in sub18_ids
    }
    per_svc_spans_by_id = {
        cid: {s: se.block_char_spans for s, se in blind_ears[cid].services.items()}
        for cid in sub18_ids
    }

    part_a_scores: dict[str, dict[str, Any]] = {}
    part_b_scores: dict[str, dict[str, Any]] = {}
    budget_error_msg: str | None = None

    def _gen_for(tag: str, *, mode: str) -> Any:
        if client is not None:
            return client.tagged(tag)
        if mode == "f0":
            return MockFrontierSingleShotGenerator(model_spec.model_id)
        if mode == "daemon":
            return MockDaemonDiagnosisGenerator(model_spec.model_id)
        return MockSurgicalDiagnosisGenerator(model_spec.model_id)

    try:
        # ---- Part A: 4 Telemetry Arms on 18 Stratified Blind Cases ----
        part_a_dir = out_dir / "part_a_static_18"
        part_a_dir.mkdir(parents=True, exist_ok=True)

        # Arm F0: Single-Shot 48k Raw Dump
        arm_f0_name = "arm_f0_long_context_raw_dump"
        print(f"[exp23] Running Part A {arm_f0_name} (18 blind cases)...", flush=True)
        f0_gen = _gen_for(arm_f0_name, mode="f0")
        f0_preds = _run_concurrent_items(
            sub18_ids,
            lambda cid: run_arm_f0_single_shot(
                blind_view=blind_views[cid],
                generator=f0_gen,
                arm_name=arm_f0_name,
                max_stream_tokens=f0_max_tokens,
            ),
            max_workers=max_workers,
        )
        _write_jsonl(part_a_dir / f"{arm_f0_name}.jsonl", f0_preds)
        part_a_scores[arm_f0_name] = score_blind_predictions(
            answers=sub18_answers,
            predictions_by_case={r["case_id"]: r for r in f0_preds},
            ear_params_b=0.0,
        )
        print(
            f"[exp23] {arm_f0_name}: AC@1={part_a_scores[arm_f0_name]['overall']['AC@1']*100:.1f}% "
            f"Avg@5={part_a_scores[arm_f0_name]['overall']['Avg@5']*100:.1f}% "
            f"(live_usd=${client.total_live_cost_usd if client else 0.0:.4f})",
            flush=True,
        )

        # Arm F1 (Raw Toolkit) & Arm F2 (grep Toolkit)
        for arm_name, arm_kind in (
            ("arm_f1_raw_toolkit", "raw"),
            ("arm_f2_sre_grep_toolkit", "regex"),
        ):
            print(f"[exp23] Running Part A {arm_name} (18 blind cases)...", flush=True)
            gen = _gen_for(arm_name, mode="surgical")
            preds = _run_concurrent_items(
                sub18_ids,
                lambda cid, _an=arm_name, _ak=arm_kind, _g=gen: run_surgical_diagnosis_case(
                    blind_view=blind_views[cid],
                    arm_name=_an,
                    arm_kind=_ak,
                    mode="logs_traces_only",
                    per_service_streams=per_svc_streams_by_id[cid],
                    per_service_block_spans=per_svc_spans_by_id[cid],
                    generator=_g,
                    max_steps=DEFAULT_MAX_AGENT_STEPS,
                    max_tool_chars=part_a_max_tool_chars,
                ),
                max_workers=max_workers,
            )
            _write_jsonl(part_a_dir / f"{arm_name}.jsonl", preds)
            part_a_scores[arm_name] = score_blind_predictions(
                answers=sub18_answers,
                predictions_by_case={r["case_id"]: r for r in preds},
                ear_params_b=0.0,
            )
            print(
                f"[exp23] {arm_name}: AC@1={part_a_scores[arm_name]['overall']['AC@1']*100:.1f}% "
                f"Avg@5={part_a_scores[arm_name]['overall']['Avg@5']*100:.1f}% "
                f"(live_usd=${client.total_live_cost_usd if client else 0.0:.4f})",
                flush=True,
            )

        # Arm F3: MemFog 0.6B Hidden+Spectral Anti-UUID Toolkit (Arm C2-Uncapped)
        arm_f3_name = "arm_f3_memfog_c2_uncapped"
        print(f"[exp23] Running Part A {arm_f3_name} (18 blind cases)...", flush=True)
        f3_gen = _gen_for(arm_f3_name, mode="surgical")
        f3_preds = _run_concurrent_items(
            sub18_ids,
            lambda cid: run_arm_f3_uncapped_case(
                blind_view=blind_views[cid],
                persvc_ear=blind_ears[cid],
                per_service_streams=per_svc_streams_by_id[cid],
                generator=f3_gen,
                arm_name=arm_f3_name,
                burnin_blocks=DEFAULT_BURNIN_BLOCKS,
                skim_blocks_per_service=DEFAULT_SKIM_BLOCKS_PER_SERVICE,
                max_steps=DEFAULT_MAX_AGENT_STEPS,
                max_tool_chars=part_a_max_tool_chars,
            ),
            max_workers=max_workers,
        )
        _write_jsonl(part_a_dir / f"{arm_f3_name}.jsonl", f3_preds)
        part_a_scores[arm_f3_name] = score_blind_predictions(
            answers=sub18_answers,
            predictions_by_case={r["case_id"]: r for r in f3_preds},
            ear_params_b=0.6,
        )
        part_a_scores[arm_f3_name]["mean_skim_ear_tokens_per_case"] = round(
            sum(int(r.get("skim_ear_prefill_tokens", 0)) for r in f3_preds) / float(len(f3_preds)), 1
        )
        part_a_scores[arm_f3_name]["mean_deep_ear_tokens_per_case"] = round(
            sum(int(r.get("deep_ear_prefill_tokens", 0)) for r in f3_preds) / float(len(f3_preds)), 1
        )
        print(
            f"[exp23] {arm_f3_name}: AC@1={part_a_scores[arm_f3_name]['overall']['AC@1']*100:.1f}% "
            f"Avg@5={part_a_scores[arm_f3_name]['overall']['Avg@5']*100:.1f}% "
            f"(skim={part_a_scores[arm_f3_name]['mean_skim_ear_tokens_per_case']:,.0f}, "
            f"deep={part_a_scores[arm_f3_name]['mean_deep_ear_tokens_per_case']:,.0f}, "
            f"live_usd=${client.total_live_cost_usd if client else 0.0:.4f})",
            flush=True,
        )

        # ---- Part B: 3 Continuous On-Call Memory Policies on 6 Real 3-Incident Chains ----
        part_b_dir = out_dir / "part_b_shift_chains_6"
        part_b_dir.mkdir(parents=True, exist_ok=True)

        for pol_name in (
            "policy_s1_append_raw",
            "policy_s2_append_grep",
            "policy_s3_memfog_shift_eviction",
        ):
            print(f"[exp23] Running Part B {pol_name} (6 chains x 3 windows)...", flush=True)
            p_gen = _gen_for(pol_name, mode="daemon")
            chain_runs = _run_concurrent_items(
                blind_chains,
                lambda ch, _pn=pol_name, _pg=p_gen: run_continuous_oncall_chain(
                    chain=ch,
                    blind_views_by_id=blind_views,
                    persvc_ears_by_id=blind_ears,
                    policy_name=_pn,
                    generator=_pg,
                    tau_shift=tau_shift,
                    burnin_blocks=DEFAULT_BURNIN_BLOCKS,
                    max_steps_per_window=DEFAULT_PART_B_MAX_STEPS_PER_WINDOW,
                    max_tool_chars=part_b_max_tool_chars,
                ),
                max_workers=max_workers,
            )
            _write_jsonl(part_b_dir / f"{pol_name}.jsonl", chain_runs)
            part_b_scores[pol_name] = score_part_b_policy(
                chains=blind_chains,
                chain_runs=chain_runs,
                blind_answers_by_id=blind_answers,
            )
            p23 = part_b_scores[pol_name]["post_shift_windows_2_3"]
            print(
                f"[exp23] {pol_name}: Post-Shift AC@1={p23['AC@1']*100:.1f}% Avg@5={p23['Avg@5']*100:.1f}% "
                f"Stale@1={p23['Stale_Anchor@1']*100:.1f}% Stale@3={p23['Stale_Anchor@3']*100:.1f}% "
                f"Trigger={p23['Shift_Trigger_Rate']*100:.1f}% "
                f"(live_usd=${client.total_live_cost_usd if client else 0.0:.4f})",
                flush=True,
            )

    except BudgetExceededError as exc:
        budget_error_msg = str(exc)
        print(f"[exp23] CIRCUIT-BREAKER HALT: {budget_error_msg}", flush=True)

    billing = (
        client.billing_ledger()
        if client is not None
        else {
            "model_spec": model_spec.to_dict(),
            "max_usd_cap": round(float(max_usd), 4),
            "budget_tripped": False,
            "live_api_calls": 0,
            "disk_cache_hits": 0,
            "total_prompt_tokens": 0,
            "total_cached_prompt_tokens": 0,
            "prompt_cache_hit_rate": 0.0,
            "total_completion_tokens": 0,
            "total_reasoning_tokens": 0,
            "total_live_cost_usd": 0.0,
            "total_cached_replay_cost_usd": 0.0,
            "total_cost_equivalent_usd": 0.0,
            "by_tag": {},
        }
    )

    case_forensics = _build_case_forensics(sub18_answers, part_a_scores, bundle["qwen4b_ref"])
    verdict = _compute_honest_verdict(part_a_scores, part_b_scores, bundle["qwen4b_ref"], billing)
    elapsed_s = round(max(0.0, time.perf_counter() - t0), 2)

    summary: dict[str, Any] = {
        "schema": "exp23_frontier_headroom_v1",
        "elapsed_seconds": elapsed_s,
        "modal_gpu_cost_usd": 0.0,
        "use_mock": bool(use_mock and transport is None),
        "model_spec": model_spec.to_dict(),
        "sub18_ids": sub18_ids,
        "part_b_chains": [ch.to_dict() for ch in blind_chains],
        "tau_shift_calibration": tau_cal,
        "qwen4b_reference_18": bundle["qwen4b_ref"],
        "part_a_scores": part_a_scores,
        "part_b_scores": part_b_scores,
        "part_a_case_forensics": case_forensics,
        "billing_ledger": billing,
        "budget_error": budget_error_msg,
        "verdict": verdict,
    }

    (out_dir / "exp23_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    report_md = render_markdown_report(summary)
    (out_dir / "exp23_report.md").write_text(report_md + "\n", encoding="utf-8")
    print(f"[exp23] Complete in {elapsed_s:.1f}s -> {out_dir / 'exp23_summary.json'}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Greenfield Exp 2.3: OpenRouter Frontier Headroom & Multi-Incident Stale-Shift Diagnostic"
    )
    parser.add_argument(
        "--exp22b-dir",
        type=Path,
        default=Path("runs/stage2b2_exp22b_rcaeval_surgical"),
        help="Path to local Exp 2.2b artifacts directory (default: runs/stage2b2_exp22b_rcaeval_surgical)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/stage2b2_exp23_frontier_headroom"),
        help="Output directory for Exp 2.3 results and api_cache/",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="auto",
        help="OpenRouter model ID or 'auto' for live /models flagship discovery",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=DEFAULT_MAX_USD,
        help="Hard live USD circuit-breaker cap (default: 3.50)",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=4,
        help="Bounded concurrent OpenRouter workers (default: 4)",
    )
    parser.add_argument(
        "--f0-max-tokens",
        type=int,
        default=DEFAULT_F0_MAX_STREAM_TOKENS,
        help="Arm F0 single-shot raw telemetry token cap (default: 48000)",
    )
    parser.add_argument(
        "--part-a-max-tool-chars",
        type=int,
        default=DEFAULT_PART_A_MAX_TOOL_CHARS,
        help="Part A per-step tool output char cap (default: 36000)",
    )
    parser.add_argument(
        "--part-b-max-tool-chars",
        type=int,
        default=DEFAULT_PART_B_MAX_TOOL_CHARS,
        help="Part B per-step tool output char cap (default: 16000)",
    )
    parser.add_argument(
        "--reasoning-effort",
        type=str,
        default="low",
        help="OpenRouter reasoning effort when supported ('low', 'minimal', 'none', or 'off')",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Run zero-API-key offline mock verification against real local Exp 2.2b caches",
    )
    args = parser.parse_args(argv)

    summary = run_exp23(
        exp22b_dir=args.exp22b_dir,
        out_dir=args.out_dir,
        requested_model=args.model,
        max_usd=args.max_usd,
        max_workers=args.max_workers,
        f0_max_tokens=args.f0_max_tokens,
        part_a_max_tool_chars=args.part_a_max_tool_chars,
        part_b_max_tool_chars=args.part_b_max_tool_chars,
        reasoning_effort=args.reasoning_effort,
        use_mock=args.mock,
    )
    return 2 if summary["billing_ledger"].get("budget_tripped") else 0


if __name__ == "__main__":
    raise SystemExit(main())
