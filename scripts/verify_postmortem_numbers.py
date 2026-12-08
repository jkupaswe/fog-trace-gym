#!/usr/bin/env python3
"""Deterministic Zero-Dependency Audit for `docs/FALSIFICATION_POSTMORTEM.md` & `README.md`.

Verifies two hard invariants using pure Python 3.12 stdlib (`$0.00` compute):
  1. Every headline metric, token count, latency, VRAM figure, cache-hit rate, and dollar
     figure cited in `docs/FALSIFICATION_POSTMORTEM.md` and `README.md` matches the recorded
     run JSONs (`stage2b2_unified`, `stage2b2_p132_fog_rlvr`, `exp21`, `exp21b`, `exp22`,
     `exp22b`, `exp23`) within rounding tolerance (`1e-3`).
  2. Secret-hygiene scan confirms zero OpenRouter keys, Modal token credentials, or raw
     Bearer credentials exist anywhere in tracked repository files or summary artifacts.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

# Secret patterns constructed via concatenation so this script does not match itself.
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("openrouter_key", re.compile(r"\b" + "sk" + r"-or-v1-[A-Za-z0-9]{16,}")),
    ("openrouter_prefix", re.compile(r"\b" + "sk" + r"-or-[A-Za-z0-9_-]{12,}")),
    ("openai_key", re.compile(r"\b" + "sk" + r"-proj-[A-Za-z0-9_-]{20,}")),
    ("github_pat", re.compile(r"\b(" + "ghp" + r"|" + "gho" + r"|" + "github_pat" + r")_[A-Za-z0-9_]{20,}")),
    ("modal_token_assignment", re.compile(r"\b" + "MODAL" + r"_TOKEN_(?:ID|SECRET)\s*=\s*['\"]?[A-Za-z0-9_-]{12,}")),
    ("bearer_literal_secret", re.compile(r"Bearer\s+(?:" + "sk" + r"-|ak-|as-|" + "ghp" + r"_)[A-Za-z0-9._-]{12,}")),
    ("private_key_block", re.compile(r"-----BEGIN [A-Z ]+" + "PRIVATE KEY" + r"-----")),
)


@dataclass(frozen=True)
class MetricAssertion:
    """Single audited claim tying a JSON value directly to markdown documentation."""

    name: str
    expected: float
    actual: float
    tol: float
    doc_tokens: tuple[str, ...]
    check_readme: bool = False
    readme_tokens: tuple[str, ...] | None = None


def _load_json(rel_path: str) -> dict[str, Any]:
    path = REPO_ROOT / rel_path
    if not path.is_file():
        raise FileNotFoundError(f"Required summary JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def build_metric_assertions() -> list[MetricAssertion]:
    """Load all local/committed experiment summary JSONs and construct exact metric assertions."""
    # Stage 2B-2 & P1.3.2
    s1_done = _load_json("runs/stage2b2_unified/stage1_kv_and_spectral_eval/done.marker")
    s2_done = _load_json("runs/stage2b2_unified/stage2_path_a_baseline_a2_lora/done.marker")
    s3_done = _load_json("runs/stage2b2_unified/stage3_path_b_rlvr_valve/done.marker")
    s2_ood98 = _load_json("runs/stage2b2_unified/stage2_path_a_baseline_a2_lora/eval_a2_lora_ood98/summary.json")
    s3_canon = _load_json("runs/stage2b2_unified/stage3_path_b_rlvr_valve/eval_a4_rlvr_canonical/summary.json")

    p132_meta = _load_json("runs/stage2b2_p132_fog_rlvr/modal_p132_metadata.json")
    p132_t111b = _load_json("runs/stage2b2_p132_fog_rlvr/t111b_latency_vram_benchmark.json")
    p132_canon = _load_json("runs/stage2b2_p132_fog_rlvr/eval_canon_p132/summary.json")
    p132_ood98 = _load_json("runs/stage2b2_p132_fog_rlvr/eval_ood98_p132/summary.json")

    # Exp 2.1, 2.1b, 2.2, 2.2b, 2.3
    e21 = _load_json("runs/stage2b2_exp21_asymmetric_ear/exp21_summary.json")
    e21b = _load_json("runs/stage2b2_exp21b_foveal_cascade/exp21b_summary.json")
    e22 = _load_json("runs/stage2b2_exp22_rcaeval_bitter_lesson/exp22_summary.json")
    e22b = _load_json("runs/stage2b2_exp22b_rcaeval_surgical/exp22b_summary.json")
    e23 = _load_json("runs/stage2b2_exp23_frontier_headroom/exp23_summary.json")

    assertions: list[MetricAssertion] = []

    def add(
        name: str,
        expected: float,
        actual: float,
        doc_tokens: tuple[str, ...],
        *,
        tol: float = 1e-3,
        check_readme: bool = False,
        readme_tokens: tuple[str, ...] | None = None,
    ) -> None:
        assertions.append(
            MetricAssertion(
                name=name,
                expected=float(expected),
                actual=float(actual),
                tol=float(tol),
                doc_tokens=doc_tokens,
                check_readme=check_readme,
                readme_tokens=readme_tokens,
            )
        )

    # --- Stage 2B-2 & P1.3.2 ---
    s2b2_elapsed = (
        float(s1_done["elapsed_seconds"])
        + float(s2_done["elapsed_seconds"])
        + float(s3_done["elapsed_seconds"])
    )
    add("stage2b2_total_elapsed_s", 7312.444, s2b2_elapsed, ("7,312.4s",), tol=0.1)
    add("stage2b2_a2_ood98_pass", 0.9583, s2_ood98["pass_rates"]["overall"], ("95.8%",))
    add("stage2b2_pathb_foggy_collapse", 0.0, s3_canon["pass_rates"]["foggy"], ("0.0%",))
    add("p132_canon_pass", 0.950, p132_canon["pass_rates"]["overall"], ("95.0%",))
    add("p132_ood98_pass", 1.000, p132_ood98["pass_rates"]["overall"], ("100.0%",))
    add("p132_ood98_reward", 12.037, p132_ood98["mean_rewards"]["overall"], ("+12.037",))
    t111b_98_p132 = p132_t111b["slices"]["snr_098"]["p132_rlvr_valve"]
    t111b_98_a2 = p132_t111b["slices"]["snr_098"]["baseline_a2_lora"]
    add(
        "t111b_snr98_ear_prefill_frac",
        0.9321,
        t111b_98_p132["sensor_prefill_tokens"] / t111b_98_p132["combined_forward_tokens"],
        ("93.2%", "475,760 / 510,435"),
        check_readme=True,
        readme_tokens=("93.2%",),
    )
    add("t111b_snr98_p132_wall_s", 7.010, t111b_98_p132["mean_episode_wall_seconds"], ("7.010s",))
    add("t111b_snr98_a2_wall_s", 7.570, t111b_98_a2["mean_episode_wall_seconds"], ("7.570s",))
    add("p132_elapsed_s", 4215.18, p132_meta["elapsed_seconds"], ("4,215.2s",), tol=0.1)

    # --- Exp 2.1 (Asymmetric 0.6B Ear) ---
    e21_p2_ood98 = e21["phase2"]["eval_ood98_rlvr"]
    e21_ret = e21_p2_ood98["latched_events"] / float(e21_p2_ood98["total_lines_seen"])
    add("exp21_ood98_pass", 1.000, e21_p2_ood98["pass_overall"], ("100.0%",), check_readme=True)
    add("exp21_ood98_clear_fpr", 0.000, e21_p2_ood98["clear_fpr"], ("0.0%",), check_readme=True)
    add("exp21_ood98_retention_rate", 0.0028, e21_ret, ("0.28%",), check_readme=True)
    e21_p3_98 = e21["phase3"]["slices"]["snr_098"]
    e21_p3_95 = e21["phase3"]["slices"]["snr_095"]
    add(
        "exp21_p3_snr98_wall_speedup",
        1.503,
        e21_p3_98["baseline_a2_lora"]["mean_episode_wall_seconds"]
        / e21_p3_98["asymmetric_qwen3_0p6b"]["mean_episode_wall_seconds"],
        ("1.50×",),
        tol=0.01,
        check_readme=True,
    )
    add("exp21_p3_snr98_06b_wall_s", 5.053, e21_p3_98["asymmetric_qwen3_0p6b"]["mean_episode_wall_seconds"], ("5.053s",))
    add("exp21_p3_snr98_a2_wall_s", 7.594, e21_p3_98["baseline_a2_lora"]["mean_episode_wall_seconds"], ("7.594s",))
    add(
        "exp21_amdahl_policy_frac_snr98",
        0.6492,
        e21_p3_98["asymmetric_qwen3_0p6b"]["mean_policy_wall_seconds"]
        / e21_p3_98["asymmetric_qwen3_0p6b"]["mean_episode_wall_seconds"],
        ("64.9%",),
    )
    add(
        "exp21_amdahl_policy_frac_snr95",
        0.8510,
        e21_p3_95["asymmetric_qwen3_0p6b"]["mean_policy_wall_seconds"]
        / e21_p3_95["asymmetric_qwen3_0p6b"]["mean_episode_wall_seconds"],
        ("85.1%",),
    )
    add("exp21_elapsed_s", 5140.53, e21["elapsed_seconds"], ("5,140.5s",), tol=0.1)

    # --- Exp 2.1b (Foveal Cascade & Split B/C) ---
    s_b = e21b["phase2"]["splits"]["split_b_ood98"]
    s_c = e21b["phase2"]["splits"]["split_c_ood98_confounders"]
    add(
        "exp21_splitb_4b_equiv_ratio",
        7.404,
        s_b["baseline_a2_lora"]["four_b_equiv_tokens"] / s_b["exp21_0p6b_solo"]["four_b_equiv_tokens"],
        ("7.40×",),
        tol=0.01,
        check_readme=True,
    )
    add(
        "exp21b_splitc_vram_ratio",
        3.684,
        s_c["baseline_a2_lora"]["peak_cuda_reserved_mb"] / s_c["exp21_0p6b_solo"]["peak_cuda_reserved_mb"],
        ("3.68×", "17,558 MB", "64,690 MB"),
        tol=0.01,
        check_readme=True,
        readme_tokens=("3.68×", "17.6 GB", "64.7 GB"),
    )
    add("exp21b_splitc_a2_reward", 1.738, s_c["baseline_a2_lora"]["mean_reward_overall"], ("+1.738",))
    add("exp21b_splitc_06b_reward", 9.116, s_c["exp21_0p6b_solo"]["mean_reward_overall"], ("+9.116",))
    add(
        "exp21b_sign_inverted_roc_auc",
        0.9439,
        1.0 - e21b["phase2"]["epistemic_physics_split_c"]["causal_vs_unseen_confounder_roc_auc"]["neg_delta_nll"],
        ("0.9439",),
        check_readme=True,
    )
    # 88-episode aggregates across Splits A, B, C
    solo_pass = sum(
        round(arms["exp21_0p6b_solo"]["pass_overall"] * arms["exp21_0p6b_solo"]["num_episodes"])
        for arms in e21b["phase2"]["splits"].values()
    )
    casc_pass = sum(
        round(arms["exp21b_foveal_cascade"]["pass_overall"] * arms["exp21b_foveal_cascade"]["num_episodes"])
        for arms in e21b["phase2"]["splits"].values()
    )
    add("exp21b_88ep_solo_pass", 83 / 88.0, solo_pass / 88.0, ("94.3%",), check_readme=True)
    add("exp21b_88ep_cascade_pass", 80 / 88.0, casc_pass / 88.0, ("90.9%",), check_readme=True)
    add("exp21b_elapsed_s", 11042.75, e21b["elapsed_seconds"], ("11,042.8s",), tol=0.1)

    # --- Exp 2.2 (Bitter Lesson RCAEval) ---
    e22_sb = e22["phase4"]["scoreboard"]
    e22_fm = e22["phase4"]["forensics"]["methods"]
    add("exp22_arm_b_ac1", 0.4833, e22_sb["arm_b_sre_regex"]["overall"]["AC@1"], ("48.3%",), check_readme=True)
    add("exp22_arm_c_ac1", 0.4500, e22_sb["arm_c_raw_nll_top10"]["overall"]["AC@1"], ("45.0%",), check_readme=True)
    add("exp22_arm_d_ac1", 0.4667, e22_sb["arm_d_conv_gate_top10"]["overall"]["AC@1"], ("46.7%",), check_readme=True)
    add("exp22_arm_d_wall_s", 5.124, e22_sb["arm_d_conv_gate_top10"]["efficiency"]["mean_total_wall_s_per_case"], ("5.124",))
    add("exp22_arm_b_wall_s", 3.510, e22_sb["arm_b_sre_regex"]["efficiency"]["mean_total_wall_s_per_case"], ("3.510",))
    add("exp22_arm_d_4b_eq", 38264.4, e22_sb["arm_d_conv_gate_top10"]["efficiency"]["mean_four_b_equiv_tokens_per_case"], ("38,264",), tol=1.0)
    add("exp22_arm_b_4b_eq", 11769.4, e22_sb["arm_b_sre_regex"]["efficiency"]["mean_four_b_equiv_tokens_per_case"], ("11,769",), tol=1.0)
    add("exp22_upfront_ear_tok", 164433.4, e22_sb["arm_c_raw_nll_top10"]["efficiency"]["mean_ear_prefill_tokens_per_case"], ("164,433",), tol=1.0)
    add("exp22_arm_c_uuid_pct", 43.41, e22_fm["arm_c_raw_nll_top10"]["overall"]["taxonomy_all"]["pre_inject_high_entropy_uuid_pct"], ("43.41%",), tol=0.01)
    add("exp22_arm_d_uuid_pct", 43.89, e22_fm["arm_d_conv_gate_top10"]["overall"]["taxonomy_all"]["pre_inject_high_entropy_uuid_pct"], ("43.89%",), tol=0.01)
    add("exp22_arm_c_lift", 0.916, e22_fm["arm_c_raw_nll_top10"]["overall"]["signal_concentration_lift"], ("0.916×",))
    add("exp22_tt_hidden_lift", 0.736, e22_fm["probe_0p6b_hidden_drift"]["by_system"]["TT"]["signal_concentration_lift"], ("0.736×",), check_readme=True)
    add("exp22_grep_re2_lift", 0.960, e22_fm["arm_b_sre_regex"]["by_suite"]["RE2"]["signal_concentration_lift"], ("0.960×",))
    add("exp22_grep_all_miss_rate", 0.1429, 1.0 - e22_fm["arm_b_sre_regex"]["overall"]["case_rc_capture_rate"], ("14.3%",))
    add("exp22_conv_best_epoch", 0.0, float(e22["phase2"]["best_epoch"]), ("best_epoch = 0",))
    add("exp22_conv_ent0_ep1", 7.4806, float(e22["phase2"]["history"][0]["mean_first_step_entropy"]), ("7.4806 nats",))
    add("exp22_elapsed_s", 1718.42, e22["total_elapsed_seconds"], ("1,718.4s",), tol=0.1)

    # --- Exp 2.2b (Surgical Per-Service C2/D2) ---
    e22b_m1 = e22b["phase6"]["scoreboard_logs_traces_only"]
    e22b_m2 = e22b["phase6"]["scoreboard_full_toolkit"]
    e22b_f6 = e22b["phase6"]["forensics"]
    add("exp22b_m1_raw_tt_avg5", 0.0200, e22b_m1["arm_a_raw_telemetry"]["by_system"]["TT"]["Avg@5"], ("2.0%",))
    add("exp22b_m1_grep_ac1", 0.1833, e22b_m1["arm_b_sre_regex"]["overall"]["AC@1"], ("18.3%",), check_readme=True)
    add("exp22b_m1_grep_ac3", 0.3833, e22b_m1["arm_b_sre_regex"]["overall"]["AC@3"], ("38.3%",))
    add("exp22b_m1_grep_tt_avg5", 0.3400, e22b_m1["arm_b_sre_regex"]["by_system"]["TT"]["Avg@5"], ("34.0%",))
    add("exp22b_m1_c2_ac1", 0.2500, e22b_m1["arm_c2_persvc_zero_train"]["overall"]["AC@1"], ("25.0%",), check_readme=True)
    add("exp22b_m1_c2_ac3", 0.5167, e22b_m1["arm_c2_persvc_zero_train"]["overall"]["AC@3"], ("51.7%",))
    add("exp22b_m1_c2_avg5", 0.4467, e22b_m1["arm_c2_persvc_zero_train"]["overall"]["Avg@5"], ("44.7%",))
    add("exp22b_m1_c2_tt_avg5", 0.4400, e22b_m1["arm_c2_persvc_zero_train"]["by_system"]["TT"]["Avg@5"], ("44.0%",))
    add("exp22b_m2_c2_ac1", 0.5000, e22b_m2["arm_c2_persvc_zero_train"]["overall"]["AC@1"], ("50.0%",), check_readme=True)
    add("exp22b_m2_c2_avg5", 0.6500, e22b_m2["arm_c2_persvc_zero_train"]["overall"]["Avg@5"], ("65.0%",))
    add("exp22b_m2_c2_4b_eq", 15544.0, e22b_m2["arm_c2_persvc_zero_train"]["efficiency"]["mean_four_b_equiv_tokens_per_case"], ("15,544",), tol=1.0)
    add("exp22b_m2_c2_ear_tok", 16796.9, e22b_m2["arm_c2_persvc_zero_train"]["efficiency"]["mean_ear_prefill_tokens_per_case"], ("16,797",), tol=1.0, check_readme=True)
    add(
        "exp22b_m2_ear_reduction_ratio",
        9.7895,
        e22_sb["arm_c_raw_nll_top10"]["efficiency"]["mean_ear_prefill_tokens_per_case"]
        / e22b_m2["arm_c2_persvc_zero_train"]["efficiency"]["mean_ear_prefill_tokens_per_case"],
        ("9.79×",),
        tol=0.01,
        check_readme=True,
    )
    add("exp22b_m2_lazy_svcs", 1.72, e22b_m2["arm_c2_persvc_zero_train"]["efficiency"]["mean_lazy_services_scanned_per_case"], ("1.72",), tol=0.01)
    add("exp22b_tt_persvc_quota_lift", 1.318, e22b_f6["per_service_10pct_quota"]["arm_c2_persvc_zero_train"]["by_system"]["TT"]["signal_concentration_lift"], ("1.318×",), check_readme=True)
    add("exp22b_d2_num_params", 18809.0, float(e22b["phase2"]["num_parameters"]), ("18,809",))
    add("exp22b_d2_best_epoch", 0.0, float(e22b["phase2"]["best_epoch"]), ("best_epoch = 0",))
    add("exp22b_elapsed_s", 6329.84, e22b["total_elapsed_seconds"], ("6,329.8s",), tol=0.1)

    # --- Exp 2.3 (Frontier Headroom & Multi-Incident Shift Falsification) ---
    e23_pa = e23["part_a_scores"]
    e23_pb = e23["part_b_scores"]
    e23_bill = e23["billing_ledger"]
    e23_tag = e23_bill["by_tag"]

    assert e23["verdict"]["verdict"] == "NO_GO_FALSIFIED_ON_FRONTIER"
    add("exp23_f0_ac1", 0.9444, e23_pa["arm_f0_long_context_raw_dump"]["overall"]["AC@1"], ("94.4%",), check_readme=True)
    add("exp23_f0_avg5", 0.9444, e23_pa["arm_f0_long_context_raw_dump"]["overall"]["Avg@5"], ("94.4%",), check_readme=True)
    add("exp23_f1_ac1", 0.6111, e23_pa["arm_f1_raw_toolkit"]["overall"]["AC@1"], ("61.1%",), check_readme=True)
    add("exp23_f1_avg5", 0.7556, e23_pa["arm_f1_raw_toolkit"]["overall"]["Avg@5"], ("75.6%",))
    add("exp23_f2_ac1", 0.6111, e23_pa["arm_f2_sre_grep_toolkit"]["overall"]["AC@1"], ("61.1%",), check_readme=True)
    add("exp23_f2_avg5", 0.8333, e23_pa["arm_f2_sre_grep_toolkit"]["overall"]["Avg@5"], ("83.3%",))
    add("exp23_f3_ac1", 0.7778, e23_pa["arm_f3_memfog_c2_uncapped"]["overall"]["AC@1"], ("77.8%",), check_readme=True)
    add("exp23_f3_avg5", 0.8778, e23_pa["arm_f3_memfog_c2_uncapped"]["overall"]["Avg@5"], ("87.8%",))
    add(
        "exp23_f3_minus_f2_ac1",
        0.1667,
        e23_pa["arm_f3_memfog_c2_uncapped"]["overall"]["AC@1"]
        - e23_pa["arm_f2_sre_grep_toolkit"]["overall"]["AC@1"],
        ("+16.7 pp AC@1",),
        check_readme=True,
    )
    add(
        "exp23_f0_vs_f3_cost_ratio",
        6.984,
        e23_tag["arm_f0_long_context_raw_dump"]["total_cost_equivalent_usd"]
        / e23_tag["arm_f3_memfog_c2_uncapped"]["total_cost_equivalent_usd"],
        ("7.0×",),
        tol=0.05,
        check_readme=True,
    )
    add("exp23_s1_post_avg5", 0.9000, e23_pb["policy_s1_append_raw"]["post_shift_windows_2_3"]["Avg@5"], ("90.0%",), check_readme=True)
    add("exp23_s1_stale1", 0.0000, e23_pb["policy_s1_append_raw"]["post_shift_windows_2_3"]["Stale_Anchor@1"], ("0.0%",), check_readme=True)
    add("exp23_s2_post_avg5", 0.8667, e23_pb["policy_s2_append_grep"]["post_shift_windows_2_3"]["Avg@5"], ("86.7%",), check_readme=True)
    add("exp23_s2_stale1", 0.0000, e23_pb["policy_s2_append_grep"]["post_shift_windows_2_3"]["Stale_Anchor@1"], ("0.0%",), check_readme=True)
    add("exp23_s3_post_ac1", 0.4167, e23_pb["policy_s3_memfog_shift_eviction"]["post_shift_windows_2_3"]["AC@1"], ("41.7%",), check_readme=True)
    add("exp23_s3_post_avg5", 0.7167, e23_pb["policy_s3_memfog_shift_eviction"]["post_shift_windows_2_3"]["Avg@5"], ("71.7%",), check_readme=True)
    add("exp23_s3_stale1", 0.1667, e23_pb["policy_s3_memfog_shift_eviction"]["post_shift_windows_2_3"]["Stale_Anchor@1"], ("16.7%",))
    add("exp23_s3_trigger_rate", 0.8333, e23_pb["policy_s3_memfog_shift_eviction"]["post_shift_windows_2_3"]["Shift_Trigger_Rate"], ("83.3%",))

    # KV Prefix-Cache Inequality exact numbers
    s2_cache_rate = e23_tag["policy_s2_append_grep"]["cached_prompt_tokens"] / float(
        e23_tag["policy_s2_append_grep"]["prompt_tokens"]
    )
    s3_cache_rate = e23_tag["policy_s3_memfog_shift_eviction"]["cached_prompt_tokens"] / float(
        e23_tag["policy_s3_memfog_shift_eviction"]["prompt_tokens"]
    )
    s3_vs_s2_cost_pct = (
        e23_tag["policy_s3_memfog_shift_eviction"]["total_cost_equivalent_usd"]
        / e23_tag["policy_s2_append_grep"]["total_cost_equivalent_usd"]
        - 1.0
    )
    add("exp23_s2_cache_hit_rate", 0.8412, s2_cache_rate, ("84.1%",), check_readme=True)
    add("exp23_s3_cache_hit_rate", 0.6347, s3_cache_rate, ("63.5%",), check_readme=True)
    add("exp23_s3_vs_s2_equiv_cost_penalty", 0.3071, s3_vs_s2_cost_pct, ("+30.7%", "$0.1796", "$0.1374"), check_readme=True)
    add("exp23_total_live_usd", 3.2440, e23_bill["total_live_cost_usd"], ("$3.2440",))
    add("exp23_elapsed_s", 354.16, e23["elapsed_seconds"], ("354.2s",), tol=0.1)

    return assertions


def scan_tracked_files_for_secrets(repo_root: Path = REPO_ROOT) -> tuple[int, list[str]]:
    """Scan all git-tracked files (plus key docs/summaries) for leaked API keys or bearer tokens."""
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    rel_paths = [p.strip() for p in proc.stdout.splitlines() if p.strip()]
    # Also scan untracked target docs/scripts if not staged yet
    for extra in (
        "README.md",
        "docs/FALSIFICATION_POSTMORTEM.md",
        "docs/backlog.csv",
        "scripts/verify_postmortem_numbers.py",
        "tests/test_postmortem_integrity.py",
    ):
        if extra not in rel_paths and (repo_root / extra).is_file():
            rel_paths.append(extra)

    findings: list[str] = []
    scanned = 0
    for rel in sorted(set(rel_paths)):
        fp = repo_root / rel
        if not fp.is_file():
            continue
        try:
            text = fp.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        scanned += 1
        for label, pat in _SECRET_PATTERNS:
            for m in pat.finditer(text):
                findings.append(f"{rel}: matched {label} ({m.group(0)[:16]}...)")
    return scanned, findings


def verify_all(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Run all numeric, document-consistency, verdict, and secret-hygiene assertions."""
    postmortem_path = repo_root / "docs" / "FALSIFICATION_POSTMORTEM.md"
    readme_path = repo_root / "README.md"
    if not postmortem_path.is_file():
        raise FileNotFoundError(f"Missing {postmortem_path}")
    if not readme_path.is_file():
        raise FileNotFoundError(f"Missing {readme_path}")

    postmortem_text = postmortem_path.read_text(encoding="utf-8")
    readme_text = readme_path.read_text(encoding="utf-8")

    assertions = build_metric_assertions()
    numeric_failures: list[str] = []
    doc_failures: list[str] = []

    for item in assertions:
        diff = abs(item.actual - item.expected)
        if diff > item.tol:
            numeric_failures.append(
                f"{item.name}: actual={item.actual} vs expected={item.expected} (diff={diff:.6f} > tol={item.tol})"
            )
        for tok in item.doc_tokens:
            if tok not in postmortem_text:
                doc_failures.append(f"{item.name}: token {tok!r} missing from docs/FALSIFICATION_POSTMORTEM.md")
        if item.check_readme:
            r_toks = item.readme_tokens if item.readme_tokens is not None else item.doc_tokens
            for tok in r_toks:
                if tok not in readme_text:
                    doc_failures.append(f"{item.name}: token {tok!r} missing from README.md")

    # Required verdict string in both docs
    for label, txt in (("docs/FALSIFICATION_POSTMORTEM.md", postmortem_text), ("README.md", readme_text)):
        if "NO_GO_FALSIFIED_ON_FRONTIER" not in txt:
            doc_failures.append(f"verdict: 'NO_GO_FALSIFIED_ON_FRONTIER' missing from {label}")

    scanned_files, secret_findings = scan_tracked_files_for_secrets(repo_root)

    return {
        "passed": not (numeric_failures or doc_failures or secret_findings),
        "num_metric_assertions": len(assertions),
        "numeric_failures": numeric_failures,
        "doc_failures": doc_failures,
        "secret_scan_files": scanned_files,
        "secret_findings": secret_findings,
    }


def main() -> int:
    report = verify_all(REPO_ROOT)
    print(
        f"[postmortem-audit] Metric assertions: "
        f"{report['num_metric_assertions'] - len(report['numeric_failures'])}/{report['num_metric_assertions']} passed"
    )
    print(
        f"[postmortem-audit] Doc consistency failures: {len(report['doc_failures'])}"
    )
    print(
        f"[postmortem-audit] Secret hygiene scan: {report['secret_scan_files']} files scanned, "
        f"{len(report['secret_findings'])} findings"
    )
    for err in report["numeric_failures"]:
        print(f"  [NUMERIC FAIL] {err}", file=sys.stderr)
    for err in report["doc_failures"]:
        print(f"  [DOC FAIL] {err}", file=sys.stderr)
    for err in report["secret_findings"]:
        print(f"  [SECRET FAIL] {err}", file=sys.stderr)
    if report["passed"]:
        print("[postmortem-audit] PASS — all numbers, docs, and secret-hygiene checks verified ($0.00 compute).")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
