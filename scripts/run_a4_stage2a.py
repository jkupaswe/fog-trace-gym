#!/usr/bin/env python3
"""Stage 2A Zero-Training A4 Working-Memory Latch & Same-Model Control Runner.

Supports four same-model evaluation modes (`--a4-mode`) sharing the exact same
policy model, system prompt, decoding config, and compact multi-turn history:
- `baseline_a0`: `FogRepoEnv(arm=A0_TURN_SNAPSHOT)`, no sensor, standard `format_observation_prompt`.
- `baseline_a2`: `FogRepoEnv(arm=A2_RAW_MICRO_TRACE)`, no sensor, standard `format_observation_prompt`.
- `latched_trace`: `FogRepoEnv(arm=A2_RAW_MICRO_TRACE)`, causal surprise sensor + rising-edge
  `[LATCHED_TRACE_EVENTS]` filter (raw trace stripped).
- `structured_latch`: `latched_trace` + observable `[WORKING_MEMORY_LEDGER]`.

STRICT ANTI-LEAKAGE & ZERO-ORACLE INVARIANT:
- Neither the positional prior, surprise gate, rising-edge latch, nor policy generator
  ever reads `is_causal`, `is_distractor`, `regime`, `archetype`, or hidden world state.
- Every evaluation episode is strictly verified out-of-sample (`eval_seed not in cal_seeds`).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import gc
import json
from pathlib import Path
import sys
import time
from typing import Any

# Ensure repo root is importable when invoked as ./scripts/run_a4_stage2a.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    EpisodeConfig,
    EpisodeRegime,
    EpisodeSummary,
    FogArchetype,
    ObservationArm,
)
from fog_gym.env import FogRepoEnv
from fog_gym.metrics.reward_and_gate import DEFAULT_REWARD_WEIGHTS, RewardWeights
from fog_gym.metrics.scorer import aggregate_episode_summaries
from fog_gym.runner.backends import AgentBackend
from fog_gym.runner.harness import (
    _aggregate_backend_stats,
    _read_contracts_sha256,
    build_balanced_schedule,
    pack_run_archive,
    run_episode,
)

from a4_memory.backend import (
    A4LatchAgentBackend,
    BaselinePolicyAgentBackend,
    HFPolicyGenerator,
    MockA4PolicyGenerator,
    PolicyGenerator,
    load_frozen_hf_sensor_model,
    load_shared_hf_model,
)
from a4_memory.latch import VALID_A4_MODES, WorkingMemoryLatch, validate_a4_mode
from a4_memory.sensor import (
    HFOnlineTraceScorer,
    MockOnlineTraceScorer,
    OnlineTraceScorer,
    PositionalPrior,
    PriorSeededLHopitalGate,
    UnsupervisedLOOPriorProvider,
    extract_task_block,
    infer_model_params_billions,
)
from a4_memory.spectral import SpectralLineGate
from a4_memory.synaptic_valve import SynapticValveGate

BASELINE_CONTROL_MODES: tuple[str, ...] = ("baseline_a0", "baseline_a2")
ALL_STAGE2A_MODES: tuple[str, ...] = (*BASELINE_CONTROL_MODES, *VALID_A4_MODES)
VALID_GATE_TYPES: tuple[str, ...] = ("lhopital", "spectral", "synaptic_valve")

# Phase 1 canonical 40-episode token reference ranges (for compression reporting)
PHASE1_A2_TOKENS_LOW: int = 644_672
PHASE1_A2_TOKENS_HIGH: int = 994_635
PHASE1_A0_TOKENS_LOW: int = 135_381
PHASE1_A0_TOKENS_HIGH: int = 193_901
PHASE1_REFERENCE_EPISODES: int = 40

_ARCH_SHORT_KEYS: tuple[tuple[str, FogArchetype], ...] = (
    ("config", FogArchetype.CONFIG_PRECEDENCE_INVERSION),
    ("lock", FogArchetype.LOCK_EXPIRATION_SILENT_FAIL),
    ("worker", FogArchetype.CONCURRENT_WORKER_MUTATION),
    ("diag", FogArchetype.MISLEADING_TRUNCATED_ERROR),
)


def parse_snr_levels(raw: str) -> tuple[float, ...]:
    parts = [chunk.strip() for chunk in raw.split(",") if chunk.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("--snr must specify at least one float in [0.0, 1.0)")
    values: list[float] = []
    for part in parts:
        try:
            val = float(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid SNR value: {part!r}") from exc
        if not (0.0 <= val < 1.0):
            raise argparse.ArgumentTypeError(f"SNR must be in [0.0, 1.0), got {val}")
        values.append(val)
    return tuple(values)


def parse_seed_range(raw: str) -> tuple[int, int]:
    """Parse inclusive `START:END` integer seed range (e.g. `2980:2999`)."""
    cleaned = raw.strip()
    if ":" not in cleaned:
        raise argparse.ArgumentTypeError(
            f"Expected inclusive START:END seed range (e.g. 2980:2999), got {raw!r}"
        )
    lo_s, hi_s = cleaned.split(":", 1)
    try:
        lo = int(lo_s.strip())
        hi = int(hi_s.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer seed range {raw!r}") from exc
    if hi < lo:
        raise argparse.ArgumentTypeError(f"Seed range END must be >= START, got {raw!r}")
    return lo, hi


def _calibrate_unsupervised_prior_with_stats(
    *,
    scorer: OnlineTraceScorer,
    seed_start: int,
    seed_end: int,
    eval_seeds: Sequence[int],
    snr_levels: Sequence[float] = (0.50, 0.80, 0.95),
    clear_ratio: float = 0.5,
    max_steps: int = 12,
) -> tuple[PositionalPrior, int]:
    """Run unlabeled `stage_release -> inspect_status` rollouts on disjoint seeds and fit prior."""
    num_cal = seed_end - seed_start + 1
    cal_seeds = list(range(seed_start, seed_end + 1))
    overlap = sorted(set(cal_seeds).intersection(int(s) for s in eval_seeds))
    if overlap:
        raise ValueError(
            f"Calibration seed range {seed_start}:{seed_end} overlaps eval seeds {overlap}"
        )

    cal_configs = build_balanced_schedule(
        num_episodes=num_cal,
        clear_ratio=clear_ratio,
        snr_levels=snr_levels,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=seed_start,
        max_steps=max_steps,
    )

    streams: list[tuple[int, list[tuple[float, bool]]]] = []
    cal_prefill_tokens = 0
    with FogRepoEnv() as env:
        for cfg in cal_configs:
            scorer.reset_episode()
            obs = env.reset(config=cfg)
            task_block = extract_task_block(obs)
            for cmd in (ActionCommand.STAGE_RELEASE, ActionCommand.INSPECT_STATUS):
                if obs.done:
                    break
                obs, _rew, _done, _info = env.step(
                    AgentAction(command=cmd, horizon=ActionHorizon.MACRO_COMMIT),
                    policy_name="stage2a_unsupervised_calibration",
                )
            batch = scorer.score_new_lines(
                task_block=task_block,
                cumulative_lines=obs.raw_micro_trace,
                start_line_index=0,
                step_index=obs.step_index,
            )
            cal_prefill_tokens += int(batch.effective_prefill_tokens)
            streams.append(
                (cfg.seed, [(sl.mean_nll, sl.truncated) for sl in batch.scored_lines])
            )
    scorer.reset_episode()

    prior = PositionalPrior.fit_unsupervised(
        streams,
        model=scorer.model_name,
        protocol=f"disjoint_unsupervised_{seed_start}_{seed_end}",
        eval_seeds_for_disjoint_check=eval_seeds,
    )
    prior.assert_disjoint_from(eval_seeds)
    return prior, cal_prefill_tokens


def calibrate_unsupervised_prior_on_disjoint_seeds(
    *,
    scorer: OnlineTraceScorer,
    seed_start: int,
    seed_end: int,
    eval_seeds: Sequence[int],
    snr_levels: Sequence[float] = (0.50, 0.80, 0.95),
    clear_ratio: float = 0.5,
    max_steps: int = 12,
) -> PositionalPrior:
    """Run unlabeled `stage_release -> inspect_status` rollouts on disjoint seeds and fit prior.

    Never reads `regime`, `archetype`, `is_causal`, or `is_distractor` when fitting.
    Asserts strict disjointness between `[seed_start..seed_end]` and `eval_seeds`.
    """
    prior, _cal_tokens = _calibrate_unsupervised_prior_with_stats(
        scorer=scorer,
        seed_start=seed_start,
        seed_end=seed_end,
        eval_seeds=eval_seeds,
        snr_levels=snr_levels,
        clear_ratio=clear_ratio,
        max_steps=max_steps,
    )
    return prior


def compute_sft_decision_gate(
    per_archetype_pass_rates: dict[str, float],
    *,
    min_arch_pass_rate: float = 0.20,
) -> dict[str, Any]:
    """Compute explicit Stage 2A SFT-vs-Pure-RL decision gate.

    Rule:
    - `SKIP_SFT_GO_PURE_GRPO` iff every canonical Fog archetype pass rate is `>= 20%`
      (`min_arch_pass_rate`).
    - `RUN_ORACLE_SFT_WARMSTART` otherwise.
    """
    arch_rates: dict[str, float] = {}
    short_rates: dict[str, float] = {}
    failing: list[str] = []

    for short_key, arch_enum in _ARCH_SHORT_KEYS:
        rate = float(per_archetype_pass_rates.get(arch_enum.value, 0.0))
        arch_rates[arch_enum.value] = rate
        short_rates[short_key] = rate
        if rate < min_arch_pass_rate:
            failing.append(arch_enum.value)

    observed_min = min(arch_rates.values()) if arch_rates else 0.0
    decision = (
        "SKIP_SFT_GO_PURE_GRPO"
        if not failing
        else "RUN_ORACLE_SFT_WARMSTART"
    )
    return {
        "decision": decision,
        "min_archetype_pass_rate_threshold": float(min_arch_pass_rate),
        "observed_min_archetype_pass_rate": float(observed_min),
        "archetype_fog_pass_rates": arch_rates,
        "archetype_short_pass_rates": short_rates,
        "failing_archetypes": failing,
    }


def _aggregate_stage2a_telemetry(
    trajectories: Sequence[dict[str, Any]],
    *,
    num_episodes: int,
    sensor_enabled: bool,
    sensor_params_b: float = 4.0,
) -> dict[str, Any]:
    """Roll up dual token accounting, 4B-equiv tokens, component timing, trace retention, and compression."""
    total_lines_seen = 0
    total_latched_events = 0
    clear_lines_seen = 0
    clear_latched_events = 0
    foggy_lines_seen = 0
    foggy_latched_events = 0
    truncated_steps = 0
    truncated_lines = 0
    max_sensor_episode_tokens = 0
    kv_cache_hits = 0
    episodes_with_any_latch_clear = 0
    episodes_with_any_latch_foggy = 0
    num_clear = 0
    num_foggy = 0

    policy_prompt_tokens = 0
    policy_completion_tokens = 0
    policy_total_tokens = 0
    sensor_prefill_tokens = 0
    clear_policy_tokens = 0
    foggy_policy_tokens = 0
    clear_sensor_tokens = 0
    foggy_sensor_tokens = 0

    total_sensor_wall_seconds = 0.0
    total_policy_wall_seconds = 0.0

    for traj in trajectories:
        summary = traj.get("episode_summary") or {}
        cfg = summary.get("config") or {}
        regime = cfg.get("regime")
        is_clear = regime == EpisodeRegime.CLEAR.value
        if is_clear:
            num_clear += 1
        else:
            num_foggy += 1

        ep_lines_seen = 0
        ep_latched = 0
        ep_policy_tok = 0
        ep_sensor_tok = 0

        for step in traj.get("steps", ()):
            if not isinstance(step, dict):
                continue
            meta = step.get("backend_meta")
            if not isinstance(meta, dict):
                continue

            usage = meta.get("usage")
            if isinstance(usage, dict):
                p_tok = max(0, int(usage.get("prompt_tokens") or 0))
                c_tok = max(0, int(usage.get("completion_tokens") or 0))
                t_tok = max(0, int(usage.get("total_tokens") or (p_tok + c_tok)))
                policy_prompt_tokens += p_tok
                policy_completion_tokens += c_tok
                policy_total_tokens += t_tok
                ep_policy_tok += t_tok

            timing_meta = meta.get("timing")
            if isinstance(timing_meta, dict):
                total_sensor_wall_seconds += max(0.0, float(timing_meta.get("sensor_wall_seconds") or 0.0))
                total_policy_wall_seconds += max(0.0, float(timing_meta.get("policy_wall_seconds") or 0.0))

            sensor_meta = meta.get("sensor")
            if isinstance(sensor_meta, dict):
                if not isinstance(timing_meta, dict):
                    total_sensor_wall_seconds += max(0.0, float(sensor_meta.get("wall_seconds") or 0.0))
                if sensor_meta.get("step_truncated"):
                    truncated_steps += 1
                truncated_lines += int(sensor_meta.get("truncated_lines", 0) or 0)
                step_ep_tokens = max(0, int(sensor_meta.get("episode_tokens", 0) or 0))
                step_prefill = max(
                    0,
                    int(
                        sensor_meta.get(
                            "prefill_tokens",
                            step_ep_tokens,
                        )
                        or 0
                    ),
                )
                sensor_prefill_tokens += step_prefill
                ep_sensor_tok += step_prefill
                max_sensor_episode_tokens = max(
                    max_sensor_episode_tokens,
                    step_ep_tokens,
                    step_prefill,
                )
                if sensor_meta.get("kv_cache_hit"):
                    kv_cache_hits += 1

            latch_meta = meta.get("latch")
            if isinstance(latch_meta, dict):
                ep_lines_seen = max(ep_lines_seen, int(latch_meta.get("total_lines_seen", 0) or 0))
                ep_latched = max(ep_latched, int(latch_meta.get("latched_count", 0) or 0))

        total_lines_seen += ep_lines_seen
        total_latched_events += ep_latched
        if is_clear:
            clear_lines_seen += ep_lines_seen
            clear_latched_events += ep_latched
            clear_policy_tokens += ep_policy_tok
            clear_sensor_tokens += ep_sensor_tok
            if ep_latched > 0:
                episodes_with_any_latch_clear += 1
        else:
            foggy_lines_seen += ep_lines_seen
            foggy_latched_events += ep_latched
            foggy_policy_tokens += ep_policy_tok
            foggy_sensor_tokens += ep_sensor_tok
            if ep_latched > 0:
                episodes_with_any_latch_foggy += 1

    combined_forward_tokens = policy_total_tokens + sensor_prefill_tokens
    ear_scale = (float(sensor_params_b) / 4.0) if sensor_enabled else 0.0
    four_b_equiv_tokens = float(policy_total_tokens) + float(sensor_prefill_tokens) * ear_scale
    mean_sensor_wall_seconds = (total_sensor_wall_seconds / num_episodes) if num_episodes > 0 else 0.0
    mean_policy_wall_seconds = (total_policy_wall_seconds / num_episodes) if num_episodes > 0 else 0.0

    scale = (num_episodes / PHASE1_REFERENCE_EPISODES) if num_episodes > 0 else 1.0
    ref_a2_low = PHASE1_A2_TOKENS_LOW * scale
    ref_a2_high = PHASE1_A2_TOKENS_HIGH * scale
    ref_a0_low = PHASE1_A0_TOKENS_LOW * scale
    ref_a0_high = PHASE1_A0_TOKENS_HIGH * scale

    vs_a2_low_ratio = (policy_total_tokens / ref_a2_low) if ref_a2_low > 0 else 0.0
    vs_a2_high_ratio = (policy_total_tokens / ref_a2_high) if ref_a2_high > 0 else 0.0
    vs_a0_low_ratio = (policy_total_tokens / ref_a0_low) if ref_a0_low > 0 else 0.0
    vs_a0_high_ratio = (policy_total_tokens / ref_a0_high) if ref_a0_high > 0 else 0.0

    combined_vs_a2_low_ratio = (combined_forward_tokens / ref_a2_low) if ref_a2_low > 0 else 0.0
    combined_vs_a2_high_ratio = (combined_forward_tokens / ref_a2_high) if ref_a2_high > 0 else 0.0

    token_accounting: dict[str, Any] = {
        "policy_prompt_tokens": int(policy_prompt_tokens),
        "policy_completion_tokens": int(policy_completion_tokens),
        "policy_total_tokens": int(policy_total_tokens),
        "sensor_prefill_tokens": int(sensor_prefill_tokens),
        "combined_forward_tokens": int(combined_forward_tokens),
        "sensor_params_b": float(sensor_params_b) if sensor_enabled else 0.0,
        "four_b_equiv_tokens": round(four_b_equiv_tokens, 1),
        "mean_four_b_equiv_tokens": (
            round(four_b_equiv_tokens / num_episodes, 1) if num_episodes > 0 else 0.0
        ),
        "mean_policy_total_tokens": (
            policy_total_tokens / num_episodes if num_episodes > 0 else 0.0
        ),
        "mean_sensor_prefill_tokens": (
            sensor_prefill_tokens / num_episodes if num_episodes > 0 else 0.0
        ),
        "mean_combined_forward_tokens": (
            combined_forward_tokens / num_episodes if num_episodes > 0 else 0.0
        ),
        "by_regime": {
            "clear": {
                "policy_total_tokens": int(clear_policy_tokens),
                "sensor_prefill_tokens": int(clear_sensor_tokens),
                "combined_forward_tokens": int(clear_policy_tokens + clear_sensor_tokens),
                "four_b_equiv_tokens": round(
                    float(clear_policy_tokens) + float(clear_sensor_tokens) * ear_scale, 1
                ),
            },
            "foggy": {
                "policy_total_tokens": int(foggy_policy_tokens),
                "sensor_prefill_tokens": int(foggy_sensor_tokens),
                "combined_forward_tokens": int(foggy_policy_tokens + foggy_sensor_tokens),
                "four_b_equiv_tokens": round(
                    float(foggy_policy_tokens) + float(foggy_sensor_tokens) * ear_scale, 1
                ),
            },
        },
    }

    return {
        "token_accounting": token_accounting,
        "component_timing": {
            "total_sensor_wall_seconds": float(total_sensor_wall_seconds),
            "total_policy_wall_seconds": float(total_policy_wall_seconds),
            "mean_sensor_wall_seconds": float(mean_sensor_wall_seconds),
            "mean_policy_wall_seconds": float(mean_policy_wall_seconds),
        },
        "trace_filtering": {
            "sensor_enabled": bool(sensor_enabled),
            "total_lines_seen": total_lines_seen,
            "total_latched_events": total_latched_events,
            "trace_line_retention_rate": (
                total_latched_events / total_lines_seen if total_lines_seen > 0 else 0.0
            ),
            "clear_retention_rate": (
                clear_latched_events / clear_lines_seen if clear_lines_seen > 0 else 0.0
            ),
            "foggy_retention_rate": (
                foggy_latched_events / foggy_lines_seen if foggy_lines_seen > 0 else 0.0
            ),
            "clear_latch_episode_rate": (
                episodes_with_any_latch_clear / num_clear if num_clear > 0 else 0.0
            ),
            "foggy_latch_episode_rate": (
                episodes_with_any_latch_foggy / num_foggy if num_foggy > 0 else 0.0
            ),
            "truncated_steps": truncated_steps,
            "truncated_lines": truncated_lines,
            "max_sensor_episode_tokens": max_sensor_episode_tokens,
            "kv_cache_hits": int(kv_cache_hits),
        },
        "token_compression": {
            "total_tokens": int(policy_total_tokens),
            "policy_prompt_tokens": int(policy_prompt_tokens),
            "policy_completion_tokens": int(policy_completion_tokens),
            "policy_total_tokens": int(policy_total_tokens),
            "sensor_prefill_tokens": int(sensor_prefill_tokens),
            "combined_forward_tokens": int(combined_forward_tokens),
            "four_b_equiv_tokens": round(four_b_equiv_tokens, 1),
            "mean_tokens_per_episode": (
                policy_total_tokens / num_episodes if num_episodes > 0 else 0.0
            ),
            "phase1_reference_episodes": PHASE1_REFERENCE_EPISODES,
            "reference_a2_tokens_40ep": [PHASE1_A2_TOKENS_LOW, PHASE1_A2_TOKENS_HIGH],
            "reference_a0_tokens_40ep": [PHASE1_A0_TOKENS_LOW, PHASE1_A0_TOKENS_HIGH],
            "vs_a2_low_ratio": vs_a2_low_ratio,
            "vs_a2_high_ratio": vs_a2_high_ratio,
            "vs_a2_low_reduction_pct": (1.0 - vs_a2_low_ratio) * 100.0,
            "vs_a2_high_reduction_pct": (1.0 - vs_a2_high_ratio) * 100.0,
            "vs_a0_low_ratio": vs_a0_low_ratio,
            "vs_a0_high_ratio": vs_a0_high_ratio,
            "combined_vs_a2_low_ratio": combined_vs_a2_low_ratio,
            "combined_vs_a2_high_ratio": combined_vs_a2_high_ratio,
            "combined_vs_a2_low_reduction_pct": (1.0 - combined_vs_a2_low_ratio) * 100.0,
            "combined_vs_a2_high_reduction_pct": (1.0 - combined_vs_a2_high_ratio) * 100.0,
        },
    }


def run_stage2a_benchmark(
    *,
    a4_mode: str = "structured_latch",
    policy_backend: str = "mock",
    model_id: str = "Qwen/Qwen3-4B",
    sensor_model_id: str | None = None,
    adapter_path: Path | str | None = None,
    gate_type: str = "lhopital",
    spectral_gate_json: Path | str | None = None,
    synaptic_valve_json: Path | str | None = None,
    use_incremental_kv: bool = True,
    episodes: int = 40,
    clear_ratio: float = 0.5,
    snr_levels: Sequence[float] = (0.50, 0.80, 0.95),
    seed_start: int = 3000,
    max_steps: int = 12,
    threshold: float | None = None,
    eps: float = 0.50,
    ema_alpha: float = 0.20,
    max_seq_len: int = 8192,
    temperature: float = 0.0,
    max_new_tokens: int = 384,
    max_history_turns: int = 12,
    prior_from_jsonl: Path | str | None = None,
    prior_json: Path | str | None = None,
    calibrate_disjoint_seeds: tuple[int, int] | None = None,
    output_dir: Path | str | None = None,
    pack_archive: bool = False,
    sft_min_arch_pass_rate: float = 0.20,
    reward_weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
    shared_hf_model: Any | None = None,
    shared_hf_tokenizer: Any | None = None,
    shared_sensor_model: Any | None = None,
    shared_sensor_tokenizer: Any | None = None,
    custom_scorer: OnlineTraceScorer | None = None,
    custom_generator: PolicyGenerator | None = None,
) -> dict[str, Any]:
    """Execute Stage 2A/2B-1/2B-2 A4 latch (shared or asymmetric ear) or control benchmark."""
    if a4_mode not in ALL_STAGE2A_MODES:
        raise ValueError(
            f"Unsupported a4_mode {a4_mode!r}; expected one of {ALL_STAGE2A_MODES}"
        )
    if policy_backend not in ("hf", "mock"):
        raise ValueError(f"Unsupported policy_backend {policy_backend!r}; expected 'hf' or 'mock'")
    if gate_type not in VALID_GATE_TYPES:
        raise ValueError(f"Unsupported gate_type {gate_type!r}; expected one of {VALID_GATE_TYPES}")
    if pack_archive and output_dir is None:
        raise ValueError("pack_archive=True requires output_dir")

    is_baseline = a4_mode in BASELINE_CONTROL_MODES
    provided_prior_sources = sum(
        1
        for src in (prior_from_jsonl, prior_json, calibrate_disjoint_seeds)
        if src is not None
    )
    if is_baseline:
        if provided_prior_sources > 0:
            raise ValueError(
                f"Prior calibration options are not used for control mode {a4_mode!r}"
            )
        if (
            gate_type != "lhopital"
            or spectral_gate_json is not None
            or synaptic_valve_json is not None
        ):
            raise ValueError(
                f"Gate JSON options are not used for control mode {a4_mode!r}"
            )
    else:
        validate_a4_mode(a4_mode)
        if provided_prior_sources > 1:
            raise ValueError(
                "Specify at most one of prior_from_jsonl, prior_json, or calibrate_disjoint_seeds"
            )
        if gate_type == "spectral":
            if spectral_gate_json is None:
                raise ValueError("--gate-type spectral requires --spectral-gate-json <path>")
            if synaptic_valve_json is not None:
                raise ValueError("--synaptic-valve-json cannot be combined with --gate-type spectral")
        elif gate_type == "synaptic_valve":
            if synaptic_valve_json is None:
                raise ValueError("--gate-type synaptic_valve requires --synaptic-valve-json <path>")
            if spectral_gate_json is not None:
                raise ValueError("--spectral-gate-json cannot be combined with --gate-type synaptic_valve")
        else:
            if spectral_gate_json is not None:
                raise ValueError("--spectral-gate-json requires --gate-type spectral")
            if synaptic_valve_json is not None:
                raise ValueError("--synaptic-valve-json requires --gate-type synaptic_valve")
            if provided_prior_sources == 0:
                calibrate_disjoint_seeds = (2980, 2999)

    env_arm = (
        ObservationArm.A0_TURN_SNAPSHOT
        if a4_mode == "baseline_a0"
        else ObservationArm.A2_RAW_MICRO_TRACE
    )
    arm_label = (
        "A0_baseline_a0"
        if a4_mode == "baseline_a0"
        else ("A2_baseline_a2" if a4_mode == "baseline_a2" else f"A4_{a4_mode}")
    )

    configs: list[EpisodeConfig] = build_balanced_schedule(
        num_episodes=episodes,
        clear_ratio=clear_ratio,
        snr_levels=snr_levels,
        arm=env_arm,
        seed_start=seed_start,
        max_steps=max_steps,
    )
    eval_seeds = [cfg.seed for cfg in configs]

    cleaned_sensor_id = (
        sensor_model_id.strip()
        if isinstance(sensor_model_id, str) and sensor_model_id.strip()
        else None
    )

    # Build generator (and shared or decoupled frozen ear scorer when running an A4 latch mode)
    scorer: OnlineTraceScorer | None = None
    generator: PolicyGenerator
    owned_sensor_model: Any | None = None
    owned_sensor_tok: Any | None = None
    resolved_sensor_model_id: str | None = None

    if policy_backend == "hf":  # pragma: no cover
        if shared_hf_model is None or shared_hf_tokenizer is None:
            loaded_model, loaded_tok = load_shared_hf_model(
                model_id,
                adapter_path=adapter_path,
            )
            hf_model = shared_hf_model if shared_hf_model is not None else loaded_model
            hf_tok = shared_hf_tokenizer if shared_hf_tokenizer is not None else loaded_tok
        else:
            hf_model = shared_hf_model
            hf_tok = shared_hf_tokenizer

        if not is_baseline:
            if custom_scorer is not None:
                scorer = custom_scorer
                resolved_sensor_model_id = cleaned_sensor_id or custom_scorer.model_name
            else:
                target_sensor_id = cleaned_sensor_id or model_id
                decoupled_sensor = (target_sensor_id != model_id) or (shared_sensor_model is not None)
                if decoupled_sensor:
                    if shared_sensor_model is not None and shared_sensor_tokenizer is not None:
                        s_model = shared_sensor_model
                        s_tok = shared_sensor_tokenizer
                    else:
                        s_model, s_tok = load_frozen_hf_sensor_model(target_sensor_id)
                        owned_sensor_model = s_model
                        owned_sensor_tok = s_tok
                    scorer = HFOnlineTraceScorer(
                        model_id=target_sensor_id,
                        model=s_model,
                        tokenizer=s_tok,
                        max_seq_len=max_seq_len,
                        use_incremental_kv=use_incremental_kv,
                    )
                else:
                    scorer = HFOnlineTraceScorer(
                        model_id=model_id,
                        model=hf_model,
                        tokenizer=hf_tok,
                        max_seq_len=max_seq_len,
                        use_incremental_kv=use_incremental_kv,
                    )
                resolved_sensor_model_id = target_sensor_id
        generator = (
            custom_generator
            if custom_generator is not None
            else HFPolicyGenerator(
                model_id=model_id,
                model=hf_model,
                tokenizer=hf_tok,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                enable_thinking=False,
            )
        )
        resolved_model = model_id
    else:
        if not is_baseline:
            if custom_scorer is not None:
                scorer = custom_scorer
                resolved_sensor_model_id = cleaned_sensor_id or custom_scorer.model_name
            else:
                mock_sensor_name = cleaned_sensor_id or "mock-online-cpu"
                scorer = MockOnlineTraceScorer(
                    max_seq_len=max_seq_len,
                    use_incremental_kv=use_incremental_kv,
                    model_name=mock_sensor_name,
                )
                resolved_sensor_model_id = cleaned_sensor_id or scorer.model_name
        generator = (
            custom_generator
            if custom_generator is not None
            else MockA4PolicyGenerator(model_name=f"mock-{a4_mode}")
        )
        resolved_model = generator.model_name

    sensor_params_b = (
        infer_model_params_billions(resolved_sensor_model_id, default=4.0)
        if not is_baseline
        else 0.0
    )

    loo_provider: UnsupervisedLOOPriorProvider | None = None
    fixed_prior: PositionalPrior | None = None
    loaded_spectral_gate: SpectralLineGate | None = None
    loaded_synaptic_valve_gate: SynapticValveGate | None = None
    prior_meta: dict[str, Any]
    backend: AgentBackend
    gate_config: dict[str, Any]

    if is_baseline:
        prior_meta = {
            "mode": "none_control_baseline",
            "calibration_elapsed_seconds": 0.0,
            "calibration_sensor_prefill_tokens": 0,
        }
        gate_config = {
            "enabled": False,
            "gate_type": "none",
            "use_incremental_kv": False,
            "eps": None,
            "ema_alpha": None,
            "threshold": None,
            "max_seq_len": int(max_seq_len),
            "spectral_gate_json": None,
            "synaptic_valve_json": None,
        }
        backend = BaselinePolicyAgentBackend(
            generator=generator,
            arm=env_arm,
            mode=a4_mode,
            max_history_turns=max_history_turns,
            name=f"{a4_mode}:{resolved_model}",
        )
    else:
        assert scorer is not None
        t_cal_start = time.perf_counter()
        cal_prefill_tokens = 0
        initial_prior: PositionalPrior | None = None

        if prior_from_jsonl is not None:
            loo_provider = UnsupervisedLOOPriorProvider(prior_from_jsonl)
            initial_prior = (
                loo_provider.prior_for_eval_seed(eval_seeds[0])
                if eval_seeds
                else PositionalPrior.from_scored_jsonl(prior_from_jsonl)
            )
            prior_meta = {
                "mode": "unsupervised_loo_jsonl",
                "source_path": str(prior_from_jsonl),
                "available_seeds_count": len(loo_provider.available_seeds),
            }
        elif prior_json is not None:
            fixed_prior = PositionalPrior.load_json(prior_json)
            fixed_prior.assert_disjoint_from(eval_seeds)
            initial_prior = fixed_prior
            prior_meta = {
                "mode": "prior_json",
                "source_path": str(prior_json),
                "calibration_seeds_count": len(fixed_prior.calibration_seeds),
                "calibration_seeds_min": min(fixed_prior.calibration_seeds) if fixed_prior.calibration_seeds else None,
                "calibration_seeds_max": max(fixed_prior.calibration_seeds) if fixed_prior.calibration_seeds else None,
                "protocol": fixed_prior.protocol,
            }
        elif calibrate_disjoint_seeds is not None:
            cal_lo, cal_hi = calibrate_disjoint_seeds
            fixed_prior, cal_prefill_tokens = _calibrate_unsupervised_prior_with_stats(
                scorer=scorer,
                seed_start=cal_lo,
                seed_end=cal_hi,
                eval_seeds=eval_seeds,
                snr_levels=snr_levels,
                clear_ratio=clear_ratio,
                max_steps=max_steps,
            )
            initial_prior = fixed_prior
            prior_meta = {
                "mode": "disjoint_unsupervised_calibration",
                "seed_range": f"{cal_lo}:{cal_hi}",
                "calibration_seeds_count": len(fixed_prior.calibration_seeds),
                "protocol": fixed_prior.protocol,
            }
        elif gate_type == "synaptic_valve":
            prior_meta = {
                "mode": "embedded_synaptic_valve_prior",
                "source_path": str(synaptic_valve_json),
            }
        else:
            # gate_type == "spectral" using the disjoint prior bundled in spectral_gate.json
            prior_meta = {
                "mode": "embedded_spectral_gate_prior",
                "source_path": str(spectral_gate_json),
            }

        prior_meta["calibration_elapsed_seconds"] = max(0.0, time.perf_counter() - t_cal_start)
        prior_meta["calibration_sensor_prefill_tokens"] = int(cal_prefill_tokens)

        gate: PriorSeededLHopitalGate | SpectralLineGate | SynapticValveGate
        if gate_type == "spectral":
            assert spectral_gate_json is not None
            loaded_spectral_gate = SpectralLineGate.load_json(
                spectral_gate_json,
                prior=initial_prior,
            )
            if threshold is not None:
                gate_dict = loaded_spectral_gate.to_dict()
                gate_dict["threshold"] = float(threshold)
                loaded_spectral_gate = SpectralLineGate.from_dict(
                    gate_dict,
                    prior=loaded_spectral_gate.prior,
                )
            loaded_spectral_gate.assert_disjoint_from(eval_seeds)
            if fixed_prior is None and loo_provider is None:
                fixed_prior = loaded_spectral_gate.prior
                prior_meta["calibration_seeds_count"] = len(fixed_prior.calibration_seeds)
                prior_meta["calibration_seeds_min"] = (
                    min(fixed_prior.calibration_seeds) if fixed_prior.calibration_seeds else None
                )
                prior_meta["calibration_seeds_max"] = (
                    max(fixed_prior.calibration_seeds) if fixed_prior.calibration_seeds else None
                )
                prior_meta["protocol"] = fixed_prior.protocol

            gate = loaded_spectral_gate
            gate_config = {
                "enabled": True,
                "gate_type": "spectral",
                "use_incremental_kv": bool(use_incremental_kv),
                "eps": float(loaded_spectral_gate.eps),
                "ema_alpha": float(loaded_spectral_gate.ema_alpha),
                "threshold": float(loaded_spectral_gate.threshold),
                "max_seq_len": int(max_seq_len),
                "spectral_gate_json": str(spectral_gate_json),
                "synaptic_valve_json": None,
                "spectral_feature_names": list(loaded_spectral_gate.feature_names),
                "spectral_training_seeds_count": len(loaded_spectral_gate.training_seeds),
            }
        elif gate_type == "synaptic_valve":
            assert synaptic_valve_json is not None
            loaded_synaptic_valve_gate = SynapticValveGate.load_json(
                synaptic_valve_json,
                prior=initial_prior,
            )
            if threshold is not None:
                valve_dict = loaded_synaptic_valve_gate.to_dict()
                valve_dict["threshold"] = float(threshold)
                loaded_synaptic_valve_gate = SynapticValveGate.from_dict(
                    valve_dict,
                    prior=loaded_synaptic_valve_gate.prior,
                )
            loaded_synaptic_valve_gate.assert_disjoint_from(eval_seeds)
            if fixed_prior is None and loo_provider is None:
                fixed_prior = loaded_synaptic_valve_gate.prior
                prior_meta["calibration_seeds_count"] = len(fixed_prior.calibration_seeds)
                prior_meta["calibration_seeds_min"] = (
                    min(fixed_prior.calibration_seeds) if fixed_prior.calibration_seeds else None
                )
                prior_meta["calibration_seeds_max"] = (
                    max(fixed_prior.calibration_seeds) if fixed_prior.calibration_seeds else None
                )
                prior_meta["protocol"] = fixed_prior.protocol

            gate = loaded_synaptic_valve_gate
            gate_config = {
                "enabled": True,
                "gate_type": "synaptic_valve",
                "use_incremental_kv": bool(use_incremental_kv),
                "eps": float(loaded_synaptic_valve_gate.eps),
                "ema_alpha": float(loaded_synaptic_valve_gate.ema_alpha),
                "threshold": float(loaded_synaptic_valve_gate.threshold),
                "window": int(loaded_synaptic_valve_gate.window),
                "max_seq_len": int(max_seq_len),
                "spectral_gate_json": None,
                "synaptic_valve_json": str(synaptic_valve_json),
                "valve_feature_names": list(loaded_synaptic_valve_gate.feature_names),
                "valve_num_parameters": int(loaded_synaptic_valve_gate.valve.num_parameters),
                "valve_training_seeds_count": len(loaded_synaptic_valve_gate.training_seeds),
            }
        else:
            assert initial_prior is not None
            resolved_threshold = 1.65 if threshold is None else float(threshold)
            gate = PriorSeededLHopitalGate(
                prior=initial_prior,
                eps=eps,
                ema_alpha=ema_alpha,
                threshold=resolved_threshold,
            )
            gate_config = {
                "enabled": True,
                "gate_type": "lhopital",
                "use_incremental_kv": bool(use_incremental_kv),
                "eps": float(eps),
                "ema_alpha": float(ema_alpha),
                "threshold": float(resolved_threshold),
                "max_seq_len": int(max_seq_len),
                "spectral_gate_json": None,
                "synaptic_valve_json": None,
            }

        latch = WorkingMemoryLatch()
        backend = A4LatchAgentBackend(
            scorer=scorer,
            gate=gate,
            generator=generator,
            mode=a4_mode,
            latch=latch,
            max_history_turns=max_history_turns,
            name=f"a4_{a4_mode}:{resolved_model}",
        )

    trajectories: list[dict[str, Any]] = []
    summaries: list[EpisodeSummary] = []
    episode_wall_seconds: list[float] = []

    cuda_torch: Any | None = None
    cuda_device_name: str | None = None
    if policy_backend == "hf":
        try:
            import torch as _torch

            if _torch.cuda.is_available():
                cuda_torch = _torch
                cuda_device_name = str(_torch.cuda.get_device_name(0))
                _torch.cuda.synchronize()
                _torch.cuda.reset_peak_memory_stats()
        except Exception:
            cuda_torch = None

    t_eval_start = time.perf_counter()
    with FogRepoEnv(reward_weights=reward_weights) as env:
        for cfg in configs:
            if isinstance(backend, A4LatchAgentBackend):
                if loaded_spectral_gate is not None:
                    loaded_spectral_gate.assert_disjoint_from((cfg.seed,))
                if loaded_synaptic_valve_gate is not None:
                    loaded_synaptic_valve_gate.assert_disjoint_from((cfg.seed,))
                if loo_provider is not None:
                    ep_prior = loo_provider.prior_for_eval_seed(cfg.seed)
                    ep_prior.assert_disjoint_from((cfg.seed,))
                    backend.set_positional_prior(ep_prior)
                elif fixed_prior is not None:
                    fixed_prior.assert_disjoint_from((cfg.seed,))
                    backend.set_positional_prior(fixed_prior)

            t_ep = time.perf_counter()
            traj = run_episode(env, backend, cfg)
            if cuda_torch is not None:
                cuda_torch.cuda.synchronize()
            ep_wall = max(0.0, time.perf_counter() - t_ep)
            episode_wall_seconds.append(ep_wall)
            trajectories.append(traj)
            summaries.append(EpisodeSummary.from_dict(traj["episode_summary"]))

    if cuda_torch is not None:
        cuda_torch.cuda.synchronize()
        peak_cuda_memory_mb = round(float(cuda_torch.cuda.max_memory_allocated()) / (1024.0**2), 2)
        peak_cuda_reserved_mb = round(float(cuda_torch.cuda.max_memory_reserved()) / (1024.0**2), 2)
    else:
        peak_cuda_memory_mb = 0.0
        peak_cuda_reserved_mb = 0.0

    # Release decoupled frozen sensory ear cleanly if loaded locally inside this call
    if owned_sensor_model is not None or owned_sensor_tok is not None:
        if scorer is not None:
            scorer.reset_episode()
        del owned_sensor_model, owned_sensor_tok
        gc.collect()
        if cuda_torch is not None:
            cuda_torch.cuda.empty_cache()

    elapsed_seconds = max(0.0, time.perf_counter() - t_eval_start)
    total_eval_wall_seconds = elapsed_seconds
    episodes_per_second = (len(configs) / elapsed_seconds) if elapsed_seconds > 0.0 else 0.0
    mean_episode_wall_seconds = (
        sum(episode_wall_seconds) / len(episode_wall_seconds) if episode_wall_seconds else 0.0
    )
    sorted_walls = sorted(episode_wall_seconds)
    mid = len(sorted_walls) // 2
    median_episode_wall_seconds = (
        0.0
        if not sorted_walls
        else (
            sorted_walls[mid]
            if len(sorted_walls) % 2 == 1
            else 0.5 * (sorted_walls[mid - 1] + sorted_walls[mid])
        )
    )
    min_episode_wall_seconds = sorted_walls[0] if sorted_walls else 0.0
    max_episode_wall_seconds = sorted_walls[-1] if sorted_walls else 0.0

    aggregated = aggregate_episode_summaries(summaries)
    backend_stats = _aggregate_backend_stats(trajectories)
    stage2a_telemetry = _aggregate_stage2a_telemetry(
        trajectories,
        num_episodes=len(configs),
        sensor_enabled=not is_baseline,
        sensor_params_b=sensor_params_b,
    )
    comp_timing = stage2a_telemetry["component_timing"]
    mean_sensor_wall_seconds = float(comp_timing["mean_sensor_wall_seconds"])
    mean_policy_wall_seconds = float(comp_timing["mean_policy_wall_seconds"])
    total_sensor_wall_seconds = float(comp_timing["total_sensor_wall_seconds"])
    total_policy_wall_seconds = float(comp_timing["total_policy_wall_seconds"])
    four_b_equiv_tokens = float(stage2a_telemetry["token_accounting"]["four_b_equiv_tokens"])

    sft_gate = compute_sft_decision_gate(
        aggregated["per_archetype_pass_rates"],
        min_arch_pass_rate=sft_min_arch_pass_rate,
    )

    runtime_stats: dict[str, Any] = {
        "elapsed_seconds": elapsed_seconds,
        "total_eval_wall_seconds": total_eval_wall_seconds,
        "mean_episode_wall_seconds": mean_episode_wall_seconds,
        "median_episode_wall_seconds": median_episode_wall_seconds,
        "min_episode_wall_seconds": min_episode_wall_seconds,
        "max_episode_wall_seconds": max_episode_wall_seconds,
        "total_sensor_wall_seconds": total_sensor_wall_seconds,
        "total_policy_wall_seconds": total_policy_wall_seconds,
        "mean_sensor_wall_seconds": mean_sensor_wall_seconds,
        "mean_policy_wall_seconds": mean_policy_wall_seconds,
        "episodes_per_second": episodes_per_second,
        "peak_cuda_memory_mb": peak_cuda_memory_mb,
        "peak_cuda_reserved_mb": peak_cuda_reserved_mb,
        "cuda_device": cuda_device_name,
    }

    report: dict[str, Any] = {
        **aggregated,
        "backend_name": backend.name,
        "arm": arm_label,
        "env_arm": env_arm.value,
        "a4_mode": a4_mode,
        "policy_backend": policy_backend,
        "model": resolved_model,
        "sensor_model_id": resolved_sensor_model_id,
        "sensor_params_b": float(sensor_params_b),
        "four_b_equiv_tokens": four_b_equiv_tokens,
        "adapter_path": str(adapter_path) if adapter_path is not None else None,
        "elapsed_seconds": elapsed_seconds,
        "total_eval_wall_seconds": total_eval_wall_seconds,
        "mean_episode_wall_seconds": mean_episode_wall_seconds,
        "mean_sensor_wall_seconds": mean_sensor_wall_seconds,
        "mean_policy_wall_seconds": mean_policy_wall_seconds,
        "episodes_per_second": episodes_per_second,
        "peak_cuda_memory_mb": peak_cuda_memory_mb,
        "runtime": runtime_stats,
        "reward_weights": reward_weights.to_dict(),
        "gate_config": gate_config,
        "prior_source": prior_meta,
        "token_accounting": stage2a_telemetry["token_accounting"],
        "stage2a_metrics": {
            **stage2a_telemetry,
            "sft_decision_gate": sft_gate,
        },
        "sft_decision_gate": sft_gate,
    }
    if backend_stats is not None:
        report["backend_stats"] = backend_stats

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        files_written = ["manifest.json", "summary.json", "trajectories.jsonl"]

        if fixed_prior is not None:
            prior_file = fixed_prior.save_json(out_path / "positional_prior.json")
            report["positional_prior_path"] = str(prior_file)
            files_written.append("positional_prior.json")

        if loaded_spectral_gate is not None:
            sg_file = loaded_spectral_gate.save_json(out_path / "spectral_gate.json")
            report["spectral_gate_path"] = str(sg_file)
            files_written.append("spectral_gate.json")

        if loaded_synaptic_valve_gate is not None:
            sv_file = loaded_synaptic_valve_gate.save_json(out_path / "synaptic_valve.json")
            report["synaptic_valve_path"] = str(sv_file)
            files_written.append("synaptic_valve.json")

        trajectories_path = out_path / "trajectories.jsonl"
        with trajectories_path.open("w", encoding="utf-8") as fp:
            for traj in trajectories:
                fp.write(json.dumps(traj, sort_keys=True, separators=(",", ":")))
                fp.write("\n")

        contracts_sha256 = _read_contracts_sha256()
        report["output_dir"] = str(out_path)
        report["contracts_sha256"] = contracts_sha256

        summary_path = out_path / "summary.json"
        summary_path.write_text(
            json.dumps(report, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )

        manifest: dict[str, Any] = {
            "backend_name": backend.name,
            "arm": arm_label,
            "env_arm": env_arm.value,
            "a4_mode": a4_mode,
            "policy_backend": policy_backend,
            "model": resolved_model,
            "sensor_model_id": resolved_sensor_model_id,
            "sensor_params_b": float(sensor_params_b),
            "four_b_equiv_tokens": four_b_equiv_tokens,
            "adapter_path": str(adapter_path) if adapter_path is not None else None,
            "num_episodes": len(configs),
            "seed_start": int(seed_start),
            "clear_ratio": float(clear_ratio),
            "snr_levels": [float(s) for s in snr_levels],
            "gate_config": gate_config,
            "prior_source": prior_meta,
            "token_accounting": stage2a_telemetry["token_accounting"],
            "contracts_sha256": contracts_sha256,
            "elapsed_seconds": elapsed_seconds,
            "total_eval_wall_seconds": total_eval_wall_seconds,
            "mean_episode_wall_seconds": mean_episode_wall_seconds,
            "mean_sensor_wall_seconds": mean_sensor_wall_seconds,
            "mean_policy_wall_seconds": mean_policy_wall_seconds,
            "episodes_per_second": episodes_per_second,
            "peak_cuda_memory_mb": peak_cuda_memory_mb,
            "runtime": runtime_stats,
            "sft_decision_gate": sft_gate["decision"],
            "files": sorted(files_written),
            "reward_weights": reward_weights.to_dict(),
        }
        manifest_path = out_path / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )

        if pack_archive:
            archive_path = pack_run_archive(out_path)
            report["archive_path"] = str(archive_path)

    return report


def format_stage2a_summary(report: dict[str, Any]) -> str:
    """Format a compact Markdown summary table with transparent dual token accounting."""
    pr = report["pass_rates"]
    mr = report["mean_rewards"]
    ep_cm = report["episode_confusion"]
    s2a = report["stage2a_metrics"]
    ta = s2a["token_accounting"]
    tf = s2a["trace_filtering"]
    tc = s2a["token_compression"]
    gate = s2a["sft_decision_gate"]
    gcfg = report.get("gate_config", {})
    arch = gate["archetype_short_pass_rates"]
    arch_str = (
        f"{arch['config'] * 100:.0f}%/"
        f"{arch['lock'] * 100:.0f}%/"
        f"{arch['worker'] * 100:.0f}%/"
        f"{arch['diag'] * 100:.0f}%"
    )
    cm_str = f"TP={ep_cm['tp']} TN={ep_cm['tn']} FP={ep_cm['fp']} FN={ep_cm['fn']}"

    sensor_enabled = bool(tf.get("sensor_enabled", True))
    retention_line = (
        f"**{tf['trace_line_retention_rate'] * 100:.2f}%** (`{tf['total_latched_events']}/{tf['total_lines_seen']}` lines; Clear={tf['clear_retention_rate'] * 100:.2f}%, Fog={tf['foggy_retention_rate'] * 100:.2f}%)"
        if sensor_enabled
        else "N/A (sensor disabled — control baseline)"
    )
    trunc_line = (
        f"`gate={gcfg.get('gate_type', 'lhopital')}`, `kv_hits={tf.get('kv_cache_hits', 0)}`, "
        f"`truncated_steps={tf['truncated_steps']}`, `truncated_lines={tf['truncated_lines']}`, "
        f"`max_sensor_tok={tf['max_sensor_episode_tokens']}/{gcfg.get('max_seq_len', 8192)}`"
        if sensor_enabled
        else "N/A (sensor disabled)"
    )
    mean_wall = float(report.get("mean_episode_wall_seconds", 0.0) or 0.0)
    mean_sens_wall = float(report.get("mean_sensor_wall_seconds", 0.0) or 0.0)
    mean_pol_wall = float(report.get("mean_policy_wall_seconds", 0.0) or 0.0)
    tot_wall = float(report.get("total_eval_wall_seconds", report.get("elapsed_seconds", 0.0)) or 0.0)
    peak_vram = float(report.get("peak_cuda_memory_mb", 0.0) or 0.0)
    four_b_eq = float(report.get("four_b_equiv_tokens", ta.get("four_b_equiv_tokens", ta["combined_forward_tokens"])))
    sensor_tag = (
        f", `sensor={report['sensor_model_id']}`"
        if report.get("sensor_model_id") and report.get("sensor_model_id") != report.get("model")
        else ""
    )
    adapter_tag = f", `adapter={report['adapter_path']}`" if report.get("adapter_path") else ""

    lines: list[str] = [
        f"### Stage 2A Benchmark Report (`mode={report['a4_mode']}`, `env_arm={report['env_arm']}`, "
        f"`backend={report['policy_backend']}`, `model={report['model']}`{sensor_tag}{adapter_tag}, `n={report['num_episodes']}`)",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Pass Rate (All / Clear / Foggy) | **{pr['overall'] * 100:.1f}%** / {pr['clear'] * 100:.1f}% / {pr['foggy'] * 100:.1f}% |",
        f"| Mean Reward (All / Clear / Foggy) | {mr['overall']:.3f} / {mr['clear']:.3f} / {mr['foggy']:.3f} |",
        f"| Episode Confusion Matrix | `{cm_str}` (Clear FPR={ep_cm['fpr'] * 100:.1f}%, Fog Recall={ep_cm['recall'] * 100:.1f}%) |",
        f"| Fog Pass by Archetype (`cfg/lock/wrk/diag`) | `{arch_str}` (min={gate['observed_min_archetype_pass_rate'] * 100:.1f}%) |",
        f"| Policy Tokens vs. Sensor Prefill Tokens | Policy: **{ta['policy_total_tokens']:,}** (`prompt={ta['policy_prompt_tokens']:,}` + `comp={ta['policy_completion_tokens']:,}`, {ta['mean_policy_total_tokens']:,.1f}/ep) \\| Sensor Prefill (0 decode): **{ta['sensor_prefill_tokens']:,}** ({ta['mean_sensor_prefill_tokens']:,.1f}/ep) |",
        f"| Combined Forward Tokens (4B-Equiv) | Combined: **{ta['combined_forward_tokens']:,}** \\| **4B-Equiv: {four_b_eq:,.1f}** |",
        f"| Policy Compression vs. Phase 1 A2 (`644,672–994,635`) | `{tc['vs_a2_low_ratio']:.2f}x` to `{tc['vs_a2_high_ratio']:.2f}x` (`-{tc['vs_a2_low_reduction_pct']:.1f}%` to `-{tc['vs_a2_high_reduction_pct']:.1f}%`) |",
        f"| Combined Ratio vs. Phase 1 A2 (`644,672–994,635`) | `{tc['combined_vs_a2_low_ratio']:.2f}x` to `{tc['combined_vs_a2_high_ratio']:.2f}x` (`-{tc['combined_vs_a2_low_reduction_pct']:.1f}%` to `-{tc['combined_vs_a2_high_reduction_pct']:.1f}%`) |",
        f"| Policy Ratio vs. Phase 1 A0 (`135,381–193,901`) | `{tc['vs_a0_low_ratio']:.2f}x` to `{tc['vs_a0_high_ratio']:.2f}x` |",
        f"| Trace Line Retention Rate | {retention_line} |",
        f"| Sensor Status & Truncation | {trunc_line} |",
        f"| Wall-Clock & Peak CUDA VRAM | **{mean_wall:.2f} s/ep** (`sensor={mean_sens_wall:.2f}s`, `policy={mean_pol_wall:.2f}s`, `total={tot_wall:.1f}s`) \\| Peak CUDA VRAM: **{peak_vram:,.1f} MB** |",
        f"| **SFT-vs-Pure-RL Decision Gate** (`min >= {gate['min_archetype_pass_rate_threshold'] * 100:.0f}%`) | **`{gate['decision']}`** |",
    ]
    if gate["failing_archetypes"]:
        lines.append(f"| Archetypes below threshold | `{', '.join(gate['failing_archetypes'])}` |")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage 2A/2B-1/2B-2 A4 Working-Memory Latch & Same-Model Controls on fog-trace-gym."
    )
    parser.add_argument(
        "--a4-mode",
        choices=ALL_STAGE2A_MODES,
        default="structured_latch",
        help=(
            "Evaluation mode: same-model controls ('baseline_a0', 'baseline_a2') or "
            "A4 latch modes ('latched_trace', 'structured_latch')."
        ),
    )
    parser.add_argument(
        "--policy-backend",
        choices=("hf", "mock"),
        default="mock",
        help="Execution backend: shared HuggingFace GPU model ('hf') or deterministic CPU mock ('mock').",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-4B",
        help="HuggingFace policy cortex model ID when --policy-backend hf.",
    )
    parser.add_argument(
        "--sensor-model-id",
        default=None,
        help=(
            "Optional decoupled frozen sensory ear model ID (e.g., 'Qwen/Qwen3-0.6B' or "
            "'Qwen/Qwen3-1.7B'). When omitted, shares --model with disable_adapter()."
        ),
    )
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=None,
        help="Optional PEFT LoRA adapter directory to load onto --model for policy generation (disabled during sensory scoring).",
    )
    parser.add_argument(
        "--gate-type",
        choices=VALID_GATE_TYPES,
        default="lhopital",
        help="Online surprise gate type: 'lhopital' (default), 'spectral', or 'synaptic_valve'.",
    )
    parser.add_argument(
        "--spectral-gate-json",
        type=Path,
        default=None,
        help="Path to disjoint-fit spectral_gate.json when --gate-type spectral.",
    )
    parser.add_argument(
        "--synaptic-valve-json",
        type=Path,
        default=None,
        help="Path to label-free RLVR synaptic_valve.json when --gate-type synaptic_valve.",
    )
    parser.add_argument(
        "--no-incremental-kv",
        action="store_true",
        help="Disable BPE-safe incremental KV caching in the online trace scorer (recompute full prefix each step).",
    )
    parser.add_argument("--episodes", type=int, default=40, help="Number of evaluation episodes.")
    parser.add_argument("--clear-ratio", type=float, default=0.5, help="Fraction of Clear episodes.")
    parser.add_argument(
        "--snr",
        type=parse_snr_levels,
        default=(0.50, 0.80, 0.95),
        help="Comma-separated SNR noise ratios (default: 0.50,0.80,0.95).",
    )
    parser.add_argument("--seed-start", type=int, default=3000, help="Starting evaluation seed.")
    parser.add_argument("--max-steps", type=int, default=12, help="Max steps per episode.")
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional gate latch threshold override (1.65 for lhopital, 0.0 for spectral, 0.5 for synaptic_valve).",
    )
    parser.add_argument("--eps", type=float, default=0.50, help="L'Hopital denominator stabilizer epsilon.")
    parser.add_argument("--ema-alpha", type=float, default=0.20, help="Winsorized causal EMA smoothing alpha.")
    parser.add_argument("--max-seq-len", type=int, default=8192, help="Sensor max sequence length before truncation.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Policy generation temperature (hf backend).")
    parser.add_argument("--max-new-tokens", type=int, default=384, help="Max new tokens per action (hf backend).")
    parser.add_argument("--max-history-turns", type=int, default=12, help="Compact multi-turn history window.")

    prior_group = parser.add_mutually_exclusive_group()
    prior_group.add_argument(
        "--prior-from-jsonl",
        type=Path,
        default=None,
        help="Fit strict leave-one-out unsupervised positional prior per eval seed from scored_lines.jsonl.",
    )
    prior_group.add_argument(
        "--prior-json",
        type=Path,
        default=None,
        help="Load a pre-fitted out-of-sample positional_prior.json (verifies zero seed overlap).",
    )
    prior_group.add_argument(
        "--calibrate-disjoint-seeds",
        type=parse_seed_range,
        default=None,
        help="Calibrate unsupervised prior on inclusive disjoint seed range START:END (default: 2980:2999).",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to persist summary.json, trajectories.jsonl, manifest.json, positional_prior.json.",
    )
    parser.add_argument(
        "--pack-archive",
        action="store_true",
        help="Also create a deterministic .tar.gz archive of --output-dir.",
    )
    parser.add_argument(
        "--sft-min-arch-pass-rate",
        type=float,
        default=0.20,
        help="Minimum per-archetype Fog pass rate required to skip SFT (default: 0.20).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report = run_stage2a_benchmark(
        a4_mode=args.a4_mode,
        policy_backend=args.policy_backend,
        model_id=args.model,
        sensor_model_id=args.sensor_model_id,
        adapter_path=args.adapter_path,
        gate_type=args.gate_type,
        spectral_gate_json=args.spectral_gate_json,
        synaptic_valve_json=args.synaptic_valve_json,
        use_incremental_kv=not args.no_incremental_kv,
        episodes=args.episodes,
        clear_ratio=args.clear_ratio,
        snr_levels=args.snr,
        seed_start=args.seed_start,
        max_steps=args.max_steps,
        threshold=args.threshold,
        eps=args.eps,
        ema_alpha=args.ema_alpha,
        max_seq_len=args.max_seq_len,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        max_history_turns=args.max_history_turns,
        prior_from_jsonl=args.prior_from_jsonl,
        prior_json=args.prior_json,
        calibrate_disjoint_seeds=args.calibrate_disjoint_seeds,
        output_dir=args.output_dir,
        pack_archive=args.pack_archive,
        sft_min_arch_pass_rate=args.sft_min_arch_pass_rate,
    )
    print(format_stage2a_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
