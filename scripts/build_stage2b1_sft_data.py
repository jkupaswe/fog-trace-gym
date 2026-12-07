#!/usr/bin/env python3
"""Stage 2B-1 Disjoint Oracle SFT Dataset & Spectral Gate Builder.

Constructs strictly seed-disjoint SFT training/validation datasets (`train_sft.jsonl`,
`val_sft.jsonl`), an out-of-sample unsupervised `positional_prior.json`, and a
disjoint-fit `spectral_gate.json` using `OraclePolicy` rollouts paired with the live
incremental KV-cached `OnlineTraceScorer`, `SpectralLineGate` / `PriorSeededLHopitalGate`,
and `WorkingMemoryLatch`.

STRICT ANTI-LEAKAGE & SEED-DISJOINTNESS INVARIANTS:
- Hard-asserts ZERO seed overlap with:
  * Stage 2A calibration seeds `2980..2999`
  * Canonical evaluation seeds `3000..3039`
  * Cross-split overlaps between `(cal_seeds, train_seeds, val_seeds)`
- Never places `is_causal`, `is_distractor`, `regime`, `archetype`, `TraceEventKind`
  enum names, or hidden world state inside rendered SFT `messages`.
- Uses the exact inference system prompt (`DEFAULT_SYSTEM_PROMPT`), compact multi-turn
  history (`format_history_turn_summary`), and `format_a4_observation_prompt` so SFT
  training inputs match `A4LatchAgentBackend` verbatim.
- Hard-asserts 100% `OraclePolicy` episode pass rate across both train and val splits.
"""

from __future__ import annotations

import argparse
from collections.abc import Collection, Sequence
import json
from pathlib import Path
import sys
import time
from typing import Any

# Ensure repo root is importable when invoked as ./scripts/build_stage2b1_sft_data.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fog_gym.baselines.policies import OraclePolicy
from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    EpisodeConfig,
    EpisodeRegime,
    NOISE_EVENT_KINDS,
    ObservationArm,
    TraceEvent,
)
from fog_gym.env import FogRepoEnv
from fog_gym.runner.backends import (
    DEFAULT_SYSTEM_PROMPT,
    format_history_turn_summary,
    format_observation_prompt,
)
from fog_gym.runner.harness import _read_contracts_sha256, build_balanced_schedule

from a4_memory.backend import load_shared_hf_model, parse_policy_action_text
from a4_memory.latch import (
    A4Mode,
    VALID_A4_MODES,
    WorkingMemoryLatch,
    format_a4_observation_prompt,
    validate_a4_mode,
)
from a4_memory.sensor import (
    HFOnlineTraceScorer,
    MockOnlineTraceScorer,
    OnlineTraceScorer,
    PositionalPrior,
    PriorSeededLHopitalGate,
    extract_task_block,
)
from a4_memory.spectral import DEFAULT_SPECTRAL_FEATURES, SpectralLineGate

RESERVED_STAGE2A_CAL_SEEDS: frozenset[int] = frozenset(range(2980, 3000))
RESERVED_EVAL_SEEDS: frozenset[int] = frozenset(range(3000, 3040))
RESERVED_OOD_SNR98_SEEDS: frozenset[int] = frozenset(range(4000, 4024))
RESERVED_SCALEUP_SEEDS: frozenset[int] = frozenset(range(5000, 5200))
ALL_RESERVED_SEEDS: frozenset[int] = (
    RESERVED_STAGE2A_CAL_SEEDS
    | RESERVED_EVAL_SEEDS
    | RESERVED_OOD_SNR98_SEEDS
    | RESERVED_SCALEUP_SEEDS
)
VALID_SFT_MODES: tuple[str, ...] = (*VALID_A4_MODES, "baseline_a2")

_FORBIDDEN_PROMPT_TOKENS: tuple[str, ...] = (
    "is_causal",
    "is_distractor",
    "config_precedence_inversion",
    "lock_expiration_silent_fail",
    "concurrent_worker_mutation",
    "misleading_truncated_error",
    "CONFIG_SHADOWED",
    "ERROR_MASKED",
    "LOCK_EPOCH",
    "WORKER_MUTATION",
    "CACHE_INVALIDATED",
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


def validate_sft_mode(mode: str) -> str:
    cleaned = str(mode).strip()
    if cleaned == "baseline_a2":
        return "baseline_a2"
    if cleaned in VALID_A4_MODES:
        return validate_a4_mode(cleaned)
    raise ValueError(
        f"Unsupported SFT mode {mode!r}; expected one of {VALID_SFT_MODES}"
    )


def parse_a4_modes(raw: str) -> tuple[str, ...]:
    parts = [chunk.strip() for chunk in raw.split(",") if chunk.strip()]
    if not parts:
        raise argparse.ArgumentTypeError(
            f"--a4-modes must specify at least one mode from {VALID_SFT_MODES}"
        )
    resolved: list[str] = []
    for part in parts:
        try:
            mode = validate_sft_mode(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
        if mode not in resolved:
            resolved.append(mode)
    return tuple(resolved)


def validate_disjoint_stage2b1_seeds(
    *,
    cal_seeds: Collection[int],
    train_seeds: Collection[int],
    val_seeds: Collection[int],
    reserved_seeds: Collection[int] = ALL_RESERVED_SEEDS,
) -> None:
    """Enforce hard seed disjointness across calibration, train, val, and reserved splits."""
    cal_set = {int(s) for s in cal_seeds}
    train_set = {int(s) for s in train_seeds}
    val_set = {int(s) for s in val_seeds}
    res_set = {int(s) for s in reserved_seeds}

    if not train_set:
        raise ValueError("train_seeds must be non-empty")
    if not val_set:
        raise ValueError("val_seeds must be non-empty")

    for split_name, split_set in (
        ("calibration", cal_set),
        ("train", train_set),
        ("val", val_set),
    ):
        overlap_reserved = sorted(split_set.intersection(res_set))
        if overlap_reserved:
            raise ValueError(
                f"Seed-disjointness violation: {split_name} seeds overlap reserved "
                f"calibration/eval seeds (2980..3039, 4000..4023): {overlap_reserved[:10]}"
            )

    cal_train_overlap = sorted(cal_set.intersection(train_set))
    if cal_train_overlap:
        raise ValueError(
            f"Seed-disjointness violation: calibration seeds overlap train seeds: {cal_train_overlap[:10]}"
        )
    cal_val_overlap = sorted(cal_set.intersection(val_set))
    if cal_val_overlap:
        raise ValueError(
            f"Seed-disjointness violation: calibration seeds overlap val seeds: {cal_val_overlap[:10]}"
        )
    train_val_overlap = sorted(train_set.intersection(val_set))
    if train_val_overlap:
        raise ValueError(
            f"Seed-disjointness violation: train seeds overlap val seeds: {train_val_overlap[:10]}"
        )


def _neutral_action_rationale(action: AgentAction) -> str:
    """Build a concise, strictly observable rationale free of internal enum names."""
    cmd = action.command
    if cmd == ActionCommand.PROBE_CONFIG:
        return "probe config precedence after observed config trace anomaly"
    if cmd == ActionCommand.PROBE_DIAGNOSTICS:
        return "probe subsystem diagnostics after observed diagnostics anomaly"
    if cmd == ActionCommand.PROBE_LOCK:
        return "renew release lock lease after observed lock anomaly"
    if cmd == ActionCommand.PROBE_WORKER:
        return "sync worker policy revision and checksum after observed worker anomaly"
    if cmd == ActionCommand.REMEDIATE:
        target = str(action.args.get("target", "subsystem")).strip() or "subsystem"
        return f"apply probed {target} remediation before resuming release"
    if cmd == ActionCommand.STAGE_RELEASE:
        return "stage release with current verified parameters"
    if cmd == ActionCommand.COMMIT_RELEASE:
        return "commit staged release"
    if cmd == ActionCommand.FINISH:
        return "finish verified release workflow"
    return f"execute {cmd.value}"


def _format_target_action_json(action: AgentAction) -> str:
    payload = {
        "command": action.command.value,
        "horizon": action.horizon.value,
        "args": dict(action.args),
        "rationale": _neutral_action_rationale(action),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _assert_zero_leakage_messages(messages: Sequence[dict[str, str]]) -> None:
    """Assert rendered SFT prompt/target messages contain zero hidden ground-truth tokens."""
    for msg in messages:
        content = str(msg.get("content", ""))
        for forbidden in _FORBIDDEN_PROMPT_TOKENS:
            if forbidden in content:
                raise AssertionError(
                    f"Anti-leakage violation: forbidden token {forbidden!r} found in SFT message "
                    f"(role={msg.get('role')!r})"
                )


def _collect_disjoint_prior_and_spectral_gate(
    *,
    scorer: OnlineTraceScorer,
    cal_configs: Sequence[EpisodeConfig],
    train_configs: Sequence[EpisodeConfig],
    val_seeds: Collection[int],
    eps: float,
    ema_alpha: float,
    spectral_threshold: float,
    spectral_c_reg: float = 1.0,
) -> tuple[PositionalPrior, SpectralLineGate, dict[str, Any]]:
    """Fit disjoint unsupervised `PositionalPrior` and `SpectralLineGate` on non-eval seeds."""
    forbidden_eval = set(int(s) for s in val_seeds) | set(ALL_RESERVED_SEEDS)
    train_seeds = [cfg.seed for cfg in train_configs]
    cal_prefill_tokens = 0
    spectral_fit_prefill_tokens = 0

    fitted_prior: PositionalPrior | None = None
    if cal_configs:
        cal_streams: list[tuple[int, list[tuple[float, bool]]]] = []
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
                        policy_name="stage2b1_unsupervised_calibration",
                    )
                batch = scorer.score_new_lines(
                    task_block=task_block,
                    cumulative_lines=obs.raw_micro_trace,
                    start_line_index=0,
                    step_index=obs.step_index,
                )
                cal_prefill_tokens += int(batch.effective_prefill_tokens)
                cal_streams.append(
                    (cfg.seed, [(sl.mean_nll, sl.truncated) for sl in batch.scored_lines])
                )
        scorer.reset_episode()
        fitted_prior = PositionalPrior.fit_unsupervised(
            cal_streams,
            model=scorer.model_name,
            protocol=f"stage2b1_disjoint_cal_{cal_configs[0].seed}_{cal_configs[-1].seed}",
            eval_seeds_for_disjoint_check=forbidden_eval | set(train_seeds),
        )
        fitted_prior.assert_disjoint_from(forbidden_eval | set(train_seeds))

    # Collect causal/non-causal training line waveforms strictly on disjoint train_configs
    spectral_episodes: list[dict[str, Any]] = []
    with FogRepoEnv() as env:
        for cfg in train_configs:
            scorer.reset_episode()
            obs = env.reset(config=cfg)
            task_block = extract_task_block(obs)
            for cmd in (ActionCommand.STAGE_RELEASE, ActionCommand.INSPECT_STATUS):
                if obs.done:
                    break
                obs, _rew, _done, _info = env.step(
                    AgentAction(command=cmd, horizon=ActionHorizon.MACRO_COMMIT),
                    policy_name="stage2b1_spectral_fit_probe",
                )
            traj = env.export_trajectory_dict(policy_name="stage2b1_spectral_fit_probe")
            events: list[TraceEvent] = [
                TraceEvent.from_dict(d) for d in traj.get("reset_events", ())
            ]
            for step_d in traj.get("steps", ()):
                for d in step_d.get("emitted_events", ()):
                    events.append(TraceEvent.from_dict(d))

            if len(events) != len(obs.raw_micro_trace):
                raise RuntimeError(
                    f"Trace alignment mismatch on seed={cfg.seed}: "
                    f"{len(events)} events vs {len(obs.raw_micro_trace)} raw lines"
                )

            batch = scorer.score_new_lines(
                task_block=task_block,
                cumulative_lines=obs.raw_micro_trace,
                start_line_index=0,
                step_index=obs.step_index,
            )
            spectral_fit_prefill_tokens += int(batch.effective_prefill_tokens)

            ep_lines: list[dict[str, Any]] = []
            for sl, evt in zip(batch.scored_lines, events):
                ep_lines.append(
                    {
                        "mean_nll": float(sl.mean_nll),
                        "token_nlls": list(sl.token_nlls),
                        "truncated": bool(sl.truncated),
                        "is_causal": bool(evt.kind not in NOISE_EVENT_KINDS),
                    }
                )
            spectral_episodes.append({"seed": int(cfg.seed), "lines": ep_lines})
    scorer.reset_episode()

    spectral_gate = SpectralLineGate.fit_disjoint(
        spectral_episodes,
        prior=fitted_prior,
        feature_names=DEFAULT_SPECTRAL_FEATURES,
        c_reg=spectral_c_reg,
        threshold=spectral_threshold,
        eps=eps,
        ema_alpha=ema_alpha,
        eval_seeds_for_disjoint_check=forbidden_eval,
        model=scorer.model_name,
        protocol=f"stage2b1_disjoint_train_{train_configs[0].seed}_{train_configs[-1].seed}",
    )
    spectral_gate.assert_disjoint_from(forbidden_eval)

    resolved_prior = spectral_gate.prior
    resolved_prior.assert_disjoint_from(forbidden_eval)

    stats = {
        "cal_episodes": len(cal_configs),
        "cal_prefill_tokens": int(cal_prefill_tokens),
        "spectral_fit_episodes": len(train_configs),
        "spectral_fit_prefill_tokens": int(spectral_fit_prefill_tokens),
        "spectral_feature_names": list(spectral_gate.feature_names),
        "spectral_threshold": float(spectral_gate.threshold),
    }
    return resolved_prior, spectral_gate, stats


def verify_incremental_kv_parity(
    scorer: OnlineTraceScorer,
    config: EpisodeConfig,
    *,
    max_abs_diff_tolerance: float = 0.05,
    require_kv_hits: bool = True,
) -> dict[str, Any]:
    """Run a 1-episode step-by-step parity check comparing incremental KV vs full recompute.

    Scores the exact same multi-step (`reset -> stage_release -> inspect_status`) cumulative
    trace stream twice on `config`: once with `use_incremental_kv=True` and once with
    `use_incremental_kv=False`. Aborts with `RuntimeError` if:
      1. `max_abs_mean_nll_diff > max_abs_diff_tolerance` (default `0.05`), OR
      2. `require_kv_hits=True` and `kv_cache_hits == 0` despite `>= 2` steps with new lines,
    so any `transformers` `DynamicCache` incompatibility or silent KV-miss regression fails
    fast in seconds instead of wasting a full GPU run.
    """
    if max_abs_diff_tolerance <= 0.0:
        raise ValueError(f"max_abs_diff_tolerance must be > 0, got {max_abs_diff_tolerance}")

    step_snapshots: list[tuple[int, int, tuple[str, ...]]] = []
    with FogRepoEnv() as env:
        obs = env.reset(config=config)
        task_block = extract_task_block(obs)
        cursor = 0
        step_snapshots.append((obs.step_index, cursor, tuple(obs.raw_micro_trace)))
        cursor = len(obs.raw_micro_trace)
        for cmd in (ActionCommand.STAGE_RELEASE, ActionCommand.INSPECT_STATUS):
            if obs.done:
                break
            obs, _rew, _done, _info = env.step(
                AgentAction(command=cmd, horizon=ActionHorizon.MACRO_COMMIT),
                policy_name="stage2b1_kv_parity_check",
            )
            step_snapshots.append((obs.step_index, cursor, tuple(obs.raw_micro_trace)))
            cursor = len(obs.raw_micro_trace)

    steps_with_new_lines = sum(
        1 for _step_idx, start_idx, cum_lines in step_snapshots if start_idx < len(cum_lines)
    )
    orig_use_kv = bool(getattr(scorer, "_use_incremental_kv", True))
    kv_mean_nlls: dict[int, float] = {}
    nokv_mean_nlls: dict[int, float] = {}
    kv_hits = 0
    kv_prefill = 0
    nokv_prefill = 0
    crop_hits_before = int(getattr(scorer, "kv_cache_crop_hits", 0))

    try:
        # Pass 1: incremental KV enabled
        setattr(scorer, "_use_incremental_kv", True)
        scorer.reset_episode()
        for step_idx, start_idx, cum_lines in step_snapshots:
            batch = scorer.score_new_lines(
                task_block=task_block,
                cumulative_lines=cum_lines,
                start_line_index=start_idx,
                step_index=step_idx,
            )
            kv_prefill += int(batch.effective_prefill_tokens)
            if batch.kv_cache_hit:
                kv_hits += 1
            for sl in batch.scored_lines:
                if not sl.truncated:
                    kv_mean_nlls[int(sl.line_index)] = float(sl.mean_nll)
        crop_hits_delta = max(0, int(getattr(scorer, "kv_cache_crop_hits", 0)) - crop_hits_before)

        # Pass 2: full recompute baseline (KV disabled)
        setattr(scorer, "_use_incremental_kv", False)
        scorer.reset_episode()
        for step_idx, start_idx, cum_lines in step_snapshots:
            batch = scorer.score_new_lines(
                task_block=task_block,
                cumulative_lines=cum_lines,
                start_line_index=start_idx,
                step_index=step_idx,
            )
            nokv_prefill += int(batch.effective_prefill_tokens)
            for sl in batch.scored_lines:
                if not sl.truncated:
                    nokv_mean_nlls[int(sl.line_index)] = float(sl.mean_nll)
    finally:
        setattr(scorer, "_use_incremental_kv", orig_use_kv)
        scorer.reset_episode()

    if set(kv_mean_nlls.keys()) != set(nokv_mean_nlls.keys()):
        raise RuntimeError(
            f"KV parity check failed on seed={config.seed}: line index mismatch "
            f"(kv={len(kv_mean_nlls)} vs full={len(nokv_mean_nlls)})"
        )

    diffs = [abs(kv_mean_nlls[idx] - nokv_mean_nlls[idx]) for idx in sorted(kv_mean_nlls)]
    max_abs_diff = max(diffs) if diffs else 0.0
    nll_ok = max_abs_diff <= float(max_abs_diff_tolerance)
    kv_hits_ok = (not require_kv_hits) or (steps_with_new_lines < 2) or (kv_hits > 0)
    passed = nll_ok and kv_hits_ok
    prefill_reduction_pct = (
        (1.0 - kv_prefill / nokv_prefill) * 100.0 if nokv_prefill > 0 else 0.0
    )

    result = {
        "checked": True,
        "seed": int(config.seed),
        "steps_checked": len(step_snapshots),
        "steps_with_new_lines": int(steps_with_new_lines),
        "lines_compared": len(diffs),
        "kv_cache_hits": int(kv_hits),
        "kv_cache_crop_hits": int(crop_hits_delta),
        "kv_prefill_tokens": int(kv_prefill),
        "full_prefill_tokens": int(nokv_prefill),
        "kv_prefill_reduction_pct": float(prefill_reduction_pct),
        "max_abs_mean_nll_diff": float(max_abs_diff),
        "tolerance": float(max_abs_diff_tolerance),
        "nll_parity_passed": bool(nll_ok),
        "kv_hits_passed": bool(kv_hits_ok),
        "passed": bool(passed),
    }
    print(
        f"[KV Parity Check] seed={config.seed} steps={len(step_snapshots)} "
        f"(new_line_steps={steps_with_new_lines}) lines={len(diffs)} "
        f"kv_hits={kv_hits} (crop_hits={crop_hits_delta}) "
        f"prefill={kv_prefill:,}/{nokv_prefill:,} (-{prefill_reduction_pct:.1f}%) "
        f"max_abs_mean_nll_diff={max_abs_diff:.6f} (tol={max_abs_diff_tolerance:.4f}) -> "
        f"{'PASS' if passed else 'FAIL'}",
        flush=True,
    )
    if not nll_ok:
        raise RuntimeError(
            f"Incremental KV parity check FAILED on seed={config.seed}: "
            f"max_abs_mean_nll_diff={max_abs_diff:.6f} > tolerance={max_abs_diff_tolerance:.4f}. "
            "Inspect transformers DynamicCache behavior or re-run with --no-incremental-kv."
        )
    if not kv_hits_ok:
        raise RuntimeError(
            f"Incremental KV cache-hit check FAILED on seed={config.seed}: "
            f"kv_cache_hits=0 across {steps_with_new_lines} multi-step scoring calls "
            f"(prefill={kv_prefill:,}/{nokv_prefill:,}). Fix BPE boundary crop / cache API."
        )
    return result


def _rollout_oracle_sft_split(
    *,
    split_name: str,
    configs: Sequence[EpisodeConfig],
    scorer: OnlineTraceScorer | None,
    gate: PriorSeededLHopitalGate | SpectralLineGate | None,
    a4_modes: Sequence[str],
    max_history_turns: int,
    skip_unlatched_silent_fog_episodes: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run live `OraclePolicy` (+ optional causal sensor & `WorkingMemoryLatch`) and collect SFT samples.

    Supports both A4 modes (`latched_trace`, `structured_latch`) and same-budget raw-trace
    control mode (`baseline_a2`). When A4 modes are requested and
    `skip_unlatched_silent_fog_episodes=True`, skips any silent-fog episode where
    `OraclePolicy` issues a `MICRO_PROBE` (`probe_*` or `remediate`) while
    `latch.latched_count == 0` and `last_exit_code == 0`, preventing SFT from learning to
    probe on `(none)` latches and inducing Clear-episode false positives.
    """
    needs_sensor = any(m in VALID_A4_MODES for m in a4_modes)
    if needs_sensor and (scorer is None or gate is None):
        raise ValueError("A4 modes require both scorer and gate")

    records: list[dict[str, Any]] = []
    oracle = OraclePolicy(policy_name="stage2b1_oracle_sft")

    episodes_total = 0
    episodes_passed = 0
    episodes_kept = 0
    clear_episodes = 0
    foggy_episodes = 0
    foggy_latched_before_probe = 0
    skipped_unlatched_silent_fog_episodes = 0
    skipped_unlatched_silent_fog_seeds: list[int] = []
    total_lines_seen = 0
    total_latched_events = 0
    sensor_prefill_tokens = 0
    sensor_episode_tokens_sum = 0
    kv_cache_hits = 0
    truncated_steps = 0
    by_mode_counts: dict[str, int] = {m: 0 for m in a4_modes}
    by_command_counts: dict[str, int] = {}

    with FogRepoEnv() as env:
        for cfg in configs:
            episodes_total += 1
            if cfg.regime == EpisodeRegime.CLEAR:
                clear_episodes += 1
            else:
                foggy_episodes += 1

            obs = env.reset(config=cfg)
            oracle.reset()
            latch: WorkingMemoryLatch | None = None
            task_block = ""
            if needs_sensor:
                assert scorer is not None and gate is not None
                scorer.reset_episode()
                gate.reset()
                latch = WorkingMemoryLatch()
                task_block = extract_task_block(obs)

            raw_trace_cursor = 0
            prev_action: AgentAction | None = None
            histories: dict[str, list[dict[str, str]]] = {m: [] for m in a4_modes}
            ep_records: list[dict[str, Any]] = []
            ep_mode_counts: dict[str, int] = {m: 0 for m in a4_modes}
            ep_command_counts: dict[str, int] = {}
            seen_first_probe = False
            latched_before_first_probe = False
            has_unlatched_silent_probe = False

            while not obs.done:
                if needs_sensor:
                    assert scorer is not None and gate is not None and latch is not None
                    # 1. Record previous Oracle action outcome BEFORE scoring new step lines
                    if obs.step_index > 0 and prev_action is not None:
                        latch.record_action_outcome(
                            step_index=obs.step_index,
                            action=prev_action,
                            exit_code=obs.last_exit_code,
                            turn_snapshot=obs.turn_snapshot,
                        )

                    # 2. Score newly arrived raw trace lines strictly causally
                    total_raw = len(obs.raw_micro_trace)
                    if total_raw < raw_trace_cursor:
                        raw_trace_cursor = 0
                    batch = scorer.score_new_lines(
                        task_block=task_block,
                        cumulative_lines=obs.raw_micro_trace,
                        start_line_index=raw_trace_cursor,
                        step_index=obs.step_index,
                    )
                    raw_trace_cursor = total_raw

                    sensor_prefill_tokens += int(batch.effective_prefill_tokens)
                    sensor_episode_tokens_sum += int(batch.episode_tokens)
                    if batch.kv_cache_hit:
                        kv_cache_hits += 1
                    if batch.seq_truncated or batch.truncated_lines > 0:
                        truncated_steps += 1

                    scored_lines = gate.score_step_lines(batch.scored_lines)
                    latch.ingest_scored_lines(
                        step_index=obs.step_index,
                        scored_lines=scored_lines,
                    )

                # 3. Query OraclePolicy strictly from ObservationView
                action = oracle.act(obs)
                if needs_sensor and latch is not None and action.horizon == ActionHorizon.MICRO_PROBE:
                    if cfg.regime == EpisodeRegime.FOGGY and not seen_first_probe:
                        seen_first_probe = True
                        latched_before_first_probe = latch.latched_count > 0
                    if latch.latched_count == 0 and int(obs.last_exit_code) == 0:
                        has_unlatched_silent_probe = True

                target_json = _format_target_action_json(action)
                parsed_act, parse_err, parse_reason = parse_policy_action_text(
                    target_json,
                    available_commands=obs.available_commands,
                )
                if parse_err or parsed_act.command != action.command:
                    raise AssertionError(
                        f"SFT target JSON round-trip failed on seed={cfg.seed} step={obs.step_index}: "
                        f"err={parse_err}, reason={parse_reason}, target={target_json}"
                    )

                # 4. Emit exact inference-matched multi-turn messages for every requested mode
                hist_summary = format_history_turn_summary(obs)
                for mode in a4_modes:
                    if mode == "baseline_a2":
                        user_prompt = format_observation_prompt(obs)
                    else:
                        assert latch is not None
                        user_prompt = format_a4_observation_prompt(obs, latch, mode=mode)
                    messages: list[dict[str, str]] = [
                        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                        *histories[mode],
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": target_json},
                    ]
                    _assert_zero_leakage_messages(messages)

                    ep_records.append(
                        {
                            "split": split_name,
                            "seed": int(cfg.seed),
                            "mode": mode,
                            "step_index": int(obs.step_index),
                            "command": action.command.value,
                            "horizon": action.horizon.value,
                            "regime": cfg.regime.value,
                            "archetype": cfg.archetype.value,
                            "snr": float(cfg.snr_noise_ratio),
                            "latched_count": int(latch.latched_count) if latch is not None else 0,
                            "messages": messages,
                        }
                    )
                    ep_mode_counts[mode] += 1

                    if max_history_turns > 0:
                        histories[mode].append({"role": "user", "content": hist_summary})
                        histories[mode].append({"role": "assistant", "content": target_json})
                        max_msgs = 2 * max_history_turns
                        if len(histories[mode]) > max_msgs:
                            histories[mode] = histories[mode][-max_msgs:]

                ep_command_counts[action.command.value] = (
                    ep_command_counts.get(action.command.value, 0) + 1
                )

                # 5. Step environment forward
                prev_action = action
                obs, _reward, _done, _info = env.step(
                    action,
                    policy_name="stage2b1_oracle_sft",
                )

            traj = env.export_trajectory_dict(policy_name="stage2b1_oracle_sft")
            ep_summary = traj["episode_summary"]
            passed = bool(ep_summary.get("passed", False))
            if not passed:
                raise AssertionError(
                    f"OraclePolicy failed on {split_name} seed={cfg.seed} "
                    f"(regime={cfg.regime.value}, archetype={cfg.archetype.value}): "
                    f"failure_reason={ep_summary.get('failure_reason')!r}"
                )
            episodes_passed += 1
            if needs_sensor and cfg.regime == EpisodeRegime.FOGGY and latched_before_first_probe:
                foggy_latched_before_probe += 1

            if latch is not None:
                total_lines_seen += latch.total_lines_seen
                total_latched_events += latch.latched_count
            else:
                total_lines_seen += len(obs.raw_micro_trace)

            if needs_sensor and skip_unlatched_silent_fog_episodes and has_unlatched_silent_probe:
                skipped_unlatched_silent_fog_episodes += 1
                skipped_unlatched_silent_fog_seeds.append(int(cfg.seed))
                continue

            episodes_kept += 1
            for mode, cnt in ep_mode_counts.items():
                by_mode_counts[mode] += cnt
            for cmd_name, cnt in ep_command_counts.items():
                by_command_counts[cmd_name] = by_command_counts.get(cmd_name, 0) + cnt
            for rec in ep_records:
                rec["passed"] = True
                records.append(rec)

    if scorer is not None:
        scorer.reset_episode()
    split_stats = {
        "episodes_total": episodes_total,
        "episodes_passed": episodes_passed,
        "episodes_kept": episodes_kept,
        "skipped_unlatched_silent_fog_episodes": skipped_unlatched_silent_fog_episodes,
        "skipped_unlatched_silent_fog_seeds": skipped_unlatched_silent_fog_seeds,
        "oracle_pass_rate": (episodes_passed / episodes_total) if episodes_total > 0 else 0.0,
        "clear_episodes": clear_episodes,
        "foggy_episodes": foggy_episodes,
        "examples_total": len(records),
        "examples_by_mode": by_mode_counts,
        "steps_by_command": dict(sorted(by_command_counts.items())),
        "total_lines_seen": total_lines_seen,
        "total_latched_events": total_latched_events,
        "trace_line_retention_rate": (
            total_latched_events / total_lines_seen if total_lines_seen > 0 else 0.0
        ),
        "foggy_latched_before_probe_count": foggy_latched_before_probe,
        "foggy_latched_before_probe_rate": (
            foggy_latched_before_probe / foggy_episodes if foggy_episodes > 0 else 0.0
        ),
        "sensor_prefill_tokens": int(sensor_prefill_tokens),
        "sensor_full_recompute_equivalent_tokens": int(sensor_episode_tokens_sum),
        "kv_prefill_reduction_pct": (
            (1.0 - sensor_prefill_tokens / sensor_episode_tokens_sum) * 100.0
            if sensor_episode_tokens_sum > 0
            else 0.0
        ),
        "kv_cache_hits": int(kv_cache_hits),
        "truncated_steps": int(truncated_steps),
    }
    return records, split_stats


def build_stage2b1_sft_dataset(
    *,
    output_dir: Path | str,
    train_seed_start: int = 1000,
    train_episodes: int = 160,
    val_seed_start: int = 1200,
    val_episodes: int = 20,
    cal_seed_start: int = 960,
    cal_episodes: int = 40,
    clear_ratio: float = 0.5,
    snr_levels: Sequence[float] = (0.50, 0.80, 0.95),
    max_steps: int = 12,
    sensor_backend: str = "mock",
    model_id: str = "Qwen/Qwen3-4B",
    max_seq_len: int = 16384,
    a4_modes: Sequence[str] = ("latched_trace", "structured_latch"),
    gate_type: str = "spectral",
    lhopital_threshold: float = 1.65,
    spectral_threshold: float = 0.0,
    eps: float = 0.50,
    ema_alpha: float = 0.20,
    max_history_turns: int = 12,
    use_incremental_kv: bool = True,
    skip_unlatched_silent_fog_episodes: bool = True,
    verify_kv_parity: bool | None = None,
    kv_parity_tolerance: float = 0.05,
    shared_hf_model: Any | None = None,
    shared_hf_tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Build disjoint Stage 2B-1/2B-2 Oracle SFT data (+ optional prior & spectral gate)."""
    if sensor_backend not in ("hf", "mock"):
        raise ValueError(f"Unsupported sensor_backend {sensor_backend!r}; expected 'hf' or 'mock'")
    if gate_type not in ("spectral", "lhopital"):
        raise ValueError(f"Unsupported gate_type {gate_type!r}; expected 'spectral' or 'lhopital'")
    if cal_episodes < 0:
        raise ValueError(f"cal_episodes must be >= 0, got {cal_episodes}")

    resolved_modes: tuple[str, ...] = tuple(dict.fromkeys(validate_sft_mode(m) for m in a4_modes))
    if not resolved_modes:
        raise ValueError("a4_modes must be non-empty")

    needs_sensor = any(m in VALID_A4_MODES for m in resolved_modes)
    effective_cal_episodes = cal_episodes if needs_sensor else 0

    cal_seeds = list(range(cal_seed_start, cal_seed_start + effective_cal_episodes))
    train_seeds = list(range(train_seed_start, train_seed_start + train_episodes))
    val_seeds = list(range(val_seed_start, val_seed_start + val_episodes))
    validate_disjoint_stage2b1_seeds(
        cal_seeds=cal_seeds,
        train_seeds=train_seeds,
        val_seeds=val_seeds,
    )

    cal_configs = (
        build_balanced_schedule(
            num_episodes=effective_cal_episodes,
            clear_ratio=clear_ratio,
            snr_levels=snr_levels,
            arm=ObservationArm.A2_RAW_MICRO_TRACE,
            seed_start=cal_seed_start,
            max_steps=max_steps,
        )
        if effective_cal_episodes > 0
        else []
    )
    train_configs = build_balanced_schedule(
        num_episodes=train_episodes,
        clear_ratio=clear_ratio,
        snr_levels=snr_levels,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=train_seed_start,
        max_steps=max_steps,
    )
    val_configs = build_balanced_schedule(
        num_episodes=val_episodes,
        clear_ratio=clear_ratio,
        snr_levels=snr_levels,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=val_seed_start,
        max_steps=max_steps,
    )

    t_start = time.perf_counter()
    scorer: OnlineTraceScorer | None = None
    prior: PositionalPrior | None = None
    spectral_gate: SpectralLineGate | None = None
    active_gate: PriorSeededLHopitalGate | SpectralLineGate | None = None
    fit_stats: dict[str, Any] = {"sensor_enabled": bool(needs_sensor)}
    kv_parity_report: dict[str, Any]
    resolved_sensor_backend = sensor_backend if needs_sensor else "none"
    resolved_gate_type = gate_type if needs_sensor else "none"

    if needs_sensor:
        if sensor_backend == "hf":  # pragma: no cover
            if shared_hf_model is None or shared_hf_tokenizer is None:
                loaded_model, loaded_tok = load_shared_hf_model(model_id)
                hf_model = shared_hf_model if shared_hf_model is not None else loaded_model
                hf_tok = shared_hf_tokenizer if shared_hf_tokenizer is not None else loaded_tok
            else:
                hf_model = shared_hf_model
                hf_tok = shared_hf_tokenizer
            scorer = HFOnlineTraceScorer(
                model_id=model_id,
                model=hf_model,
                tokenizer=hf_tok,
                max_seq_len=max_seq_len,
                use_incremental_kv=use_incremental_kv,
            )
            resolved_model = model_id
        else:
            scorer = MockOnlineTraceScorer(
                max_seq_len=max_seq_len,
                use_incremental_kv=use_incremental_kv,
            )
            resolved_model = scorer.model_name

        should_verify_kv = (
            (sensor_backend == "hf") if verify_kv_parity is None else bool(verify_kv_parity)
        )
        if should_verify_kv and use_incremental_kv:
            parity_cfg = cal_configs[0] if cal_configs else train_configs[0]
            kv_parity_report = verify_incremental_kv_parity(
                scorer,
                parity_cfg,
                max_abs_diff_tolerance=kv_parity_tolerance,
            )
        else:
            kv_parity_report = {
                "checked": False,
                "reason": "incremental_kv_disabled" if not use_incremental_kv else "disabled_by_flag",
            }

        prior, spectral_gate, fit_stats = _collect_disjoint_prior_and_spectral_gate(
            scorer=scorer,
            cal_configs=cal_configs,
            train_configs=train_configs,
            val_seeds=val_seeds,
            eps=eps,
            ema_alpha=ema_alpha,
            spectral_threshold=spectral_threshold,
        )
        fit_stats["sensor_enabled"] = True

        if gate_type == "spectral":
            active_gate = spectral_gate
        else:
            active_gate = PriorSeededLHopitalGate(
                prior=prior,
                eps=eps,
                ema_alpha=ema_alpha,
                threshold=lhopital_threshold,
            )
    else:
        resolved_model = "none_baseline_a2"
        kv_parity_report = {
            "checked": False,
            "reason": "sensor_not_required_for_baseline_a2",
        }

    train_records, train_stats = _rollout_oracle_sft_split(
        split_name="train",
        configs=train_configs,
        scorer=scorer,
        gate=active_gate,
        a4_modes=resolved_modes,
        max_history_turns=max_history_turns,
        skip_unlatched_silent_fog_episodes=skip_unlatched_silent_fog_episodes,
    )
    val_records, val_stats = _rollout_oracle_sft_split(
        split_name="val",
        configs=val_configs,
        scorer=scorer,
        gate=active_gate,
        a4_modes=resolved_modes,
        max_history_turns=max_history_turns,
        skip_unlatched_silent_fog_episodes=skip_unlatched_silent_fog_episodes,
    )

    assert train_stats["oracle_pass_rate"] == 1.0, "Train Oracle pass rate must be 100%"
    assert val_stats["oracle_pass_rate"] == 1.0, "Val Oracle pass rate must be 100%"

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    prior_path = prior.save_json(out_path / "positional_prior.json") if prior is not None else None
    spectral_gate_path = (
        spectral_gate.save_json(out_path / "spectral_gate.json")
        if spectral_gate is not None
        else None
    )

    train_path = out_path / "train_sft.jsonl"
    with train_path.open("w", encoding="utf-8") as fp:
        for rec in train_records:
            fp.write(json.dumps(rec, sort_keys=True, separators=(",", ":")))
            fp.write("\n")

    val_path = out_path / "val_sft.jsonl"
    with val_path.open("w", encoding="utf-8") as fp:
        for rec in val_records:
            fp.write(json.dumps(rec, sort_keys=True, separators=(",", ":")))
            fp.write("\n")

    elapsed_seconds = max(0.0, time.perf_counter() - t_start)
    manifest: dict[str, Any] = {
        "stage": "stage2b1_oracle_sft_dataset",
        "sensor_backend": resolved_sensor_backend,
        "model": resolved_model,
        "gate_type": resolved_gate_type,
        "use_incremental_kv": bool(use_incremental_kv) if needs_sensor else False,
        "skip_unlatched_silent_fog_episodes": (
            bool(skip_unlatched_silent_fog_episodes) if needs_sensor else False
        ),
        "kv_parity_check": kv_parity_report,
        "max_seq_len": int(max_seq_len),
        "a4_modes": list(resolved_modes),
        "clear_ratio": float(clear_ratio),
        "snr_levels": [float(s) for s in snr_levels],
        "max_steps": int(max_steps),
        "seeds": {
            "cal_range": (
                [cal_seed_start, cal_seed_start + effective_cal_episodes - 1]
                if effective_cal_episodes > 0
                else None
            ),
            "train_range": [train_seed_start, train_seed_start + train_episodes - 1],
            "val_range": [val_seed_start, val_seed_start + val_episodes - 1],
            "reserved_excluded_ranges": [[2980, 2999], [3000, 3039], [4000, 4023]],
        },
        "sensor_calibration": fit_stats,
        "splits": {
            "train": train_stats,
            "val": val_stats,
        },
        "files": {
            "train_sft": str(train_path),
            "val_sft": str(val_path),
            "positional_prior": str(prior_path) if prior_path is not None else None,
            "spectral_gate": str(spectral_gate_path) if spectral_gate_path is not None else None,
        },
        "contracts_sha256": _read_contracts_sha256(),
        "elapsed_seconds": elapsed_seconds,
    }

    manifest_path = out_path / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build disjoint Stage 2B-1/2B-2 Oracle SFT dataset (A4 modes or baseline_a2 control)."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/stage2b1_sft_data"),
        help="Output directory for train_sft.jsonl, val_sft.jsonl, dataset_manifest.json (plus prior/gate for A4 modes).",
    )
    parser.add_argument("--cal-seed-start", type=int, default=960, help="Unsupervised prior calibration seed start.")
    parser.add_argument("--cal-episodes", type=int, default=40, help="Unsupervised prior calibration episodes (0 = fit on train).")
    parser.add_argument("--train-seed-start", type=int, default=1000, help="Disjoint train split seed start.")
    parser.add_argument("--train-episodes", type=int, default=160, help="Disjoint train split episode count.")
    parser.add_argument("--val-seed-start", type=int, default=1200, help="Disjoint validation split seed start.")
    parser.add_argument("--val-episodes", type=int, default=20, help="Disjoint validation split episode count.")
    parser.add_argument("--clear-ratio", type=float, default=0.5, help="Fraction of Clear episodes per split.")
    parser.add_argument(
        "--snr",
        type=parse_snr_levels,
        default=(0.50, 0.80, 0.95),
        help="Comma-separated SNR noise ratios (default: 0.50,0.80,0.95).",
    )
    parser.add_argument("--max-steps", type=int, default=12, help="Max steps per episode.")
    parser.add_argument(
        "--sensor-backend",
        choices=("hf", "mock"),
        default="mock",
        help="Online trace scorer backend ('hf' on GPU or 'mock' on CPU; unused for pure baseline_a2).",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B", help="HuggingFace model ID when --sensor-backend hf.")
    parser.add_argument("--max-seq-len", type=int, default=16384, help="Sensor max sequence length.")
    parser.add_argument(
        "--a4-modes",
        type=parse_a4_modes,
        default=("latched_trace", "structured_latch"),
        help="Comma-separated SFT prompt modes from (latched_trace, structured_latch, baseline_a2).",
    )
    parser.add_argument(
        "--gate-type",
        choices=("spectral", "lhopital"),
        default="spectral",
        help="Gate used to populate [LATCHED_TRACE_EVENTS] during SFT trajectory rollouts.",
    )
    parser.add_argument("--lhopital-threshold", type=float, default=1.65, help="Threshold when --gate-type lhopital.")
    parser.add_argument("--spectral-threshold", type=float, default=0.0, help="Logit threshold for SpectralLineGate.")
    parser.add_argument("--eps", type=float, default=0.50, help="L'Hopital stabilizer epsilon.")
    parser.add_argument("--ema-alpha", type=float, default=0.20, help="Winsorized causal EMA alpha.")
    parser.add_argument("--max-history-turns", type=int, default=12, help="Compact multi-turn history window.")
    parser.add_argument(
        "--no-incremental-kv",
        action="store_true",
        help="Disable BPE-safe incremental KV caching during dataset generation.",
    )
    parser.add_argument(
        "--skip-unlatched-silent-fog-episodes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip silent-fog episodes where the sensor failed to latch before the first probe (default: True).",
    )
    parser.add_argument(
        "--verify-kv-parity",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Run a 1-episode KV-vs-full parity check on the first calibration seed before rolling out (default: True for hf backend).",
    )
    parser.add_argument(
        "--kv-parity-tolerance",
        type=float,
        default=0.05,
        help="Max allowed abs mean_nll diff between incremental KV and full recompute (default: 0.05).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    manifest = build_stage2b1_sft_dataset(
        output_dir=args.output_dir,
        train_seed_start=args.train_seed_start,
        train_episodes=args.train_episodes,
        val_seed_start=args.val_seed_start,
        val_episodes=args.val_episodes,
        cal_seed_start=args.cal_seed_start,
        cal_episodes=args.cal_episodes,
        clear_ratio=args.clear_ratio,
        snr_levels=args.snr,
        max_steps=args.max_steps,
        sensor_backend=args.sensor_backend,
        model_id=args.model,
        max_seq_len=args.max_seq_len,
        a4_modes=args.a4_modes,
        gate_type=args.gate_type,
        lhopital_threshold=args.lhopital_threshold,
        spectral_threshold=args.spectral_threshold,
        eps=args.eps,
        ema_alpha=args.ema_alpha,
        max_history_turns=args.max_history_turns,
        use_incremental_kv=not args.no_incremental_kv,
        skip_unlatched_silent_fog_episodes=args.skip_unlatched_silent_fog_episodes,
        verify_kv_parity=args.verify_kv_parity,
        kv_parity_tolerance=args.kv_parity_tolerance,
    )
    tr = manifest["splits"]["train"]
    va = manifest["splits"]["val"]
    print(
        f"Stage 2B-1 SFT Dataset Built ({manifest['sensor_backend']} / {manifest['model']} | "
        f"gate={manifest['gate_type']} | KV={'on' if manifest['use_incremental_kv'] else 'off'})\n"
        f"  Train: {tr['episodes_kept']}/{tr['episodes_total']} eps kept "
        f"(skipped_unlatched_silent_fog={tr['skipped_unlatched_silent_fog_episodes']}, "
        f"{tr['oracle_pass_rate']*100:.0f}% Oracle pass), "
        f"{tr['examples_total']} examples, retention={tr['trace_line_retention_rate']*100:.2f}%, "
        f"fog_latched_before_probe={tr['foggy_latched_before_probe_rate']*100:.1f}%, "
        f"KV prefill saved={tr['kv_prefill_reduction_pct']:.1f}% "
        f"({tr['sensor_prefill_tokens']:,} vs {tr['sensor_full_recompute_equivalent_tokens']:,})\n"
        f"  Val:   {va['episodes_kept']}/{va['episodes_total']} eps kept "
        f"(skipped_unlatched_silent_fog={va['skipped_unlatched_silent_fog_episodes']}, "
        f"{va['oracle_pass_rate']*100:.0f}% Oracle pass), "
        f"{va['examples_total']} examples, retention={va['trace_line_retention_rate']*100:.2f}%, "
        f"fog_latched_before_probe={va['foggy_latched_before_probe_rate']*100:.1f}%, "
        f"KV prefill saved={va['kv_prefill_reduction_pct']:.1f}%\n"
        f"  Saved: {args.output_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
