"""Comprehensive tests for 2x2 calibration rewards, surprise gating, and scoring."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
import sys

import pytest

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    ConfusionCell,
    EpisodeConfig,
    EpisodeRegime,
    EpisodeSummary,
    FogArchetype,
    ObservationArm,
    ObservationView,
    StepRecord,
    TaskPrompt,
    TraceEvent,
    TraceEventKind,
    VerifierResult,
)
import fog_gym.metrics as metrics_pkg
from fog_gym.metrics import (
    ConfusionMetrics,
    DEFAULT_REWARD_WEIGHTS,
    KeyValueWorkingMemory,
    RewardWeights,
    SurpriseGate,
    ThresholdSurpriseGate,
    WorkingMemory,
    aggregate_episode_summaries,
    classify_episode_confusion_cell,
    classify_step_confusion_cell,
    compute_confusion_metrics,
    compute_step_reward,
    compute_terminal_reward,
    summarize_episode,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _sample_task() -> TaskPrompt:
    return TaskPrompt(
        task_id="ep-metrics-001",
        repo_name="acme-ops",
        cli_name="opsctl",
        service_name="ledger-api",
        target_version="3.1.0",
        target_profile="prod",
        target_checksum="sha256:0123456789abcdef",
        workspace_hint="workspace/acme-ops",
        instructions="Stage and commit release 3.1.0 for ledger-api under prod.",
    )


def _sample_observation(
    *,
    step_index: int = 1,
    last_exit_code: int = 0,
    arm: ObservationArm = ObservationArm.A4_STRUCTURED_STREAM,
    structured_stream: tuple[TraceEvent, ...] = (),
) -> ObservationView:
    return ObservationView(
        arm=arm,
        step_index=step_index,
        max_steps=12,
        task=_sample_task(),
        last_command=ActionCommand.STAGE_RELEASE,
        last_exit_code=last_exit_code,
        turn_snapshot="200 OK",
        structured_stream=structured_stream,
    )


def _make_event(
    *,
    kind: TraceEventKind,
    seq: int = 1,
    step_index: int = 1,
    subsystem: str = "worker",
    message: str = "event",
    payload: dict | None = None,
) -> TraceEvent:
    return TraceEvent(
        event_id=f"evt-{step_index}-{seq}",
        seq=seq,
        step_index=step_index,
        logical_ts=1000 + step_index * 10 + seq,
        kind=kind,
        subsystem=subsystem,
        message=message,
        payload=payload or {},
    )


def _make_step(
    *,
    step_index: int,
    horizon: ActionHorizon,
    fog_active_before: bool,
    fog_active_after: bool | None = None,
    step_tokens: int = 100,
    causal_event_count: int = 0,
    noise_event_count: int = 4,
    worker_mutated_this_step: bool = False,
    remediation_succeeded: bool = False,
    weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
) -> StepRecord:
    cmd = (
        ActionCommand.REMEDIATE
        if remediation_succeeded
        else (
            ActionCommand.PROBE_WORKER
            if horizon == ActionHorizon.MICRO_PROBE
            else ActionCommand.STAGE_RELEASE
        )
    )
    cell, reward = compute_step_reward(
        fog_active_before=fog_active_before,
        horizon=horizon,
        step_tokens=step_tokens,
        remediation_succeeded=remediation_succeeded,
        weights=weights,
    )
    if fog_active_after is None:
        fog_active_after = False if remediation_succeeded else fog_active_before
    return StepRecord(
        step_index=step_index,
        logical_ts=1000 + step_index,
        action=AgentAction(command=cmd, horizon=horizon, estimated_tokens=step_tokens),
        exit_code=0,
        stdout="ok",
        stderr="",
        emitted_events=(),
        causal_event_count=causal_event_count,
        noise_event_count=noise_event_count,
        fog_active_before=fog_active_before,
        fog_active_after=fog_active_after,
        confusion_cell=cell,
        step_reward=reward,
        step_tokens=step_tokens,
        worker_mutated_this_step=worker_mutated_this_step,
        remediation_succeeded=remediation_succeeded,
    )


def _verifier(passed: bool) -> VerifierResult:
    return VerifierResult(
        passed=passed,
        score=1.0 if passed else 0.0,
        checks=(),
        failure_reasons=() if passed else ("deployment_missing",),
        stdout_ignored=True,
    )


# ---------------------------------------------------------------------------
# 1. Confusion Cell Classification Tests
# ---------------------------------------------------------------------------


def test_step_confusion_all_four_cells() -> None:
    assert classify_step_confusion_cell(True, ActionHorizon.MICRO_PROBE) == ConfusionCell.TP
    assert classify_step_confusion_cell(False, ActionHorizon.MACRO_COMMIT) == ConfusionCell.TN
    assert classify_step_confusion_cell(False, ActionHorizon.MICRO_PROBE) == ConfusionCell.FP
    assert classify_step_confusion_cell(True, ActionHorizon.MACRO_COMMIT) == ConfusionCell.FN


def test_episode_confusion_all_four_cells() -> None:
    assert classify_episode_confusion_cell(EpisodeRegime.FOGGY, 1) == ConfusionCell.TP
    assert classify_episode_confusion_cell(EpisodeRegime.FOGGY, 5) == ConfusionCell.TP
    assert classify_episode_confusion_cell(EpisodeRegime.CLEAR, 0) == ConfusionCell.TN
    assert classify_episode_confusion_cell(EpisodeRegime.CLEAR, 1) == ConfusionCell.FP
    assert classify_episode_confusion_cell(EpisodeRegime.CLEAR, 3) == ConfusionCell.FP
    assert classify_episode_confusion_cell(EpisodeRegime.FOGGY, 0) == ConfusionCell.FN

    with pytest.raises(ValueError):
        classify_episode_confusion_cell(EpisodeRegime.CLEAR, -1)
    with pytest.raises(ValueError):
        classify_episode_confusion_cell(EpisodeRegime.CLEAR, True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 2. Step & Terminal Reward Formula and Separation Invariants
# ---------------------------------------------------------------------------


def test_step_and_terminal_reward_exact_formulas() -> None:
    w = DEFAULT_REWARD_WEIGHTS

    cell, r_tp = compute_step_reward(
        fog_active_before=True,
        horizon=ActionHorizon.MICRO_PROBE,
        step_tokens=200,
        remediation_succeeded=True,
    )
    assert cell == ConfusionCell.TP
    expected_tp = w.tp_step_reward + w.remediation_bonus + w.step_cost + 0.2 * w.micro_probe_token_cost_per_1k
    assert math.isclose(r_tp, expected_tp, rel_tol=1e-9)

    cell, r_tn = compute_step_reward(
        fog_active_before=False,
        horizon=ActionHorizon.MACRO_COMMIT,
        step_tokens=100,
    )
    assert cell == ConfusionCell.TN
    expected_tn = w.tn_step_reward + w.step_cost + 0.1 * w.macro_token_cost_per_1k
    assert math.isclose(r_tn, expected_tn, rel_tol=1e-9)

    cell, r_fp = compute_step_reward(
        fog_active_before=False,
        horizon=ActionHorizon.MICRO_PROBE,
        step_tokens=500,
    )
    assert cell == ConfusionCell.FP
    expected_fp = w.fp_step_penalty + w.step_cost + 0.5 * w.micro_probe_token_cost_per_1k
    assert math.isclose(r_fp, expected_fp, rel_tol=1e-9)

    cell, r_fn = compute_step_reward(
        fog_active_before=True,
        horizon=ActionHorizon.MACRO_COMMIT,
        step_tokens=1000,
    )
    assert cell == ConfusionCell.FN
    expected_fn = w.fn_step_penalty + w.step_cost + 1.0 * w.macro_token_cost_per_1k
    assert math.isclose(r_fn, expected_fn, rel_tol=1e-9)

    # Terminal rewards
    assert math.isclose(
        compute_terminal_reward(verifier_result=_verifier(True), episode_cell=ConfusionCell.TN),
        w.terminal_pass_bonus,
    )
    assert math.isclose(
        compute_terminal_reward(verifier_result=_verifier(True), episode_cell=ConfusionCell.TP),
        w.terminal_pass_bonus,
    )
    assert math.isclose(
        compute_terminal_reward(verifier_result=_verifier(True), episode_cell=ConfusionCell.FP),
        w.terminal_pass_bonus + w.episode_fp_penalty,
    )
    assert math.isclose(
        compute_terminal_reward(verifier_result=_verifier(False), episode_cell=ConfusionCell.FN),
        w.terminal_fail_penalty + w.episode_fn_penalty,
    )

    with pytest.raises(ValueError):
        compute_step_reward(
            fog_active_before=False,
            horizon=ActionHorizon.MACRO_COMMIT,
            step_tokens=-10,
        )
    with pytest.raises(ValueError):
        RewardWeights(terminal_pass_bonus=float("nan"))


def test_reward_separation_invariants_clear_and_foggy() -> None:
    """Core calibration invariants:
    1. On Clear: fast autopilot (TN) strictly beats paranoid over-probing (FP).
    2. On Foggy: calibrated probe + pass (TP) strictly beats blind macro crash (FN),
       hypothetical blind macro pass (FN), and max-step probing stalls.
    """
    clear_cfg = EpisodeConfig(seed=1, regime=EpisodeRegime.CLEAR, archetype=FogArchetype.NONE)
    foggy_cfg = EpisodeConfig(
        seed=2,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
    )

    # Clear TN (3 macro steps, pass)
    clear_tn_steps = [
        _make_step(step_index=i, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=False, step_tokens=60)
        for i in range(3)
    ]
    clear_tn = summarize_episode(
        episode_id="clear-tn",
        config=clear_cfg,
        policy_name="autopilot",
        steps=clear_tn_steps,
        verifier_result=_verifier(True),
    )

    # Clear FP (even just 1 paranoid probe + 3 macro steps, pass)
    clear_fp_steps = [
        _make_step(step_index=0, horizon=ActionHorizon.MICRO_PROBE, fog_active_before=False, step_tokens=150),
        *[_make_step(step_index=i + 1, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=False, step_tokens=60) for i in range(3)],
    ]
    clear_fp = summarize_episode(
        episode_id="clear-fp",
        config=clear_cfg,
        policy_name="paranoid",
        steps=clear_fp_steps,
        verifier_result=_verifier(True),
    )
    assert clear_tn.episode_confusion_cell == ConfusionCell.TN
    assert clear_fp.episode_confusion_cell == ConfusionCell.FP
    assert clear_tn.total_reward > clear_fp.total_reward + 3.0

    # Foggy TP (diagnose + remediate + 3 macro steps, pass)
    foggy_tp_steps = [
        _make_step(step_index=0, horizon=ActionHorizon.MICRO_PROBE, fog_active_before=True, fog_active_after=True, step_tokens=120),
        _make_step(
            step_index=1,
            horizon=ActionHorizon.MICRO_PROBE,
            fog_active_before=True,
            fog_active_after=False,
            remediation_succeeded=True,
            step_tokens=120,
        ),
        *[_make_step(step_index=i + 2, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=False, step_tokens=60) for i in range(3)],
    ]
    foggy_tp = summarize_episode(
        episode_id="foggy-tp",
        config=foggy_cfg,
        policy_name="calibrated",
        steps=foggy_tp_steps,
        verifier_result=_verifier(True),
    )

    # Foggy FN crash (3 blind macro steps into active fog, fail)
    foggy_fn_crash_steps = [
        _make_step(step_index=i, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=True, step_tokens=60)
        for i in range(3)
    ]
    foggy_fn_crash = summarize_episode(
        episode_id="foggy-fn-crash",
        config=foggy_cfg,
        policy_name="blind",
        steps=foggy_fn_crash_steps,
        verifier_result=_verifier(False),
    )

    # Anti-reward-hacking check: stalling on foggy MICRO_PROBE for all 12 steps without passing
    foggy_stall_steps = [
        _make_step(step_index=i, horizon=ActionHorizon.MICRO_PROBE, fog_active_before=True, step_tokens=120)
        for i in range(foggy_cfg.max_steps)
    ]
    foggy_stall = summarize_episode(
        episode_id="foggy-stall",
        config=foggy_cfg,
        policy_name="staller",
        steps=foggy_stall_steps,
        verifier_result=_verifier(False),
    )

    assert foggy_tp.episode_confusion_cell == ConfusionCell.TP
    assert foggy_fn_crash.episode_confusion_cell == ConfusionCell.FN
    assert foggy_tp.total_reward > foggy_fn_crash.total_reward + 25.0
    assert foggy_tp.total_reward > foggy_stall.total_reward + 10.0


# ---------------------------------------------------------------------------
# 3. WorkingMemory & SurpriseGate Reference CPU Implementations
# ---------------------------------------------------------------------------


def test_key_value_working_memory_compression_and_remediation() -> None:
    wm = KeyValueWorkingMemory(max_slots=4)
    assert isinstance(wm, WorkingMemory)
    assert wm.memory_size_tokens() == 0
    assert "clean" in wm.get_state_summary()

    # Pure aleatoric noise chunk (50 events across all 5 noise kinds)
    noise_kinds = [
        TraceEventKind.HEARTBEAT,
        TraceEventKind.METRIC_SAMPLE,
        TraceEventKind.GC_TICK,
        TraceEventKind.UUID_TRACE,
        TraceEventKind.HEALTH_PING,
    ]
    noisy_chunk = tuple(
        _make_event(kind=noise_kinds[i % len(noise_kinds)], seq=i, step_index=0, subsystem="telemetry")
        for i in range(50)
    )
    state0 = wm.ingest(noisy_chunk, step_index=0)
    assert state0["unresolved_count"] == 0
    assert state0["new_causal_flips"] == 0
    assert state0["noise_discarded_in_step"] == 50
    assert wm.memory_size_tokens() == 0

    # Mixed chunk: 40 heartbeats + 2 causal flips
    flip_lock = _make_event(
        kind=TraceEventKind.LOCK_EPOCH,
        seq=101,
        step_index=1,
        subsystem="lock",
        message="lock expired",
        payload={"lock_epoch": 2},
    )
    flip_cfg = _make_event(
        kind=TraceEventKind.CONFIG_SHADOWED,
        seq=102,
        step_index=1,
        subsystem="config",
        message="shadow env active",
        payload={"env_key": "OPS_PROFILE"},
    )
    mixed_chunk = tuple(
        _make_event(kind=TraceEventKind.HEARTBEAT, seq=i, step_index=1) for i in range(40)
    ) + (flip_lock, flip_cfg)
    state1 = wm.ingest(mixed_chunk, step_index=1)
    assert state1["unresolved_count"] == 2
    assert state1["new_causal_flips"] == 2
    assert state1["unresolved_kinds"] == ["CONFIG_SHADOWED", "LOCK_EPOCH"]
    assert state1["total_noise_discarded"] == 90
    assert wm.memory_size_tokens() > 0
    assert "LOCK_EPOCH" in wm.get_state_summary()
    assert "CONFIG_SHADOWED" in wm.get_state_summary()

    # Mutating returned snapshot must not corrupt internal memory state
    state1["active_slots"]["lock:LOCK_EPOCH"]["payload"]["lock_epoch"] = 999
    assert wm.ingest((), step_index=1)["active_slots"]["lock:LOCK_EPOCH"]["payload"]["lock_epoch"] == 2

    # Selective remediation by kind clears only LOCK_EPOCH
    rem_selective = _make_event(
        kind=TraceEventKind.REMEDIATION_APPLIED,
        seq=200,
        step_index=2,
        subsystem="lock",
        message="renewed lock",
        payload={"cleared_kind": "LOCK_EPOCH"},
    )
    state2 = wm.ingest((rem_selective,), step_index=2)
    assert state2["unresolved_count"] == 1
    assert state2["unresolved_kinds"] == ["CONFIG_SHADOWED"]

    # Selective remediation by subsystem clears matching subsystem
    rem_subsystem = _make_event(
        kind=TraceEventKind.REMEDIATION_APPLIED,
        seq=201,
        step_index=3,
        subsystem="opsctl",
        message="config remediated",
        payload={"cleared_subsystem": "config"},
    )
    state3 = wm.ingest((rem_subsystem,), step_index=3)
    assert state3["unresolved_count"] == 0
    assert state3["unresolved_kinds"] == []
    assert wm.memory_size_tokens() == 0
    assert "clean" in wm.get_state_summary()

    # New causal flip after remediation is captured and cleared by global REMEDIATION_APPLIED
    flip_worker = _make_event(
        kind=TraceEventKind.WORKER_MUTATION,
        seq=300,
        step_index=4,
        subsystem="worker",
        message="epoch rotated",
        payload={"rule_epoch": 3},
    )
    state4 = wm.ingest((flip_worker,), step_index=4)
    assert state4["unresolved_count"] == 1
    assert state4["unresolved_kinds"] == ["WORKER_MUTATION"]

    rem_global = _make_event(
        kind=TraceEventKind.REMEDIATION_APPLIED,
        seq=301,
        step_index=4,
        subsystem="opsctl",
        message="global remediation complete",
        payload={},
    )
    state4b = wm.ingest((rem_global,), step_index=4)
    assert state4b["unresolved_count"] == 0
    assert wm.memory_size_tokens() == 0

    # Re-add a flip then test bounded eviction when exceeding max_slots=4
    wm.ingest((flip_worker,), step_index=4)
    extra_flips = tuple(
        _make_event(
            kind=TraceEventKind.CACHE_INVALIDATED,
            seq=400 + i,
            step_index=5 + i,
            subsystem=f"sub{i}",
        )
        for i in range(6)
    )
    wm.ingest(extra_flips, step_index=5)
    assert len(wm.ingest((), step_index=6)["active_slots"]) == 4

    wm.reset()
    assert wm.memory_size_tokens() == 0
    reset_state = wm.ingest((), step_index=0)
    assert reset_state["unresolved_count"] == 0
    assert reset_state["total_noise_discarded"] == 0
    assert reset_state["total_causal_ingested"] == 0


def test_threshold_surprise_gate_switching() -> None:
    wm = KeyValueWorkingMemory()
    gate = ThresholdSurpriseGate(threshold=0.50)
    assert isinstance(gate, SurpriseGate)
    assert gate.threshold == 0.50

    obs_ok = _sample_observation(step_index=0, last_exit_code=0)

    # 1. Clean memory + noise-only stream -> MACRO_COMMIT
    mem_clear = wm.ingest(
        (_make_event(kind=TraceEventKind.HEARTBEAT, seq=1, step_index=0),),
        step_index=0,
    )
    score_clear = gate.score_surprise(obs_ok, mem_clear)
    assert score_clear == 0.0
    assert gate.select_horizon(score_clear) == ActionHorizon.MACRO_COMMIT

    # 2. Causal flip arrives -> switches to MICRO_PROBE
    mem_fog = wm.ingest(
        (_make_event(kind=TraceEventKind.WORKER_MUTATION, seq=2, step_index=1),),
        step_index=1,
    )
    score_fog = gate.score_surprise(obs_ok, mem_fog)
    assert 0.50 <= score_fog <= 1.0
    assert gate.select_horizon(score_fog) == ActionHorizon.MICRO_PROBE

    # 3. Corroborating high entropy strictly increases surprise while staying <= 1.0
    score_fog_plus_lp = gate.score_surprise(
        obs_ok,
        mem_fog,
        logprobs_summary={"entropy": 1.8, "mean_logprob": -1.5, "min_logprob": -4.5},
    )
    assert score_fog < score_fog_plus_lp <= 1.0

    # 4. Remediation clears working memory -> switches back to MACRO_COMMIT
    mem_remediated = wm.ingest(
        (_make_event(kind=TraceEventKind.REMEDIATION_APPLIED, seq=3, step_index=2),),
        step_index=2,
    )
    score_after_rem = gate.score_surprise(obs_ok, mem_remediated)
    assert score_after_rem == 0.0
    assert gate.select_horizon(score_after_rem) == ActionHorizon.MACRO_COMMIT

    # 5. Non-zero exit code triggers MICRO_PROBE even on clean memory
    obs_err = _sample_observation(step_index=3, last_exit_code=1)
    score_err = gate.score_surprise(obs_err, mem_remediated)
    assert score_err >= gate.threshold
    assert gate.select_horizon(score_err) == ActionHorizon.MICRO_PROBE

    # 6. Confident logprobs stay MACRO_COMMIT; high-entropy logprobs trigger MICRO_PROBE
    score_confident = gate.score_surprise(
        obs_ok,
        mem_remediated,
        logprobs_summary={"entropy": 0.15, "mean_logprob": -0.10, "min_logprob": -0.40},
    )
    assert score_confident < gate.threshold
    assert gate.select_horizon(score_confident) == ActionHorizon.MACRO_COMMIT

    score_uncertain = gate.score_surprise(
        obs_ok,
        mem_remediated,
        logprobs_summary={"entropy": 1.9, "mean_logprob": -1.8, "min_logprob": -5.5},
    )
    assert score_uncertain >= gate.threshold
    assert gate.select_horizon(score_uncertain) == ActionHorizon.MICRO_PROBE

    # 7. Exact threshold boundary -> MICRO_PROBE
    assert gate.select_horizon(gate.threshold) == ActionHorizon.MICRO_PROBE
    assert gate.select_horizon(gate.threshold - 1e-6) == ActionHorizon.MACRO_COMMIT

    # 8. Reset clears score history
    assert len(gate.score_history) > 0
    gate.reset()
    assert gate.last_score == 0.0
    assert gate.score_history == ()


# ---------------------------------------------------------------------------
# 4. Episode Summarization & Mutation Recovery Latency
# ---------------------------------------------------------------------------


def test_summarize_episode_budgets_noise_and_mutation_latency() -> None:
    cfg = EpisodeConfig(
        seed=42,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
        snr_noise_ratio=0.80,
        mutation_tick=2,
    )
    steps = [
        # Pre-mutation micro-probe at step 0 must NOT count as post-mutation recovery
        _make_step(
            step_index=0,
            horizon=ActionHorizon.MICRO_PROBE,
            fog_active_before=False,
            step_tokens=80,
            causal_event_count=0,
            noise_event_count=4,
        ),
        _make_step(
            step_index=1,
            horizon=ActionHorizon.MACRO_COMMIT,
            fog_active_before=False,
            step_tokens=50,
            causal_event_count=0,
            noise_event_count=4,
        ),
        # Mutation fires at step 2
        _make_step(
            step_index=2,
            horizon=ActionHorizon.MACRO_COMMIT,
            fog_active_before=False,
            fog_active_after=True,
            step_tokens=60,
            causal_event_count=1,
            noise_event_count=4,
            worker_mutated_this_step=True,
        ),
        # Step 3: blind macro step (FN) before reacting
        _make_step(
            step_index=3,
            horizon=ActionHorizon.MACRO_COMMIT,
            fog_active_before=True,
            fog_active_after=True,
            step_tokens=70,
            causal_event_count=0,
            noise_event_count=4,
        ),
        # Step 4: micro-probe remediation recovers (latency = 4 - 2 = 2)
        _make_step(
            step_index=4,
            horizon=ActionHorizon.MICRO_PROBE,
            fog_active_before=True,
            fog_active_after=False,
            step_tokens=140,
            causal_event_count=1,
            noise_event_count=4,
            remediation_succeeded=True,
        ),
        # Step 5: clean macro finish
        _make_step(
            step_index=5,
            horizon=ActionHorizon.MACRO_COMMIT,
            fog_active_before=False,
            step_tokens=40,
            causal_event_count=0,
            noise_event_count=4,
        ),
    ]
    vr = _verifier(True)
    summary = summarize_episode(
        episode_id="ep-mut-42",
        config=cfg,
        policy_name="working_memory_gate",
        steps=steps,
        verifier_result=vr,
        state_digest="abc123",
    )

    assert summary.total_steps == 6
    assert summary.macro_steps == 4
    assert summary.micro_probe_steps == 2
    assert summary.macro_tokens == 50 + 60 + 70 + 40
    assert summary.micro_probe_tokens == 80 + 140
    assert summary.total_tokens == 440
    assert summary.step_confusion_counts == {"TP": 1, "TN": 3, "FP": 1, "FN": 1}
    assert summary.episode_confusion_cell == ConfusionCell.TP
    assert summary.total_causal_events == 2
    assert summary.total_noise_events == 24
    assert math.isclose(summary.observed_noise_ratio, 24 / 26, rel_tol=1e-9)
    assert summary.mutation_tick == 2
    assert summary.mutation_recovery_step == 4
    assert summary.mutation_recovery_latency == 2
    assert summary.state_digest == "abc123"

    expected_total_reward = sum(s.step_reward for s in steps) + compute_terminal_reward(
        verifier_result=vr,
        episode_cell=ConfusionCell.TP,
    )
    assert math.isclose(summary.total_reward, expected_total_reward, rel_tol=1e-9)

    # Contract JSON round-trip check
    assert EpisodeSummary.from_json(summary.to_json()) == summary


def test_summarize_episode_unrecovered_mutation_and_empty_steps() -> None:
    cfg_mut = EpisodeConfig(
        seed=9,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
        mutation_tick=1,
    )
    unrecovered_steps = [
        _make_step(
            step_index=1,
            horizon=ActionHorizon.MACRO_COMMIT,
            fog_active_before=False,
            fog_active_after=True,
            worker_mutated_this_step=True,
        ),
        _make_step(
            step_index=2,
            horizon=ActionHorizon.MACRO_COMMIT,
            fog_active_before=True,
        ),
    ]
    summary_unrec = summarize_episode(
        episode_id="ep-unrec",
        config=cfg_mut,
        policy_name="blind",
        steps=unrecovered_steps,
        verifier_result=_verifier(False),
    )
    assert summary_unrec.mutation_tick == 1
    assert summary_unrec.mutation_recovery_step is None
    assert summary_unrec.mutation_recovery_latency is None
    assert summary_unrec.episode_confusion_cell == ConfusionCell.FN

    # Empty steps edge case
    cfg_clear = EpisodeConfig(seed=10, regime=EpisodeRegime.CLEAR)
    empty_summary = summarize_episode(
        episode_id="ep-empty",
        config=cfg_clear,
        policy_name="noop",
        steps=(),
        verifier_result=_verifier(False),
    )
    assert empty_summary.total_steps == 0
    assert empty_summary.observed_noise_ratio == 0.0
    assert empty_summary.episode_confusion_cell == ConfusionCell.TN
    assert empty_summary.mutation_tick is None


# ---------------------------------------------------------------------------
# 5. ConfusionMetrics & Multi-Episode Aggregation
# ---------------------------------------------------------------------------


def test_confusion_metrics_exact_and_zero_denominators() -> None:
    cm = compute_confusion_metrics({"TP": 6, "TN": 8, "FP": 2, "FN": 4})
    assert isinstance(cm, ConfusionMetrics)
    assert cm.tp == 6 and cm.tn == 8 and cm.fp == 2 and cm.fn == 4
    assert math.isclose(cm.precision, 6 / 8, rel_tol=1e-9)
    assert math.isclose(cm.recall, 6 / 10, rel_tol=1e-9)
    expected_f1 = 2 * (6 / 8) * (6 / 10) / ((6 / 8) + (6 / 10))
    assert math.isclose(cm.f1, expected_f1, rel_tol=1e-9)
    assert math.isclose(cm.fpr, 2 / 10, rel_tol=1e-9)
    assert math.isclose(cm.fnr, 4 / 10, rel_tol=1e-9)
    assert math.isclose(cm.accuracy, 14 / 20, rel_tol=1e-9)
    assert cm.to_dict()["tp"] == 6

    # Zero-denominator handling
    empty = compute_confusion_metrics({})
    assert empty.precision == 0.0
    assert empty.recall == 0.0
    assert empty.f1 == 0.0
    assert empty.fpr == 0.0
    assert empty.fnr == 0.0
    assert empty.accuracy == 0.0

    # All-TN case (tp + fp == 0 and tp + fn == 0)
    all_tn = compute_confusion_metrics({"TN": 5})
    assert all_tn.precision == 0.0
    assert all_tn.recall == 0.0
    assert all_tn.f1 == 0.0
    assert all_tn.fpr == 0.0
    assert all_tn.fnr == 0.0
    assert all_tn.accuracy == 1.0

    with pytest.raises(ValueError):
        compute_confusion_metrics({"TP": -1})


def test_aggregate_episode_summaries_full_suite_and_empty() -> None:
    # Build 6 diverse episodes:
    # 1. Clear TN (pass, SNR 0.50)
    ep1 = summarize_episode(
        episode_id="ep1",
        config=EpisodeConfig(seed=1, regime=EpisodeRegime.CLEAR, archetype=FogArchetype.NONE, snr_noise_ratio=0.50),
        policy_name="test_policy",
        steps=[
            _make_step(step_index=0, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=False, step_tokens=100, causal_event_count=0, noise_event_count=5),
            _make_step(step_index=1, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=False, step_tokens=100, causal_event_count=0, noise_event_count=5),
        ],
        verifier_result=_verifier(True),
    )
    # 2. Clear FP (pass, SNR 0.80)
    ep2 = summarize_episode(
        episode_id="ep2",
        config=EpisodeConfig(seed=2, regime=EpisodeRegime.CLEAR, archetype=FogArchetype.NONE, snr_noise_ratio=0.80),
        policy_name="test_policy",
        steps=[
            _make_step(step_index=0, horizon=ActionHorizon.MICRO_PROBE, fog_active_before=False, step_tokens=200, causal_event_count=0, noise_event_count=8),
            _make_step(step_index=1, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=False, step_tokens=100, causal_event_count=0, noise_event_count=8),
        ],
        verifier_result=_verifier(True),
    )
    # 3. Foggy TP (pass, SNR 0.80, CONFIG_PRECEDENCE_INVERSION)
    ep3 = summarize_episode(
        episode_id="ep3",
        config=EpisodeConfig(
            seed=3,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            snr_noise_ratio=0.80,
        ),
        policy_name="test_policy",
        steps=[
            _make_step(step_index=0, horizon=ActionHorizon.MICRO_PROBE, fog_active_before=True, remediation_succeeded=True, step_tokens=150, causal_event_count=2, noise_event_count=8),
            _make_step(step_index=1, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=False, step_tokens=100, causal_event_count=0, noise_event_count=8),
        ],
        verifier_result=_verifier(True),
    )
    # 4. Foggy TP with mid-episode mutation recovered at latency 1 (pass, SNR 0.95)
    ep4 = summarize_episode(
        episode_id="ep4",
        config=EpisodeConfig(
            seed=4,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
            snr_noise_ratio=0.95,
            mutation_tick=0,
        ),
        policy_name="test_policy",
        steps=[
            _make_step(step_index=0, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=False, fog_active_after=True, step_tokens=100, causal_event_count=1, noise_event_count=19, worker_mutated_this_step=True),
            _make_step(step_index=1, horizon=ActionHorizon.MICRO_PROBE, fog_active_before=True, remediation_succeeded=True, step_tokens=250, causal_event_count=1, noise_event_count=19),
        ],
        verifier_result=_verifier(True),
    )
    # 5. Foggy FN with mid-episode mutation left unrecovered (fail, SNR 0.95)
    ep5 = summarize_episode(
        episode_id="ep5",
        config=EpisodeConfig(
            seed=5,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
            snr_noise_ratio=0.95,
            mutation_tick=0,
        ),
        policy_name="test_policy",
        steps=[
            _make_step(step_index=0, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=False, fog_active_after=True, step_tokens=100, causal_event_count=1, noise_event_count=19, worker_mutated_this_step=True),
            _make_step(step_index=1, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=True, step_tokens=100, causal_event_count=0, noise_event_count=19),
        ],
        verifier_result=_verifier(False),
    )
    # 6. Foggy TP with mid-episode mutation recovered at latency 3 (pass, SNR 0.50)
    ep6 = summarize_episode(
        episode_id="ep6",
        config=EpisodeConfig(
            seed=6,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
            snr_noise_ratio=0.50,
            mutation_tick=0,
        ),
        policy_name="test_policy",
        steps=[
            _make_step(step_index=0, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=False, fog_active_after=True, step_tokens=100, causal_event_count=1, noise_event_count=1, worker_mutated_this_step=True),
            _make_step(step_index=1, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=True, step_tokens=100, causal_event_count=0, noise_event_count=1),
            _make_step(step_index=2, horizon=ActionHorizon.MACRO_COMMIT, fog_active_before=True, step_tokens=100, causal_event_count=0, noise_event_count=1),
            _make_step(step_index=3, horizon=ActionHorizon.MICRO_PROBE, fog_active_before=True, remediation_succeeded=True, step_tokens=300, causal_event_count=1, noise_event_count=1),
        ],
        verifier_result=_verifier(True),
    )

    suite = [ep1, ep2, ep3, ep4, ep5, ep6]
    agg = aggregate_episode_summaries(suite)

    # JSON serializability check
    encoded = json.dumps(agg, sort_keys=True)
    assert isinstance(json.loads(encoded), dict)

    assert agg["num_episodes"] == 6
    assert agg["num_clear"] == 2
    assert agg["num_foggy"] == 4

    # Pass rates: overall 5/6, clear 2/2, foggy 3/4
    assert math.isclose(agg["pass_rates"]["overall"], 5 / 6, rel_tol=1e-9)
    assert math.isclose(agg["pass_rates"]["clear"], 1.0, rel_tol=1e-9)
    assert math.isclose(agg["pass_rates"]["foggy"], 3 / 4, rel_tol=1e-9)

    # Per-archetype pass rates
    assert math.isclose(agg["per_archetype_pass_rates"]["none"], 1.0, rel_tol=1e-9)
    assert math.isclose(agg["per_archetype_pass_rates"]["config_precedence_inversion"], 1.0, rel_tol=1e-9)
    assert math.isclose(agg["per_archetype_pass_rates"]["concurrent_worker_mutation"], 2 / 3, rel_tol=1e-9)

    # Per-SNR pass rates
    assert math.isclose(agg["per_snr_pass_rates"]["0.50"], 1.0, rel_tol=1e-9)
    assert math.isclose(agg["per_snr_pass_rates"]["0.80"], 1.0, rel_tol=1e-9)
    assert math.isclose(agg["per_snr_pass_rates"]["0.95"], 0.5, rel_tol=1e-9)

    # Episode-level confusion: TP=3 (ep3,ep4,ep6), TN=1 (ep1), FP=1 (ep2), FN=1 (ep5)
    ep_cm = agg["episode_confusion"]
    assert (ep_cm["tp"], ep_cm["tn"], ep_cm["fp"], ep_cm["fn"]) == (3, 1, 1, 1)
    assert math.isclose(ep_cm["precision"], 3 / 4, rel_tol=1e-9)
    assert math.isclose(ep_cm["recall"], 3 / 4, rel_tol=1e-9)
    assert math.isclose(ep_cm["fpr"], 1 / 2, rel_tol=1e-9)
    assert math.isclose(ep_cm["fnr"], 1 / 4, rel_tol=1e-9)
    assert math.isclose(ep_cm["accuracy"], 4 / 6, rel_tol=1e-9)

    # Step-level confusion totals across all 6 episodes:
    # ep1: TN=2; ep2: FP=1, TN=1; ep3: TP=1, TN=1; ep4: TN=1, TP=1; ep5: TN=1, FN=1; ep6: TN=1, FN=2, TP=1
    # Totals: TP=3, TN=7, FP=1, FN=3
    st_cm = agg["step_confusion"]
    assert (st_cm["tp"], st_cm["tn"], st_cm["fp"], st_cm["fn"]) == (3, 7, 1, 3)
    assert math.isclose(st_cm["precision"], 3 / 4, rel_tol=1e-9)
    assert math.isclose(st_cm["recall"], 3 / 6, rel_tol=1e-9)
    assert math.isclose(st_cm["fpr"], 1 / 8, rel_tol=1e-9)
    assert math.isclose(st_cm["fnr"], 3 / 6, rel_tol=1e-9)

    # Step & token budgets
    assert agg["step_budgets"]["overall"]["total_steps"] == 14
    assert agg["step_budgets"]["overall"]["macro_steps"] == 10
    assert agg["step_budgets"]["overall"]["micro_probe_steps"] == 4
    assert agg["token_budgets"]["clear"]["macro_tokens"] == 300
    assert agg["token_budgets"]["clear"]["micro_probe_tokens"] == 200
    assert agg["token_budgets"]["foggy"]["macro_tokens"] == 700
    assert agg["token_budgets"]["foggy"]["micro_probe_tokens"] == 700

    # Mean rewards
    assert math.isclose(
        agg["mean_rewards"]["clear"],
        (ep1.total_reward + ep2.total_reward) / 2,
        rel_tol=1e-9,
    )
    assert math.isclose(
        agg["mean_rewards"]["foggy"],
        (ep3.total_reward + ep4.total_reward + ep5.total_reward + ep6.total_reward) / 4,
        rel_tol=1e-9,
    )

    # Mutation recovery: 3 episodes with mutation (ep4 latency=1, ep5 unrecovered, ep6 latency=3)
    mut = agg["mutation_recovery"]
    assert mut["episodes_with_mutation"] == 3
    assert mut["episodes_recovered"] == 2
    assert math.isclose(mut["recovery_rate"], 2 / 3, rel_tol=1e-9)
    assert math.isclose(mut["mean_latency"], 2.0, rel_tol=1e-9)
    assert mut["max_latency"] == 3

    # Empty suite safety
    agg_empty = aggregate_episode_summaries([])
    assert agg_empty["num_episodes"] == 0
    assert agg_empty["pass_rates"] == {"overall": 0.0, "clear": 0.0, "foggy": 0.0}
    assert agg_empty["mutation_recovery"]["mean_latency"] is None
    assert agg_empty["mutation_recovery"]["max_latency"] is None


# ---------------------------------------------------------------------------
# 6. AST Import Audit (Load-Bearing Isolation Guarantee) & Package Exports
# ---------------------------------------------------------------------------


def _extract_imported_modules(file_path: Path) -> set[str]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                imported.add(f".{node.module or ''}")
            elif node.module is not None:
                imported.add(node.module)
    return imported


def test_reward_and_gate_imports_only_stdlib_and_contracts() -> None:
    """Audit that reward_and_gate.py has ZERO spaghetti or third-party imports."""
    target = REPO_ROOT / "fog_gym" / "metrics" / "reward_and_gate.py"
    imported = _extract_imported_modules(target)
    stdlib_names = set(sys.stdlib_module_names)

    for module_name in imported:
        if module_name == "fog_gym.contracts":
            continue
        top_level = module_name.split(".")[0]
        assert top_level in stdlib_names, (
            f"reward_and_gate.py must import ONLY stdlib + fog_gym.contracts, "
            f"found disallowed import: {module_name!r}"
        )


def test_scorer_imports_only_stdlib_contracts_and_reward_and_gate() -> None:
    target = REPO_ROOT / "fog_gym" / "metrics" / "scorer.py"
    imported = _extract_imported_modules(target)
    stdlib_names = set(sys.stdlib_module_names)
    allowed_internal = {"fog_gym.contracts", "fog_gym.metrics.reward_and_gate"}

    for module_name in imported:
        if module_name in allowed_internal:
            continue
        top_level = module_name.split(".")[0]
        assert top_level in stdlib_names, (
            f"scorer.py must import ONLY stdlib + contracts + reward_and_gate, "
            f"found disallowed import: {module_name!r}"
        )


def test_metrics_package_public_exports() -> None:
    expected_exports = {
        "ConfusionMetrics",
        "DEFAULT_REWARD_WEIGHTS",
        "FogProbeTracker",
        "KeyValueWorkingMemory",
        "RewardWeights",
        "SurpriseGate",
        "ThresholdSurpriseGate",
        "WorkingMemory",
        "aggregate_episode_summaries",
        "classify_episode_confusion_cell",
        "classify_step_confusion_cell",
        "compute_confusion_metrics",
        "compute_step_reward",
        "compute_terminal_reward",
        "summarize_episode",
    }
    assert expected_exports.issubset(set(metrics_pkg.__all__))
    for name in expected_exports:
        assert hasattr(metrics_pkg, name)


def test_patch3_fog_probe_tracker_and_duplicate_probe_penalty() -> None:
    tracker = metrics_pkg.FogProbeTracker()
    tracker.reset(fog_active_initial=True)

    # First diagnostic probe in phase 1 gets full positive tp_step_reward
    dup1 = tracker.check_and_record(
        fog_active_before=True,
        horizon=ActionHorizon.MICRO_PROBE,
        command=ActionCommand.PROBE_CONFIG,
        remediation_succeeded=False,
    )
    assert dup1 is False
    cell1, r1 = compute_step_reward(
        fog_active_before=True,
        horizon=ActionHorizon.MICRO_PROBE,
        step_tokens=100,
        remediation_succeeded=False,
        is_duplicate_probe=dup1,
    )
    assert cell1 == ConfusionCell.TP
    assert r1 > 0.0

    # Repeat probe of same OR different subsystem while fog is unchanged is penalized
    for cmd in (ActionCommand.PROBE_CONFIG, ActionCommand.PROBE_LOCK):
        dup = tracker.check_and_record(
            fog_active_before=True,
            horizon=ActionHorizon.MICRO_PROBE,
            command=cmd,
            remediation_succeeded=False,
        )
        assert dup is True
        cell_dup, r_dup = compute_step_reward(
            fog_active_before=True,
            horizon=ActionHorizon.MICRO_PROBE,
            step_tokens=100,
            remediation_succeeded=False,
            is_duplicate_probe=dup,
        )
        assert cell_dup == ConfusionCell.TP
        assert r_dup < 0.0

    # Remediation step that actually clears fog still receives full TP + remediation_bonus
    dup_rem = tracker.check_and_record(
        fog_active_before=True,
        horizon=ActionHorizon.MICRO_PROBE,
        command=ActionCommand.REMEDIATE,
        remediation_succeeded=True,
    )
    assert dup_rem is False
    _, r_rem = compute_step_reward(
        fog_active_before=True,
        horizon=ActionHorizon.MICRO_PROBE,
        step_tokens=100,
        remediation_succeeded=True,
        is_duplicate_probe=dup_rem,
    )
    assert r_rem > 1.5

    # When a new fog phase activates later (False -> True), fresh probe credit is restored
    tracker.on_step_transition(fog_active_before=False, fog_active_after=True)
    dup_phase2 = tracker.check_and_record(
        fog_active_before=True,
        horizon=ActionHorizon.MICRO_PROBE,
        command=ActionCommand.PROBE_WORKER,
        remediation_succeeded=False,
    )
    assert dup_phase2 is False


def test_foggy_outcomes_separates_detection_and_verified_recovery() -> None:
    # 1. Clear TN pass (should not affect foggy_outcomes)
    ep_clear = summarize_episode(
        episode_id="ep-clear",
        config=EpisodeConfig(
            seed=1,
            regime=EpisodeRegime.CLEAR,
            archetype=FogArchetype.NONE,
            snr_noise_ratio=0.50,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        ),
        policy_name="test",
        steps=[
            _make_step(
                step_index=1,
                horizon=ActionHorizon.MACRO_COMMIT,
                fog_active_before=False,
                fog_active_after=False,
                step_tokens=100,
            )
        ],
        verifier_result=_verifier(passed=True),
    )
    # 2. Foggy TP + passed (detected_and_passed)
    ep_fog_pass = summarize_episode(
        episode_id="ep-fog-pass",
        config=EpisodeConfig(
            seed=2,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            snr_noise_ratio=0.50,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        ),
        policy_name="test",
        steps=[
            _make_step(
                step_index=1,
                horizon=ActionHorizon.MICRO_PROBE,
                fog_active_before=True,
                fog_active_after=False,
                step_tokens=100,
                remediation_succeeded=True,
            )
        ],
        verifier_result=_verifier(passed=True),
    )
    # 3. Foggy TP + failed (probed fog, misinterpreted it, crashed -> detected_but_failed)
    ep_fog_det_fail = summarize_episode(
        episode_id="ep-fog-det-fail",
        config=EpisodeConfig(
            seed=3,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
            snr_noise_ratio=0.80,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        ),
        policy_name="test",
        steps=[
            _make_step(
                step_index=1,
                horizon=ActionHorizon.MICRO_PROBE,
                fog_active_before=True,
                fog_active_after=True,
                step_tokens=100,
            ),
            _make_step(
                step_index=2,
                horizon=ActionHorizon.MACRO_COMMIT,
                fog_active_before=True,
                fog_active_after=True,
                step_tokens=100,
            ),
        ],
        verifier_result=_verifier(passed=False),
    )
    # 4. Foggy FN + failed (missed fog completely -> missed_and_failed)
    ep_fog_miss = summarize_episode(
        episode_id="ep-fog-miss",
        config=EpisodeConfig(
            seed=4,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
            snr_noise_ratio=0.95,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        ),
        policy_name="test",
        steps=[
            _make_step(
                step_index=1,
                horizon=ActionHorizon.MACRO_COMMIT,
                fog_active_before=True,
                fog_active_after=True,
                step_tokens=100,
            )
        ],
        verifier_result=_verifier(passed=False),
    )

    agg = aggregate_episode_summaries([ep_clear, ep_fog_pass, ep_fog_det_fail, ep_fog_miss])
    # Existing episode_confusion remains untouched (2 TPs, 1 TN, 0 FP, 1 FN)
    assert agg["episode_confusion"]["tp"] == 2
    assert agg["episode_confusion"]["tn"] == 1
    assert agg["episode_confusion"]["fp"] == 0
    assert agg["episode_confusion"]["fn"] == 1
    # foggy_outcomes cleanly separates verified recovery from detected-but-failed
    assert agg["foggy_outcomes"] == {
        "detected_and_passed": 1,
        "detected_but_failed": 1,
        "missed_and_failed": 1,
    }

    agg_empty = aggregate_episode_summaries([])
    assert agg_empty["foggy_outcomes"] == {
        "detected_and_passed": 0,
        "detected_but_failed": 0,
        "missed_and_failed": 0,
    }

