"""Stage 0 contract freeze & JSON serialization verification tests."""

from __future__ import annotations

import dataclasses
import hashlib
import sqlite3
from pathlib import Path

import pytest

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    CAUSAL_EVENT_KINDS,
    ConfusionCell,
    EpisodeConfig,
    EpisodeRegime,
    EpisodeSummary,
    FOG_ARCHETYPES,
    FogArchetype,
    InvariantCheck,
    MACRO_COMMANDS,
    MICRO_PROBE_COMMANDS,
    NOISE_EVENT_KINDS,
    ObservationArm,
    ObservationView,
    SQLITE_SCHEMA_DDL,
    StepRecord,
    TaskPrompt,
    TraceEvent,
    TraceEventKind,
    VerifierResult,
    WorldGroundTruthSpec,
    WorldStatePaths,
    WorldStepOutcome,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_config(regime: EpisodeRegime = EpisodeRegime.FOGGY) -> EpisodeConfig:
    return EpisodeConfig(
        seed=42,
        regime=regime,
        archetype=(
            FogArchetype.CONCURRENT_WORKER_MUTATION
            if regime == EpisodeRegime.FOGGY
            else FogArchetype.NONE
        ),
        snr_noise_ratio=0.80,
        max_steps=12,
        skill_staleness_rate=0.25,
        arm=ObservationArm.A4_STRUCTURED_STREAM,
        mutation_tick=1,
        lock_ttl_ticks=2,
    )


def _sample_task() -> TaskPrompt:
    return TaskPrompt(
        task_id="ep-000042",
        repo_name="acme-ledger-ops",
        cli_name="opsctl",
        service_name="billing-core",
        target_version="2.4.1",
        target_profile="prod-us",
        target_checksum="sha256:abcdef0123456789",
        workspace_hint="workspace/acme-ledger-ops",
        instructions="Stage and commit release 2.4.1 for billing-core under profile prod-us.",
    )


def _sample_trace_event(kind: TraceEventKind = TraceEventKind.WORKER_MUTATION) -> TraceEvent:
    return TraceEvent(
        event_id="evt-42-0003",
        seq=3,
        step_index=1,
        logical_ts=1001,
        kind=kind,
        subsystem="worker",
        message="policy epoch rotated by background reconciler",
        payload={"new_rule_epoch": 2, "required_policy_tag": "pol-7f9a"},
    )


def _sample_action() -> AgentAction:
    return AgentAction(
        command=ActionCommand.PROBE_WORKER,
        horizon=ActionHorizon.MICRO_PROBE,
        args={"sync": True},
        rationale="WORKER_MUTATION detected in trace chunk",
        estimated_tokens=64,
        surprise_score=0.91,
        logprobs_summary={"mean_logprob": -0.42, "min_logprob": -2.15, "entropy": 0.68},
    )


def _sample_verifier_result() -> VerifierResult:
    checks = (
        InvariantCheck(
            name="deployment_committed",
            passed=True,
            expected="committed",
            actual="committed",
            detail="latest deployment row active",
        ),
        InvariantCheck(
            name="policy_epoch_match",
            passed=True,
            expected="2",
            actual="2",
        ),
    )
    return VerifierResult(
        passed=True,
        score=1.0,
        checks=checks,
        failure_reasons=(),
        inspected_db_path="state.db",
        inspected_fs_paths=(WorldStatePaths.RELEASE_ARTIFACT_RELPATH,),
        stdout_ignored=True,
    )


def test_enum_partitions_complete_and_disjoint() -> None:
    assert CAUSAL_EVENT_KINDS.isdisjoint(NOISE_EVENT_KINDS)
    assert CAUSAL_EVENT_KINDS | NOISE_EVENT_KINDS == set(TraceEventKind)

    assert MACRO_COMMANDS.isdisjoint(MICRO_PROBE_COMMANDS)
    assert MACRO_COMMANDS | MICRO_PROBE_COMMANDS == set(ActionCommand)

    assert len(FOG_ARCHETYPES) == 4
    assert FogArchetype.NONE not in FOG_ARCHETYPES
    assert set(FOG_ARCHETYPES) | {FogArchetype.NONE} == set(FogArchetype)


def test_episode_config_validation() -> None:
    with pytest.raises(ValueError):
        EpisodeConfig(seed=1, regime=EpisodeRegime.FOGGY, archetype=FogArchetype.NONE)
    with pytest.raises(ValueError):
        EpisodeConfig(seed=1, regime=EpisodeRegime.CLEAR, snr_noise_ratio=1.0)
    with pytest.raises(ValueError):
        EpisodeConfig(seed=1, regime=EpisodeRegime.CLEAR, snr_noise_ratio=-0.1)
    with pytest.raises(ValueError):
        EpisodeConfig(seed=1, regime=EpisodeRegime.CLEAR, max_steps=0)
    with pytest.raises(ValueError):
        EpisodeConfig(seed=1, regime=EpisodeRegime.CLEAR, skill_staleness_rate=1.5)
    with pytest.raises(TypeError):
        EpisodeConfig(seed=True, regime=EpisodeRegime.CLEAR)  # type: ignore[arg-type]

    # Clear episodes are allowed with either NONE or an archetype template
    cfg_clear = EpisodeConfig(
        seed=7,
        regime=EpisodeRegime.CLEAR,
        archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
        snr_noise_ratio=0.95,
    )
    assert cfg_clear.regime == EpisodeRegime.CLEAR


def test_verifier_and_action_validation() -> None:
    with pytest.raises(ValueError):
        VerifierResult(passed=True, score=1.2)
    with pytest.raises(ValueError):
        VerifierResult(passed=True, score=1.0, stdout_ignored=False)
    with pytest.raises(ValueError):
        AgentAction(
            command=ActionCommand.STAGE_RELEASE,
            horizon=ActionHorizon.MACRO_COMMIT,
            estimated_tokens=-5,
        )


def test_immutability_and_defensive_copy() -> None:
    src_args = {"profile": "prod", "nested": {"k": 1}}
    action = AgentAction(
        command=ActionCommand.STAGE_RELEASE,
        horizon=ActionHorizon.MACRO_COMMIT,
        args=src_args,
    )
    src_args["profile"] = "corrupted"
    src_args["nested"]["k"] = 999
    assert action.args["profile"] == "prod"
    assert action.args["nested"]["k"] == 1

    with pytest.raises(dataclasses.FrozenInstanceError):
        action.horizon = ActionHorizon.MICRO_PROBE  # type: ignore[misc]

    evt = _sample_trace_event()
    assert evt.is_causal_kind is True
    noise_evt = _sample_trace_event(TraceEventKind.HEARTBEAT)
    assert noise_evt.is_causal_kind is False


def test_json_round_trip_all_contracts() -> None:
    cfg = _sample_config()
    task = _sample_task()
    evt = _sample_trace_event()
    act = _sample_action()
    vr = _sample_verifier_result()

    obs_a4 = ObservationView(
        arm=ObservationArm.A4_STRUCTURED_STREAM,
        step_index=1,
        max_steps=12,
        task=task,
        last_command=ActionCommand.STAGE_RELEASE,
        last_exit_code=0,
        turn_snapshot="200 OK: staged billing-core@2.4.1",
        static_skill_doc=None,
        raw_micro_trace=(),
        structured_stream=(evt,),
        done=False,
    )
    obs_a1 = ObservationView(
        arm=ObservationArm.A1_STATIC_SKILL,
        step_index=0,
        max_steps=12,
        task=task,
        last_command=None,
        last_exit_code=0,
        turn_snapshot="workspace initialized",
        static_skill_doc="# SKILL.md\nUse opsctl stage_release then commit_release.",
    )
    obs_a2 = ObservationView(
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        step_index=1,
        max_steps=12,
        task=task,
        last_command=ActionCommand.STAGE_RELEASE,
        last_exit_code=0,
        turn_snapshot="200 OK",
        raw_micro_trace=(evt.format_raw_line(),),
    )

    step = StepRecord(
        step_index=1,
        logical_ts=1001,
        action=act,
        exit_code=0,
        stdout="synced policy epoch 2",
        stderr="",
        emitted_events=(evt,),
        causal_event_count=1,
        noise_event_count=4,
        fog_active_before=True,
        fog_active_after=False,
        confusion_cell=ConfusionCell.TP,
        step_reward=1.25,
        step_tokens=64,
        worker_mutated_this_step=False,
        remediation_succeeded=True,
    )

    summary = EpisodeSummary(
        episode_id="ep-000042",
        config=cfg,
        policy_name="OraclePolicy",
        verifier_result=vr,
        passed=True,
        total_steps=3,
        macro_steps=2,
        micro_probe_steps=1,
        total_tokens=180,
        macro_tokens=116,
        micro_probe_tokens=64,
        episode_confusion_cell=ConfusionCell.TP,
        step_confusion_counts={"TP": 1, "TN": 2, "FP": 0, "FN": 0},
        total_reward=4.5,
        total_causal_events=2,
        total_noise_events=8,
        observed_noise_ratio=0.80,
        mutation_tick=1,
        mutation_recovery_step=2,
        mutation_recovery_latency=1,
        state_digest="deadbeef",
    )

    spec = WorldGroundTruthSpec(
        episode_id="ep-000042",
        config=cfg,
        repo_name="acme-ledger-ops",
        cli_name="opsctl",
        service_name="billing-core",
        target_version="2.4.1",
        target_profile="prod-us",
        target_checksum="sha256:abcdef0123456789",
        initial_policy_tag="pol-0001",
        expected_final_policy_tag="pol-7f9a",
        initial_rule_epoch=1,
        expected_final_rule_epoch=2,
        expected_checksum_mode="sha256",
        expected_final_checksum="sha256:abcdef0123456789",
        worker_mutation_tick=1,
    )

    outcome = WorldStepOutcome(
        step_index=1,
        logical_ts=1001,
        exit_code=0,
        stdout="200 OK",
        stderr="",
        causal_events=(evt,),
        fog_active_before=False,
        fog_active_after=True,
        worker_mutated_this_step=True,
        remediation_succeeded=False,
        done=False,
        state_digest="0123456789abcdef",
    )

    samples = [cfg, task, evt, act, obs_a4, obs_a1, obs_a2, vr, step, summary, spec, outcome]
    for obj in samples:
        encoded = obj.to_json()
        decoded = type(obj).from_json(encoded)
        assert decoded == obj
        assert decoded.to_json() == encoded  # Byte-identical canonical JSON


def test_observation_view_has_no_hidden_ground_truth_fields() -> None:
    forbidden = {
        "regime",
        "archetype",
        "fog_active",
        "fog_active_before",
        "fog_active_after",
        "ground_truth",
        "spec",
        "shadow_env_key",
        "shadow_profile_value",
        "config_override_flag",
        "fault_remediation_code",
        "inspected_db_path",
    }
    obs_fields = {f.name for f in dataclasses.fields(ObservationView)}
    task_fields = {f.name for f in dataclasses.fields(TaskPrompt)}
    trace_fields = {f.name for f in dataclasses.fields(TraceEvent)}

    assert obs_fields.isdisjoint(forbidden)
    assert task_fields.isdisjoint(forbidden)
    assert trace_fields.isdisjoint(forbidden)


def test_sqlite_schema_ddl_creates_all_expected_tables() -> None:
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(SQLITE_SCHEMA_DDL)
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        tables = {r[0] for r in rows}
        assert tables == {
            "repo_policy",
            "locks",
            "subsystem_state",
            "staging",
            "deployments",
            "ledger",
        }
    finally:
        conn.close()


def test_contracts_sha256_freeze_file_matches() -> None:
    sha_file = REPO_ROOT / "CONTRACTS.sha256"
    contracts_file = REPO_ROOT / "fog_gym" / "contracts.py"
    assert sha_file.exists(), "CONTRACTS.sha256 must exist after Stage 0 freeze"
    recorded = sha_file.read_text(encoding="utf-8").strip().split()[0]
    actual = hashlib.sha256(contracts_file.read_bytes()).hexdigest()
    assert actual == recorded, (
        f"fog_gym/contracts.py modified after freeze! expected={recorded} actual={actual}"
    )
