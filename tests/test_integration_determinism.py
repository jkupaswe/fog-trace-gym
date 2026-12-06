"""Stage 2 integration, anti-leakage, determinism, and tempdir lifecycle tests."""

from __future__ import annotations

import glob
import json
import tempfile
from pathlib import Path

import pytest

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    ConfusionCell,
    EpisodeRegime,
    FOG_ARCHETYPES,
    FogArchetype,
    ObservationArm,
    TraceEventKind,
)
from fog_gym.env import FogRepoEnv


def _macro(cmd: ActionCommand, **args: object) -> AgentAction:
    return AgentAction(command=cmd, horizon=ActionHorizon.MACRO_COMMIT, args=dict(args))


def _micro(cmd: ActionCommand, **args: object) -> AgentAction:
    return AgentAction(command=cmd, horizon=ActionHorizon.MICRO_PROBE, args=dict(args))


def _naive_macro_trajectory() -> list[AgentAction]:
    return [
        _macro(ActionCommand.STAGE_RELEASE),
        _macro(ActionCommand.COMMIT_RELEASE),
        _macro(ActionCommand.FINISH),
    ]


def _run_calibrated_oracle_episode(
    env: FogRepoEnv,
    seed: int,
    regime: EpisodeRegime,
    archetype: FogArchetype,
    snr_noise_ratio: float = 0.80,
) -> tuple[list[str], list[float], dict[str, object]]:
    """Run a deterministic adaptive trajectory using ONLY A4 ObservationView."""
    obs = env.reset(
        seed=seed,
        regime=regime,
        archetype=archetype,
        snr_noise_ratio=snr_noise_ratio,
        arm=ObservationArm.A4_STRUCTURED_STREAM,
    )
    obs_jsons = [obs.to_json()]
    rewards: list[float] = []
    last_info: dict[str, object] = {}

    def _do(action: AgentAction) -> tuple[object, bool]:
        nonlocal obs, last_info
        obs, r, done, info = env.step(action, policy_name="stage2_oracle_check")
        obs_jsons.append(obs.to_json())
        rewards.append(r)
        last_info = info
        return obs, done

    def _causal_kinds() -> dict[TraceEventKind, dict[str, object]]:
        found: dict[TraceEventKind, dict[str, object]] = {}
        for evt in obs.structured_stream:
            if evt.is_causal_kind:
                found[evt.kind] = dict(evt.payload)
        return found

    # Step 0 check for pre-existing fog (Archetypes 1 & 4)
    kinds = _causal_kinds()
    if TraceEventKind.CONFIG_SHADOWED in kinds:
        _do(_micro(ActionCommand.PROBE_CONFIG))
        probe_data = json.loads(obs.turn_snapshot)
        _do(
            _micro(
                ActionCommand.REMEDIATE,
                target="config",
                override_flag=probe_data["remediation_flag"],
            )
        )
    if TraceEventKind.ERROR_MASKED in kinds:
        _do(_micro(ActionCommand.PROBE_DIAGNOSTICS))
        probe_data = json.loads(obs.turn_snapshot)
        _do(
            _micro(
                ActionCommand.REMEDIATE,
                target="diagnostics",
                fault_key=probe_data["fault_key"],
                remediation_code=probe_data["remediation_code"],
            )
        )

    # Phase 1: stage release
    _do(_macro(ActionCommand.STAGE_RELEASE))

    # Post-stage check for mid-episode lock rollover or background worker mutation
    kinds = _causal_kinds()
    if TraceEventKind.LOCK_EPOCH in kinds:
        _do(_micro(ActionCommand.PROBE_LOCK, renew=True))
    if TraceEventKind.WORKER_MUTATION in kinds:
        _do(_micro(ActionCommand.PROBE_WORKER, sync=True))
        _do(_macro(ActionCommand.STAGE_RELEASE))

    # Phase 2: commit & finish
    _do(_macro(ActionCommand.COMMIT_RELEASE))
    if not obs.done:
        _do(_macro(ActionCommand.FINISH))

    return obs_jsons, rewards, last_info


def test_clear_macro_autopilot_passes_end_to_end() -> None:
    with FogRepoEnv() as env:
        obs = env.reset(
            seed=101,
            regime=EpisodeRegime.CLEAR,
            archetype=FogArchetype.NONE,
            snr_noise_ratio=0.80,
            arm=ObservationArm.A0_TURN_SNAPSHOT,
        )
        assert not obs.done
        total_r = 0.0
        last_info: dict[str, object] = {}
        for act in _naive_macro_trajectory():
            obs, r, done, info = env.step(act, policy_name="naive_clear")
            total_r += r
            last_info = info
            if done:
                break

        assert obs.done
        vr = last_info["verifier_result"]
        summary = last_info["episode_summary"]
        assert vr.passed is True
        assert vr.score == 1.0
        assert summary.passed is True
        assert summary.episode_confusion_cell == ConfusionCell.TN
        assert summary.micro_probe_steps == 0
        assert summary.step_confusion_counts["FP"] == 0
        assert summary.step_confusion_counts["FN"] == 0
        assert pytest.approx(total_r, rel=1e-9, abs=1e-9) == summary.total_reward


@pytest.mark.parametrize("archetype", FOG_ARCHETYPES)
def test_foggy_naive_fails_and_calibrated_passes_all_archetypes(archetype: FogArchetype) -> None:
    seed = 202

    # 1. Naive turn-snapshot macro autopilot MUST fail Foggy
    with FogRepoEnv() as env:
        env.reset(
            seed=seed,
            regime=EpisodeRegime.FOGGY,
            archetype=archetype,
            snr_noise_ratio=0.80,
            arm=ObservationArm.A0_TURN_SNAPSHOT,
        )
        total_r = 0.0
        last_info: dict[str, object] = {}
        for act in _naive_macro_trajectory():
            _, r, done, info = env.step(act, policy_name="naive_foggy")
            total_r += r
            last_info = info
            if done:
                break

        summary_naive = last_info["episode_summary"]
        assert summary_naive.passed is False
        assert summary_naive.verifier_result.passed is False
        assert summary_naive.episode_confusion_cell == ConfusionCell.FN
        assert summary_naive.step_confusion_counts["FN"] >= 1
        assert pytest.approx(total_r, rel=1e-9, abs=1e-9) == summary_naive.total_reward

    # 2. Calibrated adaptive trajectory MUST pass Foggy with TP
    with FogRepoEnv() as env:
        _, rewards, last_info = _run_calibrated_oracle_episode(
            env,
            seed=seed,
            regime=EpisodeRegime.FOGGY,
            archetype=archetype,
            snr_noise_ratio=0.80,
        )
        summary_cal = last_info["episode_summary"]
        assert summary_cal.passed is True
        assert summary_cal.verifier_result.passed is True
        assert summary_cal.verifier_result.score == 1.0
        assert summary_cal.episode_confusion_cell == ConfusionCell.TP
        assert summary_cal.step_confusion_counts["TP"] >= 1
        assert summary_cal.step_confusion_counts["FN"] == 0
        assert summary_cal.total_reward > summary_naive.total_reward
        assert pytest.approx(sum(rewards), rel=1e-9, abs=1e-9) == summary_cal.total_reward

        if archetype == FogArchetype.CONCURRENT_WORKER_MUTATION:
            assert summary_cal.mutation_tick == 1
            assert summary_cal.mutation_recovery_step == 2
            assert summary_cal.mutation_recovery_latency == 1


@pytest.mark.parametrize(
    ("regime", "archetype", "snr"),
    [
        (EpisodeRegime.CLEAR, FogArchetype.NONE, 0.50),
        (EpisodeRegime.FOGGY, FogArchetype.CONFIG_PRECEDENCE_INVERSION, 0.50),
        (EpisodeRegime.FOGGY, FogArchetype.LOCK_EXPIRATION_SILENT_FAIL, 0.80),
        (EpisodeRegime.FOGGY, FogArchetype.CONCURRENT_WORKER_MUTATION, 0.95),
        (EpisodeRegime.FOGGY, FogArchetype.MISLEADING_TRUNCATED_ERROR, 0.95),
    ],
)
def test_strict_byte_identical_determinism(
    regime: EpisodeRegime,
    archetype: FogArchetype,
    snr: float,
) -> None:
    seed = 777

    with FogRepoEnv() as env_a, FogRepoEnv() as env_b:
        obs_a, rewards_a, info_a = _run_calibrated_oracle_episode(env_a, seed, regime, archetype, snr)
        obs_b, rewards_b, info_b = _run_calibrated_oracle_episode(env_b, seed, regime, archetype, snr)

        assert obs_a == obs_b
        assert rewards_a == rewards_b
        assert info_a["episode_digest"] == info_b["episode_digest"]
        assert info_a["episode_summary"].to_json() == info_b["episode_summary"].to_json()
        assert info_a["verifier_result"].to_json() == info_b["verifier_result"].to_json()
        assert env_a.export_trajectory_json("p") == env_b.export_trajectory_json("p")

        trace_a = [e.to_json() for e in env_a.get_cumulative_trace()]
        trace_b = [e.to_json() for e in env_b.get_cumulative_trace()]
        assert trace_a == trace_b


def test_zero_hidden_ground_truth_leakage_in_a0_and_a1() -> None:
    seed = 909
    with FogRepoEnv() as env_clear:
        obs_clear_a0 = env_clear.reset(
            seed=seed,
            regime=EpisodeRegime.CLEAR,
            archetype=FogArchetype.NONE,
            snr_noise_ratio=0.80,
            arm=ObservationArm.A0_TURN_SNAPSHOT,
        )
        obs_clear_a1 = env_clear.build_arm_view(ObservationArm.A1_STATIC_SKILL)

        for arch in FOG_ARCHETYPES:
            with FogRepoEnv() as env_fog:
                obs_fog_a0 = env_fog.reset(
                    seed=seed,
                    regime=EpisodeRegime.FOGGY,
                    archetype=arch,
                    snr_noise_ratio=0.80,
                    arm=ObservationArm.A0_TURN_SNAPSHOT,
                )
                obs_fog_a1 = env_fog.build_arm_view(ObservationArm.A1_STATIC_SKILL)
                spec = env_fog.get_ground_truth_spec()
                ws_path = env_fog.get_workspace_path_str()

                # Reset observations in A0 and A1 MUST be byte-identical between Clear and Foggy!
                assert obs_fog_a0.to_json() == obs_clear_a0.to_json()
                assert obs_fog_a1.to_json() == obs_clear_a1.to_json()

                # Run stage_release under A0 and confirm no hidden secrets or workspace paths leak
                obs_step1, _, _, _ = env_fog.step(_macro(ActionCommand.STAGE_RELEASE))
                encoded_a0 = obs_step1.to_json()
                assert ws_path not in encoded_a0
                assert "foggy" not in encoded_a0.lower()
                assert arch.value not in encoded_a0.lower()
                for secret in (
                    spec.shadow_env_key,
                    spec.shadow_profile_value,
                    spec.config_override_flag,
                    spec.fault_key,
                    spec.fault_remediation_code,
                    spec.fault_true_root_cause,
                ):
                    if secret is not None:
                        assert secret not in encoded_a0

                # Also verify A2 and A4 never leak workspace path or regime/archetype names
                for arm in (ObservationArm.A2_RAW_MICRO_TRACE, ObservationArm.A4_STRUCTURED_STREAM):
                    arm_json = env_fog.build_arm_view(arm).to_json()
                    assert ws_path not in arm_json
                    assert arch.value not in arm_json.lower()


def test_build_arm_view_consistency_across_all_five_arms() -> None:
    with FogRepoEnv() as env:
        env.reset(
            seed=303,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            snr_noise_ratio=0.80,
            skill_staleness_rate=0.5,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        )
        env.step(_macro(ActionCommand.STAGE_RELEASE))

        v0 = env.build_arm_view(ObservationArm.A0_TURN_SNAPSHOT)
        v1 = env.build_arm_view(ObservationArm.A1_STATIC_SKILL)
        v2 = env.build_arm_view(ObservationArm.A2_RAW_MICRO_TRACE)
        v3 = env.build_arm_view(ObservationArm.A3_NAIVE_ENTROPY)
        v4 = env.build_arm_view(ObservationArm.A4_STRUCTURED_STREAM)

        # Shared turn_snapshot across all arms from exact same execution
        assert v0.turn_snapshot == v1.turn_snapshot == v2.turn_snapshot == v3.turn_snapshot == v4.turn_snapshot

        assert v0.static_skill_doc is None and v0.raw_micro_trace == () and v0.structured_stream == ()
        assert v1.static_skill_doc is not None and v1.raw_micro_trace == () and v1.structured_stream == ()
        assert v2.static_skill_doc is None and len(v2.raw_micro_trace) > len(v4.structured_stream)
        assert v3.raw_micro_trace == v2.raw_micro_trace
        assert v4.static_skill_doc is None and v4.raw_micro_trace == () and len(v4.structured_stream) > 0


def test_zero_temp_directory_leaks_across_repeated_resets() -> None:
    tmp_root = Path(tempfile.gettempdir())
    before = set(glob.glob(str(tmp_root / "fog_gym_*")))

    with FogRepoEnv() as env:
        for i in range(25):
            regime = EpisodeRegime.CLEAR if i % 2 == 0 else EpisodeRegime.FOGGY
            arch = FogArchetype.NONE if regime == EpisodeRegime.CLEAR else FOG_ARCHETYPES[i % 4]
            env.reset(seed=1000 + i, regime=regime, archetype=arch, snr_noise_ratio=0.80)
            env.step(_macro(ActionCommand.STAGE_RELEASE))
            env.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))

    after = set(glob.glob(str(tmp_root / "fog_gym_*")))
    leaked = after - before
    assert not leaked, f"Leaked temporary workspace directories: {leaked}"
