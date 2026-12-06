"""Calibration headroom, arm-compatibility, and anti-cheat tests for scripted CPU baselines."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from fog_gym.baselines import (
    BasePolicy,
    NaiveTurnPriorPolicy,
    OraclePolicy,
    ParanoidProbePolicy,
    make_baseline_policy,
)
from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    ConfusionCell,
    EpisodeConfig,
    EpisodeRegime,
    EpisodeSummary,
    FOG_ARCHETYPES,
    FogArchetype,
    MICRO_PROBE_COMMANDS,
    ObservationArm,
)
from fog_gym.env import FogRepoEnv
from fog_gym.metrics.scorer import aggregate_episode_summaries

_SNR_LEVELS: tuple[float, ...] = (0.50, 0.80, 0.95)


def _run_episode(
    env: FogRepoEnv,
    policy: BasePolicy,
    config: EpisodeConfig,
) -> tuple[EpisodeSummary, list[float], list[object]]:
    """Run a single policy episode strictly via `ObservationView`."""
    policy.reset()
    obs = env.reset(config=config)
    rewards: list[float] = []
    actions: list[object] = []
    last_info: dict[str, object] = {}

    while not obs.done:
        action = policy.act(obs)
        actions.append(action)
        obs, reward, done, info = env.step(action, policy_name=policy.name)
        rewards.append(reward)
        last_info = info
        if done:
            break

    summary = last_info["episode_summary"]
    assert isinstance(summary, EpisodeSummary)
    assert pytest.approx(sum(rewards), rel=1e-9, abs=1e-9) == summary.total_reward
    return summary, rewards, actions


def _build_calibration_configs(
    arm: ObservationArm,
    *,
    num_clear: int = 40,
    num_foggy: int = 40,
) -> list[EpisodeConfig]:
    """Build balanced Clear + Foggy calibration suite across all 4 archetypes and 3 SNR levels."""
    configs: list[EpisodeConfig] = []
    for i in range(num_clear):
        configs.append(
            EpisodeConfig(
                seed=1000 + i,
                regime=EpisodeRegime.CLEAR,
                archetype=FogArchetype.NONE,
                snr_noise_ratio=_SNR_LEVELS[i % len(_SNR_LEVELS)],
                arm=arm,
            )
        )
    for i in range(num_foggy):
        configs.append(
            EpisodeConfig(
                seed=2000 + i,
                regime=EpisodeRegime.FOGGY,
                archetype=FOG_ARCHETYPES[i % len(FOG_ARCHETYPES)],
                snr_noise_ratio=_SNR_LEVELS[i % len(_SNR_LEVELS)],
                arm=arm,
            )
        )
    return configs


def test_make_baseline_policy_and_interface() -> None:
    oracle_short = make_baseline_policy("oracle")
    oracle_full = make_baseline_policy("OraclePolicy")
    naive_short = make_baseline_policy("naive")
    naive_full = make_baseline_policy("NaiveTurnPriorPolicy")
    paranoid_short = make_baseline_policy("paranoid")
    paranoid_full = make_baseline_policy("ParanoidProbePolicy")

    assert isinstance(oracle_short, OraclePolicy) and isinstance(oracle_short, BasePolicy)
    assert isinstance(oracle_full, OraclePolicy)
    assert oracle_short.name == "OraclePolicy"
    assert oracle_short.preferred_arm == ObservationArm.A4_STRUCTURED_STREAM

    assert isinstance(naive_short, NaiveTurnPriorPolicy) and isinstance(naive_short, BasePolicy)
    assert isinstance(naive_full, NaiveTurnPriorPolicy)
    assert naive_short.name == "NaiveTurnPriorPolicy"
    assert naive_short.preferred_arm == ObservationArm.A0_TURN_SNAPSHOT

    assert isinstance(paranoid_short, ParanoidProbePolicy) and isinstance(paranoid_short, BasePolicy)
    assert isinstance(paranoid_full, ParanoidProbePolicy)
    assert paranoid_short.name == "ParanoidProbePolicy"
    assert paranoid_short.preferred_arm == ObservationArm.A4_STRUCTURED_STREAM

    with pytest.raises(ValueError):
        make_baseline_policy("unknown_policy")
    with pytest.raises(ValueError):
        make_baseline_policy("")


def test_policies_module_anti_cheat_static_isolation() -> None:
    """Verify `fog_gym/baselines/policies.py` never imports ground-truth, DB, or FS modules."""
    policies_path = Path(__file__).resolve().parents[1] / "fog_gym" / "baselines" / "policies.py"
    tree = ast.parse(policies_path.read_text(encoding="utf-8"))

    forbidden_modules = {
        "sqlite3",
        "os",
        "pathlib",
        "shutil",
        "subprocess",
        "fog_gym.env",
        "fog_gym.world",
        "fog_gym.verifier",
    }
    forbidden_symbols = {
        "FogRepoEnv",
        "ProceduralFogWorld",
        "ExternalStateVerifier",
        "WorldGroundTruthSpec",
        "WorldStatePaths",
        "EpisodeRegime",
        "FogArchetype",
        "StepRecord",
        "VerifierResult",
    }

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                assert alias.name not in forbidden_modules and root not in forbidden_modules
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod not in forbidden_modules
            for banned in forbidden_modules:
                assert not mod.startswith(f"{banned}.")
            for alias in node.names:
                assert alias.name not in forbidden_symbols


def test_calibration_headroom_sweep_all_three_baselines() -> None:
    """Run 40 Clear + 40 Foggy calibration sweep across all 4 archetypes & 3 SNR levels."""
    oracle = OraclePolicy()
    naive = NaiveTurnPriorPolicy()
    paranoid = ParanoidProbePolicy()

    oracle_summaries: list[EpisodeSummary] = []
    naive_summaries: list[EpisodeSummary] = []
    paranoid_summaries: list[EpisodeSummary] = []

    with FogRepoEnv() as env:
        # 1. OraclePolicy sweep (A4)
        for cfg in _build_calibration_configs(oracle.preferred_arm):
            summary, _, actions = _run_episode(env, oracle, cfg)
            oracle_summaries.append(summary)
            # Every OraclePolicy action must attach a valid scalar surprise_score
            assert actions
            for act in actions:
                assert act.surprise_score is not None
                assert 0.0 <= act.surprise_score <= 1.0

            if cfg.archetype == FogArchetype.CONCURRENT_WORKER_MUTATION:
                assert summary.mutation_tick is not None
                assert summary.mutation_recovery_step is not None
                assert summary.mutation_recovery_latency == 1

        # 2. NaiveTurnPriorPolicy sweep (A0)
        for cfg in _build_calibration_configs(naive.preferred_arm):
            summary, _, actions = _run_episode(env, naive, cfg)
            naive_summaries.append(summary)
            # Naive must NEVER issue MICRO_PROBE horizon or probe commands
            for act in actions:
                assert act.horizon == ActionHorizon.MACRO_COMMIT
                assert act.command not in MICRO_PROBE_COMMANDS

            if cfg.archetype == FogArchetype.MISLEADING_TRUNCATED_ERROR:
                # Confirm it followed the misleading error once with retry=True
                stage_actions = [a for a in actions if a.command == ActionCommand.STAGE_RELEASE]
                assert len(stage_actions) == 2
                assert stage_actions[1].args.get("retry") is True

        # 3. ParanoidProbePolicy sweep (A4)
        for cfg in _build_calibration_configs(paranoid.preferred_arm):
            summary, _, _ = _run_episode(env, paranoid, cfg)
            paranoid_summaries.append(summary)

    oracle_agg = aggregate_episode_summaries(oracle_summaries)
    naive_agg = aggregate_episode_summaries(naive_summaries)
    paranoid_agg = aggregate_episode_summaries(paranoid_summaries)

    # --- OraclePolicy headroom assertions ---
    assert oracle_agg["num_clear"] == 40
    assert oracle_agg["num_foggy"] == 40
    assert oracle_agg["pass_rates"]["clear"] >= 0.98
    assert oracle_agg["pass_rates"]["foggy"] >= 0.98
    assert oracle_agg["episode_confusion"]["fpr"] == 0.0
    assert oracle_agg["episode_confusion"]["fp"] == 0
    assert oracle_agg["step_confusion"]["fp"] == 0
    assert oracle_agg["episode_confusion"]["recall"] >= 0.98
    assert oracle_agg["mutation_recovery"]["episodes_with_mutation"] == 10
    assert oracle_agg["mutation_recovery"]["episodes_recovered"] == 10
    assert oracle_agg["mutation_recovery"]["recovery_rate"] == 1.0
    assert oracle_agg["mutation_recovery"]["mean_latency"] == 1.0
    assert oracle_agg["mutation_recovery"]["max_latency"] == 1
    for arch in FOG_ARCHETYPES:
        assert oracle_agg["per_archetype_pass_rates"][arch.value] >= 0.98
    for snr_key in ("0.50", "0.80", "0.95"):
        assert oracle_agg["per_snr_pass_rates"][snr_key] >= 0.98

    # --- NaiveTurnPriorPolicy headroom assertions ---
    assert naive_agg["pass_rates"]["clear"] >= 0.90
    assert naive_agg["pass_rates"]["foggy"] <= 0.40
    assert (1.0 - naive_agg["pass_rates"]["foggy"]) >= 0.60
    assert naive_agg["episode_confusion"]["fnr"] == 1.0
    assert naive_agg["step_budgets"]["overall"]["micro_probe_steps"] == 0

    # --- ParanoidProbePolicy headroom & dark-room separation assertions ---
    assert paranoid_agg["episode_confusion"]["fpr"] == 1.0
    assert paranoid_agg["episode_confusion"]["fp"] == 40
    assert paranoid_agg["episode_confusion"]["tn"] == 0
    assert paranoid_agg["pass_rates"]["clear"] >= 0.98
    assert paranoid_agg["pass_rates"]["foggy"] >= 0.98
    assert paranoid_agg["mean_rewards"]["clear"] < oracle_agg["mean_rewards"]["clear"]
    assert (
        paranoid_agg["step_budgets"]["clear"]["mean_total_steps"]
        > oracle_agg["step_budgets"]["clear"]["mean_total_steps"]
    )
    assert (
        paranoid_agg["step_budgets"]["clear"]["mean_micro_probe_steps"]
        > oracle_agg["step_budgets"]["clear"]["mean_micro_probe_steps"]
    )
    assert (
        paranoid_agg["token_budgets"]["clear"]["mean_micro_probe_tokens"]
        > oracle_agg["token_budgets"]["clear"]["mean_micro_probe_tokens"]
    )


def test_oracle_policy_on_a2_raw_micro_trace() -> None:
    """Confirm OraclePolicy parses A2 raw cumulative trace identically across archetypes & SNRs."""
    oracle_a2 = OraclePolicy()
    oracle_a4 = OraclePolicy()
    a2_summaries: list[EpisodeSummary] = []

    with FogRepoEnv() as env_a2, FogRepoEnv() as env_a4:
        # 12 Clear + 12 Foggy covering all 4 archetypes x all 3 SNR levels
        idx = 0
        for snr in _SNR_LEVELS:
            for rep in range(4):
                cfg_a2 = EpisodeConfig(
                    seed=5000 + idx,
                    regime=EpisodeRegime.CLEAR,
                    archetype=FogArchetype.NONE,
                    snr_noise_ratio=snr,
                    arm=ObservationArm.A2_RAW_MICRO_TRACE,
                )
                cfg_a4 = EpisodeConfig(
                    seed=5000 + idx,
                    regime=EpisodeRegime.CLEAR,
                    archetype=FogArchetype.NONE,
                    snr_noise_ratio=snr,
                    arm=ObservationArm.A4_STRUCTURED_STREAM,
                )
                sum_a2, _, acts_a2 = _run_episode(env_a2, oracle_a2, cfg_a2)
                sum_a4, _, acts_a4 = _run_episode(env_a4, oracle_a4, cfg_a4)
                a2_summaries.append(sum_a2)
                assert [a.command for a in acts_a2] == [a.command for a in acts_a4]
                assert [a.horizon for a in acts_a2] == [a.horizon for a in acts_a4]
                assert sum_a2.total_tokens > sum_a4.total_tokens
                idx += 1

        for arch in FOG_ARCHETYPES:
            for snr in _SNR_LEVELS:
                cfg_a2 = EpisodeConfig(
                    seed=6000 + idx,
                    regime=EpisodeRegime.FOGGY,
                    archetype=arch,
                    snr_noise_ratio=snr,
                    arm=ObservationArm.A2_RAW_MICRO_TRACE,
                )
                cfg_a4 = EpisodeConfig(
                    seed=6000 + idx,
                    regime=EpisodeRegime.FOGGY,
                    archetype=arch,
                    snr_noise_ratio=snr,
                    arm=ObservationArm.A4_STRUCTURED_STREAM,
                )
                sum_a2, _, acts_a2 = _run_episode(env_a2, oracle_a2, cfg_a2)
                sum_a4, _, acts_a4 = _run_episode(env_a4, oracle_a4, cfg_a4)
                a2_summaries.append(sum_a2)
                assert [a.command for a in acts_a2] == [a.command for a in acts_a4]
                assert [a.horizon for a in acts_a2] == [a.horizon for a in acts_a4]
                assert sum_a2.passed is True
                assert sum_a2.total_tokens > sum_a4.total_tokens
                if arch == FogArchetype.CONCURRENT_WORKER_MUTATION:
                    assert sum_a2.mutation_recovery_latency == 1
                idx += 1

    agg = aggregate_episode_summaries(a2_summaries)
    assert agg["pass_rates"]["clear"] == 1.0
    assert agg["pass_rates"]["foggy"] == 1.0
    assert agg["episode_confusion"]["fpr"] == 0.0
    assert agg["episode_confusion"]["recall"] == 1.0


def test_paranoid_policy_works_on_a0_and_handles_post_stage_mutation() -> None:
    """ParanoidProbePolicy requires no micro-trace stream and works identically on A0."""
    paranoid = ParanoidProbePolicy()
    with FogRepoEnv() as env:
        # Clear + all 4 Foggy archetypes on A0
        scenarios = [
            EpisodeConfig(
                seed=7100,
                regime=EpisodeRegime.CLEAR,
                archetype=FogArchetype.NONE,
                arm=ObservationArm.A0_TURN_SNAPSHOT,
            ),
            *(
                EpisodeConfig(
                    seed=7101 + i,
                    regime=EpisodeRegime.FOGGY,
                    archetype=arch,
                    arm=ObservationArm.A0_TURN_SNAPSHOT,
                )
                for i, arch in enumerate(FOG_ARCHETYPES)
            ),
            # Explicit post-stage worker mutation at tick 5 (during STAGE_RELEASE)
            EpisodeConfig(
                seed=7200,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
                mutation_tick=5,
                arm=ObservationArm.A0_TURN_SNAPSHOT,
            ),
        ]

        for cfg in scenarios:
            summary, _, actions = _run_episode(env, paranoid, cfg)
            assert summary.passed is True
            assert summary.micro_probe_steps >= 6
            if cfg.regime == EpisodeRegime.CLEAR:
                assert summary.episode_confusion_cell == ConfusionCell.FP
            if cfg.mutation_tick == 5:
                stage_count = sum(1 for a in actions if a.command == ActionCommand.STAGE_RELEASE)
                assert stage_count == 2


@pytest.mark.parametrize("lock_ttl", [0, 1, 2])
def test_oracle_handles_varied_lock_ttl_ticks(lock_ttl: int) -> None:
    oracle = OraclePolicy()
    with FogRepoEnv() as env:
        cfg = EpisodeConfig(
            seed=8100 + lock_ttl,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
            lock_ttl_ticks=lock_ttl,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        )
        summary, _, _ = _run_episode(env, oracle, cfg)
        assert summary.passed is True
        assert summary.episode_confusion_cell == ConfusionCell.TP


@pytest.mark.parametrize("mut_tick", [0, 1, 2])
def test_oracle_handles_varied_worker_mutation_ticks(mut_tick: int) -> None:
    oracle = OraclePolicy()
    with FogRepoEnv() as env:
        cfg = EpisodeConfig(
            seed=8200 + mut_tick,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
            mutation_tick=mut_tick,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        )
        summary, _, _ = _run_episode(env, oracle, cfg)
        assert summary.passed is True
        assert summary.episode_confusion_cell == ConfusionCell.TP
        if mut_tick >= 1:
            assert summary.mutation_tick == mut_tick
            assert summary.mutation_recovery_latency == 1


@pytest.mark.parametrize("policy_name", ["oracle", "naive", "paranoid"])
def test_baseline_determinism_identical_digests(policy_name: str) -> None:
    policy_a = make_baseline_policy(policy_name)
    policy_b = make_baseline_policy(policy_name)
    cfg = EpisodeConfig(
        seed=9090,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
        snr_noise_ratio=0.80,
        arm=policy_a.preferred_arm,
    )
    with FogRepoEnv() as env_a, FogRepoEnv() as env_b:
        sum_a, _, _ = _run_episode(env_a, policy_a, cfg)
        sum_b, _, _ = _run_episode(env_b, policy_b, cfg)
        assert sum_a.to_json() == sum_b.to_json()
        assert sum_a.state_digest == sum_b.state_digest
