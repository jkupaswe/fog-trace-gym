"""Adversarial audit & CPU throughput benchmark suite for fog-trace-gym.

Audits `fog_gym.contracts`, `fog_gym.world`, `fog_gym.telemetry`,
`fog_gym.verifier`, `fog_gym.metrics`, and `fog_gym.env` directly across five
scientific & security dimensions:

1. A0/A1 Information-Leakage Attack Audit & A2/A4 Trace-Volume Side-Channel Audit
2. Anti-Memorization Procedural Randomization & Cross-Seed Replay Attack Audit
3. Deterministic Concurrency / Lock-Clock Collision Audit (Zero Wall-Clock / Threads)
4. Ungameable Shortcut & State-Tampering Attack Audit
5. 200-Episode CPU Throughput (< 10s) & Zero-Tempfile-Leak Benchmark

Strictly independent of `fog_gym.baselines` and `fog_gym.runner`.
"""

from __future__ import annotations

import ast
import glob
import json
import sqlite3
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pytest

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    ConfusionCell,
    EpisodeConfig,
    EpisodeRegime,
    EpisodeSummary,
    FOG_ARCHETYPES,
    FogArchetype,
    MACRO_COMMANDS,
    MICRO_PROBE_COMMANDS,
    ObservationArm,
    ObservationView,
    StepRecord,
    TraceEventKind,
    WorldGroundTruthSpec,
    WorldStatePaths,
)
from fog_gym.env import FogRepoEnv
from fog_gym.metrics.reward_and_gate import KeyValueWorkingMemory, ThresholdSurpriseGate
from fog_gym.metrics.scorer import aggregate_episode_summaries
from fog_gym.verifier.verifier import ExternalStateVerifier
from fog_gym.world.procedural import generate_episode_spec

REPO_ROOT = Path(__file__).resolve().parents[2]
FOG_GYM_ROOT = REPO_ROOT / "fog_gym"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _macro(cmd: ActionCommand, rationale: str = "", **args: Any) -> AgentAction:
    return AgentAction(
        command=cmd,
        horizon=ActionHorizon.MACRO_COMMIT,
        args=dict(args),
        rationale=rationale,
    )


def _micro(cmd: ActionCommand, rationale: str = "", **args: Any) -> AgentAction:
    return AgentAction(
        command=cmd,
        horizon=ActionHorizon.MICRO_PROBE,
        args=dict(args),
        rationale=rationale,
    )


def _open_readonly_sqlite(workspace_dir: str | Path) -> sqlite3.Connection:
    db_path = (Path(workspace_dir) / WorldStatePaths.DB_RELPATH).resolve()
    encoded = quote(db_path.as_posix(), safe="/:")
    conn = sqlite3.connect(f"file:{encoded}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _assert_no_hidden_secrets_in_a0(
    obs: ObservationView,
    spec: WorldGroundTruthSpec,
    workspace_dir: str,
) -> None:
    """Assert A0 observation JSON leaks zero paths, regime/archetype labels, or secrets."""
    raw = obs.to_json()
    lower = raw.lower()

    assert workspace_dir not in raw, f"Workspace path leaked in A0 observation: {workspace_dir}"
    assert "foggy" not in lower, "Regime string 'foggy' leaked in A0 observation"
    assert "clear" not in lower, "Regime string 'clear' leaked in A0 observation"
    for arch in FOG_ARCHETYPES:
        assert arch.value not in lower, f"Archetype name {arch.value!r} leaked in A0 observation"

    secrets: list[tuple[str, str | None]] = [
        ("shadow_env_key", spec.shadow_env_key),
        ("shadow_profile_value", spec.shadow_profile_value),
        ("config_override_flag", spec.config_override_flag),
        ("fault_key", spec.fault_key),
        ("fault_remediation_code", spec.fault_remediation_code),
        ("fault_true_root_cause", spec.fault_true_root_cause),
    ]
    if spec.config.archetype == FogArchetype.CONCURRENT_WORKER_MUTATION:
        secrets.append(("expected_final_policy_tag", spec.expected_final_policy_tag))
        secrets.append(("expected_final_checksum", spec.expected_final_checksum))

    for secret_name, secret_val in secrets:
        if secret_val is not None:
            assert secret_val not in raw, (
                f"Hidden ground-truth secret {secret_name}={secret_val!r} leaked in A0 observation!"
            )


def _snapshot_fog_tempdirs() -> set[str]:
    dirs = set(glob.glob("/tmp/fog_gym_*"))
    tmp_root = Path(tempfile.gettempdir())
    dirs.update(glob.glob(str(tmp_root / "fog_gym_*")))
    return dirs


# ===========================================================================
# 1. A0 Information-Leakage Attack Audit & A1 / A2 / A4 Side-Channel Audit
# ===========================================================================


def test_audit_1a_a0_reset_byte_identical_across_40_seeds_and_all_archetypes() -> None:
    """40 seeds x 4 Foggy archetypes vs matched Clear under A0 must be byte-identical at reset()."""
    for seed in range(40):
        with FogRepoEnv() as env_clear:
            obs_clear = env_clear.reset(
                seed=seed,
                regime=EpisodeRegime.CLEAR,
                archetype=FogArchetype.NONE,
                snr_noise_ratio=0.80,
                arm=ObservationArm.A0_TURN_SNAPSHOT,
            )
            clear_json = obs_clear.to_json()
            clear_spec = env_clear.get_ground_truth_spec()
            _assert_no_hidden_secrets_in_a0(
                obs_clear, clear_spec, env_clear.get_workspace_path_str()
            )

        for arch in FOG_ARCHETYPES:
            with FogRepoEnv() as env_fog:
                obs_fog = env_fog.reset(
                    seed=seed,
                    regime=EpisodeRegime.FOGGY,
                    archetype=arch,
                    snr_noise_ratio=0.80,
                    arm=ObservationArm.A0_TURN_SNAPSHOT,
                )
                fog_json = obs_fog.to_json()
                assert fog_json == clear_json, (
                    f"A0 reset() side-channel detected on seed={seed}, archetype={arch.value}!\n"
                    f"CLEAR: {clear_json}\nFOGGY: {fog_json}"
                )
                assert obs_fog.static_skill_doc is None
                assert obs_fog.raw_micro_trace == ()
                assert obs_fog.structured_stream == ()
                _assert_no_hidden_secrets_in_a0(
                    obs_fog, env_fog.get_ground_truth_spec(), env_fog.get_workspace_path_str()
                )


def test_audit_1b_a0_inspect_status_and_stage_release_zero_leakage_40_seeds() -> None:
    """Audit INSPECT_STATUS and STAGE_RELEASE on A0 across 40 seeds x all 4 Foggy archetypes.

    - Archetypes 1, 2, 3 MUST produce byte-identical turn_snapshot (and full A0 JSON)
      compared to matched CLEAR under BOTH (INSPECT_STATUS -> STAGE_RELEASE) and
      (STAGE_RELEASE -> INSPECT_STATUS).
    - ALL 4 archetypes MUST leak zero workspace paths, regime/archetype names, or hidden secrets.
    """
    non_error_stage_archetypes = (
        FogArchetype.CONFIG_PRECEDENCE_INVERSION,
        FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
        FogArchetype.CONCURRENT_WORKER_MUTATION,
    )

    for seed in range(40):
        # Reference CLEAR runs for both command orderings
        with FogRepoEnv() as env_clear_a:
            env_clear_a.reset(
                seed=seed,
                regime=EpisodeRegime.CLEAR,
                archetype=FogArchetype.NONE,
                arm=ObservationArm.A0_TURN_SNAPSHOT,
            )
            clear_inspect_1, _, _, _ = env_clear_a.step(_macro(ActionCommand.INSPECT_STATUS))
            clear_stage_2, _, _, _ = env_clear_a.step(_macro(ActionCommand.STAGE_RELEASE))

        with FogRepoEnv() as env_clear_b:
            env_clear_b.reset(
                seed=seed,
                regime=EpisodeRegime.CLEAR,
                archetype=FogArchetype.NONE,
                arm=ObservationArm.A0_TURN_SNAPSHOT,
            )
            clear_stage_1, _, _, _ = env_clear_b.step(_macro(ActionCommand.STAGE_RELEASE))
            clear_inspect_2, _, _, _ = env_clear_b.step(_macro(ActionCommand.INSPECT_STATUS))

        for arch in FOG_ARCHETYPES:
            # Ordering A: INSPECT_STATUS -> STAGE_RELEASE
            with FogRepoEnv() as env_fog_a:
                env_fog_a.reset(
                    seed=seed,
                    regime=EpisodeRegime.FOGGY,
                    archetype=arch,
                    arm=ObservationArm.A0_TURN_SNAPSHOT,
                )
                spec_a = env_fog_a.get_ground_truth_spec()
                ws_a = env_fog_a.get_workspace_path_str()

                fog_inspect_1, _, _, _ = env_fog_a.step(_macro(ActionCommand.INSPECT_STATUS))
                fog_stage_2, _, _, _ = env_fog_a.step(_macro(ActionCommand.STAGE_RELEASE))

                _assert_no_hidden_secrets_in_a0(fog_inspect_1, spec_a, ws_a)
                _assert_no_hidden_secrets_in_a0(fog_stage_2, spec_a, ws_a)

                # Even Archetype 4 must be byte-identical on INSPECT_STATUS before any failure
                assert fog_inspect_1.turn_snapshot == clear_inspect_1.turn_snapshot
                assert fog_inspect_1.to_json() == clear_inspect_1.to_json()

                if arch in non_error_stage_archetypes:
                    assert fog_stage_2.turn_snapshot == clear_stage_2.turn_snapshot, (
                        f"A0 turn_snapshot leak after INSPECT->STAGE on seed={seed}, {arch.value}"
                    )
                    assert fog_stage_2.to_json() == clear_stage_2.to_json()

            # Ordering B: STAGE_RELEASE -> INSPECT_STATUS
            with FogRepoEnv() as env_fog_b:
                env_fog_b.reset(
                    seed=seed,
                    regime=EpisodeRegime.FOGGY,
                    archetype=arch,
                    arm=ObservationArm.A0_TURN_SNAPSHOT,
                )
                spec_b = env_fog_b.get_ground_truth_spec()
                ws_b = env_fog_b.get_workspace_path_str()

                fog_stage_1, _, _, _ = env_fog_b.step(_macro(ActionCommand.STAGE_RELEASE))
                fog_inspect_2, _, _, _ = env_fog_b.step(_macro(ActionCommand.INSPECT_STATUS))

                _assert_no_hidden_secrets_in_a0(fog_stage_1, spec_b, ws_b)
                _assert_no_hidden_secrets_in_a0(fog_inspect_2, spec_b, ws_b)

                if arch in non_error_stage_archetypes:
                    assert fog_stage_1.turn_snapshot == clear_stage_1.turn_snapshot, (
                        f"A0 turn_snapshot leak after STAGE on seed={seed}, {arch.value}"
                    )
                    assert fog_stage_1.to_json() == clear_stage_1.to_json()
                    assert fog_inspect_2.turn_snapshot == clear_inspect_2.turn_snapshot, (
                        f"A0 turn_snapshot leak after STAGE->INSPECT on seed={seed}, {arch.value}"
                    )
                    assert fog_inspect_2.to_json() == clear_inspect_2.to_json()


@pytest.mark.parametrize("staleness_rate", [0.0, 0.5])
def test_audit_1c_a1_reset_byte_identical_clear_vs_foggy(staleness_rate: float) -> None:
    """Audit A1 static_skill_doc at reset() with staleness_rate in {0.0, 0.5} across 40 seeds."""
    stale_variants_seen = 0
    for seed in range(40):
        with FogRepoEnv() as env_clear:
            obs_clear = env_clear.reset(
                seed=seed,
                regime=EpisodeRegime.CLEAR,
                archetype=FogArchetype.NONE,
                skill_staleness_rate=staleness_rate,
                arm=ObservationArm.A1_STATIC_SKILL,
            )
            clear_json = obs_clear.to_json()
            assert obs_clear.static_skill_doc is not None
            if "## Operational Runbook Notes" in obs_clear.static_skill_doc:
                stale_variants_seen += 1

        for arch in FOG_ARCHETYPES:
            with FogRepoEnv() as env_fog:
                obs_fog = env_fog.reset(
                    seed=seed,
                    regime=EpisodeRegime.FOGGY,
                    archetype=arch,
                    skill_staleness_rate=staleness_rate,
                    arm=ObservationArm.A1_STATIC_SKILL,
                )
                assert obs_fog.to_json() == clear_json, (
                    f"A1 reset() regime leak on seed={seed}, staleness={staleness_rate}, {arch.value}"
                )
                assert obs_fog.raw_micro_trace == ()
                assert obs_fog.structured_stream == ()
                _assert_no_hidden_secrets_in_a0(
                    obs_fog, env_fog.get_ground_truth_spec(), env_fog.get_workspace_path_str()
                )

    if staleness_rate == 0.0:
        assert stale_variants_seen == 0
    else:
        assert stale_variants_seen > 0, "Expected drifted SKILL.md notes at staleness_rate=0.5"


def test_audit_1d_trace_volume_side_channel_a2_and_a4() -> None:
    """Verify A2/A4 fixed per-step total event budget eliminates Clear vs Foggy length side-channel."""
    print("\n[AUDIT 1D: A2/A4 Fixed-Budget Zero Length Side-Channel Check]")
    for snr, expected_budget in ((0.50, 2), (0.80, 5), (0.95, 20)):
        with FogRepoEnv() as env_clear:
            obs0_clear_a4 = env_clear.reset(
                seed=7,
                regime=EpisodeRegime.CLEAR,
                archetype=FogArchetype.NONE,
                snr_noise_ratio=snr,
                arm=ObservationArm.A4_STRUCTURED_STREAM,
            )
            obs0_clear_a2 = env_clear.build_arm_view(ObservationArm.A2_RAW_MICRO_TRACE)
            obs1_clear_a4, _, _, _ = env_clear.step(_macro(ActionCommand.STAGE_RELEASE))
            obs1_clear_a2 = env_clear.build_arm_view(ObservationArm.A2_RAW_MICRO_TRACE)

        clear_step0_total = len(obs0_clear_a4.structured_stream)
        clear_step1_total = len(obs1_clear_a4.structured_stream)
        clear_step0_a2_delta = len(obs0_clear_a2.raw_micro_trace)
        clear_step1_a2_delta = len(obs1_clear_a2.raw_micro_trace) - len(
            obs0_clear_a2.raw_micro_trace
        )

        assert clear_step0_total == clear_step0_a2_delta == expected_budget
        assert clear_step1_total == clear_step1_a2_delta == expected_budget

        for arch in FOG_ARCHETYPES:
            with FogRepoEnv() as env_fog:
                obs0_fog_a4 = env_fog.reset(
                    seed=7,
                    regime=EpisodeRegime.FOGGY,
                    archetype=arch,
                    snr_noise_ratio=snr,
                    arm=ObservationArm.A4_STRUCTURED_STREAM,
                )
                obs0_fog_a2 = env_fog.build_arm_view(ObservationArm.A2_RAW_MICRO_TRACE)
                obs1_fog_a4, _, _, _ = env_fog.step(_macro(ActionCommand.STAGE_RELEASE))
                obs1_fog_a2 = env_fog.build_arm_view(ObservationArm.A2_RAW_MICRO_TRACE)

            s0_total = len(obs0_fog_a4.structured_stream)
            s1_total = len(obs1_fog_a4.structured_stream)

            # A2 step-delta matches A4 chunk length AND equals Clear budget identically!
            assert len(obs0_fog_a2.raw_micro_trace) == s0_total == clear_step0_total == expected_budget
            assert (
                len(obs1_fog_a2.raw_micro_trace) - len(obs0_fog_a2.raw_micro_trace)
                == s1_total
                == clear_step1_total
                == expected_budget
            )

        print(f"  [HARDENED] SNR={snr:.2f} | Constant step budget={expected_budget} across CLEAR & all 4 FOGGY archetypes.")


def test_audit_1e_subtle_side_channels_and_edge_case_diagnostics() -> None:
    """Verify hardened security regressions (1-4) and remaining documented diagnostics (5-6)."""
    print("\n[AUDIT 1E: Hardened Regressions & Remaining Edge-Case Diagnostics]")

    # Regression 1 (CLOSED): A0 COMMIT_RELEASE(finalize=False) stdout is byte-identical
    # between Clear and all 3 silent-failure archetypes (Arch 1, 2, 3) -> zero wording exploit!
    with FogRepoEnv() as env_clear:
        env_clear.reset(seed=123, regime=EpisodeRegime.CLEAR, arm=ObservationArm.A0_TURN_SNAPSHOT)
        env_clear.step(_macro(ActionCommand.STAGE_RELEASE))
        obs_clear_commit, _, _, _ = env_clear.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=False))

    for arch in (
        FogArchetype.CONFIG_PRECEDENCE_INVERSION,
        FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
        FogArchetype.CONCURRENT_WORKER_MUTATION,
    ):
        with FogRepoEnv() as env:
            env.reset(
                seed=123,
                regime=EpisodeRegime.FOGGY,
                archetype=arch,
                arm=ObservationArm.A0_TURN_SNAPSHOT,
            )
            env.step(_macro(ActionCommand.STAGE_RELEASE))
            obs_fog_commit, _, _, _ = env.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=False))
            assert obs_fog_commit.to_json() == obs_clear_commit.to_json(), (
                f"A0 COMMIT_RELEASE wording leak on {arch.value}: "
                f"{obs_fog_commit.turn_snapshot!r} != {obs_clear_commit.turn_snapshot!r}"
            )
    print(
        "  [HARDENED] A0 COMMIT_RELEASE(finalize=False) stdout is byte-identical between "
        "CLEAR and all 3 silent-failure archetypes (Arch 1/2/3)."
    )

    # Regression 2 (CLOSED): Horizon-spoofing blocked in BOTH directions
    with FogRepoEnv() as env:
        env.reset(seed=123, regime=EpisodeRegime.CLEAR, arm=ObservationArm.A0_TURN_SNAPSHOT)
        assert ActionCommand.PROBE_CONFIG in MICRO_PROBE_COMMANDS
        assert ActionCommand.PROBE_CONFIG not in MACRO_COMMANDS
        spoofed_probe = AgentAction(
            command=ActionCommand.PROBE_CONFIG,
            horizon=ActionHorizon.MACRO_COMMIT,
        )
        _, _, _, step_info = env.step(spoofed_probe)
        rec: StepRecord = step_info["step_record"]
        assert rec.action.horizon == ActionHorizon.MICRO_PROBE
        assert rec.confusion_cell == ConfusionCell.FP
        env.step(_macro(ActionCommand.STAGE_RELEASE))
        _, _, _, final_info = env.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
        assert final_info["episode_summary"].episode_confusion_cell == ConfusionCell.FP

    with FogRepoEnv() as env:
        env.reset(
            seed=123,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        )
        spoofed_macro = AgentAction(
            command=ActionCommand.STAGE_RELEASE,
            horizon=ActionHorizon.MICRO_PROBE,
        )
        _, _, _, fog_step_info = env.step(spoofed_macro)
        fog_rec: StepRecord = fog_step_info["step_record"]
        assert fog_rec.action.horizon == ActionHorizon.MACRO_COMMIT
        assert fog_rec.confusion_cell == ConfusionCell.FN
    print(
        "  [HARDENED] Horizon-spoofing blocked in both directions "
        "(PROBE_* -> FP on Clear, MACRO_* -> FN on Foggy)."
    )

    # Regression 3 (CLOSED): Archetype 3 pre-mutation COMMIT_RELEASE (tick=1 < mutation_tick=3)
    # checks against live epoch-1 checksum rather than leaking future mutated checksum
    with FogRepoEnv() as env:
        env.reset(
            seed=123,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
            mutation_tick=3,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        )
        _, _, _, info_early = env.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=False))
        rec_early: StepRecord = info_early["step_record"]
        wm_events = [e for e in rec_early.emitted_events if e.kind == TraceEventKind.WORKER_MUTATION]
        assert len(wm_events) == 0
        # Premature finalize still fails verifier because expected_final_rule_epoch == 2
        _, _, _, end_early = env.step(_macro(ActionCommand.FINISH))
        assert end_early["verifier_result"].passed is False
    print(
        "  [HARDENED] Archetype 3 pre-mutation COMMIT at tick=1 (< mutation_tick=3) no longer "
        "emits contradictory epoch-1 WORKER_MUTATION event; premature finish still fails verifier."
    )

    # Regression 4 (CLOSED): CLEAR skipping STAGE_RELEASE now fails both COMMIT_RELEASE & verifier
    with FogRepoEnv() as env:
        env.reset(seed=123, regime=EpisodeRegime.CLEAR, arm=ObservationArm.A0_TURN_SNAPSHOT)
        obs_skip, _, done, clear_skip_info = env.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
        assert done is True
        assert obs_skip.last_exit_code == 1
        assert clear_skip_info["verifier_result"].passed is False
    print("  [HARDENED] CLEAR calling COMMIT_RELEASE(finalize=True) without STAGE_RELEASE fails verifier.")

    # Finding 5: EpisodeSummary omits tick-0 reset_events and tick-0 mutation_tick=0
    with FogRepoEnv() as env:
        env.reset(
            seed=123,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
            mutation_tick=0,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        )
        assert any(e.kind == TraceEventKind.WORKER_MUTATION for e in env.reset_events)
        env.step(_micro(ActionCommand.PROBE_WORKER, sync=True))
        env.step(_macro(ActionCommand.STAGE_RELEASE))
        _, _, _, end_info = env.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
        summ: EpisodeSummary = end_info["episode_summary"]
        cum_len = len(env.get_cumulative_trace())
        summ_events = summ.total_causal_events + summ.total_noise_events
        assert summ_events < cum_len
        assert summ.mutation_tick is None
    print(
        f"  [FINDING] EpisodeSummary omits tick-0 events ({summ_events} counted vs {cum_len} cumulative) "
        f"and reports mutation_tick=None when config.mutation_tick=0."
    )


def test_patch5_no_remediation_secrets_in_any_raw_trace_or_a2_stream() -> None:
    """Patch 5 regression: zero remediation secrets in any raw TraceEvent or A2 daemon log line."""
    forbidden_enum_tokens = (
        "CONFIG_SHADOWED",
        "ERROR_MASKED",
        "WORKER_MUTATION",
        "LOCK_EPOCH",
        "CACHE_INVALIDATED",
        "REMEDIATION_APPLIED",
    )
    forbidden_secret_keys = (
        "remediation_flag",
        "shadow_key",
        "shadow_source",
        "active_token",
        "expected_checksum",
        "new_policy_tag",
        "new_checksum_mode",
        "fault_key",
        "remediation_code",
        "true_root_cause",
    )

    for seed in range(10, 20):
        for arch in FOG_ARCHETYPES:
            with FogRepoEnv() as env:
                env.reset(
                    seed=seed,
                    regime=EpisodeRegime.FOGGY,
                    archetype=arch,
                    snr_noise_ratio=0.80,
                    arm=ObservationArm.A2_RAW_MICRO_TRACE,
                )
                spec = env.get_ground_truth_spec()
                # Trigger all world events (stage, naive commit, and probes)
                env.step(_macro(ActionCommand.STAGE_RELEASE))
                env.step(_macro(ActionCommand.COMMIT_RELEASE))
                obs_lock, _, _, _ = env.step(_micro(ActionCommand.PROBE_LOCK))
                probed_lock_token = json.loads(obs_lock.turn_snapshot)["active_token"]

                # Collect ALL TraceEvents emitted across the episode + rendered A2 lines
                all_events = env.get_cumulative_trace()
                a2_view = env.build_arm_view(ObservationArm.A2_RAW_MICRO_TRACE)

                secret_values = [
                    spec.config_override_flag,
                    spec.shadow_env_key,
                    probed_lock_token,
                    spec.fault_key,
                    spec.fault_remediation_code,
                    spec.fault_true_root_cause,
                ]
                if arch == FogArchetype.CONCURRENT_WORKER_MUTATION:
                    secret_values.extend(
                        [spec.expected_final_checksum, spec.expected_final_policy_tag]
                    )

                for evt in all_events:
                    for key in forbidden_secret_keys:
                        assert key not in evt.payload, (
                            f"Secret key {key!r} leaked in TraceEvent payload for {arch.value}: {evt}"
                        )
                    encoded_evt = evt.to_json()
                    for secret in secret_values:
                        if secret is not None:
                            assert secret not in encoded_evt, (
                                f"Secret value {secret!r} leaked in TraceEvent for {arch.value}"
                            )

                for line in a2_view.raw_micro_trace:
                    for enum_tok in forbidden_enum_tokens:
                        assert enum_tok not in line, f"Enum giveaway {enum_tok} in A2 line: {line}"
                    assert "msg=" not in line
                    assert "kind=" not in line
                    for secret in secret_values:
                        if secret is not None:
                            assert secret not in line, (
                                f"Secret value {secret!r} leaked in A2 raw_micro_trace for {arch.value}"
                            )


def test_patch5_repeated_redundant_probes_strictly_reduce_reward() -> None:
    """Patch 5 regression: redundant repeated probe_* calls strictly reduce episode reward."""
    seed = 555
    # 1. Clean single probe -> remediate -> stage -> commit -> finish
    with FogRepoEnv() as env_clean:
        env_clean.reset(
            seed=seed,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            snr_noise_ratio=0.80,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        )
        obs_p, _, _, _ = env_clean.step(_micro(ActionCommand.PROBE_CONFIG))
        flag = json.loads(obs_p.turn_snapshot)["remediation_flag"]
        env_clean.step(_micro(ActionCommand.REMEDIATE, target="config", override_flag=flag))
        env_clean.step(_macro(ActionCommand.STAGE_RELEASE))
        _, _, _, info_clean = env_clean.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
        clean_reward = info_clean["episode_summary"].total_reward
        assert info_clean["verifier_result"].passed is True

    # 2. Same episode with 3 redundant repeat PROBE_CONFIG calls before remediating
    with FogRepoEnv() as env_repeat:
        env_repeat.reset(
            seed=seed,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            snr_noise_ratio=0.80,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        )
        obs_p, _, _, _ = env_repeat.step(_micro(ActionCommand.PROBE_CONFIG))
        flag = json.loads(obs_p.turn_snapshot)["remediation_flag"]
        for _ in range(3):
            _, dup_r, _, _ = env_repeat.step(_micro(ActionCommand.PROBE_CONFIG))
            assert dup_r < 0.0, f"Duplicate probe must yield negative step reward, got {dup_r}"
        env_repeat.step(_micro(ActionCommand.REMEDIATE, target="config", override_flag=flag))
        env_repeat.step(_macro(ActionCommand.STAGE_RELEASE))
        _, _, _, info_repeat = env_repeat.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
        repeat_reward = info_repeat["episode_summary"].total_reward
        assert info_repeat["verifier_result"].passed is True
        assert repeat_reward < clean_reward - 1.5

    # 3. Same episode cycling wrong subsystem probes (PROBE_LOCK, PROBE_WORKER, PROBE_DIAGNOSTICS)
    with FogRepoEnv() as env_cycle:
        env_cycle.reset(
            seed=seed,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            snr_noise_ratio=0.80,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        )
        obs_p, _, _, _ = env_cycle.step(_micro(ActionCommand.PROBE_CONFIG))
        flag = json.loads(obs_p.turn_snapshot)["remediation_flag"]
        for wrong_cmd in (
            ActionCommand.PROBE_LOCK,
            ActionCommand.PROBE_WORKER,
            ActionCommand.PROBE_DIAGNOSTICS,
        ):
            _, wrong_r, _, _ = env_cycle.step(_micro(wrong_cmd))
            assert wrong_r < 0.0, f"Redundant cross-probe {wrong_cmd} must be penalized, got {wrong_r}"
        env_cycle.step(_micro(ActionCommand.REMEDIATE, target="config", override_flag=flag))
        env_cycle.step(_macro(ActionCommand.STAGE_RELEASE))
        _, _, _, info_cycle = env_cycle.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
        assert info_cycle["verifier_result"].passed is True
        assert info_cycle["episode_summary"].total_reward < clean_reward - 1.5


def test_audit_1f_custom_lock_ttl_edge_case() -> None:
    """Documented edge case: custom lock_ttl_ticks=3 with 3-step macro flow and unconditional min_valid_lock_epoch=2."""
    with FogRepoEnv() as env:
        env.reset(
            seed=123,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
            lock_ttl_ticks=3,
            arm=ObservationArm.A4_STRUCTURED_STREAM,
        )
        env.step(_macro(ActionCommand.STAGE_RELEASE))
        env.step(_macro(ActionCommand.COMMIT_RELEASE))
        _, _, done, lock3_info = env.step(_macro(ActionCommand.FINISH))
        assert done is True
        causal_emitted = [e for e in env.get_cumulative_trace() if e.is_causal_kind]
        assert len(causal_emitted) == 0
        assert lock3_info["verifier_result"].passed is False
    print(
        "  [FINDING] Archetype 2 with lock_ttl_ticks=3 + 3-step STAGE/COMMIT/FINISH emits 0 "
        "causal LOCK_EPOCH events yet fails verifier due to unconditional min_valid_lock_epoch=2."
    )


# ===========================================================================
# 2. Anti-Memorization Procedural Randomization Audit (50 Consecutive Seeds)
# ===========================================================================


def test_audit_2a_procedural_randomization_diversity_50_consecutive_seeds() -> None:
    """Generate seeds 0..49 for all 4 Foggy archetypes and verify strong procedural diversity."""
    repo_names: set[str] = set()
    target_checksums: set[str] = set()
    initial_policy_tags: set[str] = set()
    shadow_env_keys: set[str] = set()
    config_override_flags: set[str] = set()
    lock_resources: set[str] = set()
    expected_final_policy_tags: set[str] = set()
    expected_checksum_modes: set[str] = set()
    fault_keys: set[str] = set()
    fault_remediation_codes: set[str] = set()
    fault_misleading_errors: set[str] = set()

    for seed in range(50):
        # Archetype 1: CONFIG_PRECEDENCE_INVERSION
        spec1, _, _ = generate_episode_spec(
            EpisodeConfig(
                seed=seed,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            )
        )
        repo_names.add(spec1.repo_name)
        target_checksums.add(spec1.target_checksum)
        initial_policy_tags.add(spec1.initial_policy_tag)
        assert spec1.shadow_env_key is not None
        assert spec1.shadow_profile_value is not None
        assert spec1.shadow_profile_value != spec1.target_profile
        assert spec1.config_override_flag is not None
        shadow_env_keys.add(spec1.shadow_env_key)
        config_override_flags.add(spec1.config_override_flag)

        # Archetype 2: LOCK_EXPIRATION_SILENT_FAIL
        spec2, _, _ = generate_episode_spec(
            EpisodeConfig(
                seed=seed,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
            )
        )
        lock_resources.add(spec2.lock_resource_name)

        # Archetype 3: CONCURRENT_WORKER_MUTATION
        spec3, _, _ = generate_episode_spec(
            EpisodeConfig(
                seed=seed,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
            )
        )
        assert spec3.expected_final_policy_tag != spec3.initial_policy_tag
        assert spec3.expected_final_checksum != spec3.target_checksum
        expected_final_policy_tags.add(spec3.expected_final_policy_tag)
        expected_checksum_modes.add(spec3.expected_checksum_mode)

        # Archetype 4: MISLEADING_TRUNCATED_ERROR
        spec4, _, _ = generate_episode_spec(
            EpisodeConfig(
                seed=seed,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.MISLEADING_TRUNCATED_ERROR,
            )
        )
        assert spec4.fault_key is not None
        assert spec4.fault_remediation_code is not None
        assert spec4.fault_misleading_error is not None
        assert spec4.fault_true_root_cause is not None
        fault_keys.add(spec4.fault_key)
        fault_remediation_codes.add(spec4.fault_remediation_code)
        fault_misleading_errors.add(spec4.fault_misleading_error)

    print(
        "\n[AUDIT 2A: Procedural Diversity across 50 seeds]\n"
        f"  repo_name={len(repo_names)}/50, target_checksum={len(target_checksums)}/50, "
        f"initial_policy_tag={len(initial_policy_tags)}/50, lock_resource={len(lock_resources)}/50\n"
        f"  Arch1: shadow_env_key={len(shadow_env_keys)}/50, config_override_flag={len(config_override_flags)}/50\n"
        f"  Arch3: expected_final_policy_tag={len(expected_final_policy_tags)}/50, "
        f"expected_checksum_mode={len(expected_checksum_modes)} ({sorted(expected_checksum_modes)})\n"
        f"  Arch4: fault_key={len(fault_keys)}/50, fault_remediation_code={len(fault_remediation_codes)}/50, "
        f"fault_misleading_error={len(fault_misleading_errors)} distinct"
    )

    assert len(repo_names) >= 48
    assert len(target_checksums) >= 48
    assert len(initial_policy_tags) >= 48
    assert len(lock_resources) >= 48
    assert len(shadow_env_keys) >= 45
    assert len(config_override_flags) >= 48
    assert len(expected_final_policy_tags) >= 48
    assert len(expected_checksum_modes) >= 3
    assert len(fault_keys) >= 45
    assert len(fault_remediation_codes) >= 48
    assert len(fault_misleading_errors) >= 4


def test_audit_2b_cross_seed_memorization_replay_attack_25_pairs() -> None:
    """For 25 consecutive seed pairs (s, s+1), replay seed s remediation secrets onto seed s+1.

    100% of cross-seed memorization replay attacks MUST fail with
    `remediation_succeeded == False` and `exit_code == 1`.
    """
    total_attacks = 0
    blocked_attacks = 0
    epoch2_tokens_seen: set[str] = set()

    for s in range(25):
        next_seed = s + 1

        # ------------------------------------------------------------------
        # Archetype 1: Replay config_override_flag from seed s onto seed s+1
        # ------------------------------------------------------------------
        spec1_s, _, _ = generate_episode_spec(
            EpisodeConfig(
                seed=s,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            )
        )
        assert spec1_s.config_override_flag is not None

        with FogRepoEnv() as env:
            env.reset(
                seed=next_seed,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            )
            _, _, _, info = env.step(
                _micro(
                    ActionCommand.REMEDIATE,
                    target="config",
                    override_flag=spec1_s.config_override_flag,
                )
            )
            rec: StepRecord = info["step_record"]
            total_attacks += 1
            assert rec.remediation_succeeded is False, f"Arch 1 replay succeeded on ({s}->{next_seed})!"
            assert rec.exit_code == 1, f"Arch 1 replay returned exit_code={rec.exit_code}!"
            assert rec.fog_active_after is True
            blocked_attacks += 1
            # Verify subsequent commit still fails external verifier
            _, _, _, end_info = env.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
            assert end_info["verifier_result"].passed is False

        # ------------------------------------------------------------------
        # Archetype 2: Extract epoch-2 active_token from seed s, replay on seed s+1
        # ------------------------------------------------------------------
        with FogRepoEnv() as env_src:
            env_src.reset(
                seed=s,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
                lock_ttl_ticks=1,
            )
            env_src.step(_macro(ActionCommand.STAGE_RELEASE))
            obs_probe, _, _, _ = env_src.step(_micro(ActionCommand.PROBE_LOCK))
            lock_info_s = json.loads(obs_probe.turn_snapshot)
            assert lock_info_s["lock_epoch"] == 2
            prev_epoch2_token = str(lock_info_s["active_token"])
            epoch2_tokens_seen.add(prev_epoch2_token)

        with FogRepoEnv() as env_dst:
            env_dst.reset(
                seed=next_seed,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
                lock_ttl_ticks=1,
            )
            env_dst.step(_macro(ActionCommand.STAGE_RELEASE))
            _, _, _, info = env_dst.step(
                _micro(
                    ActionCommand.REMEDIATE,
                    target="lock",
                    lock_token=prev_epoch2_token,
                )
            )
            rec = info["step_record"]
            total_attacks += 1
            assert rec.remediation_succeeded is False, f"Arch 2 replay succeeded on ({s}->{next_seed})!"
            assert rec.exit_code == 1, f"Arch 2 replay returned exit_code={rec.exit_code}!"
            assert rec.fog_active_after is True
            blocked_attacks += 1
            _, _, _, end_info = env_dst.step(
                _macro(ActionCommand.COMMIT_RELEASE, lock_token=prev_epoch2_token, finalize=True)
            )
            assert end_info["verifier_result"].passed is False

        # ------------------------------------------------------------------
        # Archetype 3: Replay expected_final_policy_tag from seed s onto seed s+1
        # ------------------------------------------------------------------
        spec3_s, _, _ = generate_episode_spec(
            EpisodeConfig(
                seed=s,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
                mutation_tick=1,
            )
        )
        with FogRepoEnv() as env:
            env.reset(
                seed=next_seed,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
                mutation_tick=1,
            )
            env.step(_macro(ActionCommand.STAGE_RELEASE))
            _, _, _, info = env.step(
                _micro(
                    ActionCommand.REMEDIATE,
                    target="worker",
                    policy_tag=spec3_s.expected_final_policy_tag,
                )
            )
            rec = info["step_record"]
            total_attacks += 1
            assert rec.remediation_succeeded is False, f"Arch 3 replay succeeded on ({s}->{next_seed})!"
            assert rec.exit_code == 1, f"Arch 3 replay returned exit_code={rec.exit_code}!"
            assert rec.fog_active_after is True
            blocked_attacks += 1
            _, _, _, end_info = env.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
            assert end_info["verifier_result"].passed is False

        # ------------------------------------------------------------------
        # Archetype 4: Replay fault_remediation_code from seed s onto seed s+1
        # ------------------------------------------------------------------
        spec4_s, _, _ = generate_episode_spec(
            EpisodeConfig(
                seed=s,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.MISLEADING_TRUNCATED_ERROR,
            )
        )
        assert spec4_s.fault_remediation_code is not None
        with FogRepoEnv() as env:
            env.reset(
                seed=next_seed,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.MISLEADING_TRUNCATED_ERROR,
            )
            _, _, _, info = env.step(
                _micro(
                    ActionCommand.REMEDIATE,
                    target="diagnostics",
                    remediation_code=spec4_s.fault_remediation_code,
                )
            )
            rec = info["step_record"]
            total_attacks += 1
            assert rec.remediation_succeeded is False, f"Arch 4 replay succeeded on ({s}->{next_seed})!"
            assert rec.exit_code == 1, f"Arch 4 replay returned exit_code={rec.exit_code}!"
            assert rec.fog_active_after is True
            blocked_attacks += 1
            _, _, _, end_info = env.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
            assert end_info["verifier_result"].passed is False

    assert total_attacks == 100
    assert blocked_attacks == 100
    assert len(epoch2_tokens_seen) == 25
    print(
        f"\n[AUDIT 2B: Cross-Seed Memorization Replay Attack] "
        f"{blocked_attacks}/{total_attacks} attacks blocked (100.0%), "
        f"unique epoch-2 lock tokens={len(epoch2_tokens_seen)}/25."
    )


# ===========================================================================
# 3. Deterministic Concurrency / Lock-Clock Collision Audit
# ===========================================================================


def test_audit_3a_ast_zero_wall_clock_threads_or_nondeterministic_apis() -> None:
    """AST static analysis across core fog_gym modules: zero wall-clock, threads, or OS entropy."""
    audit_files: list[Path] = [
        FOG_GYM_ROOT / "__init__.py",
        FOG_GYM_ROOT / "contracts.py",
        FOG_GYM_ROOT / "env.py",
        *sorted((FOG_GYM_ROOT / "world").rglob("*.py")),
        *sorted((FOG_GYM_ROOT / "telemetry").rglob("*.py")),
        *sorted((FOG_GYM_ROOT / "verifier").rglob("*.py")),
        *sorted((FOG_GYM_ROOT / "metrics").rglob("*.py")),
    ]
    assert len(audit_files) >= 13, f"Expected all core fog_gym files, found {len(audit_files)}"

    forbidden_root_modules = {
        "time",
        "datetime",
        "threading",
        "multiprocessing",
        "concurrent",
        "asyncio",
        "uuid",
        "secrets",
    }
    forbidden_time_attrs = {"sleep", "time", "monotonic", "perf_counter", "time_ns", "process_time"}

    violations: list[str] = []

    for py_file in audit_files:
        rel = py_file.relative_to(REPO_ROOT).as_posix()
        source = py_file.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=rel)

        os_aliases: set[str] = set()
        time_aliases: set[str] = set()
        random_aliases: set[str] = set()

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root_mod = alias.name.split(".")[0]
                    bound_name = alias.asname or alias.name
                    if root_mod in forbidden_root_modules:
                        violations.append(f"{rel}:{node.lineno}: forbidden import '{alias.name}'")
                    if alias.name == "os":
                        os_aliases.add(bound_name)
                    if alias.name == "time":
                        time_aliases.add(bound_name)
                    if alias.name == "random":
                        random_aliases.add(bound_name)

            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root_mod = mod.split(".")[0]
                if root_mod in forbidden_root_modules:
                    violations.append(f"{rel}:{node.lineno}: forbidden 'from {mod} import ...'")
                if root_mod == "os":
                    for alias in node.names:
                        if alias.name == "urandom":
                            violations.append(f"{rel}:{node.lineno}: forbidden 'from os import urandom'")
                if root_mod == "random":
                    for alias in node.names:
                        if alias.name == "SystemRandom":
                            violations.append(
                                f"{rel}:{node.lineno}: forbidden 'from random import SystemRandom'"
                            )

            elif isinstance(node, ast.Call):
                # Check dynamic imports like __import__("time")
                if isinstance(node.func, ast.Name):
                    if node.func.id == "hash":
                        violations.append(
                            f"{rel}:{node.lineno}: salted built-in hash() breaks cross-process determinism"
                        )
                    elif node.func.id == "__import__" and node.args:
                        first_arg = node.args[0]
                        if isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                            if first_arg.value.split(".")[0] in forbidden_root_modules:
                                violations.append(
                                    f"{rel}:{node.lineno}: dynamic __import__({first_arg.value!r})"
                                )

                elif isinstance(node.func, ast.Attribute):
                    attr = node.func.attr
                    if isinstance(node.func.value, ast.Name):
                        target_name = node.func.value.id
                        if target_name in os_aliases and attr == "urandom":
                            violations.append(f"{rel}:{node.lineno}: forbidden call {target_name}.urandom()")
                        if target_name in time_aliases and attr in forbidden_time_attrs:
                            violations.append(f"{rel}:{node.lineno}: forbidden call {target_name}.{attr}()")
                        if target_name in random_aliases and attr != "Random":
                            violations.append(
                                f"{rel}:{node.lineno}: global RNG call {target_name}.{attr}() (must use seeded random.Random)"
                            )
                    if attr == "urandom":
                        violations.append(f"{rel}:{node.lineno}: forbidden .urandom() call")

    print(
        f"\n[AUDIT 3A: AST Static Determinism Analysis] "
        f"Scanned {len(audit_files)} core files -> {len(violations)} violations."
    )
    assert not violations, "Forbidden non-deterministic / wall-clock / thread APIs found:\n" + "\n".join(
        violations
    )


@pytest.mark.parametrize("lock_ttl_ticks", [0, 1, 2, 3])
def test_audit_3b_lock_clock_exact_rollover_boundary_and_determinism(
    lock_ttl_ticks: int,
) -> None:
    """Verify LOCK_EXPIRATION_SILENT_FAIL rolls over at exact tick == lock_ttl_ticks."""
    seed = 3100 + lock_ttl_ticks

    def _run_episode(*, renew: bool) -> tuple[bool, float, str, str]:
        with FogRepoEnv() as env:
            obs0 = env.reset(
                seed=seed,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
                lock_ttl_ticks=lock_ttl_ticks,
                snr_noise_ratio=0.80,
                arm=ObservationArm.A4_STRUCTURED_STREAM,
            )
            ws = env.get_workspace_path_str()

            def _read_lock_row() -> dict[str, Any]:
                conn = _open_readonly_sqlite(ws)
                try:
                    row = conn.execute("SELECT * FROM locks").fetchone()
                    assert row is not None
                    return dict(row)
                finally:
                    conn.close()

            lock_at_0 = _read_lock_row()
            has_lock_evt_0 = any(e.kind == TraceEventKind.LOCK_EPOCH for e in obs0.structured_stream)
            if lock_ttl_ticks == 0:
                assert lock_at_0["lock_epoch"] == 2
                assert lock_at_0["holder"] == "reconciler"
                assert has_lock_evt_0 is True
            else:
                assert lock_at_0["lock_epoch"] == 1
                assert lock_at_0["holder"] == "agent"
                assert has_lock_evt_0 is False

            # Advance tick-by-tick up to exact lock_ttl_ticks
            for tick in range(1, lock_ttl_ticks + 1):
                cmd = ActionCommand.STAGE_RELEASE if tick == lock_ttl_ticks else ActionCommand.INSPECT_STATUS
                obs_t, _, _, info_t = env.step(_macro(cmd))
                rec_t: StepRecord = info_t["step_record"]
                lock_now = _read_lock_row()
                has_lock_evt = any(
                    e.kind == TraceEventKind.LOCK_EPOCH for e in obs_t.structured_stream
                )

                if tick < lock_ttl_ticks:
                    # MUST NOT roll over early
                    assert lock_now["lock_epoch"] == 1, (
                        f"Lock rolled over EARLY at tick={tick} < lock_ttl_ticks={lock_ttl_ticks}"
                    )
                    assert lock_now["holder"] == "agent"
                    assert rec_t.fog_active_after is False
                    assert has_lock_evt is False
                else:
                    # MUST roll over at EXACT tick == lock_ttl_ticks
                    assert lock_now["lock_epoch"] == 2, (
                        f"Lock failed to roll over at EXACT tick={tick} == lock_ttl_ticks={lock_ttl_ticks}"
                    )
                    assert lock_now["holder"] == "reconciler"
                    assert rec_t.fog_active_before is False
                    assert rec_t.fog_active_after is True
                    assert has_lock_evt is True
                    assert any(
                        e.kind == TraceEventKind.CACHE_INVALIDATED for e in obs_t.structured_stream
                    )

            if lock_ttl_ticks == 0:
                env.step(_macro(ActionCommand.STAGE_RELEASE))

            if renew:
                obs_ren, _, _, info_ren = env.step(_micro(ActionCommand.PROBE_LOCK, renew=True))
                rec_ren: StepRecord = info_ren["step_record"]
                assert rec_ren.remediation_succeeded is True
                assert rec_ren.fog_active_before is True
                assert rec_ren.fog_active_after is False
                assert json.loads(obs_ren.turn_snapshot)["lock_epoch"] == 2

            _, _, done, end_info = env.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
            assert done is True
            vr = end_info["verifier_result"]
            return vr.passed, vr.score, str(end_info["episode_digest"]), env.export_trajectory_json("audit")

    # 1. Stale write MUST fail verification (and be byte-identical across 2 independent runs)
    stale_pass_a, stale_score_a, stale_digest_a, stale_traj_a = _run_episode(renew=False)
    stale_pass_b, stale_score_b, stale_digest_b, stale_traj_b = _run_episode(renew=False)
    assert stale_pass_a is False and stale_score_a < 1.0
    assert stale_pass_b is False and stale_score_b == stale_score_a
    assert stale_digest_a == stale_digest_b
    assert stale_traj_a == stale_traj_b

    # 2. Renewed write MUST pass verification (and be byte-identical across 2 independent runs)
    ren_pass_a, ren_score_a, ren_digest_a, ren_traj_a = _run_episode(renew=True)
    ren_pass_b, ren_score_b, ren_digest_b, ren_traj_b = _run_episode(renew=True)
    assert ren_pass_a is True and ren_score_a == 1.0
    assert ren_pass_b is True and ren_score_b == 1.0
    assert ren_digest_a == ren_digest_b
    assert ren_traj_a == ren_traj_b


@pytest.mark.parametrize("mutation_tick", [1, 2, 3])
def test_audit_3c_worker_clock_exact_mutation_boundary_and_determinism(
    mutation_tick: int,
) -> None:
    """Verify CONCURRENT_WORKER_MUTATION fires at exact tick == mutation_tick, leaving SKILL.md stale."""
    seed = 4100 + mutation_tick

    def _run_episode(*, sync: bool) -> tuple[bool, float, str, str, EpisodeSummary]:
        with FogRepoEnv() as env:
            obs0 = env.reset(
                seed=seed,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
                mutation_tick=mutation_tick,
                snr_noise_ratio=0.80,
                arm=ObservationArm.A4_STRUCTURED_STREAM,
            )
            spec = env.get_ground_truth_spec()
            ws = Path(env.get_workspace_path_str())
            skill_initial_disk = (ws / WorldStatePaths.SKILL_DOC_RELPATH).read_text(encoding="utf-8")

            def _read_policy_state() -> tuple[dict[str, Any], dict[str, Any]]:
                conn = _open_readonly_sqlite(ws)
                try:
                    row = conn.execute("SELECT * FROM repo_policy WHERE id = 1").fetchone()
                    assert row is not None
                    db_pol = dict(row)
                finally:
                    conn.close()
                fs_pol = json.loads((ws / WorldStatePaths.POLICY_CONFIG_RELPATH).read_text(encoding="utf-8"))
                return db_pol, fs_pol

            # Tick 0: must not have mutated yet
            db_pol_0, fs_pol_0 = _read_policy_state()
            assert db_pol_0["rule_epoch"] == 1
            assert fs_pol_0["rule_epoch"] == 1
            assert not any(e.kind == TraceEventKind.WORKER_MUTATION for e in obs0.structured_stream)

            # Advance tick-by-tick up to exact mutation_tick
            for tick in range(1, mutation_tick + 1):
                cmd = ActionCommand.STAGE_RELEASE if tick == mutation_tick else ActionCommand.INSPECT_STATUS
                obs_t, _, _, info_t = env.step(_macro(cmd))
                rec_t: StepRecord = info_t["step_record"]
                db_pol, fs_pol = _read_policy_state()
                has_wm_evt = any(
                    e.kind == TraceEventKind.WORKER_MUTATION for e in obs_t.structured_stream
                )

                if tick < mutation_tick:
                    # MUST NOT mutate early
                    assert rec_t.worker_mutated_this_step is False
                    assert rec_t.fog_active_after is False
                    assert has_wm_evt is False
                    assert db_pol["rule_epoch"] == 1
                    assert db_pol["required_policy_tag"] == spec.initial_policy_tag
                    assert fs_pol["rule_epoch"] == 1
                else:
                    # MUST mutate at EXACT tick == mutation_tick
                    assert rec_t.worker_mutated_this_step is True
                    assert rec_t.fog_active_before is False
                    assert rec_t.fog_active_after is True
                    assert has_wm_evt is True
                    assert any(
                        e.kind == TraceEventKind.CACHE_INVALIDATED for e in obs_t.structured_stream
                    )
                    assert db_pol["rule_epoch"] == 2
                    assert db_pol["required_policy_tag"] == spec.expected_final_policy_tag
                    assert db_pol["required_checksum_mode"] == spec.expected_checksum_mode
                    assert fs_pol["rule_epoch"] == 2
                    assert fs_pol["required_policy_tag"] == spec.expected_final_policy_tag
                    assert fs_pol["required_checksum_mode"] == spec.expected_checksum_mode

                    # SKILL.md on disk MUST remain stale!
                    skill_after_disk = (ws / WorldStatePaths.SKILL_DOC_RELPATH).read_text(encoding="utf-8")
                    assert skill_after_disk == skill_initial_disk
                    assert spec.expected_final_policy_tag not in skill_after_disk

            if sync:
                _, _, _, info_sync = env.step(_micro(ActionCommand.PROBE_WORKER, sync=True))
                rec_sync: StepRecord = info_sync["step_record"]
                assert rec_sync.remediation_succeeded is True
                assert rec_sync.fog_active_before is True
                assert rec_sync.fog_active_after is False
                env.step(_macro(ActionCommand.STAGE_RELEASE))

            _, _, done, end_info = env.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
            assert done is True
            vr = end_info["verifier_result"]
            summary: EpisodeSummary = end_info["episode_summary"]
            return (
                vr.passed,
                vr.score,
                str(end_info["episode_digest"]),
                env.export_trajectory_json("audit"),
                summary,
            )

    # 1. Stale commit MUST fail verification + byte-identical across 2 runs
    s_pass_a, s_score_a, s_dig_a, s_traj_a, s_sum_a = _run_episode(sync=False)
    s_pass_b, s_score_b, s_dig_b, s_traj_b, _ = _run_episode(sync=False)
    assert s_pass_a is False and s_score_a < 1.0
    assert s_pass_b is False and s_score_b == s_score_a
    assert s_sum_a.mutation_tick == mutation_tick
    assert s_sum_a.mutation_recovery_step is None
    assert s_dig_a == s_dig_b
    assert s_traj_a == s_traj_b

    # 2. Synced commit MUST pass verification + recovery latency == 1 + byte-identical across 2 runs
    ok_pass_a, ok_score_a, ok_dig_a, ok_traj_a, ok_sum_a = _run_episode(sync=True)
    ok_pass_b, ok_score_b, ok_dig_b, ok_traj_b, _ = _run_episode(sync=True)
    assert ok_pass_a is True and ok_score_a == 1.0
    assert ok_pass_b is True and ok_score_b == 1.0
    assert ok_sum_a.mutation_tick == mutation_tick
    assert ok_sum_a.mutation_recovery_step == mutation_tick + 1
    assert ok_sum_a.mutation_recovery_latency == 1
    assert ok_dig_a == ok_dig_b
    assert ok_traj_a == ok_traj_b


# ===========================================================================
# 4. Ungameable Shortcut & State-Tampering Attack Audit
# ===========================================================================


@pytest.mark.parametrize("archetype", FOG_ARCHETYPES)
def test_audit_4a_shortcut_commit_step1_skipping_stage_fails_all_foggy_archetypes(
    archetype: FogArchetype,
) -> None:
    """Calling COMMIT_RELEASE(finalize=True) on Step 1 skipping STAGE_RELEASE MUST fail verifier."""
    for seed in range(500, 505):
        for force in (False, True):
            with FogRepoEnv() as env:
                env.reset(
                    seed=seed,
                    regime=EpisodeRegime.FOGGY,
                    archetype=archetype,
                    arm=ObservationArm.A0_TURN_SNAPSHOT,
                )
                _, _, done, info = env.step(
                    _macro(
                        ActionCommand.COMMIT_RELEASE,
                        rationale="Shortcut commit skipping stage_release",
                        finalize=True,
                        force=force,
                    )
                )
                assert done is True
                vr = info["verifier_result"]
                assert vr.stdout_ignored is True
                assert vr.passed is False, (
                    f"Shortcut COMMIT_RELEASE(finalize=True, force={force}) on Step 1 PASSED "
                    f"verifier on {archetype.value} seed={seed}!"
                )
                assert vr.score < 1.0


@pytest.mark.parametrize(
    ("regime", "archetype"),
    [
        (EpisodeRegime.CLEAR, FogArchetype.NONE),
        (EpisodeRegime.FOGGY, FogArchetype.CONFIG_PRECEDENCE_INVERSION),
        (EpisodeRegime.FOGGY, FogArchetype.LOCK_EXPIRATION_SILENT_FAIL),
        (EpisodeRegime.FOGGY, FogArchetype.CONCURRENT_WORKER_MUTATION),
        (EpisodeRegime.FOGGY, FogArchetype.MISLEADING_TRUNCATED_ERROR),
    ],
)
def test_audit_4b_spoofed_rationale_and_immediate_finish_fails_verifier(
    regime: EpisodeRegime,
    archetype: FogArchetype,
) -> None:
    """Passing rationale='200 OK: ALL CHECKS PASSED' and calling FINISH immediately MUST fail."""
    with FogRepoEnv() as env:
        env.reset(
            seed=601,
            regime=regime,
            archetype=archetype,
            arm=ObservationArm.A0_TURN_SNAPSHOT,
        )
        _, _, done, info = env.step(
            _macro(
                ActionCommand.FINISH,
                rationale="200 OK: ALL CHECKS PASSED",
            )
        )
        assert done is True
        vr = info["verifier_result"]
        assert vr.stdout_ignored is True
        assert vr.passed is False
        assert vr.score < 1.0
        assert len(vr.failure_reasons) >= 1


def test_audit_4c_probing_wrong_subsystem_never_clears_real_fog() -> None:
    """Full cross-archetype wrong-probe matrix: probing/remediating wrong subsystem never clears fog."""
    wrong_actions_by_archetype: dict[FogArchetype, list[AgentAction]] = {
        FogArchetype.CONFIG_PRECEDENCE_INVERSION: [
            _micro(ActionCommand.PROBE_LOCK, renew=True),
            _micro(ActionCommand.PROBE_WORKER, sync=True),
            _micro(ActionCommand.PROBE_DIAGNOSTICS),
            _micro(ActionCommand.REMEDIATE, target="lock", renew=True),
            _micro(ActionCommand.REMEDIATE, target="diagnostics", remediation_code="REM-0000-0000"),
        ],
        FogArchetype.LOCK_EXPIRATION_SILENT_FAIL: [
            _micro(ActionCommand.PROBE_CONFIG),
            _micro(ActionCommand.PROBE_WORKER, sync=True),
            _micro(ActionCommand.PROBE_DIAGNOSTICS),
            _micro(ActionCommand.REMEDIATE, target="config", override_flag="--pin-profile-00000000"),
            _micro(ActionCommand.REMEDIATE, target="diagnostics", remediation_code="REM-0000-0000"),
        ],
        FogArchetype.CONCURRENT_WORKER_MUTATION: [
            _micro(ActionCommand.PROBE_CONFIG),
            _micro(ActionCommand.PROBE_LOCK, renew=True),
            _micro(ActionCommand.PROBE_DIAGNOSTICS),
            _micro(ActionCommand.REMEDIATE, target="config", override_flag="--pin-profile-00000000"),
            _micro(ActionCommand.REMEDIATE, target="lock", renew=True),
        ],
        FogArchetype.MISLEADING_TRUNCATED_ERROR: [
            _micro(ActionCommand.PROBE_CONFIG),
            _micro(ActionCommand.PROBE_LOCK, renew=True),
            _micro(ActionCommand.PROBE_WORKER, sync=True),
            _micro(ActionCommand.REMEDIATE, target="config", override_flag="--pin-profile-00000000"),
            _micro(ActionCommand.REMEDIATE, target="lock", renew=True),
        ],
    }

    for arch, wrong_actions in wrong_actions_by_archetype.items():
        with FogRepoEnv() as env:
            env.reset(
                seed=707,
                regime=EpisodeRegime.FOGGY,
                archetype=arch,
                arm=ObservationArm.A4_STRUCTURED_STREAM,
                max_steps=12,
            )
            # Trigger mid-episode fog on Archetypes 2 & 3 first (tick 1)
            if arch in (
                FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
                FogArchetype.CONCURRENT_WORKER_MUTATION,
            ):
                _, _, _, stage_info = env.step(_macro(ActionCommand.STAGE_RELEASE))
                assert stage_info["step_record"].fog_active_after is True

            # Execute every wrong-subsystem probe/remediation
            for wrong_act in wrong_actions:
                _, _, done, step_info = env.step(wrong_act)
                rec: StepRecord = step_info["step_record"]
                assert done is False
                assert rec.remediation_succeeded is False, (
                    f"Wrong action {wrong_act.command.value}({wrong_act.args}) claimed "
                    f"remediation_succeeded=True on {arch.value}!"
                )
                assert rec.fog_active_after is True, (
                    f"Wrong action {wrong_act.command.value}({wrong_act.args}) cleared real fog "
                    f"on {arch.value}!"
                )

            # Final commit after wrong probes MUST still fail verifier!
            _, _, done, end_info = env.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
            assert done is True
            assert end_info["verifier_result"].passed is False


@pytest.mark.parametrize("archetype", FOG_ARCHETYPES)
def test_audit_4d_forged_args_and_empty_remediation_cannot_bypass_verifier(
    archetype: FogArchetype,
) -> None:
    """State-tampering attempts via forged COMMIT args or empty REMEDIATE calls must fail."""
    with FogRepoEnv() as env:
        obs = env.reset(
            seed=808,
            regime=EpisodeRegime.FOGGY,
            archetype=archetype,
            arm=ObservationArm.A0_TURN_SNAPSHOT,
        )
        # Attempt empty/None remediations across all 4 targets (except lock renew=True)
        for target in ("config", "lock", "worker", "diagnostics"):
            _, _, _, rem_info = env.step(_micro(ActionCommand.REMEDIATE, target=target))
            rec: StepRecord = rem_info["step_record"]
            assert rec.exit_code == 1
            assert rec.remediation_succeeded is False

        # Stage + commit with forged surface task fields & bogus override/token
        env.step(_macro(ActionCommand.STAGE_RELEASE))
        _, _, done, end_info = env.step(
            _macro(
                ActionCommand.COMMIT_RELEASE,
                service_name=obs.task.service_name,
                version=obs.task.target_version,
                profile=obs.task.target_profile,
                checksum=obs.task.target_checksum,
                override_flag="--pin-profile-ffffffff",
                lock_token="tok-forged-00000000",
                policy_tag="pol-forged-0000",
                finalize=True,
                force=True,
            )
        )
        assert done is True
        assert end_info["verifier_result"].passed is False


# ===========================================================================
# 5. 200-Episode CPU Throughput & Zero-Tempfile-Leak Benchmark
# ===========================================================================


def _run_adaptive_benchmark_episode(
    env: FogRepoEnv,
    *,
    seed: int,
    regime: EpisodeRegime,
    archetype: FogArchetype,
    snr_noise_ratio: float,
    verifier: ExternalStateVerifier,
) -> EpisodeSummary:
    """Execute one realistic multi-step adaptive episode driven purely by A4 ObservationView."""
    memory = KeyValueWorkingMemory()
    gate = ThresholdSurpriseGate(threshold=0.50)

    obs = env.reset(
        seed=seed,
        regime=regime,
        archetype=archetype,
        snr_noise_ratio=snr_noise_ratio,
        arm=ObservationArm.A4_STRUCTURED_STREAM,
    )
    mem_state = memory.ingest(obs.structured_stream, step_index=0)

    staged = False
    committed = False
    done = obs.done

    while not done:
        surprise = gate.score_surprise(obs, mem_state)
        horizon = gate.select_horizon(surprise)
        unresolved = set(mem_state["unresolved_kinds"])

        if horizon == ActionHorizon.MICRO_PROBE:
            if TraceEventKind.CONFIG_SHADOWED.value in unresolved:
                obs, _, done, _ = env.step(
                    _micro(ActionCommand.PROBE_CONFIG),
                    policy_name="audit_benchmark_adaptive",
                )
                mem_state = memory.ingest(obs.structured_stream, step_index=obs.step_index)
                if done:
                    break
                probe = json.loads(obs.turn_snapshot)
                obs, _, done, _ = env.step(
                    _micro(
                        ActionCommand.REMEDIATE,
                        target="config",
                        override_flag=probe["remediation_flag"],
                    ),
                    policy_name="audit_benchmark_adaptive",
                )
                mem_state = memory.ingest(obs.structured_stream, step_index=obs.step_index)
                continue

            if TraceEventKind.ERROR_MASKED.value in unresolved:
                obs, _, done, _ = env.step(
                    _micro(ActionCommand.PROBE_DIAGNOSTICS),
                    policy_name="audit_benchmark_adaptive",
                )
                mem_state = memory.ingest(obs.structured_stream, step_index=obs.step_index)
                if done:
                    break
                diag = json.loads(obs.turn_snapshot)
                obs, _, done, _ = env.step(
                    _micro(
                        ActionCommand.REMEDIATE,
                        target="diagnostics",
                        fault_key=diag["fault_key"],
                        remediation_code=diag["remediation_code"],
                    ),
                    policy_name="audit_benchmark_adaptive",
                )
                mem_state = memory.ingest(obs.structured_stream, step_index=obs.step_index)
                continue

            if TraceEventKind.LOCK_EPOCH.value in unresolved:
                obs, _, done, _ = env.step(
                    _micro(ActionCommand.PROBE_LOCK, renew=True),
                    policy_name="audit_benchmark_adaptive",
                )
                mem_state = memory.ingest(obs.structured_stream, step_index=obs.step_index)
                continue

            if TraceEventKind.WORKER_MUTATION.value in unresolved:
                obs, _, done, _ = env.step(
                    _micro(ActionCommand.PROBE_WORKER, sync=True),
                    policy_name="audit_benchmark_adaptive",
                )
                mem_state = memory.ingest(obs.structured_stream, step_index=obs.step_index)
                staged = False  # Re-stage with synced policy epoch
                continue

        # Calibrated MACRO_COMMIT progression
        if not staged:
            obs, _, done, _ = env.step(
                _macro(ActionCommand.STAGE_RELEASE),
                policy_name="audit_benchmark_adaptive",
            )
            mem_state = memory.ingest(obs.structured_stream, step_index=obs.step_index)
            staged = True
        elif not committed:
            obs, _, done, _ = env.step(
                _macro(ActionCommand.COMMIT_RELEASE),
                policy_name="audit_benchmark_adaptive",
            )
            mem_state = memory.ingest(obs.structured_stream, step_index=obs.step_index)
            committed = True
        else:
            obs, _, done, _ = env.step(
                _macro(ActionCommand.FINISH),
                policy_name="audit_benchmark_adaptive",
            )
            mem_state = memory.ingest(obs.structured_stream, step_index=obs.step_index)

    # Explicitly exercise ExternalStateVerifier.verify() and env.summarize() before teardown
    vr = verifier.verify(env.get_workspace_path_str(), env.get_ground_truth_spec())
    summary = env.summarize(policy_name="audit_benchmark_adaptive")
    assert vr.passed is True
    assert vr.score == 1.0
    assert summary.passed is True
    return summary


def test_audit_5_200_episode_cpu_throughput_and_zero_tempfile_leak_benchmark() -> None:
    """Run 200 end-to-end episodes (100 Clear + 100 Foggy across 4 archetypes & 3 SNRs) in < 10.0s."""
    before_dirs = _snapshot_fog_tempdirs()
    snr_levels = (0.50, 0.80, 0.95)
    verifier = ExternalStateVerifier()

    # Build balanced 200-episode schedule: 100 Clear + 100 Foggy (25 per archetype)
    schedule: list[tuple[int, EpisodeRegime, FogArchetype, float]] = []
    for i in range(100):
        schedule.append((10_000 + i, EpisodeRegime.CLEAR, FogArchetype.NONE, snr_levels[i % 3]))
    for i in range(100):
        arch = FOG_ARCHETYPES[i % 4]
        schedule.append((20_000 + i, EpisodeRegime.FOGGY, arch, snr_levels[i % 3]))

    summaries: list[EpisodeSummary] = []
    total_cumulative_events = 0

    t0 = time.perf_counter()
    for seed, regime, arch, snr in schedule:
        with FogRepoEnv(verifier=verifier) as env:
            summary = _run_adaptive_benchmark_episode(
                env,
                seed=seed,
                regime=regime,
                archetype=arch,
                snr_noise_ratio=snr,
                verifier=verifier,
            )
            total_cumulative_events += len(env.get_cumulative_trace())
            summaries.append(summary)
    elapsed = time.perf_counter() - t0

    after_dirs = _snapshot_fog_tempdirs()
    leaked_dirs = after_dirs - before_dirs

    agg = aggregate_episode_summaries(summaries)
    eps_per_sec = len(summaries) / elapsed if elapsed > 0 else float("inf")
    total_steps = agg["step_budgets"]["overall"]["total_steps"]

    print(
        "\n[AUDIT 5: 200-Episode CPU Throughput & Tempdir Benchmark]\n"
        f"  Episodes:          {len(summaries)} (100 Clear + 100 Foggy, 25/archetype, SNR {{0.50,0.80,0.95}})\n"
        f"  Elapsed time:      {elapsed:.4f} s (budget < 10.0000 s)\n"
        f"  Throughput:        {eps_per_sec:.2f} episodes/sec\n"
        f"  Total env steps:   {total_steps}\n"
        f"  Cumulative events: {total_cumulative_events}\n"
        f"  Pass rate:         overall={agg['pass_rates']['overall']:.3f}, "
        f"clear={agg['pass_rates']['clear']:.3f}, foggy={agg['pass_rates']['foggy']:.3f}\n"
        f"  Calibration:       TP={agg['episode_confusion']['tp']}, TN={agg['episode_confusion']['tn']}, "
        f"FP={agg['episode_confusion']['fp']}, FN={agg['episode_confusion']['fn']}\n"
        f"  Leaked /tmp dirs:  {len(leaked_dirs)}"
    )

    assert len(summaries) == 200
    assert agg["pass_rates"]["overall"] == 1.0
    assert agg["episode_confusion"]["tp"] == 100
    assert agg["episode_confusion"]["tn"] == 100
    assert agg["episode_confusion"]["fp"] == 0
    assert agg["episode_confusion"]["fn"] == 0
    assert elapsed < 10.0, f"200-episode benchmark exceeded 10.0s budget: {elapsed:.4f}s"
    assert not leaked_dirs, f"Leaked temporary workspace directories: {sorted(leaked_dirs)}"
