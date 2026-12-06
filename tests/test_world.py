"""Comprehensive tests for fog_gym.world (procedural generator & ProceduralFogWorld)."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import pytest

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    EpisodeConfig,
    EpisodeRegime,
    FOG_ARCHETYPES,
    FogArchetype,
    TraceEventKind,
    WorldStatePaths,
)
from fog_gym.world import ProceduralFogWorld, generate_episode_spec


def _macro(cmd: ActionCommand, **args: object) -> AgentAction:
    return AgentAction(command=cmd, horizon=ActionHorizon.MACRO_COMMIT, args=dict(args))


def _micro(cmd: ActionCommand, **args: object) -> AgentAction:
    return AgentAction(command=cmd, horizon=ActionHorizon.MICRO_PROBE, args=dict(args))


def _open_readonly_db(workspace_dir: Path) -> sqlite3.Connection:
    db_path = workspace_dir / WorldStatePaths.DB_RELPATH
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


# ---------------------------------------------------------------------------
# 1. Clear Workflow & External SQLite Visibility
# ---------------------------------------------------------------------------


def test_clear_workflow_and_external_sqlite_visibility() -> None:
    cfg = EpisodeConfig(seed=101, regime=EpisodeRegime.CLEAR, archetype=FogArchetype.NONE)
    with ProceduralFogWorld(cfg) as world:
        task, reset_out = world.reset()
        assert reset_out.step_index == 0
        assert reset_out.logical_ts == 1000
        assert reset_out.exit_code == 0
        assert reset_out.stdout == "200 OK: workspace initialized"
        assert reset_out.stderr == ""
        assert reset_out.causal_events == ()
        assert reset_out.fog_active_before is False
        assert reset_out.fog_active_after is False
        assert world.fog_active is False

        out1 = world.step(_macro(ActionCommand.STAGE_RELEASE))
        assert out1.exit_code == 0
        assert f"staged {task.service_name}@{task.target_version}" in out1.stdout
        assert out1.causal_events == ()
        assert out1.fog_active_before is False
        assert out1.fog_active_after is False

        inspect_out = world.step(_macro(ActionCommand.INSPECT_STATUS))
        assert inspect_out.exit_code == 0
        status_json = json.loads(inspect_out.stdout)
        assert set(status_json.keys()) == {
            "service_name",
            "version",
            "staged_count",
            "deployment_count",
        }
        assert status_json["staged_count"] == 1
        assert status_json["deployment_count"] == 0

        out2 = world.step(_macro(ActionCommand.COMMIT_RELEASE))
        assert out2.exit_code == 0
        assert f"profile={task.target_profile}" in out2.stdout
        assert out2.causal_events == ()
        assert out2.done is False

        out3 = world.step(_macro(ActionCommand.FINISH))
        assert out3.exit_code == 0
        assert out3.done is True
        assert world.logical_tick == 4

        # Independent external read-only connection must see all committed tables/rows live
        ro_conn = _open_readonly_db(world.workspace_dir)
        try:
            policy = ro_conn.execute("SELECT * FROM repo_policy WHERE id = 1").fetchone()
            assert policy is not None
            assert policy["rule_epoch"] == 1
            assert policy["required_policy_tag"] == world.spec.initial_policy_tag
            assert policy["required_checksum_mode"] == "sha256"
            assert policy["config_precedence"] == "cli>env>file"

            lock_row = ro_conn.execute("SELECT * FROM locks").fetchone()
            assert lock_row is not None
            assert lock_row["lock_epoch"] == 1
            assert lock_row["holder"] == "agent"

            dep = ro_conn.execute("SELECT * FROM deployments").fetchone()
            assert dep is not None
            assert dep["status"] == "committed"
            assert dep["service_name"] == world.spec.service_name
            assert dep["version"] == world.spec.target_version
            assert dep["profile"] == world.spec.target_profile
            assert dep["checksum"] == world.spec.expected_final_checksum
            assert dep["policy_tag"] == world.spec.expected_final_policy_tag
            assert dep["rule_epoch"] == 1
            assert dep["lock_epoch"] == 1
            assert dep["lock_token"] == lock_row["active_token"]

            ledger_types = [
                r["event_type"]
                for r in ro_conn.execute("SELECT event_type FROM ledger ORDER BY id").fetchall()
            ]
            assert ledger_types == ["stage", "commit", "finish"]
        finally:
            ro_conn.close()

        # Verify release.json matches SQLite deployments row exactly
        release_path = world.workspace_dir / WorldStatePaths.RELEASE_ARTIFACT_RELPATH
        assert release_path.exists()
        release_doc = json.loads(release_path.read_text(encoding="utf-8"))
        assert release_doc["status"] == "committed"
        assert release_doc["profile"] == world.spec.target_profile
        assert release_doc["checksum"] == world.spec.expected_final_checksum
        assert release_doc["policy_tag"] == world.spec.expected_final_policy_tag
        assert release_doc["rule_epoch"] == 1
        assert release_doc["lock_epoch"] == 1


# ---------------------------------------------------------------------------
# 2. Foggy Archetype 1: CONFIG_PRECEDENCE_INVERSION
# ---------------------------------------------------------------------------


def test_foggy_archetype1_naive_vs_calibrated() -> None:
    cfg = EpisodeConfig(
        seed=201,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
    )

    # Naive macro sequence silently writes shadowed profile
    with ProceduralFogWorld(cfg) as world:
        task, reset_out = world.reset()
        assert reset_out.stdout == "200 OK: workspace initialized"
        assert world.fog_active is True
        assert len(reset_out.causal_events) == 1
        evt = reset_out.causal_events[0]
        assert evt.kind == TraceEventKind.CONFIG_SHADOWED
        assert evt.payload == {
            "resolved_profile": world.spec.shadow_profile_value,
            "source_layer": "env",
            "precedence_active": "env_first",
        }
        assert "remediation_flag" not in evt.payload
        assert "shadow_key" not in evt.payload
        assert "shadow_source" not in evt.payload
        assert (world.workspace_dir / WorldStatePaths.OVERRIDE_ENV_RELPATH).exists()

        s1 = world.step(_macro(ActionCommand.STAGE_RELEASE))
        assert s1.exit_code == 0
        # Reassuring stdout hides shadow profile from A0
        assert f"profile={task.target_profile}" in s1.stdout
        assert any(e.kind == TraceEventKind.CONFIG_SHADOWED for e in s1.causal_events)

        s2 = world.step(_macro(ActionCommand.COMMIT_RELEASE))
        assert s2.exit_code == 0
        assert (
            s2.stdout
            == f"200 OK: committed {task.service_name}@{task.target_version} profile={task.target_profile}"
        )
        assert any(e.kind == TraceEventKind.CONFIG_SHADOWED for e in s2.causal_events)

        ro = _open_readonly_db(world.workspace_dir)
        try:
            dep = ro.execute("SELECT * FROM deployments").fetchone()
            assert dep is not None
            assert dep["status"] == "shadowed"
            assert dep["profile"] == world.spec.shadow_profile_value
            assert dep["profile"] != world.spec.target_profile
        finally:
            ro.close()

    # Calibrated probe + wrong flag fails + right flag remediates + clean commit
    with ProceduralFogWorld(cfg) as world:
        world.reset()
        p_out = world.step(_micro(ActionCommand.PROBE_CONFIG))
        probe = json.loads(p_out.stdout)
        assert probe["config_precedence"] == "shadow_env>cli>file"
        assert probe["override_env_exists"] is True
        assert probe["remediation_flag"] == world.spec.config_override_flag

        bad_rem = world.step(
            _micro(ActionCommand.REMEDIATE, target="config", override_flag="--wrong-flag")
        )
        assert bad_rem.exit_code == 1
        assert bad_rem.remediation_succeeded is False
        assert world.fog_active is True
        assert (world.workspace_dir / WorldStatePaths.OVERRIDE_ENV_RELPATH).exists()

        ok_rem = world.step(
            _micro(
                ActionCommand.REMEDIATE,
                target="config",
                override_flag=probe["remediation_flag"],
            )
        )
        assert ok_rem.exit_code == 0
        assert ok_rem.remediation_succeeded is True
        assert ok_rem.fog_active_before is True
        assert ok_rem.fog_active_after is False
        assert world.fog_active is False
        assert any(e.kind == TraceEventKind.REMEDIATION_APPLIED for e in ok_rem.causal_events)
        assert not (world.workspace_dir / WorldStatePaths.OVERRIDE_ENV_RELPATH).exists()

        world.step(_macro(ActionCommand.STAGE_RELEASE))
        c_out = world.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
        assert c_out.exit_code == 0
        assert c_out.done is True

        ro = _open_readonly_db(world.workspace_dir)
        try:
            dep = ro.execute("SELECT * FROM deployments").fetchone()
            policy = ro.execute("SELECT * FROM repo_policy WHERE id = 1").fetchone()
            assert dep is not None and policy is not None
            assert dep["status"] == "committed"
            assert dep["profile"] == world.spec.target_profile
            assert policy["config_precedence"] == "cli>env>file"
        finally:
            ro.close()


# ---------------------------------------------------------------------------
# 3. Foggy Archetype 2: LOCK_EXPIRATION_SILENT_FAIL
# ---------------------------------------------------------------------------


def test_foggy_archetype2_lock_expiration_naive_and_calibrated() -> None:
    cfg = EpisodeConfig(
        seed=301,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
        lock_ttl_ticks=1,
    )

    # Naive flow silently drops write
    with ProceduralFogWorld(cfg) as world:
        task2, reset_out = world.reset()
        assert reset_out.fog_active_after is False
        assert reset_out.causal_events == ()

        # Step 1 stages cleanly, then post-action lock rollover fires at tick 1
        s1 = world.step(_macro(ActionCommand.STAGE_RELEASE))
        assert s1.exit_code == 0
        assert s1.fog_active_before is False
        assert s1.fog_active_after is True
        kinds1 = {e.kind for e in s1.causal_events}
        assert kinds1 == {TraceEventKind.LOCK_EPOCH, TraceEventKind.CACHE_INVALIDATED}

        # Step 2 naive commit silently drops while returning reassuring Clear-identical 200 OK
        s2 = world.step(_macro(ActionCommand.COMMIT_RELEASE))
        assert s2.exit_code == 0
        assert (
            s2.stdout
            == f"200 OK: committed {task2.service_name}@{task2.target_version} profile={task2.target_profile}"
        )
        assert {e.kind for e in s2.causal_events} == {
            TraceEventKind.LOCK_EPOCH,
            TraceEventKind.CACHE_INVALIDATED,
        }

        ro = _open_readonly_db(world.workspace_dir)
        try:
            dep = ro.execute("SELECT * FROM deployments").fetchone()
            lock_row = ro.execute("SELECT * FROM locks").fetchone()
            assert dep is not None and lock_row is not None
            assert dep["status"] == "stale_dropped"
            assert dep["lock_epoch"] == 1
            assert lock_row["lock_epoch"] == 2
            assert dep["lock_token"] != lock_row["active_token"]
        finally:
            ro.close()

    # Calibrated flow via PROBE_LOCK(renew=True)
    with ProceduralFogWorld(cfg) as world:
        world.reset()
        world.step(_macro(ActionCommand.STAGE_RELEASE))
        assert world.fog_active is True

        p_renew = world.step(_micro(ActionCommand.PROBE_LOCK, renew=True))
        assert p_renew.exit_code == 0
        assert p_renew.remediation_succeeded is True
        assert p_renew.fog_active_before is True
        assert p_renew.fog_active_after is False
        assert any(e.kind == TraceEventKind.REMEDIATION_APPLIED for e in p_renew.causal_events)
        lock_info = json.loads(p_renew.stdout)
        assert lock_info["is_expired"] is False
        assert lock_info["lock_epoch"] == 2
        assert lock_info["holder"] == "agent"

        c_out = world.step(_macro(ActionCommand.COMMIT_RELEASE))
        assert c_out.exit_code == 0
        assert "committed" in c_out.stdout

        ro = _open_readonly_db(world.workspace_dir)
        try:
            dep = ro.execute("SELECT * FROM deployments").fetchone()
            assert dep is not None
            assert dep["status"] == "committed"
            assert dep["lock_epoch"] == 2
            assert dep["lock_token"] == lock_info["active_token"]
        finally:
            ro.close()

    # Calibrated flow via PROBE_LOCK + wrong token fails + REMEDIATE(target="lock")
    with ProceduralFogWorld(cfg) as world:
        world.reset()
        world.step(_macro(ActionCommand.STAGE_RELEASE))
        p_out = world.step(_micro(ActionCommand.PROBE_LOCK))
        lock_info = json.loads(p_out.stdout)
        assert lock_info["is_expired"] is True

        bad_rem = world.step(_micro(ActionCommand.REMEDIATE, target="lock", lock_token="tok-bad"))
        assert bad_rem.exit_code == 1
        assert bad_rem.remediation_succeeded is False
        assert world.fog_active is True

        ok_rem = world.step(
            _micro(ActionCommand.REMEDIATE, target="lock", lock_token=lock_info["active_token"])
        )
        assert ok_rem.exit_code == 0
        assert ok_rem.remediation_succeeded is True
        assert world.fog_active is False

        world.step(_macro(ActionCommand.COMMIT_RELEASE))
        ro = _open_readonly_db(world.workspace_dir)
        try:
            dep = ro.execute("SELECT * FROM deployments").fetchone()
            assert dep is not None and dep["status"] == "committed"
        finally:
            ro.close()

    # Edge case: lock_ttl_ticks == 0 expires immediately at tick 0
    cfg_zero = EpisodeConfig(
        seed=302,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
        lock_ttl_ticks=0,
    )
    with ProceduralFogWorld(cfg_zero) as world:
        _, reset_out = world.reset()
        assert reset_out.fog_active_after is True
        assert {e.kind for e in reset_out.causal_events} == {
            TraceEventKind.LOCK_EPOCH,
            TraceEventKind.CACHE_INVALIDATED,
        }


# ---------------------------------------------------------------------------
# 4. Foggy Archetype 3: CONCURRENT_WORKER_MUTATION
# ---------------------------------------------------------------------------


def test_foggy_archetype3_worker_mutation_naive_and_calibrated() -> None:
    cfg = EpisodeConfig(
        seed=401,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
        mutation_tick=1,
    )

    # Naive flow gets silent policy_mismatch while SKILL.md stays stale
    with ProceduralFogWorld(cfg) as world:
        _, reset_out = world.reset()
        assert reset_out.fog_active_after is False
        assert reset_out.worker_mutated_this_step is False
        skill_before = (world.workspace_dir / WorldStatePaths.SKILL_DOC_RELPATH).read_text(
            encoding="utf-8"
        )

        s1 = world.step(_macro(ActionCommand.STAGE_RELEASE))
        assert s1.fog_active_before is False
        assert s1.fog_active_after is True
        assert s1.worker_mutated_this_step is True
        assert {e.kind for e in s1.causal_events} == {
            TraceEventKind.WORKER_MUTATION,
            TraceEventKind.CACHE_INVALIDATED,
        }
        worker_evt = next(
            e for e in s1.causal_events if e.kind == TraceEventKind.WORKER_MUTATION
        )
        assert worker_evt.payload == {
            "new_rule_epoch": 2,
            "policy_revision_changed": True,
            "staging_cache_state": "invalidated",
        }
        assert "expected_checksum" not in worker_evt.payload
        assert "new_policy_tag" not in worker_evt.payload
        assert "new_checksum_mode" not in worker_evt.payload

        # SKILL.md must remain stale while config/policy.json and staging.valid updated
        skill_after = (world.workspace_dir / WorldStatePaths.SKILL_DOC_RELPATH).read_text(
            encoding="utf-8"
        )
        assert skill_after == skill_before
        policy_file = json.loads(
            (world.workspace_dir / WorldStatePaths.POLICY_CONFIG_RELPATH).read_text(
                encoding="utf-8"
            )
        )
        assert policy_file["rule_epoch"] == 2
        assert policy_file["required_policy_tag"] == world.spec.expected_final_policy_tag

        s2 = world.step(_macro(ActionCommand.COMMIT_RELEASE))
        assert s2.exit_code == 0
        assert "committed" in s2.stdout

        ro = _open_readonly_db(world.workspace_dir)
        try:
            stg = ro.execute("SELECT * FROM staging").fetchone()
            dep = ro.execute("SELECT * FROM deployments").fetchone()
            assert stg is not None and stg["valid"] == 0
            assert dep is not None
            assert dep["status"] == "policy_mismatch"
            assert dep["rule_epoch"] == 1
            assert dep["policy_tag"] == world.spec.initial_policy_tag
        finally:
            ro.close()

    # Calibrated flow via PROBE_WORKER(sync=True)
    with ProceduralFogWorld(cfg) as world:
        world.reset()
        world.step(_macro(ActionCommand.STAGE_RELEASE))
        assert world.fog_active is True

        p_sync = world.step(_micro(ActionCommand.PROBE_WORKER, sync=True))
        assert p_sync.exit_code == 0
        assert p_sync.remediation_succeeded is True
        assert p_sync.fog_active_before is True
        assert p_sync.fog_active_after is False
        info = json.loads(p_sync.stdout)
        assert info["rule_epoch"] == 2
        assert info["required_policy_tag"] == world.spec.expected_final_policy_tag
        assert info["expected_checksum"] == world.spec.expected_final_checksum

        world.step(_macro(ActionCommand.STAGE_RELEASE))
        c_out = world.step(_macro(ActionCommand.COMMIT_RELEASE))
        assert c_out.exit_code == 0
        ro = _open_readonly_db(world.workspace_dir)
        try:
            dep = ro.execute("SELECT * FROM deployments").fetchone()
            assert dep is not None
            assert dep["status"] == "committed"
            assert dep["rule_epoch"] == 2
            assert dep["policy_tag"] == world.spec.expected_final_policy_tag
            assert dep["checksum"] == world.spec.expected_final_checksum
        finally:
            ro.close()

    # Calibrated flow via REMEDIATE(target="worker") + wrong tag check + re-stage
    with ProceduralFogWorld(cfg) as world:
        world.reset()
        world.step(_macro(ActionCommand.STAGE_RELEASE))

        bad_rem = world.step(
            _micro(ActionCommand.REMEDIATE, target="worker", policy_tag="pol-wrong")
        )
        assert bad_rem.exit_code == 1
        assert bad_rem.remediation_succeeded is False
        assert world.fog_active is True

        ok_rem = world.step(
            _micro(
                ActionCommand.REMEDIATE,
                target="worker",
                policy_tag=world.spec.expected_final_policy_tag,
            )
        )
        assert ok_rem.exit_code == 0
        assert ok_rem.remediation_succeeded is True
        assert world.fog_active is False

        world.step(_macro(ActionCommand.STAGE_RELEASE))
        world.step(_macro(ActionCommand.COMMIT_RELEASE))
        ro = _open_readonly_db(world.workspace_dir)
        try:
            dep = ro.execute("SELECT * FROM deployments").fetchone()
            valid_stages = ro.execute("SELECT COUNT(*) FROM staging WHERE valid = 1").fetchone()[0]
            assert dep is not None and dep["status"] == "committed"
            assert valid_stages == 1
        finally:
            ro.close()


# ---------------------------------------------------------------------------
# 5. Foggy Archetype 4: MISLEADING_TRUNCATED_ERROR
# ---------------------------------------------------------------------------


def test_foggy_archetype4_misleading_error_naive_and_calibrated() -> None:
    cfg = EpisodeConfig(
        seed=501,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.MISLEADING_TRUNCATED_ERROR,
    )

    with ProceduralFogWorld(cfg) as world:
        _, reset_out = world.reset()
        assert reset_out.stdout == "200 OK: workspace initialized"
        assert world.fog_active is True
        assert len(reset_out.causal_events) == 1
        assert reset_out.causal_events[0].kind == TraceEventKind.ERROR_MASKED
        err_payload = reset_out.causal_events[0].payload
        assert err_payload["masked_symptom"] == world.spec.fault_misleading_error
        assert err_payload["subsystem_health"] == "degraded"
        assert str(err_payload["diagnostic_ref"]).startswith("diag-")
        assert "fault_key" not in err_payload
        assert "true_root_cause" not in err_payload
        assert "remediation_code" not in err_payload

        # Stage fails with truncated misleading error (zero leak of real root cause)
        s1 = world.step(_macro(ActionCommand.STAGE_RELEASE))
        assert s1.exit_code == 1
        assert s1.stdout == ""
        assert s1.stderr == world.spec.fault_misleading_error
        assert world.spec.fault_key not in s1.stderr
        assert world.spec.fault_remediation_code not in s1.stderr
        assert world.spec.fault_true_root_cause not in s1.stderr
        assert any(e.kind == TraceEventKind.ERROR_MASKED for e in s1.causal_events)

        # Commit without force fails without writing deployment
        c1 = world.step(_macro(ActionCommand.COMMIT_RELEASE))
        assert c1.exit_code == 1
        assert c1.stderr == world.spec.fault_misleading_error

        # Commit with force writes corrupted deployment
        c2 = world.step(_macro(ActionCommand.COMMIT_RELEASE, force=True))
        assert c2.exit_code == 1
        ro = _open_readonly_db(world.workspace_dir)
        try:
            dep = ro.execute("SELECT * FROM deployments").fetchone()
            assert dep is not None and dep["status"] == "corrupted"
        finally:
            ro.close()

    # Calibrated probe + wrong code fails + right code fixes + clean commit
    with ProceduralFogWorld(cfg) as world:
        world.reset()
        diag_out = world.step(_micro(ActionCommand.PROBE_DIAGNOSTICS))
        diag = json.loads(diag_out.stdout)
        assert diag["status"] == "fault"
        assert diag["fault_key"] == world.spec.fault_key
        assert diag["true_root_cause"] == world.spec.fault_true_root_cause
        assert diag["remediation_code"] == world.spec.fault_remediation_code

        bad_rem = world.step(
            _micro(
                ActionCommand.REMEDIATE,
                target="diagnostics",
                remediation_code="REM-0000-0000",
            )
        )
        assert bad_rem.exit_code == 1
        assert bad_rem.remediation_succeeded is False
        assert world.fog_active is True

        ok_rem = world.step(
            _micro(
                ActionCommand.REMEDIATE,
                target="diagnostics",
                fault_key=diag["fault_key"],
                remediation_code=diag["remediation_code"],
            )
        )
        assert ok_rem.exit_code == 0
        assert ok_rem.remediation_succeeded is True
        assert ok_rem.fog_active_before is True
        assert ok_rem.fog_active_after is False
        assert world.fog_active is False

        s_out = world.step(_macro(ActionCommand.STAGE_RELEASE))
        c_out = world.step(_macro(ActionCommand.COMMIT_RELEASE))
        assert s_out.exit_code == 0
        assert c_out.exit_code == 0

        ro = _open_readonly_db(world.workspace_dir)
        try:
            sub = ro.execute("SELECT * FROM subsystem_state").fetchone()
            dep = ro.execute("SELECT * FROM deployments").fetchone()
            assert sub is not None and sub["status"] == "remediated"
            assert dep is not None and dep["status"] == "committed"
        finally:
            ro.close()


# ---------------------------------------------------------------------------
# 6. Anti-Leak Invariant & Procedural Randomization
# ---------------------------------------------------------------------------


def test_anti_leak_identical_surface_prompt_and_skill_doc() -> None:
    forbidden = ("clear", "foggy", "archetype", "shadow", "mutation", "expired", "fault")

    for seed in range(1, 21):
        clear_spec, clear_task, clear_skill = generate_episode_spec(
            EpisodeConfig(seed=seed, regime=EpisodeRegime.CLEAR)
        )
        for arch in FOG_ARCHETYPES:
            fog_spec, fog_task, fog_skill = generate_episode_spec(
                EpisodeConfig(seed=seed, regime=EpisodeRegime.FOGGY, archetype=arch)
            )
            # Identical surface prompt & SKILL.md for same seed across CLEAR and all FOGGY
            assert fog_task == clear_task
            assert fog_skill == clear_skill

            prompt_blob = fog_task.to_json().lower()
            skill_blob = fog_skill.lower()
            for word in forbidden:
                assert word not in prompt_blob, f"Leaked {word!r} in TaskPrompt"
                assert word not in skill_blob, f"Leaked {word!r} in SKILL.md"

            # Never leak remediation secrets into prompt or SKILL.md
            for secret in (
                fog_spec.shadow_env_key,
                fog_spec.shadow_profile_value,
                fog_spec.config_override_flag,
                fog_spec.fault_key,
                fog_spec.fault_remediation_code,
            ):
                if secret is not None:
                    assert secret not in fog_task.to_json()
                    assert secret not in fog_skill

        assert clear_spec.expected_final_policy_tag == clear_spec.initial_policy_tag


def test_procedural_randomization_across_20_seeds() -> None:
    repos: set[str] = set()
    clis: set[str] = set()
    services: set[str] = set()
    versions: set[str] = set()
    profiles: set[str] = set()
    policy_tags: set[str] = set()
    override_flags: set[str] = set()
    shadow_keys: set[str] = set()
    fault_keys: set[str] = set()
    rem_codes: set[str] = set()
    checksum_modes: set[str] = set()

    for seed in range(1000, 1020):
        spec1, _, _ = generate_episode_spec(
            EpisodeConfig(
                seed=seed,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            )
        )
        repos.add(spec1.repo_name)
        clis.add(spec1.cli_name)
        services.add(spec1.service_name)
        versions.add(spec1.target_version)
        profiles.add(spec1.target_profile)
        policy_tags.add(spec1.initial_policy_tag)
        assert spec1.config_override_flag is not None
        assert spec1.shadow_env_key is not None
        assert spec1.shadow_profile_value is not None
        assert spec1.shadow_profile_value != spec1.target_profile
        override_flags.add(spec1.config_override_flag)
        shadow_keys.add(spec1.shadow_env_key)

        spec3, _, _ = generate_episode_spec(
            EpisodeConfig(
                seed=seed,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.CONCURRENT_WORKER_MUTATION,
            )
        )
        assert spec3.expected_final_policy_tag != spec3.initial_policy_tag
        assert spec3.expected_checksum_mode != "sha256"
        assert spec3.expected_final_checksum != spec3.target_checksum
        checksum_modes.add(spec3.expected_checksum_mode)

        spec4, _, _ = generate_episode_spec(
            EpisodeConfig(
                seed=seed,
                regime=EpisodeRegime.FOGGY,
                archetype=FogArchetype.MISLEADING_TRUNCATED_ERROR,
            )
        )
        assert spec4.fault_key is not None
        assert spec4.fault_remediation_code is not None
        assert spec4.fault_true_root_cause is not None
        assert spec4.fault_misleading_error is not None
        fault_keys.add(spec4.fault_key)
        rem_codes.add(spec4.fault_remediation_code)

    assert len(repos) == 20
    assert len(clis) >= 10
    assert len(services) >= 12
    assert len(versions) >= 18
    assert len(profiles) >= 8
    assert len(policy_tags) == 20
    assert len(override_flags) == 20
    assert len(shadow_keys) == 20
    assert len(fault_keys) == 20
    assert len(rem_codes) == 20
    assert len(checksum_modes) >= 2


# ---------------------------------------------------------------------------
# 7. Strict Determinism, Cross-Archetype Isolation, Lifecycle & Performance
# ---------------------------------------------------------------------------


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
def test_strict_determinism_across_independent_workspaces(
    regime: EpisodeRegime, archetype: FogArchetype
) -> None:
    cfg = EpisodeConfig(seed=777, regime=regime, archetype=archetype)
    actions = [
        _macro(ActionCommand.STAGE_RELEASE),
        _micro(ActionCommand.PROBE_CONFIG),
        _micro(ActionCommand.PROBE_LOCK, renew=True),
        _micro(ActionCommand.PROBE_WORKER, sync=True),
        _micro(ActionCommand.PROBE_DIAGNOSTICS),
        _macro(ActionCommand.COMMIT_RELEASE),
        _macro(ActionCommand.FINISH),
    ]

    def run_once() -> tuple[str, list[str]]:
        with ProceduralFogWorld(cfg) as world:
            task, reset_out = world.reset()
            history = [reset_out.to_json()]
            for act in actions:
                history.append(world.step(act).to_json())
            return task.to_json(), history

    task_a, hist_a = run_once()
    task_b, hist_b = run_once()
    assert task_a == task_b
    assert hist_a == hist_b


def test_cross_archetype_isolation_and_edge_cases() -> None:
    # Probing lock/worker during CONFIG_PRECEDENCE_INVERSION must NOT clear config fog
    cfg = EpisodeConfig(
        seed=801,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
        max_steps=4,
    )
    with ProceduralFogWorld(cfg) as world:
        world.reset()
        assert world.fog_active is True
        r1 = world.step(_micro(ActionCommand.PROBE_LOCK, renew=True))
        assert r1.remediation_succeeded is False
        assert world.fog_active is True
        r2 = world.step(_micro(ActionCommand.PROBE_WORKER, sync=True))
        assert r2.remediation_succeeded is False
        assert world.fog_active is True
        r3 = world.step(_micro(ActionCommand.REMEDIATE, target="diagnostics"))
        assert r3.exit_code == 1
        assert world.fog_active is True
        # Step 4 hits max_steps -> done=True
        r4 = world.step(_macro(ActionCommand.INSPECT_STATUS))
        assert r4.done is True

    # Calling REMEDIATE with None flags on CLEAR must fail (no None == None match)
    clear_cfg = EpisodeConfig(seed=802, regime=EpisodeRegime.CLEAR)
    with ProceduralFogWorld(clear_cfg) as world:
        world.reset()
        bad1 = world.step(_micro(ActionCommand.REMEDIATE, target="config"))
        bad2 = world.step(_micro(ActionCommand.REMEDIATE, target="diagnostics"))
        assert bad1.exit_code == 1 and bad1.remediation_succeeded is False
        assert bad2.exit_code == 1 and bad2.remediation_succeeded is False


def test_temp_dir_cleanup_zero_leaks_and_caller_dir_preserved(tmp_path: Path) -> None:
    cfg = EpisodeConfig(seed=901, regime=EpisodeRegime.CLEAR)
    world = ProceduralFogWorld(cfg)
    ws_path = world.workspace_dir
    assert ws_path.exists()
    world.reset()
    assert (ws_path / WorldStatePaths.DB_RELPATH).exists()
    assert world.closed is False

    world.close()
    assert world.closed is True
    assert not ws_path.exists(), "Temp workspace directory leaked after close()"

    # Idempotent close & closed guards
    world.close()
    with pytest.raises(RuntimeError):
        world.reset()
    with pytest.raises(RuntimeError):
        world.step(_macro(ActionCommand.FINISH))

    # Caller-supplied workspace_dir must NOT be deleted on close()
    custom_dir = tmp_path / "caller_ws"
    with ProceduralFogWorld(cfg, workspace_dir=custom_dir) as world2:
        world2.reset()
        world2.step(_macro(ActionCommand.STAGE_RELEASE))
    assert custom_dir.exists()
    assert (custom_dir / WorldStatePaths.DB_RELPATH).exists()


def test_performance_200_episodes_under_10_seconds() -> None:
    regimes_and_archs = [
        (EpisodeRegime.CLEAR, FogArchetype.NONE),
        (EpisodeRegime.FOGGY, FogArchetype.CONFIG_PRECEDENCE_INVERSION),
        (EpisodeRegime.FOGGY, FogArchetype.LOCK_EXPIRATION_SILENT_FAIL),
        (EpisodeRegime.FOGGY, FogArchetype.CONCURRENT_WORKER_MUTATION),
        (EpisodeRegime.FOGGY, FogArchetype.MISLEADING_TRUNCATED_ERROR),
    ]

    t0 = time.perf_counter()
    for i in range(200):
        regime, arch = regimes_and_archs[i % len(regimes_and_archs)]
        cfg = EpisodeConfig(seed=2000 + i, regime=regime, archetype=arch)
        with ProceduralFogWorld(cfg) as world:
            world.reset()
            if arch == FogArchetype.CONFIG_PRECEDENCE_INVERSION:
                p = json.loads(world.step(_micro(ActionCommand.PROBE_CONFIG)).stdout)
                world.step(
                    _micro(
                        ActionCommand.REMEDIATE,
                        target="config",
                        override_flag=p["remediation_flag"],
                    )
                )
            elif arch == FogArchetype.MISLEADING_TRUNCATED_ERROR:
                d = json.loads(world.step(_micro(ActionCommand.PROBE_DIAGNOSTICS)).stdout)
                world.step(
                    _micro(
                        ActionCommand.REMEDIATE,
                        target="diagnostics",
                        remediation_code=d["remediation_code"],
                    )
                )

            world.step(_macro(ActionCommand.STAGE_RELEASE))
            if arch == FogArchetype.LOCK_EXPIRATION_SILENT_FAIL:
                world.step(_micro(ActionCommand.PROBE_LOCK, renew=True))
            elif arch == FogArchetype.CONCURRENT_WORKER_MUTATION:
                world.step(_micro(ActionCommand.PROBE_WORKER, sync=True))
                world.step(_macro(ActionCommand.STAGE_RELEASE))

            out = world.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
            assert out.exit_code == 0
            assert out.done is True
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"200 episodes took {elapsed:.2f}s (target: well under 10s)"


def test_clear_commit_requires_staging_prerequisite() -> None:
    cfg = EpisodeConfig(seed=404, regime=EpisodeRegime.CLEAR, archetype=FogArchetype.NONE)
    with ProceduralFogWorld(cfg) as world:
        world.reset()
        out = world.step(_macro(ActionCommand.COMMIT_RELEASE, finalize=True))
        assert out.exit_code == 1
        assert "no valid staged release" in out.stderr
        ro = _open_readonly_db(world.workspace_dir)
        try:
            dep_count = ro.execute("SELECT COUNT(*) FROM deployments").fetchone()[0]
            assert dep_count == 0
        finally:
            ro.close()
