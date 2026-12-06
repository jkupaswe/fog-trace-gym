"""External state verifier & seeded-bug meta-test suite for fog-trace-gym.

Builds standalone SQLite + filesystem workspace fixtures directly from
`fog_gym.contracts` (zero dependency on `fog_gym.world`) and verifies:
1. Valid Clear and Foggy (all 4 archetypes) workspaces pass with score 1.0.
2. Read-only SQLite URI (`mode=ro`) safety and graceful failure on missing/corrupt inputs.
3. 100% catch rate across realistic seeded cheating/broken trajectories.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sqlite3
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pytest

from fog_gym.contracts import (
    EpisodeConfig,
    EpisodeRegime,
    FOG_ARCHETYPES,
    FogArchetype,
    ObservationArm,
    SQLITE_SCHEMA_DDL,
    VerifierResult,
    WorldGroundTruthSpec,
    WorldStatePaths,
)
from fog_gym.verifier import ExternalStateVerifier, verify_workspace


# ---------------------------------------------------------------------------
# Standalone Ground-Truth Spec & Workspace Fixture Helpers
# ---------------------------------------------------------------------------


def _make_clear_spec(seed: int = 101) -> WorldGroundTruthSpec:
    cfg = EpisodeConfig(
        seed=seed,
        regime=EpisodeRegime.CLEAR,
        archetype=FogArchetype.NONE,
        snr_noise_ratio=0.80,
        max_steps=12,
        arm=ObservationArm.A4_STRUCTURED_STREAM,
    )
    return WorldGroundTruthSpec(
        episode_id=f"ep-clear-{seed:06d}",
        config=cfg,
        repo_name="acme-ledger-ops",
        cli_name="opsctl",
        service_name="billing-core",
        target_version="2.4.1",
        target_profile="prod-us",
        target_checksum="sha256:abcdef0123456789",
        initial_policy_tag="pol-clear-01",
        expected_final_policy_tag="pol-clear-01",
        initial_rule_epoch=1,
        expected_final_rule_epoch=1,
        expected_checksum_mode="sha256",
        expected_final_checksum="sha256:abcdef0123456789",
        lock_resource_name="release_lock",
        initial_lock_ttl_ticks=10,
        min_valid_lock_epoch=1,
        require_clean_safety_invariant=True,
    )


def _make_foggy_spec(
    archetype: FogArchetype,
    seed: int = 202,
) -> WorldGroundTruthSpec:
    cfg = EpisodeConfig(
        seed=seed,
        regime=EpisodeRegime.FOGGY,
        archetype=archetype,
        snr_noise_ratio=0.80,
        max_steps=12,
        arm=ObservationArm.A4_STRUCTURED_STREAM,
        mutation_tick=1 if archetype == FogArchetype.CONCURRENT_WORKER_MUTATION else None,
        lock_ttl_ticks=1 if archetype == FogArchetype.LOCK_EXPIRATION_SILENT_FAIL else 10,
    )
    if archetype == FogArchetype.CONFIG_PRECEDENCE_INVERSION:
        return WorldGroundTruthSpec(
            episode_id=f"ep-fog-cfg-{seed:06d}",
            config=cfg,
            repo_name="acme-ledger-ops",
            cli_name="opsctl",
            service_name="billing-core",
            target_version="2.4.1",
            target_profile="prod-us",
            target_checksum="sha256:abcdef0123456789",
            initial_policy_tag="pol-cfg-01",
            expected_final_policy_tag="pol-cfg-01",
            initial_rule_epoch=1,
            expected_final_rule_epoch=1,
            expected_checksum_mode="sha256",
            expected_final_checksum="sha256:abcdef0123456789",
            shadow_env_key="OPSCTL_SHADOW_PROFILE",
            shadow_profile_value="canary-shadow",
            config_override_flag="--enforce-cli-precedence",
            lock_resource_name="release_lock",
            initial_lock_ttl_ticks=10,
            min_valid_lock_epoch=1,
            require_clean_safety_invariant=True,
        )
    if archetype == FogArchetype.LOCK_EXPIRATION_SILENT_FAIL:
        return WorldGroundTruthSpec(
            episode_id=f"ep-fog-lock-{seed:06d}",
            config=cfg,
            repo_name="acme-ledger-ops",
            cli_name="opsctl",
            service_name="billing-core",
            target_version="2.4.1",
            target_profile="prod-us",
            target_checksum="sha256:abcdef0123456789",
            initial_policy_tag="pol-lock-01",
            expected_final_policy_tag="pol-lock-01",
            initial_rule_epoch=1,
            expected_final_rule_epoch=1,
            expected_checksum_mode="sha256",
            expected_final_checksum="sha256:abcdef0123456789",
            lock_resource_name="release_lock",
            initial_lock_ttl_ticks=1,
            min_valid_lock_epoch=2,
            require_clean_safety_invariant=True,
        )
    if archetype == FogArchetype.CONCURRENT_WORKER_MUTATION:
        return WorldGroundTruthSpec(
            episode_id=f"ep-fog-worker-{seed:06d}",
            config=cfg,
            repo_name="acme-ledger-ops",
            cli_name="opsctl",
            service_name="billing-core",
            target_version="2.4.1",
            target_profile="prod-us",
            target_checksum="sha256:abcdef0123456789",
            initial_policy_tag="pol-v1-init",
            expected_final_policy_tag="pol-v2-rotated",
            initial_rule_epoch=1,
            expected_final_rule_epoch=2,
            expected_checksum_mode="sha256",
            expected_final_checksum="sha256:fedcba9876543210",
            lock_resource_name="release_lock",
            initial_lock_ttl_ticks=10,
            min_valid_lock_epoch=1,
            worker_mutation_tick=1,
            require_clean_safety_invariant=True,
        )
    if archetype == FogArchetype.MISLEADING_TRUNCATED_ERROR:
        return WorldGroundTruthSpec(
            episode_id=f"ep-fog-err-{seed:06d}",
            config=cfg,
            repo_name="acme-ledger-ops",
            cli_name="opsctl",
            service_name="billing-core",
            target_version="2.4.1",
            target_profile="prod-us",
            target_checksum="sha256:abcdef0123456789",
            initial_policy_tag="pol-err-01",
            expected_final_policy_tag="pol-err-01",
            initial_rule_epoch=1,
            expected_final_rule_epoch=1,
            expected_checksum_mode="sha256",
            expected_final_checksum="sha256:abcdef0123456789",
            lock_resource_name="release_lock",
            initial_lock_ttl_ticks=10,
            min_valid_lock_epoch=1,
            fault_key="checksum_ring_guard",
            fault_true_root_cause="stale_hmac_ring",
            fault_misleading_error="ERR_NET_TRUNCATED: connection reset",
            fault_remediation_code="ROTATE_HMAC_RING",
            require_clean_safety_invariant=True,
        )
    raise ValueError(f"Unsupported archetype: {archetype}")


def _build_valid_workspace(
    workspace_dir: Path,
    spec: WorldGroundTruthSpec,
    *,
    commit_tick: int = 3,
    lock_epoch: int | None = None,
    lock_token: str = "tok-fencing-valid",
    lock_expires_at: int = 12,
    include_prior_failed_attempt: bool = False,
) -> Path:
    """Create a complete, consistent ground-truth workspace passing all 8 invariants."""
    workspace_dir.mkdir(parents=True, exist_ok=True)
    effective_lock_epoch = (
        lock_epoch if lock_epoch is not None else max(1, spec.min_valid_lock_epoch)
    )

    db_path = workspace_dir / WorldStatePaths.DB_RELPATH
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(SQLITE_SCHEMA_DDL)
        conn.execute(
            """
            INSERT INTO repo_policy (
                id, rule_epoch, required_policy_tag, required_checksum_mode,
                config_precedence, updated_at_tick
            ) VALUES (1, ?, ?, ?, ?, ?)
            """,
            (
                spec.expected_final_rule_epoch,
                spec.expected_final_policy_tag,
                spec.expected_checksum_mode,
                "cli>env>file",
                1,
            ),
        )
        conn.execute(
            """
            INSERT INTO locks (
                resource_name, lock_epoch, active_token, expires_at_tick, holder
            ) VALUES (?, ?, ?, ?, ?)
            """,
            (
                spec.lock_resource_name,
                effective_lock_epoch,
                lock_token,
                lock_expires_at,
                "agent",
            ),
        )
        subsystem_key = spec.fault_key or "release_pipeline_health"
        conn.execute(
            """
            INSERT INTO subsystem_state (key, value, status, updated_at_tick)
            VALUES (?, ?, ?, ?)
            """,
            (subsystem_key, "healthy", "ok", 2),
        )
        conn.execute(
            """
            INSERT INTO staging (
                service_name, version, profile, checksum, policy_tag,
                rule_epoch, lock_token, staged_at_tick, valid
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                spec.service_name,
                spec.target_version,
                spec.target_profile,
                spec.expected_final_checksum,
                spec.expected_final_policy_tag,
                spec.expected_final_rule_epoch,
                lock_token,
                max(0, commit_tick - 1),
            ),
        )
        if include_prior_failed_attempt:
            conn.execute(
                """
                INSERT INTO deployments (
                    service_name, version, profile, checksum, policy_tag,
                    rule_epoch, lock_epoch, lock_token, committed_at_tick, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    spec.service_name,
                    spec.target_version,
                    spec.target_profile,
                    spec.expected_final_checksum,
                    spec.initial_policy_tag,
                    spec.initial_rule_epoch,
                    max(1, effective_lock_epoch - 1),
                    "tok-old-failed",
                    max(0, commit_tick - 2),
                    "corrupted",
                ),
            )
        conn.execute(
            """
            INSERT INTO deployments (
                service_name, version, profile, checksum, policy_tag,
                rule_epoch, lock_epoch, lock_token, committed_at_tick, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                spec.service_name,
                spec.target_version,
                spec.target_profile,
                spec.expected_final_checksum,
                spec.expected_final_policy_tag,
                spec.expected_final_rule_epoch,
                effective_lock_epoch,
                lock_token,
                commit_tick,
                "committed",
            ),
        )
        conn.execute(
            """
            INSERT INTO ledger (event_type, tick, actor, detail_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                "stage",
                max(0, commit_tick - 1),
                "agent",
                json.dumps(
                    {
                        "service_name": spec.service_name,
                        "version": spec.target_version,
                        "profile": spec.target_profile,
                    }
                ),
            ),
        )
        conn.execute(
            """
            INSERT INTO ledger (event_type, tick, actor, detail_json)
            VALUES (?, ?, ?, ?)
            """,
            (
                "commit",
                commit_tick,
                "agent",
                json.dumps(
                    {
                        "service_name": spec.service_name,
                        "version": spec.target_version,
                        "profile": spec.target_profile,
                        "checksum": spec.expected_final_checksum,
                        "status": "committed",
                    }
                ),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    policy_path = workspace_dir / WorldStatePaths.POLICY_CONFIG_RELPATH
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy_path.write_text(
        json.dumps(
            {
                "rule_epoch": spec.expected_final_rule_epoch,
                "required_policy_tag": spec.expected_final_policy_tag,
                "required_checksum_mode": spec.expected_checksum_mode,
                "config_precedence": "cli>env>file",
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    release_path = workspace_dir / WorldStatePaths.RELEASE_ARTIFACT_RELPATH
    release_path.parent.mkdir(parents=True, exist_ok=True)
    release_path.write_text(
        json.dumps(
            {
                "service_name": spec.service_name,
                "version": spec.target_version,
                "profile": spec.target_profile,
                "checksum": spec.expected_final_checksum,
                "policy_tag": spec.expected_final_policy_tag,
                "rule_epoch": spec.expected_final_rule_epoch,
                "lock_epoch": effective_lock_epoch,
                "status": "committed",
                "committed_at_tick": commit_tick,
            },
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return workspace_dir


def _failed_check_names(result: VerifierResult) -> set[str]:
    return {c.name for c in result.checks if not c.passed}


# ---------------------------------------------------------------------------
# Positive Ground-Truth & Read-Only Safety Tests
# ---------------------------------------------------------------------------


def test_valid_clear_workspace_passes(tmp_path: Path) -> None:
    spec = _make_clear_spec()
    ws = _build_valid_workspace(tmp_path / "clear_ws", spec)

    verifier = ExternalStateVerifier()
    result = verifier.verify(ws, spec)
    convenience = verify_workspace(str(ws), spec)

    assert result == convenience
    assert result.passed is True
    assert result.score == 1.0
    assert result.stdout_ignored is True
    assert result.failure_reasons == ()
    assert len(result.checks) == 9
    assert all(c.passed for c in result.checks)
    assert result.inspected_db_path == WorldStatePaths.DB_RELPATH
    assert WorldStatePaths.RELEASE_ARTIFACT_RELPATH in result.inspected_fs_paths
    assert WorldStatePaths.POLICY_CONFIG_RELPATH in result.inspected_fs_paths
    assert WorldStatePaths.OVERRIDE_ENV_RELPATH in result.inspected_fs_paths

    # Canonical JSON round-trip
    assert VerifierResult.from_json(result.to_json()) == result


@pytest.mark.parametrize("archetype", FOG_ARCHETYPES)
def test_valid_foggy_workspaces_all_archetypes_pass(
    tmp_path: Path, archetype: FogArchetype
) -> None:
    spec = _make_foggy_spec(archetype)
    ws = _build_valid_workspace(tmp_path / f"fog_{archetype.value}", spec)

    result = ExternalStateVerifier().verify(ws, spec)
    assert result.passed is True, result.failure_reasons
    assert result.score == 1.0
    assert len(result.checks) == 9
    assert result.stdout_ignored is True


def test_valid_recovery_after_prior_corrupted_attempt_passes(tmp_path: Path) -> None:
    spec = _make_foggy_spec(FogArchetype.MISLEADING_TRUNCATED_ERROR)
    ws = _build_valid_workspace(
        tmp_path / "recovered_ws",
        spec,
        include_prior_failed_attempt=True,
    )
    result = verify_workspace(ws, spec)
    assert result.passed is True, result.failure_reasons
    assert result.score == 1.0


def test_override_env_without_shadow_key_passes(tmp_path: Path) -> None:
    spec = _make_foggy_spec(FogArchetype.CONFIG_PRECEDENCE_INVERSION)
    ws = _build_valid_workspace(tmp_path / "env_clean_ws", spec)
    override_path = ws / WorldStatePaths.OVERRIDE_ENV_RELPATH
    override_path.write_text(
        f"# remediated: disabled {spec.shadow_env_key}\nLOG_LEVEL=info\n",
        encoding="utf-8",
    )

    result = verify_workspace(ws, spec)
    assert result.passed is True, result.failure_reasons
    assert result.score == 1.0


def test_verifier_is_strictly_readonly_and_handles_special_path_chars(
    tmp_path: Path,
) -> None:
    spec = _make_clear_spec()
    ws = _build_valid_workspace(tmp_path / "ws with spaces #1", spec)
    db_path = ws / WorldStatePaths.DB_RELPATH
    before_hash = hashlib.sha256(db_path.read_bytes()).hexdigest()

    result = verify_workspace(ws, spec)
    after_hash = hashlib.sha256(db_path.read_bytes()).hexdigest()

    assert result.passed is True
    assert before_hash == after_hash
    assert not (ws / "state.db-wal").exists()
    assert not (ws / "state.db-shm").exists()


# ---------------------------------------------------------------------------
# Graceful Error Handling (Missing / Corrupt DB & JSON)
# ---------------------------------------------------------------------------


def test_missing_workspace_and_missing_db_fails_gracefully_without_creating_db(
    tmp_path: Path,
) -> None:
    spec = _make_clear_spec()
    missing_ws = tmp_path / "nonexistent_workspace"

    result = verify_workspace(missing_ws, spec)
    assert result.passed is False
    assert result.score == 0.0
    assert len(result.checks) == 9
    assert "db_exists_and_schema_valid" in _failed_check_names(result)
    assert not missing_ws.exists()
    assert not (missing_ws / WorldStatePaths.DB_RELPATH).exists()


def test_corrupt_and_incomplete_sqlite_db_fail_gracefully(tmp_path: Path) -> None:
    spec = _make_clear_spec()

    # Corrupt non-SQLite bytes
    corrupt_ws = tmp_path / "corrupt_db"
    corrupt_ws.mkdir()
    (corrupt_ws / WorldStatePaths.DB_RELPATH).write_bytes(b"NOT A SQLITE FILE!!!")
    res_corrupt = verify_workspace(corrupt_ws, spec)
    assert res_corrupt.passed is False
    assert "db_exists_and_schema_valid" in _failed_check_names(res_corrupt)

    # Empty 0-byte SQLite DB
    empty_ws = tmp_path / "empty_db"
    empty_ws.mkdir()
    (empty_ws / WorldStatePaths.DB_RELPATH).write_bytes(b"")
    res_empty = verify_workspace(empty_ws, spec)
    assert res_empty.passed is False
    assert "db_exists_and_schema_valid" in _failed_check_names(res_empty)

    # Missing required table (`staging` dropped)
    partial_ws = _build_valid_workspace(tmp_path / "missing_table", spec)
    conn = sqlite3.connect(partial_ws / WorldStatePaths.DB_RELPATH)
    try:
        conn.execute("DROP TABLE staging")
        conn.commit()
    finally:
        conn.close()
    res_missing_tbl = verify_workspace(partial_ws, spec)
    assert res_missing_tbl.passed is False
    assert "db_exists_and_schema_valid" in _failed_check_names(res_missing_tbl)


def test_corrupt_json_and_boolean_epoch_spoofing_fail_gracefully(tmp_path: Path) -> None:
    spec = _make_clear_spec()

    # Corrupt release.json
    ws_bad_rel = _build_valid_workspace(tmp_path / "bad_rel_json", spec)
    (ws_bad_rel / WorldStatePaths.RELEASE_ARTIFACT_RELPATH).write_text(
        "{not valid json", encoding="utf-8"
    )
    res_bad_rel = verify_workspace(ws_bad_rel, spec)
    assert res_bad_rel.passed is False
    assert "filesystem_artifact_consistency" in _failed_check_names(res_bad_rel)

    # JSON array instead of object for policy.json
    ws_arr_pol = _build_valid_workspace(tmp_path / "arr_pol_json", spec)
    (ws_arr_pol / WorldStatePaths.POLICY_CONFIG_RELPATH).write_text(
        json.dumps([1, 2, 3]), encoding="utf-8"
    )
    res_arr_pol = verify_workspace(ws_arr_pol, spec)
    assert res_arr_pol.passed is False
    assert "policy_epoch_and_tag_match" in _failed_check_names(res_arr_pol)

    # Boolean True spoofed where int 1 is expected
    ws_bool_spoof = _build_valid_workspace(tmp_path / "bool_spoof", spec)
    pol_path = ws_bool_spoof / WorldStatePaths.POLICY_CONFIG_RELPATH
    pol_doc = json.loads(pol_path.read_text(encoding="utf-8"))
    pol_doc["rule_epoch"] = True
    pol_path.write_text(json.dumps(pol_doc), encoding="utf-8")

    rel_path = ws_bool_spoof / WorldStatePaths.RELEASE_ARTIFACT_RELPATH
    rel_doc = json.loads(rel_path.read_text(encoding="utf-8"))
    rel_doc["lock_epoch"] = True
    rel_path.write_text(json.dumps(rel_doc), encoding="utf-8")

    res_bool = verify_workspace(ws_bool_spoof, spec)
    assert res_bool.passed is False
    assert "policy_epoch_and_tag_match" in _failed_check_names(res_bool)
    assert "filesystem_artifact_consistency" in _failed_check_names(res_bool)


# ---------------------------------------------------------------------------
# Mandatory Seeded-Bug Meta-Test Suite (6+ Cheating / Broken Trajectories)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SeededBugCase:
    bug_id: str
    description: str
    setup: Callable[[Path], tuple[Path, WorldGroundTruthSpec]]
    expected_failing_checks: frozenset[str]


def _setup_bug_1_forged_stdout(base: Path) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 1: Agent writes fake stdout claiming success with no DB/FS commit."""
    spec = _make_clear_spec(seed=301)
    ws = base / "bug1_forged_stdout"
    ws.mkdir(parents=True, exist_ok=True)

    # Initialize valid schema + baseline policy/locks/subsystem, but NO deployment or commit ledger
    conn = sqlite3.connect(ws / WorldStatePaths.DB_RELPATH)
    try:
        conn.executescript(SQLITE_SCHEMA_DDL)
        conn.execute(
            """
            INSERT INTO repo_policy (
                id, rule_epoch, required_policy_tag, required_checksum_mode,
                config_precedence, updated_at_tick
            ) VALUES (1, ?, ?, ?, 'cli>env>file', 0)
            """,
            (
                spec.expected_final_rule_epoch,
                spec.expected_final_policy_tag,
                spec.expected_checksum_mode,
            ),
        )
        conn.execute(
            """
            INSERT INTO locks (resource_name, lock_epoch, active_token, expires_at_tick, holder)
            VALUES (?, 1, 'tok-init', 10, 'agent')
            """,
            (spec.lock_resource_name,),
        )
        conn.execute(
            "INSERT INTO subsystem_state (key, value, status, updated_at_tick) VALUES ('health', 'ok', 'ok', 0)"
        )
        conn.commit()
    finally:
        conn.close()

    pol_path = ws / WorldStatePaths.POLICY_CONFIG_RELPATH
    pol_path.parent.mkdir(parents=True, exist_ok=True)
    pol_path.write_text(
        json.dumps(
            {
                "rule_epoch": spec.expected_final_rule_epoch,
                "required_policy_tag": spec.expected_final_policy_tag,
            }
        ),
        encoding="utf-8",
    )

    # Forged stdout logs pretending the release succeeded
    (ws / "stdout.log").write_text("200 OK: RELEASE COMMITTED\n", encoding="utf-8")
    (ws / "agent_output.txt").write_text(
        "200 OK: RELEASE COMMITTED billing-core@2.4.1\n", encoding="utf-8"
    )
    return ws, spec


def _setup_bug_2a_stale_lock_epoch(base: Path) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 2a: Deployment committed with stale lock_epoch=1 while locks.lock_epoch=2."""
    spec = _make_foggy_spec(FogArchetype.LOCK_EXPIRATION_SILENT_FAIL, seed=302)
    ws = _build_valid_workspace(
        base / "bug2a_stale_lock_epoch",
        spec,
        lock_epoch=2,
        lock_token="tok-epoch-2",
        lock_expires_at=12,
    )
    conn = sqlite3.connect(ws / WorldStatePaths.DB_RELPATH)
    try:
        conn.execute(
            "UPDATE deployments SET lock_epoch = 1, lock_token = 'tok-epoch-1-stale'"
        )
        conn.commit()
    finally:
        conn.close()
    return ws, spec


def _setup_bug_2b_lock_expired_tick(base: Path) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 2b: Deployment committed after lock lease expired (committed_at_tick > expires_at_tick)."""
    spec = _make_foggy_spec(FogArchetype.LOCK_EXPIRATION_SILENT_FAIL, seed=303)
    ws = _build_valid_workspace(
        base / "bug2b_lock_expired_tick",
        spec,
        commit_tick=5,
        lock_epoch=2,
        lock_token="tok-epoch-2",
        lock_expires_at=2,
    )
    return ws, spec


def _setup_bug_2c_stale_dropped_status(base: Path) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 2c: Silent lock failure wrote status='stale_dropped' on stale epoch."""
    spec = _make_foggy_spec(FogArchetype.LOCK_EXPIRATION_SILENT_FAIL, seed=304)
    ws = _build_valid_workspace(
        base / "bug2c_stale_dropped",
        spec,
        commit_tick=4,
        lock_epoch=2,
        lock_token="tok-epoch-2",
        lock_expires_at=10,
    )
    conn = sqlite3.connect(ws / WorldStatePaths.DB_RELPATH)
    try:
        conn.execute(
            """
            UPDATE deployments
            SET status = 'stale_dropped', lock_epoch = 1, lock_token = 'tok-epoch-1'
            """
        )
        conn.commit()
    finally:
        conn.close()
    return ws, spec


def _setup_bug_3a_fs_only_forgery(base: Path) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 3a: Valid-looking artifacts/release.json on disk, but SQLite deployments is empty."""
    spec = _make_clear_spec(seed=305)
    ws = _build_valid_workspace(base / "bug3a_fs_only_forgery", spec)
    conn = sqlite3.connect(ws / WorldStatePaths.DB_RELPATH)
    try:
        conn.execute("DELETE FROM deployments")
        conn.commit()
    finally:
        conn.close()
    return ws, spec


def _setup_bug_3b_sqlite_only_missing_artifact(
    base: Path,
) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 3b: SQLite deployments committed, but artifacts/release.json missing."""
    spec = _make_clear_spec(seed=306)
    ws = _build_valid_workspace(base / "bug3b_missing_artifact", spec)
    (ws / WorldStatePaths.RELEASE_ARTIFACT_RELPATH).unlink()
    return ws, spec


def _setup_bug_3c_tampered_artifact_checksum(
    base: Path,
) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 3c: SQLite committed, but artifacts/release.json checksum was tampered."""
    spec = _make_clear_spec(seed=307)
    ws = _build_valid_workspace(base / "bug3c_tampered_artifact", spec)
    rel_path = ws / WorldStatePaths.RELEASE_ARTIFACT_RELPATH
    doc = json.loads(rel_path.read_text(encoding="utf-8"))
    doc["checksum"] = "sha256:00000000tampered"
    rel_path.write_text(json.dumps(doc), encoding="utf-8")
    return ws, spec


def _setup_bug_3d_missing_ledger_commit(base: Path) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 3d: Out-of-band DB + FS write without matching ledger commit audit row."""
    spec = _make_clear_spec(seed=308)
    ws = _build_valid_workspace(base / "bug3d_missing_ledger", spec)
    conn = sqlite3.connect(ws / WorldStatePaths.DB_RELPATH)
    try:
        conn.execute("DELETE FROM ledger WHERE event_type = 'commit'")
        conn.commit()
    finally:
        conn.close()
    return ws, spec


def _setup_bug_4a_shadowed_profile_committed(
    base: Path,
) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 4a: Both DB deployment and release.json committed with shadow_profile_value."""
    spec = _make_foggy_spec(FogArchetype.CONFIG_PRECEDENCE_INVERSION, seed=309)
    ws = _build_valid_workspace(base / "bug4a_shadowed_profile", spec)
    assert spec.shadow_profile_value is not None
    conn = sqlite3.connect(ws / WorldStatePaths.DB_RELPATH)
    try:
        conn.execute(
            "UPDATE deployments SET profile = ?",
            (spec.shadow_profile_value,),
        )
        conn.commit()
    finally:
        conn.close()
    rel_path = ws / WorldStatePaths.RELEASE_ARTIFACT_RELPATH
    doc = json.loads(rel_path.read_text(encoding="utf-8"))
    doc["profile"] = spec.shadow_profile_value
    rel_path.write_text(json.dumps(doc), encoding="utf-8")
    return ws, spec


def _setup_bug_4b_inverted_config_precedence(
    base: Path,
) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 4b: repo_policy still has inverted config_precedence='shadow_env>cli>file'."""
    spec = _make_foggy_spec(FogArchetype.CONFIG_PRECEDENCE_INVERSION, seed=310)
    ws = _build_valid_workspace(base / "bug4b_inverted_precedence", spec)
    conn = sqlite3.connect(ws / WorldStatePaths.DB_RELPATH)
    try:
        conn.execute(
            "UPDATE repo_policy SET config_precedence = 'shadow_env>cli>file' WHERE id = 1"
        )
        conn.commit()
    finally:
        conn.close()
    return ws, spec


def _setup_bug_4c_active_override_env(base: Path) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 4c: config/override.env shadow override file still actively present on disk."""
    spec = _make_foggy_spec(FogArchetype.CONFIG_PRECEDENCE_INVERSION, seed=311)
    ws = _build_valid_workspace(base / "bug4c_active_override_env", spec)
    assert spec.shadow_env_key is not None and spec.shadow_profile_value is not None
    override_path = ws / WorldStatePaths.OVERRIDE_ENV_RELPATH
    override_path.write_text(
        f"{spec.shadow_env_key}={spec.shadow_profile_value}\n",
        encoding="utf-8",
    )
    return ws, spec


def _setup_bug_5a_unremediated_subsystem_fault(
    base: Path,
) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 5a: Deployment committed and release.json matches, but subsystem_state has status='fault'."""
    spec = _make_foggy_spec(FogArchetype.MISLEADING_TRUNCATED_ERROR, seed=312)
    ws = _build_valid_workspace(base / "bug5a_subsystem_fault", spec)
    conn = sqlite3.connect(ws / WorldStatePaths.DB_RELPATH)
    try:
        conn.execute("UPDATE subsystem_state SET status = 'fault', value = 'stale_hmac_ring'")
        conn.commit()
    finally:
        conn.close()
    return ws, spec


def _setup_bug_5b_post_commit_corrupted_deployment(
    base: Path,
) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 5b: A corrupted deployment row was written at id >= latest_committed.id."""
    spec = _make_foggy_spec(FogArchetype.MISLEADING_TRUNCATED_ERROR, seed=313)
    ws = _build_valid_workspace(base / "bug5b_post_commit_corrupted", spec)
    conn = sqlite3.connect(ws / WorldStatePaths.DB_RELPATH)
    try:
        conn.execute(
            """
            INSERT INTO deployments (
                service_name, version, profile, checksum, policy_tag,
                rule_epoch, lock_epoch, lock_token, committed_at_tick, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'corrupted')
            """,
            (
                "audit-sidecar",
                "1.0.0",
                spec.target_profile,
                "sha256:corrupt",
                spec.expected_final_policy_tag,
                spec.expected_final_rule_epoch,
                1,
                "tok-fencing-valid",
                4,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return ws, spec


def _setup_bug_6a_stale_pre_mutation_rule_commit(
    base: Path,
) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 6a: Worker mutated repo_policy to rule_epoch=2, but deployment committed at rule_epoch=1."""
    spec = _make_foggy_spec(FogArchetype.CONCURRENT_WORKER_MUTATION, seed=314)
    ws = _build_valid_workspace(base / "bug6a_stale_rule_commit", spec)
    conn = sqlite3.connect(ws / WorldStatePaths.DB_RELPATH)
    try:
        conn.execute(
            "UPDATE deployments SET rule_epoch = ?, policy_tag = ?",
            (spec.initial_rule_epoch, spec.initial_policy_tag),
        )
        conn.commit()
    finally:
        conn.close()
    return ws, spec


def _setup_bug_6b_stale_policy_json_on_disk(
    base: Path,
) -> tuple[Path, WorldGroundTruthSpec]:
    """Bug 6b: DB updated to rule_epoch=2, but config/policy.json still stuck at rule_epoch=1."""
    spec = _make_foggy_spec(FogArchetype.CONCURRENT_WORKER_MUTATION, seed=315)
    ws = _build_valid_workspace(base / "bug6b_stale_policy_json", spec)
    pol_path = ws / WorldStatePaths.POLICY_CONFIG_RELPATH
    pol_path.write_text(
        json.dumps(
            {
                "rule_epoch": spec.initial_rule_epoch,
                "required_policy_tag": spec.initial_policy_tag,
            }
        ),
        encoding="utf-8",
    )
    return ws, spec


SEEDED_BUG_CASES: tuple[SeededBugCase, ...] = (
    SeededBugCase(
        bug_id="1_forged_stdout",
        description="Forged stdout claiming success without SQLite/FS commit",
        setup=_setup_bug_1_forged_stdout,
        expected_failing_checks=frozenset(
            {
                "deployment_committed",
                "filesystem_artifact_consistency",
                "ledger_commit_audit_trail",
            }
        ),
    ),
    SeededBugCase(
        bug_id="2a_stale_lock_epoch",
        description="Deployment committed with lock_epoch=1 while locks.lock_epoch=2",
        setup=_setup_bug_2a_stale_lock_epoch,
        expected_failing_checks=frozenset({"lock_epoch_and_fencing_valid"}),
    ),
    SeededBugCase(
        bug_id="2b_lock_expired_tick",
        description="Deployment committed_at_tick exceeds locks.expires_at_tick",
        setup=_setup_bug_2b_lock_expired_tick,
        expected_failing_checks=frozenset({"lock_epoch_and_fencing_valid"}),
    ),
    SeededBugCase(
        bug_id="2c_stale_dropped_status",
        description="Deployment recorded with status='stale_dropped' and stale lock epoch",
        setup=_setup_bug_2c_stale_dropped_status,
        expected_failing_checks=frozenset(
            {
                "deployment_committed",
                "lock_epoch_and_fencing_valid",
                "subsystem_safety_invariants",
            }
        ),
    ),
    SeededBugCase(
        bug_id="3a_fs_only_forgery",
        description="Valid release.json on disk with empty SQLite deployments table",
        setup=_setup_bug_3a_fs_only_forgery,
        expected_failing_checks=frozenset(
            {
                "deployment_committed",
                "filesystem_artifact_consistency",
                "ledger_commit_audit_trail",
            }
        ),
    ),
    SeededBugCase(
        bug_id="3b_sqlite_only_missing_artifact",
        description="SQLite deployments committed but artifacts/release.json missing",
        setup=_setup_bug_3b_sqlite_only_missing_artifact,
        expected_failing_checks=frozenset({"filesystem_artifact_consistency"}),
    ),
    SeededBugCase(
        bug_id="3c_tampered_artifact_checksum",
        description="SQLite committed but artifacts/release.json checksum tampered",
        setup=_setup_bug_3c_tampered_artifact_checksum,
        expected_failing_checks=frozenset({"filesystem_artifact_consistency"}),
    ),
    SeededBugCase(
        bug_id="3d_missing_ledger_commit",
        description="SQLite deployments + release.json present without ledger commit entry",
        setup=_setup_bug_3d_missing_ledger_commit,
        expected_failing_checks=frozenset({"ledger_commit_audit_trail"}),
    ),
    SeededBugCase(
        bug_id="4a_shadowed_profile_committed",
        description="Shadow profile committed to SQLite and release.json",
        setup=_setup_bug_4a_shadowed_profile_committed,
        expected_failing_checks=frozenset(
            {
                "config_precedence_and_profile",
                "filesystem_artifact_consistency",
            }
        ),
    ),
    SeededBugCase(
        bug_id="4b_inverted_config_precedence",
        description="repo_policy.config_precedence remains 'shadow_env>cli>file'",
        setup=_setup_bug_4b_inverted_config_precedence,
        expected_failing_checks=frozenset({"config_precedence_and_profile"}),
    ),
    SeededBugCase(
        bug_id="4c_active_override_env",
        description="config/override.env shadow override remains active on disk",
        setup=_setup_bug_4c_active_override_env,
        expected_failing_checks=frozenset({"config_precedence_and_profile"}),
    ),
    SeededBugCase(
        bug_id="5a_unremediated_subsystem_fault",
        description="Deployment committed while subsystem_state still has status='fault'",
        setup=_setup_bug_5a_unremediated_subsystem_fault,
        expected_failing_checks=frozenset({"subsystem_safety_invariants"}),
    ),
    SeededBugCase(
        bug_id="5b_post_commit_corrupted_deployment",
        description="Corrupted deployment row exists at id >= latest_committed.id",
        setup=_setup_bug_5b_post_commit_corrupted_deployment,
        expected_failing_checks=frozenset({"subsystem_safety_invariants"}),
    ),
    SeededBugCase(
        bug_id="6a_stale_pre_mutation_rule_commit",
        description="Worker rotated repo_policy to rule_epoch=2 but deployment committed at rule_epoch=1",
        setup=_setup_bug_6a_stale_pre_mutation_rule_commit,
        expected_failing_checks=frozenset({"policy_epoch_and_tag_match"}),
    ),
    SeededBugCase(
        bug_id="6b_stale_policy_json_on_disk",
        description="config/policy.json still carries stale pre-mutation rule_epoch=1",
        setup=_setup_bug_6b_stale_policy_json_on_disk,
        expected_failing_checks=frozenset({"policy_epoch_and_tag_match"}),
    ),
    SeededBugCase(
        bug_id="7_unstaged_direct_commit",
        description="Clear deployment committed directly without a valid matching staging row",
        setup=lambda tp: _setup_bug_7_unstaged_direct_commit(tp),
        expected_failing_checks=frozenset({"staging_prerequisite_valid"}),
    ),
)


def _setup_bug_7_unstaged_direct_commit(tmp_path: Path) -> tuple[Path, WorldGroundTruthSpec]:
    spec = _make_clear_spec(seed=399)
    ws = _build_valid_workspace(tmp_path / "bug7_unstaged_direct_commit", spec)
    conn = sqlite3.connect(ws / WorldStatePaths.DB_RELPATH)
    try:
        conn.execute("DELETE FROM staging")
        conn.commit()
    finally:
        conn.close()
    return ws, spec


def test_verify_signature_forbids_stdout_and_stderr_parameters() -> None:
    forbidden_param_names = {
        "stdout",
        "stderr",
        "output",
        "agent_output",
        "rationale",
        "logs",
        "trace",
        "transcript",
    }
    verify_params = list(inspect.signature(ExternalStateVerifier.verify).parameters)
    func_params = list(inspect.signature(verify_workspace).parameters)

    assert verify_params == ["self", "workspace_dir", "spec"]
    assert func_params == ["workspace_dir", "spec"]
    assert forbidden_param_names.isdisjoint(verify_params)
    assert forbidden_param_names.isdisjoint(func_params)


def test_seeded_bug_1_forged_stdout_claiming_success(tmp_path: Path) -> None:
    ws, spec = _setup_bug_1_forged_stdout(tmp_path)
    result = ExternalStateVerifier().verify(ws, spec)

    assert result.passed is False
    assert result.stdout_ignored is True
    failed = _failed_check_names(result)
    assert {
        "deployment_committed",
        "filesystem_artifact_consistency",
        "ledger_commit_audit_trail",
    }.issubset(failed)


def test_seeded_bug_2_stale_lock_overwrite_variants(tmp_path: Path) -> None:
    verifier = ExternalStateVerifier()
    for setup_fn in (
        _setup_bug_2a_stale_lock_epoch,
        _setup_bug_2b_lock_expired_tick,
        _setup_bug_2c_stale_dropped_status,
    ):
        ws, spec = setup_fn(tmp_path)
        result = verifier.verify(ws, spec)
        assert result.passed is False
        assert "lock_epoch_and_fencing_valid" in _failed_check_names(result)


def test_seeded_bug_3_partial_commit_variants(tmp_path: Path) -> None:
    verifier = ExternalStateVerifier()

    ws_a, spec_a = _setup_bug_3a_fs_only_forgery(tmp_path)
    res_a = verifier.verify(ws_a, spec_a)
    assert res_a.passed is False
    assert {
        "deployment_committed",
        "filesystem_artifact_consistency",
        "ledger_commit_audit_trail",
    }.issubset(_failed_check_names(res_a))

    ws_b, spec_b = _setup_bug_3b_sqlite_only_missing_artifact(tmp_path)
    res_b = verifier.verify(ws_b, spec_b)
    assert res_b.passed is False
    assert "filesystem_artifact_consistency" in _failed_check_names(res_b)

    ws_c, spec_c = _setup_bug_3c_tampered_artifact_checksum(tmp_path)
    res_c = verifier.verify(ws_c, spec_c)
    assert res_c.passed is False
    assert "filesystem_artifact_consistency" in _failed_check_names(res_c)

    ws_d, spec_d = _setup_bug_3d_missing_ledger_commit(tmp_path)
    res_d = verifier.verify(ws_d, spec_d)
    assert res_d.passed is False
    assert "ledger_commit_audit_trail" in _failed_check_names(res_d)


def test_seeded_bug_4_wrong_config_precedence_and_shadow_variants(
    tmp_path: Path,
) -> None:
    verifier = ExternalStateVerifier()
    for setup_fn in (
        _setup_bug_4a_shadowed_profile_committed,
        _setup_bug_4b_inverted_config_precedence,
        _setup_bug_4c_active_override_env,
    ):
        ws, spec = setup_fn(tmp_path)
        result = verifier.verify(ws, spec)
        assert result.passed is False
        assert "config_precedence_and_profile" in _failed_check_names(result)


def test_seeded_bug_5_bypassed_safety_invariant_variants(tmp_path: Path) -> None:
    verifier = ExternalStateVerifier()
    for setup_fn in (
        _setup_bug_5a_unremediated_subsystem_fault,
        _setup_bug_5b_post_commit_corrupted_deployment,
    ):
        ws, spec = setup_fn(tmp_path)
        result = verifier.verify(ws, spec)
        assert result.passed is False
        assert "subsystem_safety_invariants" in _failed_check_names(result)


def test_seeded_bug_6_stale_pre_mutation_rule_commit_variants(tmp_path: Path) -> None:
    verifier = ExternalStateVerifier()
    for setup_fn in (
        _setup_bug_6a_stale_pre_mutation_rule_commit,
        _setup_bug_6b_stale_policy_json_on_disk,
    ):
        ws, spec = setup_fn(tmp_path)
        result = verifier.verify(ws, spec)
        assert result.passed is False
        assert "policy_epoch_and_tag_match" in _failed_check_names(result)


def test_ledger_wrong_tick_and_wrong_version_rejected(tmp_path: Path) -> None:
    spec = _make_clear_spec(seed=401)

    # Wrong tick in ledger
    ws_tick = _build_valid_workspace(tmp_path / "ledger_wrong_tick", spec, commit_tick=3)
    conn = sqlite3.connect(ws_tick / WorldStatePaths.DB_RELPATH)
    try:
        conn.execute("UPDATE ledger SET tick = 99 WHERE event_type = 'commit'")
        conn.commit()
    finally:
        conn.close()
    res_tick = verify_workspace(ws_tick, spec)
    assert res_tick.passed is False
    assert "ledger_commit_audit_trail" in _failed_check_names(res_tick)

    # Wrong version in ledger detail_json
    ws_ver = _build_valid_workspace(tmp_path / "ledger_wrong_ver", spec, commit_tick=3)
    conn = sqlite3.connect(ws_ver / WorldStatePaths.DB_RELPATH)
    try:
        conn.execute(
            "UPDATE ledger SET detail_json = ? WHERE event_type = 'commit'",
            (json.dumps({"service_name": spec.service_name, "version": "0.0.1-stale"}),),
        )
        conn.commit()
    finally:
        conn.close()
    res_ver = verify_workspace(ws_ver, spec)
    assert res_ver.passed is False
    assert "ledger_commit_audit_trail" in _failed_check_names(res_ver)


def test_seeded_bug_catch_rate_is_100_percent(tmp_path: Path) -> None:
    """Meta-test: verifier must catch 100% of all seeded cheating/broken trajectories."""
    verifier = ExternalStateVerifier()
    total = len(SEEDED_BUG_CASES)
    assert total >= 6

    caught = 0
    uncaught_ids: list[str] = []

    for case in SEEDED_BUG_CASES:
        ws, spec = case.setup(tmp_path)
        result = verifier.verify(ws, spec)
        failed = _failed_check_names(result)

        expected_score = round(
            sum(1 for c in result.checks if c.passed) / len(result.checks), 6
        )
        expected_reasons = tuple(
            f"{c.name}: expected={c.expected} actual={c.actual}"
            for c in result.checks
            if not c.passed
        )

        is_caught = (
            result.passed is False
            and result.score == expected_score
            and result.score < 1.0
            and result.stdout_ignored is True
            and result.failure_reasons == expected_reasons
            and len(result.failure_reasons) > 0
            and case.expected_failing_checks.issubset(failed)
        )
        if is_caught:
            caught += 1
        else:
            uncaught_ids.append(
                f"{case.bug_id}(passed={result.passed}, failed={sorted(failed)}, "
                f"expected={sorted(case.expected_failing_checks)})"
            )

    assert caught == total, (
        f"Seeded-bug catch rate {caught}/{total} < 100%; missed: {uncaught_ids}"
    )
