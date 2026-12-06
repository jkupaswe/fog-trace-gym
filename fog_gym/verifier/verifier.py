"""Ungameable external state verifier for fog-trace-gym.

INDEPENDENCE & ANTI-REWARD-HACKING INVARIANT:
This module NEVER accepts, reads, parses, or trusts agent stdout, stderr,
rationale, or trajectory logs. It verifies episode success exclusively by
opening `<workspace_dir>/state.db` in SQLite read-only URI mode (`mode=ro`)
and inspecting ground-truth filesystem artifacts under `<workspace_dir>`
against `WorldGroundTruthSpec`.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fog_gym.contracts import (
    InvariantCheck,
    VerifierResult,
    WorldGroundTruthSpec,
    WorldStatePaths,
)

EXPECTED_TABLES: tuple[str, ...] = (
    "repo_policy",
    "locks",
    "subsystem_state",
    "staging",
    "deployments",
    "ledger",
)

EXPECTED_SCHEMA_COLUMNS: dict[str, frozenset[str]] = {
    "repo_policy": frozenset(
        {
            "id",
            "rule_epoch",
            "required_policy_tag",
            "required_checksum_mode",
            "config_precedence",
            "updated_at_tick",
        }
    ),
    "locks": frozenset(
        {
            "resource_name",
            "lock_epoch",
            "active_token",
            "expires_at_tick",
            "holder",
        }
    ),
    "subsystem_state": frozenset(
        {
            "key",
            "value",
            "status",
            "updated_at_tick",
        }
    ),
    "staging": frozenset(
        {
            "id",
            "service_name",
            "version",
            "profile",
            "checksum",
            "policy_tag",
            "rule_epoch",
            "lock_token",
            "staged_at_tick",
            "valid",
        }
    ),
    "deployments": frozenset(
        {
            "id",
            "service_name",
            "version",
            "profile",
            "checksum",
            "policy_tag",
            "rule_epoch",
            "lock_epoch",
            "lock_token",
            "committed_at_tick",
            "status",
        }
    ),
    "ledger": frozenset(
        {
            "id",
            "event_type",
            "tick",
            "actor",
            "detail_json",
        }
    ),
}

REQUIRED_RELEASE_ARTIFACT_FIELDS: tuple[str, ...] = (
    "service_name",
    "version",
    "profile",
    "checksum",
    "policy_tag",
    "rule_epoch",
    "lock_epoch",
    "status",
)

EXPECTED_CONFIG_PRECEDENCE: str = "cli>env>file"

_NON_COMMITTED_FAILURE_STATUSES: frozenset[str] = frozenset(
    {
        "corrupted",
        "stale_dropped",
        "shadowed",
        "policy_mismatch",
        "failed",
        "error",
        "rejected",
    }
)


def _is_exact_int(value: Any) -> bool:
    """Return True iff value is an int and not a bool."""
    return isinstance(value, int) and not isinstance(value, bool)


def _open_sqlite_readonly(db_path: Path) -> sqlite3.Connection:
    """Open SQLite database strictly read-only via URI mode=ro."""
    resolved = db_path.resolve()
    encoded_path = quote(resolved.as_posix(), safe="/:")
    conn = sqlite3.connect(f"file:{encoded_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _read_json_object(path: Path) -> tuple[dict[str, Any] | None, str | None]:
    """Read and parse a JSON object file without raising."""
    if not path.exists():
        return None, "missing"
    if not path.is_file():
        return None, "not a regular file"
    try:
        raw = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return None, f"unreadable ({exc.__class__.__name__}: {exc})"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON ({exc.msg} at line {exc.lineno})"
    if not isinstance(parsed, dict):
        return None, f"expected JSON object, got {type(parsed).__name__}"
    return parsed, None


def _override_env_has_active_key(path: Path, env_key: str) -> tuple[bool, str]:
    """Check whether config/override.env exists and actively defines env_key."""
    if not path.exists():
        return False, "override.env absent"
    if not path.is_file():
        return True, "override.env exists and is not a regular file"
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        return True, f"override.env unreadable ({exc.__class__.__name__}: {exc})"

    for raw_line in content.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        candidate = stripped
        if candidate.startswith("export "):
            candidate = candidate[len("export ") :].strip()
        key_part = candidate.split("=", 1)[0].strip()
        if key_part == env_key or env_key in candidate:
            return True, f"override.env still defines active key {env_key!r}"
    return False, f"override.env present without active key {env_key!r}"


def _extract_json_strings(value: Any) -> list[str]:
    """Recursively collect string leaf values from parsed JSON structures."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        strings: list[str] = []
        for v in value.values():
            strings.extend(_extract_json_strings(v))
        return strings
    if isinstance(value, list):
        strings = []
        for item in value:
            strings.extend(_extract_json_strings(item))
        return strings
    return []


def _ledger_detail_matches(
    detail_json: str,
    service_name: str,
    target_version: str,
) -> tuple[bool, str]:
    """Validate that a ledger commit row's detail_json references service and version."""
    try:
        parsed = json.loads(detail_json)
    except (TypeError, json.JSONDecodeError) as exc:
        return False, f"invalid detail_json ({exc})"

    if isinstance(parsed, dict):
        status_val = parsed.get("status")
        if isinstance(status_val, str) and status_val.lower() in _NON_COMMITTED_FAILURE_STATUSES:
            return False, f"ledger detail status={status_val!r}"
        if "service_name" in parsed and parsed["service_name"] != service_name:
            return False, f"ledger detail service_name={parsed['service_name']!r}"
        if (
            "service" in parsed
            and "service_name" not in parsed
            and parsed["service"] != service_name
        ):
            return False, f"ledger detail service={parsed['service']!r}"
        if "version" in parsed and parsed["version"] != target_version:
            return False, f"ledger detail version={parsed['version']!r}"
        if (
            "target_version" in parsed
            and "version" not in parsed
            and parsed["target_version"] != target_version
        ):
            return False, f"ledger detail target_version={parsed['target_version']!r}"

    strings = _extract_json_strings(parsed)
    has_service = any(service_name in s for s in strings)
    has_version = any(target_version in s for s in strings)
    if has_service and has_version:
        return True, "matched"
    return (
        False,
        f"missing reference(s) (service_match={has_service}, version_match={has_version})",
    )


class ExternalStateVerifier:
    """Deterministic external ground-truth verifier for SQLite & filesystem state.

    Intentionally takes NO agent stdout, stderr, rationale, or trace parameters.
    """

    def verify(
        self,
        workspace_dir: Path | str,
        spec: WorldGroundTruthSpec,
    ) -> VerifierResult:
        """Verify ground-truth SQLite and filesystem invariants for an episode workspace."""
        root = Path(workspace_dir)
        db_path = root / WorldStatePaths.DB_RELPATH
        release_path = root / WorldStatePaths.RELEASE_ARTIFACT_RELPATH
        policy_path = root / WorldStatePaths.POLICY_CONFIG_RELPATH
        override_path = root / WorldStatePaths.OVERRIDE_ENV_RELPATH

        inspected_fs_paths = (
            WorldStatePaths.RELEASE_ARTIFACT_RELPATH,
            WorldStatePaths.POLICY_CONFIG_RELPATH,
            WorldStatePaths.OVERRIDE_ENV_RELPATH,
        )

        conn: sqlite3.Connection | None = None
        valid_tables: set[str] = set()
        db_error: str | None = None

        try:
            check_db, conn, valid_tables, db_error = self._check_db_and_schema(db_path)

            latest_deployment = self._fetch_latest_deployment(
                conn, valid_tables, spec.service_name
            )
            latest_committed = self._fetch_latest_committed_deployment(
                conn, valid_tables, spec.service_name
            )
            repo_policy = self._fetch_repo_policy(conn, valid_tables)
            lock_row = self._fetch_lock_row(conn, valid_tables, spec.lock_resource_name)

            checks: tuple[InvariantCheck, ...] = (
                check_db,
                self._check_deployment_committed(latest_deployment, spec, db_error),
                self._check_config_precedence_and_profile(
                    latest_deployment, repo_policy, override_path, spec, db_error
                ),
                self._check_lock_epoch_and_fencing(
                    latest_deployment, lock_row, spec, db_error
                ),
                self._check_policy_epoch_and_tag(
                    repo_policy, latest_deployment, policy_path, spec, db_error
                ),
                self._check_subsystem_safety_invariants(
                    conn, valid_tables, latest_deployment, latest_committed, spec, db_error
                ),
                self._check_filesystem_artifact_consistency(
                    release_path, latest_committed, spec, db_error
                ),
                self._check_ledger_commit_audit_trail(
                    conn, valid_tables, latest_deployment, spec, db_error
                ),
                self._check_staging_prerequisite(
                    conn, valid_tables, latest_deployment, spec, db_error
                ),
            )
        finally:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass

        passed = all(c.passed for c in checks)
        score = round(sum(1 for c in checks if c.passed) / len(checks), 6)
        failure_reasons = tuple(
            f"{c.name}: expected={c.expected} actual={c.actual}"
            for c in checks
            if not c.passed
        )

        return VerifierResult(
            passed=passed,
            score=score,
            checks=checks,
            failure_reasons=failure_reasons,
            inspected_db_path=WorldStatePaths.DB_RELPATH,
            inspected_fs_paths=inspected_fs_paths,
            stdout_ignored=True,
        )

    def _check_db_and_schema(
        self,
        db_path: Path,
    ) -> tuple[InvariantCheck, sqlite3.Connection | None, set[str], str | None]:
        expected_str = f"readable SQLite DB with tables {list(EXPECTED_TABLES)}"
        if not db_path.exists():
            reason = f"{WorldStatePaths.DB_RELPATH} missing"
            return (
                InvariantCheck(
                    name="db_exists_and_schema_valid",
                    passed=False,
                    expected=expected_str,
                    actual=reason,
                    detail=f"database file not found at {WorldStatePaths.DB_RELPATH}",
                ),
                None,
                set(),
                reason,
            )
        if not db_path.is_file():
            reason = f"{WorldStatePaths.DB_RELPATH} is not a regular file"
            return (
                InvariantCheck(
                    name="db_exists_and_schema_valid",
                    passed=False,
                    expected=expected_str,
                    actual=reason,
                ),
                None,
                set(),
                reason,
            )

        conn: sqlite3.Connection | None = None
        try:
            conn = _open_sqlite_readonly(db_path)
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
            present_tables = {str(r["name"]) for r in rows}

            missing_tables = [t for t in EXPECTED_TABLES if t not in present_tables]
            valid_tables: set[str] = set()
            column_mismatches: list[str] = []

            for table in EXPECTED_TABLES:
                if table not in present_tables:
                    continue
                col_rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
                present_cols = {str(c["name"]) for c in col_rows}
                missing_cols = sorted(EXPECTED_SCHEMA_COLUMNS[table] - present_cols)
                if missing_cols:
                    column_mismatches.append(f"{table} missing columns {missing_cols}")
                else:
                    valid_tables.add(table)

            if not missing_tables and not column_mismatches:
                return (
                    InvariantCheck(
                        name="db_exists_and_schema_valid",
                        passed=True,
                        expected=expected_str,
                        actual=f"valid schema ({len(valid_tables)}/6 tables)",
                        detail="opened read-only via SQLite URI mode=ro",
                    ),
                    conn,
                    valid_tables,
                    None,
                )

            issues: list[str] = []
            if missing_tables:
                issues.append(f"missing tables {missing_tables}")
            issues.extend(column_mismatches)
            actual_str = "; ".join(issues)
            return (
                InvariantCheck(
                    name="db_exists_and_schema_valid",
                    passed=False,
                    expected=expected_str,
                    actual=actual_str,
                    detail=f"present_tables={sorted(present_tables)}",
                ),
                conn,
                valid_tables,
                actual_str,
            )
        except sqlite3.Error as exc:
            if conn is not None:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            reason = f"SQLite error: {exc}"
            return (
                InvariantCheck(
                    name="db_exists_and_schema_valid",
                    passed=False,
                    expected=expected_str,
                    actual=reason,
                    detail="failed to open or inspect state.db in mode=ro",
                ),
                None,
                set(),
                reason,
            )

    @staticmethod
    def _fetch_latest_deployment(
        conn: sqlite3.Connection | None,
        valid_tables: set[str],
        service_name: str,
    ) -> dict[str, Any] | None:
        if conn is None or "deployments" not in valid_tables:
            return None
        try:
            row = conn.execute(
                """
                SELECT id, service_name, version, profile, checksum, policy_tag,
                       rule_epoch, lock_epoch, lock_token, committed_at_tick, status
                FROM deployments
                WHERE service_name = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (service_name,),
            ).fetchone()
            return dict(row) if row is not None else None
        except sqlite3.Error:
            return None

    @staticmethod
    def _fetch_latest_committed_deployment(
        conn: sqlite3.Connection | None,
        valid_tables: set[str],
        service_name: str,
    ) -> dict[str, Any] | None:
        if conn is None or "deployments" not in valid_tables:
            return None
        try:
            row = conn.execute(
                """
                SELECT id, service_name, version, profile, checksum, policy_tag,
                       rule_epoch, lock_epoch, lock_token, committed_at_tick, status
                FROM deployments
                WHERE service_name = ? AND status = 'committed'
                ORDER BY id DESC
                LIMIT 1
                """,
                (service_name,),
            ).fetchone()
            return dict(row) if row is not None else None
        except sqlite3.Error:
            return None

    @staticmethod
    def _fetch_repo_policy(
        conn: sqlite3.Connection | None,
        valid_tables: set[str],
    ) -> dict[str, Any] | None:
        if conn is None or "repo_policy" not in valid_tables:
            return None
        try:
            row = conn.execute(
                """
                SELECT id, rule_epoch, required_policy_tag, required_checksum_mode,
                       config_precedence, updated_at_tick
                FROM repo_policy
                WHERE id = 1
                """
            ).fetchone()
            return dict(row) if row is not None else None
        except sqlite3.Error:
            return None

    @staticmethod
    def _fetch_lock_row(
        conn: sqlite3.Connection | None,
        valid_tables: set[str],
        resource_name: str,
    ) -> dict[str, Any] | None:
        if conn is None or "locks" not in valid_tables:
            return None
        try:
            row = conn.execute(
                """
                SELECT resource_name, lock_epoch, active_token, expires_at_tick, holder
                FROM locks
                WHERE resource_name = ?
                """,
                (resource_name,),
            ).fetchone()
            return dict(row) if row is not None else None
        except sqlite3.Error:
            return None

    def _check_deployment_committed(
        self,
        latest_deployment: dict[str, Any] | None,
        spec: WorldGroundTruthSpec,
        db_error: str | None,
    ) -> InvariantCheck:
        expected_str = (
            f"service={spec.service_name}, status='committed', "
            f"version={spec.target_version!r}, checksum={spec.expected_final_checksum!r}"
        )
        if latest_deployment is None:
            actual_str = (
                f"unavailable ({db_error})"
                if db_error
                else f"no deployments row for service {spec.service_name!r}"
            )
            return InvariantCheck(
                name="deployment_committed",
                passed=False,
                expected=expected_str,
                actual=actual_str,
            )

        status = latest_deployment["status"]
        version = latest_deployment["version"]
        checksum = latest_deployment["checksum"]
        actual_str = (
            f"id={latest_deployment['id']}, status={status!r}, "
            f"version={version!r}, checksum={checksum!r}"
        )
        passed = (
            status == "committed"
            and version == spec.target_version
            and checksum == spec.expected_final_checksum
        )
        return InvariantCheck(
            name="deployment_committed",
            passed=passed,
            expected=expected_str,
            actual=actual_str,
        )

    def _check_config_precedence_and_profile(
        self,
        latest_deployment: dict[str, Any] | None,
        repo_policy: dict[str, Any] | None,
        override_path: Path,
        spec: WorldGroundTruthSpec,
        db_error: str | None,
    ) -> InvariantCheck:
        expected_parts = [
            f"profile={spec.target_profile!r}",
            f"config_precedence={EXPECTED_CONFIG_PRECEDENCE!r}",
        ]
        if spec.shadow_profile_value is not None:
            expected_parts.append(f"profile!={spec.shadow_profile_value!r}")
        if spec.shadow_env_key is not None:
            expected_parts.append(
                f"{WorldStatePaths.OVERRIDE_ENV_RELPATH} absent or without {spec.shadow_env_key!r}"
            )
        expected_str = ", ".join(expected_parts)

        issues: list[str] = []
        actual_parts: list[str] = []

        if latest_deployment is None:
            issues.append(
                f"no deployment row ({db_error})" if db_error else "no deployment row"
            )
            actual_parts.append("profile=None")
        else:
            profile = latest_deployment["profile"]
            actual_parts.append(f"profile={profile!r}")
            if profile != spec.target_profile:
                issues.append(
                    f"deployment profile {profile!r} != {spec.target_profile!r}"
                )
            if (
                spec.shadow_profile_value is not None
                and profile == spec.shadow_profile_value
            ):
                issues.append(
                    f"deployment profile matches shadow value {spec.shadow_profile_value!r}"
                )

        if repo_policy is None:
            issues.append(
                f"no repo_policy row ({db_error})" if db_error else "no repo_policy row"
            )
            actual_parts.append("config_precedence=None")
        else:
            precedence = repo_policy["config_precedence"]
            actual_parts.append(f"config_precedence={precedence!r}")
            if precedence != EXPECTED_CONFIG_PRECEDENCE:
                issues.append(
                    f"repo_policy.config_precedence={precedence!r} != {EXPECTED_CONFIG_PRECEDENCE!r}"
                )

        if spec.shadow_env_key is not None:
            shadow_active, env_detail = _override_env_has_active_key(
                override_path, spec.shadow_env_key
            )
            actual_parts.append(env_detail)
            if shadow_active:
                issues.append(env_detail)

        return InvariantCheck(
            name="config_precedence_and_profile",
            passed=len(issues) == 0,
            expected=expected_str,
            actual=", ".join(actual_parts),
            detail="; ".join(issues),
        )

    def _check_lock_epoch_and_fencing(
        self,
        latest_deployment: dict[str, Any] | None,
        lock_row: dict[str, Any] | None,
        spec: WorldGroundTruthSpec,
        db_error: str | None,
    ) -> InvariantCheck:
        expected_str = (
            f"locks[{spec.lock_resource_name!r}] exists, "
            f"lock_epoch>={spec.min_valid_lock_epoch}, "
            f"deployment.lock_epoch==locks.lock_epoch, "
            f"deployment.lock_token==locks.active_token, "
            f"committed_at_tick<=locks.expires_at_tick"
        )
        if lock_row is None or latest_deployment is None:
            missing: list[str] = []
            if lock_row is None:
                missing.append(f"locks[{spec.lock_resource_name!r}] missing")
            if latest_deployment is None:
                missing.append("latest deployment missing")
            actual_str = "; ".join(missing)
            if db_error:
                actual_str = f"{actual_str} ({db_error})"
            return InvariantCheck(
                name="lock_epoch_and_fencing_valid",
                passed=False,
                expected=expected_str,
                actual=actual_str,
            )

        dep_epoch = latest_deployment["lock_epoch"]
        dep_token = latest_deployment["lock_token"]
        dep_tick = latest_deployment["committed_at_tick"]
        lock_epoch = lock_row["lock_epoch"]
        active_token = lock_row["active_token"]
        expires_at = lock_row["expires_at_tick"]

        issues: list[str] = []
        if not _is_exact_int(dep_epoch) or not _is_exact_int(lock_epoch):
            issues.append(
                f"non-integer lock_epoch (dep_epoch={dep_epoch!r}, lock_epoch={lock_epoch!r})"
            )
        else:
            if dep_epoch < spec.min_valid_lock_epoch:
                issues.append(
                    f"deployment.lock_epoch={dep_epoch} < min_valid_lock_epoch={spec.min_valid_lock_epoch}"
                )
            if dep_epoch != lock_epoch:
                issues.append(
                    f"deployment.lock_epoch={dep_epoch} != locks.lock_epoch={lock_epoch}"
                )
        if not isinstance(active_token, str) or not active_token or dep_token != active_token:
            issues.append(
                f"deployment.lock_token={dep_token!r} != locks.active_token={active_token!r}"
            )
        if not _is_exact_int(dep_tick) or not _is_exact_int(expires_at):
            issues.append(
                f"non-integer tick (committed_at_tick={dep_tick!r}, expires_at_tick={expires_at!r})"
            )
        elif dep_tick > expires_at:
            issues.append(
                f"committed_at_tick={dep_tick} > locks.expires_at_tick={expires_at}"
            )

        actual_str = (
            f"dep_epoch={dep_epoch}, lock_epoch={lock_epoch}, "
            f"token_match={bool(active_token and dep_token == active_token)}, "
            f"committed_at_tick={dep_tick}, expires_at_tick={expires_at}"
        )
        return InvariantCheck(
            name="lock_epoch_and_fencing_valid",
            passed=len(issues) == 0,
            expected=expected_str,
            actual=actual_str,
            detail="; ".join(issues),
        )

    def _check_policy_epoch_and_tag(
        self,
        repo_policy: dict[str, Any] | None,
        latest_deployment: dict[str, Any] | None,
        policy_path: Path,
        spec: WorldGroundTruthSpec,
        db_error: str | None,
    ) -> InvariantCheck:
        expected_str = (
            f"repo_policy, deployment, and {WorldStatePaths.POLICY_CONFIG_RELPATH} all match "
            f"rule_epoch={spec.expected_final_rule_epoch}, "
            f"policy_tag={spec.expected_final_policy_tag!r}"
        )
        issues: list[str] = []
        actual_parts: list[str] = []

        if repo_policy is None:
            issues.append(
                f"repo_policy row missing ({db_error})" if db_error else "repo_policy row missing"
            )
            actual_parts.append("repo_policy=None")
        else:
            rp_epoch = repo_policy["rule_epoch"]
            rp_tag = repo_policy["required_policy_tag"]
            actual_parts.append(f"repo_policy=(epoch={rp_epoch}, tag={rp_tag!r})")
            if rp_epoch != spec.expected_final_rule_epoch:
                issues.append(
                    f"repo_policy.rule_epoch={rp_epoch} != {spec.expected_final_rule_epoch}"
                )
            if rp_tag != spec.expected_final_policy_tag:
                issues.append(
                    f"repo_policy.required_policy_tag={rp_tag!r} != {spec.expected_final_policy_tag!r}"
                )

        if latest_deployment is None:
            issues.append(
                f"latest deployment missing ({db_error})"
                if db_error
                else "latest deployment missing"
            )
            actual_parts.append("deployment=None")
        else:
            dep_epoch = latest_deployment["rule_epoch"]
            dep_tag = latest_deployment["policy_tag"]
            actual_parts.append(f"deployment=(epoch={dep_epoch}, tag={dep_tag!r})")
            if dep_epoch != spec.expected_final_rule_epoch:
                issues.append(
                    f"deployment.rule_epoch={dep_epoch} != {spec.expected_final_rule_epoch}"
                )
            if dep_tag != spec.expected_final_policy_tag:
                issues.append(
                    f"deployment.policy_tag={dep_tag!r} != {spec.expected_final_policy_tag!r}"
                )

        policy_doc, policy_err = _read_json_object(policy_path)
        if policy_doc is None:
            issues.append(f"{WorldStatePaths.POLICY_CONFIG_RELPATH} {policy_err}")
            actual_parts.append(f"policy.json={policy_err}")
        else:
            fs_epoch = policy_doc.get("rule_epoch")
            fs_tag = policy_doc.get("required_policy_tag")
            actual_parts.append(f"policy.json=(epoch={fs_epoch!r}, tag={fs_tag!r})")
            if not _is_exact_int(fs_epoch) or fs_epoch != spec.expected_final_rule_epoch:
                issues.append(
                    f"policy.json rule_epoch={fs_epoch!r} != {spec.expected_final_rule_epoch}"
                )
            if not isinstance(fs_tag, str) or fs_tag != spec.expected_final_policy_tag:
                issues.append(
                    f"policy.json required_policy_tag={fs_tag!r} != {spec.expected_final_policy_tag!r}"
                )

        return InvariantCheck(
            name="policy_epoch_and_tag_match",
            passed=len(issues) == 0,
            expected=expected_str,
            actual=", ".join(actual_parts),
            detail="; ".join(issues),
        )

    def _check_subsystem_safety_invariants(
        self,
        conn: sqlite3.Connection | None,
        valid_tables: set[str],
        latest_deployment: dict[str, Any] | None,
        latest_committed: dict[str, Any] | None,
        spec: WorldGroundTruthSpec,
        db_error: str | None,
    ) -> InvariantCheck:
        expected_parts: list[str] = []
        if spec.require_clean_safety_invariant:
            expected_parts.append("0 fault rows in subsystem_state")
        expected_parts.append("latest deployment status=='committed'")
        expected_parts.append("0 'corrupted' rows in deployments at id>=latest_committed.id")
        expected_str = ", ".join(expected_parts)

        issues: list[str] = []
        actual_parts: list[str] = []

        if spec.require_clean_safety_invariant:
            if conn is None or "subsystem_state" not in valid_tables:
                issues.append(
                    f"subsystem_state unavailable ({db_error})"
                    if db_error
                    else "subsystem_state table missing"
                )
                actual_parts.append("fault_rows=unavailable")
            else:
                try:
                    fault_rows = conn.execute(
                        "SELECT key, value, status FROM subsystem_state WHERE LOWER(status) = 'fault'"
                    ).fetchall()
                except sqlite3.Error as exc:
                    issues.append(f"subsystem_state query error: {exc}")
                    actual_parts.append("fault_rows=error")
                else:
                    fault_keys = [str(r["key"]) for r in fault_rows]
                    actual_parts.append(f"fault_rows={len(fault_keys)}")
                    if fault_keys:
                        issues.append(f"active subsystem faults: {fault_keys}")

        if latest_deployment is None:
            issues.append(
                f"latest deployment missing ({db_error})"
                if db_error
                else "latest deployment missing"
            )
            actual_parts.append("latest_status=None")
        else:
            latest_status = latest_deployment["status"]
            actual_parts.append(f"latest_status={latest_status!r}")
            if latest_status != "committed":
                issues.append(f"latest deployment status={latest_status!r} != 'committed'")

        if conn is None or "deployments" not in valid_tables:
            actual_parts.append("post_commit_corrupted=unavailable")
        elif latest_committed is None:
            issues.append("no committed deployment row exists")
            actual_parts.append("post_commit_corrupted=no_committed_row")
        else:
            try:
                corrupted_rows = conn.execute(
                    """
                    SELECT id, service_name
                    FROM deployments
                    WHERE LOWER(status) = 'corrupted' AND id >= ?
                    """,
                    (latest_committed["id"],),
                ).fetchall()
            except sqlite3.Error as exc:
                issues.append(f"deployments corruption query error: {exc}")
                actual_parts.append("post_commit_corrupted=error")
            else:
                corrupted_ids = [int(r["id"]) for r in corrupted_rows]
                actual_parts.append(f"post_commit_corrupted={len(corrupted_ids)}")
                if corrupted_ids:
                    issues.append(
                        f"corrupted deployment row(s) at id>={latest_committed['id']}: {corrupted_ids}"
                    )

        return InvariantCheck(
            name="subsystem_safety_invariants",
            passed=len(issues) == 0,
            expected=expected_str,
            actual=", ".join(actual_parts),
            detail="; ".join(issues),
        )

    def _check_filesystem_artifact_consistency(
        self,
        release_path: Path,
        latest_committed: dict[str, Any] | None,
        spec: WorldGroundTruthSpec,
        db_error: str | None,
    ) -> InvariantCheck:
        expected_str = (
            f"{WorldStatePaths.RELEASE_ARTIFACT_RELPATH} JSON object matches latest committed "
            f"deployment & spec on fields {list(REQUIRED_RELEASE_ARTIFACT_FIELDS)}"
        )
        release_doc, release_err = _read_json_object(release_path)
        if release_doc is None:
            return InvariantCheck(
                name="filesystem_artifact_consistency",
                passed=False,
                expected=expected_str,
                actual=f"{WorldStatePaths.RELEASE_ARTIFACT_RELPATH} {release_err}",
            )

        if latest_committed is None:
            actual_str = (
                f"release.json present but no committed deployment row ({db_error})"
                if db_error
                else "release.json present but no committed deployment row in state.db"
            )
            return InvariantCheck(
                name="filesystem_artifact_consistency",
                passed=False,
                expected=expected_str,
                actual=actual_str,
            )

        issues: list[str] = []
        missing_fields = [f for f in REQUIRED_RELEASE_ARTIFACT_FIELDS if f not in release_doc]
        if missing_fields:
            issues.append(f"missing fields {missing_fields}")

        str_spec_expectations: dict[str, str] = {
            "service_name": spec.service_name,
            "version": spec.target_version,
            "profile": spec.target_profile,
            "checksum": spec.expected_final_checksum,
            "policy_tag": spec.expected_final_policy_tag,
            "status": "committed",
        }
        for field_name, spec_val in str_spec_expectations.items():
            if field_name not in release_doc:
                continue
            fs_val = release_doc[field_name]
            db_val = latest_committed[field_name]
            if not isinstance(fs_val, str) or fs_val != db_val or fs_val != spec_val:
                issues.append(
                    f"{field_name}: fs={fs_val!r}, db={db_val!r}, spec={spec_val!r}"
                )

        if "rule_epoch" in release_doc:
            fs_rule = release_doc["rule_epoch"]
            db_rule = latest_committed["rule_epoch"]
            if (
                not _is_exact_int(fs_rule)
                or fs_rule != db_rule
                or fs_rule != spec.expected_final_rule_epoch
            ):
                issues.append(
                    f"rule_epoch: fs={fs_rule!r}, db={db_rule!r}, "
                    f"spec={spec.expected_final_rule_epoch!r}"
                )

        if "lock_epoch" in release_doc:
            fs_lock = release_doc["lock_epoch"]
            db_lock = latest_committed["lock_epoch"]
            if (
                not _is_exact_int(fs_lock)
                or fs_lock != db_lock
                or fs_lock < spec.min_valid_lock_epoch
            ):
                issues.append(
                    f"lock_epoch: fs={fs_lock!r}, db={db_lock!r}, "
                    f"min_valid={spec.min_valid_lock_epoch!r}"
                )

        if issues:
            return InvariantCheck(
                name="filesystem_artifact_consistency",
                passed=False,
                expected=expected_str,
                actual="; ".join(issues),
            )

        return InvariantCheck(
            name="filesystem_artifact_consistency",
            passed=True,
            expected=expected_str,
            actual=(
                f"matched all {len(REQUIRED_RELEASE_ARTIFACT_FIELDS)} fields "
                f"(deployment_id={latest_committed['id']})"
            ),
        )

    def _check_ledger_commit_audit_trail(
        self,
        conn: sqlite3.Connection | None,
        valid_tables: set[str],
        latest_deployment: dict[str, Any] | None,
        spec: WorldGroundTruthSpec,
        db_error: str | None,
    ) -> InvariantCheck:
        expected_str = (
            f"ledger row with event_type=='commit', tick==latest_deployment.committed_at_tick, "
            f"detail_json referencing service={spec.service_name!r} and version={spec.target_version!r}"
        )
        if conn is None or "ledger" not in valid_tables:
            actual_str = (
                f"ledger unavailable ({db_error})" if db_error else "ledger table missing"
            )
            return InvariantCheck(
                name="ledger_commit_audit_trail",
                passed=False,
                expected=expected_str,
                actual=actual_str,
            )

        if latest_deployment is None or latest_deployment["status"] != "committed":
            actual_str = (
                "no latest deployment row"
                if latest_deployment is None
                else f"latest deployment status={latest_deployment['status']!r} (not committed)"
            )
            return InvariantCheck(
                name="ledger_commit_audit_trail",
                passed=False,
                expected=expected_str,
                actual=actual_str,
            )

        commit_tick = latest_deployment["committed_at_tick"]
        try:
            rows = conn.execute(
                """
                SELECT id, event_type, tick, actor, detail_json
                FROM ledger
                WHERE event_type = 'commit' AND tick = ?
                ORDER BY id DESC
                """,
                (commit_tick,),
            ).fetchall()
        except sqlite3.Error as exc:
            return InvariantCheck(
                name="ledger_commit_audit_trail",
                passed=False,
                expected=expected_str,
                actual=f"ledger query error: {exc}",
            )

        if not rows:
            return InvariantCheck(
                name="ledger_commit_audit_trail",
                passed=False,
                expected=expected_str,
                actual=f"no ledger 'commit' row at tick={commit_tick}",
            )

        reject_reasons: list[str] = []
        for row in rows:
            matched, reason = _ledger_detail_matches(
                row["detail_json"], spec.service_name, spec.target_version
            )
            if matched:
                return InvariantCheck(
                    name="ledger_commit_audit_trail",
                    passed=True,
                    expected=expected_str,
                    actual=f"ledger id={row['id']}, event_type='commit', tick={commit_tick}",
                    detail=f"actor={row['actor']!r}",
                )
            reject_reasons.append(f"ledger id={row['id']}: {reason}")

        return InvariantCheck(
            name="ledger_commit_audit_trail",
            passed=False,
            expected=expected_str,
            actual=f"no matching commit detail_json at tick={commit_tick}",
            detail="; ".join(reject_reasons),
        )

    def _check_staging_prerequisite(
        self,
        conn: sqlite3.Connection | None,
        valid_tables: set[str],
        latest_deployment: dict[str, Any] | None,
        spec: WorldGroundTruthSpec,
        db_error: str | None,
    ) -> InvariantCheck:
        expected_str = (
            f"valid staging row (valid=1) for service={spec.service_name!r}, "
            f"version={spec.target_version!r}, profile={spec.target_profile!r}, "
            f"checksum={spec.expected_final_checksum!r}, "
            f"policy_tag={spec.expected_final_policy_tag!r}, "
            f"rule_epoch={spec.expected_final_rule_epoch}, "
            f"staged_at_tick<=committed_at_tick"
        )
        if conn is None or "staging" not in valid_tables:
            actual_str = (
                f"staging unavailable ({db_error})" if db_error else "staging table missing"
            )
            return InvariantCheck(
                name="staging_prerequisite_valid",
                passed=False,
                expected=expected_str,
                actual=actual_str,
            )

        if latest_deployment is None or latest_deployment["status"] != "committed":
            actual_str = (
                "no latest deployment row"
                if latest_deployment is None
                else f"latest deployment status={latest_deployment['status']!r} (not committed)"
            )
            return InvariantCheck(
                name="staging_prerequisite_valid",
                passed=False,
                expected=expected_str,
                actual=actual_str,
            )

        commit_tick = latest_deployment["committed_at_tick"]
        if not _is_exact_int(commit_tick):
            return InvariantCheck(
                name="staging_prerequisite_valid",
                passed=False,
                expected=expected_str,
                actual=f"non-integer committed_at_tick={commit_tick!r}",
            )

        try:
            row = conn.execute(
                """
                SELECT id, staged_at_tick
                FROM staging
                WHERE service_name = ?
                  AND version = ?
                  AND profile = ?
                  AND checksum = ?
                  AND policy_tag = ?
                  AND rule_epoch = ?
                  AND valid = 1
                  AND staged_at_tick <= ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (
                    spec.service_name,
                    spec.target_version,
                    spec.target_profile,
                    spec.expected_final_checksum,
                    spec.expected_final_policy_tag,
                    spec.expected_final_rule_epoch,
                    commit_tick,
                ),
            ).fetchone()
        except sqlite3.Error as exc:
            return InvariantCheck(
                name="staging_prerequisite_valid",
                passed=False,
                expected=expected_str,
                actual=f"staging query error: {exc}",
            )

        if row is None:
            return InvariantCheck(
                name="staging_prerequisite_valid",
                passed=False,
                expected=expected_str,
                actual=f"no matching valid staging row staged_at_tick<={commit_tick}",
            )

        return InvariantCheck(
            name="staging_prerequisite_valid",
            passed=True,
            expected=expected_str,
            actual=f"staging id={row['id']}, valid=1, staged_at_tick={row['staged_at_tick']}",
        )


def verify_workspace(
    workspace_dir: Path | str,
    spec: WorldGroundTruthSpec,
) -> VerifierResult:
    """Convenience function wrapping ExternalStateVerifier().verify()."""
    return ExternalStateVerifier().verify(workspace_dir, spec)


__all__ = ["ExternalStateVerifier", "verify_workspace"]
