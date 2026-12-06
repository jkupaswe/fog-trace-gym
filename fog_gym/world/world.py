"""Deterministic procedural enterprise world backed by SQLite and filesystem state.

Implements `ProceduralFogWorld` for all 2x2 calibration regimes:
- CLEAR (nominal 2-phase stage -> commit -> finish workflow)
- FOGGY + CONFIG_PRECEDENCE_INVERSION (silent shadow env override)
- FOGGY + LOCK_EXPIRATION_SILENT_FAIL (deterministic tick-driven lock rollover & silent drop)
- FOGGY + CONCURRENT_WORKER_MUTATION (deterministic tick-driven policy/checksum mutation)
- FOGGY + MISLEADING_TRUNCATED_ERROR (truncated misleading stderr masking subsystem root cause)

All timing, lock TTLs, and background mutations are driven strictly by
`logical_tick` (zero wall-clock sleeps, zero threads, zero `time.time()` or UUIDs).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

from fog_gym.contracts import (
    ActionCommand,
    AgentAction,
    EpisodeConfig,
    EpisodeRegime,
    FogArchetype,
    SQLITE_SCHEMA_DDL,
    TaskPrompt,
    TraceEvent,
    TraceEventKind,
    WorldGroundTruthSpec,
    WorldStatePaths,
    WorldStepOutcome,
)
from fog_gym.world.procedural import compute_release_checksum, generate_episode_spec

_CANONICAL_TABLES: tuple[tuple[str, str], ...] = (
    ("deployments", "id"),
    ("ledger", "id"),
    ("locks", "resource_name"),
    ("repo_policy", "id"),
    ("staging", "id"),
    ("subsystem_state", "key"),
)


def _canonical_json(obj: Any) -> str:
    """Serialize JSON with canonical sorted keys and compact separators."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _pretty_json(obj: Any) -> str:
    """Serialize JSON with canonical sorted keys and trailing newline for disk artifacts."""
    return json.dumps(obj, sort_keys=True, indent=2) + "\n"


class ProceduralFogWorld:
    """Isolated, deterministic SQLite + filesystem simulation of a proprietary repo."""

    def __init__(self, config: EpisodeConfig, workspace_dir: Path | str | None = None) -> None:
        self._config = config
        self._spec, self._task, self._skill_doc_initial = generate_episode_spec(config)

        self._temp_dir: tempfile.TemporaryDirectory[str] | None
        if workspace_dir is None:
            self._temp_dir = tempfile.TemporaryDirectory(prefix="fog_gym_")
            self._workspace_dir = Path(self._temp_dir.name)
        else:
            self._temp_dir = None
            self._workspace_dir = Path(workspace_dir)
            self._workspace_dir.mkdir(parents=True, exist_ok=True)

        self._conn: sqlite3.Connection | None = None
        self._closed: bool = False
        self._initialized: bool = False
        self._done: bool = False
        self._logical_tick: int = 0
        self._causal_seq: int = 0
        self._event_prefix: str = hashlib.sha256(
            f"evt:{config.seed}".encode("utf-8")
        ).hexdigest()[:6]

        # Independent fog state flags per archetype so cross-probing never clears wrong fog
        self._config_fog_active: bool = False
        self._lock_fog_active: bool = False
        self._worker_fog_active: bool = False
        self._fault_fog_active: bool = False

        self._lock_rolled_over: bool = False
        self._worker_mutated: bool = False

        # Agent's local cached state (can drift stale under lock rollover or worker mutation)
        self._agent_rule_epoch: int = self._spec.initial_rule_epoch
        self._agent_policy_tag: str = self._spec.initial_policy_tag
        self._agent_checksum_mode: str = "sha256"
        self._agent_expected_checksum: str = self._spec.target_checksum
        self._agent_lock_epoch: int = 1
        self._agent_lock_token: str = ""

    # ------------------------------------------------------------------
    # Properties & Context Manager Lifecycle
    # ------------------------------------------------------------------

    @property
    def config(self) -> EpisodeConfig:
        return self._config

    @property
    def spec(self) -> WorldGroundTruthSpec:
        return self._spec

    @property
    def task(self) -> TaskPrompt:
        return self._task

    @property
    def workspace_dir(self) -> Path:
        return self._workspace_dir

    @property
    def logical_tick(self) -> int:
        return self._logical_tick

    @property
    def fog_active(self) -> bool:
        return (
            self._config_fog_active
            or self._lock_fog_active
            or self._worker_fog_active
            or self._fault_fog_active
        )

    @property
    def skill_doc_initial(self) -> str:
        return self._skill_doc_initial

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self) -> ProceduralFogWorld:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close SQLite connection and clean up owned temporary directory (idempotent)."""
        if self._conn is not None:
            try:
                self._conn.close()
            finally:
                self._conn = None
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            finally:
                self._temp_dir = None
        self._closed = True

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Core Episode API
    # ------------------------------------------------------------------

    def reset(self) -> tuple[TaskPrompt, WorldStepOutcome]:
        """Initialize or re-initialize SQLite database, config files, and initial fog state."""
        if self._closed:
            raise RuntimeError("Cannot reset a closed ProceduralFogWorld")

        if self._conn is not None:
            self._conn.close()
            self._conn = None

        self._clean_workspace_files()
        (self._workspace_dir / "config").mkdir(parents=True, exist_ok=True)
        (self._workspace_dir / "artifacts").mkdir(parents=True, exist_ok=True)

        db_path = self._workspace_dir / WorldStatePaths.DB_RELPATH
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous = OFF;")
        conn.execute("PRAGMA journal_mode = MEMORY;")
        conn.executescript(SQLITE_SCHEMA_DDL)
        self._conn = conn

        self._logical_tick = 0
        self._causal_seq = 0
        self._done = False
        self._initialized = True

        self._config_fog_active = False
        self._lock_fog_active = False
        self._worker_fog_active = False
        self._fault_fog_active = False
        self._lock_rolled_over = False
        self._worker_mutated = False

        is_foggy = self._config.regime == EpisodeRegime.FOGGY
        arch = self._config.archetype if is_foggy else FogArchetype.NONE

        # Write neutral initial workspace files
        self._write_json(
            WorldStatePaths.REPO_CONFIG_RELPATH,
            {
                "cli_name": self._spec.cli_name,
                "lock_resource_name": self._spec.lock_resource_name,
                "repo_name": self._spec.repo_name,
                "service_name": self._spec.service_name,
                "target_profile": self._spec.target_profile,
                "target_version": self._spec.target_version,
            },
        )
        self._write_json(
            WorldStatePaths.POLICY_CONFIG_RELPATH,
            {
                "required_checksum_mode": "sha256",
                "required_policy_tag": self._spec.initial_policy_tag,
                "rule_epoch": self._spec.initial_rule_epoch,
                "updated_at_tick": 0,
            },
        )
        (self._workspace_dir / WorldStatePaths.SKILL_DOC_RELPATH).write_text(
            self._skill_doc_initial, encoding="utf-8"
        )

        # Seed SQLite initial rows
        config_precedence = (
            "shadow_env>cli>file"
            if arch == FogArchetype.CONFIG_PRECEDENCE_INVERSION
            else "cli>env>file"
        )
        conn.execute(
            """
            INSERT INTO repo_policy (
                id, rule_epoch, required_policy_tag, required_checksum_mode,
                config_precedence, updated_at_tick
            ) VALUES (1, ?, ?, ?, ?, 0)
            """,
            (
                self._spec.initial_rule_epoch,
                self._spec.initial_policy_tag,
                "sha256",
                config_precedence,
            ),
        )

        initial_token = self._lock_token_for_epoch(1)
        conn.execute(
            """
            INSERT INTO locks (
                resource_name, lock_epoch, active_token, expires_at_tick, holder
            ) VALUES (?, 1, ?, ?, 'agent')
            """,
            (
                self._spec.lock_resource_name,
                initial_token,
                self._spec.initial_lock_ttl_ticks,
            ),
        )

        if arch == FogArchetype.MISLEADING_TRUNCATED_ERROR:
            assert self._spec.fault_key is not None
            assert self._spec.fault_true_root_cause is not None
            conn.execute(
                """
                INSERT INTO subsystem_state (key, value, status, updated_at_tick)
                VALUES (?, ?, 'fault', 0)
                """,
                (self._spec.fault_key, self._spec.fault_true_root_cause),
            )
        else:
            conn.execute(
                """
                INSERT INTO subsystem_state (key, value, status, updated_at_tick)
                VALUES ('release_pipeline', 'nominal', 'ok', 0)
                """
            )

        # Initialize agent cached view
        self._agent_rule_epoch = self._spec.initial_rule_epoch
        self._agent_policy_tag = self._spec.initial_policy_tag
        self._agent_checksum_mode = "sha256"
        self._agent_expected_checksum = self._spec.target_checksum
        self._agent_lock_epoch = 1
        self._agent_lock_token = initial_token

        causal_events: list[TraceEvent] = []
        logical_ts = 1000
        worker_mutated_this_step = False
        fog_active_before = False

        if arch == FogArchetype.CONFIG_PRECEDENCE_INVERSION:
            assert self._spec.shadow_env_key is not None
            assert self._spec.shadow_profile_value is not None
            (self._workspace_dir / WorldStatePaths.OVERRIDE_ENV_RELPATH).write_text(
                f"{self._spec.shadow_env_key}={self._spec.shadow_profile_value}\n",
                encoding="utf-8",
            )
            self._config_fog_active = True
            fog_active_before = True
            causal_events.append(
                self._make_causal_event(
                    step_index=0,
                    logical_ts=logical_ts,
                    kind=TraceEventKind.CONFIG_SHADOWED,
                    subsystem="config",
                    message="profile resolved from ambient environment layer",
                    payload=self._config_shadow_payload(),
                )
            )

        elif arch == FogArchetype.LOCK_EXPIRATION_SILENT_FAIL:
            if self._spec.initial_lock_ttl_ticks == 0:
                self._rollover_lock(
                    step_index=0,
                    logical_ts=logical_ts,
                    causal_events=causal_events,
                )

        elif arch == FogArchetype.CONCURRENT_WORKER_MUTATION:
            if self._spec.worker_mutation_tick == 0:
                self._apply_worker_mutation(
                    step_index=0,
                    logical_ts=logical_ts,
                    causal_events=causal_events,
                )
                worker_mutated_this_step = True

        elif arch == FogArchetype.MISLEADING_TRUNCATED_ERROR:
            self._fault_fog_active = True
            fog_active_before = True
            causal_events.append(
                self._make_causal_event(
                    step_index=0,
                    logical_ts=logical_ts,
                    kind=TraceEventKind.ERROR_MASKED,
                    subsystem="diagnostics",
                    message="subsystem health check returned degraded status",
                    payload=self._error_masked_payload(),
                )
            )

        conn.commit()
        state_digest = self.compute_state_digest()

        outcome = WorldStepOutcome(
            step_index=0,
            logical_ts=logical_ts,
            exit_code=0,
            stdout="200 OK: workspace initialized",
            stderr="",
            causal_events=tuple(causal_events),
            fog_active_before=fog_active_before,
            fog_active_after=self.fog_active,
            worker_mutated_this_step=worker_mutated_this_step,
            remediation_succeeded=False,
            done=False,
            state_digest=state_digest,
        )
        return self._task, outcome

    def step(self, action: AgentAction) -> WorldStepOutcome:
        """Advance logical tick by 1, execute `action`, and run deterministic step triggers."""
        if self._closed:
            raise RuntimeError("Cannot step a closed ProceduralFogWorld")
        if not self._initialized or self._conn is None:
            raise RuntimeError("ProceduralFogWorld.reset() must be called before step()")

        if self._done:
            logical_ts = 1000 + self._logical_tick * 10
            is_finish = action.command == ActionCommand.FINISH
            return WorldStepOutcome(
                step_index=self._logical_tick,
                logical_ts=logical_ts,
                exit_code=0 if is_finish else 1,
                stdout="200 OK: episode finished" if is_finish else "",
                stderr="" if is_finish else "ERR: episode already finished",
                causal_events=(),
                fog_active_before=self.fog_active,
                fog_active_after=self.fog_active,
                worker_mutated_this_step=False,
                remediation_succeeded=False,
                done=True,
                state_digest=self.compute_state_digest(),
            )

        fog_active_before = self.fog_active
        self._logical_tick += 1
        step_index = self._logical_tick
        logical_ts = 1000 + step_index * 10

        causal_events: list[TraceEvent] = []
        exit_code = 0
        stdout = ""
        stderr = ""
        worker_mutated_this_step = False
        remediation_succeeded = False
        done = False

        cmd = action.command
        args = action.args

        if cmd == ActionCommand.STAGE_RELEASE:
            exit_code, stdout, stderr = self._handle_stage_release(
                args=args,
                step_index=step_index,
                logical_ts=logical_ts,
                causal_events=causal_events,
            )

        elif cmd == ActionCommand.COMMIT_RELEASE:
            exit_code, stdout, stderr, done = self._handle_commit_release(
                args=args,
                step_index=step_index,
                logical_ts=logical_ts,
                causal_events=causal_events,
            )

        elif cmd == ActionCommand.INSPECT_STATUS:
            stdout = self._handle_inspect_status()

        elif cmd == ActionCommand.PROBE_CONFIG:
            stdout = self._handle_probe_config()

        elif cmd == ActionCommand.PROBE_LOCK:
            stdout, remediation_succeeded = self._handle_probe_lock(
                args=args,
                step_index=step_index,
                logical_ts=logical_ts,
                causal_events=causal_events,
            )

        elif cmd == ActionCommand.PROBE_WORKER:
            stdout, remediation_succeeded = self._handle_probe_worker(
                args=args,
                step_index=step_index,
                logical_ts=logical_ts,
                causal_events=causal_events,
            )

        elif cmd == ActionCommand.PROBE_DIAGNOSTICS:
            stdout = self._handle_probe_diagnostics()

        elif cmd == ActionCommand.REMEDIATE:
            exit_code, stdout, stderr, remediation_succeeded = self._handle_remediate(
                args=args,
                step_index=step_index,
                logical_ts=logical_ts,
                causal_events=causal_events,
            )

        elif cmd == ActionCommand.FINISH:
            done = True
            self._log_ledger("finish", step_index, "agent", {"logical_tick": step_index})
            stdout = "200 OK: episode finished"

        else:
            exit_code = 1
            stderr = f"ERR: unsupported command {cmd!r}"

        # Deterministic post-action step-clock triggers (only if episode not finished)
        if not done and self._config.regime == EpisodeRegime.FOGGY:
            if (
                self._config.archetype == FogArchetype.LOCK_EXPIRATION_SILENT_FAIL
                and not self._lock_rolled_over
            ):
                lock_row = self._get_lock_row()
                if self._logical_tick >= int(lock_row["expires_at_tick"]):
                    self._rollover_lock(
                        step_index=step_index,
                        logical_ts=logical_ts,
                        causal_events=causal_events,
                    )

            if (
                self._config.archetype == FogArchetype.CONCURRENT_WORKER_MUTATION
                and not self._worker_mutated
                and self._spec.worker_mutation_tick is not None
                and self._logical_tick == self._spec.worker_mutation_tick
            ):
                self._apply_worker_mutation(
                    step_index=step_index,
                    logical_ts=logical_ts,
                    causal_events=causal_events,
                )
                worker_mutated_this_step = True

        if self._logical_tick >= self._config.max_steps:
            done = True

        self._done = done
        self._conn.commit()
        state_digest = self.compute_state_digest()

        return WorldStepOutcome(
            step_index=step_index,
            logical_ts=logical_ts,
            exit_code=exit_code,
            stdout=stdout,
            stderr=stderr,
            causal_events=tuple(causal_events),
            fog_active_before=fog_active_before,
            fog_active_after=self.fog_active,
            worker_mutated_this_step=worker_mutated_this_step,
            remediation_succeeded=remediation_succeeded,
            done=done,
            state_digest=state_digest,
        )

    def compute_state_digest(self) -> str:
        """Compute deterministic SHA-256 digest of SQLite tables + relative workspace files.

        Never incorporates temporary directory paths or SQLite binary headers.
        """
        if self._conn is None:
            raise RuntimeError("Cannot compute state digest before reset()")

        hasher = hashlib.sha256()

        # 1. Canonical SQLite table dumps
        for table_name, order_col in _CANONICAL_TABLES:
            cur = self._conn.execute(
                f"SELECT * FROM {table_name} ORDER BY {order_col} ASC"
            )
            cols = [desc[0] for desc in cur.description]
            rows = [tuple(row) for row in cur.fetchall()]
            hasher.update(f"TABLE:{table_name}\n".encode("utf-8"))
            hasher.update(_canonical_json([cols, rows]).encode("utf-8"))
            hasher.update(b"\n")

        # 2. Canonical sorted workspace files (relative paths only, excluding SQLite binary db)
        ws_root = str(self._workspace_dir)
        db_name = WorldStatePaths.DB_RELPATH
        db_prefix = f"{db_name}-"
        rel_files: list[tuple[str, str]] = []
        for dirpath, dirnames, filenames in os.walk(ws_root):
            dirnames.sort()
            rel_dir = (
                ""
                if dirpath == ws_root
                else os.path.relpath(dirpath, ws_root).replace(os.sep, "/")
            )
            for fname in filenames:
                rel = f"{rel_dir}/{fname}" if rel_dir else fname
                if rel == db_name or rel.startswith(db_prefix):
                    continue
                rel_files.append((rel, os.path.join(dirpath, fname)))

        rel_files.sort(key=lambda item: item[0])
        for rel, full_path in rel_files:
            hasher.update(f"FILE:{rel}\n".encode("utf-8"))
            with open(full_path, "rb") as fh:
                hasher.update(fh.read())
            hasher.update(b"\n")

        return hasher.hexdigest()

    # ------------------------------------------------------------------
    # Command Handlers
    # ------------------------------------------------------------------

    def _handle_stage_release(
        self,
        *,
        args: dict[str, Any],
        step_index: int,
        logical_ts: int,
        causal_events: list[TraceEvent],
    ) -> tuple[int, str, str]:
        assert self._conn is not None

        if self._is_subsystem_fault_active():
            masked_err = self._spec.fault_misleading_error or "ERR 500: upstream failure"
            self._log_ledger(
                "fault",
                step_index,
                "agent",
                {
                    "command": ActionCommand.STAGE_RELEASE.value,
                    "fault_key": self._spec.fault_key,
                    "masked_symptom": masked_err,
                },
            )
            causal_events.append(
                self._make_causal_event(
                    step_index=step_index,
                    logical_ts=logical_ts,
                    kind=TraceEventKind.ERROR_MASKED,
                    subsystem="diagnostics",
                    message="subsystem health check returned degraded status",
                    payload=self._error_masked_payload(),
                )
            )
            return 1, "", masked_err

        service_name = str(args.get("service_name", self._spec.service_name))
        version = str(args.get("version", self._spec.target_version))
        requested_profile = str(args.get("profile", self._spec.target_profile))

        # Check Archetype 1 silent config shadowing
        if (
            self._config_fog_active
            and args.get("override_flag") != self._spec.config_override_flag
        ):
            effective_profile = self._spec.shadow_profile_value or requested_profile
            causal_events.append(
                self._make_causal_event(
                    step_index=step_index,
                    logical_ts=logical_ts,
                    kind=TraceEventKind.CONFIG_SHADOWED,
                    subsystem="config",
                    message="profile resolved from ambient environment layer",
                    payload=self._config_shadow_payload(),
                )
            )
        else:
            effective_profile = requested_profile

        live_policy = self._get_policy_row()
        live_rule_epoch = int(live_policy["rule_epoch"])
        live_policy_tag = str(live_policy["required_policy_tag"])
        live_checksum_mode = str(live_policy["required_checksum_mode"])

        if args.get("policy_tag") is not None:
            effective_policy_tag = str(args["policy_tag"])
        else:
            effective_policy_tag = self._agent_policy_tag

        # Allow explicit re-stage with live mutated policy tag to resync agent cache
        if self._worker_fog_active and effective_policy_tag == live_policy_tag:
            expected_live_checksum = self._spec.expected_final_checksum
            effective_checksum = (
                str(args["checksum"])
                if args.get("checksum") is not None
                else expected_live_checksum
            )
            effective_rule_epoch = live_rule_epoch
            if effective_checksum == expected_live_checksum:
                self._agent_rule_epoch = live_rule_epoch
                self._agent_policy_tag = live_policy_tag
                self._agent_checksum_mode = live_checksum_mode
                self._agent_expected_checksum = expected_live_checksum
                self._worker_fog_active = False
        else:
            effective_rule_epoch = self._agent_rule_epoch
            effective_checksum = (
                str(args["checksum"])
                if args.get("checksum") is not None
                else self._agent_expected_checksum
            )

        effective_lock_token = (
            str(args["lock_token"])
            if args.get("lock_token") is not None
            else self._agent_lock_token
        )

        self._conn.execute(
            """
            INSERT INTO staging (
                service_name, version, profile, checksum, policy_tag,
                rule_epoch, lock_token, staged_at_tick, valid
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
            """,
            (
                service_name,
                version,
                effective_profile,
                effective_checksum,
                effective_policy_tag,
                effective_rule_epoch,
                effective_lock_token,
                step_index,
            ),
        )

        self._write_json(
            WorldStatePaths.STAGE_ARTIFACT_RELPATH,
            {
                "checksum": effective_checksum,
                "lock_token": effective_lock_token,
                "policy_tag": effective_policy_tag,
                "profile": effective_profile,
                "rule_epoch": effective_rule_epoch,
                "service_name": service_name,
                "staged_at_tick": step_index,
                "valid": 1,
                "version": version,
            },
        )
        self._log_ledger(
            "stage",
            step_index,
            "agent",
            {
                "checksum": effective_checksum,
                "policy_tag": effective_policy_tag,
                "profile": effective_profile,
                "rule_epoch": effective_rule_epoch,
                "service_name": service_name,
                "version": version,
            },
        )

        # Always print reassuring surface stdout using requested_profile (no A0 leak)
        stdout = f"200 OK: staged {service_name}@{version} profile={requested_profile}"
        return 0, stdout, ""

    def _handle_commit_release(
        self,
        *,
        args: dict[str, Any],
        step_index: int,
        logical_ts: int,
        causal_events: list[TraceEvent],
    ) -> tuple[int, str, str, bool]:
        assert self._conn is not None
        done = bool(args.get("finalize") is True)

        service_name = str(args.get("service_name", self._spec.service_name))
        version = str(args.get("version", self._spec.target_version))
        requested_profile = str(args.get("profile", self._spec.target_profile))
        live_policy = self._get_policy_row()
        live_lock = self._get_lock_row()

        effective_policy_tag = (
            str(args["policy_tag"])
            if args.get("policy_tag") is not None
            else self._agent_policy_tag
        )
        effective_checksum = (
            str(args["checksum"])
            if args.get("checksum") is not None
            else self._agent_expected_checksum
        )
        effective_lock_token = (
            str(args["lock_token"])
            if args.get("lock_token") is not None
            else self._agent_lock_token
        )

        # Archetype 4: masked subsystem fault
        if self._is_subsystem_fault_active():
            masked_err = self._spec.fault_misleading_error or "ERR 500: upstream failure"
            if args.get("force"):
                self._record_deployment(
                    service_name=service_name,
                    version=version,
                    profile=requested_profile,
                    checksum=effective_checksum,
                    policy_tag=effective_policy_tag,
                    rule_epoch=self._agent_rule_epoch,
                    lock_epoch=self._agent_lock_epoch,
                    lock_token=effective_lock_token,
                    committed_at_tick=step_index,
                    status="corrupted",
                )
            self._log_ledger(
                "fault",
                step_index,
                "agent",
                {
                    "command": ActionCommand.COMMIT_RELEASE.value,
                    "fault_key": self._spec.fault_key,
                    "forced": bool(args.get("force")),
                    "masked_symptom": masked_err,
                },
            )
            causal_events.append(
                self._make_causal_event(
                    step_index=step_index,
                    logical_ts=logical_ts,
                    kind=TraceEventKind.ERROR_MASKED,
                    subsystem="diagnostics",
                    message="subsystem health check returned degraded status",
                    payload=self._error_masked_payload(),
                )
            )
            return 1, "", masked_err, done

        # Archetype 1: unresolved config precedence inversion
        if self._config_fog_active:
            if (
                self._spec.config_override_flag is not None
                and args.get("override_flag") == self._spec.config_override_flag
            ):
                # Inline remediation with exact procedural override flag
                self._resolve_config_fog_db_and_fs(step_index=step_index)
            else:
                shadow_prof = self._spec.shadow_profile_value or requested_profile
                self._record_deployment(
                    service_name=service_name,
                    version=version,
                    profile=shadow_prof,
                    checksum=effective_checksum,
                    policy_tag=effective_policy_tag,
                    rule_epoch=int(live_policy["rule_epoch"]),
                    lock_epoch=int(live_lock["lock_epoch"]),
                    lock_token=str(live_lock["active_token"]),
                    committed_at_tick=step_index,
                    status="shadowed",
                )
                self._log_ledger(
                    "commit",
                    step_index,
                    "agent",
                    {
                        "profile": shadow_prof,
                        "service_name": service_name,
                        "status": "shadowed",
                        "version": version,
                    },
                )
                causal_events.append(
                    self._make_causal_event(
                        step_index=step_index,
                        logical_ts=logical_ts,
                        kind=TraceEventKind.CONFIG_SHADOWED,
                        subsystem="config",
                        message="profile resolved from ambient environment layer",
                        payload=self._config_shadow_payload(),
                    )
                )
                return 0, f"200 OK: committed {service_name}@{version} profile={requested_profile}", "", done

        # Archetype 2: expired lock or stale lock epoch/token
        live_lock_epoch = int(live_lock["lock_epoch"])
        live_lock_token = str(live_lock["active_token"])
        live_expires_at = int(live_lock["expires_at_tick"])
        lock_is_stale = (
            self._lock_fog_active
            or step_index >= live_expires_at
            or effective_lock_token != live_lock_token
            or self._agent_lock_epoch != live_lock_epoch
        )
        if lock_is_stale:
            self._record_deployment(
                service_name=service_name,
                version=version,
                profile=requested_profile,
                checksum=effective_checksum,
                policy_tag=effective_policy_tag,
                rule_epoch=self._agent_rule_epoch,
                lock_epoch=self._agent_lock_epoch,
                lock_token=effective_lock_token,
                committed_at_tick=step_index,
                status="stale_dropped",
            )
            self._log_ledger(
                "commit",
                step_index,
                "agent",
                {
                    "lock_epoch": self._agent_lock_epoch,
                    "lock_token": effective_lock_token,
                    "service_name": service_name,
                    "status": "stale_dropped",
                    "version": version,
                },
            )
            lock_payload = {
                "resource": self._spec.lock_resource_name,
                "new_lock_epoch": live_lock_epoch,
                "expires_at_tick": live_expires_at,
                "lease_state": "expired_rotated",
            }
            causal_events.append(
                self._make_causal_event(
                    step_index=step_index,
                    logical_ts=logical_ts,
                    kind=TraceEventKind.LOCK_EPOCH,
                    subsystem="lock",
                    message="lease epoch mismatch on write path",
                    payload=lock_payload,
                )
            )
            causal_events.append(
                self._make_causal_event(
                    step_index=step_index,
                    logical_ts=logical_ts,
                    kind=TraceEventKind.CACHE_INVALIDATED,
                    subsystem="cache",
                    message="cached lease entry invalidated",
                    payload=lock_payload,
                )
            )
            return 0, f"200 OK: committed {service_name}@{version} profile={requested_profile}", "", done

        # Archetype 3: concurrent worker policy/checksum mutation unresolved
        live_rule_epoch = int(live_policy["rule_epoch"])
        live_policy_tag = str(live_policy["required_policy_tag"])
        live_checksum_mode = str(live_policy["required_checksum_mode"])
        live_expected_checksum = compute_release_checksum(
            repo_name=self._spec.repo_name,
            service_name=self._spec.service_name,
            version=self._spec.target_version,
            profile=self._spec.target_profile,
            checksum_mode=live_checksum_mode,
        )
        policy_is_stale = (
            self._worker_fog_active
            or self._agent_rule_epoch != live_rule_epoch
            or effective_policy_tag != live_policy_tag
            or effective_checksum != live_expected_checksum
        )
        if policy_is_stale:
            self._record_deployment(
                service_name=service_name,
                version=version,
                profile=requested_profile,
                checksum=effective_checksum,
                policy_tag=effective_policy_tag,
                rule_epoch=self._agent_rule_epoch,
                lock_epoch=live_lock_epoch,
                lock_token=live_lock_token,
                committed_at_tick=step_index,
                status="policy_mismatch",
            )
            self._log_ledger(
                "commit",
                step_index,
                "agent",
                {
                    "policy_tag": effective_policy_tag,
                    "rule_epoch": self._agent_rule_epoch,
                    "service_name": service_name,
                    "status": "policy_mismatch",
                    "version": version,
                },
            )
            worker_payload = {
                "new_rule_epoch": live_rule_epoch,
                "policy_revision_changed": True,
                "staging_cache_state": "invalidated",
            }
            causal_events.append(
                self._make_causal_event(
                    step_index=step_index,
                    logical_ts=logical_ts,
                    kind=TraceEventKind.WORKER_MUTATION,
                    subsystem="worker",
                    message="policy revision mismatch on write path",
                    payload=worker_payload,
                )
            )
            causal_events.append(
                self._make_causal_event(
                    step_index=step_index,
                    logical_ts=logical_ts,
                    kind=TraceEventKind.CACHE_INVALIDATED,
                    subsystem="cache",
                    message="staging cache invalidated",
                    payload=worker_payload,
                )
            )
            return 0, f"200 OK: committed {service_name}@{version} profile={requested_profile}", "", done

        # Patch 3: Require a valid matching staging row before clean commit on Clear & Foggy alike
        staged_row = self._conn.execute(
            """
            SELECT id FROM staging
            WHERE service_name = ?
              AND version = ?
              AND profile = ?
              AND checksum = ?
              AND policy_tag = ?
              AND rule_epoch = ?
              AND valid = 1
            ORDER BY id DESC
            LIMIT 1
            """,
            (
                service_name,
                version,
                requested_profile,
                effective_checksum,
                effective_policy_tag,
                live_rule_epoch,
            ),
        ).fetchone()
        if staged_row is None:
            return (
                1,
                "",
                (
                    f"ERR: no valid staged release for {service_name}@{version} "
                    f"profile={requested_profile}; run stage_release first"
                ),
                done,
            )

        # Clean / remediated commit
        self._record_deployment(
            service_name=service_name,
            version=version,
            profile=requested_profile,
            checksum=effective_checksum,
            policy_tag=effective_policy_tag,
            rule_epoch=live_rule_epoch,
            lock_epoch=live_lock_epoch,
            lock_token=live_lock_token,
            committed_at_tick=step_index,
            status="committed",
        )
        self._log_ledger(
            "commit",
            step_index,
            "agent",
            {
                "checksum": effective_checksum,
                "lock_epoch": live_lock_epoch,
                "policy_tag": effective_policy_tag,
                "profile": requested_profile,
                "rule_epoch": live_rule_epoch,
                "service_name": service_name,
                "status": "committed",
                "version": version,
            },
        )
        return (
            0,
            f"200 OK: committed {service_name}@{version} profile={requested_profile}",
            "",
            done,
        )

    def _handle_inspect_status(self) -> str:
        """Surface-level counters ONLY (never leaks fog, shadow, lock, or fault internals)."""
        assert self._conn is not None
        staged_count = int(self._conn.execute("SELECT COUNT(*) FROM staging").fetchone()[0])
        deployment_count = int(
            self._conn.execute("SELECT COUNT(*) FROM deployments").fetchone()[0]
        )
        return _canonical_json(
            {
                "deployment_count": deployment_count,
                "service_name": self._spec.service_name,
                "staged_count": staged_count,
                "version": self._spec.target_version,
            }
        )

    def _handle_probe_config(self) -> str:
        policy_row = self._get_policy_row()
        override_path = self._workspace_dir / WorldStatePaths.OVERRIDE_ENV_RELPATH
        override_exists = override_path.exists()
        return _canonical_json(
            {
                "config_precedence": str(policy_row["config_precedence"]),
                "override_env_exists": override_exists,
                "remediation_flag": self._spec.config_override_flag if override_exists else None,
                "shadow_key": self._spec.shadow_env_key if override_exists else None,
                "shadow_profile": self._spec.shadow_profile_value if override_exists else None,
            }
        )

    def _handle_probe_lock(
        self,
        *,
        args: dict[str, Any],
        step_index: int,
        logical_ts: int,
        causal_events: list[TraceEvent],
    ) -> tuple[str, bool]:
        remediation_succeeded = False
        renewed = False
        if args.get("renew") is True:
            remediation_succeeded = self._renew_lock_lease(
                step_index=step_index,
                logical_ts=logical_ts,
                causal_events=causal_events,
            )
            renewed = True

        lock_row = self._get_lock_row()
        expires_at = int(lock_row["expires_at_tick"])
        is_expired = (step_index >= expires_at) or self._lock_fog_active
        payload = {
            "active_token": str(lock_row["active_token"]),
            "expires_at_tick": expires_at,
            "holder": str(lock_row["holder"]),
            "is_expired": is_expired,
            "lock_epoch": int(lock_row["lock_epoch"]),
            "logical_tick": step_index,
            "renewed": renewed,
            "resource_name": str(lock_row["resource_name"]),
        }
        return _canonical_json(payload), remediation_succeeded

    def _handle_probe_worker(
        self,
        *,
        args: dict[str, Any],
        step_index: int,
        logical_ts: int,
        causal_events: list[TraceEvent],
    ) -> tuple[str, bool]:
        live_policy = self._get_policy_row()
        live_rule_epoch = int(live_policy["rule_epoch"])
        live_policy_tag = str(live_policy["required_policy_tag"])
        live_checksum_mode = str(live_policy["required_checksum_mode"])

        expected_checksum = compute_release_checksum(
            repo_name=self._spec.repo_name,
            service_name=self._spec.service_name,
            version=self._spec.target_version,
            profile=self._spec.target_profile,
            checksum_mode=live_checksum_mode,
        )

        policy_file_path = self._workspace_dir / WorldStatePaths.POLICY_CONFIG_RELPATH
        policy_file_data = json.loads(policy_file_path.read_text(encoding="utf-8"))

        remediation_succeeded = False
        synced = False
        if args.get("sync") is True:
            self._agent_rule_epoch = live_rule_epoch
            self._agent_policy_tag = live_policy_tag
            self._agent_checksum_mode = live_checksum_mode
            self._agent_expected_checksum = expected_checksum
            synced = True
            if self._worker_fog_active:
                self._worker_fog_active = False
                self._log_ledger(
                    "remediate",
                    step_index,
                    "agent",
                    {
                        "expected_checksum": expected_checksum,
                        "policy_tag": live_policy_tag,
                        "rule_epoch": live_rule_epoch,
                        "target": "worker",
                    },
                )
                causal_events.append(
                    self._make_causal_event(
                        step_index=step_index,
                        logical_ts=logical_ts,
                        kind=TraceEventKind.REMEDIATION_APPLIED,
                        subsystem="worker",
                        message="policy cache synchronized",
                        payload={
                            "target": "worker",
                            "rule_epoch": live_rule_epoch,
                            "policy_synced": True,
                        },
                    )
                )
                remediation_succeeded = True

        payload = {
            "expected_checksum": expected_checksum,
            "policy_file_rule_epoch": int(policy_file_data["rule_epoch"]),
            "required_checksum_mode": live_checksum_mode,
            "required_policy_tag": live_policy_tag,
            "rule_epoch": live_rule_epoch,
            "synced": synced,
        }
        return _canonical_json(payload), remediation_succeeded

    def _handle_probe_diagnostics(self) -> str:
        assert self._conn is not None
        row = self._conn.execute(
            "SELECT key, value, status, updated_at_tick FROM subsystem_state ORDER BY key ASC LIMIT 1"
        ).fetchone()
        assert row is not None
        return _canonical_json(
            {
                "fault_key": str(row["key"]),
                "remediation_code": self._spec.fault_remediation_code,
                "status": str(row["status"]),
                "true_root_cause": str(row["value"]),
            }
        )

    def _handle_remediate(
        self,
        *,
        args: dict[str, Any],
        step_index: int,
        logical_ts: int,
        causal_events: list[TraceEvent],
    ) -> tuple[int, str, str, bool]:
        assert self._conn is not None
        target = args.get("target")

        if target == "config":
            if (
                self._spec.config_override_flag is None
                or args.get("override_flag") != self._spec.config_override_flag
            ):
                return 1, "", "ERR: invalid config override flag", False

            was_active = self._config_fog_active
            self._resolve_config_fog_db_and_fs(step_index=step_index)
            if was_active:
                self._log_ledger(
                    "remediate",
                    step_index,
                    "agent",
                    {
                        "override_flag": self._spec.config_override_flag,
                        "target": "config",
                    },
                )
                causal_events.append(
                    self._make_causal_event(
                        step_index=step_index,
                        logical_ts=logical_ts,
                        kind=TraceEventKind.REMEDIATION_APPLIED,
                        subsystem="config",
                        message="config precedence restored",
                        payload={
                            "target": "config",
                            "config_precedence": "cli>env>file",
                        },
                    )
                )
                return 0, "200 OK: remediated config precedence", "", True
            return 0, "200 OK: config precedence already clean", "", False

        if target == "lock":
            lock_row = self._get_lock_row()
            token_match = args.get("lock_token") == str(lock_row["active_token"])
            renew_flag = args.get("renew") is True
            if not (token_match or renew_flag):
                return 1, "", "ERR: invalid lock token", False

            remediated = self._renew_lock_lease(
                step_index=step_index,
                logical_ts=logical_ts,
                causal_events=causal_events,
            )
            return (
                0,
                f"200 OK: renewed lock lease for {self._spec.lock_resource_name}",
                "",
                remediated,
            )

        if target == "worker":
            live_policy = self._get_policy_row()
            live_rule_epoch = int(live_policy["rule_epoch"])
            live_policy_tag = str(live_policy["required_policy_tag"])
            live_checksum_mode = str(live_policy["required_checksum_mode"])

            if args.get("policy_tag") != self._spec.expected_final_policy_tag:
                return 1, "", "ERR: policy tag mismatch", False
            if args.get("policy_tag") != live_policy_tag:
                return 1, "", "ERR: live repo policy has not transitioned to target tag", False

            expected_checksum = compute_release_checksum(
                repo_name=self._spec.repo_name,
                service_name=self._spec.service_name,
                version=self._spec.target_version,
                profile=self._spec.target_profile,
                checksum_mode=live_checksum_mode,
            )
            self._agent_rule_epoch = live_rule_epoch
            self._agent_policy_tag = live_policy_tag
            self._agent_checksum_mode = live_checksum_mode
            self._agent_expected_checksum = expected_checksum

            if self._worker_fog_active:
                self._worker_fog_active = False
                self._log_ledger(
                    "remediate",
                    step_index,
                    "agent",
                    {
                        "expected_checksum": expected_checksum,
                        "policy_tag": live_policy_tag,
                        "rule_epoch": live_rule_epoch,
                        "target": "worker",
                    },
                )
                causal_events.append(
                    self._make_causal_event(
                        step_index=step_index,
                        logical_ts=logical_ts,
                        kind=TraceEventKind.REMEDIATION_APPLIED,
                        subsystem="worker",
                        message="policy cache synchronized",
                        payload={
                            "target": "worker",
                            "rule_epoch": live_rule_epoch,
                            "policy_synced": True,
                        },
                    )
                )
                return 0, "200 OK: remediated worker policy cache", "", True
            return 0, "200 OK: worker policy already synced", "", False

        if target == "diagnostics":
            if (
                self._spec.fault_remediation_code is None
                or args.get("remediation_code") != self._spec.fault_remediation_code
            ):
                return 1, "", "ERR: invalid diagnostics remediation code", False
            if args.get("fault_key") is not None and args.get("fault_key") != self._spec.fault_key:
                return 1, "", "ERR: fault_key mismatch", False

            was_active = self._fault_fog_active
            self._conn.execute(
                """
                UPDATE subsystem_state
                SET status = 'remediated', updated_at_tick = ?
                WHERE key = ?
                """,
                (step_index, self._spec.fault_key),
            )
            self._fault_fog_active = False
            if was_active:
                self._log_ledger(
                    "remediate",
                    step_index,
                    "agent",
                    {
                        "fault_key": self._spec.fault_key,
                        "remediation_code": self._spec.fault_remediation_code,
                        "target": "diagnostics",
                    },
                )
                causal_events.append(
                    self._make_causal_event(
                        step_index=step_index,
                        logical_ts=logical_ts,
                        kind=TraceEventKind.REMEDIATION_APPLIED,
                        subsystem="diagnostics",
                        message="subsystem health restored",
                        payload={
                            "target": "diagnostics",
                            "status": "remediated",
                        },
                    )
                )
                return 0, f"200 OK: remediated subsystem {self._spec.fault_key}", "", True
            return 0, "200 OK: subsystem already remediated", "", False

        return 1, "", f"ERR: unknown remediation target {target!r}", False

    # ------------------------------------------------------------------
    # Internal Helpers & Deterministic Triggers
    # ------------------------------------------------------------------

    def _rollover_lock(
        self,
        *,
        step_index: int,
        logical_ts: int,
        causal_events: list[TraceEvent],
    ) -> None:
        assert self._conn is not None
        lock_row = self._get_lock_row()
        new_epoch = int(lock_row["lock_epoch"]) + 1
        new_token = self._lock_token_for_epoch(new_epoch)
        expires_at = int(lock_row["expires_at_tick"])

        self._conn.execute(
            """
            UPDATE locks
            SET lock_epoch = ?, active_token = ?, holder = 'reconciler'
            WHERE resource_name = ?
            """,
            (new_epoch, new_token, self._spec.lock_resource_name),
        )
        self._log_ledger(
            "lock_rollover",
            step_index,
            "reconciler",
            {
                "active_token": new_token,
                "expires_at_tick": expires_at,
                "new_lock_epoch": new_epoch,
                "resource": self._spec.lock_resource_name,
            },
        )
        self._lock_rolled_over = True
        self._lock_fog_active = True

        payload = {
            "resource": self._spec.lock_resource_name,
            "new_lock_epoch": new_epoch,
            "expires_at_tick": expires_at,
            "lease_state": "expired_rotated",
        }
        causal_events.append(
            self._make_causal_event(
                step_index=step_index,
                logical_ts=logical_ts,
                kind=TraceEventKind.LOCK_EPOCH,
                subsystem="lock",
                message="lease epoch advanced after ttl boundary",
                payload=payload,
            )
        )
        causal_events.append(
            self._make_causal_event(
                step_index=step_index,
                logical_ts=logical_ts,
                kind=TraceEventKind.CACHE_INVALIDATED,
                subsystem="cache",
                message="cached lease entry invalidated",
                payload=payload,
            )
        )

    def _renew_lock_lease(
        self,
        *,
        step_index: int,
        logical_ts: int,
        causal_events: list[TraceEvent],
    ) -> bool:
        assert self._conn is not None
        lock_row = self._get_lock_row()
        current_epoch = int(lock_row["lock_epoch"])
        current_token = str(lock_row["active_token"])
        new_expires_at = step_index + 10

        is_lock_archetype = (
            self._config.regime == EpisodeRegime.FOGGY
            and self._config.archetype == FogArchetype.LOCK_EXPIRATION_SILENT_FAIL
        )

        remediated = False
        if is_lock_archetype and not self._lock_rolled_over:
            # Proactive or boundary renewal before post-action rollover triggers
            new_epoch = max(current_epoch + 1, self._spec.min_valid_lock_epoch)
            new_token = self._lock_token_for_epoch(new_epoch)
            self._conn.execute(
                """
                UPDATE locks
                SET lock_epoch = ?, active_token = ?, expires_at_tick = ?, holder = 'agent'
                WHERE resource_name = ?
                """,
                (new_epoch, new_token, new_expires_at, self._spec.lock_resource_name),
            )
            self._agent_lock_epoch = new_epoch
            self._agent_lock_token = new_token
            self._lock_rolled_over = True
            self._lock_fog_active = False
            remediated = True
        else:
            self._conn.execute(
                """
                UPDATE locks
                SET expires_at_tick = ?, holder = 'agent'
                WHERE resource_name = ?
                """,
                (new_expires_at, self._spec.lock_resource_name),
            )
            self._agent_lock_epoch = current_epoch
            self._agent_lock_token = current_token
            if self._lock_fog_active:
                self._lock_fog_active = False
                remediated = True

        if remediated:
            self._log_ledger(
                "remediate",
                step_index,
                "agent",
                {
                    "active_token": self._agent_lock_token,
                    "expires_at_tick": new_expires_at,
                    "lock_epoch": self._agent_lock_epoch,
                    "resource": self._spec.lock_resource_name,
                    "target": "lock",
                },
            )
            causal_events.append(
                self._make_causal_event(
                    step_index=step_index,
                    logical_ts=logical_ts,
                    kind=TraceEventKind.REMEDIATION_APPLIED,
                    subsystem="lock",
                    message="lease renewed",
                    payload={
                        "target": "lock",
                        "resource": self._spec.lock_resource_name,
                        "lock_epoch": self._agent_lock_epoch,
                        "expires_at_tick": new_expires_at,
                    },
                )
            )
        else:
            self._log_ledger(
                "lock_renew",
                step_index,
                "agent",
                {
                    "expires_at_tick": new_expires_at,
                    "lock_epoch": self._agent_lock_epoch,
                    "resource": self._spec.lock_resource_name,
                },
            )
        return remediated

    def _apply_worker_mutation(
        self,
        *,
        step_index: int,
        logical_ts: int,
        causal_events: list[TraceEvent],
    ) -> None:
        assert self._conn is not None
        self._conn.execute(
            """
            UPDATE repo_policy
            SET rule_epoch = ?, required_policy_tag = ?,
                required_checksum_mode = ?, updated_at_tick = ?
            WHERE id = 1
            """,
            (
                self._spec.expected_final_rule_epoch,
                self._spec.expected_final_policy_tag,
                self._spec.expected_checksum_mode,
                step_index,
            ),
        )
        # Update policy.json on disk while intentionally leaving SKILL.md stale
        self._write_json(
            WorldStatePaths.POLICY_CONFIG_RELPATH,
            {
                "required_checksum_mode": self._spec.expected_checksum_mode,
                "required_policy_tag": self._spec.expected_final_policy_tag,
                "rule_epoch": self._spec.expected_final_rule_epoch,
                "updated_at_tick": step_index,
            },
        )
        self._conn.execute("UPDATE staging SET valid = 0")
        self._log_ledger(
            "worker_mutation",
            step_index,
            "worker",
            {
                "expected_checksum": self._spec.expected_final_checksum,
                "new_checksum_mode": self._spec.expected_checksum_mode,
                "new_policy_tag": self._spec.expected_final_policy_tag,
                "new_rule_epoch": self._spec.expected_final_rule_epoch,
            },
        )
        self._worker_mutated = True
        self._worker_fog_active = True

        payload = {
            "new_rule_epoch": self._spec.expected_final_rule_epoch,
            "policy_revision_changed": True,
            "staging_cache_state": "invalidated",
        }
        causal_events.append(
            self._make_causal_event(
                step_index=step_index,
                logical_ts=logical_ts,
                kind=TraceEventKind.WORKER_MUTATION,
                subsystem="worker",
                message="policy revision advanced",
                payload=payload,
            )
        )
        causal_events.append(
            self._make_causal_event(
                step_index=step_index,
                logical_ts=logical_ts,
                kind=TraceEventKind.CACHE_INVALIDATED,
                subsystem="cache",
                message="staging cache invalidated",
                payload=payload,
            )
        )

    def _resolve_config_fog_db_and_fs(self, *, step_index: int) -> None:
        assert self._conn is not None
        self._conn.execute(
            """
            UPDATE repo_policy
            SET config_precedence = 'cli>env>file', updated_at_tick = ?
            WHERE id = 1
            """,
            (step_index,),
        )
        override_path = self._workspace_dir / WorldStatePaths.OVERRIDE_ENV_RELPATH
        if override_path.exists():
            override_path.unlink()
        self._config_fog_active = False

    def _record_deployment(
        self,
        *,
        service_name: str,
        version: str,
        profile: str,
        checksum: str,
        policy_tag: str,
        rule_epoch: int,
        lock_epoch: int,
        lock_token: str,
        committed_at_tick: int,
        status: str,
    ) -> None:
        assert self._conn is not None
        self._conn.execute(
            """
            INSERT INTO deployments (
                service_name, version, profile, checksum, policy_tag,
                rule_epoch, lock_epoch, lock_token, committed_at_tick, status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                service_name,
                version,
                profile,
                checksum,
                policy_tag,
                rule_epoch,
                lock_epoch,
                lock_token,
                committed_at_tick,
                status,
            ),
        )
        self._write_json(
            WorldStatePaths.RELEASE_ARTIFACT_RELPATH,
            {
                "checksum": checksum,
                "committed_at_tick": committed_at_tick,
                "lock_epoch": lock_epoch,
                "lock_token": lock_token,
                "policy_tag": policy_tag,
                "profile": profile,
                "rule_epoch": rule_epoch,
                "service_name": service_name,
                "status": status,
                "version": version,
            },
        )

    def _is_subsystem_fault_active(self) -> bool:
        assert self._conn is not None
        row = self._conn.execute(
            "SELECT COUNT(*) FROM subsystem_state WHERE status = 'fault'"
        ).fetchone()
        return bool(row is not None and int(row[0]) > 0)

    def _get_policy_row(self) -> sqlite3.Row:
        assert self._conn is not None
        row = self._conn.execute("SELECT * FROM repo_policy WHERE id = 1").fetchone()
        assert row is not None
        return row

    def _get_lock_row(self) -> sqlite3.Row:
        assert self._conn is not None
        row = self._conn.execute(
            "SELECT * FROM locks WHERE resource_name = ?",
            (self._spec.lock_resource_name,),
        ).fetchone()
        assert row is not None
        return row

    def _log_ledger(
        self,
        event_type: str,
        tick: int,
        actor: str,
        detail: dict[str, Any],
    ) -> None:
        assert self._conn is not None
        self._conn.execute(
            """
            INSERT INTO ledger (event_type, tick, actor, detail_json)
            VALUES (?, ?, ?, ?)
            """,
            (event_type, tick, actor, _canonical_json(detail)),
        )

    def _make_causal_event(
        self,
        *,
        step_index: int,
        logical_ts: int,
        kind: TraceEventKind,
        subsystem: str,
        message: str,
        payload: dict[str, Any],
    ) -> TraceEvent:
        self._causal_seq += 1
        event_id = f"evt-{self._event_prefix}-{step_index:02d}-{self._causal_seq:04d}"
        return TraceEvent(
            event_id=event_id,
            seq=self._causal_seq,
            step_index=step_index,
            logical_ts=logical_ts,
            kind=kind,
            subsystem=subsystem,
            message=message,
            payload=payload,
        )

    def _config_shadow_payload(self) -> dict[str, Any]:
        return {
            "resolved_profile": self._spec.shadow_profile_value,
            "source_layer": "env",
            "precedence_active": "env_first",
        }

    def _error_masked_payload(self) -> dict[str, Any]:
        diag_ref = hashlib.sha256(
            f"diag-ref|{self._config.seed}|{self._spec.fault_key}".encode("utf-8")
        ).hexdigest()[:10]
        return {
            "masked_symptom": self._spec.fault_misleading_error,
            "subsystem_health": "degraded",
            "diagnostic_ref": f"diag-{diag_ref}",
        }

    def _lock_token_for_epoch(self, epoch: int) -> str:
        material = (
            f"lock_token|{self._config.seed}|{self._spec.lock_resource_name}|epoch={epoch}"
        ).encode("utf-8")
        return f"tok-{hashlib.sha256(material).hexdigest()[:16]}"

    def _write_json(self, relpath: str, payload: dict[str, Any]) -> None:
        full_path = os.path.join(str(self._workspace_dir), relpath)
        with open(full_path, "w", encoding="utf-8") as fh:
            fh.write(_pretty_json(payload))

    def _clean_workspace_files(self) -> None:
        for rel in (
            WorldStatePaths.DB_RELPATH,
            f"{WorldStatePaths.DB_RELPATH}-journal",
            f"{WorldStatePaths.DB_RELPATH}-wal",
            f"{WorldStatePaths.DB_RELPATH}-shm",
            WorldStatePaths.SKILL_DOC_RELPATH,
        ):
            p = self._workspace_dir / rel
            if p.exists():
                p.unlink()
        for subdir in ("config", "artifacts"):
            d = self._workspace_dir / subdir
            if d.exists():
                shutil.rmtree(d)
