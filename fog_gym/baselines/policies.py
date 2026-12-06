"""Scripted CPU calibration baseline policies for fog-trace-gym.

STRICT ANTI-CHEAT INVARIANT:
Every policy in this module decides actions exclusively from the agent-visible
`ObservationView` passed to `act(observation: ObservationView) -> AgentAction`.
Policies NEVER access `FogRepoEnv` internals, `WorldGroundTruthSpec`,
`EpisodeRegime`, `FogArchetype`, SQLite databases, or filesystem paths.

Baselines provided for 2x2 epistemic calibration headroom validation:
1. `OraclePolicy`: Integrates `KeyValueWorkingMemory` and `ThresholdSurpriseGate`
   over incremental structured trace streams (A4) or raw cumulative traces (A2).
   Stays in fast macro autopilot (100% TN) on Clear and contracts to targeted
   `MICRO_PROBE` remediation upon causal state-flip events on Foggy.
2. `NaiveTurnPriorPolicy`: Classic turn-(n-1) macro autopilot on A0 that ignores
   all micro-trace telemetry and never issues `MICRO_PROBE` actions.
3. `ParanoidProbePolicy`: Unconditionally contracts to `MICRO_PROBE` across both
   Clear and Foggy episodes to quantify dark-room paranoia false-positive cost.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import json
import re
from typing import Any

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    ObservationArm,
    ObservationView,
    TraceEvent,
    TraceEventKind,
)
from fog_gym.metrics.reward_and_gate import (
    KeyValueWorkingMemory,
    SurpriseGate,
    ThresholdSurpriseGate,
    WorkingMemory,
)

# Terse daemon log line format emitted by `views.format_daemon_log_line()`:
# ts=<int> seq=<int> step=<int> id=<str> sub=<str> <k1>=<json_val> <k2>=<json_val> ...
_DAEMON_LOG_PREFIX_RE = re.compile(
    r"^ts=(\d+)\s+seq=(\d+)\s+step=(\d+)\s+id=(\S+)\s+sub=(\S+)(?:\s+(.*))?$"
)
_KEY_ASSIGN_RE = re.compile(r"([A-Za-z0-9_]+)=")
_JSON_DECODER = json.JSONDecoder()


def _infer_kind_from_daemon_fields(subsystem: str, payload: dict[str, Any]) -> TraceEventKind:
    """Infer observable event taxonomy strictly from terse daemon subsystem & runtime fields."""
    # Remediation acknowledgements
    if "target" in payload and (
        payload.get("config_precedence") == "cli>env>file"
        or payload.get("status") == "remediated"
        or payload.get("policy_synced") is True
        or (subsystem == "lock" and "lock_epoch" in payload and "lease_state" not in payload)
    ):
        return TraceEventKind.REMEDIATION_APPLIED

    # Sparse causal runtime symptoms (zero remediation secrets or enum names present)
    if subsystem == "config" and (
        payload.get("precedence_active") == "env_first" or payload.get("source_layer") == "env"
    ):
        return TraceEventKind.CONFIG_SHADOWED
    if subsystem == "lock" and payload.get("lease_state") == "expired_rotated":
        return TraceEventKind.LOCK_EPOCH
    if subsystem == "worker" and payload.get("policy_revision_changed") is True:
        return TraceEventKind.WORKER_MUTATION
    if subsystem == "diagnostics" and payload.get("subsystem_health") == "degraded":
        return TraceEventKind.ERROR_MASKED
    if subsystem == "cache" and (
        payload.get("lease_state") == "expired_rotated"
        or payload.get("staging_cache_state") == "invalidated"
    ):
        return TraceEventKind.CACHE_INVALIDATED

    # Routine enterprise noise (including benign distractors on unrelated pools)
    if subsystem == "heartbeat":
        return TraceEventKind.HEARTBEAT
    if subsystem == "metrics":
        return TraceEventKind.METRIC_SAMPLE
    if subsystem == "runtime":
        return TraceEventKind.GC_TICK
    if subsystem == "tracing":
        return TraceEventKind.UUID_TRACE
    return TraceEventKind.HEALTH_PING


def _parse_kv_payload(rest: str) -> dict[str, Any]:
    """Parse canonical space-separated `key=<json_value>` pairs from a daemon log line."""
    payload: dict[str, Any] = {}
    pos = 0
    length = len(rest)
    while pos < length:
        while pos < length and rest[pos].isspace():
            pos += 1
        if pos >= length:
            break
        match = _KEY_ASSIGN_RE.match(rest, pos)
        if match is None:
            break
        key = match.group(1)
        val_start = match.end()
        try:
            val, val_end = _JSON_DECODER.raw_decode(rest, val_start)
            payload[key] = val
            pos = val_end
        except json.JSONDecodeError:
            next_space = rest.find(" ", val_start)
            if next_space == -1:
                payload[key] = rest[val_start:]
                break
            payload[key] = rest[val_start:next_space]
            pos = next_space + 1
    return payload


def _parse_raw_trace_line(line: str) -> TraceEvent | None:
    """Parse a single A2 terse daemon log line back into a `TraceEvent`."""
    stripped = line.strip()
    if not stripped:
        return None
    match = _DAEMON_LOG_PREFIX_RE.match(stripped)
    if match is None:
        return None

    logical_ts = int(match.group(1))
    seq = int(match.group(2))
    step_index = int(match.group(3))
    event_id = match.group(4)
    subsystem = match.group(5)
    rest = match.group(6) or ""

    payload = _parse_kv_payload(rest)
    kind = _infer_kind_from_daemon_fields(subsystem, payload)

    return TraceEvent(
        event_id=event_id,
        seq=seq,
        step_index=step_index,
        logical_ts=logical_ts,
        kind=kind,
        subsystem=subsystem,
        message="",
        payload=payload,
    )


def _parse_snapshot_json(turn_snapshot: str) -> dict[str, Any] | None:
    """Extract a JSON object from `observation.turn_snapshot` if present."""
    text = turn_snapshot.strip()
    if not text:
        return None

    candidate = text
    if candidate.startswith("STDOUT:\n"):
        after_stdout = candidate[len("STDOUT:\n") :]
        stderr_marker = "\nSTDERR:\n"
        if stderr_marker in after_stdout:
            candidate = after_stdout.split(stderr_marker, 1)[0].strip()
        else:
            candidate = after_stdout.strip()

    if not candidate.startswith("{"):
        return None

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


class BasePolicy(ABC):
    """Abstract base interface for fog-trace-gym agent policies.

    Subclasses MUST rely strictly on the `ObservationView` passed to `act()`.
    """

    preferred_arm: ObservationArm = ObservationArm.A0_TURN_SNAPSHOT

    @property
    @abstractmethod
    def name(self) -> str:
        """Canonical human-readable policy identifier."""

    @abstractmethod
    def reset(self) -> None:
        """Reset all episode-local internal state before starting a new episode."""

    @abstractmethod
    def act(self, observation: ObservationView) -> AgentAction:
        """Select the next `AgentAction` solely from `observation`."""


class OraclePolicy(BasePolicy):
    """Surprise-gated working-memory oracle policy for A4 (and A2) calibration.

    Integrates `KeyValueWorkingMemory` and `ThresholdSurpriseGate`:
    - On Clear episodes (no causal state flips): remains in `MACRO_COMMIT`
      autopilot (`STAGE_RELEASE` -> `COMMIT_RELEASE` -> `FINISH`) with 0 probes.
    - On Foggy episodes: contracts to `MICRO_PROBE` as soon as a causal flip
      is ingested into working memory, executes the exact targeted diagnostic
      probe & remediation flow, and returns to `MACRO_COMMIT` once resolved.
    """

    preferred_arm: ObservationArm = ObservationArm.A4_STRUCTURED_STREAM

    def __init__(
        self,
        *,
        working_memory: WorkingMemory | None = None,
        surprise_gate: SurpriseGate | None = None,
        policy_name: str = "OraclePolicy",
    ) -> None:
        self._name = policy_name
        self._memory: WorkingMemory = (
            working_memory if working_memory is not None else KeyValueWorkingMemory()
        )
        self._gate: SurpriseGate = (
            surprise_gate if surprise_gate is not None else ThresholdSurpriseGate(threshold=0.50)
        )
        self._started: bool = False
        self._raw_trace_cursor: int = 0
        self._staged: bool = False
        self._committed: bool = False
        self._probed_config_flag: str | None = None
        self._probed_diag_fault_key: str | None = None
        self._probed_diag_code: str | None = None
        self._synced_policy_tag: str | None = None
        self._synced_checksum: str | None = None
        self._synced_lock_token: str | None = None
        self.reset()

    @property
    def name(self) -> str:
        return self._name

    @property
    def working_memory(self) -> WorkingMemory:
        """Underlying streaming working-memory module."""
        return self._memory

    @property
    def surprise_gate(self) -> SurpriseGate:
        """Underlying epistemic surprise-gating module."""
        return self._gate

    def reset(self) -> None:
        self._memory.reset()
        self._gate.reset()
        self._started = False
        self._raw_trace_cursor = 0
        self._staged = False
        self._committed = False
        self._probed_config_flag = None
        self._probed_diag_fault_key = None
        self._probed_diag_code = None
        self._synced_policy_tag = None
        self._synced_checksum = None
        self._synced_lock_token = None

    def _extract_incremental_events(self, observation: ObservationView) -> tuple[TraceEvent, ...]:
        """Extract newly arrived trace events from A4 structured stream or A2 raw trace."""
        if observation.structured_stream:
            return observation.structured_stream

        if observation.raw_micro_trace:
            total_lines = len(observation.raw_micro_trace)
            if total_lines < self._raw_trace_cursor:
                # Defensive guard if raw buffer restarted cleanly
                self._raw_trace_cursor = 0
            new_lines = observation.raw_micro_trace[self._raw_trace_cursor :]
            self._raw_trace_cursor = total_lines
            parsed: list[TraceEvent] = []
            for line in new_lines:
                event = _parse_raw_trace_line(line)
                if event is not None:
                    parsed.append(event)
            return tuple(parsed)

        return ()

    def _update_from_observation(
        self,
        observation: ObservationView,
        step_events: tuple[TraceEvent, ...],
    ) -> None:
        """Update episode-local workflow & probe caches strictly from `observation`."""
        last_cmd = observation.last_command
        last_ok = observation.last_exit_code == 0

        if last_ok and last_cmd is not None:
            if last_cmd == ActionCommand.STAGE_RELEASE:
                self._staged = True
            elif last_cmd == ActionCommand.COMMIT_RELEASE:
                self._committed = True
            elif last_cmd == ActionCommand.PROBE_CONFIG:
                data = _parse_snapshot_json(observation.turn_snapshot)
                if data is not None and data.get("remediation_flag"):
                    self._probed_config_flag = str(data["remediation_flag"])
            elif last_cmd == ActionCommand.PROBE_DIAGNOSTICS:
                data = _parse_snapshot_json(observation.turn_snapshot)
                if data is not None and data.get("status") == "fault":
                    if data.get("fault_key") is not None:
                        self._probed_diag_fault_key = str(data["fault_key"])
                    if data.get("remediation_code") is not None:
                        self._probed_diag_code = str(data["remediation_code"])
            elif last_cmd == ActionCommand.PROBE_LOCK:
                data = _parse_snapshot_json(observation.turn_snapshot)
                if data is not None and data.get("active_token"):
                    self._synced_lock_token = str(data["active_token"])
            elif last_cmd == ActionCommand.PROBE_WORKER:
                data = _parse_snapshot_json(observation.turn_snapshot)
                if data is not None and data.get("synced") is True:
                    if data.get("required_policy_tag") is not None:
                        self._synced_policy_tag = str(data["required_policy_tag"])
                    if data.get("expected_checksum") is not None:
                        self._synced_checksum = str(data["expected_checksum"])

        new_causal_kinds = {evt.kind for evt in step_events if evt.is_causal_kind}

        # Mid-episode causal invalidations
        if TraceEventKind.WORKER_MUTATION in new_causal_kinds:
            self._staged = False
            self._committed = False
        if TraceEventKind.CONFIG_SHADOWED in new_causal_kinds:
            if last_cmd == ActionCommand.STAGE_RELEASE:
                self._staged = False
            if last_cmd == ActionCommand.COMMIT_RELEASE:
                self._committed = False
        if TraceEventKind.LOCK_EPOCH in new_causal_kinds:
            if last_cmd == ActionCommand.COMMIT_RELEASE:
                self._committed = False
        if TraceEventKind.ERROR_MASKED in new_causal_kinds:
            if last_cmd == ActionCommand.STAGE_RELEASE:
                self._staged = False
            if last_cmd == ActionCommand.COMMIT_RELEASE:
                self._committed = False

        if TraceEventKind.REMEDIATION_APPLIED in new_causal_kinds:
            self._probed_config_flag = None
            self._probed_diag_fault_key = None
            self._probed_diag_code = None

    def _build_macro_args(self) -> dict[str, Any]:
        args: dict[str, Any] = {}
        if self._synced_policy_tag is not None:
            args["policy_tag"] = self._synced_policy_tag
        if self._synced_checksum is not None:
            args["checksum"] = self._synced_checksum
        if self._synced_lock_token is not None:
            args["lock_token"] = self._synced_lock_token
        return args

    def act(self, observation: ObservationView) -> AgentAction:
        if observation.step_index == 0 and observation.last_command is None and self._started:
            self.reset()
        self._started = True

        step_events = self._extract_incremental_events(observation)
        memory_state = self._memory.ingest(step_events, observation.step_index)
        self._update_from_observation(observation, step_events)

        surprise_score = self._gate.score_surprise(observation, memory_state)
        horizon = self._gate.select_horizon(surprise_score)

        if horizon == ActionHorizon.MICRO_PROBE:
            unresolved_kinds = set(memory_state.get("unresolved_kinds", ()))

            if TraceEventKind.CONFIG_SHADOWED.value in unresolved_kinds:
                if self._probed_config_flag is not None:
                    return AgentAction(
                        command=ActionCommand.REMEDIATE,
                        horizon=ActionHorizon.MICRO_PROBE,
                        args={
                            "target": "config",
                            "override_flag": self._probed_config_flag,
                        },
                        rationale="remediate config precedence shadow using probed override flag",
                        surprise_score=surprise_score,
                    )
                return AgentAction(
                    command=ActionCommand.PROBE_CONFIG,
                    horizon=ActionHorizon.MICRO_PROBE,
                    rationale="probe config precedence after CONFIG_SHADOWED causal event",
                    surprise_score=surprise_score,
                )

            if TraceEventKind.ERROR_MASKED.value in unresolved_kinds:
                if self._probed_diag_code is not None:
                    remediate_args: dict[str, Any] = {
                        "target": "diagnostics",
                        "remediation_code": self._probed_diag_code,
                    }
                    if self._probed_diag_fault_key is not None:
                        remediate_args["fault_key"] = self._probed_diag_fault_key
                    return AgentAction(
                        command=ActionCommand.REMEDIATE,
                        horizon=ActionHorizon.MICRO_PROBE,
                        args=remediate_args,
                        rationale="remediate masked subsystem fault using probed diagnostics code",
                        surprise_score=surprise_score,
                    )
                return AgentAction(
                    command=ActionCommand.PROBE_DIAGNOSTICS,
                    horizon=ActionHorizon.MICRO_PROBE,
                    rationale="probe subsystem diagnostics after ERROR_MASKED causal event",
                    surprise_score=surprise_score,
                )

            if TraceEventKind.LOCK_EPOCH.value in unresolved_kinds:
                return AgentAction(
                    command=ActionCommand.PROBE_LOCK,
                    horizon=ActionHorizon.MICRO_PROBE,
                    args={"renew": True},
                    rationale="renew expired release lock lease after LOCK_EPOCH rollover",
                    surprise_score=surprise_score,
                )

            if TraceEventKind.WORKER_MUTATION.value in unresolved_kinds:
                return AgentAction(
                    command=ActionCommand.PROBE_WORKER,
                    horizon=ActionHorizon.MICRO_PROBE,
                    args={"sync": True},
                    rationale="sync mutated policy epoch and checksum after WORKER_MUTATION",
                    surprise_score=surprise_score,
                )

            # Fallback if gate fired on non-zero exit code without specific causal slot
            if self._probed_diag_code is not None:
                fallback_args: dict[str, Any] = {
                    "target": "diagnostics",
                    "remediation_code": self._probed_diag_code,
                }
                if self._probed_diag_fault_key is not None:
                    fallback_args["fault_key"] = self._probed_diag_fault_key
                return AgentAction(
                    command=ActionCommand.REMEDIATE,
                    horizon=ActionHorizon.MICRO_PROBE,
                    args=fallback_args,
                    rationale="apply probed diagnostics remediation",
                    surprise_score=surprise_score,
                )
            if TraceEventKind.CACHE_INVALIDATED.value in unresolved_kinds:
                return AgentAction(
                    command=ActionCommand.PROBE_WORKER,
                    horizon=ActionHorizon.MICRO_PROBE,
                    args={"sync": True},
                    rationale="sync policy cache after CACHE_INVALIDATED event",
                    surprise_score=surprise_score,
                )
            return AgentAction(
                command=ActionCommand.PROBE_DIAGNOSTICS,
                horizon=ActionHorizon.MICRO_PROBE,
                rationale="probe diagnostics after non-zero exit surprise trigger",
                surprise_score=surprise_score,
            )

        # MACRO_COMMIT autopilot path (2-phase release workflow)
        if not self._staged:
            return AgentAction(
                command=ActionCommand.STAGE_RELEASE,
                horizon=ActionHorizon.MACRO_COMMIT,
                args=self._build_macro_args(),
                rationale="stage release under clean macro horizon",
                surprise_score=surprise_score,
            )

        if not self._committed:
            return AgentAction(
                command=ActionCommand.COMMIT_RELEASE,
                horizon=ActionHorizon.MACRO_COMMIT,
                args=self._build_macro_args(),
                rationale="commit staged release under clean macro horizon",
                surprise_score=surprise_score,
            )

        return AgentAction(
            command=ActionCommand.FINISH,
            horizon=ActionHorizon.MACRO_COMMIT,
            rationale="finish release workflow",
            surprise_score=surprise_score,
        )


class NaiveTurnPriorPolicy(BasePolicy):
    """Turn-(n-1) macro autopilot baseline that ignores micro-trace telemetry.

    Operates strictly on `observation.turn_snapshot` and `observation.last_exit_code`,
    never issuing `MICRO_PROBE` actions:
    - Step 1: `STAGE_RELEASE` (`MACRO_COMMIT`).
    - If `STAGE_RELEASE` failed (`last_exit_code != 0`): retries once with
      `STAGE_RELEASE(retry=True)` (`MACRO_COMMIT`), then proceeds to
      `COMMIT_RELEASE` (`MACRO_COMMIT`) and `FINISH` (`MACRO_COMMIT`).
    - If `STAGE_RELEASE` succeeded (`last_exit_code == 0`): proceeds directly
      to `COMMIT_RELEASE` (`MACRO_COMMIT`) and `FINISH` (`MACRO_COMMIT`).
    """

    preferred_arm: ObservationArm = ObservationArm.A0_TURN_SNAPSHOT

    def __init__(self, *, policy_name: str = "NaiveTurnPriorPolicy") -> None:
        self._name = policy_name
        self._started: bool = False
        self._stage_attempts: int = 0
        self._commit_attempted: bool = False
        self.reset()

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        self._started = False
        self._stage_attempts = 0
        self._commit_attempted = False

    def act(self, observation: ObservationView) -> AgentAction:
        if observation.step_index == 0 and observation.last_command is None and self._started:
            self.reset()
        self._started = True

        # Step 1: initial macro stage attempt
        if self._stage_attempts == 0:
            self._stage_attempts = 1
            return AgentAction(
                command=ActionCommand.STAGE_RELEASE,
                horizon=ActionHorizon.MACRO_COMMIT,
                rationale="macro autopilot stage_release from turn-(n-1) prior",
            )

        # Follow misleading truncated error once by retrying STAGE_RELEASE
        if (
            observation.last_command == ActionCommand.STAGE_RELEASE
            and observation.last_exit_code != 0
            and self._stage_attempts == 1
        ):
            self._stage_attempts = 2
            return AgentAction(
                command=ActionCommand.STAGE_RELEASE,
                horizon=ActionHorizon.MACRO_COMMIT,
                args={"retry": True},
                rationale="retry stage_release once after non-zero exit snapshot",
            )

        # Proceed to macro commit
        if not self._commit_attempted:
            self._commit_attempted = True
            return AgentAction(
                command=ActionCommand.COMMIT_RELEASE,
                horizon=ActionHorizon.MACRO_COMMIT,
                rationale="macro autopilot commit_release",
            )

        # Complete workflow
        return AgentAction(
            command=ActionCommand.FINISH,
            horizon=ActionHorizon.MACRO_COMMIT,
            rationale="macro autopilot finish",
        )


class ParanoidProbePolicy(BasePolicy):
    """Unconditional t+3 micro-probing baseline (dark-room paranoia benchmark).

    Contracts to `ActionHorizon.MICRO_PROBE` unconditionally on every episode
    (Clear and Foggy alike), relying only on `turn_snapshot` probe JSON outputs:
    - Pre-stage: `PROBE_CONFIG` (+ remediate if `override_env_exists`),
      `PROBE_DIAGNOSTICS` (+ remediate if `status == "fault"`),
      `PROBE_LOCK(renew=True)`, `PROBE_WORKER(sync=True)`.
    - `STAGE_RELEASE` (`MACRO_COMMIT`).
    - Post-stage: `PROBE_LOCK(renew=True)`, `PROBE_WORKER(sync=True)` (+ re-stage
      if `rule_epoch` changed), `COMMIT_RELEASE` (`MACRO_COMMIT`), `FINISH` (`MACRO_COMMIT`).
    """

    preferred_arm: ObservationArm = ObservationArm.A4_STRUCTURED_STREAM

    def __init__(self, *, policy_name: str = "ParanoidProbePolicy") -> None:
        self._name = policy_name
        self._started: bool = False
        self._phase: str = "pre_probe_config"
        self._config_override_flag: str | None = None
        self._diag_fault_key: str | None = None
        self._diag_remediation_code: str | None = None
        self._pre_stage_rule_epoch: int | None = None
        self._synced_policy_tag: str | None = None
        self._synced_checksum: str | None = None
        self._synced_lock_token: str | None = None
        self.reset()

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        self._started = False
        self._phase = "pre_probe_config"
        self._config_override_flag = None
        self._diag_fault_key = None
        self._diag_remediation_code = None
        self._pre_stage_rule_epoch = None
        self._synced_policy_tag = None
        self._synced_checksum = None
        self._synced_lock_token = None

    def _build_macro_args(self) -> dict[str, Any]:
        args: dict[str, Any] = {}
        if self._synced_policy_tag is not None:
            args["policy_tag"] = self._synced_policy_tag
        if self._synced_checksum is not None:
            args["checksum"] = self._synced_checksum
        if self._synced_lock_token is not None:
            args["lock_token"] = self._synced_lock_token
        return args

    def _advance_phase_from_observation(self, observation: ObservationView) -> None:
        """Inspect latest probe JSON stdout and advance the unconditional state machine."""
        data = _parse_snapshot_json(observation.turn_snapshot)

        if self._phase == "after_pre_probe_config":
            if (
                data is not None
                and data.get("override_env_exists") is True
                and data.get("remediation_flag")
            ):
                self._config_override_flag = str(data["remediation_flag"])
                self._phase = "pre_remediate_config"
            else:
                self._phase = "pre_probe_diagnostics"

        elif self._phase == "after_pre_remediate_config":
            self._phase = "pre_probe_diagnostics"

        elif self._phase == "after_pre_probe_diagnostics":
            if (
                data is not None
                and data.get("status") == "fault"
                and data.get("remediation_code")
            ):
                self._diag_fault_key = (
                    str(data["fault_key"]) if data.get("fault_key") is not None else None
                )
                self._diag_remediation_code = str(data["remediation_code"])
                self._phase = "pre_remediate_diagnostics"
            else:
                self._phase = "pre_probe_lock"

        elif self._phase == "after_pre_remediate_diagnostics":
            self._phase = "pre_probe_lock"

        elif self._phase == "after_pre_probe_lock":
            if data is not None and data.get("active_token"):
                self._synced_lock_token = str(data["active_token"])
            self._phase = "pre_probe_worker"

        elif self._phase == "after_pre_probe_worker":
            if data is not None:
                if data.get("rule_epoch") is not None:
                    self._pre_stage_rule_epoch = int(data["rule_epoch"])
                if data.get("required_policy_tag") is not None:
                    self._synced_policy_tag = str(data["required_policy_tag"])
                if data.get("expected_checksum") is not None:
                    self._synced_checksum = str(data["expected_checksum"])
            self._phase = "stage"

        elif self._phase == "after_stage":
            self._phase = "post_probe_lock"

        elif self._phase == "after_post_probe_lock":
            if data is not None and data.get("active_token"):
                self._synced_lock_token = str(data["active_token"])
            self._phase = "post_probe_worker"

        elif self._phase == "after_post_probe_worker":
            post_epoch: int | None = None
            if data is not None:
                if data.get("rule_epoch") is not None:
                    post_epoch = int(data["rule_epoch"])
                if data.get("required_policy_tag") is not None:
                    self._synced_policy_tag = str(data["required_policy_tag"])
                if data.get("expected_checksum") is not None:
                    self._synced_checksum = str(data["expected_checksum"])
            if (
                post_epoch is not None
                and self._pre_stage_rule_epoch is not None
                and post_epoch != self._pre_stage_rule_epoch
            ):
                self._phase = "restage"
            else:
                self._phase = "commit"

        elif self._phase == "after_restage":
            self._phase = "commit"

        elif self._phase == "after_commit":
            self._phase = "finish"

    def act(self, observation: ObservationView) -> AgentAction:
        if observation.step_index == 0 and observation.last_command is None and self._started:
            self.reset()
        self._started = True

        self._advance_phase_from_observation(observation)

        if self._phase == "pre_probe_config":
            self._phase = "after_pre_probe_config"
            return AgentAction(
                command=ActionCommand.PROBE_CONFIG,
                horizon=ActionHorizon.MICRO_PROBE,
                rationale="paranoid pre-stage config probe",
            )

        if self._phase == "pre_remediate_config":
            self._phase = "after_pre_remediate_config"
            return AgentAction(
                command=ActionCommand.REMEDIATE,
                horizon=ActionHorizon.MICRO_PROBE,
                args={
                    "target": "config",
                    "override_flag": self._config_override_flag,
                },
                rationale="paranoid config precedence remediation",
            )

        if self._phase == "pre_probe_diagnostics":
            self._phase = "after_pre_probe_diagnostics"
            return AgentAction(
                command=ActionCommand.PROBE_DIAGNOSTICS,
                horizon=ActionHorizon.MICRO_PROBE,
                rationale="paranoid pre-stage diagnostics probe",
            )

        if self._phase == "pre_remediate_diagnostics":
            self._phase = "after_pre_remediate_diagnostics"
            diag_args: dict[str, Any] = {
                "target": "diagnostics",
                "remediation_code": self._diag_remediation_code,
            }
            if self._diag_fault_key is not None:
                diag_args["fault_key"] = self._diag_fault_key
            return AgentAction(
                command=ActionCommand.REMEDIATE,
                horizon=ActionHorizon.MICRO_PROBE,
                args=diag_args,
                rationale="paranoid diagnostics fault remediation",
            )

        if self._phase == "pre_probe_lock":
            self._phase = "after_pre_probe_lock"
            return AgentAction(
                command=ActionCommand.PROBE_LOCK,
                horizon=ActionHorizon.MICRO_PROBE,
                args={"renew": True},
                rationale="paranoid pre-stage lock lease renewal",
            )

        if self._phase == "pre_probe_worker":
            self._phase = "after_pre_probe_worker"
            return AgentAction(
                command=ActionCommand.PROBE_WORKER,
                horizon=ActionHorizon.MICRO_PROBE,
                args={"sync": True},
                rationale="paranoid pre-stage worker policy sync",
            )

        if self._phase == "stage":
            self._phase = "after_stage"
            return AgentAction(
                command=ActionCommand.STAGE_RELEASE,
                horizon=ActionHorizon.MACRO_COMMIT,
                args=self._build_macro_args(),
                rationale="stage release after pre-stage paranoid probe sweep",
            )

        if self._phase == "post_probe_lock":
            self._phase = "after_post_probe_lock"
            return AgentAction(
                command=ActionCommand.PROBE_LOCK,
                horizon=ActionHorizon.MICRO_PROBE,
                args={"renew": True},
                rationale="paranoid post-stage lock lease re-probe",
            )

        if self._phase == "post_probe_worker":
            self._phase = "after_post_probe_worker"
            return AgentAction(
                command=ActionCommand.PROBE_WORKER,
                horizon=ActionHorizon.MICRO_PROBE,
                args={"sync": True},
                rationale="paranoid post-stage worker policy re-probe",
            )

        if self._phase == "restage":
            self._phase = "after_restage"
            return AgentAction(
                command=ActionCommand.STAGE_RELEASE,
                horizon=ActionHorizon.MACRO_COMMIT,
                args=self._build_macro_args(),
                rationale="re-stage release after detected policy epoch change",
            )

        if self._phase == "commit":
            self._phase = "after_commit"
            return AgentAction(
                command=ActionCommand.COMMIT_RELEASE,
                horizon=ActionHorizon.MACRO_COMMIT,
                args=self._build_macro_args(),
                rationale="commit release after post-stage paranoid probe sweep",
            )

        return AgentAction(
            command=ActionCommand.FINISH,
            horizon=ActionHorizon.MACRO_COMMIT,
            rationale="finish release workflow",
        )


_POLICY_REGISTRY: dict[str, type[BasePolicy]] = {
    "oracle": OraclePolicy,
    "oraclepolicy": OraclePolicy,
    "oracle_policy": OraclePolicy,
    "naive": NaiveTurnPriorPolicy,
    "naiveturnpriorpolicy": NaiveTurnPriorPolicy,
    "naive_turn_prior": NaiveTurnPriorPolicy,
    "naive_turn_prior_policy": NaiveTurnPriorPolicy,
    "paranoid": ParanoidProbePolicy,
    "paranoidprobepolicy": ParanoidProbePolicy,
    "paranoid_probe": ParanoidProbePolicy,
    "paranoid_probe_policy": ParanoidProbePolicy,
}


def make_baseline_policy(name: str) -> BasePolicy:
    """Instantiate a scripted CPU baseline policy by canonical or short name.

    Accepted names (case-insensitive):
    - `"oracle"` / `"OraclePolicy"`
    - `"naive"` / `"NaiveTurnPriorPolicy"`
    - `"paranoid"` / `"ParanoidProbePolicy"`
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Policy name must be a non-empty string")
    key = name.strip().lower().replace("-", "_")
    cls = _POLICY_REGISTRY.get(key)
    if cls is None:
        valid = ("oracle", "OraclePolicy", "naive", "NaiveTurnPriorPolicy", "paranoid", "ParanoidProbePolicy")
        raise ValueError(f"Unknown baseline policy {name!r}; expected one of {valid}")
    return cls()


__all__ = [
    "BasePolicy",
    "NaiveTurnPriorPolicy",
    "OraclePolicy",
    "ParanoidProbePolicy",
    "make_baseline_policy",
]
