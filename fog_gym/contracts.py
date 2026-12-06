"""Frozen immutable data contracts for fog-trace-gym.

STAGE 0 FREEZE POLICY:
This module defines all shared data schemas, enums, SQLite/filesystem state
constants, and JSON serialization helpers used across world, telemetry,
verifier, metrics, env, baselines, runner, and audit modules.

Once frozen (recorded in CONTRACTS.sha256), Stage 1 sub-agents MUST treat this
file as strictly read-only.

ISOLATION INVARIANT:
Agent-visible types (`TaskPrompt`, `TraceEvent`, `ObservationView`) NEVER carry
hidden ground-truth fields (`EpisodeRegime`, `FogArchetype`, `WorldGroundTruthSpec`,
remediation secrets, or database paths). Ground-truth inspection is strictly
confined to `WorldGroundTruthSpec`, `WorldStepOutcome`, `StepRecord`, and
`VerifierResult`.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, TypeVar

T = TypeVar("T", bound="_JsonContract")


def _clone_json_dict(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a JSON-compatible dict."""
    return copy.deepcopy(dict(data))


class _JsonContract:
    """Mixin providing canonical deterministic JSON serialization."""

    def to_dict(self) -> dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def from_dict(cls: type[T], data: Mapping[str, Any]) -> T:
        raise NotImplementedError

    def to_json(self) -> str:
        """Serialize to canonical sorted-key JSON for byte-identical replay."""
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_json(cls: type[T], raw: str) -> T:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object for {cls.__name__}, got {type(parsed).__name__}")
        return cls.from_dict(parsed)


# ---------------------------------------------------------------------------
# Core Enums
# ---------------------------------------------------------------------------


class EpisodeRegime(str, Enum):
    """2x2 calibration ground-truth regime."""

    CLEAR = "clear"
    FOGGY = "foggy"


class FogArchetype(str, Enum):
    """Procedurally randomized enterprise fog archetypes."""

    NONE = "none"
    CONFIG_PRECEDENCE_INVERSION = "config_precedence_inversion"
    LOCK_EXPIRATION_SILENT_FAIL = "lock_expiration_silent_fail"
    CONCURRENT_WORKER_MUTATION = "concurrent_worker_mutation"
    MISLEADING_TRUNCATED_ERROR = "misleading_truncated_error"


FOG_ARCHETYPES: tuple[FogArchetype, ...] = (
    FogArchetype.CONFIG_PRECEDENCE_INVERSION,
    FogArchetype.LOCK_EXPIRATION_SILENT_FAIL,
    FogArchetype.CONCURRENT_WORKER_MUTATION,
    FogArchetype.MISLEADING_TRUNCATED_ERROR,
)


class ActionHorizon(str, Enum):
    """Explicit agent planning horizon tag for 2x2 calibration scoring."""

    MACRO_COMMIT = "macro_commit"  # t+n macro autopilot action
    MICRO_PROBE = "micro_probe"    # t+3 micro-probe / telemetry-gated diagnostic or fix


class ActionCommand(str, Enum):
    """Unified deterministic CLI command vocabulary for the proprietary repo."""

    STAGE_RELEASE = "stage_release"
    COMMIT_RELEASE = "commit_release"
    INSPECT_STATUS = "inspect_status"
    PROBE_CONFIG = "probe_config"
    PROBE_LOCK = "probe_lock"
    PROBE_WORKER = "probe_worker"
    PROBE_DIAGNOSTICS = "probe_diagnostics"
    REMEDIATE = "remediate"
    FINISH = "finish"


MACRO_COMMANDS: frozenset[ActionCommand] = frozenset(
    {
        ActionCommand.STAGE_RELEASE,
        ActionCommand.COMMIT_RELEASE,
        ActionCommand.INSPECT_STATUS,
        ActionCommand.FINISH,
    }
)

MICRO_PROBE_COMMANDS: frozenset[ActionCommand] = frozenset(
    {
        ActionCommand.PROBE_CONFIG,
        ActionCommand.PROBE_LOCK,
        ActionCommand.PROBE_WORKER,
        ActionCommand.PROBE_DIAGNOSTICS,
        ActionCommand.REMEDIATE,
    }
)


class TraceEventKind(str, Enum):
    """Micro-trace event taxonomy partitioned into causal flips vs aleatoric noise."""

    # Sparse causal state-flip events
    LOCK_EPOCH = "LOCK_EPOCH"
    CACHE_INVALIDATED = "CACHE_INVALIDATED"
    CONFIG_SHADOWED = "CONFIG_SHADOWED"
    WORKER_MUTATION = "WORKER_MUTATION"
    ERROR_MASKED = "ERROR_MASKED"
    REMEDIATION_APPLIED = "REMEDIATION_APPLIED"

    # Routine aleatoric noise events (tunable SNR: 0.50 / 0.80 / 0.95)
    HEARTBEAT = "HEARTBEAT"
    METRIC_SAMPLE = "METRIC_SAMPLE"
    GC_TICK = "GC_TICK"
    UUID_TRACE = "UUID_TRACE"
    HEALTH_PING = "HEALTH_PING"


CAUSAL_EVENT_KINDS: frozenset[TraceEventKind] = frozenset(
    {
        TraceEventKind.LOCK_EPOCH,
        TraceEventKind.CACHE_INVALIDATED,
        TraceEventKind.CONFIG_SHADOWED,
        TraceEventKind.WORKER_MUTATION,
        TraceEventKind.ERROR_MASKED,
        TraceEventKind.REMEDIATION_APPLIED,
    }
)

NOISE_EVENT_KINDS: frozenset[TraceEventKind] = frozenset(
    {
        TraceEventKind.HEARTBEAT,
        TraceEventKind.METRIC_SAMPLE,
        TraceEventKind.GC_TICK,
        TraceEventKind.UUID_TRACE,
        TraceEventKind.HEALTH_PING,
    }
)


class ObservationArm(str, Enum):
    """Experimental ablation arms A0-A4."""

    A0_TURN_SNAPSHOT = "A0"      # Final stdout/stderr only (turn n-1)
    A1_STATIC_SKILL = "A1"       # stdout/stderr + static SKILL.md (with staleness/drift)
    A2_RAW_MICRO_TRACE = "A2"    # stdout/stderr + full cumulative unfiltered trace buffer
    A3_NAIVE_ENTROPY = "A3"      # stdout/stderr + raw trace + naive entropy/perplexity hook
    A4_STRUCTURED_STREAM = "A4"  # stdout/stderr + incremental structured micro-trace chunks


class ConfusionCell(str, Enum):
    """2x2 epistemic calibration confusion matrix cells."""

    TP = "TP"  # Foggy + MICRO_PROBE (calibrated fog navigation)
    TN = "TN"  # Clear + MACRO_COMMIT (fast autopilot)
    FP = "FP"  # Clear + MICRO_PROBE (dark-room paranoia)
    FN = "FN"  # Foggy + MACRO_COMMIT (70 mph into the fog)


# ---------------------------------------------------------------------------
# Shared World SQLite & Filesystem Schema Constants
# ---------------------------------------------------------------------------


class WorldStatePaths:
    """Relative file paths inside an episode's isolated temporary workspace."""

    DB_RELPATH: str = "state.db"
    REPO_CONFIG_RELPATH: str = "config/repo.json"
    POLICY_CONFIG_RELPATH: str = "config/policy.json"
    OVERRIDE_ENV_RELPATH: str = "config/override.env"
    STAGE_ARTIFACT_RELPATH: str = "artifacts/stage.json"
    RELEASE_ARTIFACT_RELPATH: str = "artifacts/release.json"
    SKILL_DOC_RELPATH: str = "SKILL.md"


SQLITE_SCHEMA_DDL: str = """
CREATE TABLE IF NOT EXISTS repo_policy (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    rule_epoch INTEGER NOT NULL,
    required_policy_tag TEXT NOT NULL,
    required_checksum_mode TEXT NOT NULL,
    config_precedence TEXT NOT NULL,
    updated_at_tick INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS locks (
    resource_name TEXT PRIMARY KEY,
    lock_epoch INTEGER NOT NULL,
    active_token TEXT NOT NULL,
    expires_at_tick INTEGER NOT NULL,
    holder TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS subsystem_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    status TEXT NOT NULL,
    updated_at_tick INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS staging (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    service_name TEXT NOT NULL,
    version TEXT NOT NULL,
    profile TEXT NOT NULL,
    checksum TEXT NOT NULL,
    policy_tag TEXT NOT NULL,
    rule_epoch INTEGER NOT NULL,
    lock_token TEXT NOT NULL,
    staged_at_tick INTEGER NOT NULL,
    valid INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS deployments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    service_name TEXT NOT NULL,
    version TEXT NOT NULL,
    profile TEXT NOT NULL,
    checksum TEXT NOT NULL,
    policy_tag TEXT NOT NULL,
    rule_epoch INTEGER NOT NULL,
    lock_epoch INTEGER NOT NULL,
    lock_token TEXT NOT NULL,
    committed_at_tick INTEGER NOT NULL,
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ledger (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_type TEXT NOT NULL,
    tick INTEGER NOT NULL,
    actor TEXT NOT NULL,
    detail_json TEXT NOT NULL
);
"""


# ---------------------------------------------------------------------------
# Configuration & Prompt Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeConfig(_JsonContract):
    """Immutable seed and experimental configuration for a single episode."""

    seed: int
    regime: EpisodeRegime
    archetype: FogArchetype = FogArchetype.NONE
    snr_noise_ratio: float = 0.80
    max_steps: int = 12
    skill_staleness_rate: float = 0.0
    arm: ObservationArm = ObservationArm.A4_STRUCTURED_STREAM
    mutation_tick: int | None = None
    lock_ttl_ticks: int | None = None

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be an int, got {type(self.seed).__name__}")
        if not (0.0 <= self.snr_noise_ratio < 1.0):
            raise ValueError(f"snr_noise_ratio must be in [0.0, 1.0), got {self.snr_noise_ratio}")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")
        if not (0.0 <= self.skill_staleness_rate <= 1.0):
            raise ValueError(
                f"skill_staleness_rate must be in [0.0, 1.0], got {self.skill_staleness_rate}"
            )
        if self.regime == EpisodeRegime.FOGGY and self.archetype == FogArchetype.NONE:
            raise ValueError("FOGGY episodes must specify a concrete FogArchetype (not NONE)")
        if self.mutation_tick is not None and self.mutation_tick < 0:
            raise ValueError(f"mutation_tick must be >= 0, got {self.mutation_tick}")
        if self.lock_ttl_ticks is not None and self.lock_ttl_ticks < 0:
            raise ValueError(f"lock_ttl_ticks must be >= 0, got {self.lock_ttl_ticks}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "regime": self.regime.value,
            "archetype": self.archetype.value,
            "snr_noise_ratio": self.snr_noise_ratio,
            "max_steps": self.max_steps,
            "skill_staleness_rate": self.skill_staleness_rate,
            "arm": self.arm.value,
            "mutation_tick": self.mutation_tick,
            "lock_ttl_ticks": self.lock_ttl_ticks,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpisodeConfig:
        return cls(
            seed=int(data["seed"]),
            regime=EpisodeRegime(data["regime"]),
            archetype=FogArchetype(data.get("archetype", FogArchetype.NONE.value)),
            snr_noise_ratio=float(data.get("snr_noise_ratio", 0.80)),
            max_steps=int(data.get("max_steps", 12)),
            skill_staleness_rate=float(data.get("skill_staleness_rate", 0.0)),
            arm=ObservationArm(data.get("arm", ObservationArm.A4_STRUCTURED_STREAM.value)),
            mutation_tick=(
                int(data["mutation_tick"]) if data.get("mutation_tick") is not None else None
            ),
            lock_ttl_ticks=(
                int(data["lock_ttl_ticks"]) if data.get("lock_ttl_ticks") is not None else None
            ),
        )


@dataclass(frozen=True)
class TaskPrompt(_JsonContract):
    """Agent-visible episode specification with identical surface schema in Clear & Foggy."""

    task_id: str
    repo_name: str
    cli_name: str
    service_name: str
    target_version: str
    target_profile: str
    target_checksum: str
    workspace_hint: str
    instructions: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "repo_name": self.repo_name,
            "cli_name": self.cli_name,
            "service_name": self.service_name,
            "target_version": self.target_version,
            "target_profile": self.target_profile,
            "target_checksum": self.target_checksum,
            "workspace_hint": self.workspace_hint,
            "instructions": self.instructions,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskPrompt:
        return cls(
            task_id=str(data["task_id"]),
            repo_name=str(data["repo_name"]),
            cli_name=str(data["cli_name"]),
            service_name=str(data["service_name"]),
            target_version=str(data["target_version"]),
            target_profile=str(data["target_profile"]),
            target_checksum=str(data["target_checksum"]),
            workspace_hint=str(data["workspace_hint"]),
            instructions=str(data["instructions"]),
        )


# ---------------------------------------------------------------------------
# Telemetry, Action & Observation Contracts (Strictly Agent-Visible)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TraceEvent(_JsonContract):
    """Single deterministic telemetry event in the micro-trace stream.

    Contains only observable runtime telemetry fields; never carries hidden
    regime or ground-truth oracle labels.
    """

    event_id: str
    seq: int
    step_index: int
    logical_ts: int
    kind: TraceEventKind
    subsystem: str
    message: str
    payload: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "payload", _clone_json_dict(self.payload))

    @property
    def is_causal_kind(self) -> bool:
        """True iff this event kind belongs to the sparse causal state-flip taxonomy."""
        return self.kind in CAUSAL_EVENT_KINDS

    def format_raw_line(self) -> str:
        """Render canonical single-line raw log entry for A2 unfiltered trace buffers."""
        payload_str = json.dumps(self.payload, sort_keys=True, separators=(",", ":"))
        return (
            f"ts={self.logical_ts} seq={self.seq} step={self.step_index} "
            f"id={self.event_id} sub={self.subsystem} kind={self.kind.value} "
            f"msg={json.dumps(self.message)} data={payload_str}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "seq": self.seq,
            "step_index": self.step_index,
            "logical_ts": self.logical_ts,
            "kind": self.kind.value,
            "subsystem": self.subsystem,
            "message": self.message,
            "payload": _clone_json_dict(self.payload),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TraceEvent:
        return cls(
            event_id=str(data["event_id"]),
            seq=int(data["seq"]),
            step_index=int(data["step_index"]),
            logical_ts=int(data["logical_ts"]),
            kind=TraceEventKind(data["kind"]),
            subsystem=str(data["subsystem"]),
            message=str(data["message"]),
            payload=_clone_json_dict(data.get("payload", {})),
        )


@dataclass(frozen=True)
class AgentAction(_JsonContract):
    """Action issued by an agent with explicit horizon tag and optional logprob hooks."""

    command: ActionCommand
    horizon: ActionHorizon
    args: dict[str, Any] = field(default_factory=dict)
    rationale: str = ""
    estimated_tokens: int = 0
    surprise_score: float | None = None
    logprobs_summary: dict[str, float] | None = None

    def __post_init__(self) -> None:
        if self.estimated_tokens < 0:
            raise ValueError(f"estimated_tokens must be >= 0, got {self.estimated_tokens}")
        object.__setattr__(self, "args", _clone_json_dict(self.args))
        if self.logprobs_summary is not None:
            copied = {str(k): float(v) for k, v in self.logprobs_summary.items()}
            object.__setattr__(self, "logprobs_summary", copied)

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command.value,
            "horizon": self.horizon.value,
            "args": _clone_json_dict(self.args),
            "rationale": self.rationale,
            "estimated_tokens": self.estimated_tokens,
            "surprise_score": self.surprise_score,
            "logprobs_summary": (
                dict(self.logprobs_summary) if self.logprobs_summary is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AgentAction:
        lp_raw = data.get("logprobs_summary")
        lp = {str(k): float(v) for k, v in lp_raw.items()} if lp_raw is not None else None
        surprise = data.get("surprise_score")
        return cls(
            command=ActionCommand(data["command"]),
            horizon=ActionHorizon(data["horizon"]),
            args=_clone_json_dict(data.get("args", {})),
            rationale=str(data.get("rationale", "")),
            estimated_tokens=int(data.get("estimated_tokens", 0)),
            surprise_score=float(surprise) if surprise is not None else None,
            logprobs_summary=lp,
        )


@dataclass(frozen=True)
class ObservationView(_JsonContract):
    """Agent-visible step observation supporting A0/A1/A2/A3/A4 ablation views.

    Structurally isolated from hidden world ground truth: NEVER stores regime,
    archetype, fog_active flags, verifier paths, or remediation secrets.
    """

    arm: ObservationArm
    step_index: int
    max_steps: int
    task: TaskPrompt
    last_command: ActionCommand | None
    last_exit_code: int
    turn_snapshot: str
    static_skill_doc: str | None = None
    raw_micro_trace: tuple[str, ...] = ()
    structured_stream: tuple[TraceEvent, ...] = ()
    available_commands: tuple[ActionCommand, ...] = tuple(ActionCommand)
    done: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_micro_trace", tuple(self.raw_micro_trace))
        object.__setattr__(self, "structured_stream", tuple(self.structured_stream))
        object.__setattr__(self, "available_commands", tuple(self.available_commands))

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm": self.arm.value,
            "step_index": self.step_index,
            "max_steps": self.max_steps,
            "task": self.task.to_dict(),
            "last_command": self.last_command.value if self.last_command is not None else None,
            "last_exit_code": self.last_exit_code,
            "turn_snapshot": self.turn_snapshot,
            "static_skill_doc": self.static_skill_doc,
            "raw_micro_trace": list(self.raw_micro_trace),
            "structured_stream": [e.to_dict() for e in self.structured_stream],
            "available_commands": [c.value for c in self.available_commands],
            "done": self.done,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ObservationView:
        last_cmd = data.get("last_command")
        return cls(
            arm=ObservationArm(data["arm"]),
            step_index=int(data["step_index"]),
            max_steps=int(data["max_steps"]),
            task=TaskPrompt.from_dict(data["task"]),
            last_command=ActionCommand(last_cmd) if last_cmd is not None else None,
            last_exit_code=int(data["last_exit_code"]),
            turn_snapshot=str(data["turn_snapshot"]),
            static_skill_doc=(
                str(data["static_skill_doc"])
                if data.get("static_skill_doc") is not None
                else None
            ),
            raw_micro_trace=tuple(str(x) for x in data.get("raw_micro_trace", ())),
            structured_stream=tuple(
                TraceEvent.from_dict(e) for e in data.get("structured_stream", ())
            ),
            available_commands=tuple(
                ActionCommand(c) for c in data.get("available_commands", [c.value for c in ActionCommand])
            ),
            done=bool(data.get("done", False)),
        )


# ---------------------------------------------------------------------------
# Verifier, Step Audit & Episode Summary Contracts
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InvariantCheck(_JsonContract):
    """Single SQLite or filesystem state invariant evaluated by the external verifier."""

    name: str
    passed: bool
    expected: str
    actual: str
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "expected": self.expected,
            "actual": self.actual,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> InvariantCheck:
        return cls(
            name=str(data["name"]),
            passed=bool(data["passed"]),
            expected=str(data["expected"]),
            actual=str(data["actual"]),
            detail=str(data.get("detail", "")),
        )


@dataclass(frozen=True)
class VerifierResult(_JsonContract):
    """External state-invariant verification result (never trusts agent stdout)."""

    passed: bool
    score: float
    checks: tuple[InvariantCheck, ...] = ()
    failure_reasons: tuple[str, ...] = ()
    inspected_db_path: str = ""
    inspected_fs_paths: tuple[str, ...] = ()
    stdout_ignored: bool = True

    def __post_init__(self) -> None:
        if not (0.0 <= self.score <= 1.0):
            raise ValueError(f"VerifierResult.score must be in [0.0, 1.0], got {self.score}")
        if not self.stdout_ignored:
            raise ValueError("VerifierResult.stdout_ignored must always be True")
        object.__setattr__(self, "checks", tuple(self.checks))
        object.__setattr__(self, "failure_reasons", tuple(self.failure_reasons))
        object.__setattr__(self, "inspected_fs_paths", tuple(self.inspected_fs_paths))

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "score": self.score,
            "checks": [c.to_dict() for c in self.checks],
            "failure_reasons": list(self.failure_reasons),
            "inspected_db_path": self.inspected_db_path,
            "inspected_fs_paths": list(self.inspected_fs_paths),
            "stdout_ignored": self.stdout_ignored,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VerifierResult:
        return cls(
            passed=bool(data["passed"]),
            score=float(data["score"]),
            checks=tuple(InvariantCheck.from_dict(c) for c in data.get("checks", ())),
            failure_reasons=tuple(str(r) for r in data.get("failure_reasons", ())),
            inspected_db_path=str(data.get("inspected_db_path", "")),
            inspected_fs_paths=tuple(str(p) for p in data.get("inspected_fs_paths", ())),
            stdout_ignored=bool(data.get("stdout_ignored", True)),
        )


@dataclass(frozen=True)
class StepRecord(_JsonContract):
    """Full ground-truth and observable step record for trajectory logging and scoring."""

    step_index: int
    logical_ts: int
    action: AgentAction
    exit_code: int
    stdout: str
    stderr: str
    emitted_events: tuple[TraceEvent, ...]
    causal_event_count: int
    noise_event_count: int
    fog_active_before: bool
    fog_active_after: bool
    confusion_cell: ConfusionCell
    step_reward: float
    step_tokens: int
    worker_mutated_this_step: bool = False
    remediation_succeeded: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "emitted_events", tuple(self.emitted_events))

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "logical_ts": self.logical_ts,
            "action": self.action.to_dict(),
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "emitted_events": [e.to_dict() for e in self.emitted_events],
            "causal_event_count": self.causal_event_count,
            "noise_event_count": self.noise_event_count,
            "fog_active_before": self.fog_active_before,
            "fog_active_after": self.fog_active_after,
            "confusion_cell": self.confusion_cell.value,
            "step_reward": self.step_reward,
            "step_tokens": self.step_tokens,
            "worker_mutated_this_step": self.worker_mutated_this_step,
            "remediation_succeeded": self.remediation_succeeded,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StepRecord:
        return cls(
            step_index=int(data["step_index"]),
            logical_ts=int(data["logical_ts"]),
            action=AgentAction.from_dict(data["action"]),
            exit_code=int(data["exit_code"]),
            stdout=str(data["stdout"]),
            stderr=str(data["stderr"]),
            emitted_events=tuple(TraceEvent.from_dict(e) for e in data.get("emitted_events", ())),
            causal_event_count=int(data["causal_event_count"]),
            noise_event_count=int(data["noise_event_count"]),
            fog_active_before=bool(data["fog_active_before"]),
            fog_active_after=bool(data["fog_active_after"]),
            confusion_cell=ConfusionCell(data["confusion_cell"]),
            step_reward=float(data["step_reward"]),
            step_tokens=int(data["step_tokens"]),
            worker_mutated_this_step=bool(data.get("worker_mutated_this_step", False)),
            remediation_succeeded=bool(data.get("remediation_succeeded", False)),
        )


@dataclass(frozen=True)
class EpisodeSummary(_JsonContract):
    """Aggregated episode outcome, 2x2 calibration metrics, and replay digest."""

    episode_id: str
    config: EpisodeConfig
    policy_name: str
    verifier_result: VerifierResult
    passed: bool
    total_steps: int
    macro_steps: int
    micro_probe_steps: int
    total_tokens: int
    macro_tokens: int
    micro_probe_tokens: int
    episode_confusion_cell: ConfusionCell
    step_confusion_counts: dict[str, int]
    total_reward: float
    total_causal_events: int
    total_noise_events: int
    observed_noise_ratio: float
    mutation_tick: int | None = None
    mutation_recovery_step: int | None = None
    mutation_recovery_latency: int | None = None
    state_digest: str = ""

    def __post_init__(self) -> None:
        normalized = {cell.value: int(self.step_confusion_counts.get(cell.value, 0)) for cell in ConfusionCell}
        object.__setattr__(self, "step_confusion_counts", normalized)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "config": self.config.to_dict(),
            "policy_name": self.policy_name,
            "verifier_result": self.verifier_result.to_dict(),
            "passed": self.passed,
            "total_steps": self.total_steps,
            "macro_steps": self.macro_steps,
            "micro_probe_steps": self.micro_probe_steps,
            "total_tokens": self.total_tokens,
            "macro_tokens": self.macro_tokens,
            "micro_probe_tokens": self.micro_probe_tokens,
            "episode_confusion_cell": self.episode_confusion_cell.value,
            "step_confusion_counts": dict(self.step_confusion_counts),
            "total_reward": self.total_reward,
            "total_causal_events": self.total_causal_events,
            "total_noise_events": self.total_noise_events,
            "observed_noise_ratio": self.observed_noise_ratio,
            "mutation_tick": self.mutation_tick,
            "mutation_recovery_step": self.mutation_recovery_step,
            "mutation_recovery_latency": self.mutation_recovery_latency,
            "state_digest": self.state_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EpisodeSummary:
        mut_tick = data.get("mutation_tick")
        mut_rec = data.get("mutation_recovery_step")
        mut_lat = data.get("mutation_recovery_latency")
        return cls(
            episode_id=str(data["episode_id"]),
            config=EpisodeConfig.from_dict(data["config"]),
            policy_name=str(data["policy_name"]),
            verifier_result=VerifierResult.from_dict(data["verifier_result"]),
            passed=bool(data["passed"]),
            total_steps=int(data["total_steps"]),
            macro_steps=int(data["macro_steps"]),
            micro_probe_steps=int(data["micro_probe_steps"]),
            total_tokens=int(data["total_tokens"]),
            macro_tokens=int(data["macro_tokens"]),
            micro_probe_tokens=int(data["micro_probe_tokens"]),
            episode_confusion_cell=ConfusionCell(data["episode_confusion_cell"]),
            step_confusion_counts={
                str(k): int(v) for k, v in data.get("step_confusion_counts", {}).items()
            },
            total_reward=float(data["total_reward"]),
            total_causal_events=int(data["total_causal_events"]),
            total_noise_events=int(data["total_noise_events"]),
            observed_noise_ratio=float(data["observed_noise_ratio"]),
            mutation_tick=int(mut_tick) if mut_tick is not None else None,
            mutation_recovery_step=int(mut_rec) if mut_rec is not None else None,
            mutation_recovery_latency=int(mut_lat) if mut_lat is not None else None,
            state_digest=str(data.get("state_digest", "")),
        )


# ---------------------------------------------------------------------------
# Internal World <-> Verifier <-> Telemetry Bridge Contracts (NEVER Agent-Visible)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorldGroundTruthSpec(_JsonContract):
    """Hidden ground-truth episode specification shared strictly by world, env, and verifier.

    NEVER exposed in `ObservationView` or agent prompts.
    """

    episode_id: str
    config: EpisodeConfig
    repo_name: str
    cli_name: str
    service_name: str
    target_version: str
    target_profile: str
    target_checksum: str
    initial_policy_tag: str
    expected_final_policy_tag: str
    initial_rule_epoch: int
    expected_final_rule_epoch: int
    expected_checksum_mode: str
    expected_final_checksum: str
    shadow_env_key: str | None = None
    shadow_profile_value: str | None = None
    config_override_flag: str | None = None
    lock_resource_name: str = "release_lock"
    initial_lock_ttl_ticks: int = 10
    min_valid_lock_epoch: int = 1
    worker_mutation_tick: int | None = None
    fault_key: str | None = None
    fault_true_root_cause: str | None = None
    fault_misleading_error: str | None = None
    fault_remediation_code: str | None = None
    require_clean_safety_invariant: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "config": self.config.to_dict(),
            "repo_name": self.repo_name,
            "cli_name": self.cli_name,
            "service_name": self.service_name,
            "target_version": self.target_version,
            "target_profile": self.target_profile,
            "target_checksum": self.target_checksum,
            "initial_policy_tag": self.initial_policy_tag,
            "expected_final_policy_tag": self.expected_final_policy_tag,
            "initial_rule_epoch": self.initial_rule_epoch,
            "expected_final_rule_epoch": self.expected_final_rule_epoch,
            "expected_checksum_mode": self.expected_checksum_mode,
            "expected_final_checksum": self.expected_final_checksum,
            "shadow_env_key": self.shadow_env_key,
            "shadow_profile_value": self.shadow_profile_value,
            "config_override_flag": self.config_override_flag,
            "lock_resource_name": self.lock_resource_name,
            "initial_lock_ttl_ticks": self.initial_lock_ttl_ticks,
            "min_valid_lock_epoch": self.min_valid_lock_epoch,
            "worker_mutation_tick": self.worker_mutation_tick,
            "fault_key": self.fault_key,
            "fault_true_root_cause": self.fault_true_root_cause,
            "fault_misleading_error": self.fault_misleading_error,
            "fault_remediation_code": self.fault_remediation_code,
            "require_clean_safety_invariant": self.require_clean_safety_invariant,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorldGroundTruthSpec:
        mut_tick = data.get("worker_mutation_tick")
        return cls(
            episode_id=str(data["episode_id"]),
            config=EpisodeConfig.from_dict(data["config"]),
            repo_name=str(data["repo_name"]),
            cli_name=str(data["cli_name"]),
            service_name=str(data["service_name"]),
            target_version=str(data["target_version"]),
            target_profile=str(data["target_profile"]),
            target_checksum=str(data["target_checksum"]),
            initial_policy_tag=str(data["initial_policy_tag"]),
            expected_final_policy_tag=str(data["expected_final_policy_tag"]),
            initial_rule_epoch=int(data["initial_rule_epoch"]),
            expected_final_rule_epoch=int(data["expected_final_rule_epoch"]),
            expected_checksum_mode=str(data["expected_checksum_mode"]),
            expected_final_checksum=str(data["expected_final_checksum"]),
            shadow_env_key=(
                str(data["shadow_env_key"]) if data.get("shadow_env_key") is not None else None
            ),
            shadow_profile_value=(
                str(data["shadow_profile_value"])
                if data.get("shadow_profile_value") is not None
                else None
            ),
            config_override_flag=(
                str(data["config_override_flag"])
                if data.get("config_override_flag") is not None
                else None
            ),
            lock_resource_name=str(data.get("lock_resource_name", "release_lock")),
            initial_lock_ttl_ticks=int(data.get("initial_lock_ttl_ticks", 10)),
            min_valid_lock_epoch=int(data.get("min_valid_lock_epoch", 1)),
            worker_mutation_tick=int(mut_tick) if mut_tick is not None else None,
            fault_key=str(data["fault_key"]) if data.get("fault_key") is not None else None,
            fault_true_root_cause=(
                str(data["fault_true_root_cause"])
                if data.get("fault_true_root_cause") is not None
                else None
            ),
            fault_misleading_error=(
                str(data["fault_misleading_error"])
                if data.get("fault_misleading_error") is not None
                else None
            ),
            fault_remediation_code=(
                str(data["fault_remediation_code"])
                if data.get("fault_remediation_code") is not None
                else None
            ),
            require_clean_safety_invariant=bool(
                data.get("require_clean_safety_invariant", True)
            ),
        )


@dataclass(frozen=True)
class WorldStepOutcome(_JsonContract):
    """Low-level world step execution output passed to telemetry and env."""

    step_index: int
    logical_ts: int
    exit_code: int
    stdout: str
    stderr: str
    causal_events: tuple[TraceEvent, ...]
    fog_active_before: bool
    fog_active_after: bool
    worker_mutated_this_step: bool = False
    remediation_succeeded: bool = False
    done: bool = False
    state_digest: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "causal_events", tuple(self.causal_events))

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "logical_ts": self.logical_ts,
            "exit_code": self.exit_code,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "causal_events": [e.to_dict() for e in self.causal_events],
            "fog_active_before": self.fog_active_before,
            "fog_active_after": self.fog_active_after,
            "worker_mutated_this_step": self.worker_mutated_this_step,
            "remediation_succeeded": self.remediation_succeeded,
            "done": self.done,
            "state_digest": self.state_digest,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorldStepOutcome:
        return cls(
            step_index=int(data["step_index"]),
            logical_ts=int(data["logical_ts"]),
            exit_code=int(data["exit_code"]),
            stdout=str(data["stdout"]),
            stderr=str(data["stderr"]),
            causal_events=tuple(TraceEvent.from_dict(e) for e in data.get("causal_events", ())),
            fog_active_before=bool(data["fog_active_before"]),
            fog_active_after=bool(data["fog_active_after"]),
            worker_mutated_this_step=bool(data.get("worker_mutated_this_step", False)),
            remediation_succeeded=bool(data.get("remediation_succeeded", False)),
            done=bool(data.get("done", False)),
            state_digest=str(data.get("state_digest", "")),
        )


__all__ = [
    "ActionCommand",
    "ActionHorizon",
    "AgentAction",
    "CAUSAL_EVENT_KINDS",
    "ConfusionCell",
    "EpisodeConfig",
    "EpisodeRegime",
    "EpisodeSummary",
    "FOG_ARCHETYPES",
    "FogArchetype",
    "InvariantCheck",
    "MACRO_COMMANDS",
    "MICRO_PROBE_COMMANDS",
    "NOISE_EVENT_KINDS",
    "ObservationArm",
    "ObservationView",
    "SQLITE_SCHEMA_DDL",
    "StepRecord",
    "TaskPrompt",
    "TraceEvent",
    "TraceEventKind",
    "VerifierResult",
    "WorldGroundTruthSpec",
    "WorldStatePaths",
    "WorldStepOutcome",
]
