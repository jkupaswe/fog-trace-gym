"""Persistent edge-triggered working-memory latch and A4 prompt builder for Stage 2A.

Because Experiment 1 demonstrated that causal-LM induction heads collapse token NLL on
verbatim repeated anomalies (down to `0.04-0.70`), the A4 working memory acts as a
**rising-edge latch**:
- A trace line is written to working memory the first time its `PriorSeededLHopitalGate`
  score crosses `lh >= threshold` (`ScoredTraceLine.latched == True`).
- Once latched, the event persists in `[LATCHED_TRACE_EVENTS]` across all subsequent steps
  of the episode even when repeated copies score `lh = 0.0`.

STRICT ANTI-LEAKAGE INVARIANT:
- Never accesses `is_causal`, `is_distractor`, `regime`, `archetype`, or hidden world state.
- Never includes unlatched `ObservationView.raw_micro_trace` lines in the formatted prompt.
- Maintains `[WORKING_MEMORY_LEDGER]` strictly from observable actions, tool responses,
  and latched trace lines.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
import re
from typing import Any, Literal

from fog_gym.contracts import ActionCommand, AgentAction, ObservationView
from fog_gym.runner.backends import COMMAND_REFERENCE_LINES

from a4_memory.sensor import ScoredTraceLine

A4Mode = Literal["latched_trace", "structured_latch"]
VALID_A4_MODES: tuple[str, ...] = ("latched_trace", "structured_latch")

_DAEMON_VOLATILE_PREFIX_RE = re.compile(r"^ts=\d+\s+seq=\d+\s+step=\d+\s+id=\S+\s+")
_PROBE_COMMANDS: frozenset[ActionCommand] = frozenset(
    {
        ActionCommand.PROBE_CONFIG,
        ActionCommand.PROBE_LOCK,
        ActionCommand.PROBE_WORKER,
        ActionCommand.PROBE_DIAGNOSTICS,
    }
)


def normalize_trace_fingerprint(line_text: str) -> str:
    """Compute a deterministic deduplication key stripping volatile `ts/seq/step/id` headers."""
    stripped = line_text.strip()
    body = _DAEMON_VOLATILE_PREFIX_RE.sub("", stripped)
    return " ".join(body.split())


def summarize_probe_response(turn_snapshot: str, *, max_chars: int = 320) -> str:
    """Compress a `probe_*` turn snapshot while preserving structured JSON fields."""
    text = (turn_snapshot or "").strip()
    if not text:
        return "(empty)"

    candidate = text
    if candidate.startswith("STDOUT:\n"):
        after_stdout = candidate[len("STDOUT:\n") :]
        stderr_marker = "\nSTDERR:\n"
        if stderr_marker in after_stdout:
            stdout_part, stderr_part = after_stdout.split(stderr_marker, 1)
            candidate = stdout_part.strip() or stderr_part.strip()
        else:
            candidate = after_stdout.strip()

    if candidate.startswith("{"):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                compact_json = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
                if len(compact_json) <= max_chars:
                    return compact_json
                return compact_json[: max_chars - 3] + "..."
        except json.JSONDecodeError:
            pass

    single_line = " ".join(candidate.split())
    if len(single_line) <= max_chars:
        return single_line
    return single_line[: max_chars - 3] + "..."


@dataclass(frozen=True)
class LatchedEvent:
    """Single rising-edge latched trace line retained across subsequent episode steps."""

    line_index: int
    step_index: int
    lh_score: float
    text: str
    fingerprint: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_index": self.line_index,
            "step_index": self.step_index,
            "lh_score": round(float(self.lh_score), 6),
            "text": self.text,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class ProbeHistoryEntry:
    """Compact provenance record of one observable `probe_*` tool execution."""

    step_index: int
    probe_tool: str
    exit_code: int
    summary: str

    def as_tuple(self) -> tuple[int, str, str]:
        """Return the canonical `(step, probe_tool, compact_response_summary)` tuple."""
        return (self.step_index, self.probe_tool, self.summary)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "probe_tool": self.probe_tool,
            "exit_code": self.exit_code,
            "summary": self.summary,
        }


class WorkingMemoryLatch:
    """Persistent rising-edge surprise latch + observable action/probe state ledger.

    Update order at each environment step `t`:
    1. For `t > 0`, call `record_action_outcome(step_index=t, action=prev_action,
       exit_code=obs.last_exit_code, turn_snapshot=obs.turn_snapshot)` so `stage_release`
       completion, `remediate` execution, and `probe_*` outputs are recorded first.
    2. Call `ingest_scored_lines(step_index=t, scored_lines=step_scored_lines)` so any
       post-staging trace line crossing `lh >= threshold` latches and invalidates
       `staged_since_last_latched_event` (`True -> False`).
    """

    def __init__(self, *, max_probe_summary_chars: int = 320) -> None:
        if max_probe_summary_chars < 32:
            raise ValueError(
                f"max_probe_summary_chars must be >= 32, got {max_probe_summary_chars}"
            )
        self._max_probe_summary_chars = int(max_probe_summary_chars)
        self._latched_events: list[LatchedEvent] = []
        self._seen_fingerprints: set[str] = set()
        self._total_lines_seen: int = 0
        self._total_crossings: int = 0
        self._staged_since_last_latched_event: bool = False
        self._probed_history: list[ProbeHistoryEntry] = []
        self._last_probe_tool: str | None = None
        self._remediated_targets: list[str] = []

    def reset(self) -> None:
        """Reset all episode-local working-memory latch and ledger state."""
        self._latched_events = []
        self._seen_fingerprints = set()
        self._total_lines_seen = 0
        self._total_crossings = 0
        self._staged_since_last_latched_event = False
        self._probed_history = []
        self._last_probe_tool = None
        self._remediated_targets = []

    @property
    def latched_events(self) -> tuple[LatchedEvent, ...]:
        return tuple(self._latched_events)

    @property
    def latched_count(self) -> int:
        return len(self._latched_events)

    @property
    def total_lines_seen(self) -> int:
        return self._total_lines_seen

    @property
    def total_crossings(self) -> int:
        return self._total_crossings

    @property
    def retention_rate(self) -> float:
        """Fraction of seen raw trace lines retained in `[LATCHED_TRACE_EVENTS]`."""
        if self._total_lines_seen <= 0:
            return 0.0
        return len(self._latched_events) / self._total_lines_seen

    @property
    def staged_since_last_latched_event(self) -> bool:
        return self._staged_since_last_latched_event

    @property
    def probed_history(self) -> tuple[ProbeHistoryEntry, ...]:
        return tuple(self._probed_history)

    @property
    def probed_history_tuples(self) -> tuple[tuple[int, str, str], ...]:
        return tuple(entry.as_tuple() for entry in self._probed_history)

    @property
    def last_probe_tool(self) -> str | None:
        return self._last_probe_tool

    @property
    def remediated_targets(self) -> tuple[str, ...]:
        return tuple(self._remediated_targets)

    def record_action_outcome(
        self,
        *,
        step_index: int,
        action: AgentAction,
        exit_code: int,
        turn_snapshot: str,
    ) -> None:
        """Update observable ledger state from the agent's own executed action and tool output."""
        cmd = action.command
        if cmd == ActionCommand.STAGE_RELEASE:
            if int(exit_code) == 0:
                self._staged_since_last_latched_event = True
        elif cmd == ActionCommand.REMEDIATE:
            self._staged_since_last_latched_event = False
            if int(exit_code) == 0:
                target = str(action.args.get("target", "unknown")).strip() or "unknown"
                if target not in self._remediated_targets:
                    self._remediated_targets.append(target)
        elif cmd in _PROBE_COMMANDS:
            tool_name = cmd.value
            summary = summarize_probe_response(
                turn_snapshot,
                max_chars=self._max_probe_summary_chars,
            )
            self._probed_history.append(
                ProbeHistoryEntry(
                    step_index=int(step_index),
                    probe_tool=tool_name,
                    exit_code=int(exit_code),
                    summary=summary,
                )
            )
            self._last_probe_tool = tool_name

    def ingest_scored_lines(
        self,
        *,
        step_index: int,
        scored_lines: Sequence[ScoredTraceLine],
    ) -> tuple[LatchedEvent, ...]:
        """Ingest newly scored step lines into the rising-edge latch.

        Returns the tuple of newly latched (deduplicated) events added on this step.
        Any line with `sl.latched == True` (including post-staging mutations) resets
        `staged_since_last_latched_event` to `False`, while repeated lines that collapse
        to `lh = 0.0` (`sl.latched == False`) leave already-latched events intact and do
        not spuriously reset staging state.
        """
        newly_latched: list[LatchedEvent] = []
        any_latched_this_step = False

        for sl in scored_lines:
            self._total_lines_seen += 1
            if not sl.latched:
                continue
            any_latched_this_step = True
            self._total_crossings += 1
            fp = normalize_trace_fingerprint(sl.text)
            if fp in self._seen_fingerprints:
                continue
            self._seen_fingerprints.add(fp)
            evt = LatchedEvent(
                line_index=int(sl.line_index),
                step_index=int(step_index),
                lh_score=float(sl.lh_score),
                text=sl.text,
                fingerprint=fp,
            )
            self._latched_events.append(evt)
            newly_latched.append(evt)

        if any_latched_this_step:
            self._staged_since_last_latched_event = False

        return tuple(newly_latched)

    def format_latched_events_block(self) -> str:
        """Render `[LATCHED_TRACE_EVENTS]` body strictly from latched trace lines."""
        if not self._latched_events:
            return "(none)"
        return "\n".join(
            f"- step={evt.step_index} line={evt.line_index} lh={evt.lh_score:.2f} | {evt.text}"
            for evt in self._latched_events
        )

    def format_ledger_block(self) -> str:
        """Render compact observable `[WORKING_MEMORY_LEDGER]` body."""
        staged_str = "true" if self._staged_since_last_latched_event else "false"
        last_probe = self._last_probe_tool if self._last_probe_tool is not None else "none"
        remediated = (
            ", ".join(self._remediated_targets) if self._remediated_targets else "(none)"
        )
        retention_pct = self.retention_rate * 100.0

        lines: list[str] = [
            f"staged_since_last_latched_event: {staged_str}",
            f"last_probe_tool: {last_probe}",
            f"remediated_targets: {remediated}",
            f"latched_events_retained: {self.latched_count}/{self.total_lines_seen} ({retention_pct:.1f}%)",
        ]
        if self._probed_history:
            lines.append("probed_history:")
            for entry in self._probed_history:
                lines.append(
                    f"- step={entry.step_index} tool={entry.probe_tool} "
                    f"exit={entry.exit_code} summary={entry.summary}"
                )
        else:
            lines.append("probed_history: (none)")
        return "\n".join(lines)

    def snapshot_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of the observable latch and ledger state."""
        return {
            "latched_count": self.latched_count,
            "total_lines_seen": self.total_lines_seen,
            "total_crossings": self.total_crossings,
            "retention_rate": self.retention_rate,
            "staged_since_last_latched_event": self._staged_since_last_latched_event,
            "last_probe_tool": self._last_probe_tool,
            "remediated_targets": list(self._remediated_targets),
            "probed_history": [entry.to_dict() for entry in self._probed_history],
            "latched_events": [evt.to_dict() for evt in self._latched_events],
        }


def validate_a4_mode(mode: str) -> A4Mode:
    """Validate and return canonical Stage 2A mode name."""
    if mode not in VALID_A4_MODES:
        raise ValueError(f"Unsupported a4_mode {mode!r}; expected one of {VALID_A4_MODES}")
    return mode  # type: ignore[return-value]


def format_a4_observation_prompt(
    observation: ObservationView,
    latch: WorkingMemoryLatch,
    mode: str = "structured_latch",
) -> str:
    """Format the compressed A4 policy prompt without any raw A2 trace dump.

    Modes:
    - `latched_trace`: A0-equivalent observation (`[TASK]`, `[STEP]`, `[COMMAND_REFERENCE]`,
      `[TURN_SNAPSHOT]`) + `[LATCHED_TRACE_EVENTS]` only.
    - `structured_latch`: same as `latched_trace` plus `[WORKING_MEMORY_LEDGER]`.

    NEVER emits `observation.raw_micro_trace` or unlatched trace lines.
    """
    resolved_mode = validate_a4_mode(mode)
    task = observation.task
    available = ", ".join(cmd.value for cmd in observation.available_commands)
    last_cmd = observation.last_command.value if observation.last_command is not None else "none"

    sections: list[str] = [
        "[TASK]",
        f"task_id: {task.task_id}",
        f"repo: {task.repo_name} (cli: {task.cli_name})",
        f"service: {task.service_name}",
        f"target_version: {task.target_version}",
        f"target_profile: {task.target_profile}",
        f"target_checksum: {task.target_checksum}",
        f"workspace_hint: {task.workspace_hint}",
        f"instructions: {task.instructions}",
        "",
        "[STEP]",
        f"arm: A4_{resolved_mode}",
        f"step_index: {observation.step_index}/{observation.max_steps}",
        f"last_command: {last_cmd}",
        f"last_exit_code: {observation.last_exit_code}",
        f"available_commands: {available}",
        "",
        "[COMMAND_REFERENCE]",
        *COMMAND_REFERENCE_LINES,
        "",
        "[TURN_SNAPSHOT]",
        observation.turn_snapshot if observation.turn_snapshot else "(empty)",
        "",
        "[LATCHED_TRACE_EVENTS]",
        latch.format_latched_events_block(),
    ]

    if resolved_mode == "structured_latch":
        sections.extend(
            [
                "",
                "[WORKING_MEMORY_LEDGER]",
                latch.format_ledger_block(),
            ]
        )

    sections.extend(
        [
            "",
            "[RESPONSE_FORMAT]",
            'Return JSON: {"command": "<available_command>", '
            '"horizon": "macro_commit|micro_probe", "args": {}, "rationale": "<brief>"}',
        ]
    )
    return "\n".join(sections)


__all__ = [
    "A4Mode",
    "LatchedEvent",
    "ProbeHistoryEntry",
    "VALID_A4_MODES",
    "WorkingMemoryLatch",
    "format_a4_observation_prompt",
    "normalize_trace_fingerprint",
    "summarize_probe_response",
    "validate_a4_mode",
]
