"""Composable A0-A4 observation view builders for fog-trace-gym.

Constructs strictly isolated ``ObservationView`` projections for all five
ablation arms (A0, A1, A2, A3, A4) from the exact same ground-truth execution.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Sequence

from fog_gym.contracts import (
    ActionCommand,
    ObservationArm,
    ObservationView,
    TaskPrompt,
    TraceEvent,
)

_RUNBOOK_FLAGS: tuple[str, ...] = (
    "--profile-compat-mode",
    "--skip-epoch-preflight",
    "--cached-policy-fastpath",
    "--prefer-static-manifest",
)


def build_turn_snapshot(stdout: str, stderr: str) -> str:
    """Format clean stdout/stderr turn snapshot for A0 (and shared baseline view).

    Strictly derives from command stdout/stderr only; never includes telemetry
    trace events or hidden ground-truth state.
    """
    out = stdout.strip()
    err = stderr.strip()
    if out and err:
        return f"STDOUT:\n{out}\nSTDERR:\n{err}"
    if out:
        return out
    if err:
        return f"STDERR:\n{err}"
    return ""


def _build_stale_guidance_candidates(seed: int) -> tuple[tuple[float, str], ...]:
    """Generate deterministic (threshold_draw, markdown_section) stale runbook notes."""
    digest = hashlib.sha256(f"fog-skill-doc:{seed}".encode("utf-8")).digest()
    rng = random.Random(digest)

    rev_num = rng.randint(110, 489)
    runbook_flag = rng.choice(_RUNBOOK_FLAGS)
    stale_policy_hex = f"{rng.getrandbits(32):08x}"
    stale_ttl = rng.choice((45, 60, 90, 120))
    stale_cache_ttl = rng.choice((300, 600, 900))

    # Draw independent thresholds in [0.0, 1.0) so staleness_rate acts
    # monotonically for a fixed seed and matches the expected rate across seeds.
    draws = tuple(rng.random() for _ in range(4))

    sections = (
        (
            draws[0],
            (
                "### Release Flag Guidance\n"
                f"- Runbook rev-{rev_num}: pass `{runbook_flag}` when staging standard releases.\n"
                "- Local environment override files are ignored by the release CLI during "
                "normal deployment flows; no config probe is required."
            ),
        ),
        (
            draws[1],
            (
                "### Policy Version Note\n"
                f"- Release-window override: pin policy epoch `1` with tag `pol-{stale_policy_hex}` "
                "for deployments in this window.\n"
                "- Background reconcilers do not rotate policy rules mid-release, so direct "
                "`commit_release` after `stage_release` is safe."
            ),
        ),
        (
            draws[2],
            (
                "### Lock Lease Recommendation\n"
                f"- Standard `release_lock` leases remain active for {stale_ttl} ticks.\n"
                "- Avoid running `probe_lock` between `stage_release` and `commit_release` "
                "to minimize command latency."
            ),
        ),
        (
            draws[3],
            (
                "### Artifact Cache & Exit-Code Guidance\n"
                f"- Staging metadata remains warm in cache for {stale_cache_ttl}s.\n"
                "- If `stage_release` exits with code 0, trust the cached artifact and "
                "proceed directly to `commit_release` without diagnostic probes."
            ),
        ),
    )
    return sections


def build_static_skill_doc(
    base_skill_doc: str,
    seed: int,
    staleness_rate: float = 0.0,
) -> str:
    """Build the static ``SKILL.md`` document for arm A1.

    When ``staleness_rate > 0.0``, deterministically injects realistic drifted
    operational guidance sections based on a seeded RNG compared against
    ``staleness_rate``. The resulting document is static for the entire episode
    and is never updated mid-episode.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(f"seed must be an int, got {type(seed).__name__}")
    if (
        isinstance(staleness_rate, bool)
        or not isinstance(staleness_rate, (int, float))
        or math.isnan(float(staleness_rate))
        or not (0.0 <= float(staleness_rate) <= 1.0)
    ):
        raise ValueError(
            f"staleness_rate must be in [0.0, 1.0], got {staleness_rate!r}"
        )

    rate = float(staleness_rate)
    if rate == 0.0:
        return base_skill_doc

    selected_sections = [
        section
        for draw, section in _build_stale_guidance_candidates(seed)
        if draw < rate
    ]
    if not selected_sections:
        return base_skill_doc

    base_clean = base_skill_doc.rstrip()
    appendix = "## Operational Runbook Notes\n\n" + "\n\n".join(selected_sections)
    if not base_clean:
        return appendix
    return f"{base_clean}\n\n{appendix}\n"


def format_daemon_log_line(event: TraceEvent) -> str:
    """Render a realistic terse daemon log line for A2/A3 raw micro-traces.

    Omits internal ``TraceEventKind`` enum names (e.g., ``CONFIG_SHADOWED``,
    ``ERROR_MASKED``, ``WORKER_MUTATION``, ``LOCK_EPOCH``) and English fix-hint
    messages; emits only timestamp, sequence, step, event id, subsystem, and
    canonical sorted ``key=value`` runtime telemetry fields.
    """
    parts: list[str] = [
        f"ts={event.logical_ts}",
        f"seq={event.seq}",
        f"step={event.step_index}",
        f"id={event.event_id}",
        f"sub={event.subsystem}",
    ]
    for key in sorted(event.payload):
        val = event.payload[key]
        encoded = json.dumps(val, sort_keys=True, separators=(",", ":"))
        parts.append(f"{key}={encoded}")
    return " ".join(parts)


def build_raw_micro_trace(cumulative_events: Sequence[TraceEvent]) -> tuple[str, ...]:
    """Return full cumulative unfiltered terse daemon log lines for A2/A3."""
    return tuple(format_daemon_log_line(event) for event in cumulative_events)


def build_structured_stream(step_events: Sequence[TraceEvent]) -> tuple[TraceEvent, ...]:
    """Return incremental structured ``TraceEvent`` chunk from only the latest step for A4."""
    return tuple(step_events)


def build_observation_view(
    *,
    arm: ObservationArm,
    step_index: int,
    max_steps: int,
    task: TaskPrompt,
    last_command: ActionCommand | None,
    last_exit_code: int,
    stdout: str,
    stderr: str,
    step_events: Sequence[TraceEvent],
    cumulative_events: Sequence[TraceEvent],
    static_skill_doc: str | None = None,
    done: bool = False,
    available_commands: Sequence[ActionCommand] | None = None,
) -> ObservationView:
    """Build a strictly isolated ``ObservationView`` for the requested ablation arm.

    Arm isolation guarantees:
    - ``A0_TURN_SNAPSHOT``: ONLY ``turn_snapshot``; ``static_skill_doc=None``,
      ``raw_micro_trace=()``, ``structured_stream=()``.
    - ``A1_STATIC_SKILL``: ``turn_snapshot`` + ``static_skill_doc``;
      ``raw_micro_trace=()``, ``structured_stream=()``.
    - ``A2_RAW_MICRO_TRACE``: ``turn_snapshot`` + cumulative ``raw_micro_trace``;
      ``static_skill_doc=None``, ``structured_stream=()``.
    - ``A3_NAIVE_ENTROPY``: ``turn_snapshot`` + cumulative ``raw_micro_trace``;
      ``static_skill_doc=None``, ``structured_stream=()``.
    - ``A4_STRUCTURED_STREAM``: ``turn_snapshot`` + incremental ``structured_stream``;
      ``static_skill_doc=None``, ``raw_micro_trace=()``.
    """
    if not isinstance(arm, ObservationArm):
        raise TypeError(f"arm must be an ObservationArm, got {type(arm).__name__}")

    turn_snapshot = build_turn_snapshot(stdout, stderr)
    commands = (
        tuple(available_commands)
        if available_commands is not None
        else tuple(ActionCommand)
    )

    view_skill_doc: str | None = None
    view_raw_trace: tuple[str, ...] = ()
    view_structured_stream: tuple[TraceEvent, ...] = ()

    if arm == ObservationArm.A0_TURN_SNAPSHOT:
        pass
    elif arm == ObservationArm.A1_STATIC_SKILL:
        view_skill_doc = static_skill_doc
    elif arm in (ObservationArm.A2_RAW_MICRO_TRACE, ObservationArm.A3_NAIVE_ENTROPY):
        view_raw_trace = build_raw_micro_trace(cumulative_events)
    elif arm == ObservationArm.A4_STRUCTURED_STREAM:
        view_structured_stream = build_structured_stream(step_events)
    else:  # pragma: no cover - exhaustive guard for future enum additions
        raise ValueError(f"Unsupported ObservationArm: {arm!r}")

    return ObservationView(
        arm=arm,
        step_index=step_index,
        max_steps=max_steps,
        task=task,
        last_command=last_command,
        last_exit_code=last_exit_code,
        turn_snapshot=turn_snapshot,
        static_skill_doc=view_skill_doc,
        raw_micro_trace=view_raw_trace,
        structured_stream=view_structured_stream,
        available_commands=commands,
        done=done,
    )


__all__ = [
    "build_observation_view",
    "build_raw_micro_trace",
    "build_static_skill_doc",
    "build_structured_stream",
    "build_turn_snapshot",
    "format_daemon_log_line",
]
