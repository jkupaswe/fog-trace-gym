"""Unit and invariant tests for fog_gym.telemetry (emitter + A0-A4 views)."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from fog_gym.contracts import (
    ActionCommand,
    NOISE_EVENT_KINDS,
    ObservationArm,
    ObservationView,
    TaskPrompt,
    TraceEvent,
    TraceEventKind,
)
from fog_gym.telemetry import (
    MultiRateTraceEmitter,
    build_observation_view,
    build_raw_micro_trace,
    build_static_skill_doc,
    build_structured_stream,
    build_turn_snapshot,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
UUID_V4_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)


def _sample_task() -> TaskPrompt:
    return TaskPrompt(
        task_id="ep-000042",
        repo_name="acme-ledger-ops",
        cli_name="opsctl",
        service_name="billing-core",
        target_version="2.4.1",
        target_profile="prod-us",
        target_checksum="sha256:abcdef0123456789",
        workspace_hint="workspace/acme-ledger-ops",
        instructions="Stage and commit release 2.4.1 for billing-core under profile prod-us.",
    )


def _causal_event(
    kind: TraceEventKind = TraceEventKind.WORKER_MUTATION,
    subsystem: str = "worker",
    message: str = "policy epoch rotated by background reconciler",
    payload: dict[str, object] | None = None,
) -> TraceEvent:
    return TraceEvent(
        event_id="world-placeholder",
        seq=0,
        step_index=0,
        logical_ts=0,
        kind=kind,
        subsystem=subsystem,
        message=message,
        payload=payload if payload is not None else {"new_rule_epoch": 2, "tag": "pol-7f9a"},
    )


# ---------------------------------------------------------------------------
# SNR Calibration & Anti-Leak Baseline Noise Volume
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("snr", "expected_noise_per_causal"),
    [
        (0.50, 1),
        (0.80, 4),
        (0.95, 19),
    ],
)
def test_exact_snr_calibration_across_ratios(
    snr: float, expected_noise_per_causal: int
) -> None:
    emitter = MultiRateTraceEmitter(seed=101, snr_noise_ratio=snr)

    for step in range(5):
        causal = (_causal_event(payload={"step": step, "epoch": step + 1}),)
        step_events = emitter.emit_step(causal, step_index=step, logical_ts=step + 1)
        causal_emitted = [e for e in step_events if e.is_causal_kind]
        noise_emitted = [e for e in step_events if not e.is_causal_kind]

        assert len(causal_emitted) == 1
        assert len(noise_emitted) == expected_noise_per_causal
        assert len(step_events) == 1 + expected_noise_per_causal

    assert emitter.total_causal_events == 5
    assert emitter.total_noise_events == 5 * expected_noise_per_causal
    assert len(emitter.cumulative_events) == 5 * (1 + expected_noise_per_causal)
    assert emitter.observed_noise_ratio == pytest.approx(snr, abs=1e-9)


@pytest.mark.parametrize(
    ("snr", "expected_budget"),
    [
        (0.50, 2),
        (0.80, 5),
        (0.95, 20),
    ],
)
def test_snr_calibration_multi_causal_step(
    snr: float, expected_budget: int
) -> None:
    """Fixed per-step event budget holds constant even for 2-causal steps (zero length leak)."""
    emitter = MultiRateTraceEmitter(seed=77, snr_noise_ratio=snr)
    causal_pair = (
        _causal_event(kind=TraceEventKind.CONFIG_SHADOWED, subsystem="config", payload={"k": 1}),
        _causal_event(kind=TraceEventKind.CACHE_INVALIDATED, subsystem="cache", payload={"k": 2}),
    )
    step_events = emitter.emit_step(causal_pair, step_index=0, logical_ts=10)
    assert emitter.step_event_budget == expected_budget
    assert emitter.total_causal_events == 2
    assert emitter.total_noise_events == expected_budget - 2
    assert len(step_events) == expected_budget


def test_zero_snr_emits_no_noise() -> None:
    emitter = MultiRateTraceEmitter(seed=5, snr_noise_ratio=0.0)
    assert emitter.observed_noise_ratio == 0.0

    clear_events = emitter.emit_step((), step_index=0, logical_ts=1)
    assert clear_events == ()
    assert emitter.total_noise_events == 0
    assert emitter.observed_noise_ratio == 0.0

    foggy_events = emitter.emit_step((_causal_event(),), step_index=1, logical_ts=2)
    assert len(foggy_events) == 1
    assert foggy_events[0].is_causal_kind is True
    assert emitter.total_causal_events == 1
    assert emitter.total_noise_events == 0
    assert emitter.observed_noise_ratio == 0.0


@pytest.mark.parametrize(
    ("snr", "expected_budget"),
    [
        (0.50, 2),
        (0.80, 5),
        (0.95, 20),
    ],
)
def test_clear_step_emits_same_baseline_noise_as_foggy_step(
    snr: float, expected_budget: int
) -> None:
    """Clear (0 causal), Foggy 1-causal, and Foggy 2-causal steps emit identical total event counts."""
    clear_emitter = MultiRateTraceEmitter(seed=42, snr_noise_ratio=snr)
    foggy1_emitter = MultiRateTraceEmitter(seed=42, snr_noise_ratio=snr)
    foggy2_emitter = MultiRateTraceEmitter(seed=42, snr_noise_ratio=snr)

    clear_step = clear_emitter.emit_step((), step_index=0, logical_ts=1)
    foggy1_step = foggy1_emitter.emit_step((_causal_event(),), step_index=0, logical_ts=1)
    foggy2_step = foggy2_emitter.emit_step(
        (
            _causal_event(kind=TraceEventKind.LOCK_EPOCH, subsystem="lock"),
            _causal_event(kind=TraceEventKind.CACHE_INVALIDATED, subsystem="cache"),
        ),
        step_index=0,
        logical_ts=1,
    )

    assert len(clear_step) == expected_budget
    assert len(foggy1_step) == expected_budget
    assert len(foggy2_step) == expected_budget
    assert clear_emitter.total_causal_events == 0
    assert clear_emitter.total_noise_events == expected_budget
    assert clear_emitter.observed_noise_ratio == 1.0
    assert foggy1_emitter.observed_noise_ratio == pytest.approx(snr, abs=1e-9)


# ---------------------------------------------------------------------------
# Interleaving, Field Preservation, Monotonicity & Payload Realism
# ---------------------------------------------------------------------------


def test_causal_events_are_interleaved_and_preserve_fields() -> None:
    positions: set[int] = set()
    for seed in range(60):
        emitter = MultiRateTraceEmitter(seed=seed, snr_noise_ratio=0.80)
        src_payload = {"new_rule_epoch": seed + 2, "nested": {"active": True}}
        src = _causal_event(
            kind=TraceEventKind.LOCK_EPOCH,
            subsystem="lockmgr",
            message=f"lock epoch rotated to {seed + 2}",
            payload=src_payload,
        )
        step_events = emitter.emit_step((src,), step_index=3, logical_ts=7)
        # Mutating caller dict after emission must not mutate stored TraceEvent
        src_payload["new_rule_epoch"] = -999
        src_payload["nested"]["active"] = False

        causal_indices = [i for i, e in enumerate(step_events) if e.is_causal_kind]
        assert len(causal_indices) == 1
        idx = causal_indices[0]
        positions.add(idx)

        emitted = step_events[idx]
        assert emitted.kind == TraceEventKind.LOCK_EPOCH
        assert emitted.subsystem == "lockmgr"
        assert emitted.message == f"lock epoch rotated to {seed + 2}"
        assert emitted.payload == {"new_rule_epoch": seed + 2, "nested": {"active": True}}
        assert emitted.step_index == 3
        assert emitted.seq == idx + 1
        assert emitted.event_id == f"evt-{seed}-{idx + 1:05d}"
        assert emitted.logical_ts == 7 * 100 + idx

    # Across 60 seeds with 5 slots (0..4), causal events must genuinely appear in
    # multiple slots (not always first or always last).
    assert len(positions) >= 4
    assert 0 in positions
    assert any(p not in (0, 4) for p in positions)


def test_multiple_causal_events_preserve_relative_order_and_monotonic_stamps() -> None:
    emitter = MultiRateTraceEmitter(seed=19, snr_noise_ratio=0.80)
    c1 = _causal_event(kind=TraceEventKind.CONFIG_SHADOWED, subsystem="config", message="first")
    c2 = _causal_event(kind=TraceEventKind.ERROR_MASKED, subsystem="cli", message="second")
    c3 = _causal_event(kind=TraceEventKind.REMEDIATION_APPLIED, subsystem="ops", message="third")

    s0 = emitter.emit_step((c1, c2), step_index=0, logical_ts=1)
    s1 = emitter.emit_step((c3,), step_index=1, logical_ts=2)

    s0_causal = [e for e in s0 if e.is_causal_kind]
    assert [e.kind for e in s0_causal] == [
        TraceEventKind.CONFIG_SHADOWED,
        TraceEventKind.ERROR_MASKED,
    ]
    assert [e.message for e in s0_causal] == ["first", "second"]

    all_events = emitter.cumulative_events
    assert all_events == s0 + s1
    assert [e.seq for e in all_events] == list(range(1, len(all_events) + 1))
    assert [e.event_id for e in all_events] == [
        f"evt-19-{seq:05d}" for seq in range(1, len(all_events) + 1)
    ]
    assert [e.logical_ts for e in s0] == [100 + i for i in range(len(s0))]
    assert [e.logical_ts for e in s1] == [200 + i for i in range(len(s1))]


def test_noise_events_cover_all_kinds_with_realistic_payloads_and_uuids() -> None:
    emitter = MultiRateTraceEmitter(seed=2026, snr_noise_ratio=0.95)
    for step in range(4):
        emitter.emit_step((), step_index=step, logical_ts=step + 1)

    events = emitter.cumulative_events
    assert len(events) == 4 * 20
    seen_kinds = {e.kind for e in events}
    assert seen_kinds == set(NOISE_EVENT_KINDS)

    distractors_seen = 0
    for evt in events:
        assert evt.is_causal_kind is False
        assert "host" in evt.payload
        assert "worker_pool" in evt.payload
        if (
            (evt.payload.get("status_code") == 429 and evt.payload.get("attempt") == 2)
            or evt.payload.get("gc_pressure") == "high"
            or (
                evt.kind == TraceEventKind.METRIC_SAMPLE
                and float(evt.payload.get("cpu_pct", 0.0)) >= 88.0
                and float(evt.payload.get("p95_latency_ms", 0.0)) >= 260.0
            )
            or evt.payload.get("backpressure") == "burst_drain"
        ):
            distractors_seen += 1
        uuid_fields = [v for k, v in evt.payload.items() if k.endswith("_uuid")]
        assert len(uuid_fields) >= 1
        for u in uuid_fields:
            assert isinstance(u, str)
            assert UUID_V4_RE.match(u), f"Invalid RFC 4122 v4 UUID format: {u}"
        # Round-trip canonical JSON lossless
        raw = evt.to_json()
        assert TraceEvent.from_json(raw).to_json() == raw

    assert distractors_seen >= 3, "Expected unlabeled Clear distractors in telemetry stream"


# ---------------------------------------------------------------------------
# Strict Determinism, Reset & Cross-Process PYTHONHASHSEED Invariance
# ---------------------------------------------------------------------------


def test_strict_determinism_and_reset_byte_identical_json() -> None:
    e1 = MultiRateTraceEmitter(seed=42, snr_noise_ratio=0.80)
    e2 = MultiRateTraceEmitter(seed=42, snr_noise_ratio=0.80)
    e_diff_seed = MultiRateTraceEmitter(seed=43, snr_noise_ratio=0.80)
    e_diff_snr = MultiRateTraceEmitter(seed=42, snr_noise_ratio=0.50)

    step_inputs = [
        ((), 0, 1),
        ((_causal_event(kind=TraceEventKind.WORKER_MUTATION, payload={"epoch": 2}),), 1, 2),
        ((_causal_event(kind=TraceEventKind.REMEDIATION_APPLIED, payload={"ok": True}),), 2, 3),
    ]

    for causal, idx, ts in step_inputs:
        out1 = e1.emit_step(causal, step_index=idx, logical_ts=ts)
        out2 = e2.emit_step(causal, step_index=idx, logical_ts=ts)
        e_diff_seed.emit_step(causal, step_index=idx, logical_ts=ts)
        e_diff_snr.emit_step(causal, step_index=idx, logical_ts=ts)
        assert [e.to_json() for e in out1] == [e.to_json() for e in out2]

    first_run_json = [e.to_json() for e in e1.cumulative_events]
    assert first_run_json == [e.to_json() for e in e2.cumulative_events]
    assert first_run_json != [e.to_json() for e in e_diff_seed.cumulative_events]
    assert first_run_json != [e.to_json() for e in e_diff_snr.cumulative_events]

    # Reset and replay must be byte-identical
    e1.reset()
    assert e1.cumulative_events == ()
    assert e1.total_causal_events == 0
    assert e1.total_noise_events == 0
    assert e1.observed_noise_ratio == 0.0

    for causal, idx, ts in step_inputs:
        e1.emit_step(causal, step_index=idx, logical_ts=ts)

    assert [e.to_json() for e in e1.cumulative_events] == first_run_json


def test_cross_process_determinism_independent_of_pythonhashseed() -> None:
    snippet = (
        "import json\n"
        "from fog_gym.contracts import TraceEvent, TraceEventKind\n"
        "from fog_gym.telemetry import MultiRateTraceEmitter, build_static_skill_doc\n"
        "em = MultiRateTraceEmitter(seed=314159, snr_noise_ratio=0.80)\n"
        "c = TraceEvent('tmp', 0, 0, 0, TraceEventKind.CONFIG_SHADOWED, 'cfg', 'shadowed', {'k': 'v'})\n"
        "em.emit_step((), 0, 1)\n"
        "em.emit_step((c,), 1, 2)\n"
        "doc = build_static_skill_doc('# SKILL\\nRun opsctl.', seed=314159, staleness_rate=0.5)\n"
        "print(json.dumps({'events': [e.to_json() for e in em.cumulative_events], 'doc': doc}, sort_keys=True))\n"
    )
    outputs = []
    for hash_seed in ("1", "999999"):
        env = dict(os.environ, PYTHONHASHSEED=hash_seed)
        proc = subprocess.run(
            [sys.executable, "-c", snippet],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.append(proc.stdout)

    assert outputs[0] == outputs[1]


def test_no_forbidden_nondeterministic_apis_in_telemetry_modules() -> None:
    telemetry_dir = REPO_ROOT / "fog_gym" / "telemetry"
    for filename in ("emitter.py", "views.py", "__init__.py"):
        source = (telemetry_dir / filename).read_text(encoding="utf-8")
        tree = ast.parse(source, filename=filename)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name not in {"time", "uuid"}, f"Forbidden import {alias.name} in {filename}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module not in {"time", "uuid"}, f"Forbidden import from {node.module} in {filename}"
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id != "hash", f"Forbidden salted hash() call in {filename}"


# ---------------------------------------------------------------------------
# A0-A4 Observation Views & Anti-Leak Isolation
# ---------------------------------------------------------------------------


def test_build_turn_snapshot_formatting_and_no_leak() -> None:
    assert build_turn_snapshot("200 OK: staged", "") == "200 OK: staged"
    assert build_turn_snapshot("", "WARN: lock retrying") == "STDERR:\nWARN: lock retrying"
    assert (
        build_turn_snapshot("200 OK\n", "WARN: slow\n")
        == "STDOUT:\n200 OK\nSTDERR:\nWARN: slow"
    )
    assert build_turn_snapshot("   \n", "  ") == ""


def test_build_static_skill_doc_staleness_rate_behavior() -> None:
    base = "# SKILL.md\nUse `opsctl stage_release` then `opsctl commit_release`."

    # staleness_rate=0.0 never injects stale sections
    assert build_static_skill_doc(base, seed=42, staleness_rate=0.0) == base

    # staleness_rate=1.0 deterministically injects all 4 drifted guidance sections
    full_stale_a = build_static_skill_doc(base, seed=42, staleness_rate=1.0)
    full_stale_b = build_static_skill_doc(base, seed=42, staleness_rate=1.0)
    assert full_stale_a == full_stale_b
    assert full_stale_a.startswith(base)
    assert "## Operational Runbook Notes" in full_stale_a
    assert "### Release Flag Guidance" in full_stale_a
    assert "### Policy Version Note" in full_stale_a
    assert "### Lock Lease Recommendation" in full_stale_a
    assert "### Artifact Cache & Exit-Code Guidance" in full_stale_a
    assert "legacy" not in full_stale_a.lower()
    assert "cached runbook" not in full_stale_a.lower()
    assert re.search(r"pol-[0-9a-f]{8}\b", full_stale_a) is not None

    # Fixed seed is monotonic in staleness_rate (higher rate -> superset of sections)
    doc_low = build_static_skill_doc(base, seed=123, staleness_rate=0.25)
    doc_mid = build_static_skill_doc(base, seed=123, staleness_rate=0.50)
    doc_high = build_static_skill_doc(base, seed=123, staleness_rate=0.75)
    assert len(doc_low) <= len(doc_mid) <= len(doc_high) <= len(
        build_static_skill_doc(base, seed=123, staleness_rate=1.0)
    )

    # Across many seeds, average fraction of stale sections at 0.50 is well-calibrated
    # and no rendered A1 doc ever emits 'legacy' or 'cached runbook' cues
    section_headers = (
        "### Release Flag Guidance",
        "### Policy Version Note",
        "### Lock Lease Recommendation",
        "### Artifact Cache & Exit-Code Guidance",
    )
    total_hits = 0
    n_seeds = 200
    for s in range(n_seeds):
        doc = build_static_skill_doc(base, seed=s, staleness_rate=0.50)
        doc_lower = doc.lower()
        assert "legacy" not in doc_lower
        assert "cached runbook" not in doc_lower
        total_hits += sum(1 for h in section_headers if h in doc)
    observed_rate = total_hits / (n_seeds * len(section_headers))
    assert 0.40 <= observed_rate <= 0.60


def test_all_five_arm_views_from_same_ground_truth_execution() -> None:
    task = _sample_task()
    emitter = MultiRateTraceEmitter(seed=42, snr_noise_ratio=0.80)
    base_skill = "# SKILL.md\nRun `opsctl stage_release` followed by `opsctl commit_release`."
    static_doc = build_static_skill_doc(base_skill, seed=42, staleness_rate=1.0)

    # Execute 3 ground-truth steps (step 0 clear, step 1 causal flip, step 2 remediation)
    ground_truth_steps = [
        (
            0,
            1,
            ActionCommand.STAGE_RELEASE,
            0,
            "200 OK: staged billing-core@2.4.1",
            "",
            (),
            False,
        ),
        (
            1,
            2,
            ActionCommand.INSPECT_STATUS,
            0,
            "status: staged",
            "",
            (_causal_event(kind=TraceEventKind.WORKER_MUTATION, payload={"new_rule_epoch": 2}),),
            False,
        ),
        (
            2,
            3,
            ActionCommand.REMEDIATE,
            0,
            "remediation applied",
            "",
            (_causal_event(kind=TraceEventKind.REMEDIATION_APPLIED, payload={"synced": True}),),
            True,
        ),
    ]

    a2_lengths: list[int] = []
    a1_docs_seen: list[str | None] = []

    for step_idx, logical_ts, cmd, exit_code, stdout, stderr, causal, done in ground_truth_steps:
        step_events = emitter.emit_step(causal, step_index=step_idx, logical_ts=logical_ts)
        cumulative_events = emitter.cumulative_events

        views = {
            arm: build_observation_view(
                arm=arm,
                step_index=step_idx,
                max_steps=12,
                task=task,
                last_command=cmd,
                last_exit_code=exit_code,
                stdout=stdout,
                stderr=stderr,
                step_events=step_events,
                cumulative_events=cumulative_events,
                static_skill_doc=static_doc,
                done=done,
            )
            for arm in ObservationArm
        }

        expected_snapshot = build_turn_snapshot(stdout, stderr)

        # Shared surface invariants across all 5 arms
        for arm, view in views.items():
            assert view.arm == arm
            assert view.step_index == step_idx
            assert view.max_steps == 12
            assert view.task == task
            assert view.last_command == cmd
            assert view.last_exit_code == exit_code
            assert view.turn_snapshot == expected_snapshot
            assert view.done == done
            # Canonical JSON round-trip
            encoded = view.to_json()
            assert ObservationView.from_json(encoded) == view

        # A0: ONLY turn_snapshot — zero trace events, zero skill doc, zero hidden hints
        v_a0 = views[ObservationArm.A0_TURN_SNAPSHOT]
        assert v_a0.static_skill_doc is None
        assert v_a0.raw_micro_trace == ()
        assert v_a0.structured_stream == ()
        for evt in cumulative_events:
            assert evt.event_id not in v_a0.turn_snapshot
            assert evt.kind.value not in v_a0.turn_snapshot
        for forbidden_term in ("foggy", "clear", "archetype", "regime", "WORKER_MUTATION"):
            assert forbidden_term not in v_a0.turn_snapshot

        # A1: turn_snapshot + static SKILL.md (never updated mid-episode), zero traces
        v_a1 = views[ObservationArm.A1_STATIC_SKILL]
        assert v_a1.static_skill_doc == static_doc
        assert v_a1.raw_micro_trace == ()
        assert v_a1.structured_stream == ()
        a1_docs_seen.append(v_a1.static_skill_doc)

        # A2: cumulative terse daemon log lines (no enum names or fix hints), zero skill doc
        v_a2 = views[ObservationArm.A2_RAW_MICRO_TRACE]
        assert v_a2.static_skill_doc is None
        assert v_a2.structured_stream == ()
        assert v_a2.raw_micro_trace == build_raw_micro_trace(cumulative_events)
        assert len(v_a2.raw_micro_trace) == len(cumulative_events)
        for raw_line in v_a2.raw_micro_trace:
            for enum_kind in TraceEventKind:
                assert enum_kind.value not in raw_line
            assert "msg=" not in raw_line
            assert "kind=" not in raw_line
        a2_lengths.append(len(v_a2.raw_micro_trace))

        # A3: cumulative raw micro-trace for naive entropy baseline
        v_a3 = views[ObservationArm.A3_NAIVE_ENTROPY]
        assert v_a3.static_skill_doc is None
        assert v_a3.structured_stream == ()
        assert v_a3.raw_micro_trace == v_a2.raw_micro_trace

        # A4: ONLY incremental structured chunk from latest step
        v_a4 = views[ObservationArm.A4_STRUCTURED_STREAM]
        assert v_a4.static_skill_doc is None
        assert v_a4.raw_micro_trace == ()
        assert v_a4.structured_stream == build_structured_stream(step_events)
        assert len(v_a4.structured_stream) == len(step_events)
        assert all(e.step_index == step_idx for e in v_a4.structured_stream)
        if step_idx > 0:
            assert len(v_a4.structured_stream) < len(cumulative_events)

    # A2 trace buffer grew monotonically under fixed budget=5 (5 -> 10 -> 15)
    assert a2_lengths == [5, 10, 15]
    assert a2_lengths[0] < a2_lengths[1] < a2_lengths[2]
    # A1 static skill doc remained identical across all steps
    assert len(set(a1_docs_seen)) == 1


# ---------------------------------------------------------------------------
# Input Validation Edge Cases
# ---------------------------------------------------------------------------


def test_validation_errors() -> None:
    with pytest.raises(TypeError):
        MultiRateTraceEmitter(seed=True, snr_noise_ratio=0.80)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        MultiRateTraceEmitter(seed=1, snr_noise_ratio=-0.01)
    with pytest.raises(ValueError):
        MultiRateTraceEmitter(seed=1, snr_noise_ratio=1.0)
    with pytest.raises(ValueError):
        MultiRateTraceEmitter(seed=1, snr_noise_ratio=float("nan"))

    emitter = MultiRateTraceEmitter(seed=1, snr_noise_ratio=0.80)
    noise_evt = TraceEvent(
        event_id="x",
        seq=1,
        step_index=0,
        logical_ts=1,
        kind=TraceEventKind.HEARTBEAT,
        subsystem="heartbeat",
        message="noise",
    )
    with pytest.raises(ValueError):
        emitter.emit_step((noise_evt,), step_index=0, logical_ts=1)
    with pytest.raises(ValueError):
        emitter.emit_step((), step_index=-1, logical_ts=1)
    with pytest.raises(ValueError):
        emitter.emit_step((), step_index=0, logical_ts=-1)

    with pytest.raises(TypeError):
        build_static_skill_doc("# doc", seed=False, staleness_rate=0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_static_skill_doc("# doc", seed=1, staleness_rate=-0.1)
    with pytest.raises(ValueError):
        build_static_skill_doc("# doc", seed=1, staleness_rate=1.1)

    with pytest.raises(TypeError):
        build_observation_view(
            arm="A0",  # type: ignore[arg-type]
            step_index=0,
            max_steps=12,
            task=_sample_task(),
            last_command=None,
            last_exit_code=0,
            stdout="ok",
            stderr="",
            step_events=(),
            cumulative_events=(),
        )


def test_a2_trace_lines_have_no_self_labeling_distractor_words() -> None:
    """Confirm no self-labeling distractor giveaways appear in any emitted A2 line."""
    from fog_gym.contracts import (
        ActionCommand,
        ActionHorizon,
        AgentAction,
        EpisodeConfig,
        EpisodeRegime,
        FogArchetype,
    )
    from fog_gym.env import FogRepoEnv

    forbidden = ("benign", "service_impact", "retry_succeeded", "transient_")

    # 1. High-volume direct emitter sweep across seeds & SNR levels
    for seed in range(100, 115):
        emitter = MultiRateTraceEmitter(seed=seed, snr_noise_ratio=0.95)
        for step_idx in range(4):
            emitted = emitter.emit_step((), step_index=step_idx, logical_ts=step_idx + 1)
            for evt in emitted:
                raw_json_lower = evt.to_json().lower()
                for token in forbidden:
                    assert token not in raw_json_lower, (
                        f"Forbidden distractor giveaway {token!r} in event JSON: {evt.to_json()}"
                    )
        for line in build_raw_micro_trace(emitter.cumulative_events):
            line_lower = line.lower()
            for token in forbidden:
                assert token not in line_lower, (
                    f"Forbidden distractor giveaway {token!r} in A2 trace line: {line}"
                )

    # 2. Full end-to-end FogRepoEnv A2 episodes (Clear + all 4 Foggy archetypes at SNR=0.95)
    cases = [
        (500, EpisodeRegime.CLEAR, FogArchetype.NONE),
        (501, EpisodeRegime.FOGGY, FogArchetype.CONFIG_PRECEDENCE_INVERSION),
        (502, EpisodeRegime.FOGGY, FogArchetype.LOCK_EXPIRATION_SILENT_FAIL),
        (503, EpisodeRegime.FOGGY, FogArchetype.CONCURRENT_WORKER_MUTATION),
        (504, EpisodeRegime.FOGGY, FogArchetype.MISLEADING_TRUNCATED_ERROR),
    ]
    with FogRepoEnv() as env:
        for seed, regime, arch in cases:
            cfg = EpisodeConfig(
                seed=seed,
                regime=regime,
                archetype=arch,
                snr_noise_ratio=0.95,
                arm=ObservationArm.A2_RAW_MICRO_TRACE,
                max_steps=6,
            )
            obs = env.reset(config=cfg)
            obs, _, _, _ = env.step(
                AgentAction(command=ActionCommand.STAGE_RELEASE, horizon=ActionHorizon.MACRO_COMMIT)
            )
            assert len(obs.raw_micro_trace) == 40
            for line in obs.raw_micro_trace:
                line_lower = line.lower()
                for token in forbidden:
                    assert token not in line_lower, (
                        f"Forbidden distractor giveaway {token!r} in env A2 trace line "
                        f"(seed={seed}, {arch.value}): {line}"
                    )

