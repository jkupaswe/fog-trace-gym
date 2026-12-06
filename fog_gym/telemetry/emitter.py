"""Deterministic multi-rate micro-trace telemetry emitter for fog-trace-gym.

Produces reproducible, SNR-calibrated telemetry streams that interleave sparse
causal state-flip events with realistic aleatoric enterprise noise events.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections.abc import Sequence
from typing import Any

from fog_gym.contracts import NOISE_EVENT_KINDS, TraceEvent, TraceEventKind

# Canonical sorted ordering avoids any PYTHONHASHSEED dependence when sampling
# from the frozenset NOISE_EVENT_KINDS.
_ORDERED_NOISE_KINDS: tuple[TraceEventKind, ...] = tuple(
    sorted(NOISE_EVENT_KINDS, key=lambda kind: kind.value)
)

_REGIONS: tuple[str, ...] = (
    "us-east-1",
    "us-west-2",
    "eu-central-1",
    "ap-northeast-1",
)

_WORKER_POOLS: tuple[str, ...] = (
    "pool-ingest",
    "pool-reconcile",
    "pool-dispatch",
    "pool-audit",
    "pool-cache",
)

_BENIGN_DISTRACTOR_POOLS: tuple[str, ...] = (
    "pool-archive",
    "pool-analytics",
    "pool-telemetry-sink",
)

_DISTRACTOR_RATE: float = 0.20


def _deterministic_uuid4(rng: random.Random) -> str:
    """Return a deterministic RFC 4122 version-4 formatted UUID from a seeded RNG."""
    raw = bytearray(rng.randbytes(16))
    raw[6] = (raw[6] & 0x0F) | 0x40  # RFC 4122 version 4
    raw[8] = (raw[8] & 0x3F) | 0x80  # RFC 4122 variant 1
    hex_str = raw.hex()
    return f"{hex_str[0:8]}-{hex_str[8:12]}-{hex_str[12:16]}-{hex_str[16:20]}-{hex_str[20:32]}"


class MultiRateTraceEmitter:
    """Deterministic SNR-calibrated telemetry emitter.

    Interleaves sparse causal state-flip events from the world with calibrated
    volumes of aleatoric enterprise telemetry noise (heartbeats, metric samples,
    GC ticks, UUID trace spans, and health pings), including occasional benign
    infrastructure distractors (e.g., elevated GC pause, high CPU spike, or
    transient 429 retry on unrelated archive pools) across both Clear and Foggy
    episodes.

    Invariants:
    - 100% deterministic from ``(seed, snr_noise_ratio)`` via ``hashlib.sha256``
      and ``random.Random`` (zero wall-clock calls, zero ``uuid.uuid4()``,
      zero salted ``hash()``).
    - Zero trace-volume side-channel: uses a fixed per-step total event budget
      ``step_budget = round(1 / (1 - snr_noise_ratio))`` (``2 / 5 / 20`` for
      ``0.50 / 0.80 / 0.95``), emitting ``n_noise = max(0, step_budget - n_causal)``
      so Clear (0 causal) and Foggy (1- or 2-causal) steps emit identical total
      event counts.
    """

    def __init__(self, seed: int, snr_noise_ratio: float = 0.80) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"seed must be an int, got {type(seed).__name__}")
        if (
            isinstance(snr_noise_ratio, bool)
            or not isinstance(snr_noise_ratio, (int, float))
            or math.isnan(float(snr_noise_ratio))
            or not (0.0 <= float(snr_noise_ratio) < 1.0)
        ):
            raise ValueError(
                f"snr_noise_ratio must be in [0.0, 1.0), got {snr_noise_ratio!r}"
            )

        self._seed: int = seed
        snr_val = float(snr_noise_ratio)
        self._snr_noise_ratio: float = 0.0 if snr_val == 0.0 else snr_val
        self._rng: random.Random = self._create_rng()
        self._seq: int = 0
        self._cumulative_events: list[TraceEvent] = []
        self._total_causal: int = 0
        self._total_noise: int = 0

    def _create_rng(self) -> random.Random:
        digest = hashlib.sha256(
            f"fog-telemetry:{self._seed}:{self._snr_noise_ratio:.6f}".encode("utf-8")
        ).digest()
        return random.Random(digest)

    def reset(self) -> None:
        """Reset sequence counter, cumulative buffer, counters, and RNG cleanly."""
        self._rng = self._create_rng()
        self._seq = 0
        self._cumulative_events = []
        self._total_causal = 0
        self._total_noise = 0

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def snr_noise_ratio(self) -> float:
        return self._snr_noise_ratio

    @property
    def step_event_budget(self) -> int:
        """Fixed per-step total event budget derived strictly from `snr_noise_ratio`."""
        if self._snr_noise_ratio == 0.0:
            return 0
        return max(2, round(1.0 / (1.0 - self._snr_noise_ratio)))

    @property
    def cumulative_events(self) -> tuple[TraceEvent, ...]:
        """All trace events emitted across steps since initialization or reset."""
        return tuple(self._cumulative_events)

    @property
    def total_causal_events(self) -> int:
        """Cumulative count of causal state-flip events emitted."""
        return self._total_causal

    @property
    def total_noise_events(self) -> int:
        """Cumulative count of aleatoric noise events emitted."""
        return self._total_noise

    @property
    def observed_noise_ratio(self) -> float:
        """Observed fraction of emitted events that are aleatoric noise."""
        total = self._total_causal + self._total_noise
        if total == 0:
            return 0.0
        return self._total_noise / total

    def _compute_noise_count(self, n_causal: int) -> int:
        if self._snr_noise_ratio == 0.0:
            return 0
        return max(0, self.step_event_budget - n_causal)

    def _build_noise_event(
        self,
        *,
        event_id: str,
        seq: int,
        step_index: int,
        logical_ts: int,
    ) -> TraceEvent:
        kind = self._rng.choice(_ORDERED_NOISE_KINDS)
        region = self._rng.choice(_REGIONS)
        host = f"node-{region[:2]}-{self._rng.randint(1, 24):02d}.internal"
        worker_pool = self._rng.choice(_WORKER_POOLS)
        is_distractor = self._rng.random() < _DISTRACTOR_RATE

        subsystem: str
        message: str
        payload: dict[str, Any]

        if kind == TraceEventKind.HEARTBEAT:
            subsystem = "heartbeat"
            if is_distractor:
                distractor_pool = self._rng.choice(_BENIGN_DISTRACTOR_POOLS)
                message = f"worker heartbeat queue drain on {distractor_pool} ({host})"
                payload = {
                    "host": host,
                    "worker_pool": distractor_pool,
                    "heartbeat_uuid": _deterministic_uuid4(self._rng),
                    "uptime_ticks": logical_ts + self._rng.randint(100, 9999),
                    "queue_depth": self._rng.randint(110, 180),
                    "backpressure": "burst_drain",
                    "logical_ts": logical_ts,
                }
            else:
                message = f"worker heartbeat ack from {host}"
                payload = {
                    "host": host,
                    "worker_pool": worker_pool,
                    "heartbeat_uuid": _deterministic_uuid4(self._rng),
                    "uptime_ticks": logical_ts + self._rng.randint(100, 9999),
                    "queue_depth": self._rng.randint(0, 16),
                    "logical_ts": logical_ts,
                }
        elif kind == TraceEventKind.METRIC_SAMPLE:
            subsystem = "metrics"
            if is_distractor:
                distractor_pool = self._rng.choice(_BENIGN_DISTRACTOR_POOLS)
                message = f"telemetry metric sample spike on {distractor_pool} ({host})"
                payload = {
                    "host": host,
                    "worker_pool": distractor_pool,
                    "sample_uuid": _deterministic_uuid4(self._rng),
                    "cpu_pct": round(self._rng.uniform(88.0, 96.0), 2),
                    "mem_mb": self._rng.randint(2048, 6144),
                    "p95_latency_ms": round(self._rng.uniform(260.0, 420.0), 2),
                    "logical_ts": logical_ts,
                }
            else:
                message = f"telemetry metric sample collected on {host}"
                payload = {
                    "host": host,
                    "worker_pool": worker_pool,
                    "sample_uuid": _deterministic_uuid4(self._rng),
                    "cpu_pct": round(self._rng.uniform(4.5, 68.5), 2),
                    "mem_mb": self._rng.randint(256, 4096),
                    "p95_latency_ms": round(self._rng.uniform(2.1, 48.9), 2),
                    "logical_ts": logical_ts,
                }
        elif kind == TraceEventKind.GC_TICK:
            subsystem = "runtime"
            if is_distractor:
                distractor_pool = self._rng.choice(_BENIGN_DISTRACTOR_POOLS)
                message = f"gc pause cycle completed on {distractor_pool} ({host})"
                payload = {
                    "host": host,
                    "worker_pool": distractor_pool,
                    "cycle_uuid": _deterministic_uuid4(self._rng),
                    "gc_gen": 2,
                    "pause_ms": round(self._rng.uniform(110.0, 240.0), 2),
                    "reclaimed_kb": self._rng.randint(8192, 65536),
                    "gc_pressure": "high",
                    "logical_ts": logical_ts,
                }
            else:
                message = f"garbage collection cycle completed on {host}"
                payload = {
                    "host": host,
                    "worker_pool": worker_pool,
                    "cycle_uuid": _deterministic_uuid4(self._rng),
                    "gc_gen": self._rng.choice((0, 1, 2)),
                    "pause_ms": round(self._rng.uniform(0.4, 14.8), 2),
                    "reclaimed_kb": self._rng.randint(64, 8192),
                    "logical_ts": logical_ts,
                }
        elif kind == TraceEventKind.UUID_TRACE:
            subsystem = "tracing"
            message = f"span context propagated across {worker_pool}"
            payload = {
                "host": host,
                "worker_pool": worker_pool,
                "trace_uuid": _deterministic_uuid4(self._rng),
                "span_uuid": _deterministic_uuid4(self._rng),
                "parent_span_uuid": _deterministic_uuid4(self._rng),
                "duration_ms": round(self._rng.uniform(0.8, 32.0), 2),
                "logical_ts": logical_ts,
            }
        else:  # TraceEventKind.HEALTH_PING
            subsystem = "healthcheck"
            if is_distractor:
                distractor_pool = self._rng.choice(_BENIGN_DISTRACTOR_POOLS)
                message = f"health ping 429 response on {distractor_pool} ({host})"
                payload = {
                    "host": host,
                    "region": region,
                    "worker_pool": distractor_pool,
                    "probe_uuid": _deterministic_uuid4(self._rng),
                    "status_code": 429,
                    "attempt": 2,
                    "rtt_ms": round(self._rng.uniform(22.0, 95.0), 2),
                    "logical_ts": logical_ts,
                }
            else:
                message = f"liveness health ping 200 OK on {host}"
                payload = {
                    "host": host,
                    "region": region,
                    "worker_pool": worker_pool,
                    "probe_uuid": _deterministic_uuid4(self._rng),
                    "status_code": 200,
                    "rtt_ms": round(self._rng.uniform(0.5, 19.5), 2),
                    "logical_ts": logical_ts,
                }

        return TraceEvent(
            event_id=event_id,
            seq=seq,
            step_index=step_index,
            logical_ts=logical_ts,
            kind=kind,
            subsystem=subsystem,
            message=message,
            payload=payload,
        )

    def emit_step(
        self,
        causal_events: Sequence[TraceEvent],
        step_index: int,
        logical_ts: int,
    ) -> tuple[TraceEvent, ...]:
        """Emit one step's interleaved causal and aleatoric noise events.

        Args:
            causal_events: Sparse causal state-flip events from the world step.
            step_index: Non-negative episode step index.
            logical_ts: Non-negative base logical timestamp for this step.

        Returns:
            Tuple of re-stamped ``TraceEvent`` objects emitted during this step.
        """
        if isinstance(step_index, bool) or not isinstance(step_index, int) or step_index < 0:
            raise ValueError(f"step_index must be a non-negative int, got {step_index!r}")
        if isinstance(logical_ts, bool) or not isinstance(logical_ts, int) or logical_ts < 0:
            raise ValueError(f"logical_ts must be a non-negative int, got {logical_ts!r}")

        causal_list = tuple(causal_events)
        for evt in causal_list:
            if not isinstance(evt, TraceEvent):
                raise TypeError(f"Expected TraceEvent in causal_events, got {type(evt).__name__}")
            if not evt.is_causal_kind:
                raise ValueError(
                    f"causal_events must contain only causal TraceEventKind values, got {evt.kind.value}"
                )

        n_causal = len(causal_list)
        n_noise = self._compute_noise_count(n_causal)
        total_step_events = n_causal + n_noise

        if total_step_events == 0:
            return ()

        # Uniformly choose positions for causal events while preserving their
        # relative chronological order within the step.
        causal_positions = frozenset(self._rng.sample(range(total_step_events), n_causal))

        step_events: list[TraceEvent] = []
        causal_iter = iter(causal_list)

        for offset in range(total_step_events):
            self._seq += 1
            seq = self._seq
            event_id = f"evt-{self._seed}-{seq:05d}"
            sub_ts = logical_ts * 100 + offset

            if offset in causal_positions:
                src = next(causal_iter)
                stamped = TraceEvent(
                    event_id=event_id,
                    seq=seq,
                    step_index=step_index,
                    logical_ts=sub_ts,
                    kind=src.kind,
                    subsystem=src.subsystem,
                    message=src.message,
                    payload=src.payload,
                )
                self._total_causal += 1
            else:
                stamped = self._build_noise_event(
                    event_id=event_id,
                    seq=seq,
                    step_index=step_index,
                    logical_ts=sub_ts,
                )
                self._total_noise += 1

            step_events.append(stamped)

        self._cumulative_events.extend(step_events)
        return tuple(step_events)


__all__ = ["MultiRateTraceEmitter"]
