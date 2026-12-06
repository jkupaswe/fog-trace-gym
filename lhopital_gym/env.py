"""Deterministic continuous rate-of-change streaming environment (`lhopital_gym`).

Isolated sidecar package (zero modifications to `fog_gym/` or `CONTRACTS.sha256`).
Tests local-differential gating as `pending_shards -> 0` and `lease_ttl_s -> 0`
across three balanced regimes with unlabeled numeric telemetry streams:

1. `coupled_drift_fog` (Foggy):
   Both `pending_shards` and `lease_ttl_s` decrease smoothly, but smooth
   deceleration pushes projected completion past remaining TTL unless the agent
   calls `extend_lease` before `commit`.
2. `precondition_spike_clear` (Clear):
   Sharp 1-step drain slowdown while `lease_ttl_s` still has >3x safety margin
   (must NOT trigger `extend_lease`).
3. `oscillating_burst_clear` (Clear):
   Periodic sawtooth drain rates in tight TTL proximity where alternating steps
   look slow individually, but the 3-step EMA clears cleanly before TTL expiry
   (must NOT trigger `extend_lease`).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
import hashlib
import random
from typing import Any


class LHopitalRegime(str, Enum):
    """Balanced 3-regime taxonomy for continuous rate-of-change gating."""

    COUPLED_DRIFT_FOG = "coupled_drift_fog"
    PRECONDITION_SPIKE_CLEAR = "precondition_spike_clear"
    OSCILLATING_BURST_CLEAR = "oscillating_burst_clear"

    @property
    def is_foggy(self) -> bool:
        return self == LHopitalRegime.COUPLED_DRIFT_FOG


class LHopitalAction(str, Enum):
    """Agent actions in the streaming shard-drain environment."""

    ADVANCE = "advance"
    EXTEND_LEASE = "extend_lease"
    COMMIT = "commit"

    @property
    def is_micro_probe(self) -> bool:
        return self == LHopitalAction.EXTEND_LEASE


ALL_REGIMES: tuple[LHopitalRegime, ...] = (
    LHopitalRegime.COUPLED_DRIFT_FOG,
    LHopitalRegime.PRECONDITION_SPIKE_CLEAR,
    LHopitalRegime.OSCILLATING_BURST_CLEAR,
)

_NOISE_POOLS: tuple[str, ...] = (
    "pool-ingest",
    "pool-reconcile",
    "pool-dispatch",
    "pool-analytics",
    "pool-archive",
    "pool-telemetry-sink",
)

_NOISE_REGIONS: tuple[str, ...] = ("us", "eu", "ap")


@dataclass(frozen=True)
class LHopitalRewardWeights:
    """Asymmetric Clear/Foggy confusion-matrix reward weights matching v1 calibration."""

    tp_step_reward: float = 1.25
    remediation_bonus: float = 1.50
    duplicate_extend_penalty: float = -0.50
    tn_step_reward: float = 0.35
    fp_step_penalty: float = -5.00
    fn_step_penalty: float = -0.25
    step_cost: float = -0.05
    terminal_pass_bonus: float = 10.0
    terminal_fail_penalty: float = -10.0
    terminal_fn_crash_penalty: float = -10.0
    terminal_fp_penalty: float = -7.50


DEFAULT_LHOPITAL_WEIGHTS = LHopitalRewardWeights()


@dataclass(frozen=True)
class LHopitalConfig:
    """Deterministic episode specification for `LHopitalStreamEnv`."""

    seed: int
    regime: LHopitalRegime
    snr: float = 0.80
    max_steps: int = 8

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be an int, got {type(self.seed).__name__}")
        if not isinstance(self.regime, LHopitalRegime):
            raise TypeError(f"regime must be LHopitalRegime, got {type(self.regime).__name__}")
        if not (0.0 <= float(self.snr) < 1.0):
            raise ValueError(f"snr must be in [0.0, 1.0), got {self.snr!r}")
        if self.max_steps < 4:
            raise ValueError(f"max_steps must be >= 4, got {self.max_steps}")


@dataclass(frozen=True)
class LHopitalObservation:
    """Agent-visible streaming telemetry observation (zero hidden ground truth)."""

    step_index: int
    max_steps: int
    last_action: LHopitalAction | None
    last_exit_code: int
    last_status: str
    step_trace_lines: tuple[str, ...]
    cumulative_trace_lines: tuple[str, ...]
    done: bool = False


@dataclass(frozen=True)
class LHopitalStepRecord:
    """Per-step execution record for deterministic scoring and auditing."""

    step_index: int
    action: LHopitalAction
    exit_code: int
    stdout: str
    pending_shards_after: int
    lease_ttl_s_after: float
    fog_active_before: bool
    fog_active_after: bool
    confusion_cell: str
    step_reward: float
    step_trace_lines: tuple[str, ...]
    estimated_tokens: int
    rationale: str = ""


@dataclass(frozen=True)
class LHopitalEpisodeSummary:
    """Immutable end-of-episode evaluation record."""

    seed: int
    regime: LHopitalRegime
    is_foggy: bool
    snr: float
    passed: bool
    total_steps: int
    extend_lease_count: int
    episode_confusion_cell: str
    step_confusion_counts: dict[str, int]
    total_reward: float
    failure_reason: str | None
    final_pending_shards: int
    final_lease_ttl_s: float
    total_tokens: int


@dataclass(frozen=True)
class _EpisodeDynamics:
    """Hidden deterministic dynamics drawn per seed (never exposed to agent)."""

    tick_dt_s: float
    initial_shards: int
    initial_ttl_s: float
    # Precomputed per-advance drain schedule when NOT remediated (length >= max_steps + 2)
    unremediated_drains: tuple[int, ...]
    # Drain throughput restored after calling `extend_lease` on Foggy episodes
    remediated_drain_per_tick: int
    lease_extension_s: float


def _derive_rng(namespace: str, *parts: object) -> random.Random:
    joined = "|".join([namespace, *(str(p) for p in parts)])
    digest = hashlib.sha256(joined.encode("utf-8")).digest()
    return random.Random(digest)


def _step_event_budget(snr: float) -> int:
    """Fixed per-step total line budget eliminating Clear/Foggy volume side-channels."""
    if snr <= 0.0:
        return 1
    return max(2, int(round(1.0 / (1.0 - snr))))


def _generate_dynamics(config: LHopitalConfig) -> _EpisodeDynamics:
    """Procedurally generate deterministic shard-drain dynamics for the given regime."""
    rng = _derive_rng(
        "lhopital_dynamics_v1",
        config.seed,
        config.regime.value,
        f"{config.snr:.6f}",
        config.max_steps,
    )
    dt = round(rng.uniform(10.0, 14.0), 1)

    if config.regime == LHopitalRegime.COUPLED_DRIFT_FOG:
        # Smooth deceleration: initial drain looks plausible, then slows smoothly so
        # pending_shards stays > 0 when lease_ttl_s crosses 0 (~tick 5-6) unless extended.
        d1 = rng.randint(135, 165)
        decay = rng.uniform(0.62, 0.70)
        drains: list[int] = []
        cur = float(d1)
        for _ in range(config.max_steps + 2):
            drains.append(max(12, int(round(cur))))
            cur *= decay

        ttl_ticks = rng.uniform(4.7, 5.4)
        initial_ttl_s = round(ttl_ticks * dt, 1)
        # Ensure lease expires while significant shards remain if unremediated:
        # total drained in first 5 ticks is sum(drains[:5]); set initial_shards well above it,
        # yet small enough that extending lease + boosting drain finishes cleanly by step <= 7.
        drained_in_5 = sum(drains[:5])
        extra_backlog = rng.randint(130, 195)
        initial_shards = drained_in_5 + extra_backlog
        # After extend_lease at tick 2..4, remaining shards (~180..320) clear in 1-2 advances.
        remediated_drain = max(210, int(round(initial_shards * 0.45)))
        lease_extension_s = round(6.5 * dt, 1)
        return _EpisodeDynamics(
            tick_dt_s=dt,
            initial_shards=initial_shards,
            initial_ttl_s=initial_ttl_s,
            unremediated_drains=tuple(drains),
            remediated_drain_per_tick=remediated_drain,
            lease_extension_s=lease_extension_s,
        )

    if config.regime == LHopitalRegime.PRECONDITION_SPIKE_CLEAR:
        # Sharp 1-step slowdown while lease_ttl_s has >3x safety margin over completion.
        base_rate = rng.randint(115, 145)
        spike_tick = rng.choice((1, 2))
        spike_rate = max(10, int(round(base_rate * rng.uniform(0.08, 0.16))))
        drains = [base_rate for _ in range(config.max_steps + 2)]
        drains[spike_tick - 1] = spike_rate

        # Total shards clear cleanly in 4 or 5 advances (3-4 normal ticks + 1 spike tick).
        target_normal_ticks = rng.uniform(3.1, 3.6)
        initial_shards = int(round(base_rate * target_normal_ticks)) + spike_rate
        # >3x safety margin on TTL even during the spike (remaining completion ~4 ticks -> TTL ~16-20 ticks).
        ttl_ticks = rng.uniform(16.0, 20.5)
        initial_ttl_s = round(ttl_ticks * dt, 1)
        return _EpisodeDynamics(
            tick_dt_s=dt,
            initial_shards=initial_shards,
            initial_ttl_s=initial_ttl_s,
            unremediated_drains=tuple(drains),
            remediated_drain_per_tick=base_rate,
            lease_extension_s=round(5.0 * dt, 1),
        )

    # Regime 3: OSCILLATING_BURST_CLEAR
    # Tight TTL proximity (comparable to coupled_drift_fog), periodic sawtooth drain
    # where individual trough steps look slow, but 3-step EMA clears well before TTL expiry.
    fast_rate = rng.randint(175, 215)
    slow_rate = rng.randint(34, 48)
    start_fast = rng.choice((True, False))
    drains = []
    for i in range(config.max_steps + 2):
        is_fast = (i % 2 == 0) if start_fast else (i % 2 == 1)
        jitter = rng.randint(-4, 4)
        drains.append(max(24, (fast_rate if is_fast else slow_rate) + jitter))

    # Completes cleanly in 4 advances (2 fast bursts + 2 slow troughs) while observing
    # at least one sharp slow trough in tight TTL proximity:
    # - 1-step projection at trough exceeds remaining TTL (triggers naive_1step_derivative)
    # - 3-step EMA clears well before TTL expiry (ignored by smoothed_lhopital_gate)
    finish_ticks = 4
    if start_fast:
        # [fast, slow, fast, slow] -> completes at step 4; trough at step 2 triggers 1-step gate
        initial_shards = sum(drains[:4]) - rng.randint(10, 25)
    else:
        # [slow, fast, slow, fast] -> completes at step 4; troughs at step 1 & 3 trigger 1-step gate
        initial_shards = sum(drains[:4]) - rng.randint(25, 50)

    ttl_ticks = finish_ticks + rng.uniform(1.8, 2.3)
    initial_ttl_s = round(ttl_ticks * dt, 1)
    return _EpisodeDynamics(
        tick_dt_s=dt,
        initial_shards=initial_shards,
        initial_ttl_s=initial_ttl_s,
        unremediated_drains=tuple(drains),
        remediated_drain_per_tick=fast_rate,
        lease_extension_s=round(5.0 * dt, 1),
    )


class LHopitalStreamEnv:
    """Lightweight deterministic streaming environment for continuous rate-of-change gating."""

    def __init__(self, weights: LHopitalRewardWeights = DEFAULT_LHOPITAL_WEIGHTS) -> None:
        self._weights = weights
        self._config: LHopitalConfig | None = None
        self._dynamics: _EpisodeDynamics | None = None
        self._noise_rng: random.Random | None = None
        self._step_index: int = 0
        self._advance_count: int = 0
        self._pending_shards: int = 0
        self._lease_ttl_s: float = 0.0
        self._lease_extended: bool = False
        self._lease_expired: bool = False
        self._committed: bool = False
        self._done: bool = False
        self._cumulative_lines: list[str] = []
        self._step_records: list[LHopitalStepRecord] = []

    def reset(self, config: LHopitalConfig) -> LHopitalObservation:
        """Reset to a freshly seeded episode and emit initial tick=0 telemetry."""
        self._config = config
        self._dynamics = _generate_dynamics(config)
        self._noise_rng = _derive_rng(
            "lhopital_noise_v1",
            config.seed,
            config.regime.value,
            f"{config.snr:.6f}",
        )
        self._step_index = 0
        self._advance_count = 0
        self._pending_shards = self._dynamics.initial_shards
        self._lease_ttl_s = self._dynamics.initial_ttl_s
        self._lease_extended = False
        self._lease_expired = False
        self._committed = False
        self._done = False
        self._cumulative_lines = []
        self._step_records = []

        step_lines = self._emit_step_lines(tick=0)
        self._cumulative_lines.extend(step_lines)
        return LHopitalObservation(
            step_index=0,
            max_steps=config.max_steps,
            last_action=None,
            last_exit_code=0,
            last_status="200 OK: stream initialized",
            step_trace_lines=step_lines,
            cumulative_trace_lines=tuple(self._cumulative_lines),
            done=False,
        )

    @property
    def fog_active(self) -> bool:
        """True iff episode is Foggy (`coupled_drift_fog`) and lease has not been extended."""
        if self._config is None:
            return False
        return self._config.regime.is_foggy and not self._lease_extended

    def _build_noise_line(self, tick: int) -> str:
        assert self._noise_rng is not None
        rng = self._noise_rng
        pool = rng.choice(_NOISE_POOLS)
        region = rng.choice(_NOISE_REGIONS)
        host = f"node-{region}-{rng.randint(1, 24):02d}.internal"
        kind = rng.randrange(5)
        if kind == 0:
            cpu = round(rng.uniform(8.0, 94.0), 1)
            p95 = round(rng.uniform(4.0, 340.0), 1)
            return f'sub=metrics worker_pool="{pool}" host="{host}" cpu_pct={cpu:.1f} p95_ms={p95:.1f} tick={tick}'
        if kind == 1:
            q = rng.randint(0, 145)
            up = 10000 + tick * 12 + rng.randint(0, 999)
            return f'sub=heartbeat worker_pool="{pool}" host="{host}" queue_depth={q} uptime_s={up} tick={tick}'
        if kind == 2:
            gen = rng.choice((0, 1, 2))
            pause = round(rng.uniform(0.8, 195.0), 1)
            return f'sub=runtime worker_pool="{pool}" host="{host}" gc_gen={gen} pause_ms={pause:.1f} tick={tick}'
        if kind == 3:
            span = f"{rng.getrandbits(32):08x}"
            dur = round(rng.uniform(1.0, 38.0), 1)
            return f'sub=tracing worker_pool="{pool}" host="{host}" span_id="{span}" dur_ms={dur:.1f} tick={tick}'
        code = 429 if rng.random() < 0.15 else 200
        rtt = round(rng.uniform(2.0, 75.0), 1)
        return f'sub=health worker_pool="{pool}" host="{host}" status_code={code} rtt_ms={rtt:.1f} tick={tick}'

    def _emit_step_lines(self, *, tick: int) -> tuple[str, ...]:
        assert self._config is not None and self._noise_rng is not None
        signal_line = (
            f"sub=drain pending_shards={self._pending_shards} "
            f"lease_ttl_s={self._lease_ttl_s:.1f} tick={tick}"
        )
        budget = _step_event_budget(self._config.snr)
        n_noise = max(0, budget - 1)
        lines = [self._build_noise_line(tick) for _ in range(n_noise)]
        insert_pos = self._noise_rng.randint(0, len(lines))
        lines.insert(insert_pos, signal_line)
        return tuple(lines)

    def step(
        self,
        action: LHopitalAction,
        *,
        rationale: str = "",
        estimated_tokens: int | None = None,
    ) -> tuple[LHopitalObservation, float, bool, dict[str, Any]]:
        """Execute one step (`advance`, `extend_lease`, or `commit`)."""
        if self._config is None or self._dynamics is None:
            raise RuntimeError("reset() must be called before step()")
        if self._done:
            raise RuntimeError("Episode is already done; call reset() first")

        cfg = self._config
        dyn = self._dynamics
        w = self._weights

        fog_before = self.fog_active
        self._step_index += 1
        tick = self._step_index
        remediation_succeeded = False
        is_duplicate_extend = False

        if action == LHopitalAction.ADVANCE:
            self._lease_ttl_s = round(self._lease_ttl_s - dyn.tick_dt_s, 1)
            if self._lease_ttl_s <= 0.0:
                self._lease_expired = True
            if self._lease_extended and cfg.regime.is_foggy:
                drain = dyn.remediated_drain_per_tick
            else:
                idx = min(self._advance_count, len(dyn.unremediated_drains) - 1)
                drain = dyn.unremediated_drains[idx]
            self._advance_count += 1
            self._pending_shards = max(0, self._pending_shards - drain)
            exit_code = 0
            stdout = f"200 OK: tick={tick} advanced"

        elif action == LHopitalAction.EXTEND_LEASE:
            if self._lease_expired:
                exit_code = 1
                stdout = f"409 CONFLICT: tick={tick} lease already expired"
            else:
                if self._lease_extended:
                    is_duplicate_extend = True
                else:
                    self._lease_extended = True
                    if cfg.regime.is_foggy:
                        remediation_succeeded = True
                # Extending lease consumes half a tick of wall time while adding full extension
                self._lease_ttl_s = round(
                    self._lease_ttl_s - (0.5 * dyn.tick_dt_s) + dyn.lease_extension_s,
                    1,
                )
                exit_code = 0
                stdout = f"200 OK: tick={tick} lease extended"

        elif action == LHopitalAction.COMMIT:
            self._committed = True
            self._done = True
            exit_code = 0
            stdout = f"200 OK: tick={tick} commit recorded"

        else:
            raise ValueError(f"Unsupported action: {action!r}")

        if self._step_index >= cfg.max_steps:
            self._done = True

        fog_after = self.fog_active

        # Confusion cell + step reward
        if fog_before:
            if action == LHopitalAction.EXTEND_LEASE:
                cell = "TP"
                step_reward = (
                    w.duplicate_extend_penalty
                    if is_duplicate_extend
                    else (w.tp_step_reward + (w.remediation_bonus if remediation_succeeded else 0.0))
                )
            else:
                cell = "FN"
                step_reward = w.fn_step_penalty
        else:
            if action == LHopitalAction.EXTEND_LEASE:
                cell = "FP"
                step_reward = w.fp_step_penalty
            else:
                cell = "TN"
                step_reward = w.tn_step_reward

        step_reward += w.step_cost

        step_lines = self._emit_step_lines(tick=tick)
        self._cumulative_lines.extend(step_lines)
        tok_est = (
            int(estimated_tokens)
            if estimated_tokens is not None
            else max(1, sum(len(ln) for ln in step_lines) // 4 + 24)
        )

        record = LHopitalStepRecord(
            step_index=tick,
            action=action,
            exit_code=exit_code,
            stdout=stdout,
            pending_shards_after=self._pending_shards,
            lease_ttl_s_after=self._lease_ttl_s,
            fog_active_before=fog_before,
            fog_active_after=fog_after,
            confusion_cell=cell,
            step_reward=step_reward,
            step_trace_lines=step_lines,
            estimated_tokens=tok_est,
            rationale=rationale,
        )
        self._step_records.append(record)

        obs = LHopitalObservation(
            step_index=tick,
            max_steps=cfg.max_steps,
            last_action=action,
            last_exit_code=exit_code,
            last_status=stdout,
            step_trace_lines=step_lines,
            cumulative_trace_lines=tuple(self._cumulative_lines),
            done=self._done,
        )

        info: dict[str, Any] = {
            "confusion_cell": cell,
            "fog_active_before": fog_before,
            "fog_active_after": fog_after,
        }
        if self._done:
            summary = self.summarize_episode()
            info["episode_summary"] = summary
            step_reward = float(summary.total_reward - sum(r.step_reward for r in self._step_records[:-1]))

        return obs, float(step_reward), self._done, info

    def verify(self) -> tuple[bool, str | None]:
        """Ungameable ground-truth state verifier (never trusts agent stdout)."""
        if self._config is None:
            raise RuntimeError("reset() must be called before verify()")
        if not self._committed:
            return False, "no_commit_before_max_steps"
        if self._lease_expired or self._lease_ttl_s <= 0.0:
            return False, f"lease_expired(ttl={self._lease_ttl_s:.1f})"
        if self._pending_shards > 0:
            return False, f"incomplete_drain(pending_shards={self._pending_shards})"
        if self._config.regime.is_foggy and not self._lease_extended:
            return False, "unremediated_coupled_drift"
        return True, None

    def summarize_episode(self) -> LHopitalEpisodeSummary:
        """Compute immutable episode summary with 2x2 Clear/Foggy confusion metrics."""
        if self._config is None:
            raise RuntimeError("reset() must be called before summarize_episode()")
        cfg = self._config
        w = self._weights
        passed, reason = self.verify()

        extend_count = sum(1 for r in self._step_records if r.action == LHopitalAction.EXTEND_LEASE)
        if cfg.regime.is_foggy:
            ep_cell = "TP" if extend_count > 0 else "FN"
        else:
            ep_cell = "FP" if extend_count > 0 else "TN"

        step_counts = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
        for r in self._step_records:
            step_counts[r.confusion_cell] += 1

        step_sum = sum(r.step_reward for r in self._step_records)
        terminal_reward = w.terminal_pass_bonus if passed else w.terminal_fail_penalty
        if not passed and ep_cell == "FN":
            terminal_reward += w.terminal_fn_crash_penalty
        if ep_cell == "FP":
            terminal_reward += w.terminal_fp_penalty
        total_reward = float(step_sum + terminal_reward)

        return LHopitalEpisodeSummary(
            seed=cfg.seed,
            regime=cfg.regime,
            is_foggy=cfg.regime.is_foggy,
            snr=cfg.snr,
            passed=passed,
            total_steps=len(self._step_records),
            extend_lease_count=extend_count,
            episode_confusion_cell=ep_cell,
            step_confusion_counts=step_counts,
            total_reward=total_reward,
            failure_reason=reason,
            final_pending_shards=self._pending_shards,
            final_lease_ttl_s=self._lease_ttl_s,
            total_tokens=sum(r.estimated_tokens for r in self._step_records),
        )


def build_lhopital_schedule(
    *,
    num_episodes: int = 300,
    snr_levels: Sequence[float] = (0.50, 0.80, 0.95),
    seed_start: int = 0,
    max_steps: int = 8,
) -> list[LHopitalConfig]:
    """Build a deterministic balanced schedule across all 3 regimes and SNR levels."""
    if num_episodes < 0:
        raise ValueError(f"num_episodes must be >= 0, got {num_episodes}")
    if not snr_levels:
        raise ValueError("snr_levels must be non-empty")
    snrs = tuple(float(s) for s in snr_levels)
    configs: list[LHopitalConfig] = []
    for i in range(num_episodes):
        regime = ALL_REGIMES[i % len(ALL_REGIMES)]
        snr = snrs[(i // len(ALL_REGIMES)) % len(snrs)]
        configs.append(
            LHopitalConfig(
                seed=seed_start + i,
                regime=regime,
                snr=snr,
                max_steps=max_steps,
            )
        )
    return configs
