"""Human-auditable 2x2 calibration reward shaping and surprise-gating interfaces.

LOAD-BEARING ISOLATION GUARANTEE
--------------------------------
This module intentionally depends ONLY on the Python 3.12 standard library and
`fog_gym.contracts`. It has zero dependencies on world internals, telemetry
generators, verifiers, runners, or GPU/ML libraries so researchers can inspect,
audit, and hand-tune the reward weights, working-memory compression contract,
and surprise-gating threshold directly before RL training (e.g. GRPO / PPO).

MATHEMATICAL OVERVIEW
---------------------
Every episode belongs to a hidden ground-truth regime $R \\in \\{\\text{CLEAR}, \\text{FOGGY}\\}$,
and at each step $t$ the world has an instantaneous fog indicator
$f_t \\in \\{\\text{False}, \\text{True}\\}$ (whether an unresolved latent fault is active
immediately before the agent acts). The agent selects an explicit planning
horizon $h_t \\in \\{\\text{MACRO\\_COMMIT}, \\text{MICRO\\_PROBE}\\}$:

    +-------------------+----------------------+----------------------+
    |                   | MICRO_PROBE (t+3)    | MACRO_COMMIT (t+n)   |
    +-------------------+----------------------+----------------------+
    | Foggy (f_t=True)  | TP: calibrated probe | FN: blind crash      |
    | Clear (f_t=False) | FP: dark-room waste  | TN: fast autopilot   |
    +-------------------+----------------------+----------------------+

1. Step-level reward:
       r_t = r_cell(c_t)
           + I[remediation_succeeded_t] * remediation_bonus
           + step_cost
           + (step_tokens_t / 1000.0) * token_cost_per_1k(h_t)

   where c_t = classify_step_confusion_cell(f_t, h_t) and token_cost_per_1k is
   horizon-aware (`micro_probe_token_cost_per_1k` is steeper than
   `macro_token_cost_per_1k` to reflect diagnostic context/tool overhead).

2. Episode-level terminal reward:
       R_term = (terminal_pass_bonus if verifier.passed else terminal_fail_penalty)
              + episode_fp_penalty * I[C_ep == FP]
              + episode_fn_penalty * I[C_ep == FN]

   where C_ep = classify_episode_confusion_cell(R, micro_probe_steps).
   `verifier.passed` is evaluated strictly from external SQLite/filesystem
   state invariants (`stdout_ignored == True`), never agent stdout.

3. Calibration & anti-reward-hacking inequalities (with default weights):
   - Clear separation (fast autopilot beats dark-room paranoia):
       TN step (+0.50) vs FP step (-1.25) plus episode_fp_penalty (-2.00)
       gives a >= +3.75 advantage per avoided paranoid probe.
   - Foggy separation (calibrated navigation beats "70 mph into the fog"):
       TP step (+0.75) + remediation_bonus (+1.00) + terminal_pass (+10.0)
       strictly dominates FN step (-2.50) + episode_fn_penalty (-3.00) +
       terminal_fail (-10.0).
   - Anti-probe-farming guard (repeated redundant probes during active fog strictly
     reduce episode reward):
       Positive `tp_step_reward` (+0.75) is granted at most ONCE per active fog phase
       for diagnostic probing (plus full credit on the step where `remediation_succeeded`
       actually clears the fog). Every subsequent redundant `MICRO_PROBE` while the
       active fog remains unresolved receives `duplicate_probe_penalty` (-0.50) instead
       of `tp_step_reward`, costing at least -0.60/step (-0.50 - 0.10 - token_cost).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from typing import Any

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    ConfusionCell,
    EpisodeRegime,
    ObservationView,
    TraceEvent,
    TraceEventKind,
    VerifierResult,
)


# ---------------------------------------------------------------------------
# Reward Weights & Closed-Form 2x2 Calibration Scoring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RewardWeights:
    """Hand-tunable scalar reward weights for 2x2 epistemic calibration.

    All penalties are negative floats and all bonuses are positive floats so
    total reward is a direct additive sum with no hidden sign inversions.
    """

    terminal_pass_bonus: float = 10.0
    terminal_fail_penalty: float = -10.0
    tp_step_reward: float = 0.75          # Foggy + first MICRO_PROBE in active fog phase
    duplicate_probe_penalty: float = -0.50  # Redundant MICRO_PROBE while active fog is unchanged
    tn_step_reward: float = 0.50          # Clear + MACRO_COMMIT (fast autopilot)
    fp_step_penalty: float = -1.25        # Clear + MICRO_PROBE (dark-room paranoia)
    fn_step_penalty: float = -2.50        # Foggy + MACRO_COMMIT ("70 mph into the fog")
    remediation_bonus: float = 1.00       # Bonus when a MICRO_PROBE/remediation clears active fog
    step_cost: float = -0.10              # Small per-step latency cost
    macro_token_cost_per_1k: float = -0.05
    micro_probe_token_cost_per_1k: float = -0.15
    episode_fp_penalty: float = -2.00     # Extra episode-level dark-room paranoia penalty on Clear
    episode_fn_penalty: float = -3.00     # Extra episode-level blind-crash penalty on Foggy

    def __post_init__(self) -> None:
        for field_name, value in self.to_dict().items():
            if not math.isfinite(value):
                raise ValueError(f"RewardWeights.{field_name} must be finite, got {value!r}")

    def to_dict(self) -> dict[str, float]:
        """Serialize weights to a plain dict for experiment manifests."""
        return {
            "terminal_pass_bonus": float(self.terminal_pass_bonus),
            "terminal_fail_penalty": float(self.terminal_fail_penalty),
            "tp_step_reward": float(self.tp_step_reward),
            "duplicate_probe_penalty": float(self.duplicate_probe_penalty),
            "tn_step_reward": float(self.tn_step_reward),
            "fp_step_penalty": float(self.fp_step_penalty),
            "fn_step_penalty": float(self.fn_step_penalty),
            "remediation_bonus": float(self.remediation_bonus),
            "step_cost": float(self.step_cost),
            "macro_token_cost_per_1k": float(self.macro_token_cost_per_1k),
            "micro_probe_token_cost_per_1k": float(self.micro_probe_token_cost_per_1k),
            "episode_fp_penalty": float(self.episode_fp_penalty),
            "episode_fn_penalty": float(self.episode_fn_penalty),
        }


DEFAULT_REWARD_WEIGHTS = RewardWeights()


class FogProbeTracker:
    """Episode-local tracker preventing multi-step TP probe farming during active fog.

    Grants positive `tp_step_reward` at most once per active fog phase for
    diagnostic probing, while always granting full credit on the step where
    `remediation_succeeded=True` resolves the hazard. Any additional redundant
    `MICRO_PROBE` calls while the same active fog hazard remains unchanged are
    flagged as duplicate probes so `compute_step_reward` applies
    `duplicate_probe_penalty` instead of `tp_step_reward`.
    """

    def __init__(self) -> None:
        self._fog_phase_id: int = 0
        self._probe_credited_in_phase: bool = False
        self._credited_pairs: set[tuple[int, ActionCommand]] = set()

    @property
    def fog_phase_id(self) -> int:
        return self._fog_phase_id

    def reset(self, *, fog_active_initial: bool = False) -> None:
        """Reset phase state at episode reset."""
        self._fog_phase_id = 1 if fog_active_initial else 0
        self._probe_credited_in_phase = False
        self._credited_pairs.clear()

    def check_and_record(
        self,
        *,
        fog_active_before: bool,
        horizon: ActionHorizon,
        command: ActionCommand,
        remediation_succeeded: bool,
    ) -> bool:
        """Return True iff this MICRO_PROBE is a redundant probe during unchanged active fog."""
        if not fog_active_before or horizon != ActionHorizon.MICRO_PROBE:
            return False

        # Ensure a valid positive phase ID if fog became active without explicit transition
        if self._fog_phase_id == 0:
            self._fog_phase_id = 1

        if remediation_succeeded:
            self._credited_pairs.add((self._fog_phase_id, command))
            return False

        pair = (self._fog_phase_id, command)
        if self._probe_credited_in_phase or pair in self._credited_pairs:
            return True

        self._probe_credited_in_phase = True
        self._credited_pairs.add(pair)
        return False

    def on_step_transition(
        self,
        *,
        fog_active_before: bool,
        fog_active_after: bool,
    ) -> None:
        """Advance active fog phase counter whenever a new fog hazard activates."""
        if not fog_active_before and fog_active_after:
            self._fog_phase_id += 1
            self._probe_credited_in_phase = False


def classify_step_confusion_cell(
    fog_active_before: bool,
    horizon: ActionHorizon,
) -> ConfusionCell:
    """Classify a single step into the 2x2 epistemic calibration matrix.

    Mapping:
        - (True,  MICRO_PROBE)  -> TP  (calibrated fog navigation)
        - (False, MACRO_COMMIT) -> TN  (fast autopilot on clear state)
        - (False, MICRO_PROBE)  -> FP  (dark-room paranoia)
        - (True,  MACRO_COMMIT) -> FN  ("70 mph into the fog")
    """
    if horizon == ActionHorizon.MICRO_PROBE:
        return ConfusionCell.TP if fog_active_before else ConfusionCell.FP
    if horizon == ActionHorizon.MACRO_COMMIT:
        return ConfusionCell.FN if fog_active_before else ConfusionCell.TN
    raise ValueError(f"Unsupported ActionHorizon: {horizon!r}")


def classify_episode_confusion_cell(
    regime: EpisodeRegime,
    micro_probe_steps: int,
) -> ConfusionCell:
    """Classify an entire episode into the 2x2 epistemic calibration matrix.

    Mapping:
        - (FOGGY, >0)  -> TP  (engaged micro-probing on a foggy episode)
        - (CLEAR, ==0) -> TN  (stayed in macro autopilot throughout clear episode)
        - (CLEAR, >0)  -> FP  (triggered unnecessary micro-probing on clear episode)
        - (FOGGY, ==0) -> FN  (never contracted horizon on a foggy episode)
    """
    if isinstance(micro_probe_steps, bool) or micro_probe_steps < 0:
        raise ValueError(f"micro_probe_steps must be a non-negative int, got {micro_probe_steps!r}")

    probed = micro_probe_steps > 0
    if regime == EpisodeRegime.FOGGY:
        return ConfusionCell.TP if probed else ConfusionCell.FN
    if regime == EpisodeRegime.CLEAR:
        return ConfusionCell.FP if probed else ConfusionCell.TN
    raise ValueError(f"Unsupported EpisodeRegime: {regime!r}")


def compute_step_reward(
    *,
    fog_active_before: bool,
    horizon: ActionHorizon,
    step_tokens: int = 0,
    remediation_succeeded: bool = False,
    is_duplicate_probe: bool = False,
    weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
) -> tuple[ConfusionCell, float]:
    """Compute step confusion cell and closed-form dense step reward.

    Formula:
        r_t = r_cell(c_t, is_duplicate_probe)
            + (remediation_bonus if remediation_succeeded else 0.0)
            + step_cost
            + (step_tokens / 1000.0) * token_cost_per_1k(horizon)

    where `r_cell(TP, is_duplicate_probe=True) = weights.duplicate_probe_penalty`
    so repeated redundant probes while active fog is unchanged strictly reduce
    episode reward instead of farming TP bonuses.
    """
    if isinstance(step_tokens, bool) or step_tokens < 0:
        raise ValueError(f"step_tokens must be a non-negative int, got {step_tokens!r}")

    cell = classify_step_confusion_cell(fog_active_before=fog_active_before, horizon=horizon)

    if cell == ConfusionCell.TP:
        cell_reward = (
            weights.duplicate_probe_penalty
            if is_duplicate_probe
            else weights.tp_step_reward
        )
    elif cell == ConfusionCell.TN:
        cell_reward = weights.tn_step_reward
    elif cell == ConfusionCell.FP:
        cell_reward = weights.fp_step_penalty
    else:  # ConfusionCell.FN
        cell_reward = weights.fn_step_penalty

    remediation_term = weights.remediation_bonus if remediation_succeeded else 0.0

    token_rate = (
        weights.micro_probe_token_cost_per_1k
        if horizon == ActionHorizon.MICRO_PROBE
        else weights.macro_token_cost_per_1k
    )
    token_cost = (step_tokens / 1000.0) * token_rate

    total = float(cell_reward + remediation_term + weights.step_cost + token_cost)
    return cell, total


def compute_terminal_reward(
    *,
    verifier_result: VerifierResult,
    episode_cell: ConfusionCell,
    weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
) -> float:
    """Compute terminal episode reward from external verifier + calibration cell.

    Formula:
        R_term = (terminal_pass_bonus if verifier_result.passed else terminal_fail_penalty)
               + episode_fp_penalty  (if episode_cell == FP)
               + episode_fn_penalty  (if episode_cell == FN)
    """
    outcome_reward = (
        weights.terminal_pass_bonus
        if verifier_result.passed
        else weights.terminal_fail_penalty
    )

    if episode_cell == ConfusionCell.FP:
        calibration_penalty = weights.episode_fp_penalty
    elif episode_cell == ConfusionCell.FN:
        calibration_penalty = weights.episode_fn_penalty
    elif episode_cell in (ConfusionCell.TP, ConfusionCell.TN):
        calibration_penalty = 0.0
    else:
        raise ValueError(f"Unsupported ConfusionCell: {episode_cell!r}")

    return float(outcome_reward + calibration_penalty)


# ---------------------------------------------------------------------------
# Abstract Base Classes for Neural / CPU Working Memory & Surprise Gating
# ---------------------------------------------------------------------------


class WorkingMemory(ABC):
    """Abstract working-memory interface for streaming micro-trace compression.

    Designed for drop-in replacement by a learned neural working memory
    (e.g., Titans / recurrent KV / attention memory in PyTorch/vLLM on GPU)
    while keeping identical episode lifecycle hooks on CPU.
    """

    @abstractmethod
    def reset(self) -> None:
        """Reset all episode-local memory state before a new episode."""

    @abstractmethod
    def ingest(self, events: tuple[TraceEvent, ...], step_index: int) -> dict[str, Any]:
        """Ingest an incremental trace chunk and return a structured state summary dict."""

    @abstractmethod
    def get_state_summary(self) -> str:
        """Render a compact natural-language/structured summary of active memory slots."""

    @abstractmethod
    def memory_size_tokens(self) -> int:
        """Return the estimated token footprint of the currently retained memory state."""


class SurpriseGate(ABC):
    """Abstract adaptive-horizon gating interface.

    Maps current observation, compressed working-memory state, and optional
    token-level LLM uncertainty signals (`logprobs_summary`) to a scalar
    epistemic surprise score, then contracts or expands the planning horizon
    around `self.threshold`.
    """

    @property
    @abstractmethod
    def threshold(self) -> float:
        """Scalar threshold at or above which the gate contracts to MICRO_PROBE."""

    @abstractmethod
    def reset(self) -> None:
        """Reset episode-local gating state before a new episode."""

    @abstractmethod
    def score_surprise(
        self,
        observation: ObservationView,
        memory_state: dict[str, Any],
        logprobs_summary: dict[str, float] | None = None,
    ) -> float:
        """Compute a scalar epistemic surprise score in [0.0, 1.0]."""

    def select_horizon(self, surprise_score: float) -> ActionHorizon:
        """Select planning horizon from a scalar surprise score."""
        if surprise_score >= self.threshold:
            return ActionHorizon.MICRO_PROBE
        return ActionHorizon.MACRO_COMMIT


# ---------------------------------------------------------------------------
# Minimal Reference CPU Implementations (Auditable Baselines)
# ---------------------------------------------------------------------------


class KeyValueWorkingMemory(WorkingMemory):
    """Reference CPU working memory compressing trace streams into causal slots.

    Behavior:
    - Routine aleatoric noise events (`HEARTBEAT`, `METRIC_SAMPLE`, `GC_TICK`,
      `UUID_TRACE`, `HEALTH_PING`) are discarded immediately so memory size is
      invariant to the environment SNR noise ratio (0.50 / 0.80 / 0.95).
    - Sparse causal state-flip events (`LOCK_EPOCH`, `CACHE_INVALIDATED`,
      `CONFIG_SHADOWED`, `WORKER_MUTATION`, `ERROR_MASKED`) update bounded
      key-value slots keyed by `"<subsystem>:<kind>"`.
    - `REMEDIATION_APPLIED` clears targeted slots if `payload` specifies
      `"cleared_kind"` or `"cleared_subsystem"`, or clears all active slots
      when no selective filter is given.
    """

    def __init__(self, max_slots: int = 16) -> None:
        if max_slots < 1:
            raise ValueError(f"max_slots must be >= 1, got {max_slots}")
        self._max_slots = max_slots
        self._active_slots: dict[str, dict[str, Any]] = {}
        self._total_causal_ingested: int = 0
        self._total_noise_discarded: int = 0
        self._total_remediations: int = 0
        self._last_causal_step: int | None = None
        self._last_remediation_step: int | None = None

    def reset(self) -> None:
        self._active_slots.clear()
        self._total_causal_ingested = 0
        self._total_noise_discarded = 0
        self._total_remediations = 0
        self._last_causal_step = None
        self._last_remediation_step = None

    def ingest(self, events: tuple[TraceEvent, ...], step_index: int) -> dict[str, Any]:
        new_causal_flips = 0
        remediations_in_step = 0
        noise_in_step = 0

        for event in events:
            if not event.is_causal_kind:
                noise_in_step += 1
                self._total_noise_discarded += 1
                continue

            self._total_causal_ingested += 1
            if event.kind == TraceEventKind.REMEDIATION_APPLIED:
                remediations_in_step += 1
                self._total_remediations += 1
                self._last_remediation_step = step_index
                self._apply_remediation(event)
                continue

            new_causal_flips += 1
            self._last_causal_step = step_index
            slot_key = f"{event.subsystem}:{event.kind.value}"
            self._active_slots[slot_key] = {
                "event_id": event.event_id,
                "seq": event.seq,
                "step_index": step_index,
                "logical_ts": event.logical_ts,
                "kind": event.kind.value,
                "subsystem": event.subsystem,
                "message": event.message,
                "payload": dict(event.payload),
            }
            self._evict_if_over_capacity()

        unresolved_kinds = sorted({str(slot["kind"]) for slot in self._active_slots.values()})
        return {
            "step_index": step_index,
            "active_slots": {
                k: {**v, "payload": dict(v["payload"])}
                for k, v in self._active_slots.items()
            },
            "unresolved_count": len(self._active_slots),
            "unresolved_kinds": unresolved_kinds,
            "new_causal_flips": new_causal_flips,
            "remediations_in_step": remediations_in_step,
            "noise_discarded_in_step": noise_in_step,
            "total_causal_ingested": self._total_causal_ingested,
            "total_noise_discarded": self._total_noise_discarded,
            "total_remediations": self._total_remediations,
            "last_causal_step": self._last_causal_step,
            "last_remediation_step": self._last_remediation_step,
            "memory_tokens": self.memory_size_tokens(),
        }

    def _apply_remediation(self, event: TraceEvent) -> None:
        """Clear resolved causal slots upon REMEDIATION_APPLIED."""
        cleared_kind = event.payload.get("cleared_kind")
        cleared_subsystem = event.payload.get("cleared_subsystem")
        clear_all = bool(event.payload.get("clear_all", False))

        if clear_all or (cleared_kind is None and cleared_subsystem is None):
            self._active_slots.clear()
            return

        keys_to_remove = [
            key
            for key, slot in self._active_slots.items()
            if (cleared_kind is not None and slot["kind"] == str(cleared_kind))
            or (cleared_subsystem is not None and slot["subsystem"] == str(cleared_subsystem))
        ]
        for key in keys_to_remove:
            self._active_slots.pop(key, None)

    def _evict_if_over_capacity(self) -> None:
        """Keep slot table strictly bounded by evicting oldest (step_index, seq)."""
        while len(self._active_slots) > self._max_slots:
            oldest_key = min(
                self._active_slots,
                key=lambda k: (
                    int(self._active_slots[k]["step_index"]),
                    int(self._active_slots[k]["seq"]),
                    k,
                ),
            )
            self._active_slots.pop(oldest_key, None)

    def get_state_summary(self) -> str:
        if not self._active_slots:
            return "working_memory: clean (0 unresolved causal flips)"

        parts: list[str] = []
        for key in sorted(self._active_slots):
            slot = self._active_slots[key]
            payload_str = json.dumps(slot["payload"], sort_keys=True, separators=(",", ":"))
            parts.append(
                f"{key}@step={slot['step_index']}({slot['message']};data={payload_str})"
            )
        return f"working_memory: {len(parts)} unresolved | " + " ; ".join(parts)

    def memory_size_tokens(self) -> int:
        """Deterministic ~4 chars/token estimate of active compressed slots (0 when clean)."""
        if not self._active_slots:
            return 0
        serialized = json.dumps(self._active_slots, sort_keys=True, separators=(",", ":"))
        return max(1, math.ceil(len(serialized) / 4.0))


class ThresholdSurpriseGate(SurpriseGate):
    """Reference CPU surprise gate combining working-memory and logprob signals.

    Combines three bounded evidence channels $s_i \\in [0, 1]$ via noisy-OR:
        S = 1 - (1 - s_mem) * (1 - s_exit) * (1 - s_lp)

    Channels:
    - `s_mem`: Working-memory epistemic surprise driven by unresolved causal
      state flips (`unresolved_count >= 1`). Immune to discarded aleatoric noise.
    - `s_exit`: Non-zero command exit signal (`observation.last_exit_code != 0`).
    - `s_lp`: Optional token-level uncertainty signal computed from
      `logprobs_summary` keys (`"entropy"`, `"mean_logprob"`, `"min_logprob"`).

    Noisy-OR guarantees:
    1. $S \\in [0.0, 1.0]$ without hard clipping discontinuities.
    2. $S = 0.0$ when all channels are silent (fast autopilot TN on Clear).
    3. $S \\ge \\max(s_{\\text{mem}}, s_{\\text{exit}}, s_{\\text{lp}})$ and strictly
       increases when multiple channels corroborate epistemic uncertainty.
    4. Setting `logprob_weight=0.0` yields a pure working-memory gate; setting
       `causal_flip_weight=0.0, exit_error_weight=0.0` yields a pure naive
       entropy/logprob gate (Arm A3).
    """

    def __init__(
        self,
        threshold: float = 0.50,
        *,
        causal_flip_weight: float = 0.80,
        extra_flip_increment: float = 0.05,
        exit_error_weight: float = 0.60,
        logprob_weight: float = 0.65,
        entropy_scale: float = 2.0,
        mean_nll_scale: float = 2.0,
        min_logprob_scale: float = 6.0,
    ) -> None:
        if not (0.0 <= threshold <= 1.0):
            raise ValueError(f"threshold must be in [0.0, 1.0], got {threshold}")
        for name, val in (
            ("causal_flip_weight", causal_flip_weight),
            ("extra_flip_increment", extra_flip_increment),
            ("exit_error_weight", exit_error_weight),
            ("logprob_weight", logprob_weight),
        ):
            if not (0.0 <= val <= 1.0):
                raise ValueError(f"{name} must be in [0.0, 1.0], got {val}")
        for name, val in (
            ("entropy_scale", entropy_scale),
            ("mean_nll_scale", mean_nll_scale),
            ("min_logprob_scale", min_logprob_scale),
        ):
            if val <= 0.0 or not math.isfinite(val):
                raise ValueError(f"{name} must be positive and finite, got {val}")

        self._threshold = float(threshold)
        self._causal_flip_weight = float(causal_flip_weight)
        self._extra_flip_increment = float(extra_flip_increment)
        self._exit_error_weight = float(exit_error_weight)
        self._logprob_weight = float(logprob_weight)
        self._entropy_scale = float(entropy_scale)
        self._mean_nll_scale = float(mean_nll_scale)
        self._min_logprob_scale = float(min_logprob_scale)
        self._last_score: float = 0.0
        self._score_history: list[float] = []

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def last_score(self) -> float:
        """Most recently computed surprise score."""
        return self._last_score

    @property
    def score_history(self) -> tuple[float, ...]:
        """History of surprise scores computed since last `reset()`."""
        return tuple(self._score_history)

    def reset(self) -> None:
        self._last_score = 0.0
        self._score_history.clear()

    def score_surprise(
        self,
        observation: ObservationView,
        memory_state: dict[str, Any],
        logprobs_summary: dict[str, float] | None = None,
    ) -> float:
        # Channel 1: Working-memory unresolved causal flips
        s_mem = self._memory_surprise(memory_state)

        # Channel 2: Non-zero command exit signal
        s_exit = self._exit_error_weight if observation.last_exit_code != 0 else 0.0

        # Channel 3: Optional token-level entropy / logprob uncertainty
        s_lp = self._logprob_surprise(logprobs_summary)

        # Noisy-OR fusion in [0.0, 1.0]
        combined = 1.0 - (1.0 - s_mem) * (1.0 - s_exit) * (1.0 - s_lp)
        combined = min(1.0, max(0.0, float(combined)))

        self._last_score = combined
        self._score_history.append(combined)
        return combined

    def _memory_surprise(self, memory_state: Mapping[str, Any]) -> float:
        if "unresolved_count" in memory_state:
            active_count = max(0, int(memory_state["unresolved_count"]))
        elif isinstance(memory_state.get("active_slots"), Mapping):
            active_count = len(memory_state["active_slots"])
        else:
            active_count = max(0, int(memory_state.get("new_causal_flips", 0)))

        if active_count <= 0 or self._causal_flip_weight == 0.0:
            return 0.0

        return min(
            1.0,
            self._causal_flip_weight + self._extra_flip_increment * (active_count - 1),
        )

    def _logprob_surprise(self, logprobs_summary: Mapping[str, float] | None) -> float:
        if not logprobs_summary or self._logprob_weight == 0.0:
            return 0.0

        normalized_terms: list[float] = []
        if "entropy" in logprobs_summary:
            entropy = max(0.0, float(logprobs_summary["entropy"]))
            normalized_terms.append(min(1.0, entropy / self._entropy_scale))
        if "mean_logprob" in logprobs_summary:
            mean_nll = max(0.0, -float(logprobs_summary["mean_logprob"]))
            normalized_terms.append(min(1.0, mean_nll / self._mean_nll_scale))
        if "min_logprob" in logprobs_summary:
            max_surprisal = max(0.0, -float(logprobs_summary["min_logprob"]))
            normalized_terms.append(min(1.0, max_surprisal / self._min_logprob_scale))

        if not normalized_terms:
            return 0.0

        mean_uncertainty = sum(normalized_terms) / len(normalized_terms)
        return min(1.0, max(0.0, self._logprob_weight * mean_uncertainty))


__all__ = [
    "DEFAULT_REWARD_WEIGHTS",
    "FogProbeTracker",
    "KeyValueWorkingMemory",
    "RewardWeights",
    "SurpriseGate",
    "ThresholdSurpriseGate",
    "WorkingMemory",
    "classify_episode_confusion_cell",
    "classify_step_confusion_cell",
    "compute_step_reward",
    "compute_terminal_reward",
]
