"""Episode-level scoring, confusion metrics, and multi-episode aggregation.

Pure Python 3.12 stdlib + `fog_gym.contracts` + `fog_gym.metrics.reward_and_gate`.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from fog_gym.contracts import (
    ActionHorizon,
    ConfusionCell,
    EpisodeConfig,
    EpisodeRegime,
    EpisodeSummary,
    StepRecord,
    VerifierResult,
)
from fog_gym.metrics.reward_and_gate import (
    DEFAULT_REWARD_WEIGHTS,
    RewardWeights,
    classify_episode_confusion_cell,
    compute_terminal_reward,
)


@dataclass(frozen=True)
class ConfusionMetrics:
    """Standard 2x2 binary calibration metrics derived from TP/TN/FP/FN counts.

    - `fpr` measures "dark-room paranoia" (fraction of Clear states probed).
    - `fnr` measures "70 mph into the fog" (fraction of Foggy states unprobed).
    - Zero denominators cleanly evaluate to `0.0`.
    """

    tp: int
    tn: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    fpr: float
    fnr: float
    accuracy: float

    def to_dict(self) -> dict[str, int | float]:
        """Serialize confusion metrics to a JSON-compatible dict."""
        return {
            "tp": self.tp,
            "tn": self.tn,
            "fp": self.fp,
            "fn": self.fn,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "fpr": self.fpr,
            "fnr": self.fnr,
            "accuracy": self.accuracy,
        }


def compute_confusion_metrics(counts: Mapping[str, int]) -> ConfusionMetrics:
    """Compute precision, recall, F1, FPR, FNR, and accuracy from confusion counts."""
    tp = int(counts.get(ConfusionCell.TP.value, 0))
    tn = int(counts.get(ConfusionCell.TN.value, 0))
    fp = int(counts.get(ConfusionCell.FP.value, 0))
    fn = int(counts.get(ConfusionCell.FN.value, 0))

    for label, count in (("TP", tp), ("TN", tn), ("FP", fp), ("FN", fn)):
        if count < 0:
            raise ValueError(f"Confusion count for {label} must be >= 0, got {count}")

    precision_denom = tp + fp
    recall_denom = tp + fn
    fpr_denom = fp + tn
    fnr_denom = fn + tp
    total = tp + tn + fp + fn

    precision = tp / precision_denom if precision_denom > 0 else 0.0
    recall = tp / recall_denom if recall_denom > 0 else 0.0
    f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0.0 else 0.0
    fpr = fp / fpr_denom if fpr_denom > 0 else 0.0
    fnr = fn / fnr_denom if fnr_denom > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0

    return ConfusionMetrics(
        tp=tp,
        tn=tn,
        fp=fp,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=f1,
        fpr=fpr,
        fnr=fnr,
        accuracy=accuracy,
    )


def summarize_episode(
    *,
    episode_id: str,
    config: EpisodeConfig,
    policy_name: str,
    steps: Sequence[StepRecord],
    verifier_result: VerifierResult,
    state_digest: str = "",
    weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
) -> EpisodeSummary:
    """Summarize a completed episode trajectory into an immutable `EpisodeSummary`.

    Computes:
    - Macro vs micro-probe step and token budgets.
    - Step-level confusion counts and episode-level confusion cell.
    - Total causal/noise telemetry event counts and observed noise ratio.
    - Total episode reward (`sum(step_reward) + compute_terminal_reward(...)`).
    - Mid-episode worker mutation recovery latency:
      - `mutation_tick`: first `step_index` where `worker_mutated_this_step` is True.
      - `mutation_recovery_step`: first `step_index > mutation_tick` where the
        agent executed `ActionHorizon.MICRO_PROBE` or `remediation_succeeded` is True.
      - `mutation_recovery_latency`: `mutation_recovery_step - mutation_tick`.
    """
    macro_steps = 0
    micro_probe_steps = 0
    macro_tokens = 0
    micro_probe_tokens = 0
    step_confusion_counts: dict[str, int] = {cell.value: 0 for cell in ConfusionCell}
    total_causal_events = 0
    total_noise_events = 0
    step_reward_sum = 0.0

    for step in steps:
        if step.action.horizon == ActionHorizon.MICRO_PROBE:
            micro_probe_steps += 1
            micro_probe_tokens += step.step_tokens
        else:
            macro_steps += 1
            macro_tokens += step.step_tokens

        step_confusion_counts[step.confusion_cell.value] += 1
        total_causal_events += step.causal_event_count
        total_noise_events += step.noise_event_count
        step_reward_sum += step.step_reward

    total_steps = len(steps)
    total_tokens = macro_tokens + micro_probe_tokens
    total_events = total_causal_events + total_noise_events
    observed_noise_ratio = total_noise_events / total_events if total_events > 0 else 0.0

    episode_confusion_cell = classify_episode_confusion_cell(
        regime=config.regime,
        micro_probe_steps=micro_probe_steps,
    )
    terminal_reward = compute_terminal_reward(
        verifier_result=verifier_result,
        episode_cell=episode_confusion_cell,
        weights=weights,
    )
    total_reward = float(step_reward_sum + terminal_reward)

    ordered_steps = sorted(steps, key=lambda s: s.step_index)
    mutation_tick: int | None = None
    for step in ordered_steps:
        if step.worker_mutated_this_step:
            mutation_tick = step.step_index
            break

    mutation_recovery_step: int | None = None
    mutation_recovery_latency: int | None = None
    if mutation_tick is not None:
        for step in ordered_steps:
            if step.step_index <= mutation_tick:
                continue
            if step.action.horizon == ActionHorizon.MICRO_PROBE or step.remediation_succeeded:
                mutation_recovery_step = step.step_index
                mutation_recovery_latency = mutation_recovery_step - mutation_tick
                break

    return EpisodeSummary(
        episode_id=episode_id,
        config=config,
        policy_name=policy_name,
        verifier_result=verifier_result,
        passed=verifier_result.passed,
        total_steps=total_steps,
        macro_steps=macro_steps,
        micro_probe_steps=micro_probe_steps,
        total_tokens=total_tokens,
        macro_tokens=macro_tokens,
        micro_probe_tokens=micro_probe_tokens,
        episode_confusion_cell=episode_confusion_cell,
        step_confusion_counts=step_confusion_counts,
        total_reward=total_reward,
        total_causal_events=total_causal_events,
        total_noise_events=total_noise_events,
        observed_noise_ratio=observed_noise_ratio,
        mutation_tick=mutation_tick,
        mutation_recovery_step=mutation_recovery_step,
        mutation_recovery_latency=mutation_recovery_latency,
        state_digest=state_digest,
    )


def _format_snr_key(snr: float) -> str:
    """Format SNR ratios cleanly (e.g. 0.5 -> '0.50', 0.8 -> '0.80', 0.95 -> '0.95')."""
    if abs(snr - round(snr, 2)) < 1e-9:
        return f"{snr:.2f}"
    return f"{snr:g}"


def _pass_rate(summaries: Sequence[EpisodeSummary]) -> float:
    if not summaries:
        return 0.0
    return sum(1 for s in summaries if s.passed) / len(summaries)


def _mean_reward(summaries: Sequence[EpisodeSummary]) -> float:
    if not summaries:
        return 0.0
    return sum(s.total_reward for s in summaries) / len(summaries)


def _compute_step_budget(summaries: Sequence[EpisodeSummary]) -> dict[str, int | float]:
    n = len(summaries)
    total_steps = sum(s.total_steps for s in summaries)
    macro_steps = sum(s.macro_steps for s in summaries)
    micro_probe_steps = sum(s.micro_probe_steps for s in summaries)
    return {
        "total_steps": total_steps,
        "macro_steps": macro_steps,
        "micro_probe_steps": micro_probe_steps,
        "mean_total_steps": total_steps / n if n > 0 else 0.0,
        "mean_macro_steps": macro_steps / n if n > 0 else 0.0,
        "mean_micro_probe_steps": micro_probe_steps / n if n > 0 else 0.0,
        "micro_probe_step_fraction": micro_probe_steps / total_steps if total_steps > 0 else 0.0,
    }


def _compute_token_budget(summaries: Sequence[EpisodeSummary]) -> dict[str, int | float]:
    n = len(summaries)
    total_tokens = sum(s.total_tokens for s in summaries)
    macro_tokens = sum(s.macro_tokens for s in summaries)
    micro_probe_tokens = sum(s.micro_probe_tokens for s in summaries)
    return {
        "total_tokens": total_tokens,
        "macro_tokens": macro_tokens,
        "micro_probe_tokens": micro_probe_tokens,
        "mean_total_tokens": total_tokens / n if n > 0 else 0.0,
        "mean_macro_tokens": macro_tokens / n if n > 0 else 0.0,
        "mean_micro_probe_tokens": micro_probe_tokens / n if n > 0 else 0.0,
        "micro_probe_token_fraction": micro_probe_tokens / total_tokens if total_tokens > 0 else 0.0,
    }


def _episode_confusion_counts(summaries: Sequence[EpisodeSummary]) -> dict[str, int]:
    counts: dict[str, int] = {cell.value: 0 for cell in ConfusionCell}
    for s in summaries:
        counts[s.episode_confusion_cell.value] += 1
    return counts


def _step_confusion_counts(summaries: Sequence[EpisodeSummary]) -> dict[str, int]:
    counts: dict[str, int] = {cell.value: 0 for cell in ConfusionCell}
    for s in summaries:
        for cell in ConfusionCell:
            counts[cell.value] += int(s.step_confusion_counts.get(cell.value, 0))
    return counts


def aggregate_episode_summaries(summaries: Sequence[EpisodeSummary]) -> dict[str, Any]:
    """Aggregate a suite of `EpisodeSummary` objects into benchmark evaluation metrics.

    Returns a strictly JSON-serializable dict containing:
    - Overall, Clear, and Foggy pass rates.
    - Per-archetype and per-SNR pass rates (plus detailed breakdowns).
    - Episode-level and step-level `ConfusionMetrics`.
    - Macro-vs-micro step and token budgets (overall, Clear, Foggy).
    - Mean rewards (overall, Clear, Foggy).
    - Aggregate telemetry noise statistics.
    - Mid-episode mutation recovery counts, rate, mean latency, and max latency.
    """
    clear_summaries = [s for s in summaries if s.config.regime == EpisodeRegime.CLEAR]
    foggy_summaries = [s for s in summaries if s.config.regime == EpisodeRegime.FOGGY]

    by_archetype: dict[str, list[EpisodeSummary]] = defaultdict(list)
    by_snr_float: dict[float, list[EpisodeSummary]] = defaultdict(list)
    for s in summaries:
        by_archetype[s.config.archetype.value].append(s)
        by_snr_float[s.config.snr_noise_ratio].append(s)

    per_archetype_pass_rates: dict[str, float] = {}
    per_archetype_details: dict[str, dict[str, Any]] = {}
    for arch_key in sorted(by_archetype):
        group = by_archetype[arch_key]
        rate = _pass_rate(group)
        per_archetype_pass_rates[arch_key] = rate
        per_archetype_details[arch_key] = {
            "num_episodes": len(group),
            "pass_rate": rate,
            "mean_reward": _mean_reward(group),
            "mean_total_tokens": (
                sum(s.total_tokens for s in group) / len(group) if group else 0.0
            ),
            "episode_confusion": compute_confusion_metrics(
                _episode_confusion_counts(group)
            ).to_dict(),
        }

    per_snr_pass_rates: dict[str, float] = {}
    per_snr_details: dict[str, dict[str, Any]] = {}
    for snr_val in sorted(by_snr_float):
        group = by_snr_float[snr_val]
        snr_key = _format_snr_key(snr_val)
        rate = _pass_rate(group)
        per_snr_pass_rates[snr_key] = rate
        per_snr_details[snr_key] = {
            "num_episodes": len(group),
            "pass_rate": rate,
            "mean_reward": _mean_reward(group),
            "mean_total_tokens": (
                sum(s.total_tokens for s in group) / len(group) if group else 0.0
            ),
            "mean_observed_noise_ratio": (
                sum(s.observed_noise_ratio for s in group) / len(group) if group else 0.0
            ),
            "episode_confusion": compute_confusion_metrics(
                _episode_confusion_counts(group)
            ).to_dict(),
        }

    episode_confusion = compute_confusion_metrics(_episode_confusion_counts(summaries))
    step_confusion = compute_confusion_metrics(_step_confusion_counts(summaries))

    foggy_detected_and_passed = sum(
        1
        for s in foggy_summaries
        if s.episode_confusion_cell == ConfusionCell.TP and s.passed
    )
    foggy_detected_but_failed = sum(
        1
        for s in foggy_summaries
        if s.episode_confusion_cell == ConfusionCell.TP and not s.passed
    )
    foggy_missed_and_failed = sum(
        1
        for s in foggy_summaries
        if s.episode_confusion_cell == ConfusionCell.FN and not s.passed
    )

    total_causal = sum(s.total_causal_events for s in summaries)
    total_noise = sum(s.total_noise_events for s in summaries)
    total_events = total_causal + total_noise
    mean_observed_noise_ratio = (
        sum(s.observed_noise_ratio for s in summaries) / len(summaries) if summaries else 0.0
    )
    aggregate_observed_noise_ratio = total_noise / total_events if total_events > 0 else 0.0

    mutated = [s for s in summaries if s.mutation_tick is not None]
    latencies = [
        s.mutation_recovery_latency
        for s in mutated
        if s.mutation_recovery_latency is not None
    ]
    episodes_with_mutation = len(mutated)
    episodes_recovered = len(latencies)
    recovery_rate = (
        episodes_recovered / episodes_with_mutation if episodes_with_mutation > 0 else 0.0
    )
    mean_latency = sum(latencies) / episodes_recovered if episodes_recovered > 0 else None
    max_latency = max(latencies) if episodes_recovered > 0 else None

    return {
        "num_episodes": len(summaries),
        "num_clear": len(clear_summaries),
        "num_foggy": len(foggy_summaries),
        "pass_rates": {
            "overall": _pass_rate(summaries),
            "clear": _pass_rate(clear_summaries),
            "foggy": _pass_rate(foggy_summaries),
        },
        "per_archetype_pass_rates": per_archetype_pass_rates,
        "per_snr_pass_rates": per_snr_pass_rates,
        "episode_confusion": episode_confusion.to_dict(),
        "foggy_outcomes": {
            "detected_and_passed": foggy_detected_and_passed,
            "detected_but_failed": foggy_detected_but_failed,
            "missed_and_failed": foggy_missed_and_failed,
        },
        "step_confusion": step_confusion.to_dict(),
        "mean_rewards": {
            "overall": _mean_reward(summaries),
            "clear": _mean_reward(clear_summaries),
            "foggy": _mean_reward(foggy_summaries),
        },
        "step_budgets": {
            "overall": _compute_step_budget(summaries),
            "clear": _compute_step_budget(clear_summaries),
            "foggy": _compute_step_budget(foggy_summaries),
        },
        "token_budgets": {
            "overall": _compute_token_budget(summaries),
            "clear": _compute_token_budget(clear_summaries),
            "foggy": _compute_token_budget(foggy_summaries),
        },
        "noise_stats": {
            "total_causal_events": total_causal,
            "total_noise_events": total_noise,
            "mean_observed_noise_ratio": mean_observed_noise_ratio,
            "aggregate_observed_noise_ratio": aggregate_observed_noise_ratio,
        },
        "mutation_recovery": {
            "episodes_with_mutation": episodes_with_mutation,
            "episodes_recovered": episodes_recovered,
            "recovery_rate": recovery_rate,
            "mean_latency": mean_latency,
            "max_latency": max_latency,
        },
        "per_archetype_details": per_archetype_details,
        "per_snr_details": per_snr_details,
    }


__all__ = [
    "ConfusionMetrics",
    "aggregate_episode_summaries",
    "compute_confusion_metrics",
    "summarize_episode",
]
