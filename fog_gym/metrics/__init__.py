"""2x2 epistemic calibration rewards, surprise gating, and evaluation scoring."""

from fog_gym.metrics.reward_and_gate import (
    DEFAULT_REWARD_WEIGHTS,
    FogProbeTracker,
    KeyValueWorkingMemory,
    RewardWeights,
    SurpriseGate,
    ThresholdSurpriseGate,
    WorkingMemory,
    classify_episode_confusion_cell,
    classify_step_confusion_cell,
    compute_step_reward,
    compute_terminal_reward,
)
from fog_gym.metrics.scorer import (
    ConfusionMetrics,
    aggregate_episode_summaries,
    compute_confusion_metrics,
    summarize_episode,
)

__all__ = [
    "ConfusionMetrics",
    "DEFAULT_REWARD_WEIGHTS",
    "FogProbeTracker",
    "KeyValueWorkingMemory",
    "RewardWeights",
    "SurpriseGate",
    "ThresholdSurpriseGate",
    "WorkingMemory",
    "aggregate_episode_summaries",
    "classify_episode_confusion_cell",
    "classify_step_confusion_cell",
    "compute_confusion_metrics",
    "compute_step_reward",
    "compute_terminal_reward",
    "summarize_episode",
]
