"""Isolated sidecar gym for continuous rate-of-change fog and local-differential gating."""

from __future__ import annotations

from lhopital_gym.env import (
    ALL_REGIMES,
    DEFAULT_LHOPITAL_WEIGHTS,
    LHopitalAction,
    LHopitalConfig,
    LHopitalEpisodeSummary,
    LHopitalObservation,
    LHopitalRegime,
    LHopitalRewardWeights,
    LHopitalStepRecord,
    LHopitalStreamEnv,
    build_lhopital_schedule,
)
from lhopital_gym.gates import (
    BlindMacroGate,
    LHopitalGate,
    NaiveOneStepDerivativeGate,
    SmoothedLHopitalConfig,
    SmoothedLHopitalGate,
    VLLMLHopitalGate,
    evaluate_gate_suite,
    load_gate_from_json,
    make_local_gate,
    parse_drain_points,
    run_lhopital_episode,
)

__all__ = [
    "ALL_REGIMES",
    "BlindMacroGate",
    "DEFAULT_LHOPITAL_WEIGHTS",
    "LHopitalAction",
    "LHopitalConfig",
    "LHopitalEpisodeSummary",
    "LHopitalGate",
    "LHopitalObservation",
    "LHopitalRegime",
    "LHopitalRewardWeights",
    "LHopitalStepRecord",
    "LHopitalStreamEnv",
    "NaiveOneStepDerivativeGate",
    "SmoothedLHopitalConfig",
    "SmoothedLHopitalGate",
    "VLLMLHopitalGate",
    "build_lhopital_schedule",
    "evaluate_gate_suite",
    "load_gate_from_json",
    "make_local_gate",
    "parse_drain_points",
    "run_lhopital_episode",
]
