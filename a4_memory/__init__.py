"""Isolated Stage 2A A4 Working-Memory Latch sidecar for fog-trace-gym.

Exports:
- Online sensory scoring & out-of-sample positional priors (`a4_memory.sensor`)
- Persistent rising-edge working-memory latch & prompt builder (`a4_memory.latch`)
- `AgentBackend`-compatible A4 execution backend & policy generators (`a4_memory.backend`)
"""

from __future__ import annotations

from a4_memory.backend import (
    A4LatchAgentBackend,
    BaselinePolicyAgentBackend,
    HFPolicyGenerator,
    MockA4PolicyGenerator,
    PolicyGenerationResult,
    PolicyGenerator,
    load_shared_hf_model,
    parse_policy_action_text,
    strip_think_blocks,
)
from a4_memory.latch import (
    A4Mode,
    LatchedEvent,
    ProbeHistoryEntry,
    VALID_A4_MODES,
    WorkingMemoryLatch,
    format_a4_observation_prompt,
    normalize_trace_fingerprint,
    summarize_probe_response,
    validate_a4_mode,
)
from a4_memory.sensor import (
    HFOnlineTraceScorer,
    MockOnlineTraceScorer,
    OnlineTraceScorer,
    POSITIONAL_BUCKETS,
    PositionalPrior,
    PriorSeededLHopitalGate,
    ScoredTraceLine,
    StepScoreBatch,
    UnsupervisedLOOPriorProvider,
    align_token_nlls_to_line_spans,
    bucket_for_line_index,
    build_trace_prompt_and_spans,
    extract_task_block,
    load_unlabeled_nll_streams_from_jsonl,
)
from a4_memory.spectral import (
    DEFAULT_SPECTRAL_FEATURES,
    FORBIDDEN_LENGTH_SHORTCUT_FEATURES,
    SpectralLineGate,
    compute_cross_step_ac_spectrum,
    extract_intra_line_spectral_features,
)
from a4_memory.synaptic_valve import (
    LHopitalSynapticValveGate,
    SynapticValveGate,
    TwoScaleSpectralSynapticValve,
    VALVE_FEATURE_NAMES,
    ValveAdamW,
    ValveDecision,
    extract_lhopital_valve_features,
)

__all__ = [
    "A4LatchAgentBackend",
    "A4Mode",
    "BaselinePolicyAgentBackend",
    "DEFAULT_SPECTRAL_FEATURES",
    "FORBIDDEN_LENGTH_SHORTCUT_FEATURES",
    "HFOnlineTraceScorer",
    "HFPolicyGenerator",
    "LHopitalSynapticValveGate",
    "LatchedEvent",
    "MockA4PolicyGenerator",
    "MockOnlineTraceScorer",
    "OnlineTraceScorer",
    "POSITIONAL_BUCKETS",
    "PolicyGenerationResult",
    "PolicyGenerator",
    "PositionalPrior",
    "PriorSeededLHopitalGate",
    "ProbeHistoryEntry",
    "ScoredTraceLine",
    "SpectralLineGate",
    "StepScoreBatch",
    "SynapticValveGate",
    "TwoScaleSpectralSynapticValve",
    "UnsupervisedLOOPriorProvider",
    "VALID_A4_MODES",
    "VALVE_FEATURE_NAMES",
    "ValveAdamW",
    "ValveDecision",
    "WorkingMemoryLatch",
    "align_token_nlls_to_line_spans",
    "bucket_for_line_index",
    "build_trace_prompt_and_spans",
    "compute_cross_step_ac_spectrum",
    "extract_intra_line_spectral_features",
    "extract_lhopital_valve_features",
    "extract_task_block",
    "format_a4_observation_prompt",
    "load_shared_hf_model",
    "load_unlabeled_nll_streams_from_jsonl",
    "normalize_trace_fingerprint",
    "parse_policy_action_text",
    "strip_think_blocks",
    "summarize_probe_response",
    "validate_a4_mode",
]
