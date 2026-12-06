"""Model-agnostic execution backends and balanced ablation harness for fog-trace-gym."""

from fog_gym.runner.backends import (
    AgentBackend,
    COMMAND_REFERENCE_LINES,
    DEFAULT_SYSTEM_PROMPT,
    LocalPyTorchHook,
    OpenAIVLLMBackend,
    PyTorchStepContext,
    ScriptedBackend,
    extract_logprobs_summary,
    format_history_turn_summary,
    format_observation_prompt,
    parse_action_response,
)
from fog_gym.runner.harness import (
    EpisodeScheduleItem,
    build_balanced_schedule,
    pack_run_archive,
    run_ablation_suite,
    run_episode,
)

__all__ = [
    "AgentBackend",
    "COMMAND_REFERENCE_LINES",
    "DEFAULT_SYSTEM_PROMPT",
    "EpisodeScheduleItem",
    "LocalPyTorchHook",
    "OpenAIVLLMBackend",
    "PyTorchStepContext",
    "ScriptedBackend",
    "build_balanced_schedule",
    "extract_logprobs_summary",
    "format_history_turn_summary",
    "format_observation_prompt",
    "pack_run_archive",
    "parse_action_response",
    "run_ablation_suite",
    "run_episode",
]
