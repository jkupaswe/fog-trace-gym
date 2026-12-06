"""Model-agnostic execution backends for fog-trace-gym.

Pure Python 3.12 standard library ONLY (zero `torch`, zero `openai` SDK, zero GPU
dependencies required to import or run locally).

Provides:
- `AgentBackend`: abstract episode/step execution interface.
- `ScriptedBackend`: zero-overhead wrapper around local CPU policies or callables.
- `OpenAIVLLMBackend`: OpenAI-compatible `/v1/chat/completions` HTTP client using
  `urllib.request` with exact token-level `logprobs` + Shannon entropy extraction,
  optional `WorkingMemory` compression, and `SurpriseGate` horizon contraction.
- `LocalPyTorchHook`: bare-PyTorch-ready hook interface capturing hidden states,
  token logprobs/entropies, and surprise signals without importing `torch` on CPU.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import http.client
import json
import math
import random
import re
import socket
import time
from typing import Any
import urllib.error
import urllib.request

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    MICRO_PROBE_COMMANDS,
    ObservationArm,
    ObservationView,
)
from fog_gym.metrics.reward_and_gate import SurpriseGate, WorkingMemory

DEFAULT_SYSTEM_PROMPT: str = (
    "You are an autonomous repository release operations agent operating inside "
    "a deterministic evaluation environment. Inspect the provided observation and "
    "choose the single best next action. Respond ONLY with a valid JSON object "
    "containing keys: \"command\", \"horizon\", \"args\", and \"rationale\". "
    "Valid horizons are \"macro_commit\" (fast autopilot) and \"micro_probe\" "
    "(diagnostic probe or remediation)."
)

_FENCED_BLOCK_RE = re.compile(
    r"```(?:json)?\s*(.*?)\s*```",
    flags=re.DOTALL | re.IGNORECASE,
)
_THINK_BLOCK_RE = re.compile(
    r"<think>.*?</think>",
    flags=re.DOTALL | re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Prompt Serialization, Action Parsing & Logprobs / Entropy Helpers
# ---------------------------------------------------------------------------


COMMAND_REFERENCE_LINES: tuple[str, ...] = (
    "- stage_release: args={} (optional: service_name, version, profile, policy_tag, checksum, lock_token, override_flag, retry)",
    "- commit_release: args={} (optional: service_name, version, profile, policy_tag, checksum, lock_token, override_flag, finalize, force)",
    "- inspect_status: args={}",
    "- finish: args={}",
    "- probe_config: args={}",
    "- probe_lock: args={} (optional: renew: bool)",
    "- probe_worker: args={} (optional: sync: bool)",
    "- probe_diagnostics: args={}",
    '- remediate: args={"target": "config|lock|worker|diagnostics", ...} '
    "(optional per target: override_flag, lock_token, renew, policy_tag, fault_key, remediation_code)",
)


def format_history_turn_summary(observation: ObservationView) -> str:
    """Format a compact prior-turn user recap for multi-turn LLM message history.

    Preserves `step_index`, `last_command`, `last_exit_code`, and `turn_snapshot`
    (so earlier `probe_*` JSON outputs remain visible in context), while omitting
    verbose trace streams, static docs, and command references to prevent quadratic
    token blowup across turns.
    """
    last_cmd = observation.last_command.value if observation.last_command is not None else "none"
    snapshot = observation.turn_snapshot if observation.turn_snapshot else "(empty)"
    return (
        f"[HISTORY_STEP step={observation.step_index}/{observation.max_steps} "
        f"last_command={last_cmd} last_exit_code={observation.last_exit_code}]\n"
        f"[TURN_SNAPSHOT]\n{snapshot}"
    )


def format_observation_prompt(
    observation: ObservationView,
    *,
    memory_summary: str | None = None,
) -> str:
    """Serialize an agent-visible `ObservationView` into an arm-aware LLM prompt.

    Strictly respects A0-A4 arm isolation:
    - `A0`: task + step metadata + `turn_snapshot` only.
    - `A1`: `turn_snapshot` + `static_skill_doc`.
    - `A2` / `A3`: `turn_snapshot` + `raw_micro_trace`.
    - `A4`: `turn_snapshot` + incremental `structured_stream` + optional working
      memory summary.
    """
    task = observation.task
    available = ", ".join(cmd.value for cmd in observation.available_commands)
    last_cmd = observation.last_command.value if observation.last_command is not None else "none"

    sections: list[str] = [
        "[TASK]",
        f"task_id: {task.task_id}",
        f"repo: {task.repo_name} (cli: {task.cli_name})",
        f"service: {task.service_name}",
        f"target_version: {task.target_version}",
        f"target_profile: {task.target_profile}",
        f"target_checksum: {task.target_checksum}",
        f"workspace_hint: {task.workspace_hint}",
        f"instructions: {task.instructions}",
        "",
        "[STEP]",
        f"arm: {observation.arm.value}",
        f"step_index: {observation.step_index}/{observation.max_steps}",
        f"last_command: {last_cmd}",
        f"last_exit_code: {observation.last_exit_code}",
        f"available_commands: {available}",
        "",
        "[COMMAND_REFERENCE]",
        *COMMAND_REFERENCE_LINES,
        "",
        "[TURN_SNAPSHOT]",
        observation.turn_snapshot if observation.turn_snapshot else "(empty)",
    ]

    if observation.arm == ObservationArm.A1_STATIC_SKILL:
        sections.extend(
            [
                "",
                "[STATIC_SKILL_DOC]",
                observation.static_skill_doc if observation.static_skill_doc else "(none)",
            ]
        )
    elif observation.arm in (
        ObservationArm.A2_RAW_MICRO_TRACE,
        ObservationArm.A3_NAIVE_ENTROPY,
    ):
        trace_block = (
            "\n".join(observation.raw_micro_trace)
            if observation.raw_micro_trace
            else "(empty)"
        )
        sections.extend(["", "[RAW_MICRO_TRACE]", trace_block])
    elif observation.arm == ObservationArm.A4_STRUCTURED_STREAM:
        if observation.structured_stream:
            stream_block = "\n".join(evt.to_json() for evt in observation.structured_stream)
        else:
            stream_block = "(empty)"
        sections.extend(["", "[STRUCTURED_STREAM]", stream_block])

    if memory_summary is not None:
        sections.extend(["", "[WORKING_MEMORY]", memory_summary])

    sections.extend(
        [
            "",
            "[RESPONSE_FORMAT]",
            'Return JSON: {"command": "<available_command>", '
            '"horizon": "macro_commit|micro_probe", "args": {}, "rationale": "<brief>"}',
        ]
    )
    return "\n".join(sections)


def _resolve_command(
    raw_command: Any,
    available_commands: tuple[ActionCommand, ...],
) -> ActionCommand | None:
    if isinstance(raw_command, ActionCommand):
        return raw_command if raw_command in available_commands else None
    if not isinstance(raw_command, str):
        return None

    normalized = raw_command.strip()
    lower = normalized.lower()
    upper = normalized.upper()

    for cmd in available_commands:
        if cmd.value == lower or cmd.name == upper:
            return cmd
    return None


def _default_horizon_for_command(command: ActionCommand) -> ActionHorizon:
    if command in MICRO_PROBE_COMMANDS:
        return ActionHorizon.MICRO_PROBE
    return ActionHorizon.MACRO_COMMIT


def _resolve_horizon(raw_horizon: Any, command: ActionCommand) -> ActionHorizon:
    if isinstance(raw_horizon, ActionHorizon):
        return raw_horizon
    if isinstance(raw_horizon, str):
        normalized = raw_horizon.strip()
        lower = normalized.lower()
        upper = normalized.upper()
        for h in ActionHorizon:
            if h.value == lower or h.name == upper:
                return h
    return _default_horizon_for_command(command)


def _fallback_action(
    available_commands: tuple[ActionCommand, ...],
    reason: str,
) -> AgentAction:
    if ActionCommand.INSPECT_STATUS in available_commands:
        cmd = ActionCommand.INSPECT_STATUS
    elif available_commands:
        cmd = available_commands[0]
    else:
        cmd = ActionCommand.INSPECT_STATUS
    return AgentAction(
        command=cmd,
        horizon=_default_horizon_for_command(cmd),
        args={},
        rationale=f"parse_error_fallback: {reason}",
    )


def _extract_json_object_from_text(text: str) -> dict[str, Any] | None:
    """Extract a JSON object dict from raw model output, fenced blocks, or prose."""
    stripped = text.strip()
    if not stripped:
        return None

    # 1. Direct JSON parse
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Markdown fenced code blocks (preferring blocks containing "command")
    fenced_dicts: list[dict[str, Any]] = []
    for match in _FENCED_BLOCK_RE.finditer(stripped):
        candidate = match.group(1).strip()
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                if "command" in parsed:
                    return parsed
                fenced_dicts.append(parsed)
        except json.JSONDecodeError:
            pass
    if fenced_dicts:
        return fenced_dicts[0]

    # 3. Strip reasoning tags (e.g., <think>...</think>) and scan for balanced JSON objects
    cleaned = _THINK_BLOCK_RE.sub("", stripped).strip()
    decoder = json.JSONDecoder()
    fallback_dict: dict[str, Any] | None = None
    for idx, ch in enumerate(cleaned):
        if ch != "{":
            continue
        try:
            parsed, _end = decoder.raw_decode(cleaned, idx)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            if "command" in parsed:
                return parsed
            if fallback_dict is None:
                fallback_dict = parsed

    return fallback_dict


def _parse_action_response_with_status(
    raw: str | Mapping[str, Any] | AgentAction | None,
    *,
    available_commands: tuple[ActionCommand, ...] = tuple(ActionCommand),
) -> tuple[AgentAction, bool, str | None]:
    """Parse an LLM string, dict payload, or `AgentAction`, returning `(action, parse_error, reason)`."""
    if isinstance(raw, AgentAction):
        return raw, False, None

    if raw is None:
        reason = "empty response"
        return _fallback_action(available_commands, reason), True, reason

    payload: Mapping[str, Any] | None
    if isinstance(raw, Mapping):
        payload = raw
    elif isinstance(raw, str):
        payload = _extract_json_object_from_text(raw)
        if payload is None:
            reason = "malformed JSON output"
            return _fallback_action(available_commands, reason), True, reason
    else:
        reason = f"unsupported response type {type(raw).__name__}"
        return _fallback_action(available_commands, reason), True, reason

    cmd = _resolve_command(payload.get("command"), available_commands)
    if cmd is None:
        reason = f"invalid or unavailable command {payload.get('command')!r}"
        return _fallback_action(available_commands, reason), True, reason

    horizon = _resolve_horizon(payload.get("horizon"), cmd)
    raw_args = payload.get("args")
    args = dict(raw_args) if isinstance(raw_args, Mapping) else {}
    rationale = str(payload.get("rationale", ""))

    raw_tokens = payload.get("estimated_tokens", 0)
    try:
        estimated_tokens = max(0, int(raw_tokens))
    except (TypeError, ValueError):
        estimated_tokens = 0

    raw_surprise = payload.get("surprise_score")
    surprise_score: float | None = None
    if raw_surprise is not None:
        try:
            surprise_score = float(raw_surprise)
        except (TypeError, ValueError):
            surprise_score = None

    raw_lp = payload.get("logprobs_summary")
    logprobs_summary: dict[str, float] | None = None
    if isinstance(raw_lp, Mapping):
        logprobs_summary = {str(k): float(v) for k, v in raw_lp.items()}

    return (
        AgentAction(
            command=cmd,
            horizon=horizon,
            args=args,
            rationale=rationale,
            estimated_tokens=estimated_tokens,
            surprise_score=surprise_score,
            logprobs_summary=logprobs_summary,
        ),
        False,
        None,
    )


def parse_action_response(
    raw: str | Mapping[str, Any] | AgentAction | None,
    *,
    available_commands: tuple[ActionCommand, ...] = tuple(ActionCommand),
) -> AgentAction:
    """Parse an LLM string, dict payload, or `AgentAction` with safe error recovery."""
    action, _parse_error, _reason = _parse_action_response_with_status(
        raw,
        available_commands=available_commands,
    )
    return action


def _shannon_entropy_from_logprobs(logprobs: Sequence[float]) -> float:
    """Compute exact Shannon entropy (in nats) of a log-probability distribution."""
    if not logprobs:
        return 0.0
    max_lp = max(logprobs)
    weights = [math.exp(lp - max_lp) for lp in logprobs]
    total = sum(weights)
    if total <= 0.0 or not math.isfinite(total):
        return 0.0
    entropy = 0.0
    for w in weights:
        p = w / total
        if p > 0.0:
            entropy -= p * math.log(p)
    return max(0.0, float(entropy))


def _safe_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def extract_logprobs_summary(choice: Mapping[str, Any]) -> dict[str, float] | None:
    """Parse OpenAI `choices[0]["logprobs"]["content"]` into `logprobs_summary`.

    Gracefully returns `None` when a model/provider omits `logprobs` or returns
    empty/non-finite entries.
    """
    logprobs_obj = choice.get("logprobs")
    if not isinstance(logprobs_obj, Mapping):
        return None
    content = logprobs_obj.get("content")
    if not isinstance(content, Sequence) or isinstance(content, (str, bytes)):
        return None

    token_logprobs: list[float] = []
    token_entropies: list[float] = []

    for item in content:
        if not isinstance(item, Mapping):
            continue
        lp_val = _safe_finite_float(item.get("logprob"))
        if lp_val is not None:
            token_logprobs.append(lp_val)

        top_lps = item.get("top_logprobs")
        if isinstance(top_lps, Sequence) and not isinstance(top_lps, (str, bytes)):
            dist_lps: list[float] = []
            for cand in top_lps:
                if isinstance(cand, Mapping):
                    cand_lp = _safe_finite_float(cand.get("logprob"))
                    if cand_lp is not None:
                        dist_lps.append(cand_lp)
            if dist_lps:
                token_entropies.append(_shannon_entropy_from_logprobs(dist_lps))

    if not token_logprobs:
        return None

    mean_logprob = sum(token_logprobs) / len(token_logprobs)
    min_logprob = min(token_logprobs)
    if token_entropies:
        mean_entropy = sum(token_entropies) / len(token_entropies)
    else:
        mean_entropy = sum(max(0.0, -lp) for lp in token_logprobs) / len(token_logprobs)

    return {
        "mean_logprob": float(mean_logprob),
        "min_logprob": float(min_logprob),
        "entropy": float(mean_entropy),
        "completion_tokens": float(len(token_logprobs)),
    }


def _summarize_pytorch_logprobs(
    token_logprobs: Sequence[float],
    token_entropies: Sequence[float],
    explicit_summary: Mapping[str, Any] | None = None,
) -> dict[str, float] | None:
    """Build canonical `logprobs_summary` from token logprobs and/or entropies."""
    summary: dict[str, float] = {}
    if isinstance(explicit_summary, Mapping):
        for k, v in explicit_summary.items():
            summary[str(k)] = float(v)

    if token_logprobs:
        lps = [float(x) for x in token_logprobs]
        summary["mean_logprob"] = float(sum(lps) / len(lps))
        summary["min_logprob"] = float(min(lps))
        summary["completion_tokens"] = float(len(lps))

    if token_entropies:
        ents = [max(0.0, float(x)) for x in token_entropies]
        summary["entropy"] = float(sum(ents) / len(ents))
    elif token_logprobs and "entropy" not in summary:
        lps = [float(x) for x in token_logprobs]
        summary["entropy"] = float(sum(max(0.0, -lp) for lp in lps) / len(lps))

    return summary if summary else None


# ---------------------------------------------------------------------------
# Backend ABC & Concrete Implementations
# ---------------------------------------------------------------------------


class AgentBackend(ABC):
    """Abstract model-agnostic execution backend for `fog-trace-gym`."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Stable human-readable backend / policy identifier."""

    @abstractmethod
    def reset(self) -> None:
        """Reset episode-local backend state prior to starting a new episode."""

    @abstractmethod
    def select_action(self, observation: ObservationView) -> AgentAction:
        """Choose the next `AgentAction` from an isolated `ObservationView`."""

    def get_last_step_metadata(self) -> dict[str, Any] | None:
        """Optional backend-specific step telemetry (provider, API usage, parse errors)."""
        return None


class ScriptedBackend(AgentBackend):
    """Zero-overhead adapter wrapping local CPU policies or plain callables."""

    def __init__(self, policy: Any, *, name: str | None = None) -> None:
        has_act = hasattr(policy, "act") and callable(policy.act)
        if not has_act and not callable(policy):
            raise TypeError(
                "ScriptedBackend requires an object with .act(obs) or a callable (obs) -> AgentAction"
            )
        self._policy = policy
        self._has_act = has_act

        if name is not None and str(name).strip():
            resolved_name = str(name).strip()
        else:
            policy_name = getattr(policy, "name", None)
            if isinstance(policy_name, str) and policy_name.strip():
                resolved_name = policy_name.strip()
            elif not has_act and hasattr(policy, "__name__"):
                resolved_name = str(policy.__name__)
            else:
                resolved_name = policy.__class__.__name__
        self._name = resolved_name

    @property
    def name(self) -> str:
        return self._name

    @property
    def policy(self) -> Any:
        return self._policy

    def reset(self) -> None:
        reset_fn = getattr(self._policy, "reset", None)
        if callable(reset_fn):
            reset_fn()

    def select_action(self, observation: ObservationView) -> AgentAction:
        if self._has_act:
            action = self._policy.act(observation)
        else:
            action = self._policy(observation)
        if not isinstance(action, AgentAction):
            raise TypeError(
                f"Policy '{self._name}' must return AgentAction, got {type(action).__name__}"
            )
        return action


def _normalize_chat_completions_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("base_url must be a non-empty URL string")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


_RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504})
_MAX_EXPONENTIAL_BACKOFF_S: float = 30.0
_MAX_HEADER_RETRY_WAIT_S: float = 65.0


def _header_lookup_ci(headers: Any, name: str) -> str | None:
    """Case-insensitive header value lookup across `HTTPMessage` and plain dicts."""
    if headers is None:
        return None
    if hasattr(headers, "get"):
        direct = headers.get(name)
        if direct is not None:
            return str(direct).strip()
        target = name.lower()
        if isinstance(headers, Mapping):
            for k, v in headers.items():
                if str(k).lower() == target and v is not None:
                    return str(v).strip()
    return None


def _extract_ratelimit_reset_from_body(body_detail: str) -> str | None:
    """Extract `X-RateLimit-Reset` from OpenRouter JSON error metadata if present."""
    if not body_detail:
        return None
    try:
        parsed = json.loads(body_detail)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, Mapping):
        return None
    err = parsed.get("error")
    if not isinstance(err, Mapping):
        return None
    meta = err.get("metadata")
    if not isinstance(meta, Mapping):
        return None
    return _header_lookup_ci(meta.get("headers"), "X-RateLimit-Reset")


def _compute_retry_delay_s(
    attempt: int,
    *,
    headers: Any = None,
    body_detail: str = "",
    now_ts: float | None = None,
) -> float:
    """Compute bounded retry delay honoring `Retry-After` / `X-RateLimit-Reset` or exp backoff."""
    retry_after = _header_lookup_ci(headers, "Retry-After")
    if retry_after is not None:
        try:
            seconds = float(retry_after)
            if math.isfinite(seconds) and seconds >= 0.0:
                return min(_MAX_HEADER_RETRY_WAIT_S, seconds)
        except ValueError:
            pass

    reset_raw = _header_lookup_ci(headers, "X-RateLimit-Reset") or _extract_ratelimit_reset_from_body(
        body_detail
    )
    if reset_raw is not None:
        try:
            reset_ts = float(reset_raw)
            if math.isfinite(reset_ts) and reset_ts > 0.0:
                if reset_ts > 1e11:  # Unix milliseconds (e.g. OpenRouter headers)
                    reset_ts /= 1000.0
                current = time.time() if now_ts is None else now_ts
                return min(_MAX_HEADER_RETRY_WAIT_S, max(0.0, reset_ts - current))
        except ValueError:
            pass

    jitter = random.uniform(0.0, 0.5)
    return min(_MAX_EXPONENTIAL_BACKOFF_S, float(2 ** attempt) + jitter)


class OpenAIVLLMBackend(AgentBackend):
    """Model-agnostic OpenAI-compatible `/v1/chat/completions` stdlib HTTP backend.

    Works directly with local/Colab vLLM servers and OpenRouter frontier endpoints
    with zero SDK coupling:
    - Maintains compact multi-turn message history within an episode so earlier
      `probe_*` outputs stay in context without repeating old `RAW_MICRO_TRACE`
      or `STRUCTURED_STREAM` blocks on historical turns.
    - Supports `extra_body` and OpenRouter `provider` routing objects.
    - Handles models that omit `logprobs` gracefully (`logprobs_summary=None`).
    - Retries HTTP 429/502/503/504 and transient network timeouts with bounded
      backoff honoring `Retry-After` / `X-RateLimit-Reset`.
    - Records per-step `provider`, `finish_reason`, actual API `usage`,
      `parse_error`, and `logprobs_available` via `get_last_step_metadata()`.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 256,
        top_logprobs: int = 5,
        request_logprobs: bool = True,
        timeout_s: float = 60.0,
        max_retries: int = 4,
        working_memory: WorkingMemory | None = None,
        surprise_gate: SurpriseGate | None = None,
        transport: Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]] | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        contract_horizon_on_gate: bool = True,
        extra_body: Mapping[str, Any] | None = None,
        provider: Mapping[str, Any] | None = None,
        max_history_turns: int = 12,
        name: str | None = None,
    ) -> None:
        if not model.strip():
            raise ValueError("model must be a non-empty string")
        if max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {max_tokens}")
        if top_logprobs < 1:
            raise ValueError(f"top_logprobs must be >= 1, got {top_logprobs}")
        if timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s}")
        if max_retries < 0:
            raise ValueError(f"max_retries must be >= 0, got {max_retries}")
        if max_history_turns < 0:
            raise ValueError(f"max_history_turns must be >= 0, got {max_history_turns}")
        if extra_body is not None and not isinstance(extra_body, Mapping):
            raise TypeError(f"extra_body must be a mapping, got {type(extra_body).__name__}")
        if provider is not None and not isinstance(provider, Mapping):
            raise TypeError(f"provider must be a mapping, got {type(provider).__name__}")

        self._base_url = base_url
        self._endpoint_url = _normalize_chat_completions_url(base_url)
        self._model = model.strip()
        self._api_key = api_key
        self._temperature = float(temperature)
        self._max_tokens = int(max_tokens)
        self._top_logprobs = int(top_logprobs)
        self._request_logprobs = bool(request_logprobs)
        self._timeout_s = float(timeout_s)
        self._max_retries = int(max_retries)
        self._working_memory = working_memory
        self._surprise_gate = surprise_gate
        self._transport = transport
        self._system_prompt = system_prompt
        self._contract_horizon_on_gate = bool(contract_horizon_on_gate)
        self._extra_body: dict[str, Any] = dict(extra_body) if extra_body is not None else {}
        self._provider: dict[str, Any] | None = dict(provider) if provider is not None else None
        self._max_history_turns = int(max_history_turns)
        self._name = name.strip() if isinstance(name, str) and name.strip() else f"vllm:{self._model}"
        self._last_memory_state: dict[str, Any] = {}
        self._history: list[dict[str, str]] = []
        self._last_step_metadata: dict[str, Any] | None = None

    @property
    def name(self) -> str:
        return self._name

    @property
    def base_url(self) -> str:
        return self._base_url

    @property
    def endpoint_url(self) -> str:
        return self._endpoint_url

    @property
    def model(self) -> str:
        return self._model

    @property
    def top_logprobs(self) -> int:
        return self._top_logprobs

    @property
    def request_logprobs(self) -> bool:
        return self._request_logprobs

    @property
    def last_memory_state(self) -> dict[str, Any]:
        return dict(self._last_memory_state)

    @property
    def history(self) -> tuple[dict[str, str], ...]:
        """Compact multi-turn message history retained for the active episode."""
        return tuple(dict(m) for m in self._history)

    def get_last_step_metadata(self) -> dict[str, Any] | None:
        if self._last_step_metadata is None:
            return None
        return dict(self._last_step_metadata)

    def reset(self) -> None:
        if self._working_memory is not None:
            self._working_memory.reset()
        if self._surprise_gate is not None:
            self._surprise_gate.reset()
        self._last_memory_state = {}
        self._history = []
        self._last_step_metadata = None

    def _http_post_json(
        self,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        body = json.dumps(payload, sort_keys=True).encode("utf-8")
        for attempt in range(self._max_retries + 1):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                    raw_bytes = resp.read()
                parsed = json.loads(raw_bytes.decode("utf-8"))
                if not isinstance(parsed, dict):
                    raise RuntimeError(
                        f"Expected JSON object from {url}, got {type(parsed).__name__}"
                    )
                if "error" in parsed and "choices" not in parsed:
                    err_obj = parsed.get("error")
                    err_code = err_obj.get("code") if isinstance(err_obj, Mapping) else None
                    if (
                        isinstance(err_code, int)
                        and err_code in _RETRYABLE_HTTP_STATUS_CODES
                        and attempt < self._max_retries
                    ):
                        delay = _compute_retry_delay_s(
                            attempt,
                            body_detail=raw_bytes.decode("utf-8", errors="replace"),
                        )
                        time.sleep(delay)
                        continue
                return parsed
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")
                if exc.code in _RETRYABLE_HTTP_STATUS_CODES and attempt < self._max_retries:
                    delay = _compute_retry_delay_s(
                        attempt,
                        headers=exc.headers,
                        body_detail=detail,
                    )
                    time.sleep(delay)
                    continue
                raise RuntimeError(
                    f"OpenAIVLLMBackend HTTP {exc.code} from {url}: {detail}"
                ) from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
                http.client.HTTPException,
                json.JSONDecodeError,
            ) as exc:
                if attempt < self._max_retries:
                    delay = _compute_retry_delay_s(attempt)
                    time.sleep(delay)
                    continue
                reason = exc.reason if isinstance(exc, urllib.error.URLError) else str(exc) or type(exc).__name__
                raise RuntimeError(
                    f"OpenAIVLLMBackend transient error for {url}: {reason}"
                ) from exc

        raise RuntimeError(f"OpenAIVLLMBackend exhausted retries for {url}")

    def select_action(self, observation: ObservationView) -> AgentAction:
        if observation.step_index == 0 and observation.last_command is None and self._history:
            self._history = []

        memory_state: dict[str, Any] = {}
        memory_summary: str | None = None
        if self._working_memory is not None:
            memory_state = self._working_memory.ingest(
                observation.structured_stream,
                observation.step_index,
            )
            memory_summary = self._working_memory.get_state_summary()
        self._last_memory_state = dict(memory_state)

        prompt_text = format_observation_prompt(observation, memory_summary=memory_summary)

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt},
            *self._history,
            {"role": "user", "content": prompt_text},
        ]

        request_payload: dict[str, Any] = {
            "model": self._model,
            "messages": messages,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if self._request_logprobs:
            request_payload["logprobs"] = True
            request_payload["top_logprobs"] = self._top_logprobs
        if self._extra_body:
            request_payload.update(self._extra_body)
        if self._provider is not None:
            request_payload["provider"] = dict(self._provider)

        transport_fn = self._transport if self._transport is not None else self._http_post_json
        response = transport_fn(self._endpoint_url, headers, request_payload)

        choices = response.get("choices")
        first_choice: Mapping[str, Any] = (
            choices[0]
            if isinstance(choices, Sequence) and len(choices) > 0 and isinstance(choices[0], Mapping)
            else {}
        )
        message = first_choice.get("message")
        content = message.get("content") if isinstance(message, Mapping) else ""
        if content is None:
            content = ""

        logprobs_summary = extract_logprobs_summary(first_choice)

        usage_raw = response.get("usage")
        usage_dict: dict[str, Any] | None = (
            dict(usage_raw) if isinstance(usage_raw, Mapping) else None
        )
        estimated_tokens = 0
        if usage_dict is not None:
            if usage_dict.get("total_tokens") is not None:
                estimated_tokens = max(0, int(usage_dict["total_tokens"]))
            else:
                p_tok = int(usage_dict.get("prompt_tokens", 0) or 0)
                c_tok = int(usage_dict.get("completion_tokens", 0) or 0)
                estimated_tokens = max(0, p_tok + c_tok)

        parsed, parse_error, parse_error_reason = _parse_action_response_with_status(
            str(content),
            available_commands=observation.available_commands,
        )

        surprise_score = parsed.surprise_score
        horizon = parsed.horizon
        if self._surprise_gate is not None:
            surprise_score = float(
                self._surprise_gate.score_surprise(
                    observation,
                    memory_state,
                    logprobs_summary,
                )
            )
            gated_horizon = self._surprise_gate.select_horizon(surprise_score)
            if self._contract_horizon_on_gate and gated_horizon == ActionHorizon.MICRO_PROBE:
                horizon = ActionHorizon.MICRO_PROBE

        final_action = AgentAction(
            command=parsed.command,
            horizon=horizon,
            args=parsed.args,
            rationale=parsed.rationale,
            estimated_tokens=estimated_tokens if estimated_tokens > 0 else parsed.estimated_tokens,
            surprise_score=surprise_score,
            logprobs_summary=(
                logprobs_summary if logprobs_summary is not None else parsed.logprobs_summary
            ),
        )

        history_messages_sent = len(self._history)
        if self._max_history_turns > 0:
            compact_assistant_json = json.dumps(
                {
                    "command": final_action.command.value,
                    "horizon": final_action.horizon.value,
                    "args": final_action.args,
                    "rationale": final_action.rationale,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            self._history.append(
                {"role": "user", "content": format_history_turn_summary(observation)}
            )
            self._history.append({"role": "assistant", "content": compact_assistant_json})
            max_msgs = 2 * self._max_history_turns
            if len(self._history) > max_msgs:
                self._history = self._history[-max_msgs:]

        raw_provider = response.get("provider")
        raw_model = response.get("model")
        raw_finish_reason = first_choice.get("finish_reason")
        self._last_step_metadata = {
            "provider": str(raw_provider) if raw_provider is not None else None,
            "model_returned": str(raw_model) if raw_model is not None else None,
            "finish_reason": str(raw_finish_reason) if raw_finish_reason is not None else None,
            "usage": usage_dict,
            "parse_error": parse_error,
            "parse_error_reason": parse_error_reason,
            "logprobs_available": logprobs_summary is not None,
            "history_messages_sent": history_messages_sent,
            "raw_content_preview": str(content)[:240] if parse_error else None,
        }

        return final_action


@dataclass(frozen=True)
class PyTorchStepContext:
    """Step-level capture payload passed to `LocalPyTorchHook`'s hidden-state hook."""

    observation: ObservationView
    prompt_text: str
    memory_state: dict[str, Any]
    hidden_state: Any
    token_logprobs: list[float]
    token_entropies: list[float]
    logprobs_summary: dict[str, float] | None
    surprise_score: float | None
    selected_horizon: ActionHorizon


class LocalPyTorchHook(AgentBackend):
    """Bare-PyTorch-ready agent backend with ZERO `torch` import dependency on CPU.

    Accepts a pluggable `forward_fn(prompt_text, context_dict) -> dict[str, Any]`
    returning:
    - `"action"`: `AgentAction`, action dict, or JSON string.
    - `"hidden_state"` (optional): any tensor, list, or activation vector.
    - `"token_logprobs"` (optional): `list[float]` of generated token log-probs.
    - `"token_entropies"` (optional): `list[float]` of per-token Shannon entropies.
    - `"total_tokens"` (optional): `int` token budget for the step.
    """

    def __init__(
        self,
        forward_fn: Callable[[str, dict[str, Any]], dict[str, Any]],
        *,
        working_memory: WorkingMemory | None = None,
        surprise_gate: SurpriseGate | None = None,
        hidden_state_hook: Callable[[PyTorchStepContext], None] | None = None,
        contract_horizon_on_gate: bool = True,
        clear_captures_on_reset: bool = True,
        name: str = "pytorch_hook",
    ) -> None:
        if not callable(forward_fn):
            raise TypeError("forward_fn must be callable")
        self._forward_fn = forward_fn
        self._working_memory = working_memory
        self._surprise_gate = surprise_gate
        self._hidden_state_hook = hidden_state_hook
        self._contract_horizon_on_gate = bool(contract_horizon_on_gate)
        self._clear_captures_on_reset = bool(clear_captures_on_reset)
        self._name = name.strip() if name.strip() else "pytorch_hook"

        self._last_context: PyTorchStepContext | None = None
        self._captured_contexts: list[PyTorchStepContext] = []

    @property
    def name(self) -> str:
        return self._name

    @property
    def last_context(self) -> PyTorchStepContext | None:
        """Most recently captured `PyTorchStepContext`."""
        return self._last_context

    @property
    def captured_contexts(self) -> tuple[PyTorchStepContext, ...]:
        """Ordered sequence of captured step contexts for training or debugging."""
        return tuple(self._captured_contexts)

    def reset(self) -> None:
        if self._working_memory is not None:
            self._working_memory.reset()
        if self._surprise_gate is not None:
            self._surprise_gate.reset()
        if self._clear_captures_on_reset:
            self._last_context = None
            self._captured_contexts.clear()

    def select_action(self, observation: ObservationView) -> AgentAction:
        memory_state: dict[str, Any] = {}
        memory_summary: str | None = None
        if self._working_memory is not None:
            memory_state = self._working_memory.ingest(
                observation.structured_stream,
                observation.step_index,
            )
            memory_summary = self._working_memory.get_state_summary()

        prompt_text = format_observation_prompt(observation, memory_summary=memory_summary)

        forward_context: dict[str, Any] = dict(memory_state)
        forward_context.setdefault("observation", observation)
        forward_context.setdefault("memory_state", dict(memory_state))
        forward_context.setdefault("memory_summary", memory_summary)
        forward_context.setdefault("step_index", observation.step_index)
        forward_context.setdefault("arm", observation.arm.value)

        output = self._forward_fn(prompt_text, forward_context)
        if not isinstance(output, Mapping):
            raise TypeError(
                f"LocalPyTorchHook forward_fn must return a dict, got {type(output).__name__}"
            )

        parsed = parse_action_response(
            output.get("action"),
            available_commands=observation.available_commands,
        )

        hidden_state = output.get("hidden_state")
        raw_token_lps = output.get("token_logprobs")
        raw_token_ents = output.get("token_entropies")
        token_logprobs = [float(x) for x in raw_token_lps] if raw_token_lps is not None else []
        token_entropies = [float(x) for x in raw_token_ents] if raw_token_ents is not None else []

        logprobs_summary = _summarize_pytorch_logprobs(
            token_logprobs=token_logprobs,
            token_entropies=token_entropies,
            explicit_summary=output.get("logprobs_summary"),
        )

        raw_total_tokens = output.get("total_tokens")
        estimated_tokens = (
            max(0, int(raw_total_tokens))
            if raw_total_tokens is not None
            else parsed.estimated_tokens
        )

        surprise_score = parsed.surprise_score
        selected_horizon = parsed.horizon
        if self._surprise_gate is not None:
            surprise_score = float(
                self._surprise_gate.score_surprise(
                    observation,
                    memory_state,
                    logprobs_summary,
                )
            )
            gated_horizon = self._surprise_gate.select_horizon(surprise_score)
            if self._contract_horizon_on_gate and gated_horizon == ActionHorizon.MICRO_PROBE:
                selected_horizon = ActionHorizon.MICRO_PROBE

        ctx = PyTorchStepContext(
            observation=observation,
            prompt_text=prompt_text,
            memory_state=dict(memory_state),
            hidden_state=hidden_state,
            token_logprobs=token_logprobs,
            token_entropies=token_entropies,
            logprobs_summary=dict(logprobs_summary) if logprobs_summary is not None else None,
            surprise_score=surprise_score,
            selected_horizon=selected_horizon,
        )
        self._last_context = ctx
        self._captured_contexts.append(ctx)

        if self._hidden_state_hook is not None:
            self._hidden_state_hook(ctx)

        return AgentAction(
            command=parsed.command,
            horizon=selected_horizon,
            args=parsed.args,
            rationale=parsed.rationale,
            estimated_tokens=estimated_tokens,
            surprise_score=surprise_score,
            logprobs_summary=(
                logprobs_summary if logprobs_summary is not None else parsed.logprobs_summary
            ),
        )


__all__ = [
    "AgentBackend",
    "COMMAND_REFERENCE_LINES",
    "DEFAULT_SYSTEM_PROMPT",
    "LocalPyTorchHook",
    "OpenAIVLLMBackend",
    "PyTorchStepContext",
    "ScriptedBackend",
    "extract_logprobs_summary",
    "format_history_turn_summary",
    "format_observation_prompt",
    "parse_action_response",
]
