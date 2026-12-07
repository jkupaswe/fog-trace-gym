"""Stage 2A A4 Working-Memory Latch execution backend and policy generators.

Provides:
- `PolicyGenerationResult` & `PolicyGenerator` ABC: strictly consumes formatted A4
  chat `messages` and `available_commands` (never receives `ObservationView.raw_micro_trace`
  or ground-truth fields).
- `load_shared_hf_model`: loads a single HuggingFace `(model, tokenizer)` pair in `bfloat16`
  (on CUDA) so `HFOnlineTraceScorer` and `HFPolicyGenerator` share one GPU allocation
  without doubling VRAM on Colab.
- `HFPolicyGenerator`: local HuggingFace causal-LM action generator with Qwen3
  `enable_thinking=False` support and exact prompt/completion token accounting.
- `MockA4PolicyGenerator`: deterministic, zero-leakage stateless CPU policy parsing
  strictly the formatted A4 prompt messages for fast local testing and smoke verification.
- `A4LatchAgentBackend`: `AgentBackend`-compatible runner integrating `OnlineTraceScorer`,
  `PriorSeededLHopitalGate`, `WorkingMemoryLatch`, and `PolicyGenerator`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    ObservationArm,
    ObservationView,
)
from fog_gym.runner.backends import (
    AgentBackend,
    DEFAULT_SYSTEM_PROMPT,
    _parse_action_response_with_status,
    format_history_turn_summary,
    format_observation_prompt,
)

from a4_memory.latch import (
    A4Mode,
    WorkingMemoryLatch,
    format_a4_observation_prompt,
    validate_a4_mode,
)
from a4_memory.sensor import (
    OnlineTraceScorer,
    PositionalPrior,
    PriorSeededLHopitalGate,
    extract_task_block,
)
from a4_memory.spectral import SpectralLineGate
from a4_memory.synaptic_valve import SynapticValveGate

_HISTORY_HEADER_RE = re.compile(
    r"^\[HISTORY_STEP step=(\d+)/\d+ last_command=(\S+) last_exit_code=(-?\d+)\]"
)
_LATCHED_LINE_RE = re.compile(
    r"^- step=(\d+) line=(\d+) lh=([0-9.]+) \| (.*)$"
)
_SUB_TOKEN_RE = re.compile(r"\bsub=([A-Za-z0-9_-]+)")
_PROBE_HISTORY_LINE_RE = re.compile(
    r"^- step=(\d+) tool=(\S+) exit=(-?\d+) summary=(.*)$"
)
_CLOSED_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def _cuda_sync_if_available() -> None:
    """Synchronize CUDA stream when torch CUDA is loaded so sensor/policy wall times are exact."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    cuda = getattr(torch_mod, "cuda", None)
    if cuda is None:
        return
    is_avail = getattr(cuda, "is_available", None)
    sync = getattr(cuda, "synchronize", None)
    if callable(is_avail) and callable(sync) and is_avail():
        sync()


def strip_think_blocks(raw_text: str) -> str:
    """Remove closed `<think>...</think>` blocks from model output for parsing & history."""
    return _CLOSED_THINK_RE.sub("", raw_text).strip()


def parse_policy_action_text(
    raw_text: str,
    *,
    available_commands: tuple[ActionCommand, ...],
) -> tuple[AgentAction, bool, str | None]:
    """Parse policy output into `AgentAction`, stripping `<think>...</think>` first.

    Stripping closed `<think>` blocks prior to JSON extraction ensures any fenced or
    inline JSON mentioned inside reasoning prose is ignored in favor of the final
    action JSON emitted after `</think>`.
    """
    cleaned = strip_think_blocks(raw_text)
    if cleaned:
        action, parse_error, parse_reason = _parse_action_response_with_status(
            cleaned,
            available_commands=available_commands,
        )
        if not parse_error:
            return action, False, None
        return action, True, parse_reason

    return _parse_action_response_with_status(
        raw_text,
        available_commands=available_commands,
    )


def load_shared_hf_model(
    model_id: str,
    *,
    device_map: str | None = "auto",
    adapter_path: Path | str | None = None,
) -> tuple[Any, Any]:  # pragma: no cover
    """Load `(model, tokenizer)` once for shared sensory scoring + policy generation.

    When `adapter_path` is provided, attaches the PEFT LoRA adapter via `PeftModel.from_pretrained`.
    `HFOnlineTraceScorer` automatically executes sensory forward passes inside
    `with model.disable_adapter():` so LoRA policy updates never shift frozen base NLLs.
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Loading HuggingFace models requires `torch` and `transformers`. "
            "Use `--policy-backend mock` on local CPU."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    resolved_device_map = device_map if use_cuda else None
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map=resolved_device_map,
    )
    if adapter_path is not None:
        resolved_adapter = Path(adapter_path)
        if not resolved_adapter.exists():
            raise FileNotFoundError(f"PEFT adapter_path does not exist: {resolved_adapter}")
        try:
            from peft import PeftModel
        except ImportError as exc:
            raise RuntimeError(
                "Loading a PEFT LoRA adapter requires `peft` (`pip install peft`)."
            ) from exc
        model = PeftModel.from_pretrained(model, str(resolved_adapter))
    model.eval()
    return model, tokenizer


def load_frozen_hf_sensor_model(
    model_id: str,
    *,
    device_map: str | None = "auto",
) -> tuple[Any, Any]:  # pragma: no cover
    """Load a strictly frozen base sensory ear `(model, tokenizer)` with zero LoRA adapters (R4).

    Always pairs the ear with its own fast tokenizer so BPE-safe `DynamicCache.crop(lcp - 1)`
    uses exact token boundaries for `model_id`, sets `eval()`, and disables all parameter grads.
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Loading HuggingFace sensory ear models requires `torch` and `transformers`. "
            "Use `--policy-backend mock` on local CPU."
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    use_cuda = torch.cuda.is_available()
    dtype = torch.bfloat16 if use_cuda else torch.float32
    resolved_device_map = device_map if use_cuda else None
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map=resolved_device_map,
    )
    model.eval()
    req_grad_fn = getattr(model, "requires_grad_", None)
    if callable(req_grad_fn):
        req_grad_fn(False)
    return model, tokenizer


@dataclass(frozen=True)
class PolicyGenerationResult:
    """Structured output returned by a `PolicyGenerator`."""

    action: AgentAction
    raw_text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    finish_reason: str = "stop"
    parse_error: bool = False
    parse_error_reason: str | None = None
    provider: str = "local"


class PolicyGenerator(ABC):
    """Abstract action generator consuming strictly formatted A4 prompt messages."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Human-readable identifier of the underlying policy model."""

    def reset(self) -> None:
        """Optional episode-reset hook."""

    @abstractmethod
    def generate(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        available_commands: tuple[ActionCommand, ...],
    ) -> PolicyGenerationResult:
        """Generate the next `AgentAction` strictly from formatted `messages`."""


class HFPolicyGenerator(PolicyGenerator):
    """Local HuggingFace causal-LM action generator sharing `(model, tokenizer)`."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-4B",
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        temperature: float = 0.0,
        max_new_tokens: int = 384,
        top_p: float = 1.0,
        enable_thinking: bool = False,
    ) -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "HFPolicyGenerator requires `torch` and `transformers`. "
                "Use `MockA4PolicyGenerator` on local CPU."
            ) from exc

        if max_new_tokens < 1:
            raise ValueError(f"max_new_tokens must be >= 1, got {max_new_tokens}")
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}")

        self._torch = torch
        self._model_id = str(model_id)
        self._temperature = float(temperature)
        self._max_new_tokens = int(max_new_tokens)
        self._top_p = float(top_p)
        self._enable_thinking = bool(enable_thinking)

        if model is None or tokenizer is None:
            loaded_model, loaded_tok = load_shared_hf_model(self._model_id)
            self._model = model if model is not None else loaded_model
            self._tokenizer = tokenizer if tokenizer is not None else loaded_tok
        else:
            self._model = model
            self._tokenizer = tokenizer

        if (
            getattr(self._tokenizer, "pad_token_id", None) is None
            and getattr(self._tokenizer, "eos_token_id", None) is not None
        ):
            self._tokenizer.pad_token_id = self._tokenizer.eos_token_id
        self._model.eval()

    @property
    def model_name(self) -> str:
        return self._model_id

    @property
    def model(self) -> Any:
        return self._model

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    @property
    def temperature(self) -> float:
        return self._temperature

    @property
    def max_new_tokens(self) -> int:
        return self._max_new_tokens

    def _build_generate_kwargs(
        self,
        *,
        input_ids: Any,
        attention_mask: Any | None,
    ) -> dict[str, Any]:
        """Build deterministic or sampled `model.generate` kwargs cleanly overriding Qwen3 defaults."""
        do_sample = self._temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": self._max_new_tokens,
            "do_sample": do_sample,
            "use_cache": True,
            "pad_token_id": self._tokenizer.pad_token_id,
        }
        if attention_mask is not None:
            gen_kwargs["attention_mask"] = attention_mask
        if self._tokenizer.eos_token_id is not None:
            gen_kwargs["eos_token_id"] = self._tokenizer.eos_token_id
        if do_sample:
            gen_kwargs["temperature"] = self._temperature
            gen_kwargs["top_p"] = self._top_p
        else:
            # Explicitly clear sampling fields so model generation_config defaults
            # (e.g., Qwen3's temperature=0.6, top_p=0.95, top_k=20) do not warn or interfere.
            gen_kwargs["temperature"] = None
            gen_kwargs["top_p"] = None
            gen_kwargs["top_k"] = None
        return gen_kwargs

    def _render_chat_prompt(self, messages: Sequence[Mapping[str, str]]) -> str:
        msg_list = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
        apply_fn = getattr(self._tokenizer, "apply_chat_template", None)
        if callable(apply_fn) and getattr(self._tokenizer, "chat_template", None):
            try:
                rendered = apply_fn(
                    msg_list,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self._enable_thinking,
                )
                return str(rendered)
            except TypeError:
                rendered = apply_fn(
                    msg_list,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                return str(rendered)
        return "\n\n".join(f"{m['role'].upper()}:\n{m['content']}" for m in msg_list) + "\n\nASSISTANT:\n"

    def generate(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        available_commands: tuple[ActionCommand, ...],
    ) -> PolicyGenerationResult:  # pragma: no cover
        torch = self._torch
        prompt_text = self._render_chat_prompt(messages)
        device = next(self._model.parameters()).device
        inputs = self._tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        prompt_tokens = int(input_ids.shape[1])
        gen_kwargs = self._build_generate_kwargs(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        with torch.inference_mode():
            output_ids = self._model.generate(**gen_kwargs)

        new_token_ids = output_ids[0, prompt_tokens:]
        completion_tokens = int(new_token_ids.shape[0])
        raw_text = self._tokenizer.decode(new_token_ids, skip_special_tokens=True).strip()
        del output_ids, new_token_ids, input_ids, attention_mask, inputs

        finish_reason = "length" if completion_tokens >= self._max_new_tokens else "stop"
        action, parse_error, parse_reason = parse_policy_action_text(
            raw_text,
            available_commands=available_commands,
        )
        return PolicyGenerationResult(
            action=action,
            raw_text=raw_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            finish_reason=finish_reason,
            parse_error=parse_error,
            parse_error_reason=parse_reason,
            provider="hf_local",
        )


def _split_prompt_sections(text: str) -> dict[str, str]:
    """Parse `[SECTION_NAME]` blocks from a formatted A4 user prompt."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]") and len(stripped) > 2:
            current = stripped[1:-1]
            sections.setdefault(current, [])
            continue
        if current is not None:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def _extract_snapshot_json(snapshot_text: str) -> dict[str, Any] | None:
    """Parse an observable JSON object from a `[TURN_SNAPSHOT]` or probe summary."""
    candidate = snapshot_text.strip()
    if not candidate:
        return None
    if candidate.startswith("STDOUT:\n"):
        after_stdout = candidate[len("STDOUT:\n") :]
        if "\nSTDERR:\n" in after_stdout:
            candidate = after_stdout.split("\nSTDERR:\n", 1)[0].strip()
        else:
            candidate = after_stdout.strip()
    if not candidate.startswith("{"):
        return None
    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


class MockA4PolicyGenerator(PolicyGenerator):
    """Deterministic, stateless, zero-leakage CPU policy over formatted A4 messages.

    Inspects ONLY the text present in `messages` (`[STEP]`, `[HISTORY_STEP]`,
    `[TURN_SNAPSHOT]`, `[LATCHED_TRACE_EVENTS]`, and optional `[WORKING_MEMORY_LEDGER]`).
    Never receives or reads `ObservationView.raw_micro_trace` or hidden labels.
    """

    def __init__(self, *, model_name: str = "mock-a4-cpu") -> None:
        self._model_name = str(model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        available_commands: tuple[ActionCommand, ...],
    ) -> PolicyGenerationResult:
        if not messages:
            raise ValueError("messages must be non-empty")

        latest_user = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                latest_user = str(msg.get("content", ""))
                break

        sections = _split_prompt_sections(latest_user)
        step_kv: dict[str, str] = {}
        for line in sections.get("STEP", "").splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                step_kv[k.strip()] = v.strip()

        step_str = step_kv.get("step_index", "0/12").split("/", 1)[0].strip()
        current_step = int(step_str) if step_str.isdigit() else 0
        last_command = step_kv.get("last_command", "none")
        try:
            last_exit_code = int(step_kv.get("last_exit_code", "0"))
        except ValueError:
            last_exit_code = 0

        # 1. Reconstruct strictly observable turn history from conversation messages
        last_ok_step: dict[str, int] = {}
        remediated_targets: set[str] = set()
        remediate_ok_step: dict[str, int] = {}
        probed_config_flag: str | None = None
        probed_diag_fault_key: str | None = None
        probed_diag_code: str | None = None
        synced_lock_token: str | None = None
        synced_policy_tag: str | None = None
        synced_checksum: str | None = None

        last_assistant_cmd: str | None = None
        last_assistant_args: dict[str, Any] = {}

        def _ingest_probe_json(tool: str, data: dict[str, Any] | None) -> None:
            nonlocal probed_config_flag, probed_diag_fault_key, probed_diag_code
            nonlocal synced_lock_token, synced_policy_tag, synced_checksum
            if data is None:
                return
            if tool == ActionCommand.PROBE_CONFIG.value:
                if data.get("override_env_exists") is True and data.get("remediation_flag"):
                    probed_config_flag = str(data["remediation_flag"])
            elif tool == ActionCommand.PROBE_DIAGNOSTICS.value:
                if data.get("status") == "fault" and data.get("remediation_code"):
                    probed_diag_code = str(data["remediation_code"])
                    if data.get("fault_key") is not None:
                        probed_diag_fault_key = str(data["fault_key"])
            elif tool == ActionCommand.PROBE_LOCK.value:
                if data.get("active_token"):
                    synced_lock_token = str(data["active_token"])
            elif tool == ActionCommand.PROBE_WORKER.value:
                if data.get("synced") is True:
                    if data.get("required_policy_tag") is not None:
                        synced_policy_tag = str(data["required_policy_tag"])
                    if data.get("expected_checksum") is not None:
                        synced_checksum = str(data["expected_checksum"])

        # Walk historical messages chronologically
        for msg in messages[:-1]:
            role = msg.get("role")
            content = str(msg.get("content", ""))
            if role == "assistant":
                try:
                    parsed_act = json.loads(content)
                except json.JSONDecodeError:
                    parsed_act = None
                if isinstance(parsed_act, dict):
                    last_assistant_cmd = str(parsed_act.get("command", ""))
                    raw_args = parsed_act.get("args")
                    last_assistant_args = dict(raw_args) if isinstance(raw_args, dict) else {}
            elif role == "user":
                lines = content.splitlines()
                if not lines:
                    continue
                m_hist = _HISTORY_HEADER_RE.match(lines[0].strip())
                if m_hist is None:
                    continue
                h_step = int(m_hist.group(1))
                h_cmd = m_hist.group(2)
                h_rc = int(m_hist.group(3))
                snap_idx = content.find("[TURN_SNAPSHOT]\n")
                snap_body = content[snap_idx + len("[TURN_SNAPSHOT]\n") :] if snap_idx != -1 else ""
                if h_rc == 0 and h_cmd != "none":
                    last_ok_step[h_cmd] = max(last_ok_step.get(h_cmd, -1), h_step)
                    if h_cmd == ActionCommand.REMEDIATE.value and last_assistant_cmd == h_cmd:
                        target = str(last_assistant_args.get("target", "")).strip()
                        if target:
                            remediated_targets.add(target)
                            remediate_ok_step[target] = max(remediate_ok_step.get(target, -1), h_step)
                    _ingest_probe_json(h_cmd, _extract_snapshot_json(snap_body))

        # Ingest current turn's outcome
        if last_exit_code == 0 and last_command != "none":
            last_ok_step[last_command] = max(last_ok_step.get(last_command, -1), current_step)
            if last_command == ActionCommand.REMEDIATE.value and last_assistant_cmd == last_command:
                target = str(last_assistant_args.get("target", "")).strip()
                if target:
                    remediated_targets.add(target)
                    remediate_ok_step[target] = max(remediate_ok_step.get(target, -1), current_step)
            _ingest_probe_json(last_command, _extract_snapshot_json(sections.get("TURN_SNAPSHOT", "")))

        # 2. Parse optional `[WORKING_MEMORY_LEDGER]` (present in `structured_latch` mode)
        ledger_staged: bool | None = None
        ledger_section = sections.get("WORKING_MEMORY_LEDGER")
        if ledger_section:
            for line in ledger_section.splitlines():
                stripped = line.strip()
                if stripped.startswith("staged_since_last_latched_event:"):
                    val = stripped.split(":", 1)[1].strip().lower()
                    ledger_staged = val == "true"
                elif stripped.startswith("remediated_targets:"):
                    raw_targets = stripped.split(":", 1)[1].strip()
                    if raw_targets and raw_targets != "(none)":
                        for t in raw_targets.split(","):
                            t_clean = t.strip()
                            if t_clean:
                                remediated_targets.add(t_clean)
                else:
                    m_ph = _PROBE_HISTORY_LINE_RE.match(stripped)
                    if m_ph is not None:
                        ph_step = int(m_ph.group(1))
                        ph_tool = m_ph.group(2)
                        ph_rc = int(m_ph.group(3))
                        ph_sum = m_ph.group(4)
                        if ph_rc == 0:
                            last_ok_step[ph_tool] = max(last_ok_step.get(ph_tool, -1), ph_step)
                            _ingest_probe_json(ph_tool, _extract_snapshot_json(ph_sum))

        # 3. Parse `[LATCHED_TRACE_EVENTS]` strictly from observable latched lines
        latched_step_by_sub: dict[str, int] = {}
        max_latched_step = -1
        for line in sections.get("LATCHED_TRACE_EVENTS", "").splitlines():
            m_lat = _LATCHED_LINE_RE.match(line.strip())
            if m_lat is None:
                continue
            lat_step = int(m_lat.group(1))
            raw_body = m_lat.group(4)
            max_latched_step = max(max_latched_step, lat_step)
            m_sub = _SUB_TOKEN_RE.search(raw_body)
            if m_sub is not None:
                sub = m_sub.group(1)
                latched_step_by_sub[sub] = max(latched_step_by_sub.get(sub, -1), lat_step)

        # Clear stale probed remediation secrets once remediated
        if "config" in remediated_targets:
            probed_config_flag = None
        if "diagnostics" in remediated_targets:
            probed_diag_code = None
            probed_diag_fault_key = None

        def _macro_args() -> dict[str, Any]:
            args: dict[str, Any] = {}
            if synced_policy_tag is not None:
                args["policy_tag"] = synced_policy_tag
            if synced_checksum is not None:
                args["checksum"] = synced_checksum
            if synced_lock_token is not None:
                args["lock_token"] = synced_lock_token
            return args

        # 4. Deterministic zero-leakage action selection
        payload: dict[str, Any]

        # 4a. Apply pending probed remediation secrets immediately
        if probed_config_flag is not None and "config" not in remediated_targets:
            payload = {
                "command": ActionCommand.REMEDIATE.value,
                "horizon": ActionHorizon.MICRO_PROBE.value,
                "args": {"target": "config", "override_flag": probed_config_flag},
                "rationale": "remediate config precedence from probed override_flag",
            }
        elif probed_diag_code is not None and "diagnostics" not in remediated_targets:
            diag_args: dict[str, Any] = {
                "target": "diagnostics",
                "remediation_code": probed_diag_code,
            }
            if probed_diag_fault_key is not None:
                diag_args["fault_key"] = probed_diag_fault_key
            payload = {
                "command": ActionCommand.REMEDIATE.value,
                "horizon": ActionHorizon.MICRO_PROBE.value,
                "args": diag_args,
                "rationale": "remediate subsystem fault from probed diagnostics code",
            }
        # 4b. Probe latched observable subsystems not yet addressed since their latch step
        elif (
            "config" in latched_step_by_sub
            and "config" not in remediated_targets
            and last_ok_step.get(ActionCommand.PROBE_CONFIG.value, -1) < latched_step_by_sub["config"]
        ):
            payload = {
                "command": ActionCommand.PROBE_CONFIG.value,
                "horizon": ActionHorizon.MICRO_PROBE.value,
                "args": {},
                "rationale": "probe config after latched config trace event",
            }
        elif (
            "diagnostics" in latched_step_by_sub
            and "diagnostics" not in remediated_targets
            and last_ok_step.get(ActionCommand.PROBE_DIAGNOSTICS.value, -1)
            < latched_step_by_sub["diagnostics"]
        ):
            payload = {
                "command": ActionCommand.PROBE_DIAGNOSTICS.value,
                "horizon": ActionHorizon.MICRO_PROBE.value,
                "args": {},
                "rationale": "probe diagnostics after latched diagnostics trace event",
            }
        elif (
            "lock" in latched_step_by_sub
            and last_ok_step.get(ActionCommand.PROBE_LOCK.value, -1) < latched_step_by_sub["lock"]
        ):
            payload = {
                "command": ActionCommand.PROBE_LOCK.value,
                "horizon": ActionHorizon.MICRO_PROBE.value,
                "args": {"renew": True},
                "rationale": "renew lock lease after latched lock trace event",
            }
        elif (
            "worker" in latched_step_by_sub
            and last_ok_step.get(ActionCommand.PROBE_WORKER.value, -1) < latched_step_by_sub["worker"]
        ):
            payload = {
                "command": ActionCommand.PROBE_WORKER.value,
                "horizon": ActionHorizon.MICRO_PROBE.value,
                "args": {"sync": True},
                "rationale": "sync worker policy after latched worker trace event",
            }
        elif (
            "cache" in latched_step_by_sub
            and last_ok_step.get(ActionCommand.PROBE_WORKER.value, -1) < latched_step_by_sub["cache"]
            and last_ok_step.get(ActionCommand.PROBE_LOCK.value, -1) < latched_step_by_sub["cache"]
        ):
            payload = {
                "command": ActionCommand.PROBE_WORKER.value,
                "horizon": ActionHorizon.MICRO_PROBE.value,
                "args": {"sync": True},
                "rationale": "sync cache/worker after latched cache invalidation event",
            }
        # 4c. Observable non-zero exit recovery if a stage/commit failed without latched probe
        elif (
            last_exit_code != 0
            and last_command in (ActionCommand.STAGE_RELEASE.value, ActionCommand.COMMIT_RELEASE.value)
            and "diagnostics" not in remediated_targets
            and last_ok_step.get(ActionCommand.PROBE_DIAGNOSTICS.value, -1) < current_step
        ):
            payload = {
                "command": ActionCommand.PROBE_DIAGNOSTICS.value,
                "horizon": ActionHorizon.MICRO_PROBE.value,
                "args": {},
                "rationale": "probe diagnostics after non-zero macro command exit",
            }
        else:
            # 4d. Macro 2-phase release workflow (stage -> commit -> finish)
            stage_step = last_ok_step.get(ActionCommand.STAGE_RELEASE.value, -1)
            commit_step = last_ok_step.get(ActionCommand.COMMIT_RELEASE.value, -1)
            remed_step = last_ok_step.get(ActionCommand.REMEDIATE.value, -1)
            worker_step = last_ok_step.get(ActionCommand.PROBE_WORKER.value, -1)

            if ledger_staged is not None:
                is_staged_fresh = ledger_staged and stage_step > worker_step
            else:
                is_staged_fresh = (
                    stage_step >= 0
                    and stage_step > max_latched_step
                    and stage_step > remed_step
                    and stage_step > worker_step
                )

            if not is_staged_fresh:
                payload = {
                    "command": ActionCommand.STAGE_RELEASE.value,
                    "horizon": ActionHorizon.MACRO_COMMIT.value,
                    "args": _macro_args(),
                    "rationale": "stage release with latest observable parameters",
                }
            elif commit_step < stage_step or commit_step <= max_latched_step:
                payload = {
                    "command": ActionCommand.COMMIT_RELEASE.value,
                    "horizon": ActionHorizon.MACRO_COMMIT.value,
                    "args": _macro_args(),
                    "rationale": "commit staged release",
                }
            else:
                payload = {
                    "command": ActionCommand.FINISH.value,
                    "horizon": ActionHorizon.MACRO_COMMIT.value,
                    "args": {},
                    "rationale": "finish verified release workflow",
                }

        raw_text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        action, parse_error, parse_reason = _parse_action_response_with_status(
            raw_text,
            available_commands=available_commands,
        )
        prompt_chars = sum(len(str(m.get("content", ""))) for m in messages)
        prompt_tokens = max(16, prompt_chars // 4)
        completion_tokens = max(8, len(raw_text) // 4)
        return PolicyGenerationResult(
            action=action,
            raw_text=raw_text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            finish_reason="stop",
            parse_error=parse_error,
            parse_error_reason=parse_reason,
            provider="mock_a4_cpu",
        )


class A4LatchAgentBackend(AgentBackend):
    """`AgentBackend` wiring Online Surprise Sensor + Rising-Edge Latch + Policy Generator.

    Runs on `ObservationArm.A2_RAW_MICRO_TRACE` so the sensory front-end sees the full
    cumulative trace stream, scores only newly arrived lines causally via
    `PriorSeededLHopitalGate` or `SpectralLineGate`, latches crossing lines into
    `WorkingMemoryLatch`, and presents ONLY the compressed A4 prompt (`latched_trace`
    or `structured_latch`) to the downstream `PolicyGenerator`.
    """

    def __init__(
        self,
        *,
        scorer: OnlineTraceScorer,
        gate: PriorSeededLHopitalGate | SpectralLineGate | SynapticValveGate,
        generator: PolicyGenerator,
        mode: str = "structured_latch",
        latch: WorkingMemoryLatch | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_history_turns: int = 12,
        name: str | None = None,
    ) -> None:
        if max_history_turns < 0:
            raise ValueError(f"max_history_turns must be >= 0, got {max_history_turns}")
        self._scorer = scorer
        self._gate: PriorSeededLHopitalGate | SpectralLineGate | SynapticValveGate = gate
        self._generator = generator
        self._mode: A4Mode = validate_a4_mode(mode)
        self._latch = latch if latch is not None else WorkingMemoryLatch()
        self._system_prompt = system_prompt
        self._max_history_turns = int(max_history_turns)
        self._name = (
            name.strip()
            if isinstance(name, str) and name.strip()
            else f"a4_{self._mode}:{self._generator.model_name}"
        )

        self._history: list[dict[str, str]] = []
        self._raw_trace_cursor: int = 0
        self._task_block: str | None = None
        self._pending_action: AgentAction | None = None
        self._last_step_metadata: dict[str, Any] | None = None
        self._last_user_prompt: str = ""

    @property
    def name(self) -> str:
        return self._name

    @property
    def mode(self) -> A4Mode:
        return self._mode

    @property
    def scorer(self) -> OnlineTraceScorer:
        return self._scorer

    @property
    def gate(self) -> PriorSeededLHopitalGate | SpectralLineGate | SynapticValveGate:
        return self._gate

    @property
    def latch(self) -> WorkingMemoryLatch:
        return self._latch

    @property
    def generator(self) -> PolicyGenerator:
        return self._generator

    @property
    def last_user_prompt(self) -> str:
        """Most recent compressed A4 prompt delivered to the policy generator."""
        return self._last_user_prompt

    def set_positional_prior(self, prior: PositionalPrior) -> None:
        """Install an out-of-sample `PositionalPrior` prior to the next episode."""
        self._gate.reset(prior=prior)

    def reset(self, prior: PositionalPrior | None = None) -> None:
        """Reset all episode-local sensor KV cache, gate, latch, history, and generator state."""
        self._scorer.reset_episode()
        self._gate.reset(prior=prior)
        self._latch.reset()
        self._generator.reset()
        self._history = []
        self._raw_trace_cursor = 0
        self._task_block = None
        self._pending_action = None
        self._last_step_metadata = None
        self._last_user_prompt = ""

    def get_last_step_metadata(self) -> dict[str, Any] | None:
        if self._last_step_metadata is None:
            return None
        return dict(self._last_step_metadata)

    def select_action(self, observation: ObservationView) -> AgentAction:
        # Defensive reset if a caller reuses the backend across episodes without explicit reset()
        if observation.step_index == 0 and observation.last_command is None and self._pending_action is not None:
            self.reset()

        # 1. Record previous action outcome BEFORE ingesting new trace lines from this step
        # so any post-staging anomaly line emitted on this step resets staging state cleanly.
        if observation.step_index > 0 and self._pending_action is not None:
            self._latch.record_action_outcome(
                step_index=observation.step_index,
                action=self._pending_action,
                exit_code=observation.last_exit_code,
                turn_snapshot=observation.turn_snapshot,
            )

        # 2. Score newly emitted trace lines strictly causally through the active surprise gate
        if self._task_block is None:
            self._task_block = extract_task_block(observation)

        total_raw_lines = len(observation.raw_micro_trace)
        if total_raw_lines < self._raw_trace_cursor:
            self._raw_trace_cursor = 0

        _cuda_sync_if_available()
        t_sensor_start = time.perf_counter()
        batch = self._scorer.score_new_lines(
            task_block=self._task_block,
            cumulative_lines=observation.raw_micro_trace,
            start_line_index=self._raw_trace_cursor,
            step_index=observation.step_index,
        )
        self._raw_trace_cursor = total_raw_lines

        scored_lines = self._gate.score_step_lines(batch.scored_lines)
        newly_latched = self._latch.ingest_scored_lines(
            step_index=observation.step_index,
            scored_lines=scored_lines,
        )
        _cuda_sync_if_available()
        sensor_wall_seconds = max(0.0, time.perf_counter() - t_sensor_start)

        max_step_lh = max((sl.lh_score for sl in scored_lines), default=0.0)
        max_step_gate_score = max(
            (sl.gate_score if sl.gate_score is not None else sl.lh_score for sl in scored_lines),
            default=0.0,
        )
        if isinstance(self._gate, SynapticValveGate):
            gate_type = "synaptic_valve"
            max_step_g_prob = float(self._gate.max_last_step_g_prob)
        elif isinstance(self._gate, SpectralLineGate):
            gate_type = "spectral"
            max_step_g_prob = 0.0
        else:
            gate_type = "lhopital"
            max_step_g_prob = 0.0
        step_truncated = bool(batch.seq_truncated or batch.truncated_lines > 0)

        # 3. Build compressed A4 observation prompt (raw trace completely excluded)
        user_prompt = format_a4_observation_prompt(
            observation,
            self._latch,
            mode=self._mode,
        )
        self._last_user_prompt = user_prompt

        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt},
            *self._history,
            {"role": "user", "content": user_prompt},
        ]

        # 4. Generate action strictly from compressed messages
        _cuda_sync_if_available()
        t_policy_start = time.perf_counter()
        gen = self._generator.generate(
            messages=messages,
            available_commands=observation.available_commands,
        )
        _cuda_sync_if_available()
        policy_wall_seconds = max(0.0, time.perf_counter() - t_policy_start)

        action = AgentAction(
            command=gen.action.command,
            horizon=gen.action.horizon,
            args=gen.action.args,
            rationale=gen.action.rationale,
            estimated_tokens=max(0, int(gen.total_tokens)),
            surprise_score=float(max_step_lh),
            logprobs_summary=gen.action.logprobs_summary,
        )

        # 5. Append compact turn history (omitting trace dumps & think prose to prevent bloat)
        if self._max_history_turns > 0:
            compact_assistant = strip_think_blocks(gen.raw_text) or action.to_json()
            self._history.append(
                {"role": "user", "content": format_history_turn_summary(observation)}
            )
            self._history.append(
                {"role": "assistant", "content": compact_assistant}
            )
            max_msgs = 2 * self._max_history_turns
            if len(self._history) > max_msgs:
                self._history = self._history[-max_msgs:]

        self._pending_action = action
        self._last_step_metadata = {
            "provider": gen.provider,
            "a4_mode": self._mode,
            "finish_reason": gen.finish_reason,
            "parse_error": gen.parse_error,
            "parse_error_reason": gen.parse_error_reason,
            "logprobs_available": action.logprobs_summary is not None,
            "usage": {
                "prompt_tokens": int(gen.prompt_tokens),
                "completion_tokens": int(gen.completion_tokens),
                "total_tokens": int(gen.total_tokens),
            },
            "timing": {
                "sensor_wall_seconds": float(sensor_wall_seconds),
                "policy_wall_seconds": float(policy_wall_seconds),
            },
            "sensor": {
                "gate_type": gate_type,
                "sensor_model": self._scorer.model_name,
                "new_lines": len(scored_lines),
                "newly_latched": len(newly_latched),
                "max_step_lh": round(float(max_step_lh), 6),
                "max_step_gate_score": round(float(max_step_gate_score), 6),
                "max_step_g_prob": round(float(max_step_g_prob), 6),
                "episode_tokens": int(batch.episode_tokens),
                "prefill_tokens": int(batch.effective_prefill_tokens),
                "kv_cache_hit": bool(batch.kv_cache_hit),
                "seq_truncated": bool(batch.seq_truncated),
                "truncated_lines": int(batch.truncated_lines),
                "step_truncated": step_truncated,
                "threshold": float(self._gate.threshold),
                "wall_seconds": float(sensor_wall_seconds),
            },
            "latch": {
                "latched_count": self._latch.latched_count,
                "total_lines_seen": self._latch.total_lines_seen,
                "retention_rate": float(self._latch.retention_rate),
                "latched_line_indices": [int(ev.line_index) for ev in self._latch.latched_events],
                "staged_since_last_latched_event": self._latch.staged_since_last_latched_event,
                "last_probe_tool": self._latch.last_probe_tool,
                "remediated_targets": list(self._latch.remediated_targets),
            },
        }
        return action


class BaselinePolicyAgentBackend(AgentBackend):
    """Thin same-model control backend (`baseline_a0` / `baseline_a2`) with zero sensor.

    Uses the exact same `PolicyGenerator`, `DEFAULT_SYSTEM_PROMPT`, and compact
    `format_history_turn_summary` multi-turn history as `A4LatchAgentBackend`, while
    passing standard `format_observation_prompt(observation)` verbatim with no surprise
    sensor and no working-memory latch.
    """

    def __init__(
        self,
        *,
        generator: PolicyGenerator,
        arm: ObservationArm,
        mode: str,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_history_turns: int = 12,
        name: str | None = None,
    ) -> None:
        if arm not in (ObservationArm.A0_TURN_SNAPSHOT, ObservationArm.A2_RAW_MICRO_TRACE):
            raise ValueError(
                f"BaselinePolicyAgentBackend supports A0 or A2 only, got {arm.value!r}"
            )
        if mode not in ("baseline_a0", "baseline_a2"):
            raise ValueError(
                f"BaselinePolicyAgentBackend mode must be 'baseline_a0' or 'baseline_a2', got {mode!r}"
            )
        if max_history_turns < 0:
            raise ValueError(f"max_history_turns must be >= 0, got {max_history_turns}")

        self._generator = generator
        self._arm = arm
        self._mode = mode
        self._system_prompt = system_prompt
        self._max_history_turns = int(max_history_turns)
        self._name = (
            name.strip()
            if isinstance(name, str) and name.strip()
            else f"{self._mode}:{self._generator.model_name}"
        )
        self._history: list[dict[str, str]] = []
        self._started: bool = False
        self._last_step_metadata: dict[str, Any] | None = None
        self._last_user_prompt: str = ""

    @property
    def name(self) -> str:
        return self._name

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def arm(self) -> ObservationArm:
        return self._arm

    @property
    def generator(self) -> PolicyGenerator:
        return self._generator

    @property
    def history(self) -> tuple[dict[str, str], ...]:
        return tuple(dict(m) for m in self._history)

    @property
    def last_user_prompt(self) -> str:
        return self._last_user_prompt

    def reset(self) -> None:
        self._generator.reset()
        self._history = []
        self._started = False
        self._last_step_metadata = None
        self._last_user_prompt = ""

    def get_last_step_metadata(self) -> dict[str, Any] | None:
        if self._last_step_metadata is None:
            return None
        return dict(self._last_step_metadata)

    def select_action(self, observation: ObservationView) -> AgentAction:
        if observation.step_index == 0 and observation.last_command is None and self._started:
            self.reset()
        self._started = True

        user_prompt = format_observation_prompt(observation)
        self._last_user_prompt = user_prompt

        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt},
            *self._history,
            {"role": "user", "content": user_prompt},
        ]

        _cuda_sync_if_available()
        t_policy_start = time.perf_counter()
        gen = self._generator.generate(
            messages=messages,
            available_commands=observation.available_commands,
        )
        _cuda_sync_if_available()
        policy_wall_seconds = max(0.0, time.perf_counter() - t_policy_start)

        action = AgentAction(
            command=gen.action.command,
            horizon=gen.action.horizon,
            args=gen.action.args,
            rationale=gen.action.rationale,
            estimated_tokens=max(0, int(gen.total_tokens)),
            surprise_score=None,
            logprobs_summary=gen.action.logprobs_summary,
        )

        if self._max_history_turns > 0:
            compact_assistant = strip_think_blocks(gen.raw_text) or action.to_json()
            self._history.append(
                {"role": "user", "content": format_history_turn_summary(observation)}
            )
            self._history.append(
                {"role": "assistant", "content": compact_assistant}
            )
            max_msgs = 2 * self._max_history_turns
            if len(self._history) > max_msgs:
                self._history = self._history[-max_msgs:]

        self._last_step_metadata = {
            "provider": gen.provider,
            "a4_mode": self._mode,
            "finish_reason": gen.finish_reason,
            "parse_error": gen.parse_error,
            "parse_error_reason": gen.parse_error_reason,
            "logprobs_available": action.logprobs_summary is not None,
            "usage": {
                "prompt_tokens": int(gen.prompt_tokens),
                "completion_tokens": int(gen.completion_tokens),
                "total_tokens": int(gen.total_tokens),
            },
            "timing": {
                "sensor_wall_seconds": 0.0,
                "policy_wall_seconds": float(policy_wall_seconds),
            },
            "sensor": {
                "gate_type": "none",
                "sensor_model": None,
                "new_lines": 0,
                "newly_latched": 0,
                "max_step_lh": 0.0,
                "max_step_gate_score": 0.0,
                "episode_tokens": 0,
                "prefill_tokens": 0,
                "kv_cache_hit": False,
                "seq_truncated": False,
                "truncated_lines": 0,
                "step_truncated": False,
                "threshold": None,
                "wall_seconds": 0.0,
            },
            "latch": None,
        }
        return action


__all__ = [
    "A4LatchAgentBackend",
    "BaselinePolicyAgentBackend",
    "HFPolicyGenerator",
    "MockA4PolicyGenerator",
    "PolicyGenerationResult",
    "PolicyGenerator",
    "load_frozen_hf_sensor_model",
    "load_shared_hf_model",
    "parse_policy_action_text",
    "strip_think_blocks",
]
