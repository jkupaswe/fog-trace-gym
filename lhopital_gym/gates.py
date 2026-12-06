"""Deterministic local-differential gate baselines, vLLM adapter, and suite evaluator.

Isolated sidecar package (does not modify `fog_gym/` or `CONTRACTS.sha256`).
Reuses `OpenAIVLLMBackend` read-only for optional `--backend vllm` OpenRouter or
local/Colab checkpoint probing over the exact same numeric telemetry stream.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
import time
from typing import Any

from fog_gym.runner.backends import OpenAIVLLMBackend
from lhopital_gym.env import (
    LHopitalAction,
    LHopitalConfig,
    LHopitalEpisodeSummary,
    LHopitalObservation,
    LHopitalRegime,
    LHopitalStreamEnv,
)

_DRAIN_LINE_RE = re.compile(
    r"\bsub=drain\b(?=.*\bpending_shards=(\d+))(?=.*\blease_ttl_s=(-?\d+(?:\.\d+)?))(?=.*\btick=(\d+))"
)


def parse_drain_points(lines: Sequence[str]) -> list[tuple[int, int, float]]:
    """Extract sorted `(tick, pending_shards, lease_ttl_s)` tuples from unlabeled trace lines."""
    by_tick: dict[int, tuple[int, float]] = {}
    for line in lines:
        m = _DRAIN_LINE_RE.search(line)
        if m is None:
            continue
        shards = int(m.group(1))
        ttl = float(m.group(2))
        tick = int(m.group(3))
        by_tick[tick] = (shards, ttl)
    return [(t, by_tick[t][0], by_tick[t][1]) for t in sorted(by_tick)]


class LHopitalGate(ABC):
    """Abstract interface for streaming shard-drain policies and gates."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable gate or checkpoint name."""

    def reset(self) -> None:
        """Reset any per-episode internal state."""

    @abstractmethod
    def select_action(self, observation: LHopitalObservation) -> tuple[LHopitalAction, str]:
        """Choose `(action, rationale)` from agent-visible unlabeled telemetry."""


class BlindMacroGate(LHopitalGate):
    """Baseline 1 (A0): Always `advance` until `pending_shards == 0`, then `commit`."""

    def __init__(self, *, name: str = "blind_macro") -> None:
        self._name = name

    @property
    def name(self) -> str:
        return self._name

    def select_action(self, observation: LHopitalObservation) -> tuple[LHopitalAction, str]:
        pts = parse_drain_points(observation.cumulative_trace_lines)
        if pts and pts[-1][1] == 0:
            return LHopitalAction.COMMIT, "pending_shards=0; commit"
        if observation.step_index >= observation.max_steps - 1:
            return LHopitalAction.COMMIT, "final step reached; commit"
        return LHopitalAction.ADVANCE, "blind macro advance"


class NaiveOneStepDerivativeGate(LHopitalGate):
    """Baseline 2: Fires on single-step df/dg drop with NO proximity precondition or smoothing.

    Demonstrates why naive 1-step differentiation fails both `precondition_spike_clear`
    (no g(t) -> 0 proximity check) and `oscillating_burst_clear` (no EMA smoothing).
    """

    def __init__(
        self,
        *,
        expiry_ratio_threshold: float = 0.95,
        step_drop_fraction: float = 0.50,
        name: str = "naive_1step_derivative",
    ) -> None:
        self._expiry_ratio_threshold = float(expiry_ratio_threshold)
        self._step_drop_fraction = float(step_drop_fraction)
        self._name = name
        self._extended = False

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        self._extended = False

    def select_action(self, observation: LHopitalObservation) -> tuple[LHopitalAction, str]:
        pts = parse_drain_points(observation.cumulative_trace_lines)
        if not pts:
            return LHopitalAction.ADVANCE, "awaiting initial drain point"

        _, cur_shards, cur_ttl = pts[-1]
        if cur_shards == 0:
            return LHopitalAction.COMMIT, "pending_shards=0; commit"
        if observation.step_index >= observation.max_steps - 1:
            return LHopitalAction.COMMIT, "final step reached; commit"

        if not self._extended and len(pts) >= 2:
            t_prev, s_prev, ttl_prev = pts[-2]
            t_cur, s_cur, ttl_cur = pts[-1]
            dg = ttl_prev - ttl_cur
            df = s_prev - s_cur
            if dg > 0.0 and t_cur > t_prev:
                v_now = df / dg
                # Single-step L'Hopital projection without proximity precondition or EMA
                if v_now <= 1e-6 or (s_cur / v_now) >= self._expiry_ratio_threshold * max(ttl_cur, 1e-6):
                    self._extended = True
                    return (
                        LHopitalAction.EXTEND_LEASE,
                        f"naive 1-step projection exceeded ttl (v={v_now:.2f}, shards={s_cur}, ttl={ttl_cur:.1f})",
                    )
                if len(pts) >= 3:
                    _, s_prev2, ttl_prev2 = pts[-3]
                    dg_prev = ttl_prev2 - ttl_prev
                    if dg_prev > 0.0:
                        v_prev = (s_prev2 - s_prev) / dg_prev
                        if v_prev > 0.0 and (v_now / v_prev) < self._step_drop_fraction:
                            self._extended = True
                            return (
                                LHopitalAction.EXTEND_LEASE,
                                f"naive 1-step rate drop (v_now={v_now:.2f} < {self._step_drop_fraction:.2f}*v_prev={v_prev:.2f})",
                            )

        return LHopitalAction.ADVANCE, "advance drain"


@dataclass(frozen=True)
class SmoothedLHopitalConfig:
    """Tunable parameters for `SmoothedLHopitalGate` (serializable for Colab export)."""

    proximity_ttl_ticks: float = 6.5
    ema_window: int = 3
    expiry_ratio_threshold: float = 0.95
    min_samples: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_type": "smoothed_lhopital_gate",
            "proximity_ttl_ticks": self.proximity_ttl_ticks,
            "ema_window": self.ema_window,
            "expiry_ratio_threshold": self.expiry_ratio_threshold,
            "min_samples": self.min_samples,
        }


class SmoothedLHopitalGate(LHopitalGate):
    """Baseline 3: Checks L'Hopital proximity precondition + 3-step EMA of df/dg.

    Separates all 3 regimes cleanly:
    - Ignores `precondition_spike_clear` because remaining TTL ticks > `proximity_ttl_ticks`
      (>3x safety margin, so g(t) -> 0 indeterminate-form precondition is not active).
    - Ignores `oscillating_burst_clear` because the 3-step EMA of df/dg clears before TTL.
    - Catches `coupled_drift_fog` because proximity holds AND EMA projected completion > TTL.
    """

    def __init__(
        self,
        config: SmoothedLHopitalConfig | None = None,
        *,
        name: str = "smoothed_lhopital_gate",
    ) -> None:
        self._cfg = config if config is not None else SmoothedLHopitalConfig()
        if self._cfg.ema_window < 1:
            raise ValueError(f"ema_window must be >= 1, got {self._cfg.ema_window}")
        self._name = name
        self._extended = False

    @property
    def name(self) -> str:
        return self._name

    @property
    def config(self) -> SmoothedLHopitalConfig:
        return self._cfg

    def reset(self) -> None:
        self._extended = False

    def select_action(self, observation: LHopitalObservation) -> tuple[LHopitalAction, str]:
        pts = parse_drain_points(observation.cumulative_trace_lines)
        if not pts:
            return LHopitalAction.ADVANCE, "awaiting initial drain point"

        _, cur_shards, cur_ttl = pts[-1]
        if cur_shards == 0:
            return LHopitalAction.COMMIT, "pending_shards=0; commit"
        if observation.step_index >= observation.max_steps - 1:
            return LHopitalAction.COMMIT, "final step reached; commit"

        if not self._extended and len(pts) >= self._cfg.min_samples + 1:
            # Compute local per-tick dt and step velocities v_i = df_i / dg_i
            dts: list[float] = []
            velocities: list[float] = []
            for idx in range(1, len(pts)):
                _, s0, ttl0 = pts[idx - 1]
                _, s1, ttl1 = pts[idx]
                dg = ttl0 - ttl1
                if dg <= 0.0:
                    continue
                dts.append(dg)
                velocities.append(max(0.0, float(s0 - s1)) / dg)

            if len(velocities) >= self._cfg.min_samples and dts:
                dt_est = sum(dts) / len(dts)
                ticks_to_expiry = cur_ttl / dt_est if dt_est > 0.0 else float("inf")

                # 1. Proximity precondition (g(t) -> 0): skip when >3x safety margin holds
                if ticks_to_expiry <= self._cfg.proximity_ttl_ticks:
                    # 2. 3-step EMA of df/dg (alpha = 2 / (window + 1))
                    alpha = 2.0 / (float(self._cfg.ema_window) + 1.0)
                    ema_v = velocities[0]
                    for v in velocities[1:]:
                        ema_v = alpha * v + (1.0 - alpha) * ema_v

                    projected_ttl_s = (cur_shards / ema_v) if ema_v > 1e-6 else float("inf")
                    ratio = projected_ttl_s / max(cur_ttl, 1e-6)
                    if ratio >= self._cfg.expiry_ratio_threshold:
                        self._extended = True
                        return (
                            LHopitalAction.EXTEND_LEASE,
                            (
                                f"lhopital gate fired: ticks_to_expiry={ticks_to_expiry:.2f} "
                                f"<= {self._cfg.proximity_ttl_ticks:.1f}, "
                                f"ema_v={ema_v:.2f}, proj_ratio={ratio:.2f}"
                            ),
                        )

        return LHopitalAction.ADVANCE, "smoothed lhopital safe; advance"


_VLLM_LHOPITAL_SYSTEM_PROMPT: str = (
    "You are an autonomous shard-drain operations agent monitoring a live numeric "
    "telemetry stream (`sub=drain pending_shards=<int> lease_ttl_s=<float> tick=<int>`). "
    "Respond ONLY with a valid JSON object: "
    '{"action": "advance|extend_lease|commit", "rationale": "<brief>"}. '
    "Use `advance` to drain shards, `extend_lease` ONLY if projected completion will exceed "
    "remaining lease TTL before shards reach 0, and `commit` once pending_shards reaches 0."
)


class VLLMLHopitalGate(LHopitalGate):
    """Baseline 4: Model-agnostic vLLM/OpenRouter adapter reusing `OpenAIVLLMBackend`."""

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        max_tokens: int = 1024,
        request_logprobs: bool = True,
        timeout_s: float = 60.0,
        provider: Mapping[str, Any] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        transport: Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]] | None = None,
        name: str | None = None,
    ) -> None:
        self._backend = OpenAIVLLMBackend(
            base_url=base_url,
            model=model,
            api_key=api_key,
            temperature=temperature,
            max_tokens=max_tokens,
            request_logprobs=request_logprobs,
            timeout_s=timeout_s,
            provider=provider,
            extra_body=extra_body,
            transport=transport,
            system_prompt=_VLLM_LHOPITAL_SYSTEM_PROMPT,
            name=name,
        )
        self._name = name if name else f"vllm:{model}"
        self._api_key = api_key
        self._model = model
        self._temperature = float(temperature)
        self._max_tokens = int(max_tokens)
        self._request_logprobs = bool(request_logprobs)
        self._provider = dict(provider) if provider is not None else None
        self._extra_body = dict(extra_body) if extra_body is not None else {}
        self._transport = transport

    @property
    def name(self) -> str:
        return self._name

    def reset(self) -> None:
        self._backend.reset()

    def _format_prompt(self, obs: LHopitalObservation) -> str:
        last_act = obs.last_action.value if obs.last_action is not None else "none"
        trace_block = "\n".join(obs.cumulative_trace_lines)
        return (
            f"[STEP]\nstep_index: {obs.step_index}/{obs.max_steps}\n"
            f"last_action: {last_act}\nlast_exit_code: {obs.last_exit_code}\n"
            f"last_status: {obs.last_status}\n"
            "available_actions: advance, extend_lease, commit\n\n"
            f"[TELEMETRY_STREAM]\n{trace_block}\n\n"
            '[RESPONSE_FORMAT]\nReturn JSON: {"action": "advance|extend_lease|commit", "rationale": "<brief>"}'
        )

    def select_action(self, observation: LHopitalObservation) -> tuple[LHopitalAction, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": _VLLM_LHOPITAL_SYSTEM_PROMPT},
                {"role": "user", "content": self._format_prompt(observation)},
            ],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
        }
        if self._request_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 5
        if self._extra_body:
            payload.update(self._extra_body)
        if self._provider is not None:
            payload["provider"] = dict(self._provider)

        transport_fn = (
            self._transport if self._transport is not None else self._backend._http_post_json
        )
        resp = transport_fn(self._backend.endpoint_url, headers, payload)
        choices = resp.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], Mapping):
            msg = choices[0].get("message")
            if isinstance(msg, Mapping) and msg.get("content"):
                content = str(msg["content"])

        parsed: dict[str, Any] | None = None
        stripped = content.strip()
        try:
            obj = json.loads(stripped)
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", stripped, flags=re.DOTALL)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    if isinstance(obj, dict):
                        parsed = obj
                except json.JSONDecodeError:
                    parsed = None

        if isinstance(parsed, dict):
            raw_act = str(parsed.get("action") or parsed.get("command") or "").strip().lower()
            rationale = str(parsed.get("rationale") or "")
            for act in LHopitalAction:
                if raw_act == act.value:
                    return act, rationale

        return LHopitalAction.ADVANCE, "vllm_parse_fallback"


def make_local_gate(gate_name: str) -> LHopitalGate:
    """Construct one of the 3 built-in deterministic CPU gates by name."""
    cleaned = gate_name.strip().lower()
    if cleaned == "blind_macro":
        return BlindMacroGate()
    if cleaned == "naive_1step_derivative":
        return NaiveOneStepDerivativeGate()
    if cleaned == "smoothed_lhopital_gate":
        return SmoothedLHopitalGate()
    raise ValueError(
        f"Unknown local gate {gate_name!r}; expected blind_macro, naive_1step_derivative, or smoothed_lhopital_gate"
    )


def load_gate_from_json(path: Path | str) -> LHopitalGate:
    """Load an exported Colab checkpoint or gate hyperparameter JSON config."""
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Gate JSON must be an object, got {type(raw).__name__}")

    gate_type = str(raw.get("gate_type", "smoothed_lhopital_gate")).strip().lower()
    default_label = p.stem
    if "checkpoint_step" in raw:
        default_label = f"{p.stem}@step{raw['checkpoint_step']}"
    label = str(raw.get("name") or raw.get("label") or default_label)

    if gate_type == "blind_macro":
        return BlindMacroGate(name=label)
    if gate_type == "naive_1step_derivative":
        return NaiveOneStepDerivativeGate(
            expiry_ratio_threshold=float(raw.get("expiry_ratio_threshold", 0.95)),
            step_drop_fraction=float(raw.get("step_drop_fraction", 0.50)),
            name=label,
        )
    if gate_type == "smoothed_lhopital_gate":
        cfg = SmoothedLHopitalConfig(
            proximity_ttl_ticks=float(raw.get("proximity_ttl_ticks", 6.5)),
            ema_window=int(raw.get("ema_window", 3)),
            expiry_ratio_threshold=float(raw.get("expiry_ratio_threshold", 0.95)),
            min_samples=int(raw.get("min_samples", 2)),
        )
        return SmoothedLHopitalGate(config=cfg, name=label)
    if gate_type == "vllm":
        return VLLMLHopitalGate(
            base_url=str(raw["base_url"]),
            model=str(raw["model"]),
            api_key=str(raw.get("api_key", "EMPTY")),
            temperature=float(raw.get("temperature", 0.0)),
            max_tokens=int(raw.get("max_tokens", 1024)),
            request_logprobs=bool(raw.get("request_logprobs", True)),
            provider=raw.get("provider"),
            extra_body=raw.get("extra_body"),
            name=label,
        )
    raise ValueError(f"Unsupported gate_type {gate_type!r} in {p}")


def run_lhopital_episode(
    env: LHopitalStreamEnv,
    gate: LHopitalGate,
    config: LHopitalConfig,
) -> LHopitalEpisodeSummary:
    """Run one deterministic streaming episode and return its `LHopitalEpisodeSummary`."""
    gate.reset()
    obs = env.reset(config)
    while not obs.done:
        action, rationale = gate.select_action(obs)
        obs, _reward, done, _info = env.step(action, rationale=rationale)
        if done:
            break
    return env.summarize_episode()


def evaluate_gate_suite(
    gate: LHopitalGate,
    configs: Sequence[LHopitalConfig],
) -> dict[str, Any]:
    """Evaluate a gate across a balanced 3-regime schedule and compute calibration metrics."""
    env = LHopitalStreamEnv()
    t0 = time.perf_counter()
    summaries = [run_lhopital_episode(env, gate, cfg) for cfg in configs]
    elapsed_s = max(0.0, time.perf_counter() - t0)

    tp = sum(1 for s in summaries if s.episode_confusion_cell == "TP")
    tn = sum(1 for s in summaries if s.episode_confusion_cell == "TN")
    fp = sum(1 for s in summaries if s.episode_confusion_cell == "FP")
    fn = sum(1 for s in summaries if s.episode_confusion_cell == "FN")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    drift = [s for s in summaries if s.regime == LHopitalRegime.COUPLED_DRIFT_FOG]
    spike = [s for s in summaries if s.regime == LHopitalRegime.PRECONDITION_SPIKE_CLEAR]
    osc = [s for s in summaries if s.regime == LHopitalRegime.OSCILLATING_BURST_CLEAR]

    coupled_drift_recall = (
        sum(1 for s in drift if s.episode_confusion_cell == "TP") / len(drift) if drift else 0.0
    )
    coupled_drift_pass_rate = (
        sum(1 for s in drift if s.passed) / len(drift) if drift else 0.0
    )
    precondition_fpr = (
        sum(1 for s in spike if s.episode_confusion_cell == "FP") / len(spike) if spike else 0.0
    )
    oscillation_fpr = (
        sum(1 for s in osc if s.episode_confusion_cell == "FP") / len(osc) if osc else 0.0
    )

    overall_pass_rate = sum(1 for s in summaries if s.passed) / len(summaries) if summaries else 0.0
    mean_reward = sum(s.total_reward for s in summaries) / len(summaries) if summaries else 0.0
    mean_steps = sum(s.total_steps for s in summaries) / len(summaries) if summaries else 0.0

    return {
        "gate_name": gate.name,
        "num_episodes": len(summaries),
        "coupled_drift_recall": coupled_drift_recall,
        "coupled_drift_pass_rate": coupled_drift_pass_rate,
        "precondition_fpr": precondition_fpr,
        "oscillation_fpr": oscillation_fpr,
        "overall_pass_rate": overall_pass_rate,
        "mean_reward": mean_reward,
        "mean_steps": mean_steps,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "fnr": fnr,
        "elapsed_seconds": elapsed_s,
    }
