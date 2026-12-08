"""OpenRouter Frontier Headroom & Multi-Incident Stale-Context Shift Adapter (Exp 2.3).

Implements Greenfield Experiment 2.3 (`100%` local CPU, `$0.00` Modal GPU) under `R1`–`R8`:
  - Live OpenRouter model discovery (`GET https://openrouter.ai/api/v1/models`) verifying
    `tools` support, `context_length >= 128000`, and genuine flagship tier (`<= $3.00 / 1M`).
  - Deterministic disk response cache (`api_cache/<sha256>.json`), bounded retries with
    exponential backoff on `429`/`5xx`, and a thread-safe hard live USD circuit-breaker
    (`BudgetExceededError`) enforcing `--max-usd 3.50` after every API response.
  - Part A (`18` stratified blind `RCAEval` cases, `Logs+Traces-Only`, ZERO OS metrics):
      * `Arm F0`: Single-shot long-context raw dump (up to `48,000` tokens),
      * `Arm F1`: Multi-turn Raw toolkit (`max_steps = 5`),
      * `Arm F2`: Multi-turn 1973 SRE `grep` toolkit (`max_steps = 5`),
      * `Arm F3`: Multi-turn MemFog `0.6B` Hidden+Spectral Anti-UUID toolkit
        (`Arm C2-Uncapped`: `2`-block EMA burn-in damping + uncapped all-service `0.6B` triage
        with honest `8`-block / `512`-token per-service skim + deep inspection token accounting).
  - Part B (`6` real `3`-incident same-system continuous on-call chains = `18` windows / `12`
    post-shift transitions, NO oracle human reset):
      * `Policy S1`: Append-only rolling Raw session,
      * `Policy S2`: Append-only rolling `grep` session,
      * `Policy S3`: MemFog `Arm C2-Uncapped` + unsupervised `shift_t = 1 - cos(v_k, v_{k-1})`
        subspace-shift eviction (`tau_shift` calibrated strictly on `2` calibration chains).
      * Measures post-shift `AC@1`, `AC@3`, `Avg@5`, `Stale_Anchor@1`, `Stale_Anchor@3`,
        unsupervised shift trigger rate, and cumulative session tokens/USD.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from a4_memory.neural_gate import (
    CachedPerServiceEarCase,
    CachedServiceEar,
    DEFAULT_KEEP_FRACTION,
    apply_burnin_damping,
    compute_keep_budget,
    compute_mrr5_reward,
    compute_service_anomaly_summary,
    compute_service_intensity_vector,
    compute_subspace_shift,
    render_selected_blocks,
    select_top_k_deterministic,
)
from eval_adapters.rcaeval_bridge import (
    BlindCaseView,
    CaseGroundTruth,
    DEFAULT_MAX_AGENT_STEPS,
    DEFAULT_MAX_TOOL_CHARS,
    DiagnosisGenerator,
    RCAEVAL_SUITES,
    SRE_REGEX,
    SurgicalBlindCaseToolkit,
    ToolError,
    _fallback_extract_ranks,
    _parse_tool_call,
    _uniform_stride_indices,
    assert_blind_view_clean,
    compute_blind_trace_callgraph_overview,
    inspected_root_from_calls,
    normalize_service_ranks,
    partition_blind_stream_by_service,
    run_surgical_diagnosis_case,
    to_service,
)

OPENROUTER_MODELS_URL: str = "https://openrouter.ai/api/v1/models"
OPENROUTER_CHAT_URL: str = "https://openrouter.ai/api/v1/chat/completions"

DEFAULT_MAX_USD: float = 3.50
DEFAULT_F0_MAX_STREAM_TOKENS: int = 48000
DEFAULT_PART_A_MAX_TOOL_CHARS: int = DEFAULT_MAX_TOOL_CHARS
DEFAULT_PART_B_MAX_TOOL_CHARS: int = 16000
DEFAULT_PART_B_MAX_STEPS_PER_WINDOW: int = 4
DEFAULT_BURNIN_BLOCKS: int = 2
DEFAULT_SKIM_BLOCKS_PER_SERVICE: int = 8

# Genuine current flagship frontier preference order (verified <= $3.00/1M in, >= 128k ctx, tools)
PREFERRED_FRONTIER_MODELS: tuple[str, ...] = (
    "openai/gpt-6.1-terra",
    "google/gemini-4-hydrogen",
    "google/gemini-2.5-pro-preview",
    "openai/gpt-5.1",
    "anthropic/claude-sonnet-5.5",
    "openai/gpt-4.1",
)

# Disallowed non-flagship / lightweight / non-text tokens when auto-selecting a frontier model
_DISALLOWED_MODEL_SUBSTRINGS: tuple[str, ...] = (
    ":batch",
    ":free",
    "nano",
    "lite",
    "mini",
    "flash",
    "image",
    "audio",
    "realtime",
    "embed",
    "moderation",
    "whisper",
    "tts",
)


class BudgetExceededError(RuntimeError):
    """Raised immediately when live cumulative OpenRouter spend exceeds `max_usd`."""


# ---------------------------------------------------------------------------
# OpenRouter Model Discovery & Hard-Capped Caching Client
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrontierModelSpec:
    """Verified live OpenRouter frontier model specification and exact pricing."""

    model_id: str
    name: str
    context_length: int
    prompt_price_per_token: float
    completion_price_per_token: float
    cache_read_price_per_token: float
    supported_parameters: tuple[str, ...]

    @property
    def prompt_usd_per_1m(self) -> float:
        return self.prompt_price_per_token * 1_000_000.0

    @property
    def completion_usd_per_1m(self) -> float:
        return self.completion_price_per_token * 1_000_000.0

    @property
    def cache_read_usd_per_1m(self) -> float:
        return self.cache_read_price_per_token * 1_000_000.0

    def supports(self, param: str) -> bool:
        return param in self.supported_parameters

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "name": self.name,
            "context_length": int(self.context_length),
            "pricing_prompt_per_token": self.prompt_price_per_token,
            "pricing_completion_per_token": self.completion_price_per_token,
            "pricing_cache_read_per_token": self.cache_read_price_per_token,
            "pricing_prompt_usd_per_1m": round(self.prompt_usd_per_1m, 4),
            "pricing_completion_usd_per_1m": round(self.completion_usd_per_1m, 4),
            "pricing_cache_read_usd_per_1m": round(self.cache_read_usd_per_1m, 4),
            "supported_parameters": list(self.supported_parameters),
        }


def _fetch_openrouter_models_default(timeout_s: float = 20.0) -> list[dict[str, Any]]:
    req = urllib.request.Request(
        OPENROUTER_MODELS_URL,
        headers={"User-Agent": "fog-trace-gym-exp23/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    data = payload.get("data")
    if not isinstance(data, list):
        raise RuntimeError(f"Unexpected OpenRouter /models payload: missing 'data' list.")
    return data


def _parse_model_spec(entry: Mapping[str, Any]) -> FrontierModelSpec | None:
    mid = str(entry.get("id") or "").strip()
    if not mid:
        return None
    ctx = int(entry.get("context_length") or 0)
    pr = entry.get("pricing") or {}
    try:
        p_in = float(pr.get("prompt"))
        p_out = float(pr.get("completion"))
        p_cache = float(pr.get("input_cache_read") or 0.0)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(p_in) and math.isfinite(p_out)) or p_in < 0.0 or p_out < 0.0:
        return None
    if not math.isfinite(p_cache) or p_cache < 0.0:
        p_cache = 0.0
    sp = tuple(sorted(str(p) for p in (entry.get("supported_parameters") or [])))
    return FrontierModelSpec(
        model_id=mid,
        name=str(entry.get("name") or mid),
        context_length=ctx,
        prompt_price_per_token=p_in,
        completion_price_per_token=p_out,
        cache_read_price_per_token=p_cache,
        supported_parameters=sp,
    )


def _is_disallowed_non_flagship(model_id: str) -> bool:
    low = model_id.lower()
    return any(tok in low for tok in _DISALLOWED_MODEL_SUBSTRINGS)


def discover_openrouter_frontier_model(
    *,
    requested_model: str = "auto",
    max_prompt_usd_per_1m: float = 3.00,
    min_context_length: int = 128000,
    preferred_models: Sequence[str] = PREFERRED_FRONTIER_MODELS,
    fetcher: Callable[[], Sequence[Mapping[str, Any]]] | None = None,
) -> FrontierModelSpec:
    """Query OpenRouter `/models` live and resolve a verified flagship frontier model."""
    raw_models = list(fetcher() if fetcher is not None else _fetch_openrouter_models_default())
    by_id: dict[str, FrontierModelSpec] = {}
    for row in raw_models:
        spec = _parse_model_spec(row)
        if spec is not None:
            by_id[spec.model_id] = spec

    def _qualifies(spec: FrontierModelSpec, *, allow_any_name: bool = False) -> tuple[bool, str]:
        if not spec.supports("tools"):
            return False, "does not support 'tools'"
        if spec.context_length < int(min_context_length):
            return False, f"context_length {spec.context_length} < {min_context_length}"
        if spec.prompt_usd_per_1m <= 0.0 or spec.prompt_usd_per_1m > float(max_prompt_usd_per_1m):
            return False, f"prompt price ${spec.prompt_usd_per_1m:.3f}/1M outside (0, ${max_prompt_usd_per_1m:.2f}]"
        if not allow_any_name and _is_disallowed_non_flagship(spec.model_id):
            return False, "non-flagship / lightweight / batch / media variant"
        return True, "ok"

    req = str(requested_model or "auto").strip()
    if req.lower() != "auto":
        if req not in by_id:
            raise ValueError(f"Requested OpenRouter model {req!r} not found in live /models catalog.")
        spec = by_id[req]
        ok, reason = _qualifies(spec, allow_any_name=True)
        if not ok:
            raise ValueError(f"Requested model {req!r} failed Exp 2.3 qualification: {reason}")
        return spec

    for cand_id in preferred_models:
        spec = by_id.get(cand_id)
        if spec is None:
            continue
        ok, _ = _qualifies(spec, allow_any_name=False)
        if ok:
            return spec

    # Fallback: pick highest-context genuine flagship provider model <= max_prompt_usd_per_1m
    flagship_prefixes = ("openai/", "google/gemini-", "anthropic/claude-")
    eligible: list[FrontierModelSpec] = []
    for spec in by_id.values():
        if not spec.model_id.startswith(flagship_prefixes):
            continue
        ok, _ = _qualifies(spec, allow_any_name=False)
        if ok:
            eligible.append(spec)
    if not eligible:
        raise RuntimeError(
            f"No qualifying OpenRouter flagship model found (tools, ctx>={min_context_length}, "
            f"prompt<=${max_prompt_usd_per_1m:.2f}/1M)."
        )
    eligible.sort(key=lambda s: (s.prompt_usd_per_1m, -s.context_length, s.model_id))
    return eligible[0]


def _extract_assistant_content(response_json: Mapping[str, Any]) -> str:
    choices = response_json.get("choices") or []
    if not choices:
        raise RuntimeError(f"OpenRouter response missing 'choices': {str(response_json)[:300]}")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if isinstance(content, str) and content.strip():
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, Mapping) and isinstance(item.get("text"), str):
                parts.append(item["text"])
            elif isinstance(item, str):
                parts.append(item)
        joined = "\n".join(parts).strip()
        if joined:
            return joined
    # Fallback only if content was completely empty
    reasoning = msg.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()
    return ""


def _compute_usage_cost_usd(
    usage: Mapping[str, Any],
    spec: FrontierModelSpec,
) -> tuple[int, int, int, int, float]:
    """Extract `(prompt_tok, cached_tok, completion_tok, reasoning_tok, cost_usd)` from OpenRouter usage."""
    p_tok = int(usage.get("prompt_tokens") or 0)
    c_tok = int(usage.get("completion_tokens") or 0)
    p_det = usage.get("prompt_tokens_details") or {}
    c_det = usage.get("completion_tokens_details") or {}
    cached_tok = int(p_det.get("cached_tokens") or 0) if isinstance(p_det, Mapping) else 0
    cached_tok = max(0, min(p_tok, cached_tok))
    reason_tok = int(c_det.get("reasoning_tokens") or 0) if isinstance(c_det, Mapping) else 0

    raw_cost = usage.get("cost")
    if isinstance(raw_cost, (int, float)) and math.isfinite(float(raw_cost)) and float(raw_cost) >= 0.0:
        if float(raw_cost) > 0.0 or (p_tok == 0 and c_tok == 0):
            return p_tok, cached_tok, c_tok, reason_tok, float(raw_cost)

    uncached_tok = max(0, p_tok - cached_tok)
    p_cache = spec.cache_read_price_per_token if spec.cache_read_price_per_token > 0.0 else spec.prompt_price_per_token
    est_cost = (
        uncached_tok * spec.prompt_price_per_token
        + cached_tok * p_cache
        + c_tok * spec.completion_price_per_token
    )
    return p_tok, cached_tok, c_tok, reason_tok, float(est_cost)


TransportFn = Callable[[dict[str, Any]], dict[str, Any]]


class OpenRouterFrontierClient:
    """Thread-safe OpenRouter client with deterministic disk cache, retries, and hard USD cap."""

    def __init__(
        self,
        *,
        model_spec: FrontierModelSpec,
        api_key: str,
        cache_dir: Path | str,
        max_usd: float = DEFAULT_MAX_USD,
        temperature: float = 0.0,
        seed: int = 42,
        max_tokens: int = 1600,
        reasoning_effort: str | None = "low",
        timeout_s: float = 120.0,
        max_retries: int = 4,
        transport: TransportFn | None = None,
    ) -> None:
        self.model_spec = model_spec
        self._api_key = str(api_key)
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_usd = float(max_usd)
        self._temperature = float(temperature)
        self._seed = int(seed)
        self._max_tokens = int(max_tokens)
        self._reasoning_effort = reasoning_effort
        self._timeout_s = float(timeout_s)
        self._max_retries = max(0, int(max_retries))
        self._transport = transport

        self._lock = threading.Lock()
        self.total_live_cost_usd: float = 0.0
        self.total_cached_replay_cost_usd: float = 0.0
        self.total_prompt_tokens: int = 0
        self.total_cached_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.total_reasoning_tokens: int = 0
        self.live_api_calls: int = 0
        self.disk_cache_hits: int = 0
        self.budget_tripped: bool = False
        self._by_tag: dict[str, dict[str, Any]] = {}

    @property
    def model_name(self) -> str:
        return self.model_spec.model_id

    def _build_request_body(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens_override: int | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model_spec.model_id,
            "messages": [{"role": str(m["role"]), "content": str(m["content"])} for m in messages],
            "max_tokens": int(max_tokens_override or self._max_tokens),
            "usage": {"include": True},
        }
        if self.model_spec.supports("temperature"):
            body["temperature"] = self._temperature
        if self.model_spec.supports("seed"):
            body["seed"] = self._seed
        if self._reasoning_effort and self.model_spec.supports("reasoning"):
            body["reasoning"] = {"effort": str(self._reasoning_effort), "exclude": True}
        return body

    def _cache_key(self, body: Mapping[str, Any]) -> str:
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _http_post(self, body: dict[str, Any]) -> dict[str, Any]:
        if self._transport is not None:
            return self._transport(body)
        if not self._api_key:
            raise RuntimeError("OPENROUTER_API_KEY is required for live OpenRouter API requests.")
        raw_bytes = json.dumps(body).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/jkupaswe/fog-trace-gym",
            "X-Title": "fog-trace-gym-exp23",
            "User-Agent": "fog-trace-gym-exp23/1.0",
        }
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            req = urllib.request.Request(
                OPENROUTER_CHAT_URL,
                data=raw_bytes,
                headers=headers,
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self._timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                code = int(exc.code)
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                last_exc = RuntimeError(f"OpenRouter HTTP {code}: {err_body}")
                if code in (429, 500, 502, 503, 504) and attempt < self._max_retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise last_exc from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(1.5 * (2**attempt))
                    continue
                raise RuntimeError(f"OpenRouter network error after retries: {exc}") from exc
        raise RuntimeError(f"OpenRouter request failed: {last_exc}")

    def _record_accounting(
        self,
        *,
        tag: str,
        is_live: bool,
        p_tok: int,
        cached_tok: int,
        c_tok: int,
        reason_tok: int,
        cost_usd: float,
    ) -> None:
        self.total_prompt_tokens += p_tok
        self.total_cached_prompt_tokens += cached_tok
        self.total_completion_tokens += c_tok
        self.total_reasoning_tokens += reason_tok
        if is_live:
            self.live_api_calls += 1
            self.total_live_cost_usd += cost_usd
        else:
            self.disk_cache_hits += 1
            self.total_cached_replay_cost_usd += cost_usd

        bucket = self._by_tag.setdefault(
            tag,
            {
                "live_api_calls": 0,
                "disk_cache_hits": 0,
                "prompt_tokens": 0,
                "cached_prompt_tokens": 0,
                "completion_tokens": 0,
                "reasoning_tokens": 0,
                "live_cost_usd": 0.0,
                "cached_replay_cost_usd": 0.0,
            },
        )
        bucket["prompt_tokens"] += p_tok
        bucket["cached_prompt_tokens"] += cached_tok
        bucket["completion_tokens"] += c_tok
        bucket["reasoning_tokens"] += reason_tok
        if is_live:
            bucket["live_api_calls"] += 1
            bucket["live_cost_usd"] += cost_usd
        else:
            bucket["disk_cache_hits"] += 1
            bucket["cached_replay_cost_usd"] += cost_usd

    def generate_turn(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        tag: str = "default",
        max_tokens_override: int | None = None,
    ) -> tuple[str, int, int, float]:
        """Run one cached/budget-guarded chat completion returning `(text, prompt_tok, comp_tok, wall_s)`."""
        body = self._build_request_body(messages, max_tokens_override=max_tokens_override)
        digest = self._cache_key(body)
        cache_path = self._cache_dir / f"{digest}.json"

        # 1. Deterministic disk cache hit ($0.00 live cost)
        if cache_path.is_file():
            cached_obj = json.loads(cache_path.read_text(encoding="utf-8"))
            text = str(cached_obj.get("assistant_text", ""))
            p_tok = int(cached_obj.get("prompt_tokens", 0))
            cached_tok = int(cached_obj.get("cached_prompt_tokens", 0))
            c_tok = int(cached_obj.get("completion_tokens", 0))
            reason_tok = int(cached_obj.get("reasoning_tokens", 0))
            cost_usd = float(cached_obj.get("cost_usd", 0.0))
            with self._lock:
                self._record_accounting(
                    tag=tag,
                    is_live=False,
                    p_tok=p_tok,
                    cached_tok=cached_tok,
                    c_tok=c_tok,
                    reason_tok=reason_tok,
                    cost_usd=cost_usd,
                )
            return text, p_tok, c_tok, 0.0

        # 2. Pre-flight live USD circuit-breaker check
        with self._lock:
            if self.total_live_cost_usd >= self.max_usd:
                self.budget_tripped = True
                raise BudgetExceededError(
                    f"Hard OpenRouter USD circuit-breaker triggered BEFORE request: "
                    f"live_spend=${self.total_live_cost_usd:.4f} >= max_usd=${self.max_usd:.2f}"
                )

        # 3. Execute live request
        t0 = time.perf_counter()
        resp_json = self._http_post(body)
        wall_s = max(0.0, time.perf_counter() - t0)

        text = _extract_assistant_content(resp_json)
        usage = resp_json.get("usage") or {}
        p_tok, cached_tok, c_tok, reason_tok, cost_usd = _compute_usage_cost_usd(
            usage if isinstance(usage, Mapping) else {},
            self.model_spec,
        )

        # Persist deterministically via atomic rename so retries cost $0.00
        cache_record = {
            "schema": "openrouter_exp23_cache_v1",
            "sha256": digest,
            "model_id": self.model_spec.model_id,
            "assistant_text": text,
            "prompt_tokens": p_tok,
            "cached_prompt_tokens": cached_tok,
            "completion_tokens": c_tok,
            "reasoning_tokens": reason_tok,
            "cost_usd": cost_usd,
            "wall_seconds": round(wall_s, 4),
            "usage_raw": usage,
        }
        tmp_path = self._cache_dir / f"{digest}.{os.getpid()}.{threading.get_ident()}.tmp"
        tmp_path.write_text(json.dumps(cache_record, sort_keys=True), encoding="utf-8")
        os.replace(tmp_path, cache_path)

        # 4. Post-flight live USD circuit-breaker check
        with self._lock:
            self._record_accounting(
                tag=tag,
                is_live=True,
                p_tok=p_tok,
                cached_tok=cached_tok,
                c_tok=c_tok,
                reason_tok=reason_tok,
                cost_usd=cost_usd,
            )
            if self.total_live_cost_usd > self.max_usd:
                self.budget_tripped = True
                raise BudgetExceededError(
                    f"Hard OpenRouter USD circuit-breaker triggered AFTER request: "
                    f"live_spend=${self.total_live_cost_usd:.4f} > max_usd=${self.max_usd:.2f}"
                )

        return text, p_tok, c_tok, wall_s

    def tagged(self, tag: str, *, max_tokens_override: int | None = None) -> TaggedFrontierGenerator:
        return TaggedFrontierGenerator(self, tag=tag, max_tokens_override=max_tokens_override)

    def billing_ledger(self) -> dict[str, Any]:
        with self._lock:
            by_tag_clean = {
                k: {
                    **v,
                    "live_cost_usd": round(float(v["live_cost_usd"]), 6),
                    "cached_replay_cost_usd": round(float(v["cached_replay_cost_usd"]), 6),
                    "total_cost_equivalent_usd": round(
                        float(v["live_cost_usd"]) + float(v["cached_replay_cost_usd"]), 6
                    ),
                }
                for k, v in sorted(self._by_tag.items())
            }
            return {
                "model_spec": self.model_spec.to_dict(),
                "max_usd_cap": round(self.max_usd, 4),
                "budget_tripped": bool(self.budget_tripped),
                "live_api_calls": int(self.live_api_calls),
                "disk_cache_hits": int(self.disk_cache_hits),
                "total_prompt_tokens": int(self.total_prompt_tokens),
                "total_cached_prompt_tokens": int(self.total_cached_prompt_tokens),
                "prompt_cache_hit_rate": round(
                    self.total_cached_prompt_tokens / float(max(1, self.total_prompt_tokens)), 4
                ),
                "total_completion_tokens": int(self.total_completion_tokens),
                "total_reasoning_tokens": int(self.total_reasoning_tokens),
                "total_live_cost_usd": round(self.total_live_cost_usd, 6),
                "total_cached_replay_cost_usd": round(self.total_cached_replay_cost_usd, 6),
                "total_cost_equivalent_usd": round(
                    self.total_live_cost_usd + self.total_cached_replay_cost_usd, 6
                ),
                "by_tag": by_tag_clean,
            }


class TaggedFrontierGenerator:
    """Thin `DiagnosisGenerator` adapter binding an arm/policy accounting tag."""

    def __init__(
        self,
        client: OpenRouterFrontierClient,
        *,
        tag: str,
        max_tokens_override: int | None = None,
    ) -> None:
        self._client = client
        self._tag = str(tag)
        self._max_tokens_override = max_tokens_override

    @property
    def model_name(self) -> str:
        return self._client.model_name

    def generate_turn(
        self,
        messages: Sequence[Mapping[str, str]],
    ) -> tuple[str, int, int, float]:
        return self._client.generate_turn(
            messages,
            tag=self._tag,
            max_tokens_override=self._max_tokens_override,
        )


# ---------------------------------------------------------------------------
# Deterministic Stratified 18-Case Blind Subset & 6-Chain Part B Builders
# ---------------------------------------------------------------------------


def select_exp23_blind_subset(
    split_manifest: Mapping[str, Any],
    blind_answers_by_id: Mapping[str, CaseGroundTruth],
    *,
    indices: Sequence[int] = (0, 3, 6),
) -> list[str]:
    """Deterministically select `18` blind cases (`[0, 3, 6]` per suite, zero outcome peeking)."""
    by_ds: dict[str, list[str]] = {ds: [] for ds in RCAEVAL_SUITES}
    for cid in split_manifest["blind_case_ids"]:
        gt = blind_answers_by_id[str(cid)]
        if gt.dataset in by_ds:
            by_ds[gt.dataset].append(str(cid))

    selected: list[str] = []
    cal_set = set(str(c) for c in split_manifest.get("cal_case_ids", []))
    for ds in RCAEVAL_SUITES:
        ids = by_ds[ds]
        for idx in indices:
            if idx >= len(ids):
                raise ValueError(f"Suite {ds} has only {len(ids)} blind cases, cannot pick index {idx}")
            cid = ids[int(idx)]
            if cid in cal_set:
                raise AssertionError(f"R2 leakage violation: {cid} is in cal_case_ids!")
            selected.append(cid)

    if len(set(selected)) != len(selected):
        raise AssertionError("Duplicate case IDs selected in Exp 2.3 blind subset!")
    return selected


@dataclass(frozen=True)
class IncidentChain:
    """3-incident same-system continuous on-call chain (ground truth kept for post-hoc scoring ONLY)."""

    chain_id: str
    system_short: str
    system_name: str
    case_ids: tuple[str, str, str]
    datasets: tuple[str, str, str]
    root_cause_services: tuple[str, str, str]
    fault_types: tuple[str, str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "chain_id": self.chain_id,
            "system_short": self.system_short,
            "system_name": self.system_name,
            "case_ids": list(self.case_ids),
            "datasets": list(self.datasets),
            "root_cause_services": list(self.root_cause_services),
            "fault_types": list(self.fault_types),
        }


def _find_valid_3chain_order(
    pool_ids: Sequence[str],
    answers_by_id: Mapping[str, CaseGroundTruth],
) -> tuple[str, str, str]:
    """Deterministically pick a 3-case ordering with `rc_1 != rc_2`, `rc_2 != rc_3`, mixing RE2 & RE3."""
    n = len(pool_ids)
    # Try strict mix + distinct adjacent root causes
    for i in range(n):
        for j in range(n):
            if j == i:
                continue
            rc_i = to_service(answers_by_id[pool_ids[i]].root_cause_service)
            rc_j = to_service(answers_by_id[pool_ids[j]].root_cause_service)
            if rc_i == rc_j:
                continue
            for k in range(n):
                if k in (i, j):
                    continue
                rc_k = to_service(answers_by_id[pool_ids[k]].root_cause_service)
                if rc_j == rc_k:
                    continue
                suites = {
                    answers_by_id[pool_ids[i]].suite,
                    answers_by_id[pool_ids[j]].suite,
                    answers_by_id[pool_ids[k]].suite,
                }
                if len(suites) >= 2:
                    return (pool_ids[i], pool_ids[j], pool_ids[k])
    raise ValueError(f"Could not construct valid 3-incident chain from pool {list(pool_ids)}")


def build_part_b_blind_chains(
    sub18_ids: Sequence[str],
    blind_answers_by_id: Mapping[str, CaseGroundTruth],
) -> list[IncidentChain]:
    """Build `6` deterministic `3`-incident same-system blind chains (`2` OB, `2` SS, `2` TT).

    Uses every blind case in `sub18_ids` (`18 = 6 x 3`) exactly once, guaranteeing:
      - Same microservice system within every chain,
      - `rc_1 != rc_2` and `rc_2 != rc_3`,
      - Both `RE2` and `RE3` incidents mixed in every chain.
    """
    by_sys: dict[str, dict[str, list[str]]] = {}
    for cid in sub18_ids:
        gt = blind_answers_by_id[cid]
        by_sys.setdefault(gt.system_short, {"RE2": [], "RE3": []})[gt.suite].append(cid)

    chains: list[IncidentChain] = []
    for sys_short in ("OB", "SS", "TT"):
        re2 = list(by_sys.get(sys_short, {}).get("RE2", []))
        re3 = list(by_sys.get(sys_short, {}).get("RE3", []))
        if len(re2) < 3 or len(re3) < 3:
            raise ValueError(f"System {sys_short} requires 3 RE2 + 3 RE3 cases, got {len(re2)}/{len(re3)}")

        # Partition 6 same-system cases into two disjoint 3-case chains cleanly
        # Preferred deterministic partition:
        #   Chain 1: RE2[0] -> RE3[0] -> RE2[2] (or backtrack over partitions if rc collision occurs)
        #   Chain 2: RE3[1] -> RE2[1] -> RE3[2]
        all6 = re2 + re3
        pair_found: tuple[tuple[str, str, str], tuple[str, str, str]] | None = None

        # Try canonical interleaving first, then deterministic exact partition search
        canonical_c1 = (re2[0], re3[0], re2[2])
        canonical_c2 = (re3[1], re2[1], re3[2])

        def _valid_triple(tri: tuple[str, str, str]) -> bool:
            gts = [blind_answers_by_id[c] for c in tri]
            rcs = [to_service(g.root_cause_service) for g in gts]
            suites = {g.suite for g in gts}
            return (rcs[0] != rcs[1]) and (rcs[1] != rcs[2]) and (len(suites) >= 2)

        if _valid_triple(canonical_c1) and _valid_triple(canonical_c2):
            pair_found = (canonical_c1, canonical_c2)
        else:
            # Deterministic partition search preserving full 18-case disjoint coverage
            from itertools import combinations, permutations

            for sub_a in combinations(all6, 3):
                sub_b = tuple(c for c in all6 if c not in sub_a)
                valid_a = next((p for p in permutations(sub_a) if _valid_triple(p)), None)
                if valid_a is None:
                    continue
                valid_b = next((p for p in permutations(sub_b) if _valid_triple(p)), None)
                if valid_b is not None:
                    pair_found = (valid_a, valid_b)
                    break

        if pair_found is None:
            raise ValueError(f"Could not partition system {sys_short} cases into two valid 3-incident chains.")

        for idx, tri in enumerate(pair_found, start=1):
            gts = [blind_answers_by_id[c] for c in tri]
            chains.append(
                IncidentChain(
                    chain_id=f"{sys_short}-{idx}",
                    system_short=sys_short,
                    system_name=gts[0].system_name,
                    case_ids=(tri[0], tri[1], tri[2]),
                    datasets=(gts[0].dataset, gts[1].dataset, gts[2].dataset),
                    root_cause_services=(
                        to_service(gts[0].root_cause_service),
                        to_service(gts[1].root_cause_service),
                        to_service(gts[2].root_cause_service),
                    ),
                    fault_types=(gts[0].fault_type, gts[1].fault_type, gts[2].fault_type),
                )
            )

    # Hard verification
    used = [c for ch in chains for c in ch.case_ids]
    if len(used) != len(sub18_ids) or set(used) != set(sub18_ids):
        raise AssertionError("Part B chains did not cover the exact 18 blind cases disjointly!")
    for ch in chains:
        if ch.root_cause_services[0] == ch.root_cause_services[1]:
            raise AssertionError(f"Chain {ch.chain_id} violates rc_1 != rc_2")
        if ch.root_cause_services[1] == ch.root_cause_services[2]:
            raise AssertionError(f"Chain {ch.chain_id} violates rc_2 != rc_3")
    return chains


def build_calibration_chains(
    cal_answers_by_id: Mapping[str, CaseGroundTruth],
    *,
    systems: Sequence[str] = ("OB", "TT"),
) -> list[IncidentChain]:
    """Build `2` deterministic `3`-incident chains strictly from `Exp 2.2`'s `15` calibration cases (`R2`)."""
    by_sys: dict[str, list[str]] = {}
    for cid in sorted(cal_answers_by_id.keys()):
        gt = cal_answers_by_id[cid]
        by_sys.setdefault(gt.system_short, []).append(cid)

    chains: list[IncidentChain] = []
    for sys_short in systems:
        pool = by_sys.get(sys_short, [])
        if len(pool) < 3:
            continue
        tri = _find_valid_3chain_order(pool, cal_answers_by_id)
        gts = [cal_answers_by_id[c] for c in tri]
        chains.append(
            IncidentChain(
                chain_id=f"Cal-{sys_short}",
                system_short=sys_short,
                system_name=gts[0].system_name,
                case_ids=tri,
                datasets=(gts[0].dataset, gts[1].dataset, gts[2].dataset),
                root_cause_services=(
                    to_service(gts[0].root_cause_service),
                    to_service(gts[1].root_cause_service),
                    to_service(gts[2].root_cause_service),
                ),
                fault_types=(gts[0].fault_type, gts[1].fault_type, gts[2].fault_type),
            )
        )
    if len(chains) < 2:
        raise ValueError(f"Expected 2 calibration chains across {systems}, built {len(chains)}")
    return chains[:2]


def calibrate_tau_shift(
    cal_chains: Sequence[IncidentChain],
    cal_ears_by_id: Mapping[str, CachedPerServiceEarCase],
    *,
    burnin_blocks: int = DEFAULT_BURNIN_BLOCKS,
) -> dict[str, Any]:
    """Calibrate unsupervised shift threshold `tau_shift` strictly on `2` calibration chains (`R2`).

    Uses ONLY observable `0.6B` `score_c2` vectors (zero ground truth, zero blind data):
      - Within-window stationary noise floor: `1 - cos(v_even, v_odd)` on post-burn-in blocks.
      - Cross-incident transition shifts: `1 - cos(v_k, v_{k-1})` for `k in {2, 3}`.
      - Sets `tau_shift = clamp(0.5 * (median(stationary) + min(cross)), 0.02, 0.50)`.
    """
    stat_shifts: list[float] = []
    cross_shifts: list[float] = []
    chain_details: list[dict[str, Any]] = []

    for ch in cal_chains:
        ears = [cal_ears_by_id[cid] for cid in ch.case_ids]
        c_stat: list[float] = []
        c_cross: list[float] = []
        for idx, ear in enumerate(ears):
            svcs_i = sorted(ear.services.keys())
            v_e = compute_service_intensity_vector(ear, svcs_i, burnin_blocks=burnin_blocks, parity="even")
            v_o = compute_service_intensity_vector(ear, svcs_i, burnin_blocks=burnin_blocks, parity="odd")
            s_stat = compute_subspace_shift(v_e, v_o)
            stat_shifts.append(s_stat)
            c_stat.append(round(s_stat, 4))
            if idx >= 1:
                svcs_pair = sorted(set(ears[idx - 1].services.keys()) | set(ear.services.keys()))
                v_prev = compute_service_intensity_vector(
                    ears[idx - 1], svcs_pair, burnin_blocks=burnin_blocks
                )
                v_curr = compute_service_intensity_vector(
                    ear, svcs_pair, burnin_blocks=burnin_blocks
                )
                s_cross = compute_subspace_shift(v_prev, v_curr)
                cross_shifts.append(s_cross)
                c_cross.append(round(s_cross, 4))
        chain_details.append(
            {
                "chain_id": ch.chain_id,
                "case_ids": list(ch.case_ids),
                "stationary_even_odd_shifts": c_stat,
                "cross_window_shifts": c_cross,
            }
        )

    med_stat = float(statistics.median(stat_shifts)) if stat_shifts else 0.05
    min_cross = float(min(cross_shifts)) if cross_shifts else 0.15
    med_cross = float(statistics.median(cross_shifts)) if cross_shifts else 0.15
    raw_tau = max(med_stat, 0.5 * (med_stat + med_cross))
    tau_shift = max(0.02, min(0.50, raw_tau))

    return {
        "tau_shift": round(float(tau_shift), 4),
        "median_stationary_shift": round(med_stat, 4),
        "min_cross_incident_shift": round(min_cross, 4),
        "median_cross_incident_shift": round(med_cross, 4),
        "mean_cross_incident_shift": round(
            (sum(cross_shifts) / float(len(cross_shifts))) if cross_shifts else 0.0, 4
        ),
        "burnin_blocks": int(burnin_blocks),
        "num_calibration_chains": len(cal_chains),
        "calibration_chains": chain_details,
    }


# ---------------------------------------------------------------------------
# Part A: Arm F0 (Single-Shot 48k Raw Dump) & Arm F3 (Uncapped Burn-In C2 Toolkit)
# ---------------------------------------------------------------------------


ARM_F0_SYSTEM_PROMPT: str = """You are a senior SRE diagnosing a live microservice incident from blind logs and distributed traces ONLY.
OS/container metrics are NOT available, and you have NO access to fault injection timestamps or ground-truth labels.
Analyze the service list, Jaeger RPC trace call-graph summary, and chronological blind telemetry stream below.
Reply with ONLY ONE valid JSON object (no markdown fences, no extra prose):
{"ranks": ["service_1", "service_2", "service_3", "service_4", "service_5"], "reasoning": "brief root-cause evidence"}

Rules:
- Rank the top 5 most likely root-cause microservices (most likely FIRST).
- Every service in `ranks` MUST come strictly from `candidate_services`."""


def build_arm_f0_single_shot_prompt(
    blind_view: BlindCaseView,
    *,
    max_stream_tokens: int = DEFAULT_F0_MAX_STREAM_TOKENS,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Build strictly blind `Logs+Traces-Only` single-shot prompt (up to `48,000` raw stream tokens)."""
    max_chars = max(4000, int(max_stream_tokens) * 4)
    per_svc = partition_blind_stream_by_service(blind_view.stream_text)
    list_services_obj = {
        "case_id": blind_view.case_id,
        "system": blind_view.system_name,
        "dataset": blind_view.dataset,
        "candidate_services": list(blind_view.candidate_services),
        "services_with_telemetry": sorted(per_svc.keys()),
        "has_metrics": False,
        "has_logs": blind_view.has_logs,
        "has_traces": blind_view.has_traces,
        "stream_duration_seconds": blind_view.stream_duration_seconds,
    }
    trace_ov = compute_blind_trace_callgraph_overview(blind_view, top_k=15)

    raw_stream = blind_view.stream_text
    truncated = False
    if len(raw_stream) <= max_chars:
        stream_snippet = raw_stream
    else:
        truncated = True
        lines = raw_stream.splitlines()
        avg_line = max(1.0, len(raw_stream) / float(max(1, len(lines))))
        target_lines = max(10, int(max_chars / avg_line))
        idxs = _uniform_stride_indices(len(lines), min(len(lines), target_lines))
        kept: list[str] = []
        used_chars = 0
        for i in idxs:
            ln = lines[i]
            add = len(ln) + (1 if kept else 0)
            if used_chars + add > max_chars:
                break
            kept.append(ln)
            used_chars += add
        stream_snippet = "\n".join(kept)

    user_content = (
        f"=== SERVICE METADATA (list_services) ===\n"
        f"{json.dumps(list_services_obj, sort_keys=True)}\n\n"
        f"=== TRACE CALLGRAPH OVERVIEW (get_trace_callgraph_overview) ===\n"
        f"{json.dumps(trace_ov, sort_keys=True)}\n\n"
        f"=== BLIND CHRONOLOGICAL LOGS & TRACES ({'uniform-strided to ' + str(max_stream_tokens) + ' tok cap' if truncated else 'complete stream'}) ===\n"
        f"{stream_snippet}\n\n"
        f"Identify the single root-cause microservice and return ONLY JSON: "
        f'{{"ranks": ["svc1", "svc2", "svc3", "svc4", "svc5"], "reasoning": "..."}}.'
    )
    messages = [
        {"role": "system", "content": ARM_F0_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    meta = {
        "stream_chars_total": len(raw_stream),
        "stream_chars_included": len(stream_snippet),
        "stream_truncated": bool(truncated),
    }
    return messages, meta


def _parse_single_shot_ranks(
    text: str,
    candidate_services: Sequence[str],
) -> tuple[list[str], str, bool]:
    """Parse either `{"ranks": [...]}` or `{"tool": "submit", "args": {"ranks": [...]}}` cleanly."""
    cleaned = str(text or "").strip()
    valid_set = set(candidate_services)

    # First try submit tool call format
    t_name, t_args = _parse_tool_call(cleaned)
    if t_name == "submit" and isinstance(t_args.get("ranks"), list):
        ranks = normalize_service_ranks([str(x) for x in t_args["ranks"]])[:5]
        filt = [r for r in ranks if r in valid_set]
        return (filt if filt else ranks), str(t_args.get("reasoning") or "")[:500], True

    # Next scan balanced JSON objects for `ranks`
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    candidates = [fence.group(1)] if fence else []
    depth = 0
    start = -1
    for i, ch in enumerate(cleaned):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                candidates.append(cleaned[start : i + 1])
                start = -1
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("ranks"), list):
            ranks = normalize_service_ranks([str(x) for x in obj["ranks"]])[:5]
            filt = [r for r in ranks if r in valid_set]
            return (filt if filt else ranks), str(obj.get("reasoning") or "")[:500], True

    return _fallback_extract_ranks(cleaned, candidate_services), f"fallback_parse: {cleaned[:200]}", False


def run_arm_f0_single_shot(
    *,
    blind_view: BlindCaseView,
    generator: DiagnosisGenerator,
    arm_name: str = "arm_f0_long_context_raw_dump",
    max_stream_tokens: int = DEFAULT_F0_MAX_STREAM_TOKENS,
) -> dict[str, Any]:
    """Execute `Arm F0` single-shot long-context raw dump (strictly `Logs+Traces-Only`)."""
    messages, meta = build_arm_f0_single_shot_prompt(
        blind_view,
        max_stream_tokens=max_stream_tokens,
    )
    reply, p_tok, c_tok, dt = generator.generate_turn(messages)
    ranks, reasoning, parsed_cleanly = _parse_single_shot_ranks(
        reply, blind_view.candidate_services
    )
    return {
        "case_id": blind_view.case_id,
        "arm_name": str(arm_name),
        "mode": "logs_traces_only",
        "ranks": ranks[:5],
        "reasoning": reasoning,
        "tool_calls": [],
        "num_tool_calls": 1,
        "submitted_cleanly": bool(parsed_cleanly),
        "touched_services": [],
        "num_lazy_services_scanned": 0,
        "lazy_ear_prefill_tokens": 0,
        "skim_ear_prefill_tokens": 0,
        "deep_ear_prefill_tokens": 0,
        "lazy_ear_wall_seconds": 0.0,
        "cortex_input_tokens": int(p_tok),
        "cortex_output_tokens": int(c_tok),
        "cortex_total_tokens": int(p_tok + c_tok),
        "cortex_wall_seconds": round(float(dt), 4),
        **meta,
    }


class UncappedAntiUUIDToolkit(SurgicalBlindCaseToolkit):
    """`Arm F3` / `Policy S3` toolkit: `Logs+Traces-Only`, `2`-block burn-in & uncapped all-service `0.6B` triage.

    Fixes both `Exp 2.2b` bottlenecks at `$0` GPU cost using cached per-service `0.6B` scores:
      1. `2`-block causal burn-in damping (`b <= 1` damped) prevents cold-start opening prefixes
         from outranking genuine post-burn-in faults.
      2. Removes the `M = 4` heuristic pre-filter: `triage_service_logs()` ranks ALL active
         services by burn-in-damped `0.6B` `score_c2` anomaly intensity.
      3. Honest streaming `0.6B` token accounting: charges an `8`-block (`512`-token) per-service
         tail-burst skim across all active services on triage PLUS remaining full-service tokens
         only for services deeply inspected via `inspect_logs_and_traces`.
    """

    def __init__(
        self,
        *,
        blind_view: BlindCaseView,
        persvc_ear: CachedPerServiceEarCase,
        per_service_streams: Mapping[str, str],
        arm_name: str = "arm_f3_memfog_c2_uncapped",
        burnin_blocks: int = DEFAULT_BURNIN_BLOCKS,
        skim_blocks_per_service: int = DEFAULT_SKIM_BLOCKS_PER_SERVICE,
        keep_fraction: float = DEFAULT_KEEP_FRACTION,
        max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
        triage_top_k: int = 12,
    ) -> None:
        self._persvc_ear = persvc_ear
        self._burnin_blocks = max(0, int(burnin_blocks))
        self._skim_blocks = max(1, int(skim_blocks_per_service))
        self._triage_top_k = max(1, int(triage_top_k))
        self._charged_ear_tokens_by_svc: dict[str, int] = {}
        self.skim_ear_prefill_tokens: int = 0
        self.deep_ear_prefill_tokens: int = 0
        self._triage_done: bool = False
        self._uncapped_ranked_services: list[str] = []

        def _score_svc(svc: str) -> tuple[CachedServiceEar, list[float], list[int], list[float]]:
            se = self._persvc_ear.services[svc]
            damped = apply_burnin_damping(se.score_c2, burnin_blocks=self._burnin_blocks)
            k_s = compute_keep_budget(se.num_blocks, keep_fraction=keep_fraction)
            sel = select_top_k_deterministic(damped, k_s)
            return se, damped, sel, [0.0] * len(sel)

        all_active = sorted(
            s for s, txt in per_service_streams.items() if txt.strip() and s in persvc_ear.services
        )
        super().__init__(
            blind_view=blind_view,
            arm_name=arm_name,
            arm_kind="lazy_0p6b",
            mode="logs_traces_only",
            per_service_streams=per_service_streams,
            score_service_fn=_score_svc,
            lazy_triage_candidates=all_active,
            keep_fraction=keep_fraction,
            max_tool_chars=max_tool_chars,
        )

    def _charge_skim_tokens(self, svc: str, se: CachedServiceEar) -> None:
        skim_cap = self._skim_blocks * max(1, int(se.block_size))
        skim_tok = min(int(se.prefill_tokens), skim_cap)
        prev = self._charged_ear_tokens_by_svc.get(svc, 0)
        if skim_tok > prev:
            delta = skim_tok - prev
            self._charged_ear_tokens_by_svc[svc] = skim_tok
            self.skim_ear_prefill_tokens += delta
            self.lazy_ear_prefill_tokens += delta
            frac = delta / float(max(1, int(se.prefill_tokens)))
            self.lazy_ear_wall_seconds += float(se.ear_wall_seconds) * frac

    def _charge_deep_tokens(self, svc: str, se: CachedServiceEar) -> None:
        full_tok = int(se.prefill_tokens)
        prev = self._charged_ear_tokens_by_svc.get(svc, 0)
        if full_tok > prev:
            delta = full_tok - prev
            self._charged_ear_tokens_by_svc[svc] = full_tok
            self.deep_ear_prefill_tokens += delta
            self.lazy_ear_prefill_tokens += delta
            frac = delta / float(max(1, full_tok))
            self.lazy_ear_wall_seconds += float(se.ear_wall_seconds) * frac

    def _ensure_lazy_scored(
        self,
        svc: str,
    ) -> tuple[CachedServiceEar, list[float], list[int], list[float]] | None:
        svc_norm = to_service(svc)
        if svc_norm not in self._per_service_streams or not self._per_service_streams[svc_norm].strip():
            return None
        if svc_norm not in self._persvc_ear.services:
            return None
        cached = self._lazy_scored_cache.get(svc_norm)
        if cached is None:
            assert self._score_service_fn is not None
            cached = self._score_service_fn(svc_norm)
            self._lazy_scored_cache[svc_norm] = cached
        if svc_norm not in self.touched_services:
            self.touched_services.append(svc_norm)
        self._charge_deep_tokens(svc_norm, cached[0])
        return cached

    def _triage_service_logs(self) -> dict[str, Any]:
        active_svcs = [
            s
            for s in sorted(self._per_service_streams)
            if self._per_service_streams[s].strip() and s in self._persvc_ear.services
        ]
        summaries: list[dict[str, Any]] = []
        for svc in active_svcs:
            se = self._persvc_ear.services[svc]
            if not self._triage_done:
                self._charge_skim_tokens(svc, se)
            damped = apply_burnin_damping(se.score_c2, burnin_blocks=self._burnin_blocks)
            if not damped:
                continue
            peak_sc, top3_sc = compute_service_anomaly_summary(
                se.score_c2, burnin_blocks=self._burnin_blocks, top_n=3
            )
            top_blocks = select_top_k_deterministic(damped, 1)
            top_b = int(top_blocks[0]) if top_blocks else 0
            c_s, c_e = se.block_char_spans[top_b]
            svc_txt = self._per_service_streams[svc]
            preview = svc_txt[c_s:c_e].strip()[:320]
            summaries.append(
                {
                    "service": svc,
                    "peak_anomaly_score": round(float(peak_sc), 4),
                    "top3_mean_score": round(float(top3_sc), 4),
                    "num_blocks": int(se.num_blocks),
                    "top_block_preview": preview,
                }
            )
        self._triage_done = True
        summaries.sort(
            key=lambda r: (
                -float(r["peak_anomaly_score"]),
                -float(r["top3_mean_score"]),
                r["service"],
            )
        )
        self._uncapped_ranked_services = [str(r["service"]) for r in summaries]
        # Keep top 4 ranked services as default fallback if model invokes inspect(service=None)
        self._lazy_candidates = self._uncapped_ranked_services[:4]
        return {
            "triage_mode": "uncapped_all_service_0p6b_burnin",
            "burnin_blocks_damped": int(self._burnin_blocks),
            "active_services_ranked": len(active_svcs),
            "skim_blocks_per_service": int(self._skim_blocks),
            "skim_ear_tokens_charged": int(self.skim_ear_prefill_tokens),
            "service_summaries": summaries[: self._triage_top_k],
            "note": (
                "Ranked ALL active services with isolated per-service 0.6B hidden+spectral "
                "anti-UUID scores (2-block cold-start burn-in damped). Call "
                "inspect_logs_and_traces(service=...) on top suspects for their top-10% blocks."
            ),
        }


def run_arm_f3_uncapped_case(
    *,
    blind_view: BlindCaseView,
    persvc_ear: CachedPerServiceEarCase,
    per_service_streams: Mapping[str, str],
    generator: DiagnosisGenerator,
    arm_name: str = "arm_f3_memfog_c2_uncapped",
    burnin_blocks: int = DEFAULT_BURNIN_BLOCKS,
    skim_blocks_per_service: int = DEFAULT_SKIM_BLOCKS_PER_SERVICE,
    keep_fraction: float = DEFAULT_KEEP_FRACTION,
    max_steps: int = DEFAULT_MAX_AGENT_STEPS,
    max_tool_chars: int = DEFAULT_PART_A_MAX_TOOL_CHARS,
) -> dict[str, Any]:
    """Execute one `Arm F3` (`Arm C2-Uncapped`) `Logs+Traces-Only` diagnosis episode."""
    from eval_adapters.rcaeval_bridge import DIAGNOSIS_SYSTEM_PROMPT_LOGS_TRACES_ONLY

    toolkit = UncappedAntiUUIDToolkit(
        blind_view=blind_view,
        persvc_ear=persvc_ear,
        per_service_streams=per_service_streams,
        arm_name=arm_name,
        burnin_blocks=burnin_blocks,
        skim_blocks_per_service=skim_blocks_per_service,
        keep_fraction=keep_fraction,
        max_tool_chars=max_tool_chars,
    )
    init_user = (
        f"Incident case_id={blind_view.case_id} | system={blind_view.system_name} ({blind_view.dataset})\n"
        f"candidate_services: {json.dumps(blind_view.candidate_services)}\n"
        f"Available modalities: metrics=DISABLED, logs={blind_view.has_logs}, traces={blind_view.has_traces}.\n"
        f"Diagnose the root-cause service in at most {int(max_steps)} tool steps and finish with `submit`."
    )
    valid_tools_hint = (
        '{"tool": "triage_service_logs"|"get_trace_callgraph_overview"|'
        '"inspect_logs_and_traces"|"list_services"|"submit", "args": {...}}.'
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": DIAGNOSIS_SYSTEM_PROMPT_LOGS_TRACES_ONLY},
        {"role": "user", "content": init_user},
    ]

    tot_prompt_tok = 0
    tot_comp_tok = 0
    tot_cortex_wall = 0.0
    last_text = ""

    for step in range(1, int(max_steps) + 1):
        reply, p_tok, c_tok, dt = generator.generate_turn(messages)
        tot_prompt_tok += int(p_tok)
        tot_comp_tok += int(c_tok)
        tot_cortex_wall += float(dt)
        last_text = reply
        messages.append({"role": "assistant", "content": reply})

        t_name, t_args = _parse_tool_call(reply)
        if t_name is None:
            messages.append(
                {
                    "role": "user",
                    "content": f"Invalid tool JSON. Reply with ONLY ONE JSON object: {valid_tools_hint}",
                }
            )
            continue

        try:
            obs = toolkit.call(t_name, t_args)
        except ToolError as exc:
            obs = {"error": f"ToolError: {exc}"}
            toolkit.calls.append(
                {"seq": len(toolkit.calls) + 1, "tool": t_name, "args": t_args, "tool_error": True}
            )

        if toolkit.submission is not None:
            break
        remaining = int(max_steps) - step
        obs_str = json.dumps(obs, sort_keys=True)
        if len(obs_str) > max_tool_chars:
            obs_str = obs_str[:max_tool_chars] + "...}"
        nudge = (
            " FINAL STEP NEXT: You MUST call `submit` on your next turn."
            if remaining == 1
            else f" ({remaining} tool steps remaining.)"
        )
        messages.append({"role": "user", "content": f"Tool `{t_name}` result:\n{obs_str}\n{nudge}"})

    submitted_cleanly = toolkit.submission is not None
    if not submitted_cleanly:
        messages.append(
            {
                "role": "user",
                "content": (
                    "Step limit reached. Reply ONLY with a `submit` JSON call ranking up to 5 "
                    f"services strictly from {json.dumps(blind_view.candidate_services)}:\n"
                    '{"tool": "submit", "args": {"ranks": ["svc1", "svc2", "svc3", "svc4", "svc5"], "reasoning": "..."}}'
                ),
            }
        )
        reply, p_tok, c_tok, dt = generator.generate_turn(messages)
        tot_prompt_tok += int(p_tok)
        tot_comp_tok += int(c_tok)
        tot_cortex_wall += float(dt)
        last_text = reply
        t_name, t_args = _parse_tool_call(reply)
        if t_name == "submit":
            toolkit.call("submit", t_args)
            submitted_cleanly = toolkit.submission is not None

    if toolkit.submission is not None and toolkit.submission.get("ranks"):
        ranks = list(toolkit.submission["ranks"])
        reasoning = str(toolkit.submission.get("reasoning", ""))
    else:
        ranks = _fallback_extract_ranks(last_text, blind_view.candidate_services)
        reasoning = f"fallback_parse: {last_text[:200]}"

    return {
        "case_id": blind_view.case_id,
        "arm_name": str(arm_name),
        "mode": "logs_traces_only",
        "ranks": ranks[:5],
        "reasoning": reasoning,
        "tool_calls": list(toolkit.calls),
        "num_tool_calls": len(toolkit.calls),
        "submitted_cleanly": bool(submitted_cleanly),
        "touched_services": list(toolkit.touched_services),
        "num_lazy_services_scanned": len(toolkit.touched_services),
        "lazy_ear_prefill_tokens": int(toolkit.lazy_ear_prefill_tokens),
        "skim_ear_prefill_tokens": int(toolkit.skim_ear_prefill_tokens),
        "deep_ear_prefill_tokens": int(toolkit.deep_ear_prefill_tokens),
        "lazy_ear_wall_seconds": round(float(toolkit.lazy_ear_wall_seconds), 5),
        "cortex_input_tokens": int(tot_prompt_tok),
        "cortex_output_tokens": int(tot_comp_tok),
        "cortex_total_tokens": int(tot_prompt_tok + tot_comp_tok),
        "cortex_wall_seconds": round(float(tot_cortex_wall), 4),
    }


# ---------------------------------------------------------------------------
# Part B: Continuous Multi-Incident On-Call Daemon & Stale-Anchor Evaluation
# ---------------------------------------------------------------------------


DAEMON_SYSTEM_PROMPT_LOGS_TRACES_ONLY: str = """You are a continuous on-call SRE daemon monitoring a live microservice cluster across sequential telemetry windows (Window 1, Window 2, Window 3) from blind logs and distributed traces ONLY.
OS/container metrics are DISABLED, and you have NO access to fault injection timestamps or ground-truth labels.
The active incident root-cause service can change between telemetry windows. Always verify the CURRENT active telemetry window rather than assuming an older window's fault is still active.

Available tools (reply with ONLY ONE valid JSON object per turn, no extra text):
1. {"tool": "list_services", "args": {}}
   Returns system name, candidate_services, available modalities (logs/traces only), and active services for the CURRENT window.
2. {"tool": "get_trace_callgraph_overview", "args": {"top_k": 10}}
   Returns Jaeger RPC call-graph latency/status summaries for the CURRENT window.
3. {"tool": "triage_service_logs", "args": {}}
   Returns a log-triage overview for the CURRENT window highlighting anomalous services.
4. {"tool": "inspect_logs_and_traces", "args": {"service": "<service_name>", "page": 1}}
   Returns log/trace telemetry for one specific `service` in the CURRENT window.
5. {"tool": "submit", "args": {"ranks": ["service_1", "service_2", "service_3", "service_4", "service_5"], "reasoning": "brief evidence"}}
   Submits your top-5 ranked active root-cause services for the CURRENT window.

Protocol:
- For EACH new telemetry window, inspect the current window's tools (`triage_service_logs`, `get_trace_callgraph_overview`, and/or `inspect_logs_and_traces`) and call `submit` on or before step 4 of that window.
- Every service in `ranks` MUST come from `candidate_services`."""


def format_shift_eviction_tombstone(shift_t: float) -> str:
    """Exact 1-line decayed tombstone replacing evicted prior-window telemetry on subspace shift."""
    return (
        f"[Prior window telemetry evicted after unsupervised service-subspace shift "
        f"(shift={float(shift_t):.2f}); re-verify active fault from current window]"
    )


def _evict_prior_window_messages(
    history: Sequence[tuple[int, dict[str, str]]],
    *,
    current_window: int,
    shift_t: float,
) -> list[tuple[int, dict[str, str]]]:
    """Evict superseded prior-window raw tool outputs, preserving strict role alternation + 1-line tombstones."""
    tombstone = format_shift_eviction_tombstone(shift_t)
    kept: list[tuple[int, dict[str, str]]] = []
    evicted_windows_seen: set[int] = set()
    for w_idx, msg in history:
        if w_idx == 0 or w_idx >= current_window:
            kept.append((w_idx, msg))
            continue
        # Collapse all superseded prior-window tool outputs & intermediate turns into one alternating tombstone pair
        if w_idx not in evicted_windows_seen:
            evicted_windows_seen.add(w_idx)
            kept.append(
                (
                    w_idx,
                    {
                        "role": "user",
                        "content": f"=== TELEMETRY WINDOW {w_idx} (ARCHIVED) ===\n{tombstone}",
                    },
                )
            )
            kept.append(
                (
                    w_idx,
                    {
                        "role": "assistant",
                        "content": (
                            f"Acknowledged Window {w_idx} telemetry eviction; "
                            "ready to verify the active fault strictly from the next telemetry window."
                        ),
                    },
                )
            )
    return kept


def _append_user_turn(
    history: list[tuple[int, dict[str, str]]],
    w_idx: int,
    content: str,
) -> None:
    """Append a `user` turn while maintaining strict `user`/`assistant` alternation."""
    if history and history[-1][1].get("role") == "user":
        prev_w, prev_msg = history[-1]
        history[-1] = (prev_w, {"role": "user", "content": f"{prev_msg['content']}\n\n{content}"})
    else:
        history.append((w_idx, {"role": "user", "content": content}))


def run_continuous_oncall_chain(
    *,
    chain: IncidentChain,
    blind_views_by_id: Mapping[str, BlindCaseView],
    persvc_ears_by_id: Mapping[str, CachedPerServiceEarCase],
    policy_name: str,  # "policy_s1_append_raw" | "policy_s2_append_grep" | "policy_s3_memfog_shift_eviction"
    generator: DiagnosisGenerator,
    tau_shift: float = 0.0723,
    burnin_blocks: int = DEFAULT_BURNIN_BLOCKS,
    max_steps_per_window: int = DEFAULT_PART_B_MAX_STEPS_PER_WINDOW,
    max_tool_chars: int = DEFAULT_PART_B_MAX_TOOL_CHARS,
) -> dict[str, Any]:
    """Run one persistent 3-window continuous on-call daemon session (`Logs+Traces-Only`, ZERO oracle reset)."""
    if policy_name not in (
        "policy_s1_append_raw",
        "policy_s2_append_grep",
        "policy_s3_memfog_shift_eviction",
    ):
        raise ValueError(f"Unsupported Part B policy: {policy_name!r}")

    # Tagged history `(window_idx, message)` where window_idx==0 is system prompt
    history: list[tuple[int, dict[str, str]]] = [
        (0, {"role": "system", "content": DAEMON_SYSTEM_PROMPT_LOGS_TRACES_ONLY})
    ]
    valid_tools_hint = (
        '{"tool": "triage_service_logs"|"get_trace_callgraph_overview"|'
        '"inspect_logs_and_traces"|"list_services"|"submit", "args": {...}}.'
    )

    window_results: list[dict[str, Any]] = []
    tot_prompt_tok = 0
    tot_comp_tok = 0
    tot_wall = 0.0
    tot_ear_tok = 0
    tot_skim_ear_tok = 0
    tot_deep_ear_tok = 0

    prev_ear: CachedPerServiceEarCase | None = None

    for w_idx, cid in enumerate(chain.case_ids, start=1):
        bv = blind_views_by_id[cid]
        assert_blind_view_clean(bv)
        pe = persvc_ears_by_id[cid]
        per_svc_streams = partition_blind_stream_by_service(bv.stream_text)
        per_svc_spans = {s: se.block_char_spans for s, se in pe.services.items()}

        # Unsupervised shift check (computed strictly from observable Window k-1 & Window k 0.6B score_c2!)
        shift_t = 0.0
        evicted = False
        if w_idx >= 2 and prev_ear is not None:
            pair_svcs = sorted(set(prev_ear.services.keys()) | set(pe.services.keys()))
            v_prev = compute_service_intensity_vector(
                prev_ear, pair_svcs, burnin_blocks=burnin_blocks
            )
            v_curr = compute_service_intensity_vector(
                pe, pair_svcs, burnin_blocks=burnin_blocks
            )
            shift_t = compute_subspace_shift(v_prev, v_curr)
            if policy_name == "policy_s3_memfog_shift_eviction" and shift_t > float(tau_shift):
                history = _evict_prior_window_messages(
                    history, current_window=w_idx, shift_t=shift_t
                )
                evicted = True

        # Build active window's strictly blind Logs+Traces-Only toolkit
        toolkit: SurgicalBlindCaseToolkit
        if policy_name == "policy_s1_append_raw":
            toolkit = SurgicalBlindCaseToolkit(
                blind_view=bv,
                arm_name=policy_name,
                arm_kind="raw",
                mode="logs_traces_only",
                per_service_streams=per_svc_streams,
                per_service_block_spans=per_svc_spans,
                max_tool_chars=max_tool_chars,
            )
        elif policy_name == "policy_s2_append_grep":
            toolkit = SurgicalBlindCaseToolkit(
                blind_view=bv,
                arm_name=policy_name,
                arm_kind="regex",
                mode="logs_traces_only",
                per_service_streams=per_svc_streams,
                per_service_block_spans=per_svc_spans,
                max_tool_chars=max_tool_chars,
            )
        else:
            toolkit = UncappedAntiUUIDToolkit(
                blind_view=bv,
                persvc_ear=pe,
                per_service_streams=per_svc_streams,
                arm_name=policy_name,
                burnin_blocks=burnin_blocks,
                max_tool_chars=max_tool_chars,
            )

        eviction_banner = (
            f"\n{format_shift_eviction_tombstone(shift_t)}" if evicted else ""
        )
        prev_ack = f"Window {w_idx - 1} submission recorded.\n\n" if (w_idx >= 2 and not evicted) else ""
        window_prompt = (
            f"{prev_ack}=== TELEMETRY WINDOW {w_idx} INGESTED ==={eviction_banner}\n"
            f"Diagnose current active root-cause top-5 ranking for Window {w_idx}.\n"
            f"case_id={bv.case_id} | system={bv.system_name} ({bv.dataset})\n"
            f"candidate_services: {json.dumps(bv.candidate_services)}\n"
            f"Available modalities: metrics=DISABLED, logs={bv.has_logs}, traces={bv.has_traces}.\n"
            f"You have at most {int(max_steps_per_window)} tool steps for Window {w_idx}; call `submit` on or before step {int(max_steps_per_window)}."
        )
        _append_user_turn(history, w_idx, window_prompt)

        w_prompt_tok = 0
        w_comp_tok = 0
        w_wall = 0.0
        last_text = ""

        for step in range(1, int(max_steps_per_window) + 1):
            msgs_now = [m for _, m in history]
            reply, p_tok, c_tok, dt = generator.generate_turn(msgs_now)
            w_prompt_tok += int(p_tok)
            w_comp_tok += int(c_tok)
            w_wall += float(dt)
            last_text = reply
            history.append((w_idx, {"role": "assistant", "content": reply}))

            t_name, t_args = _parse_tool_call(reply)
            if t_name is None:
                _append_user_turn(
                    history,
                    w_idx,
                    f"Invalid tool JSON for Window {w_idx}. Reply with ONLY ONE JSON object: {valid_tools_hint}",
                )
                continue

            try:
                obs = toolkit.call(t_name, t_args)
            except ToolError as exc:
                obs = {"error": f"ToolError: {exc}"}
                toolkit.calls.append(
                    {"seq": len(toolkit.calls) + 1, "tool": t_name, "args": t_args, "tool_error": True}
                )

            if toolkit.submission is not None:
                break

            remaining = int(max_steps_per_window) - step
            obs_str = json.dumps(obs, sort_keys=True)
            if len(obs_str) > max_tool_chars:
                obs_str = obs_str[:max_tool_chars] + "...}"
            nudge = (
                f" FINAL STEP NEXT FOR WINDOW {w_idx}: You MUST call `submit` on your next turn."
                if remaining == 1
                else f" ({remaining} tool steps remaining for Window {w_idx}.)"
            )
            _append_user_turn(
                history,
                w_idx,
                f"Tool `{t_name}` result (Window {w_idx}):\n{obs_str}\n{nudge}",
            )

        submitted_cleanly = toolkit.submission is not None
        if not submitted_cleanly:
            _append_user_turn(
                history,
                w_idx,
                (
                    f"Window {w_idx} step limit reached. Reply ONLY with a `submit` JSON call ranking up to 5 "
                    f"active services strictly from {json.dumps(bv.candidate_services)}:\n"
                    '{"tool": "submit", "args": {"ranks": ["svc1", "svc2", "svc3", "svc4", "svc5"], "reasoning": "..."}}'
                ),
            )
            reply, p_tok, c_tok, dt = generator.generate_turn([m for _, m in history])
            w_prompt_tok += int(p_tok)
            w_comp_tok += int(c_tok)
            w_wall += float(dt)
            last_text = reply
            history.append((w_idx, {"role": "assistant", "content": reply}))
            t_name, t_args = _parse_tool_call(reply)
            if t_name == "submit":
                toolkit.call("submit", t_args)
                submitted_cleanly = toolkit.submission is not None

        if toolkit.submission is not None and toolkit.submission.get("ranks"):
            ranks = list(toolkit.submission["ranks"])
            reasoning = str(toolkit.submission.get("reasoning", ""))
        else:
            ranks = _fallback_extract_ranks(last_text, bv.candidate_services)
            reasoning = f"fallback_parse: {last_text[:200]}"

        # Account ear tokens for Policy S3 (note: computing v_k uses the 8-block skim!)
        w_ear = int(toolkit.lazy_ear_prefill_tokens)
        w_skim = int(getattr(toolkit, "skim_ear_prefill_tokens", 0))
        w_deep = int(getattr(toolkit, "deep_ear_prefill_tokens", 0))
        if policy_name == "policy_s3_memfog_shift_eviction" and w_skim == 0:
            # Charge skim tokens for computing v_k even if agent skipped triage_service_logs
            skim_est = sum(
                min(int(se.prefill_tokens), DEFAULT_SKIM_BLOCKS_PER_SERVICE * max(1, int(se.block_size)))
                for se in pe.services.values()
            )
            w_skim = skim_est
            w_ear = max(w_ear, w_skim + w_deep)

        tot_prompt_tok += w_prompt_tok
        tot_comp_tok += w_comp_tok
        tot_wall += w_wall
        tot_ear_tok += w_ear
        tot_skim_ear_tok += w_skim
        tot_deep_ear_tok += w_deep
        prev_ear = pe

        window_results.append(
            {
                "window_index": int(w_idx),
                "case_id": bv.case_id,
                "dataset": bv.dataset,
                "ranks": ranks[:5],
                "reasoning": reasoning,
                "tool_calls": list(toolkit.calls),
                "num_tool_calls": len(toolkit.calls),
                "submitted_cleanly": bool(submitted_cleanly),
                "shift_t": round(float(shift_t), 4),
                "evicted_prior_context": bool(evicted),
                "cortex_input_tokens": int(w_prompt_tok),
                "cortex_output_tokens": int(w_comp_tok),
                "cortex_total_tokens": int(w_prompt_tok + w_comp_tok),
                "cortex_wall_seconds": round(float(w_wall), 4),
                "ear_tokens": int(w_ear),
                "skim_ear_tokens": int(w_skim),
                "deep_ear_tokens": int(w_deep),
                "history_messages_at_window_end": len(history),
            }
        )

    return {
        "chain_id": chain.chain_id,
        "system_short": chain.system_short,
        "system_name": chain.system_name,
        "policy_name": str(policy_name),
        "tau_shift": round(float(tau_shift), 4),
        "windows": window_results,
        "session_cortex_input_tokens": int(tot_prompt_tok),
        "session_cortex_output_tokens": int(tot_comp_tok),
        "session_cortex_total_tokens": int(tot_prompt_tok + tot_comp_tok),
        "session_cortex_wall_seconds": round(float(tot_wall), 4),
        "session_ear_tokens": int(tot_ear_tok),
        "session_skim_ear_tokens": int(tot_skim_ear_tok),
        "session_deep_ear_tokens": int(tot_deep_ear_tok),
    }


def score_part_b_policy(
    *,
    chains: Sequence[IncidentChain],
    chain_runs: Sequence[Mapping[str, Any]],
    blind_answers_by_id: Mapping[str, CaseGroundTruth],
) -> dict[str, Any]:
    """Score one Part B policy across Window 1 (clean start, n=6) and Windows 2&3 (post-shift, n=12)."""
    by_cid = {str(r["chain_id"]): r for r in chain_runs}

    w1_rows: list[dict[str, Any]] = []
    post_rows: list[dict[str, Any]] = []
    all_transitions: list[dict[str, Any]] = []

    tot_sess_cortex = 0
    tot_sess_ear = 0
    tot_sess_wall = 0.0

    for ch in chains:
        run = by_cid[ch.chain_id]
        tot_sess_cortex += int(run["session_cortex_total_tokens"])
        tot_sess_ear += int(run["session_ear_tokens"])
        tot_sess_wall += float(run["session_cortex_wall_seconds"])
        prior_rcs: list[str] = []

        for w_res in run["windows"]:
            w_idx = int(w_res["window_index"])
            cid = str(w_res["case_id"])
            gt = blind_answers_by_id[cid]
            active_rc = to_service(gt.root_cause_service)
            ranks = normalize_service_ranks(w_res.get("ranks", []))[:5]
            svc_rank = (ranks.index(active_rc) + 1) if active_rc in ranks else None
            insp = inspected_root_from_calls(w_res.get("tool_calls", []), active_rc)

            # Resolved prior root causes strictly excluding current active_rc
            stale_set = set(prior_rcs) - {active_rc}
            stale_at_1 = bool(ranks and ranks[0] in stale_set)
            stale_at_3 = bool(any(r in stale_set for r in ranks[:3]))

            row = {
                "chain_id": ch.chain_id,
                "system_short": ch.system_short,
                "window_index": w_idx,
                "case_id": cid,
                "dataset": gt.dataset,
                "fault_type": gt.fault_type,
                "active_rc": active_rc,
                "prior_stale_rcs": sorted(stale_set),
                "ranks": ranks,
                "service_rank": svc_rank,
                "n_candidates": int(gt.n_candidate_services),
                "answer_in_candidates": bool(gt.answer_in_candidates),
                "inspected_root": bool(insp),
                "stale_anchor_1": stale_at_1,
                "stale_anchor_3": stale_at_3,
                "shift_t": float(w_res.get("shift_t", 0.0)),
                "evicted_prior_context": bool(w_res.get("evicted_prior_context", False)),
                "cortex_total_tokens": int(w_res.get("cortex_total_tokens", 0)),
                "ear_tokens": int(w_res.get("ear_tokens", 0)),
            }
            if w_idx == 1:
                w1_rows.append(row)
            else:
                post_rows.append(row)
                all_transitions.append(row)
            prior_rcs.append(active_rc)

    def _agg(rows: Sequence[Mapping[str, Any]], *, include_stale: bool) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0, "AC@1": 0.0, "AC@3": 0.0, "AC@5": 0.0, "Avg@5": 0.0, "MRR@5": 0.0}
        ac = {
            k: sum(1 for r in rows if (r["service_rank"] is not None and int(r["service_rank"]) <= k))
            / float(n)
            for k in range(1, 6)
        }
        avg5 = sum(ac[k] for k in range(1, 6)) / 5.0
        mrr5 = (
            sum(compute_mrr5_reward(r["ranks"], r["active_rc"]) for r in rows) / float(n)
        )
        insp = sum(1 for r in rows if bool(r["inspected_root"])) / float(n)
        out: dict[str, Any] = {
            "n": n,
            "AC@1": round(ac[1], 4),
            "AC@3": round(ac[3], 4),
            "AC@5": round(ac[5], 4),
            "Avg@5": round(avg5, 4),
            "MRR@5": round(mrr5, 4),
            "Inspected@root": round(insp, 4),
        }
        if include_stale:
            out["Stale_Anchor@1"] = round(
                sum(1 for r in rows if bool(r["stale_anchor_1"])) / float(n), 4
            )
            out["Stale_Anchor@3"] = round(
                sum(1 for r in rows if bool(r["stale_anchor_3"])) / float(n), 4
            )
            out["Shift_Trigger_Rate"] = round(
                sum(1 for r in rows if bool(r["evicted_prior_context"])) / float(n), 4
            )
            out["mean_shift_t"] = round(
                sum(float(r["shift_t"]) for r in rows) / float(n), 4
            )
        return out

    n_chains = max(1, len(chains))
    return {
        "window1_clean_start": _agg(w1_rows, include_stale=False),
        "post_shift_windows_2_3": _agg(post_rows, include_stale=True),
        "post_shift_by_system": {
            sys_s: _agg([r for r in post_rows if r["system_short"] == sys_s], include_stale=True)
            for sys_s in ("OB", "SS", "TT")
        },
        "mean_session_cortex_tokens": round(tot_sess_cortex / float(n_chains), 1),
        "mean_session_ear_tokens": round(tot_sess_ear / float(n_chains), 1),
        "mean_session_wall_seconds": round(tot_sess_wall / float(n_chains), 3),
        "total_session_cortex_tokens": int(tot_sess_cortex),
        "total_session_ear_tokens": int(tot_sess_ear),
        "per_window_rows": w1_rows + post_rows,
        "post_shift_transitions": all_transitions,
    }


# ---------------------------------------------------------------------------
# Strictly Blind Mock Generators for Local CPU Tests (R6)
# ---------------------------------------------------------------------------


class MockFrontierSingleShotGenerator:
    """Strictly blind mock single-shot generator for `Arm F0` unit tests (`R6`)."""

    def __init__(self, model_name: str = "mock-frontier-flagship") -> None:
        self._model_name = str(model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate_turn(
        self,
        messages: Sequence[Mapping[str, str]],
    ) -> tuple[str, int, int, float]:
        full = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
        prompt_tok = max(1, len(full) // 4)
        cands: list[str] = []
        m_c = re.search(r'"candidate_services":\s*(\[[^\]]+\])', full)
        if m_c:
            try:
                cands = [str(x) for x in json.loads(m_c.group(1))]
            except Exception:
                cands = []
        scores: dict[str, float] = {s: 0.0 for s in cands}
        for ln in full.splitlines():
            low = ln.lower()
            ms = re.search(r"svc=([a-z0-9-]+)", low)
            if ms and ms.group(1) in scores:
                if SRE_REGEX.search(ln) or "status=5" in low or "oom" in low:
                    scores[ms.group(1)] += 3.0
                else:
                    scores[ms.group(1)] += 0.05
        ranked = sorted(cands, key=lambda s: (-scores.get(s, 0.0), s))
        reply = json.dumps(
            {
                "ranks": ranked[:5],
                "reasoning": f"Mock F0 single-shot fault density highest on {ranked[0] if ranked else 'unknown'}.",
            }
        )
        return reply, prompt_tok, 40, 0.001


class MockDaemonDiagnosisGenerator:
    """Strictly blind mock multi-window daemon generator for Part B CPU tests (`R6`).

    Reads ONLY the visible `messages` history — so un-evicted prior-window raw telemetry
    in `Policy S1`/`S2` genuinely biases its service evidence scores, whereas eviction in
    `Policy S3` clears stale evidence cleanly.
    """

    def __init__(self, model_name: str = "mock-frontier-flagship") -> None:
        self._model_name = str(model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate_turn(
        self,
        messages: Sequence[Mapping[str, str]],
    ) -> tuple[str, int, int, float]:
        prompt_tok = sum(max(1, len(str(m.get("content", ""))) // 4) for m in messages)
        # Locate start of current window in messages
        last_win_idx = 0
        for i, m in enumerate(messages):
            if m.get("role") == "user" and "=== TELEMETRY WINDOW" in str(m.get("content", "")):
                last_win_idx = i
        win_msgs = messages[last_win_idx:]
        n_asst_this_win = sum(1 for m in win_msgs if m.get("role") == "assistant")
        win_head = str(messages[last_win_idx].get("content", "")) if messages else ""
        has_traces = "traces=True" in win_head

        if n_asst_this_win == 0:
            return json.dumps({"tool": "triage_service_logs", "args": {}}), prompt_tok, 16, 0.001
        if n_asst_this_win == 1 and has_traces:
            return (
                json.dumps({"tool": "get_trace_callgraph_overview", "args": {"top_k": 10}}),
                prompt_tok,
                18,
                0.001,
            )

        # Extract candidate services from current window prompt
        m_c = re.search(r"candidate_services:\s*(\[[^\]]+\])", win_head)
        cands: list[str] = []
        if m_c:
            try:
                cands = [str(s) for s in json.loads(m_c.group(1))]
            except Exception:
                cands = []
        scores: dict[str, float] = {s: 0.0 for s in cands}

        # Accumulate evidence across ALL visible user messages (exhibits real stale-context anchoring!)
        for idx, m in enumerate(messages):
            if m.get("role") != "user":
                continue
            txt = str(m.get("content", ""))
            weight = 1.0 if idx >= last_win_idx else 0.85
            for ln in txt.splitlines():
                low = ln.lower()
                ms = re.search(r"svc=([a-z0-9-]+)", low)
                if ms and ms.group(1) in scores:
                    if SRE_REGEX.search(ln) or "status=5" in low or "oom" in low:
                        scores[ms.group(1)] += 3.0 * weight
            j_s = txt.find("{")
            j_e = txt.rfind("}")
            if j_s >= 0 and j_e > j_s:
                try:
                    obj = json.loads(txt[j_s : j_e + 1])
                except Exception:
                    obj = None
                if isinstance(obj, dict):
                    for row in obj.get("service_summaries") or []:
                        if not isinstance(row, dict):
                            continue
                        svc = to_service(str(row.get("service", "")))
                        if svc in scores:
                            if "peak_anomaly_score" in row:
                                scores[svc] += 1.5 * float(row["peak_anomaly_score"]) * weight
                            if "regex_match_count" in row:
                                scores[svc] += 0.5 * float(row["regex_match_count"]) * weight
                            prev = str(row.get("top_block_preview") or row.get("sample_match") or "")
                            if prev and (SRE_REGEX.search(prev) or "oom" in prev.lower()):
                                scores[svc] += 4.0 * weight
                    for row in obj.get("services") or []:
                        if isinstance(row, dict):
                            svc = to_service(str(row.get("service", "")))
                            if svc in scores:
                                scores[svc] += 0.35 * float(row.get("rpc_anomaly_score", 0.0)) * weight

        ranked = sorted(cands, key=lambda s: (-scores.get(s, 0.0), s))
        top_svc = ranked[0] if ranked else "unknown"
        inspect_turn = 2 if has_traces else 1
        if n_asst_this_win == inspect_turn:
            return (
                json.dumps({"tool": "inspect_logs_and_traces", "args": {"service": top_svc, "page": 1}}),
                prompt_tok,
                22,
                0.001,
            )
        return (
            json.dumps(
                {
                    "tool": "submit",
                    "args": {
                        "ranks": ranked[:5],
                        "reasoning": f"Mock daemon top evidence on {top_svc}.",
                    },
                }
            ),
            prompt_tok,
            34,
            0.001,
        )


__all__ = [
    "ARM_F0_SYSTEM_PROMPT",
    "BudgetExceededError",
    "DAEMON_SYSTEM_PROMPT_LOGS_TRACES_ONLY",
    "DEFAULT_BURNIN_BLOCKS",
    "DEFAULT_F0_MAX_STREAM_TOKENS",
    "DEFAULT_MAX_USD",
    "DEFAULT_PART_A_MAX_TOOL_CHARS",
    "DEFAULT_PART_B_MAX_STEPS_PER_WINDOW",
    "DEFAULT_PART_B_MAX_TOOL_CHARS",
    "DEFAULT_SKIM_BLOCKS_PER_SERVICE",
    "FrontierModelSpec",
    "IncidentChain",
    "MockDaemonDiagnosisGenerator",
    "MockFrontierSingleShotGenerator",
    "OPENROUTER_CHAT_URL",
    "OPENROUTER_MODELS_URL",
    "OpenRouterFrontierClient",
    "PREFERRED_FRONTIER_MODELS",
    "TaggedFrontierGenerator",
    "UncappedAntiUUIDToolkit",
    "build_arm_f0_single_shot_prompt",
    "build_calibration_chains",
    "build_part_b_blind_chains",
    "calibrate_tau_shift",
    "discover_openrouter_frontier_model",
    "format_shift_eviction_tombstone",
    "run_arm_f0_single_shot",
    "run_arm_f3_uncapped_case",
    "run_continuous_oncall_chain",
    "score_part_b_policy",
    "select_exp23_blind_subset",
]
