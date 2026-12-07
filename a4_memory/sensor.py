"""Zero-leakage online surprise sensor and out-of-sample positional priors for Stage 2A.

STRICT ANTI-LEAKAGE INVARIANT:
- `PositionalPrior` estimates bucket medians and MADs strictly from unlabeled `mean_nll`
  streams grouped ONLY by integer line-index bucket `("0", "1", "2", "3", "4", "5",
  "6..15", "16+")`. It never reads `regime`, `archetype`, `is_causal`, `is_distractor`,
  `subsystem`, `step_index`, or `text`.
- Every evaluation episode is verified out-of-sample (`eval_seed not in calibration_seeds`).
- `PriorSeededLHopitalGate` operates strictly causally over `(mean_nll, truncated)` only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import gc
import hashlib
import importlib.util
import inspect
import json
import math
from pathlib import Path
import random
import re
import sys
from typing import Any

from fog_gym.contracts import ObservationView
from fog_gym.runner.backends import format_observation_prompt

POSITIONAL_BUCKETS: tuple[str, ...] = ("0", "1", "2", "3", "4", "5", "6..15", "16+")
_TRACE_HEADER: str = "[RAW_MICRO_TRACE]\n"
_TOKEN_SPAN_RE = re.compile(r"\S+")
_KV_KEY_RE = re.compile(r"\b([A-Za-z0-9_]+)=")
_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)
_DAEMON_META_PREFIX_RE = re.compile(r"^ts=\d+\s+seq=\d+\s+step=\d+\s+id=\S+\s+")
_SUB_FIELD_RE = re.compile(r"\bsub=\S+")

# Reference Clear prefix-decay curve (used solely by MockOnlineTraceScorer to mimic
# realistic causal-LM in-context decay without accessing any hidden labels).
_MOCK_DECAY_BY_BUCKET: dict[str, float] = {
    "0": 3.53,
    "1": 2.03,
    "2": 1.73,
    "3": 1.62,
    "4": 1.48,
    "5": 1.30,
    "6..15": 1.17,
    "16+": 1.05,
}


def _load_align_token_nlls_fn():
    """Import `align_token_nlls_to_line_spans` from `scripts/colab_trace_surprise.py`."""
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_trace_surprise.py"
    mod_name = "_a4_colab_trace_surprise_ref"
    existing = sys.modules.get(mod_name)
    if existing is not None:
        return existing.align_token_nlls_to_line_spans
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    if spec is None or spec.loader is None:  # pragma: no cover
        raise ImportError(f"Unable to load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod.align_token_nlls_to_line_spans


align_token_nlls_to_line_spans = _load_align_token_nlls_fn()

_MODEL_PARAMS_B_RE = re.compile(r"(?:^|[-_/])(\d+(?:\.\d+)?)\s*[bB](?:$|[-_/.])")


def infer_model_params_billions(
    model_id: str | None,
    *,
    default: float = 4.0,
) -> float:
    """Infer parameter scale in billions (e.g., `Qwen/Qwen3-0.6B` -> `0.6`, `1.7B` -> `1.7`)."""
    if not model_id:
        return float(default)
    match = _MODEL_PARAMS_B_RE.search(str(model_id).strip())
    if match:
        val = float(match.group(1))
        if math.isfinite(val) and val > 0.0:
            return val
    return float(default)


def _median(sorted_vals: Sequence[float]) -> float:
    """Exact median of a non-empty ascending sorted sequence."""
    n = len(sorted_vals)
    if n == 0:
        raise ValueError("Cannot compute median of empty sequence")
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_vals[mid])
    return 0.5 * (float(sorted_vals[mid - 1]) + float(sorted_vals[mid]))


def bucket_for_line_index(line_index: int) -> str:
    """Map a 0-indexed trace line position into its canonical positional bucket."""
    if isinstance(line_index, bool) or not isinstance(line_index, int) or line_index < 0:
        raise ValueError(f"line_index must be a non-negative int, got {line_index!r}")
    if line_index <= 5:
        return str(line_index)
    if line_index <= 15:
        return "6..15"
    return "16+"


def extract_task_block(observation: ObservationView) -> str:
    """Extract the static observable `[TASK]` header block from an `ObservationView`."""
    return format_observation_prompt(observation).split("\n\n", 1)[0].rstrip()


def build_trace_prompt_and_spans(
    task_block: str,
    cumulative_lines: Sequence[str],
) -> tuple[str, list[tuple[int, int]]]:
    """Assemble `[TASK]\\n...\\n\\n[RAW_MICRO_TRACE]\\n<lines>` and exact per-line spans."""
    prefix = f"{task_block.rstrip()}\n\n{_TRACE_HEADER}"
    parts: list[str] = [prefix]
    cursor = len(prefix)
    spans: list[tuple[int, int]] = []
    for idx, line_text in enumerate(cumulative_lines):
        if idx > 0:
            parts.append("\n")
            cursor += 1
        start = cursor
        end = cursor + len(line_text)
        parts.append(line_text)
        cursor = end
        spans.append((start, end))
    return "".join(parts), spans


@dataclass(frozen=True)
class PositionalPrior:
    """Strictly unsupervised out-of-sample positional `(mu_pos, mad_pos)` prior."""

    mu_pos: Mapping[str, float]
    mad_pos: Mapping[str, float]
    bucket_counts: Mapping[str, int]
    calibration_seeds: tuple[int, ...]
    model: str = "unknown"
    protocol: str = "unsupervised"

    def __post_init__(self) -> None:
        mu_clean: dict[str, float] = {}
        mad_clean: dict[str, float] = {}
        cnt_clean: dict[str, int] = {}
        for bucket in POSITIONAL_BUCKETS:
            if bucket not in self.mu_pos or bucket not in self.mad_pos:
                raise ValueError(f"PositionalPrior missing required bucket {bucket!r}")
            mu_val = float(self.mu_pos[bucket])
            mad_val = float(self.mad_pos[bucket])
            if not math.isfinite(mu_val) or not math.isfinite(mad_val) or mad_val < 0.0:
                raise ValueError(
                    f"Invalid prior values for bucket {bucket!r}: mu={mu_val}, mad={mad_val}"
                )
            mu_clean[bucket] = mu_val
            mad_clean[bucket] = mad_val
            cnt_clean[bucket] = int(self.bucket_counts.get(bucket, 0))
        object.__setattr__(self, "mu_pos", mu_clean)
        object.__setattr__(self, "mad_pos", mad_clean)
        object.__setattr__(self, "bucket_counts", cnt_clean)
        object.__setattr__(
            self,
            "calibration_seeds",
            tuple(sorted({int(s) for s in self.calibration_seeds})),
        )

    @property
    def tail_mad(self) -> float:
        """Steady-state (`16+`) MAD used to initialize `PriorSeededLHopitalGate`."""
        return float(self.mad_pos["16+"])

    def assert_disjoint_from(self, eval_seeds: Collection[int]) -> None:
        """Raise `ValueError` if any evaluation seed overlaps calibration seeds."""
        overlap = sorted(set(self.calibration_seeds).intersection(int(s) for s in eval_seeds))
        if overlap:
            raise ValueError(
                f"Out-of-sample prior violation: eval seeds {overlap} overlap "
                f"calibration seeds ({len(self.calibration_seeds)} seeds)"
            )

    @classmethod
    def fit_unsupervised(
        cls,
        episode_streams: Sequence[tuple[int, Sequence[tuple[float, bool]]]],
        *,
        model: str = "unknown",
        protocol: str = "unsupervised",
        eval_seeds_for_disjoint_check: Collection[int] | None = None,
    ) -> PositionalPrior:
        """Fit `(mu_pos, mad_pos)` strictly from unlabeled `(seed, [(mean_nll, truncated), ...])`.

        Never inspects regime, archetype, causal/distractor labels, subsystem, or text.
        """
        if not episode_streams:
            raise ValueError("Cannot fit PositionalPrior on empty episode_streams")

        cal_seeds = sorted({int(seed) for seed, _ in episode_streams})
        if eval_seeds_for_disjoint_check is not None:
            overlap = sorted(set(cal_seeds).intersection(int(s) for s in eval_seeds_for_disjoint_check))
            if overlap:
                raise ValueError(
                    f"Out-of-sample prior violation: calibration seeds overlap eval seeds {overlap}"
                )

        vals_by_bucket: dict[str, list[float]] = {b: [] for b in POSITIONAL_BUCKETS}
        for _seed, line_entries in episode_streams:
            for idx, (mean_nll, truncated) in enumerate(line_entries):
                if truncated:
                    continue
                val = float(mean_nll)
                if math.isfinite(val):
                    vals_by_bucket[bucket_for_line_index(idx)].append(val)

        mu_pos: dict[str, float] = {}
        mad_pos: dict[str, float] = {}
        counts: dict[str, int] = {}

        # Compute available bucket stats first; fall back cleanly to nearest populated bucket
        # only if a tiny calibration split lacks long `16+` traces.
        raw_mu: dict[str, float | None] = {}
        raw_mad: dict[str, float | None] = {}
        for b in POSITIONAL_BUCKETS:
            vs = sorted(vals_by_bucket[b])
            counts[b] = len(vs)
            if vs:
                m = _median(vs)
                raw_mu[b] = m
                raw_mad[b] = _median(sorted(abs(v - m) for v in vs))
            else:
                raw_mu[b] = None
                raw_mad[b] = None

        if all(raw_mu[b] is None for b in POSITIONAL_BUCKETS):
            raise ValueError("No valid non-truncated line NLLs found to fit PositionalPrior")

        for i, b in enumerate(POSITIONAL_BUCKETS):
            if raw_mu[b] is not None and raw_mad[b] is not None:
                mu_pos[b] = float(raw_mu[b])
                mad_pos[b] = float(raw_mad[b])
                continue
            # Borrow from closest preceding (or following) populated bucket
            fallback = None
            for dist in range(1, len(POSITIONAL_BUCKETS)):
                if i - dist >= 0 and raw_mu[POSITIONAL_BUCKETS[i - dist]] is not None:
                    fallback = POSITIONAL_BUCKETS[i - dist]
                    break
                if i + dist < len(POSITIONAL_BUCKETS) and raw_mu[POSITIONAL_BUCKETS[i + dist]] is not None:
                    fallback = POSITIONAL_BUCKETS[i + dist]
                    break
            assert fallback is not None
            mu_pos[b] = float(raw_mu[fallback])  # type: ignore[arg-type]
            mad_pos[b] = float(raw_mad[fallback])  # type: ignore[arg-type]

        return cls(
            mu_pos=mu_pos,
            mad_pos=mad_pos,
            bucket_counts=counts,
            calibration_seeds=tuple(cal_seeds),
            model=model,
            protocol=protocol,
        )

    @classmethod
    def from_scored_jsonl(
        cls,
        jsonl_path: Path | str,
        *,
        exclude_seeds: Collection[int] = (),
        allowed_seeds: Collection[int] | None = None,
        eval_seeds_for_disjoint_check: Collection[int] | None = None,
        protocol: str = "unsupervised_jsonl",
    ) -> PositionalPrior:
        """Fit an unsupervised prior directly from a `scored_lines.jsonl` artifact."""
        streams, model = load_unlabeled_nll_streams_from_jsonl(jsonl_path)
        excluded = {int(s) for s in exclude_seeds}
        allowed = {int(s) for s in allowed_seeds} if allowed_seeds is not None else None
        filtered = [
            (seed, lines)
            for seed, lines in streams
            if seed not in excluded and (allowed is None or seed in allowed)
        ]
        return cls.fit_unsupervised(
            filtered,
            model=model,
            protocol=protocol,
            eval_seeds_for_disjoint_check=eval_seeds_for_disjoint_check,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "buckets": list(POSITIONAL_BUCKETS),
            "mu_pos": {b: float(self.mu_pos[b]) for b in POSITIONAL_BUCKETS},
            "mad_pos": {b: float(self.mad_pos[b]) for b in POSITIONAL_BUCKETS},
            "bucket_counts": {b: int(self.bucket_counts[b]) for b in POSITIONAL_BUCKETS},
            "calibration_seeds": list(self.calibration_seeds),
            "model": str(self.model),
            "protocol": str(self.protocol),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PositionalPrior:
        return cls(
            mu_pos=dict(data["mu_pos"]),
            mad_pos=dict(data["mad_pos"]),
            bucket_counts=dict(data.get("bucket_counts", {})),
            calibration_seeds=tuple(int(s) for s in data.get("calibration_seeds", ())),
            model=str(data.get("model", "unknown")),
            protocol=str(data.get("protocol", "unsupervised")),
        )

    def save_json(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_json(cls, path: Path | str) -> PositionalPrior:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(raw)


def load_unlabeled_nll_streams_from_jsonl(
    jsonl_path: Path | str,
) -> tuple[list[tuple[int, list[tuple[float, bool]]]], str]:
    """Read ONLY `(seed, [(mean_nll, truncated), ...])` from a `scored_lines.jsonl` file.

    Explicitly ignores all ground-truth label fields (`regime`, `archetype`, `is_causal`,
    `is_distractor`, `subsystem`, `step_index`, `text`).
    """
    path = Path(jsonl_path)
    streams: list[tuple[int, list[tuple[float, bool]]]] = []
    model_name = "unknown"
    with path.open("r", encoding="utf-8") as fp:
        for raw_line in fp:
            stripped = raw_line.strip()
            if not stripped:
                continue
            rec = json.loads(stripped)
            seed = int(rec["seed"])
            if model_name == "unknown" and rec.get("model"):
                model_name = str(rec["model"])
            entries: list[tuple[float, bool]] = [
                (float(ln["mean_nll"]), bool(ln.get("truncated", False)))
                for ln in rec.get("lines", ())
            ]
            streams.append((seed, entries))
    if not streams:
        raise ValueError(f"No episodes found in {path}")
    return streams, model_name


class UnsupervisedLOOPriorProvider:
    """Preloaded strict leave-one-out unsupervised prior provider backed by `scored_lines.jsonl`."""

    def __init__(self, jsonl_path: Path | str) -> None:
        self._path = Path(jsonl_path)
        self._streams, self._model = load_unlabeled_nll_streams_from_jsonl(self._path)

    @property
    def model(self) -> str:
        return self._model

    @property
    def available_seeds(self) -> tuple[int, ...]:
        return tuple(sorted({s for s, _ in self._streams}))

    def prior_for_eval_seed(self, eval_seed: int) -> PositionalPrior:
        """Fit an unsupervised prior excluding `eval_seed` and assert strict disjointness."""
        target = int(eval_seed)
        cal_streams = [(s, entries) for s, entries in self._streams if s != target]
        prior = PositionalPrior.fit_unsupervised(
            cal_streams,
            model=self._model,
            protocol="unsupervised_loo",
            eval_seeds_for_disjoint_check=(target,),
        )
        prior.assert_disjoint_from((target,))
        return prior


@dataclass(frozen=True)
class ScoredTraceLine:
    """Observable online trace line NLL and gate score (zero ground-truth labels)."""

    line_index: int
    step_index: int
    text: str
    mean_nll: float
    max_nll: float
    num_tokens: int
    truncated: bool = False
    lh_score: float = 0.0
    latched: bool = False
    token_nlls: tuple[float, ...] = ()
    spectral_features: Mapping[str, float] | None = None
    gate_score: float | None = None


@dataclass(frozen=True)
class StepScoreBatch:
    """Batch of newly scored trace lines emitted at a single environment step."""

    step_index: int
    scored_lines: tuple[ScoredTraceLine, ...]
    episode_tokens: int
    seq_truncated: bool
    truncated_lines: int
    prefill_tokens: int | None = None
    kv_cache_hit: bool = False

    @property
    def effective_prefill_tokens(self) -> int:
        """Actual forward-pass prefill tokens (incremental on KV hit, full on recompute)."""
        return int(self.prefill_tokens) if self.prefill_tokens is not None else int(self.episode_tokens)


class PriorSeededLHopitalGate:
    """Strictly causal detrended online L'Hôpital surprise gate seeded by `PositionalPrior`.

    At each line `i >= 0` (including `idx=0`):
      - `r = mean_nll - mu_pos[b(i)]`
      - `lh = max(0.0, r - ema_mu) / sqrt(max(ema_mad, mad_pos[b(i)])^2 + eps^2)`
      - `latched = (lh >= threshold)`
      - Post-score causal winsorized EMA update:
        `scale = sqrt(ema_mad^2 + eps^2)`
        `r_bg = min(r, ema_mu + 2.0 * scale)`
        `ema_mu = ema_alpha * r_bg + (1 - ema_alpha) * ema_mu`
        `ema_mad = ema_alpha * abs(r_bg - ema_mu) + (1 - ema_alpha) * ema_mad`
    """

    def __init__(
        self,
        prior: PositionalPrior,
        *,
        eps: float = 0.50,
        ema_alpha: float = 0.20,
        threshold: float = 1.65,
    ) -> None:
        if eps <= 0.0 or not math.isfinite(eps):
            raise ValueError(f"eps must be finite and > 0, got {eps}")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}")
        if threshold < 0.0 or not math.isfinite(threshold):
            raise ValueError(f"threshold must be finite and >= 0, got {threshold}")

        self._prior = prior
        self._eps = float(eps)
        self._ema_alpha = float(ema_alpha)
        self._threshold = float(threshold)
        self._line_idx = 0
        self._ema_mu = 0.0
        self._ema_mad = prior.tail_mad

    @property
    def prior(self) -> PositionalPrior:
        return self._prior

    @property
    def eps(self) -> float:
        return self._eps

    @property
    def ema_alpha(self) -> float:
        return self._ema_alpha

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def line_index(self) -> int:
        return self._line_idx

    @property
    def ema_mu(self) -> float:
        return self._ema_mu

    @property
    def ema_mad(self) -> float:
        return self._ema_mad

    def reset(self, prior: PositionalPrior | None = None) -> None:
        """Reset episode-local causal state (optionally switching out-of-sample prior)."""
        if prior is not None:
            self._prior = prior
        self._line_idx = 0
        self._ema_mu = 0.0
        self._ema_mad = self._prior.tail_mad

    def score_line(self, mean_nll: float, *, truncated: bool = False) -> tuple[float, bool]:
        """Score a single trace line strictly causally and advance internal state."""
        idx = self._line_idx
        self._line_idx += 1
        if truncated or not math.isfinite(float(mean_nll)):
            return 0.0, False

        bucket = bucket_for_line_index(idx)
        mu_b = float(self._prior.mu_pos[bucket])
        mad_b = float(self._prior.mad_pos[bucket])

        r = float(mean_nll) - mu_b
        eff_mad = max(self._ema_mad, mad_b)
        denom = math.sqrt(eff_mad * eff_mad + self._eps * self._eps)
        lh = max(0.0, r - self._ema_mu) / denom
        latched = lh >= self._threshold

        # Strictly causal post-score winsorized EMA update
        scale = math.sqrt(self._ema_mad * self._ema_mad + self._eps * self._eps)
        r_bg = min(r, self._ema_mu + 2.0 * scale)
        err = abs(r_bg - self._ema_mu)
        self._ema_mu = self._ema_alpha * r_bg + (1.0 - self._ema_alpha) * self._ema_mu
        self._ema_mad = self._ema_alpha * err + (1.0 - self._ema_alpha) * self._ema_mad
        return lh, latched

    def score_step_lines(self, scored_lines: Sequence[ScoredTraceLine]) -> list[ScoredTraceLine]:
        """Attach `lh_score` and `latched` to newly scored lines in chronological order."""
        enriched: list[ScoredTraceLine] = []
        for sl in scored_lines:
            lh, latched = self.score_line(sl.mean_nll, truncated=sl.truncated)
            enriched.append(
                ScoredTraceLine(
                    line_index=sl.line_index,
                    step_index=sl.step_index,
                    text=sl.text,
                    mean_nll=sl.mean_nll,
                    max_nll=sl.max_nll,
                    num_tokens=sl.num_tokens,
                    truncated=sl.truncated,
                    lh_score=lh,
                    latched=latched,
                    token_nlls=sl.token_nlls,
                    spectral_features=sl.spectral_features,
                    gate_score=lh,
                )
            )
        return enriched


class OnlineTraceScorer(ABC):
    """Abstract online trace line NLL scorer operating strictly on observable text."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier for the underlying scorer/model."""

    @property
    @abstractmethod
    def max_seq_len(self) -> int:
        """Maximum sequence token budget before truncation."""

    def reset_episode(self) -> None:
        """Release any episode-local sensory KV cache prior to starting a new episode."""

    @abstractmethod
    def score_new_lines(
        self,
        *,
        task_block: str,
        cumulative_lines: Sequence[str],
        start_line_index: int,
        step_index: int,
    ) -> StepScoreBatch:
        """Score `cumulative_lines[start_line_index:]` conditioned on `task_block` + prior lines."""


class HFOnlineTraceScorer(OnlineTraceScorer):
    """HuggingFace online trace scorer with BPE-safe incremental KV caching and PEFT protection.

    Features:
    - Shares an already-loaded `(model, tokenizer)` pair with the policy generator so a
      single `Qwen/Qwen3-4B` load serves both sensory scoring and action generation.
    - When `use_incremental_kv=True`, caches `(cached_input_ids, past_key_values, last_logit)`
      across steps of an episode so step `t` only runs forward pass on `new_ids` (`O(N)`
      instead of `O(T * N)`), automatically falling back to full recompute on any rare BPE
      boundary merge or when `len(full_ids) >= max_seq_len`.
    - When the shared model is a PEFT model (`hasattr(model, "disable_adapter")`), executes
      sensory forward passes inside `with model.disable_adapter():` so LoRA policy updates
      never shift the frozen base model's sensory NLL distribution.
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen3-4B",
        *,
        model: Any | None = None,
        tokenizer: Any | None = None,
        max_seq_len: int = 8192,
        nll_chunk_size: int = 512,
        use_incremental_kv: bool = True,
        _torch_module: Any | None = None,
    ) -> None:
        if _torch_module is not None and model is not None and tokenizer is not None:
            torch = _torch_module
        else:
            try:
                import torch
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:  # pragma: no cover
                raise RuntimeError(
                    "HFOnlineTraceScorer requires `torch` and `transformers`. "
                    "Use `MockOnlineTraceScorer` on local CPU."
                ) from exc

            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(str(model_id), use_fast=True)
            if model is None:
                dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
                model = AutoModelForCausalLM.from_pretrained(
                    str(model_id),
                    torch_dtype=dtype,
                    device_map="auto" if torch.cuda.is_available() else None,
                )

        self._torch = torch
        self._model_id = str(model_id)
        self._max_seq_len = int(max_seq_len)
        self._nll_chunk_size = max(1, int(nll_chunk_size))
        self._use_incremental_kv = bool(use_incremental_kv)
        self._tokenizer = tokenizer
        self._model = model
        self._model.eval()
        self._cache_kwarg_name: str = self._resolve_cache_kwarg_name(self._model)
        self._supports_cache_position: bool = self._resolve_supports_cache_position(self._model)

        # Episode-local incremental KV cache state
        self._cached_input_ids: list[int] = []
        self._cached_past_key_values: Any | None = None
        self._cached_last_logit: Any | None = None
        self._cached_token_nlls: list[float] = []

        self.truncated_steps: int = 0
        self.truncated_lines: int = 0
        self.max_tokens_seen: int = 0
        self.kv_cache_hits: int = 0
        self.kv_cache_crop_hits: int = 0
        self.kv_cache_fallbacks: int = 0
        self._last_kv_debug: dict[str, Any] = {}

    @staticmethod
    def _inspect_forward_params(model: Any) -> set[str]:
        target = model
        get_base = getattr(target, "get_base_model", None)
        if callable(get_base):
            try:
                target = get_base()
            except Exception:
                pass
        fn = getattr(target, "forward", None)
        if not callable(fn):
            fn = getattr(target, "__call__", None)
        if callable(fn):
            try:
                return set(inspect.signature(fn).parameters.keys())
            except (TypeError, ValueError):
                pass
        return set()

    @classmethod
    def _resolve_cache_kwarg_name(cls, model: Any) -> str:
        """Detect whether `model` expects `cache` (`transformers >= 5.x`) or `past_key_values`."""
        params = cls._inspect_forward_params(model)
        if "cache" in params:
            return "cache"
        if "past_key_values" in params:
            return "past_key_values"
        return "past_key_values"

    @classmethod
    def _resolve_supports_cache_position(cls, model: Any) -> bool:
        """Detect whether `model.forward` accepts explicit `cache_position`."""
        return "cache_position" in cls._inspect_forward_params(model)

    @staticmethod
    def _extract_cache_from_outputs(outputs: Any) -> Any | None:
        """Extract KV cache cleanly from `transformers` 5.x (`cache`) or 4.x (`past_key_values`)."""
        cache = getattr(outputs, "cache", None)
        if cache is None:
            cache = getattr(outputs, "past_key_values", None)
        return cache

    @staticmethod
    def _get_cache_seq_length(pkv: Any) -> int | None:
        """Return cached sequence length for `DynamicCache` (4.x/5.x) or legacy layer tuples."""
        if pkv is None:
            return None
        seq_fn = getattr(pkv, "get_seq_length", None)
        if callable(seq_fn):
            try:
                return int(seq_fn())
            except Exception:
                pass
        layers = getattr(pkv, "layers", None)
        if isinstance(layers, (list, tuple)) and layers:
            layer0_fn = getattr(layers[0], "get_seq_length", None)
            if callable(layer0_fn):
                try:
                    return int(layer0_fn())
                except Exception:
                    pass
            layer0_keys = getattr(layers[0], "keys", None)
            if layer0_keys is not None and hasattr(layer0_keys, "shape") and len(layer0_keys.shape) >= 2:
                return int(layer0_keys.shape[-2])
        if (
            isinstance(pkv, (tuple, list))
            and len(pkv) > 0
            and isinstance(pkv[0], (tuple, list))
            and len(pkv[0]) >= 1
            and hasattr(pkv[0][0], "shape")
            and len(pkv[0][0].shape) >= 2
        ):
            return int(pkv[0][0].shape[-2])
        return None

    @classmethod
    def _crop_kv_cache_with_reason(
        cls,
        pkv: Any,
        crop_len: int,
        *,
        cached_len: int | None = None,
    ) -> tuple[Any | None, bool, str | None]:
        """Crop `DynamicCache` (4.x positive `max_length` & 5.x negative `tokens_to_remove`) or tuples."""
        if pkv is None or crop_len < 1:
            return None, False, "invalid_pkv_or_crop_len"
        cur_len = cls._get_cache_seq_length(pkv)
        if cur_len is None:
            cur_len = cached_len
        if cur_len is not None:
            if int(crop_len) == int(cur_len):
                return pkv, True, None
            if int(crop_len) > int(cur_len):
                return None, False, f"crop_len({crop_len})>cur_len({cur_len})"

        crop_fn = getattr(pkv, "crop", None)
        if callable(crop_fn):
            param_names: tuple[str, ...] = ()
            try:
                param_names = tuple(inspect.signature(crop_fn).parameters.keys())
            except (TypeError, ValueError):
                param_names = ()

            # `transformers >= 5.x` defines `crop(tokens_to_remove)` taking a negative integer
            # `-(cur_len - crop_len)` and raises `ValueError` on positive values.
            # `transformers 4.x` defines `crop(max_length)` accepting positive target length
            # (and also negative offsets).
            use_negative_first = cur_len is not None and (
                "tokens_to_remove" in param_names or "max_length" not in param_names
            )
            candidates: list[int] = []
            if use_negative_first:
                assert cur_len is not None
                candidates.append(-(int(cur_len) - int(crop_len)))
                candidates.append(int(crop_len))
            else:
                candidates.append(int(crop_len))
                if cur_len is not None:
                    candidates.append(-(int(cur_len) - int(crop_len)))

            last_err: str | None = None
            for arg in candidates:
                try:
                    crop_fn(arg)
                    new_len = cls._get_cache_seq_length(pkv)
                    if new_len is None or new_len == int(crop_len):
                        return pkv, True, None
                    last_err = f"post_crop_len({new_len})!=target({crop_len})_arg({arg})"
                    if cur_len is not None and new_len != cur_len:
                        return None, False, last_err
                except Exception as exc:
                    last_err = f"{type(exc).__name__}:{exc}"
            return None, False, last_err or "crop_failed"

        if (
            isinstance(pkv, (tuple, list))
            and len(pkv) > 0
            and isinstance(pkv[0], (tuple, list))
            and len(pkv[0]) >= 2
        ):
            try:
                cropped_layers = []
                for layer in pkv:
                    k, v = layer[0], layer[1]
                    rest = tuple(layer[2:]) if len(layer) > 2 else ()
                    k_cropped = k[..., :crop_len, :]
                    v_cropped = v[..., :crop_len, :]
                    cropped_layers.append((k_cropped, v_cropped, *rest))
                return tuple(cropped_layers), True, None
            except Exception as exc:
                return None, False, f"tuple_crop_{type(exc).__name__}:{exc}"

        return None, False, f"unsupported_cache_type:{type(pkv).__name__}"

    @classmethod
    def _crop_kv_cache(
        cls,
        pkv: Any,
        crop_len: int,
        *,
        cached_len: int | None = None,
    ) -> tuple[Any | None, bool]:
        """Crop `DynamicCache` or legacy `(k, v)` layer tuples cleanly to `crop_len` tokens."""
        cropped, ok, _ = cls._crop_kv_cache_with_reason(pkv, crop_len, cached_len=cached_len)
        return cropped, ok

    def _forward_with_cache(
        self,
        *,
        input_ids: Any,
        attention_mask: Any | None,
        pkv: Any | None,
        use_cache: bool,
        past_len: int | None = None,
    ) -> Any:
        """Invoke `self._model(...)` cleanly across `transformers` 4.x (`past_key_values`) & 5.x (`cache`)."""
        kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "use_cache": use_cache,
        }
        if attention_mask is not None:
            kwargs["attention_mask"] = attention_mask
        if pkv is not None:
            kwargs[self._cache_kwarg_name] = pkv
            if self._supports_cache_position and past_len is not None:
                n_new = int(input_ids.shape[1])
                kwargs["cache_position"] = self._torch.arange(
                    int(past_len),
                    int(past_len) + n_new,
                    dtype=self._torch.long,
                    device=input_ids.device,
                )
        try:
            return self._model(**kwargs)
        except TypeError:
            if pkv is None:
                raise
            # First try swapping cache kwarg name (`cache` <-> `past_key_values`)
            alt = "past_key_values" if self._cache_kwarg_name == "cache" else "cache"
            kwargs.pop(self._cache_kwarg_name, None)
            kwargs[alt] = pkv
            try:
                out = self._model(**kwargs)
                self._cache_kwarg_name = alt
                return out
            except TypeError:
                if "cache_position" not in kwargs:
                    raise
                kwargs.pop("cache_position", None)
                self._supports_cache_position = False
                return self._model(**kwargs)

    @property
    def model_name(self) -> str:
        return self._model_id

    @property
    def max_seq_len(self) -> int:
        return self._max_seq_len

    @property
    def use_incremental_kv(self) -> bool:
        return self._use_incremental_kv

    @property
    def model(self) -> Any:
        return self._model

    @property
    def tokenizer(self) -> Any:
        return self._tokenizer

    def _adapter_disabled_ctx(self) -> Any:
        disable_fn = getattr(self._model, "disable_adapter", None)
        if callable(disable_fn):
            return disable_fn()
        return contextlib.nullcontext()

    def _clear_kv_cache(self, *, empty_cuda_cache: bool = False) -> None:
        self._cached_input_ids = []
        self._cached_past_key_values = None
        self._cached_last_logit = None
        self._cached_token_nlls = []
        if empty_cuda_cache:
            gc.collect()
            if self._torch.cuda.is_available():
                self._torch.cuda.empty_cache()

    def reset_episode(self) -> None:
        """Clear episode-local KV cache and free GPU memory between episodes."""
        self._clear_kv_cache(empty_cuda_cache=True)

    @staticmethod
    def _detach_clone(tensor: Any) -> Any:
        """Detach and clone a 1-token logit slice so the full `(1, S, V)` logits buffer is freed."""
        detached = tensor.detach()
        clone_fn = getattr(detached, "clone", None)
        return clone_fn() if callable(clone_fn) else detached

    def _chunked_cross_entropy(self, logits_2d: Any, targets_1d: Any) -> list[float]:
        torch = self._torch
        n_pred = int(targets_1d.shape[0])
        if n_pred <= 0:
            return []
        out: list[float] = []
        for start in range(0, n_pred, self._nll_chunk_size):
            end = min(start + self._nll_chunk_size, n_pred)
            chunk_nll = torch.nn.functional.cross_entropy(
                logits_2d[start:end].float(),
                targets_1d[start:end],
                reduction="none",
            )
            out.extend(chunk_nll.detach().cpu().tolist())
            del chunk_nll
        return out

    def score_new_lines(
        self,
        *,
        task_block: str,
        cumulative_lines: Sequence[str],
        start_line_index: int,
        step_index: int,
    ) -> StepScoreBatch:
        if start_line_index >= len(cumulative_lines):
            return StepScoreBatch(
                step_index=step_index,
                scored_lines=(),
                episode_tokens=len(self._cached_input_ids),
                seq_truncated=False,
                truncated_lines=0,
                prefill_tokens=0,
                kv_cache_hit=False,
            )

        torch = self._torch
        full_text, all_spans = build_trace_prompt_and_spans(task_block, cumulative_lines)
        enc = self._tokenizer(
            full_text,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_seq_len,
            add_special_tokens=True,
        )
        offsets_raw = enc.pop("offset_mapping")[0].tolist()
        offset_mapping = [(int(s), int(e)) for s, e in offsets_raw]
        max_covered_char = max((e for _, e in offset_mapping if e > 0), default=0)
        seq_truncated = max_covered_char < len(full_text.rstrip())

        full_ids_tensor = enc["input_ids"]
        full_ids = [int(t) for t in full_ids_tensor[0].tolist()]
        ep_tokens = len(full_ids)
        self.max_tokens_seen = max(self.max_tokens_seen, ep_tokens)

        device = next(self._model.parameters()).device
        cached_len = len(self._cached_input_ids)
        pkv_seq_len = self._get_cache_seq_length(self._cached_past_key_values)
        pkv_len_ok = (pkv_seq_len is None) or (pkv_seq_len == cached_len)

        # Compute exact longest common prefix (handles BPE trailing-`\n` merges cleanly)
        max_cmp = min(cached_len, ep_tokens)
        lcp = 0
        while lcp < max_cmp and self._cached_input_ids[lcp] == full_ids[lcp]:
            lcp += 1

        kv_base_eligible = (
            self._use_incremental_kv
            and cached_len >= 2
            and lcp >= 2
            and self._cached_past_key_values is not None
            and pkv_len_ok
            and (not seq_truncated)
            and (ep_tokens < self._max_seq_len)
        )

        can_exact_kv = (
            kv_base_eligible
            and lcp == cached_len
            and ep_tokens >= cached_len
            and self._cached_last_logit is not None
        )
        can_cropped_kv = False
        cropped_pkv: Any | None = None
        crop_len = 0
        crop_error: str | None = None
        if kv_base_eligible and (not can_exact_kv) and lcp < cached_len:
            # Crop 1 token before the divergence boundary so `full_ids[lcp - 1]` is re-fed
            # and its output logit predicts `full_ids[lcp]` with zero boundary mismatch.
            crop_len = lcp - 1
            cropped_pkv, can_cropped_kv, crop_error = self._crop_kv_cache_with_reason(
                self._cached_past_key_values,
                crop_len,
                cached_len=cached_len,
            )

        self._last_kv_debug = {
            "step_index": int(step_index),
            "cached_len": int(cached_len),
            "ep_tokens": int(ep_tokens),
            "lcp": int(lcp),
            "pkv_type": type(self._cached_past_key_values).__name__ if self._cached_past_key_values is not None else None,
            "pkv_seq_len": pkv_seq_len,
            "pkv_len_ok": bool(pkv_len_ok),
            "kv_base_eligible": bool(kv_base_eligible),
            "can_exact_kv": bool(can_exact_kv),
            "crop_len": int(crop_len),
            "can_cropped_kv": bool(can_cropped_kv),
            "crop_error": crop_error,
        }

        kv_hit = False
        prefill_tokens = ep_tokens
        token_nlls: list[float]

        if can_exact_kv:
            kv_hit = True
            new_ids = full_ids[cached_len:]
            prefill_tokens = len(new_ids)
            self.kv_cache_hits += 1

            if prefill_tokens == 0:
                token_nlls = list(self._cached_token_nlls)
            else:
                assert ep_tokens == cached_len + prefill_tokens
                new_input_ids = torch.tensor([new_ids], dtype=torch.long, device=device)
                # Full attention mask length = cached_len + len(new_ids) for DynamicCache parity
                full_attn_mask = torch.ones((1, ep_tokens), dtype=torch.long, device=device)
                with torch.inference_mode(), self._adapter_disabled_ctx():
                    outputs = self._forward_with_cache(
                        input_ids=new_input_ids,
                        attention_mask=full_attn_mask,
                        pkv=self._cached_past_key_values,
                        use_cache=True,
                        past_len=cached_len,
                    )
                    if prefill_tokens > 1:
                        logits_for_new = torch.cat(
                            [self._cached_last_logit, outputs.logits[0, :-1, :]],
                            dim=0,
                        )
                    else:
                        logits_for_new = self._cached_last_logit
                    new_nlls = self._chunked_cross_entropy(logits_for_new, new_input_ids[0])
                    new_last_logit = self._detach_clone(outputs.logits[0, -1:, :])
                    new_pkv = self._extract_cache_from_outputs(outputs)
                del outputs, logits_for_new, new_input_ids, full_attn_mask

                self._cached_input_ids = full_ids
                self._cached_past_key_values = new_pkv
                self._cached_last_logit = new_last_logit
                self._cached_token_nlls = self._cached_token_nlls + new_nlls
                token_nlls = list(self._cached_token_nlls)
        elif can_cropped_kv and cropped_pkv is not None:
            kv_hit = True
            new_ids = full_ids[crop_len:]
            prefill_tokens = len(new_ids)
            self.kv_cache_hits += 1
            self.kv_cache_crop_hits += 1

            assert ep_tokens == crop_len + prefill_tokens
            new_input_ids = torch.tensor([new_ids], dtype=torch.long, device=device)
            full_attn_mask = torch.ones((1, ep_tokens), dtype=torch.long, device=device)
            with torch.inference_mode(), self._adapter_disabled_ctx():
                outputs = self._forward_with_cache(
                    input_ids=new_input_ids,
                    attention_mask=full_attn_mask,
                    pkv=cropped_pkv,
                    use_cache=True,
                    past_len=crop_len,
                )
                if prefill_tokens > 1:
                    logits_for_new = outputs.logits[0, :-1, :]
                    targets_for_new = new_input_ids[0, 1:]
                    new_nlls = self._chunked_cross_entropy(logits_for_new, targets_for_new)
                else:
                    new_nlls = []
                new_last_logit = self._detach_clone(outputs.logits[0, -1:, :])
                new_pkv = self._extract_cache_from_outputs(outputs)
            del outputs, new_input_ids, full_attn_mask

            kept_nlls = self._cached_token_nlls[: lcp - 1]
            self._cached_input_ids = full_ids
            self._cached_past_key_values = new_pkv
            self._cached_last_logit = new_last_logit
            self._cached_token_nlls = kept_nlls + new_nlls
            token_nlls = list(self._cached_token_nlls)
        else:
            if self._use_incremental_kv and cached_len > 0:
                self.kv_cache_fallbacks += 1
                self._clear_kv_cache(empty_cuda_cache=True)

            input_ids = full_ids_tensor.to(device)
            attention_mask = enc.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)

            should_store_kv = (
                self._use_incremental_kv
                and (not seq_truncated)
                and (ep_tokens < self._max_seq_len)
                and (ep_tokens >= 1)
            )
            if ep_tokens < 2:
                token_nlls = []
                if not should_store_kv:
                    self._clear_kv_cache(empty_cuda_cache=False)
            else:
                with torch.inference_mode(), self._adapter_disabled_ctx():
                    outputs = self._forward_with_cache(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        pkv=None,
                        use_cache=should_store_kv,
                    )
                    logits_shifted = outputs.logits[0, :-1, :]
                    targets = input_ids[0, 1:]
                    token_nlls = self._chunked_cross_entropy(logits_shifted, targets)
                    if should_store_kv:
                        self._cached_input_ids = full_ids
                        self._cached_past_key_values = self._extract_cache_from_outputs(outputs)
                        self._cached_last_logit = self._detach_clone(outputs.logits[0, -1:, :])
                        self._cached_token_nlls = list(token_nlls)
                    else:
                        self._clear_kv_cache(empty_cuda_cache=False)
                del outputs, logits_shifted, targets

            del input_ids, attention_mask
            if not should_store_kv:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        del enc

        target_spans = all_spans[start_line_index:]
        aligned = align_token_nlls_to_line_spans(
            token_nlls,
            offset_mapping,
            target_spans,
            seq_truncated=seq_truncated,
        )

        scored: list[ScoredTraceLine] = []
        trunc_count = 0
        for rel_i, (mean_nll, max_nll, n_tok, trunc, tok_vals) in enumerate(aligned):
            abs_idx = start_line_index + rel_i
            if trunc:
                trunc_count += 1
            scored.append(
                ScoredTraceLine(
                    line_index=abs_idx,
                    step_index=step_index,
                    text=cumulative_lines[abs_idx],
                    mean_nll=float(mean_nll),
                    max_nll=float(max_nll),
                    num_tokens=int(n_tok),
                    truncated=bool(trunc),
                    token_nlls=tuple(round(float(v), 4) for v in tok_vals),
                )
            )

        if seq_truncated or trunc_count > 0:
            self.truncated_steps += 1
            self.truncated_lines += trunc_count

        return StepScoreBatch(
            step_index=step_index,
            scored_lines=tuple(scored),
            episode_tokens=ep_tokens,
            seq_truncated=seq_truncated,
            truncated_lines=trunc_count,
            prefill_tokens=prefill_tokens,
            kv_cache_hit=kv_hit,
        )


def _strip_meta_prefix_for_fingerprint(line: str) -> str:
    """Remove volatile `ts/seq/step/id` header from an observable daemon line."""
    return _DAEMON_META_PREFIX_RE.sub("", line.strip())


def _observable_payload_signature(line: str) -> tuple[frozenset[str], str]:
    """Compute purely text-based field-key schema and normalized non-UUID payload string."""
    body = _strip_meta_prefix_for_fingerprint(line)
    body_no_sub = _SUB_FIELD_RE.sub("", body).strip()
    keys = frozenset(k for k in _KV_KEY_RE.findall(body) if k not in {"ts", "seq", "step", "id", "sub", "logical_ts"})
    normalized = _UUID_RE.sub("<UUID>", body_no_sub)
    return keys, normalized


def _synthesize_line_waveform(
    n_tok: int,
    *,
    mean_target: float,
    max_target: float,
    is_shock_shape: bool,
    rng: random.Random,
) -> list[float]:
    """Synthesize a deterministic token-NLL waveform preserving exact `mean_target`.

    Models two strictly text-derived regimes without accessing any hidden labels:
    - `is_shock_shape=True` (novel non-UUID structured line): low boilerplate prefix
      tokens punctuated by a concentrated semantic shock cluster (high `std_nll`, lower
      `spec_entropy`).
    - `is_shock_shape=False` (UUID/routine telemetry): flatter broadband random-hex
      token distribution (lower `std_nll`, higher `spec_entropy`).
    """
    if n_tok <= 0:
        return []
    if n_tok == 1:
        return [round(max(0.01, mean_target), 4)]

    raw: list[float] = []
    if is_shock_shape:
        shock_count = max(1, min(n_tok - 1, max(1, round(n_tok * 0.14))))
        shock_start = max(1, n_tok - shock_count - 1)
        for pos in range(n_tok):
            if shock_start <= pos < shock_start + shock_count:
                raw.append(rng.uniform(0.75 * max_target, max_target))
            else:
                raw.append(rng.uniform(0.05, 0.45))
    else:
        for _ in range(n_tok):
            raw.append(max(0.05, mean_target + rng.uniform(-1.1, 1.1)))

    # Rescale non-negative waveform so its mean matches `mean_target` closely
    cur_mean = sum(raw) / n_tok
    if cur_mean > 1e-6:
        scale = mean_target / cur_mean
        vals = [max(0.01, x * scale) for x in raw]
    else:
        vals = [max(0.01, mean_target) for _ in range(n_tok)]
    return [round(v, 4) for v in vals]


class MockOnlineTraceScorer(OnlineTraceScorer):
    """Deterministic, zero-leakage CPU trace NLL simulator for tests and mock benchmarks.

    Operates strictly on observable `task_block` and `cumulative_lines` text:
    - Simulates realistic causal-LM prefix decay across positional buckets `0..16+`.
    - Computes strictly text-based structural novelty and induction-head repeat collapse.
    - Supports BPE-safe incremental KV prefill accounting (`use_incremental_kv=True`) and
      emits realistic per-token NLL waveforms for `SpectralLineGate` CPU verification.
    - Never accesses hidden labels, regimes, archetypes, or hardcoded fog keyword lists.
    """

    def __init__(
        self,
        *,
        max_seq_len: int = 8192,
        use_incremental_kv: bool = True,
        model_name: str = "mock-online-cpu",
    ) -> None:
        self._max_seq_len = int(max_seq_len)
        self._use_incremental_kv = bool(use_incremental_kv)
        self._model_name = str(model_name)
        self._cached_tokens: list[str] = []
        self.truncated_steps: int = 0
        self.truncated_lines: int = 0
        self.max_tokens_seen: int = 0
        self.kv_cache_hits: int = 0
        self.kv_cache_fallbacks: int = 0

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def max_seq_len(self) -> int:
        return self._max_seq_len

    @property
    def use_incremental_kv(self) -> bool:
        return self._use_incremental_kv

    def reset_episode(self) -> None:
        self._cached_tokens = []

    def score_new_lines(
        self,
        *,
        task_block: str,
        cumulative_lines: Sequence[str],
        start_line_index: int,
        step_index: int,
    ) -> StepScoreBatch:
        if start_line_index >= len(cumulative_lines):
            return StepScoreBatch(
                step_index=step_index,
                scored_lines=(),
                episode_tokens=len(self._cached_tokens),
                seq_truncated=False,
                truncated_lines=0,
                prefill_tokens=0,
                kv_cache_hit=False,
            )

        full_text, all_spans = build_trace_prompt_and_spans(task_block, cumulative_lines)
        full_matches = list(_TOKEN_SPAN_RE.finditer(full_text))
        seq_truncated = len(full_matches) > self._max_seq_len
        kept_matches = full_matches[: self._max_seq_len]
        offset_mapping = [(m.start(), m.end()) for m in kept_matches]
        tok_strings = [m.group(0) for m in kept_matches]
        ep_tokens = len(offset_mapping)
        self.max_tokens_seen = max(self.max_tokens_seen, ep_tokens)

        cached_len = len(self._cached_tokens)
        can_use_kv = (
            self._use_incremental_kv
            and cached_len > 0
            and (not seq_truncated)
            and (ep_tokens < self._max_seq_len)
            and (ep_tokens >= cached_len)
            and (tok_strings[:cached_len] == self._cached_tokens)
        )
        if can_use_kv:
            kv_hit = True
            prefill_tokens = ep_tokens - cached_len
            self.kv_cache_hits += 1
            self._cached_tokens = tok_strings
        else:
            kv_hit = False
            if self._use_incremental_kv and cached_len > 0:
                self.kv_cache_fallbacks += 1
            prefill_tokens = ep_tokens
            if self._use_incremental_kv and (not seq_truncated) and (ep_tokens < self._max_seq_len):
                self._cached_tokens = tok_strings
            else:
                self._cached_tokens = []

        # Compute deterministic per-line target mean NLL strictly from observable text history
        seen_payloads: set[str] = set()
        seen_key_schemas: set[frozenset[str]] = set()
        line_targets: list[tuple[float, float, bool, random.Random]] = []

        for idx, line in enumerate(cumulative_lines):
            keys, norm_payload = _observable_payload_signature(line)
            uuid_count = len(_UUID_RE.findall(line))
            bucket = bucket_for_line_index(idx)
            base_mu = _MOCK_DECAY_BY_BUCKET[bucket]
            rng = random.Random(
                hashlib.sha256(f"mock-online-nll:{idx}:{line}".encode("utf-8")).digest()
            )

            # Purely observable text properties:
            if uuid_count == 0 and norm_payload in seen_payloads:
                mean_target = rng.uniform(0.18, 0.45)
                max_target = rng.uniform(4.5, 9.5)
                is_shock_shape = False
            elif uuid_count == 0 and keys not in seen_key_schemas:
                mean_target = base_mu + rng.uniform(1.35, 1.95)
                max_target = rng.uniform(13.0, 18.0)
                is_shock_shape = True
            else:
                uuid_bump = 0.28 if uuid_count >= 3 else 0.0
                mean_target = max(0.35, base_mu + uuid_bump + rng.uniform(-0.18, 0.18))
                max_target = rng.uniform(8.5, 15.5)
                is_shock_shape = False

            line_targets.append((mean_target, max_target, is_shock_shape, rng))
            seen_payloads.add(norm_payload)
            seen_key_schemas.add(keys)

        # Count tokens per line so waveform synthesis matches exact span token counts
        n_lines = len(cumulative_lines)
        tok_line_assignment: list[int | None] = []
        line_tok_counts: dict[int, int] = {}
        line_ptr = 0
        for tok_idx in range(1, len(offset_mapping)):
            t_start, t_end = offset_mapping[tok_idx]
            while line_ptr < n_lines and all_spans[line_ptr][1] <= t_start:
                line_ptr += 1
            if line_ptr < n_lines and all_spans[line_ptr][0] < t_end:
                tok_line_assignment.append(line_ptr)
                line_tok_counts[line_ptr] = line_tok_counts.get(line_ptr, 0) + 1
            else:
                tok_line_assignment.append(None)

        line_waveforms: dict[int, list[float]] = {}
        for l_idx, cnt in line_tok_counts.items():
            mean_t, max_t, is_shock, rng = line_targets[l_idx]
            line_waveforms[l_idx] = _synthesize_line_waveform(
                cnt,
                mean_target=mean_t,
                max_target=max_t,
                is_shock_shape=is_shock,
                rng=rng,
            )

        tok_cursor: dict[int, int] = {}
        token_nlls: list[float] = []
        for assigned in tok_line_assignment:
            if assigned is None:
                token_nlls.append(0.85)
            else:
                pos = tok_cursor.get(assigned, 0)
                tok_cursor[assigned] = pos + 1
                token_nlls.append(line_waveforms[assigned][pos])

        aligned = align_token_nlls_to_line_spans(
            token_nlls,
            offset_mapping,
            all_spans[start_line_index:],
            seq_truncated=seq_truncated,
        )

        scored: list[ScoredTraceLine] = []
        trunc_count = 0
        for rel_i, (mean_nll, max_nll_wave, n_tok, trunc, tok_vals) in enumerate(aligned):
            abs_idx = start_line_index + rel_i
            if trunc:
                trunc_count += 1
                max_nll_out = 0.0
            else:
                max_nll_out = max(float(max_nll_wave), round(line_targets[abs_idx][1], 4))
            scored.append(
                ScoredTraceLine(
                    line_index=abs_idx,
                    step_index=step_index,
                    text=cumulative_lines[abs_idx],
                    mean_nll=float(mean_nll),
                    max_nll=float(max_nll_out),
                    num_tokens=int(n_tok),
                    truncated=bool(trunc),
                    token_nlls=tuple(round(float(v), 4) for v in tok_vals),
                )
            )

        if seq_truncated or trunc_count > 0:
            self.truncated_steps += 1
            self.truncated_lines += trunc_count

        return StepScoreBatch(
            step_index=step_index,
            scored_lines=tuple(scored),
            episode_tokens=ep_tokens,
            seq_truncated=seq_truncated,
            truncated_lines=trunc_count,
            prefill_tokens=prefill_tokens,
            kv_cache_hit=kv_hit,
        )


__all__ = [
    "HFOnlineTraceScorer",
    "MockOnlineTraceScorer",
    "OnlineTraceScorer",
    "POSITIONAL_BUCKETS",
    "PositionalPrior",
    "PriorSeededLHopitalGate",
    "ScoredTraceLine",
    "StepScoreBatch",
    "UnsupervisedLOOPriorProvider",
    "align_token_nlls_to_line_spans",
    "bucket_for_line_index",
    "build_trace_prompt_and_spans",
    "extract_task_block",
    "infer_model_params_billions",
    "load_unlabeled_nll_streams_from_jsonl",
]
