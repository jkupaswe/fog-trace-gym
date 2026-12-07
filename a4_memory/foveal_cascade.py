"""Peripheral-to-Foveal Cascade (`0.6B` Peripheral Ear -> Anchor-Cached `4B` Foveal Verifier).

Implements Greenfield Experiment 2.1b:
  1. **Peripheral Stage (`Qwen/Qwen3-0.6B`, strictly frozen):**
     Streams 100% of incoming trace lines with BPE-safe incremental KV caching and extracts
     the 14-dim length-invariant two-scale spectral feature vector (`VALVE_FEATURE_NAMES`).
     A compact peripheral zoom MLP (`14 -> 16 -> 8 -> 3`, `403` params) emits a high-recall
     candidate mask (`zoom in {0, 1}`), discarding ~95%–98% routine equilibrium + 3-UUID static
     at `0` `4B` tokens.
  2. **Anchor-Cached Foveal Stage (`Qwen/Qwen3-4B` via `with policy_model.disable_adapter():`):**
     Requires `0.0 MB` extra model weights (shares the loaded `4B` policy backbone with LoRA
     disabled under `torch.inference_mode()`, `R4`). Lazily prefills `[TASK]` + up to
     `K_anchor = 6` non-candidate routine baseline lines ONCE per episode into a `DynamicCache`,
     then scores each peripheral candidate span `(prev_line, cand_line)` in a single forward call
     by cropping the cache cleanly back to the verified anchor prefix (`DynamicCache.crop(...)`
     with full `transformers` 4.x and 5.x support). Extracts 5 strictly length-invariant (`R3`)
     foveal + cross-scale features:
       `("lh_4b", "spec_entropy_4b", "hf_power_ratio_4b", "delta_mean_nll", "delta_lh")`.
  3. **Foveal Write Stage (`19 -> 28 -> 14 -> 3`, `1,011` params; `1,414` total cascade params):**
     Combines the 14-dim `0.6B` peripheral features + 5-dim `4B` cross-scale features on zoomed
     candidates only (non-zoomed lines short-circuit to `p_write = 0` with `0` `4B` foveal tokens).

STRICT R1–R5 INVARIANTS:
- Zero modifications to `fog_gym/` (`R1`).
- Strictly forbids `log_num_tokens`, `num_tokens`, `peak_to_med_power` on both peripheral and
  foveal feature vectors (`R3`).
- Foveal `4B` scoring strictly executes inside `with model.disable_adapter():` + `inference_mode()` (`R4`).
- 100% label-free GRPO training (`R5`): never accesses `is_causal`, `is_distractor`,
  `is_confounder`, `regime`, or `archetype` anywhere in scaling, rollouts, advantages, or updates.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping, Sequence
import contextlib
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

from fog_gym.contracts import (
    ActionCommand,
    AgentAction,
    ObservationView,
)
from fog_gym.runner.backends import (
    AgentBackend,
    DEFAULT_SYSTEM_PROMPT,
    format_history_turn_summary,
)

from a4_memory.backend import (
    PolicyGenerator,
    _cuda_sync_if_available,
    strip_think_blocks,
)
from a4_memory.latch import (
    A4Mode,
    WorkingMemoryLatch,
    format_a4_observation_prompt,
    validate_a4_mode,
)
from a4_memory.sensor import (
    HFOnlineTraceScorer,
    OnlineTraceScorer,
    PositionalPrior,
    PriorSeededLHopitalGate,
    ScoredTraceLine,
    align_token_nlls_to_line_spans,
    build_trace_prompt_and_spans,
    extract_task_block,
)
from a4_memory.spectral import (
    FORBIDDEN_LENGTH_SHORTCUT_FEATURES,
    compute_cross_step_ac_spectrum,
    extract_intra_line_spectral_features,
)
from a4_memory.synaptic_valve import (
    TwoScaleSpectralSynapticValve,
    VALVE_FEATURE_NAMES,
    ValveAdamW,
    ValveDecision,
    bernoulli_entropy,
    bernoulli_entropy_grad,
    bernoulli_log_prob,
    build_valve_feature_vector,
    sanitize_valve_feature_value,
    sigmoid,
    validate_valve_feature_names,
)

PERIPHERAL_FEATURE_NAMES: tuple[str, ...] = VALVE_FEATURE_NAMES
FOVEAL_CROSS_SCALE_FEATURES: tuple[str, ...] = (
    "lh_4b",
    "spec_entropy_4b",
    "hf_power_ratio_4b",
    "delta_mean_nll",
    "delta_lh",
)
CASCADE_FEATURE_NAMES: tuple[str, ...] = (
    *PERIPHERAL_FEATURE_NAMES,
    *FOVEAL_CROSS_SCALE_FEATURES,
)
DEFAULT_PERIPH_HIDDEN_DIMS: tuple[int, int] = (16, 8)
DEFAULT_FOVEAL_HIDDEN_DIMS: tuple[int, int] = (28, 14)

# Validate immediately on import (R3)
validate_valve_feature_names(PERIPHERAL_FEATURE_NAMES)
validate_valve_feature_names(FOVEAL_CROSS_SCALE_FEATURES)
validate_valve_feature_names(CASCADE_FEATURE_NAMES)


def _median_mad(values: Sequence[float]) -> tuple[float, float]:
    clean = [float(v) for v in values if math.isfinite(float(v))]
    if not clean:
        return 0.0, 0.0
    med = float(statistics.median(clean))
    mad = float(statistics.median([abs(v - med) for v in clean]))
    return med, mad


def _prior_tail_mu_mad(prior: PositionalPrior | None) -> tuple[float, float]:
    """Return steady-state `(median, mad)` from a 4B `PositionalPrior` (or sensible fallback)."""
    if prior is None:
        return 1.0, 0.35
    return float(prior.mu_pos["16+"]), float(prior.tail_mad)


def _compute_hf_power_ratio(intra_feats: Mapping[str, float]) -> float:
    """Strictly length-invariant normalized high-frequency power ratio in `[0, 1]`."""
    val = float(intra_feats.get("band_50_75", 0.0)) + float(intra_feats.get("band_75_100", 0.0))
    if not math.isfinite(val):
        return 0.0
    return max(0.0, min(1.0, val))


def _create_valve_with_optional_lh_prior(
    *,
    feature_names: Sequence[str],
    hidden_dims: tuple[int, int],
    seed: int,
    init_bias: tuple[float, float, float],
    lh_init_scale: float = 0.0,
) -> TwoScaleSpectralSynapticValve:
    """Create a `TwoScaleSpectralSynapticValve` with optional unsupervised `lh` inductive bias.

    When `lh_init_scale > 0` (used strictly on the unsupervised peripheral zoom head so Epoch 1
    wakes `4B` on high-surprise lines rather than random 3-UUID static), sets a small positive
    path from standardized `lh` (index 0) -> hidden unit 0 -> output head 0. Uses ZERO labels (`R5`).
    """
    valve = TwoScaleSpectralSynapticValve.create_random(
        seed=seed,
        feature_names=feature_names,
        hidden_dims=hidden_dims,
        init_bias=init_bias,
    )
    if lh_init_scale > 0.0 and "lh" in valve.feature_names:
        lh_idx = valve.feature_names.index("lh")
        valve.w1[0][lh_idx] = float(lh_init_scale)
        valve.w2[0][0] = float(lh_init_scale)
        valve.w3[0][0] = float(lh_init_scale) * 1.6
    return valve


# ---------------------------------------------------------------------------
# Anchor-Cached Foveal Scorer (`4B` via `disable_adapter()`)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FovealScoreResult:
    """Foveal `4B` evaluation of a single peripheral candidate line."""

    line_index: int
    mean_nll_4b: float
    max_nll_4b: float
    token_nlls_4b: tuple[float, ...]
    lh_4b: float
    spec_entropy_4b: float
    hf_power_ratio_4b: float
    delta_mean_nll: float
    delta_lh: float
    foveal_prefill_tokens: int
    crop_hit: bool
    truncated: bool = False
    wall_seconds: float = 0.0

    def cross_scale_feature_map(self) -> dict[str, float]:
        return {
            "lh_4b": float(self.lh_4b),
            "spec_entropy_4b": float(self.spec_entropy_4b),
            "hf_power_ratio_4b": float(self.hf_power_ratio_4b),
            "delta_mean_nll": float(self.delta_mean_nll),
            "delta_lh": float(self.delta_lh),
        }


class AnchorFovealScorer(ABC):
    """Abstract episode-anchor-cached `4B` foveal verifier."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Identifier of the underlying foveal base model."""

    @property
    @abstractmethod
    def anchor_built(self) -> bool:
        """True once the episode anchor KV cache has been prefilled."""

    @abstractmethod
    def reset_episode(self) -> None:
        """Clear episode-local anchor KV cache and baseline stats."""

    @abstractmethod
    def ensure_anchor_cache(
        self,
        *,
        task_block: str,
        anchor_lines: Sequence[str],
    ) -> int:
        """Lazily prefill `[TASK]` + up to `K_anchor` routine lines; return prefill tokens."""

    @abstractmethod
    def score_candidate(
        self,
        *,
        task_block: str,
        anchor_lines: Sequence[str],
        span_lines: Sequence[str],
        candidate_line_index: int,
        periph_mean_nll: float,
        periph_lh: float,
    ) -> FovealScoreResult:
        """Score `span_lines[-1]` conditioned on `[TASK] + anchor_lines (+ optional prev line)`."""


class HFAnchorFovealScorer(AnchorFovealScorer):
    """Anchor-cached `Qwen3-4B` foveal verifier sharing `policy_model` via `disable_adapter()`.

    Zero extra model VRAM (`R4`): executes strictly inside `with model.disable_adapter():` and
    `torch.inference_mode()`. Crops `DynamicCache` cleanly back to the verified anchor prefix
    for each zoomed candidate, handling BPE boundary merges (`lcp - 1`) and both `transformers`
    4.x (positive `max_length`) and 5.x (negative `tokens_to_remove`) `.crop()` APIs.
    """

    def __init__(
        self,
        *,
        model_id: str = "Qwen/Qwen3-4B",
        model: Any,
        tokenizer: Any,
        four_b_prior: PositionalPrior | None = None,
        k_anchor: int = 6,
        eps: float = 0.50,
        max_seq_len: int = 8192,
        use_anchor_kv: bool = True,
        nll_chunk_size: int = 1024,
        _torch_module: Any | None = None,
    ) -> None:
        if _torch_module is not None:
            torch = _torch_module
        else:  # pragma: no cover
            import torch  # type: ignore[no-redef]
        if k_anchor < 1:
            raise ValueError(f"k_anchor must be >= 1, got {k_anchor}")

        self._torch = torch
        self._model_id = str(model_id)
        self._model = model
        self._tokenizer = tokenizer
        self._four_b_prior = four_b_prior
        self._k_anchor = int(k_anchor)
        self._eps = float(eps)
        self._max_seq_len = int(max_seq_len)
        self._use_anchor_kv = bool(use_anchor_kv)
        self._nll_chunk_size = int(nll_chunk_size)
        self._cache_kwarg_name: str = HFOnlineTraceScorer._resolve_cache_kwarg_name(model)
        self._supports_cache_position: bool = HFOnlineTraceScorer._resolve_supports_cache_position(
            model
        )

        self._anchor_built: bool = False
        self._anchor_task_block: str = ""
        self._anchor_lines: tuple[str, ...] = ()
        self._anchor_ids: list[int] = []
        self._anchor_pkv: Any | None = None
        self._anchor_valid_len: int = 0
        self._anchor_token_nlls: list[float] = []
        self._anchor_ref_mu: float = _prior_tail_mu_mad(four_b_prior)[0]
        self._anchor_ref_mad: float = _prior_tail_mu_mad(four_b_prior)[1]

        self.total_anchor_prefill_tokens: int = 0
        self.total_candidate_prefill_tokens: int = 0
        self.total_crop_hits: int = 0
        self.total_candidates_scored: int = 0
        self.disable_adapter_calls: int = 0

    @property
    def model_name(self) -> str:
        return self._model_id

    @property
    def anchor_built(self) -> bool:
        return self._anchor_built

    @property
    def anchor_ref_mu(self) -> float:
        return float(self._anchor_ref_mu)

    @property
    def anchor_ref_mad(self) -> float:
        return float(self._anchor_ref_mad)

    @property
    def four_b_prior(self) -> PositionalPrior | None:
        return self._four_b_prior

    def _adapter_disabled_ctx(self) -> Any:
        disable_fn = getattr(self._model, "disable_adapter", None)
        if callable(disable_fn):
            self.disable_adapter_calls += 1
            return disable_fn()
        return contextlib.nullcontext()

    def _forward_with_cache(
        self,
        *,
        input_ids: Any,
        attention_mask: Any | None,
        pkv: Any | None,
        use_cache: bool,
        past_len: int | None = None,
    ) -> Any:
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

    def _chunked_cross_entropy(self, logits_2d: Any, targets_1d: Any) -> list[float]:
        torch = self._torch
        n_pred = int(targets_1d.shape[0])
        if n_pred <= 0:
            return []
        out: list[float] = []
        for start in range(0, n_pred, self._nll_chunk_size):
            end = min(start + self._nll_chunk_size, n_pred)
            chunk = torch.nn.functional.cross_entropy(
                logits_2d[start:end].float(),
                targets_1d[start:end],
                reduction="none",
            )
            out.extend(chunk.detach().cpu().tolist())
            del chunk
        return out

    def reset_episode(self) -> None:
        self._anchor_built = False
        self._anchor_task_block = ""
        self._anchor_lines = ()
        self._anchor_ids = []
        self._anchor_pkv = None
        self._anchor_valid_len = 0
        self._anchor_token_nlls = []
        prior_mu, prior_mad = _prior_tail_mu_mad(self._four_b_prior)
        self._anchor_ref_mu = prior_mu
        self._anchor_ref_mad = prior_mad
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

    def ensure_anchor_cache(
        self,
        *,
        task_block: str,
        anchor_lines: Sequence[str],
    ) -> int:
        chosen_anchors = tuple(str(x) for x in anchor_lines[: self._k_anchor])
        if (
            self._anchor_built
            and self._anchor_task_block == task_block
            and self._anchor_lines == chosen_anchors
        ):
            return 0

        torch = self._torch
        anchor_text, anchor_spans = build_trace_prompt_and_spans(task_block, chosen_anchors)
        enc = self._tokenizer(
            anchor_text,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_seq_len,
            add_special_tokens=True,
        )
        offsets_raw = enc.pop("offset_mapping")[0].tolist()
        offset_mapping = [(int(s), int(e)) for s, e in offsets_raw]
        max_covered = max((e for _, e in offset_mapping if e > 0), default=0)
        seq_truncated = max_covered < len(anchor_text.rstrip())

        input_ids_t = enc["input_ids"]
        anchor_ids = [int(t) for t in input_ids_t[0].tolist()]
        n_tok = len(anchor_ids)
        device = next(self._model.parameters()).device

        input_ids = input_ids_t.to(device)
        attn = enc.get("attention_mask")
        if attn is not None:
            attn = attn.to(device)

        want_cache = bool(self._use_anchor_kv and (not seq_truncated) and n_tok >= 2 and n_tok < self._max_seq_len)
        token_nlls: list[float] = []
        pkv: Any | None = None
        if n_tok >= 2:
            with torch.inference_mode(), self._adapter_disabled_ctx():
                outputs = self._forward_with_cache(
                    input_ids=input_ids,
                    attention_mask=attn,
                    pkv=None,
                    use_cache=want_cache,
                )
                logits_2d = outputs.logits[0, :-1, :]
                targets_1d = input_ids[0, 1:]
                token_nlls = self._chunked_cross_entropy(logits_2d, targets_1d)
                if want_cache:
                    pkv = HFOnlineTraceScorer._extract_cache_from_outputs(outputs)
            del outputs, logits_2d, targets_1d
        del input_ids, attn

        # Compute 4B baseline median/MAD over anchor lines, smoothly backed off to 4B prior when < K_anchor
        prior_mu, prior_mad = _prior_tail_mu_mad(self._four_b_prior)
        if chosen_anchors and token_nlls:
            aligned = align_token_nlls_to_line_spans(
                token_nlls,
                offset_mapping,
                anchor_spans,
                seq_truncated=seq_truncated,
            )
            anchor_nlls = [float(mu) for mu, _mx, nt, trunc, _tn in aligned if (not trunc and nt > 0 and math.isfinite(mu))]
        else:
            anchor_nlls = []

        if anchor_nlls:
            emp_mu, emp_mad = _median_mad(anchor_nlls)
            w = min(1.0, len(anchor_nlls) / float(self._k_anchor))
            ref_mu = w * emp_mu + (1.0 - w) * prior_mu
            ref_mad = w * emp_mad + (1.0 - w) * prior_mad
        else:
            ref_mu, ref_mad = prior_mu, prior_mad

        self._anchor_built = True
        self._anchor_task_block = task_block
        self._anchor_lines = chosen_anchors
        self._anchor_ids = anchor_ids
        self._anchor_pkv = pkv
        self._anchor_valid_len = len(anchor_ids) if pkv is not None else 0
        self._anchor_token_nlls = token_nlls
        self._anchor_ref_mu = float(ref_mu)
        self._anchor_ref_mad = float(ref_mad)
        self.total_anchor_prefill_tokens += int(n_tok)
        return int(n_tok)

    def score_candidate(
        self,
        *,
        task_block: str,
        anchor_lines: Sequence[str],
        span_lines: Sequence[str],
        candidate_line_index: int,
        periph_mean_nll: float,
        periph_lh: float,
    ) -> FovealScoreResult:
        if not span_lines:
            raise ValueError("span_lines must contain at least the candidate line")

        _cuda_sync_if_available()
        t0 = time.perf_counter()

        anchor_prefill = self.ensure_anchor_cache(
            task_block=task_block,
            anchor_lines=anchor_lines,
        )

        torch = self._torch
        combined_lines = [*self._anchor_lines, *(str(x) for x in span_lines)]
        full_text, full_spans = build_trace_prompt_and_spans(task_block, combined_lines)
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
        max_covered = max((e for _, e in offset_mapping if e > 0), default=0)
        seq_truncated = max_covered < len(full_text.rstrip())

        full_ids_t = enc["input_ids"]
        full_ids = [int(t) for t in full_ids_t[0].tolist()]
        total_tok = len(full_ids)
        device = next(self._model.parameters()).device

        # Compute exact LCP against the immutable anchor_ids and clamp to currently valid KV prefix
        max_cmp = min(len(self._anchor_ids), total_tok)
        lcp = 0
        while lcp < max_cmp and self._anchor_ids[lcp] == full_ids[lcp]:
            lcp += 1

        # Crop to `min(lcp - 1, _anchor_valid_len)` so re-feeding `full_ids[crop_len:]`
        # handles BPE boundary merges AND keeps positions `0..crop_len-1` untouched for all future candidates.
        crop_len = min(lcp - 1, self._anchor_valid_len) if lcp >= 2 else 0
        can_crop = (
            self._use_anchor_kv
            and (not seq_truncated)
            and self._anchor_pkv is not None
            and crop_len >= 1
            and crop_len < total_tok - 1
            and total_tok < self._max_seq_len
        )

        cropped_pkv: Any | None = None
        crop_ok = False
        if can_crop:
            cur_pkv_len = HFOnlineTraceScorer._get_cache_seq_length(self._anchor_pkv)
            cropped_pkv, crop_ok, _err = HFOnlineTraceScorer._crop_kv_cache_with_reason(
                self._anchor_pkv,
                crop_len,
                cached_len=cur_pkv_len,
            )

        cand_prefill = total_tok
        crop_hit = False
        token_nlls: list[float]

        if crop_ok and cropped_pkv is not None:
            crop_hit = True
            self.total_crop_hits += 1
            # Mark valid anchor prefix <= crop_len so no future candidate ever relies on overwritten slots
            self._anchor_valid_len = min(self._anchor_valid_len, crop_len)
            new_ids = full_ids[crop_len:]
            cand_prefill = len(new_ids)
            new_input_ids = torch.tensor([new_ids], dtype=torch.long, device=device)
            full_attn = torch.ones((1, total_tok), dtype=torch.long, device=device)
            with torch.inference_mode(), self._adapter_disabled_ctx():
                outputs = self._forward_with_cache(
                    input_ids=new_input_ids,
                    attention_mask=full_attn,
                    pkv=cropped_pkv,
                    use_cache=True,
                    past_len=crop_len,
                )
                logits_new = outputs.logits[0, :-1, :]
                targets_new = new_input_ids[0, 1:]
                new_nlls = self._chunked_cross_entropy(logits_new, targets_new)
                self._anchor_pkv = HFOnlineTraceScorer._extract_cache_from_outputs(outputs)
            del outputs, logits_new, targets_new, new_input_ids, full_attn
            token_nlls = self._anchor_token_nlls[:crop_len] + new_nlls
        else:
            input_ids = full_ids_t.to(device)
            attn = enc.get("attention_mask")
            if attn is not None:
                attn = attn.to(device)
            if total_tok < 2:
                token_nlls = []
            else:
                with torch.inference_mode(), self._adapter_disabled_ctx():
                    outputs = self._forward_with_cache(
                        input_ids=input_ids,
                        attention_mask=attn,
                        pkv=None,
                        use_cache=False,
                    )
                    logits_2d = outputs.logits[0, :-1, :]
                    targets_1d = input_ids[0, 1:]
                    token_nlls = self._chunked_cross_entropy(logits_2d, targets_1d)
                del outputs, logits_2d, targets_1d
            del input_ids, attn

        cand_span = [full_spans[-1]]
        aligned = align_token_nlls_to_line_spans(
            token_nlls,
            offset_mapping,
            cand_span,
            seq_truncated=seq_truncated,
        )
        mean_nll_4b, max_nll_4b, _nt, line_trunc, cand_tok_nlls = aligned[0]

        denom = math.sqrt(self._anchor_ref_mad * self._anchor_ref_mad + self._eps * self._eps)
        lh_4b = (
            max(0.0, float(mean_nll_4b) - self._anchor_ref_mu) / denom
            if (not line_trunc and math.isfinite(float(mean_nll_4b)))
            else 0.0
        )
        intra_4b = extract_intra_line_spectral_features(cand_tok_nlls)
        spec_ent_4b = float(intra_4b.get("spec_entropy", 0.0))
        hf_ratio_4b = _compute_hf_power_ratio(intra_4b)
        delta_mean_nll = float(periph_mean_nll) - float(mean_nll_4b)
        delta_lh = float(periph_lh) - float(lh_4b)

        _cuda_sync_if_available()
        dt = max(0.0, time.perf_counter() - t0)
        self.total_candidate_prefill_tokens += int(cand_prefill)
        self.total_candidates_scored += 1

        return FovealScoreResult(
            line_index=int(candidate_line_index),
            mean_nll_4b=float(mean_nll_4b),
            max_nll_4b=float(max_nll_4b),
            token_nlls_4b=tuple(float(v) for v in cand_tok_nlls),
            lh_4b=float(lh_4b),
            spec_entropy_4b=float(spec_ent_4b),
            hf_power_ratio_4b=float(hf_ratio_4b),
            delta_mean_nll=float(delta_mean_nll),
            delta_lh=float(delta_lh),
            foveal_prefill_tokens=int(anchor_prefill + cand_prefill),
            crop_hit=bool(crop_hit),
            truncated=bool(line_trunc),
            wall_seconds=float(dt),
        )


def verify_anchor_cache_parity(
    foveal_scorer: HFAnchorFovealScorer,
    *,
    task_block: str,
    anchor_lines: Sequence[str],
    candidate_spans: Sequence[Sequence[str]],
    max_abs_diff_tolerance: float = 0.05,
    require_crop_hits: bool = True,
) -> dict[str, Any]:
    """Verify anchor-cached `DynamicCache.crop()` parity across multiple zoomed candidates."""
    if not candidate_spans:
        raise ValueError("candidate_spans must be non-empty")

    orig_use_kv = bool(foveal_scorer._use_anchor_kv)
    cached_nlls: list[float] = []
    uncached_nlls: list[float] = []
    crop_hits = 0
    cached_prefill = 0
    uncached_prefill = 0

    try:
        foveal_scorer._use_anchor_kv = True
        foveal_scorer.reset_episode()
        for idx, span in enumerate(candidate_spans):
            res = foveal_scorer.score_candidate(
                task_block=task_block,
                anchor_lines=anchor_lines,
                span_lines=span,
                candidate_line_index=idx,
                periph_mean_nll=2.0,
                periph_lh=2.0,
            )
            cached_nlls.append(float(res.mean_nll_4b))
            cached_prefill += int(res.foveal_prefill_tokens)
            if res.crop_hit:
                crop_hits += 1

        foveal_scorer._use_anchor_kv = False
        foveal_scorer.reset_episode()
        for idx, span in enumerate(candidate_spans):
            res = foveal_scorer.score_candidate(
                task_block=task_block,
                anchor_lines=anchor_lines,
                span_lines=span,
                candidate_line_index=idx,
                periph_mean_nll=2.0,
                periph_lh=2.0,
            )
            uncached_nlls.append(float(res.mean_nll_4b))
            uncached_prefill += int(res.foveal_prefill_tokens)
    finally:
        foveal_scorer._use_anchor_kv = orig_use_kv
        foveal_scorer.reset_episode()

    diffs = [abs(a - b) for a, b in zip(cached_nlls, uncached_nlls)]
    max_diff = max(diffs) if diffs else 0.0
    nll_ok = max_diff <= float(max_abs_diff_tolerance)
    hits_ok = (not require_crop_hits) or (crop_hits >= len(candidate_spans))
    passed = bool(nll_ok and hits_ok)
    prefill_red = (1.0 - cached_prefill / uncached_prefill) * 100.0 if uncached_prefill > 0 else 0.0

    result = {
        "checked": True,
        "num_candidates": len(candidate_spans),
        "crop_hits": int(crop_hits),
        "cached_prefill_tokens": int(cached_prefill),
        "uncached_prefill_tokens": int(uncached_prefill),
        "prefill_reduction_pct": float(prefill_red),
        "max_abs_mean_nll_diff": float(max_diff),
        "tolerance": float(max_abs_diff_tolerance),
        "nll_parity_passed": bool(nll_ok),
        "crop_hits_passed": bool(hits_ok),
        "passed": bool(passed),
    }
    if not passed:
        raise RuntimeError(
            f"Foveal anchor-cache parity FAILED: max_diff={max_diff:.6f} (tol={max_abs_diff_tolerance}), "
            f"crop_hits={crop_hits}/{len(candidate_spans)}"
        )
    return result


class MockAnchorFovealScorer(AnchorFovealScorer):
    """Deterministic CPU mock `4B` foveal verifier simulating cross-scale world-model physics.

    Models the exact 3-regime separation tested in Exp 2.1b without requiring a GPU:
      - Routine 3-UUID noise: low 4B NLL, flat/high spectral entropy
      - Benign structured SRE idioms (`id=obs-...`): recognized by 4B world model -> LOW 4B NLL
        (`delta_mean_nll > 0`, `lh_4b` low)
      - Causal contract-breaking lines (`sub=config/lock/worker/diag`): surprising to BOTH
        0.6B and 4B (`lh_4b` high, concentrated low-entropy token NLL spike, `delta_mean_nll <= 0`)
    """

    _CAUSAL_SUB_MARKERS: tuple[str, ...] = (
        "sub=config ",
        "sub=lock ",
        "sub=worker ",
        "sub=diag ",
    )

    def __init__(
        self,
        *,
        model_id: str = "mock-4b-foveal",
        k_anchor: int = 6,
        eps: float = 0.50,
    ) -> None:
        self._model_id = str(model_id)
        self._k_anchor = int(k_anchor)
        self._eps = float(eps)
        self._anchor_built = False
        self._anchor_ref_mu = 1.05
        self._anchor_ref_mad = 0.18
        self.total_crop_hits = 0
        self.total_candidates_scored = 0

    @property
    def model_name(self) -> str:
        return self._model_id

    @property
    def anchor_built(self) -> bool:
        return self._anchor_built

    def reset_episode(self) -> None:
        self._anchor_built = False
        self._anchor_ref_mu = 1.05
        self._anchor_ref_mad = 0.18

    @staticmethod
    def _mock_line_nlls(line: str) -> list[float]:
        tokens = line.split()
        n = max(4, len(tokens))
        h = int(hashlib.blake2b(line.encode("utf-8"), digest_size=4).hexdigest(), 16)
        jitter = ((h % 100) / 100.0 - 0.5) * 0.12
        if any(m in line for m in MockAnchorFovealScorer._CAUSAL_SUB_MARKERS):
            # True causal fault: crisp concentrated high-NLL shock (low spectral entropy)
            return [
                (1.1 + jitter) if i < n // 2 else (5.8 + 0.3 * math.sin(i) + jitter)
                for i in range(n)
            ]
        if "id=obs-" in line:
            # Benign structured SRE idiom: predictable to 4B world model!
            return [0.95 + 0.08 * math.sin(0.7 * i + (h % 7)) + jitter for i in range(n)]
        # Routine noise / UUID static
        return [1.05 + 0.35 * (((h + 31 * i) % 19) / 19.0 - 0.5) for i in range(n)]

    def ensure_anchor_cache(
        self,
        *,
        task_block: str,
        anchor_lines: Sequence[str],
    ) -> int:
        if self._anchor_built:
            return 0
        self._anchor_built = True
        chosen = list(anchor_lines[: self._k_anchor])
        if chosen:
            means = [sum(self._mock_line_nlls(ln)) / len(self._mock_line_nlls(ln)) for ln in chosen]
            self._anchor_ref_mu, self._anchor_ref_mad = _median_mad(means)
        toks = max(16, len(task_block.split()) + sum(len(ln.split()) for ln in chosen))
        return int(toks)

    def score_candidate(
        self,
        *,
        task_block: str,
        anchor_lines: Sequence[str],
        span_lines: Sequence[str],
        candidate_line_index: int,
        periph_mean_nll: float,
        periph_lh: float,
    ) -> FovealScoreResult:
        t0 = time.perf_counter()
        anchor_prefill = self.ensure_anchor_cache(task_block=task_block, anchor_lines=anchor_lines)
        cand_line = str(span_lines[-1])
        tok_nlls = self._mock_line_nlls(cand_line)
        mean_nll_4b = sum(tok_nlls) / len(tok_nlls)
        max_nll_4b = max(tok_nlls)
        denom = math.sqrt(self._anchor_ref_mad * self._anchor_ref_mad + self._eps * self._eps)
        lh_4b = max(0.0, mean_nll_4b - self._anchor_ref_mu) / denom
        intra = extract_intra_line_spectral_features(tok_nlls)
        cand_prefill = sum(max(4, len(str(s).split())) for s in span_lines)
        self.total_crop_hits += 1
        self.total_candidates_scored += 1
        return FovealScoreResult(
            line_index=int(candidate_line_index),
            mean_nll_4b=float(mean_nll_4b),
            max_nll_4b=float(max_nll_4b),
            token_nlls_4b=tuple(float(v) for v in tok_nlls),
            lh_4b=float(lh_4b),
            spec_entropy_4b=float(intra.get("spec_entropy", 0.0)),
            hf_power_ratio_4b=_compute_hf_power_ratio(intra),
            delta_mean_nll=float(periph_mean_nll) - float(mean_nll_4b),
            delta_lh=float(periph_lh) - float(lh_4b),
            foveal_prefill_tokens=int(anchor_prefill + cand_prefill),
            crop_hit=True,
            truncated=False,
            wall_seconds=max(0.0, time.perf_counter() - t0),
        )


class MemoizedAnchorFovealScorer(AnchorFovealScorer):
    """Exact deterministic memoization wrapper around `AnchorFovealScorer` for GRPO rollouts."""

    def __init__(self, inner: AnchorFovealScorer, *, k_anchor: int = 6) -> None:
        self._inner = inner
        self._k_anchor = int(k_anchor)
        self._cache: dict[tuple[str, tuple[str, ...], tuple[str, ...]], tuple[float, float, tuple[float, ...], float, float, float, int, bool, bool]] = {}
        self.memo_hits: int = 0
        self.memo_misses: int = 0

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def anchor_built(self) -> bool:
        return self._inner.anchor_built

    def reset_episode(self) -> None:
        self._inner.reset_episode()

    def ensure_anchor_cache(
        self,
        *,
        task_block: str,
        anchor_lines: Sequence[str],
    ) -> int:
        return self._inner.ensure_anchor_cache(task_block=task_block, anchor_lines=anchor_lines)

    def score_candidate(
        self,
        *,
        task_block: str,
        anchor_lines: Sequence[str],
        span_lines: Sequence[str],
        candidate_line_index: int,
        periph_mean_nll: float,
        periph_lh: float,
    ) -> FovealScoreResult:
        t_hash = hashlib.blake2b(task_block.encode("utf-8"), digest_size=12).hexdigest()
        a_key = tuple(str(x) for x in anchor_lines[: self._k_anchor])
        s_key = tuple(str(x) for x in span_lines)
        key = (t_hash, a_key, s_key)

        cached = self._cache.get(key)
        if cached is not None:
            self.memo_hits += 1
            m4, mx4, tn4, lh4, se4, hf4, ptok, chit, trunc = cached
            return FovealScoreResult(
                line_index=int(candidate_line_index),
                mean_nll_4b=m4,
                max_nll_4b=mx4,
                token_nlls_4b=tn4,
                lh_4b=lh4,
                spec_entropy_4b=se4,
                hf_power_ratio_4b=hf4,
                delta_mean_nll=float(periph_mean_nll) - m4,
                delta_lh=float(periph_lh) - lh4,
                foveal_prefill_tokens=ptok,
                crop_hit=chit,
                truncated=trunc,
                wall_seconds=0.0,
            )

        self.memo_misses += 1
        res = self._inner.score_candidate(
            task_block=task_block,
            anchor_lines=anchor_lines,
            span_lines=span_lines,
            candidate_line_index=candidate_line_index,
            periph_mean_nll=periph_mean_nll,
            periph_lh=periph_lh,
        )
        self._cache[key] = (
            res.mean_nll_4b,
            res.max_nll_4b,
            res.token_nlls_4b,
            res.lh_4b,
            res.spec_entropy_4b,
            res.hf_power_ratio_4b,
            res.foveal_prefill_tokens,
            res.crop_hit,
            res.truncated,
        )
        return res


# ---------------------------------------------------------------------------
# Two-Stage Cascade Synaptic Valve (~1,414 params) & Causal Gate
# ---------------------------------------------------------------------------


class FovealCascadeSynapticValve:
    """Two-stage ~1.4K-param cascade synaptic valve (`periph_valve` + `foveal_valve`).

    - `periph_valve` (`14 -> 16 -> 8 -> 3`, `403` params): decides `zoom in {0, 1}` on 100%
      of `0.6B` peripheral lines using strictly `R3`-safe 14-dim spectral features.
    - `foveal_valve` (`19 -> 28 -> 14 -> 3`, `1,011` params): decides `write in {0, 1}` on
      zoomed lines ONLY using 14-dim `0.6B` + 5-dim `4B` cross-scale features (`1,414` total params).
    """

    def __init__(
        self,
        *,
        periph_valve: TwoScaleSpectralSynapticValve,
        foveal_valve: TwoScaleSpectralSynapticValve,
    ) -> None:
        if tuple(periph_valve.feature_names) != PERIPHERAL_FEATURE_NAMES:
            raise ValueError(
                f"periph_valve features mismatch: {periph_valve.feature_names} != {PERIPHERAL_FEATURE_NAMES}"
            )
        if tuple(foveal_valve.feature_names) != CASCADE_FEATURE_NAMES:
            raise ValueError(
                f"foveal_valve features mismatch: {foveal_valve.feature_names} != {CASCADE_FEATURE_NAMES}"
            )
        self.periph_valve = periph_valve
        self.foveal_valve = foveal_valve

    @property
    def num_parameters(self) -> int:
        return int(self.periph_valve.num_parameters + self.foveal_valve.num_parameters)

    def clone(self) -> FovealCascadeSynapticValve:
        return FovealCascadeSynapticValve(
            periph_valve=self.periph_valve.clone(),
            foveal_valve=self.foveal_valve.clone(),
        )

    @classmethod
    def create_random(
        cls,
        *,
        seed: int = 42,
        periph_hidden_dims: tuple[int, int] = DEFAULT_PERIPH_HIDDEN_DIMS,
        foveal_hidden_dims: tuple[int, int] = DEFAULT_FOVEAL_HIDDEN_DIMS,
        zoom_bias_init: float = -1.8,
        zoom_lh_init_scale: float = 1.5,
        write_bias_init: float = 0.0,
    ) -> FovealCascadeSynapticValve:
        periph = _create_valve_with_optional_lh_prior(
            feature_names=PERIPHERAL_FEATURE_NAMES,
            hidden_dims=periph_hidden_dims,
            seed=int(seed),
            init_bias=(float(zoom_bias_init), 0.0, -1.0),
            lh_init_scale=float(zoom_lh_init_scale),
        )
        foveal = TwoScaleSpectralSynapticValve.create_random(
            seed=int(seed) + 1009,
            feature_names=CASCADE_FEATURE_NAMES,
            hidden_dims=foveal_hidden_dims,
            init_bias=(float(write_bias_init), 0.0, -1.0),
        )
        return cls(periph_valve=periph, foveal_valve=foveal)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "foveal_cascade_synaptic_valve_v1",
            "num_parameters": self.num_parameters,
            "periph_valve": self.periph_valve.to_dict(),
            "foveal_valve": self.foveal_valve.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FovealCascadeSynapticValve:
        return cls(
            periph_valve=TwoScaleSpectralSynapticValve.from_dict(data["periph_valve"]),
            foveal_valve=TwoScaleSpectralSynapticValve.from_dict(data["foveal_valve"]),
        )


@dataclass(frozen=True)
class StepCascadeTelemetry:
    """Observable per-step peripheral-to-foveal cascade stats."""

    periph_lines_seen: int
    foveal_lines_scored: int
    foveal_prefill_tokens: int
    foveal_crop_hits: int
    foveal_wall_seconds: float
    anchor_built: bool


class FovealCascadeGate:
    """Strictly causal two-stage peripheral-to-foveal cascade gate for `FogRepoEnv`."""

    def __init__(
        self,
        *,
        periph_prior: PositionalPrior,
        foveal_scorer: AnchorFovealScorer,
        cascade_valve: FovealCascadeSynapticValve,
        four_b_prior: PositionalPrior | None = None,
        zoom_threshold: float = 0.5,
        write_threshold: float = 0.5,
        eps: float = 0.50,
        ema_alpha: float = 0.20,
        window: int = 8,
        k_anchor: int = 6,
        include_prev_context_line: bool = True,
        training_seeds: Collection[int] = (),
        unsupervised_scaler_seeds: Collection[int] = (),
        periph_model: str = "Qwen/Qwen3-0.6B",
        foveal_model: str = "Qwen/Qwen3-4B",
        protocol: str = "exp21b_foveal_cascade_rlvr",
    ) -> None:
        if not (0.0 < float(zoom_threshold) < 1.0):
            raise ValueError(f"zoom_threshold must be in (0, 1), got {zoom_threshold}")
        if not (0.0 < float(write_threshold) < 1.0):
            raise ValueError(f"write_threshold must be in (0, 1), got {write_threshold}")
        self._cascade_valve = cascade_valve
        self._foveal_scorer = foveal_scorer
        self._four_b_prior = four_b_prior
        self._zoom_threshold = float(zoom_threshold)
        self._write_threshold = float(write_threshold)
        self._window = int(window)
        self._k_anchor = int(k_anchor)
        self._include_prev_context_line = bool(include_prev_context_line)
        self._training_seeds = tuple(sorted({int(s) for s in training_seeds}))
        self._scaler_seeds = tuple(sorted({int(s) for s in unsupervised_scaler_seeds}))
        self._periph_model = str(periph_model)
        self._foveal_model = str(foveal_model)
        self._protocol = str(protocol)
        self._periph_lh_gate = PriorSeededLHopitalGate(
            prior=periph_prior,
            eps=eps,
            ema_alpha=ema_alpha,
            threshold=1.65,
        )

        # Episode-local mutable state
        self._lh_history: list[float] = []
        self._episode_anchor_lines: list[str] = []
        self._stochastic: bool = False
        self._rng: random.Random | None = None
        self._max_zoom_per_step: int | None = None
        self._max_latched_per_rollout: int | None = None
        self._periph_decisions: list[ValveDecision] = []
        self._foveal_decisions: list[ValveDecision] = []
        self._episode_periph_lines: int = 0
        self._episode_foveal_zoomed: int = 0
        self._episode_foveal_prefill_tokens: int = 0
        self._episode_foveal_crop_hits: int = 0
        self._last_step_g_probs: list[float] = []

    @property
    def prior(self) -> PositionalPrior:
        return self._periph_lh_gate.prior

    @property
    def four_b_prior(self) -> PositionalPrior | None:
        return self._four_b_prior

    @property
    def cascade_valve(self) -> FovealCascadeSynapticValve:
        return self._cascade_valve

    @property
    def foveal_scorer(self) -> AnchorFovealScorer:
        return self._foveal_scorer

    @property
    def threshold(self) -> float:
        return self._write_threshold

    @property
    def zoom_threshold(self) -> float:
        return self._zoom_threshold

    @property
    def max_last_step_g_prob(self) -> float:
        return max(self._last_step_g_probs) if self._last_step_g_probs else 0.0

    @property
    def episode_foveal_zoom_rate(self) -> float:
        return (
            self._episode_foveal_zoomed / float(self._episode_periph_lines)
            if self._episode_periph_lines > 0
            else 0.0
        )

    @property
    def episode_foveal_zoomed_count(self) -> int:
        return int(self._episode_foveal_zoomed)

    @property
    def episode_periph_lines_seen(self) -> int:
        return int(self._episode_periph_lines)

    @property
    def episode_foveal_prefill_tokens(self) -> int:
        return int(self._episode_foveal_prefill_tokens)

    def assert_disjoint_from(self, eval_seeds: Collection[int]) -> None:
        eval_set = {int(s) for s in eval_seeds}
        for name, seeds in (
            ("training", self._training_seeds),
            ("scaler", self._scaler_seeds),
        ):
            overlap = sorted(set(seeds).intersection(eval_set))
            if overlap:
                raise ValueError(
                    f"Out-of-sample cascade violation: eval seeds {overlap} overlap {name} seeds"
                )
        self._periph_lh_gate.prior.assert_disjoint_from(eval_set)
        if self._four_b_prior is not None:
            self._four_b_prior.assert_disjoint_from(eval_set)

    def set_stochastic(
        self,
        enabled: bool,
        rng: random.Random | None = None,
        *,
        max_zoom_per_step: int | None = None,
        max_latched_per_rollout: int | None = None,
    ) -> None:
        self._stochastic = bool(enabled)
        self._rng = rng if rng is not None else (random.Random(0) if enabled else None)
        self._max_zoom_per_step = (
            int(max_zoom_per_step)
            if (enabled and max_zoom_per_step is not None and int(max_zoom_per_step) > 0)
            else None
        )
        self._max_latched_per_rollout = (
            int(max_latched_per_rollout)
            if (enabled and max_latched_per_rollout is not None and int(max_latched_per_rollout) > 0)
            else None
        )

    def consume_episode_decisions(self) -> tuple[list[ValveDecision], list[ValveDecision]]:
        p_decs = list(self._periph_decisions)
        f_decs = list(self._foveal_decisions)
        self._periph_decisions = []
        self._foveal_decisions = []
        return p_decs, f_decs

    def reset(self, prior: PositionalPrior | None = None) -> None:
        self._periph_lh_gate.reset(prior=prior)
        self._foveal_scorer.reset_episode()
        self._lh_history = []
        self._episode_anchor_lines = []
        self._periph_decisions = []
        self._foveal_decisions = []
        self._episode_periph_lines = 0
        self._episode_foveal_zoomed = 0
        self._episode_foveal_prefill_tokens = 0
        self._episode_foveal_crop_hits = 0
        self._last_step_g_probs = []

    def score_step_lines_cascade(
        self,
        *,
        task_block: str,
        cumulative_lines: Sequence[str],
        scored_lines: Sequence[ScoredTraceLine],
    ) -> tuple[list[ScoredTraceLine], StepCascadeTelemetry]:
        """Run Peripheral `0.6B` -> Foveal `4B` cascade strictly causally on newly arrived lines."""
        self._last_step_g_probs = []
        if not scored_lines:
            return [], StepCascadeTelemetry(0, 0, 0, 0, 0.0, self._foveal_scorer.anchor_built)

        # Stage 1: Peripheral 0.6B 14-dim spectral scoring + zoom gate on 100% of step lines
        periph_records: list[dict[str, Any]] = []
        for sl in scored_lines:
            lh, _ = self._periph_lh_gate.score_line(sl.mean_nll, truncated=sl.truncated)
            if sl.truncated or not math.isfinite(float(sl.mean_nll)):
                periph_records.append(
                    {
                        "sl": sl,
                        "valid": False,
                        "lh": 0.0,
                        "intra": {},
                        "p_vec": None,
                        "z_logit": -20.0,
                        "p_zoom": 0.0,
                        "zoomed": False,
                    }
                )
                continue

            self._episode_periph_lines += 1
            self._lh_history.append(float(lh))
            if len(self._lh_history) > self._window:
                self._lh_history = self._lh_history[-self._window :]
            intra = (
                dict(sl.spectral_features)
                if sl.spectral_features is not None
                else extract_intra_line_spectral_features(sl.token_nlls)
            )
            ac = compute_cross_step_ac_spectrum(self._lh_history, window=self._window)
            p_vec = build_valve_feature_vector(
                lh=lh,
                intra_features=intra,
                cross_step_features=ac,
                feature_names=PERIPHERAL_FEATURE_NAMES,
            )
            z_logit, _a_logit, g_logit = self._cascade_valve.periph_valve.forward_logits(p_vec)
            p_zoom = sigmoid(z_logit)
            self._last_step_g_probs.append(sigmoid(g_logit))
            if self._stochastic:
                assert self._rng is not None
                zoomed = self._rng.random() < p_zoom
            else:
                zoomed = p_zoom >= self._zoom_threshold

            periph_records.append(
                {
                    "sl": sl,
                    "valid": True,
                    "lh": float(lh),
                    "intra": intra,
                    "p_vec": p_vec,
                    "z_logit": float(z_logit),
                    "p_zoom": float(p_zoom),
                    "zoomed": bool(zoomed),
                }
            )

        # Apply per-step stochastic safety cap on zoomed candidates (keeps top-p_zoom sampled lines)
        if self._stochastic and self._max_zoom_per_step is not None:
            zoomed_indices = [i for i, rec in enumerate(periph_records) if rec["zoomed"]]
            if len(zoomed_indices) > self._max_zoom_per_step:
                zoomed_indices.sort(
                    key=lambda idx: (periph_records[idx]["p_zoom"], -idx),
                    reverse=True,
                )
                keep = set(zoomed_indices[: self._max_zoom_per_step])
                for idx in zoomed_indices:
                    if idx not in keep:
                        periph_records[idx]["zoomed"] = False

        # Record exact peripheral zoom decisions aligned with post-cap actions
        if self._stochastic:
            for rec in periph_records:
                if not rec["valid"]:
                    continue
                act = 1 if rec["zoomed"] else 0
                sl = rec["sl"]
                self._periph_decisions.append(
                    ValveDecision(
                        raw_features=tuple(float(v) for v in rec["p_vec"]),
                        head_index=0,
                        action=act,
                        old_logit=rec["z_logit"],
                        old_prob=rec["p_zoom"],
                        old_log_prob=bernoulli_log_prob(rec["z_logit"], act),
                        step_index=int(sl.step_index),
                        line_index=int(sl.line_index),
                    )
                )

        # Collect episode routine anchor lines (up to K_anchor non-candidate lines)
        if len(self._episode_anchor_lines) < self._k_anchor:
            for rec in periph_records:
                if rec["valid"] and (not rec["zoomed"]):
                    self._episode_anchor_lines.append(rec["sl"].text)
                    if len(self._episode_anchor_lines) >= self._k_anchor:
                        break

        # Stage 2: Wake anchor-cached 4B foveal verifier ONLY on zoomed candidates
        foveal_wall = 0.0
        step_foveal_scored = 0
        step_foveal_prefill = 0
        step_crop_hits = 0

        foveal_records: list[tuple[int, dict[str, Any]]] = []
        for idx, rec in enumerate(periph_records):
            if not (rec["valid"] and rec["zoomed"]):
                continue
            sl: ScoredTraceLine = rec["sl"]
            line_idx = int(sl.line_index)
            anchor_lines = tuple(self._episode_anchor_lines[: self._k_anchor])
            span_lines: list[str] = []
            if (
                self._include_prev_context_line
                and line_idx > 0
                and line_idx - 1 < len(cumulative_lines)
            ):
                prev_line = str(cumulative_lines[line_idx - 1])
                if (not anchor_lines) or prev_line != anchor_lines[-1]:
                    span_lines.append(prev_line)
            span_lines.append(sl.text)

            fov_res = self._foveal_scorer.score_candidate(
                task_block=task_block,
                anchor_lines=anchor_lines,
                span_lines=span_lines,
                candidate_line_index=line_idx,
                periph_mean_nll=float(sl.mean_nll),
                periph_lh=float(rec["lh"]),
            )
            step_foveal_scored += 1
            step_foveal_prefill += int(fov_res.foveal_prefill_tokens)
            if fov_res.crop_hit:
                step_crop_hits += 1
            foveal_wall += float(fov_res.wall_seconds)
            self._episode_foveal_zoomed += 1
            self._episode_foveal_prefill_tokens += int(fov_res.foveal_prefill_tokens)
            if fov_res.crop_hit:
                self._episode_foveal_crop_hits += 1

            f_map = fov_res.cross_scale_feature_map()
            f_vec = list(rec["p_vec"]) + [
                sanitize_valve_feature_value(name, f_map[name])
                for name in FOVEAL_CROSS_SCALE_FEATURES
            ]
            w_logit, _a_logit, g_logit = self._cascade_valve.foveal_valve.forward_logits(f_vec)
            p_write = sigmoid(w_logit)
            self._last_step_g_probs.append(sigmoid(g_logit))
            if self._stochastic:
                assert self._rng is not None
                latched = self._rng.random() < p_write
            else:
                latched = p_write >= self._write_threshold

            foveal_records.append(
                (
                    idx,
                    {
                        "f_vec": f_vec,
                        "f_map": f_map,
                        "w_logit": float(w_logit),
                        "p_write": float(p_write),
                        "latched": bool(latched),
                        "fov_res": fov_res,
                    },
                )
            )

        # Apply per-step stochastic safety cap on final write latches
        if self._stochastic and self._max_latched_per_rollout is not None:
            latched_pos = [pos for pos, (_idx, frec) in enumerate(foveal_records) if frec["latched"]]
            if len(latched_pos) > self._max_latched_per_rollout:
                latched_pos.sort(
                    key=lambda pos: (foveal_records[pos][1]["p_write"], -pos),
                    reverse=True,
                )
                keep = set(latched_pos[: self._max_latched_per_rollout])
                for pos in latched_pos:
                    if pos not in keep:
                        foveal_records[pos][1]["latched"] = False

        # Record exact foveal write decisions aligned with post-cap actions
        foveal_by_idx: dict[int, dict[str, Any]] = {}
        for idx, frec in foveal_records:
            foveal_by_idx[idx] = frec
            if self._stochastic:
                sl = periph_records[idx]["sl"]
                act = 1 if frec["latched"] else 0
                self._foveal_decisions.append(
                    ValveDecision(
                        raw_features=tuple(float(v) for v in frec["f_vec"]),
                        head_index=0,
                        action=act,
                        old_logit=frec["w_logit"],
                        old_prob=frec["p_write"],
                        old_log_prob=bernoulli_log_prob(frec["w_logit"], act),
                        step_index=int(sl.step_index),
                        line_index=int(sl.line_index),
                    )
                )

        # Assemble final ScoredTraceLine list
        enriched: list[ScoredTraceLine] = []
        for idx, rec in enumerate(periph_records):
            sl = rec["sl"]
            frec = foveal_by_idx.get(idx)
            if frec is not None:
                merged_feats = {**rec["intra"], **frec["f_map"], "p_zoom": rec["p_zoom"]}
                latched = bool(frec["latched"])
                g_score = float(frec["p_write"])
            else:
                merged_feats = {**rec["intra"], "p_zoom": rec["p_zoom"]} if rec["valid"] else None
                latched = False
                g_score = 0.0
            enriched.append(
                ScoredTraceLine(
                    line_index=sl.line_index,
                    step_index=sl.step_index,
                    text=sl.text,
                    mean_nll=sl.mean_nll,
                    max_nll=sl.max_nll,
                    num_tokens=sl.num_tokens,
                    truncated=sl.truncated,
                    lh_score=float(rec["lh"]),
                    latched=latched,
                    token_nlls=sl.token_nlls,
                    spectral_features=merged_feats,
                    gate_score=g_score,
                )
            )

        return enriched, StepCascadeTelemetry(
            periph_lines_seen=sum(1 for rec in periph_records if rec["valid"]),
            foveal_lines_scored=int(step_foveal_scored),
            foveal_prefill_tokens=int(step_foveal_prefill),
            foveal_crop_hits=int(step_crop_hits),
            foveal_wall_seconds=float(foveal_wall),
            anchor_built=bool(self._foveal_scorer.anchor_built),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "foveal_cascade_gate_v1",
            "periph_model": self._periph_model,
            "foveal_model": self._foveal_model,
            "protocol": self._protocol,
            "zoom_threshold": float(self._zoom_threshold),
            "write_threshold": float(self._write_threshold),
            "eps": float(self._periph_lh_gate.eps),
            "ema_alpha": float(self._periph_lh_gate.ema_alpha),
            "window": int(self._window),
            "k_anchor": int(self._k_anchor),
            "include_prev_context_line": bool(self._include_prev_context_line),
            "training_seeds": list(self._training_seeds),
            "unsupervised_scaler_seeds": list(self._scaler_seeds),
            "periph_prior": self._periph_lh_gate.prior.to_dict(),
            "four_b_prior": self._four_b_prior.to_dict() if self._four_b_prior is not None else None,
            "cascade_valve": self._cascade_valve.to_dict(),
        }

    def save_json(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), sort_keys=True, indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def load_json(
        cls,
        path: Path | str,
        *,
        foveal_scorer: AnchorFovealScorer,
    ) -> FovealCascadeGate:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            periph_prior=PositionalPrior.from_dict(data["periph_prior"]),
            foveal_scorer=foveal_scorer,
            cascade_valve=FovealCascadeSynapticValve.from_dict(data["cascade_valve"]),
            four_b_prior=(
                PositionalPrior.from_dict(data["four_b_prior"])
                if data.get("four_b_prior") is not None
                else None
            ),
            zoom_threshold=float(data.get("zoom_threshold", 0.5)),
            write_threshold=float(data.get("write_threshold", 0.5)),
            eps=float(data.get("eps", 0.50)),
            ema_alpha=float(data.get("ema_alpha", 0.20)),
            window=int(data.get("window", 8)),
            k_anchor=int(data.get("k_anchor", 6)),
            include_prev_context_line=bool(data.get("include_prev_context_line", True)),
            training_seeds=data.get("training_seeds", ()),
            unsupervised_scaler_seeds=data.get("unsupervised_scaler_seeds", ()),
            periph_model=str(data.get("periph_model", "Qwen/Qwen3-0.6B")),
            foveal_model=str(data.get("foveal_model", "Qwen/Qwen3-4B")),
            protocol=str(data.get("protocol", "exp21b_foveal_cascade_rlvr")),
        )


class FovealCascadeAgentBackend(AgentBackend):
    """`AgentBackend` wiring `0.6B` Peripheral Scorer -> `4B` Anchor Foveal Gate -> `4B` LoRA Cortex.

    Logs exact 3-way CUDA-synchronized latency breakdown (`periph_sensor_wall_seconds`,
    `foveal_zoom_wall_seconds`, `policy_wall_seconds`) and foveal token/zoom telemetry in
    `backend_meta` while keeping the downstream policy prompt identical to `A4LatchAgentBackend`.
    """

    def __init__(
        self,
        *,
        periph_scorer: OnlineTraceScorer,
        cascade_gate: FovealCascadeGate,
        generator: PolicyGenerator,
        mode: str = "latched_trace",
        latch: WorkingMemoryLatch | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_history_turns: int = 12,
        name: str | None = None,
    ) -> None:
        self._periph_scorer = periph_scorer
        self._cascade_gate = cascade_gate
        self._generator = generator
        self._mode: A4Mode = validate_a4_mode(mode)
        self._latch = latch if latch is not None else WorkingMemoryLatch()
        self._system_prompt = system_prompt
        self._max_history_turns = int(max_history_turns)
        self._name = (
            name.strip()
            if isinstance(name, str) and name.strip()
            else f"a4_cascade_{self._mode}:{self._periph_scorer.model_name}->{self._generator.model_name}"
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
    def latch(self) -> WorkingMemoryLatch:
        return self._latch

    @property
    def cascade_gate(self) -> FovealCascadeGate:
        return self._cascade_gate

    def reset(self, prior: PositionalPrior | None = None) -> None:
        self._periph_scorer.reset_episode()
        self._cascade_gate.reset(prior=prior)
        self._latch.reset()
        self._generator.reset()
        self._history = []
        self._raw_trace_cursor = 0
        self._task_block = None
        self._pending_action = None
        self._last_step_metadata = None
        self._last_user_prompt = ""

    def get_last_step_metadata(self) -> dict[str, Any] | None:
        return dict(self._last_step_metadata) if self._last_step_metadata is not None else None

    def select_action(self, observation: ObservationView) -> AgentAction:
        if observation.step_index == 0 and observation.last_command is None and self._pending_action is not None:
            self.reset()

        if observation.step_index > 0 and self._pending_action is not None:
            self._latch.record_action_outcome(
                step_index=observation.step_index,
                action=self._pending_action,
                exit_code=observation.last_exit_code,
                turn_snapshot=observation.turn_snapshot,
            )

        if self._task_block is None:
            self._task_block = extract_task_block(observation)

        total_raw_lines = len(observation.raw_micro_trace)
        if total_raw_lines < self._raw_trace_cursor:
            self._raw_trace_cursor = 0

        # 1. Peripheral 0.6B streaming prefill (CUDA-synchronized)
        _cuda_sync_if_available()
        t_periph_start = time.perf_counter()
        batch = self._periph_scorer.score_new_lines(
            task_block=self._task_block,
            cumulative_lines=observation.raw_micro_trace,
            start_line_index=self._raw_trace_cursor,
            step_index=observation.step_index,
        )
        _cuda_sync_if_available()
        periph_scorer_wall = max(0.0, time.perf_counter() - t_periph_start)
        self._raw_trace_cursor = total_raw_lines

        # 2. Peripheral zoom gate -> anchor-cached 4B foveal verifier -> write latch
        _cuda_sync_if_available()
        t_gate_start = time.perf_counter()
        scored_lines, casc_tel = self._cascade_gate.score_step_lines_cascade(
            task_block=self._task_block,
            cumulative_lines=observation.raw_micro_trace,
            scored_lines=batch.scored_lines,
        )
        newly_latched = self._latch.ingest_scored_lines(
            step_index=observation.step_index,
            scored_lines=scored_lines,
        )
        _cuda_sync_if_available()
        gate_total_wall = max(0.0, time.perf_counter() - t_gate_start)

        foveal_wall = min(gate_total_wall, float(casc_tel.foveal_wall_seconds))
        periph_wall = periph_scorer_wall + max(0.0, gate_total_wall - foveal_wall)
        total_sensor_wall = periph_wall + foveal_wall

        max_step_lh = max((sl.lh_score for sl in scored_lines), default=0.0)
        max_step_gate_score = max(
            (sl.gate_score if sl.gate_score is not None else 0.0 for sl in scored_lines),
            default=0.0,
        )
        step_truncated = bool(batch.seq_truncated or batch.truncated_lines > 0)

        # 3. Compressed A4 prompt -> 4B LoRA cortex
        user_prompt = format_a4_observation_prompt(observation, self._latch, mode=self._mode)
        self._last_user_prompt = user_prompt
        messages: list[dict[str, str]] = [
            {"role": "system", "content": self._system_prompt},
            *self._history,
            {"role": "user", "content": user_prompt},
        ]

        _cuda_sync_if_available()
        t_pol_start = time.perf_counter()
        gen = self._generator.generate(
            messages=messages,
            available_commands=observation.available_commands,
        )
        _cuda_sync_if_available()
        policy_wall = max(0.0, time.perf_counter() - t_pol_start)

        action = AgentAction(
            command=gen.action.command,
            horizon=gen.action.horizon,
            args=gen.action.args,
            rationale=gen.action.rationale,
            estimated_tokens=max(0, int(gen.total_tokens)),
            surprise_score=float(max_step_lh),
            logprobs_summary=gen.action.logprobs_summary,
        )

        if self._max_history_turns > 0:
            compact_assistant = strip_think_blocks(gen.raw_text) or action.to_json()
            self._history.append(
                {"role": "user", "content": format_history_turn_summary(observation)}
            )
            self._history.append({"role": "assistant", "content": compact_assistant})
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
                "sensor_wall_seconds": float(total_sensor_wall),
                "periph_sensor_wall_seconds": float(periph_wall),
                "foveal_zoom_wall_seconds": float(foveal_wall),
                "policy_wall_seconds": float(policy_wall),
            },
            "sensor": {
                "gate_type": "foveal_cascade",
                "sensor_model": self._periph_scorer.model_name,
                "foveal_model": self._cascade_gate.foveal_scorer.model_name,
                "new_lines": len(scored_lines),
                "newly_latched": len(newly_latched),
                "max_step_lh": round(float(max_step_lh), 6),
                "max_step_gate_score": round(float(max_step_gate_score), 6),
                "max_step_g_prob": round(float(self._cascade_gate.max_last_step_g_prob), 6),
                "episode_tokens": int(batch.episode_tokens),
                "prefill_tokens": int(batch.effective_prefill_tokens),
                "kv_cache_hit": bool(batch.kv_cache_hit),
                "seq_truncated": bool(batch.seq_truncated),
                "truncated_lines": int(batch.truncated_lines),
                "step_truncated": step_truncated,
                "threshold": float(self._cascade_gate.threshold),
                "wall_seconds": float(total_sensor_wall),
            },
            "cascade": {
                "periph_lines_seen": int(casc_tel.periph_lines_seen),
                "foveal_lines_scored": int(casc_tel.foveal_lines_scored),
                "foveal_prefill_tokens": int(casc_tel.foveal_prefill_tokens),
                "foveal_crop_hits": int(casc_tel.foveal_crop_hits),
                "foveal_wall_seconds": float(foveal_wall),
                "anchor_built": bool(casc_tel.anchor_built),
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


# ---------------------------------------------------------------------------
# Joint Label-Free Cascade GRPO Update (R5-Safe + Calibration Addendum)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CascadeGRPORollout:
    """Strictly label-free cascade rollout record (zero regime/causal/confounder access)."""

    reward: float
    periph_decisions: tuple[ValveDecision, ...]
    foveal_decisions: tuple[ValveDecision, ...]
    retention_rate: float
    balanced_retention: float
    zoom_rate: float
    balanced_zoom: float
    total_lines_seen: int
    env_reward: float
    passed: bool


def cascade_grpo_update_from_groups(
    cascade_valve: FovealCascadeSynapticValve,
    periph_optimizer: ValveAdamW,
    foveal_optimizer: ValveAdamW,
    groups: Sequence[Sequence[CascadeGRPORollout]],
    *,
    clip_eps: float = 0.2,
    beta_ent: float = 0.03,
    lambda_ret_rb: float = 0.0,
    lambda_zoom_rb: float = 0.0,
    min_ret_denom: int = 100,
    ppo_epochs: int = 4,
    lr_override: float | None = None,
    min_entropy: float = 0.08,
    entropy_boost_factor: float = 3.0,
) -> dict[str, float]:
    """Perform joint clipped GRPO on both `periph_valve` (zoom) and `foveal_valve` (write).

    Implements all 3 Exp 2.1 Calibration Addendum upgrades strictly under R5:
      1. Length-balanced sparsity denominator `max(total_lines, min_ret_denom)` in RB gradients.
      2. Unconditional mild entropy floor (`min_entropy=0.08` active across ALL epochs).
      3. Separate Rao-Blackwellized zoom compute tax (`lambda_zoom_rb`) on `periph_valve` and
         expected retention tax (`lambda_ret_rb`) on `foveal_valve`.
    """
    p_ent_sum = 0.0
    p_ent_cnt = 0
    f_ent_sum = 0.0
    f_ent_cnt = 0
    for grp in groups:
        for ro in grp:
            for d in ro.periph_decisions:
                p_ent_sum += bernoulli_entropy(d.old_logit)
                p_ent_cnt += 1
            for d in ro.foveal_decisions:
                f_ent_sum += bernoulli_entropy(d.old_logit)
                f_ent_cnt += 1
    pre_p_ent = (p_ent_sum / p_ent_cnt) if p_ent_cnt > 0 else 0.0
    pre_f_ent = (f_ent_sum / f_ent_cnt) if f_ent_cnt > 0 else 0.0

    # Calibration Addendum #2: Unconditional mild entropy floor across ALL epochs!
    p_ent_boost = bool(min_entropy > 0.0 and p_ent_cnt > 0 and pre_p_ent < float(min_entropy))
    f_ent_boost = bool(min_entropy > 0.0 and f_ent_cnt > 0 and pre_f_ent < float(min_entropy))
    eff_beta_p = float(beta_ent) * (float(entropy_boost_factor) if p_ent_boost else 1.0)
    eff_beta_f = float(beta_ent) * (float(entropy_boost_factor) if f_ent_boost else 1.0)

    active_groups: list[tuple[list[float], Sequence[CascadeGRPORollout]]] = []
    for grp in groups:
        if len(grp) < 2:
            continue
        rewards = [float(r.reward) for r in grp]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(max(0.0, var_r))
        if std_r < 1e-8:
            if (
                lambda_ret_rb <= 0.0
                and lambda_zoom_rb <= 0.0
                and not (p_ent_boost or f_ent_boost)
            ):
                continue
            advs = [0.0 for _ in rewards]
        else:
            advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
        active_groups.append((advs, grp))

    if not active_groups:
        return {
            "active_groups": 0.0,
            "mean_periph_entropy": float(pre_p_ent),
            "mean_foveal_entropy": float(pre_f_ent),
            "mean_entropy": float(0.5 * (pre_p_ent + pre_f_ent)),
            "periph_ent_boost": 1.0 if p_ent_boost else 0.0,
            "foveal_ent_boost": 1.0 if f_ent_boost else 0.0,
            "mean_grad_norm": 0.0,
        }

    n_active = len(active_groups)
    n_ppo = max(1, int(ppo_epochs))
    rb_scale = min(1.0, 2.0 / float(n_ppo))
    denom_floor = max(1, int(min_ret_denom))

    tot_p_ent = 0.0
    tot_p_dec = 0
    tot_f_ent = 0.0
    tot_f_dec = 0
    tot_gn = 0.0

    for _ in range(n_ppo):
        p_grads = cascade_valve.periph_valve.zero_grads()
        f_grads = cascade_valve.foveal_valve.zero_grads()
        for advs, grp in active_groups:
            g_size = len(grp)
            for adv, ro in zip(advs, grp):
                line_denom = float(max(ro.total_lines_seen, denom_floor))

                # Stage 1: Peripheral zoom decisions
                n_p = len(ro.periph_decisions)
                if n_p > 0:
                    w_pg = 1.0 / float(n_active * g_size * math.sqrt(n_p))
                    w_ent = 1.0 / float(n_active * g_size * line_denom)
                    w_tax = 1.0 / float(n_active * g_size * line_denom)
                    for dec in ro.periph_decisions:
                        logits, cache = cascade_valve.periph_valve.forward_with_cache(dec.raw_features)
                        z = logits[0]
                        p = sigmoid(z)
                        log_p = bernoulli_log_prob(z, dec.action)
                        ratio = math.exp(max(-20.0, min(20.0, log_p - dec.old_log_prob)))
                        unclipped = (
                            (adv >= 0.0 and ratio <= 1.0 + clip_eps)
                            or (adv < 0.0 and ratio >= 1.0 - clip_eps)
                        )
                        d_pg = (-ratio * adv * (float(dec.action) - p)) if unclipped else 0.0
                        d_ent = -eff_beta_p * bernoulli_entropy_grad(z)
                        d_zoom = (
                            rb_scale * float(lambda_zoom_rb) * p * (1.0 - p)
                            if lambda_zoom_rb > 0.0
                            else 0.0
                        )
                        dz = w_pg * d_pg + w_ent * d_ent + w_tax * d_zoom
                        cascade_valve.periph_valve.accumulate_backward(cache, (dz, 0.0, 0.0), p_grads)
                        tot_p_ent += bernoulli_entropy(z)
                        tot_p_dec += 1

                # Stage 2: Foveal write decisions (on zoomed candidates)
                n_f = len(ro.foveal_decisions)
                if n_f > 0:
                    w_pg = 1.0 / float(n_active * g_size * math.sqrt(n_f))
                    w_ent = 1.0 / float(n_active * g_size * line_denom)
                    w_ret = 1.0 / float(n_active * g_size * line_denom)
                    for dec in ro.foveal_decisions:
                        logits, cache = cascade_valve.foveal_valve.forward_with_cache(dec.raw_features)
                        z = logits[0]
                        p = sigmoid(z)
                        log_p = bernoulli_log_prob(z, dec.action)
                        ratio = math.exp(max(-20.0, min(20.0, log_p - dec.old_log_prob)))
                        unclipped = (
                            (adv >= 0.0 and ratio <= 1.0 + clip_eps)
                            or (adv < 0.0 and ratio >= 1.0 - clip_eps)
                        )
                        d_pg = (-ratio * adv * (float(dec.action) - p)) if unclipped else 0.0
                        d_ent = -eff_beta_f * bernoulli_entropy_grad(z)
                        d_ret = (
                            rb_scale * float(lambda_ret_rb) * p * (1.0 - p)
                            if lambda_ret_rb > 0.0
                            else 0.0
                        )
                        dz = w_pg * d_pg + w_ent * d_ent + w_ret * d_ret
                        cascade_valve.foveal_valve.accumulate_backward(cache, (dz, 0.0, 0.0), f_grads)
                        tot_f_ent += bernoulli_entropy(z)
                        tot_f_dec += 1

        gn_p = periph_optimizer.step(p_grads, lr_override=lr_override)
        gn_f = foveal_optimizer.step(f_grads, lr_override=lr_override)
        tot_gn += math.sqrt(gn_p * gn_p + gn_f * gn_f)

    mean_p_ent = (tot_p_ent / tot_p_dec) if tot_p_dec > 0 else pre_p_ent
    mean_f_ent = (tot_f_ent / tot_f_dec) if tot_f_dec > 0 else pre_f_ent
    return {
        "active_groups": float(n_active),
        "mean_periph_entropy": float(mean_p_ent),
        "mean_foveal_entropy": float(mean_f_ent),
        "mean_entropy": float(0.5 * (mean_p_ent + mean_f_ent)),
        "periph_ent_boost": 1.0 if p_ent_boost else 0.0,
        "foveal_ent_boost": 1.0 if f_ent_boost else 0.0,
        "mean_grad_norm": float(tot_gn / n_ppo),
    }


__all__ = [
    "AnchorFovealScorer",
    "CASCADE_FEATURE_NAMES",
    "CascadeGRPORollout",
    "DEFAULT_FOVEAL_HIDDEN_DIMS",
    "DEFAULT_PERIPH_HIDDEN_DIMS",
    "FOVEAL_CROSS_SCALE_FEATURES",
    "FovealCascadeAgentBackend",
    "FovealCascadeGate",
    "FovealCascadeSynapticValve",
    "FovealScoreResult",
    "HFAnchorFovealScorer",
    "MemoizedAnchorFovealScorer",
    "MockAnchorFovealScorer",
    "PERIPHERAL_FEATURE_NAMES",
    "StepCascadeTelemetry",
    "cascade_grpo_update_from_groups",
    "verify_anchor_cache_parity",
]
