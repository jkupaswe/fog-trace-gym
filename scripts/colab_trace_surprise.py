#!/usr/bin/env python3
"""Colab Experiment 1: Zero-Training Prompt-Side Incoming Trace Surprise Evaluator.

Evaluates whether a single forward pass over incoming A2 `[RAW_MICRO_TRACE]` lines
(computing exact per-line token NLL via tokenizer offset alignment) separates causal
fog events from unlabeled infrastructure distractors — and compares 4 gate scorers
side-by-side:

1. `static_mean_nll`      — raw per-line mean token NLL
2. `static_max_nll`       — raw per-line peak token NLL
3. `naive_1step_delta`    — unnormalized 1-line jump in peak line NLL
4. `lhopital_diff_ratio`  — strictly causal regularized EMA differential ratio
                            `max(0, mean_nll - causal_ema) / sqrt(causal_mad^2 + eps^2)`
                            computed exclusively from prior line-level NLLs

Usage (Colab GPU):
    python3 scripts/colab_trace_surprise.py \
        --backend hf --model Qwen/Qwen3-4B \
        --episodes 40 --clear-ratio 0.5 --snr 0.50,0.80,0.95 --seed-start 3000 \
        --compare-output-entropy-jsonl runs/base40_qwen4_a2/trajectories.jsonl \
        --output-dir runs/colab_exp1_qwen3_4b

Usage (Local CPU mock smoke test, zero GPU / HF dependencies):
    python3 scripts/colab_trace_surprise.py \
        --backend mock --episodes 40 --clear-ratio 0.5 --snr 0.50,0.80,0.95 --seed-start 3000 \
        --output-dir runs/colab_exp1_mock
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

# Allow direct invocation as `python3 scripts/colab_trace_surprise.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    EpisodeConfig,
    EpisodeRegime,
    NOISE_EVENT_KINDS,
    ObservationArm,
    TraceEvent,
)
from fog_gym.env import FogRepoEnv
from fog_gym.runner.harness import build_balanced_schedule
from fog_gym.telemetry.views import format_daemon_log_line

_TRACE_HEADER: str = "[RAW_MICRO_TRACE]\n"
_TOKEN_SPAN_RE = re.compile(r"\S+")
_FOG_ARCHETYPE_SHORT: tuple[tuple[str, str], ...] = (
    ("config_precedence_inversion", "config"),
    ("lock_expiration_silent_fail", "lock"),
    ("concurrent_worker_mutation", "worker"),
    ("misleading_truncated_error", "diag"),
)


@dataclass(frozen=True)
class TraceLineSample:
    """Single emitted A2 trace line with ground-truth causal/distractor labels."""

    episode_seed: int
    regime: str
    archetype: str
    snr: float
    step_index: int
    seq: int
    subsystem: str
    kind: str
    is_causal: bool
    is_distractor: bool
    text: str
    char_start: int
    char_end: int


@dataclass(frozen=True)
class EpisodeTraceRollout:
    """Deterministic `stage_release -> inspect_status` A2 rollout for one episode."""

    config: EpisodeConfig
    full_text: str
    lines: tuple[TraceLineSample, ...]


@dataclass(frozen=True)
class ScoredLine:
    """Per-line prompt-side token NLL statistics aligned back to a `TraceLineSample`."""

    sample: TraceLineSample
    mean_nll: float
    max_nll: float
    num_tokens: int
    truncated: bool = False


def _is_distractor_event(event: TraceEvent) -> bool:
    """Identify unlabeled Clear/Foggy infrastructure distractor noise events."""
    if event.kind not in NOISE_EVENT_KINDS:
        return False
    p = event.payload
    return bool(
        p.get("status_code") == 429
        or p.get("gc_pressure") == "high"
        or p.get("backpressure") == "burst_drain"
        or (
            float(p.get("cpu_pct", 0.0) or 0.0) >= 88.0
            and float(p.get("p95_latency_ms", 0.0) or 0.0) >= 260.0
        )
    )


def generate_episode_trace_rollout(config: EpisodeConfig) -> EpisodeTraceRollout:
    """Deterministically roll out `stage_release -> inspect_status` on `FogRepoEnv(arm=A2)`.

    This fires both reset-time fog (`config_precedence_inversion`,
    `misleading_truncated_error`) and mid-episode fog (`lock_expiration_silent_fail`,
    `concurrent_worker_mutation`) identically across local CPU and Colab GPU.
    """
    a2_cfg = EpisodeConfig(
        seed=config.seed,
        regime=config.regime,
        archetype=config.archetype,
        snr_noise_ratio=config.snr_noise_ratio,
        max_steps=config.max_steps,
        skill_staleness_rate=0.0,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        mutation_tick=config.mutation_tick,
        lock_ttl_ticks=config.lock_ttl_ticks,
    )
    with FogRepoEnv() as env:
        obs = env.reset(config=a2_cfg)
        for cmd in (ActionCommand.STAGE_RELEASE, ActionCommand.INSPECT_STATUS):
            if obs.done:
                break
            obs, _rew, _done, _info = env.step(
                AgentAction(command=cmd, horizon=ActionHorizon.MACRO_COMMIT)
            )
        traj = env.export_trajectory_dict(policy_name="trace_surprise_probe")

    events: list[TraceEvent] = [TraceEvent.from_dict(d) for d in traj.get("reset_events", ())]
    for step_dict in traj.get("steps", ()):
        for d in step_dict.get("emitted_events", ()):
            events.append(TraceEvent.from_dict(d))

    parts: list[str] = [_TRACE_HEADER]
    cursor = len(_TRACE_HEADER)
    samples: list[TraceLineSample] = []
    for idx, evt in enumerate(events):
        line_text = format_daemon_log_line(evt)
        if idx > 0:
            parts.append("\n")
            cursor += 1
        char_start = cursor
        char_end = cursor + len(line_text)
        parts.append(line_text)
        cursor = char_end
        samples.append(
            TraceLineSample(
                episode_seed=a2_cfg.seed,
                regime=a2_cfg.regime.value,
                archetype=a2_cfg.archetype.value,
                snr=a2_cfg.snr_noise_ratio,
                step_index=evt.step_index,
                seq=evt.seq,
                subsystem=evt.subsystem,
                kind=evt.kind.value,
                is_causal=evt.kind not in NOISE_EVENT_KINDS,
                is_distractor=_is_distractor_event(evt),
                text=line_text,
                char_start=char_start,
                char_end=char_end,
            )
        )

    return EpisodeTraceRollout(
        config=a2_cfg,
        full_text="".join(parts),
        lines=tuple(samples),
    )


def align_token_nlls_to_line_spans(
    token_nlls: Sequence[float],
    offset_mapping: Sequence[tuple[int, int]],
    line_spans: Sequence[tuple[int, int]],
    *,
    seq_truncated: bool = False,
) -> list[tuple[float, float, int, bool]]:
    """Align autoregressive per-token NLLs back to exact line character spans.

    Args:
        token_nlls: Length `L - 1` sequence where `token_nlls[i]` is the NLL of
            token `i + 1` predicted from context `0..i` (standard shifted causal LM).
            Alternatively, if `len(token_nlls) == len(offset_mapping)`, index `j`
            corresponds directly to `offset_mapping[j]` (with `j == 0` ignored if NaN).
        offset_mapping: Length `L` sequence of `(char_start, char_end)` spans for
            every token produced by the tokenizer (`return_offsets_mapping=True`).
            Special tokens (BOS/EOS/PAD) with `(0, 0)` or `t_end <= t_start` are ignored.
        line_spans: Sequence of `(line_start, line_end)` character offsets in the
            exact string tokenized.
        seq_truncated: When `True`, indicates the tokenizer truncated the input
            before the end of the text; any line whose `line_end` extends past the
            last covered character offset is marked `truncated=True` rather than
            silently scoring a half-clipped prefix.

    Returns:
        List of `(mean_nll, max_nll, num_tokens, truncated)` tuples matching `line_spans`.
    """
    n_offsets = len(offset_mapping)
    if len(token_nlls) == max(0, n_offsets - 1) and n_offsets > 0:
        # Shifted autoregressive alignment: token_nlls[k] scores token index k + 1
        aligned_pairs: list[tuple[int, int, float]] = []
        for k, nll in enumerate(token_nlls):
            t_start, t_end = offset_mapping[k + 1]
            if t_end > t_start and math.isfinite(float(nll)):
                aligned_pairs.append((int(t_start), int(t_end), float(nll)))
    elif len(token_nlls) == n_offsets:
        aligned_pairs = []
        for (t_start, t_end), nll in zip(offset_mapping, token_nlls):
            if t_end > t_start and math.isfinite(float(nll)):
                aligned_pairs.append((int(t_start), int(t_end), float(nll)))
    else:
        raise ValueError(
            f"Incompatible lengths: len(token_nlls)={len(token_nlls)}, "
            f"len(offset_mapping)={len(offset_mapping)}"
        )

    # Ensure monotonic char-start ordering even if a tokenizer emits special/reordered offsets
    aligned_pairs.sort(key=lambda item: (item[0], item[1]))
    max_covered_char = max((e for _, e in offset_mapping if e > 0), default=0)

    results: list[tuple[float, float, int, bool]] = []
    n_tok = len(aligned_pairs)
    tok_ptr = 0
    for l_start, l_end in line_spans:
        # If sequence was truncated mid-line (or before this line), do not score a partial clip
        if seq_truncated and l_end > max_covered_char:
            results.append((0.0, 0.0, 0, True))
            continue

        # Advance pointer past tokens strictly preceding this line
        while tok_ptr < n_tok and aligned_pairs[tok_ptr][1] <= l_start:
            tok_ptr += 1
        vals: list[float] = []
        scan = tok_ptr
        while scan < n_tok and aligned_pairs[scan][0] < l_end:
            if aligned_pairs[scan][1] > l_start:
                vals.append(aligned_pairs[scan][2])
            scan += 1
        if vals:
            results.append((sum(vals) / len(vals), max(vals), len(vals), False))
        else:
            results.append((0.0, 0.0, 0, True))
    return results


class MockTraceNLLScorer:
    """Fast deterministic CPU token-NLL simulator exercising the exact alignment pipeline."""

    def __init__(self, *, max_seq_len: int = 8192) -> None:
        self._max_seq_len = int(max_seq_len)

    def score_episode(self, rollout: EpisodeTraceRollout) -> list[ScoredLine]:
        full_text = rollout.full_text
        # Build realistic non-empty token spans across the exact full_text string
        full_offsets: list[tuple[int, int]] = [
            (m.start(), m.end()) for m in _TOKEN_SPAN_RE.finditer(full_text)
        ]
        seq_truncated = len(full_offsets) > self._max_seq_len
        offset_mapping = full_offsets[: self._max_seq_len]
        if len(offset_mapping) < 2:
            return [
                ScoredLine(sample=ln, mean_nll=0.0, max_nll=0.0, num_tokens=0, truncated=True)
                for ln in rollout.lines
            ]

        # Precompute line index lookup per token for deterministic synthetic token NLLs
        line_spans = [(ln.char_start, ln.char_end) for ln in rollout.lines]
        rng = random.Random(
            hashlib.sha256(
                f"mock-trace-nll:{rollout.config.seed}:{rollout.config.archetype.value}".encode("utf-8")
            ).digest()
        )

        # Assign synthetic token NLLs for tokens 1..L-1 (shifted autoregressive format):
        # - Routine noise lines: low baseline NLL (mean ~1.0, max ~2.1)
        # - Unlabeled distractor noise lines: sharp peak NLL spike (mean ~2.4, max ~5.4)
        #   so static NLL and naive 1-step delta get fooled by distractors
        # - Causal fog lines: elevated mean & max NLL on sparse operational subsystems
        #   (mean ~2.9, max ~5.2) cleanly separated by lhopital_diff_ratio
        line_ptr = 0
        n_lines = len(rollout.lines)
        token_nlls: list[float] = []
        for tok_idx in range(1, len(offset_mapping)):
            t_start, t_end = offset_mapping[tok_idx]
            while line_ptr < n_lines and rollout.lines[line_ptr].char_end <= t_start:
                line_ptr += 1
            sample: TraceLineSample | None = None
            if line_ptr < n_lines and rollout.lines[line_ptr].char_start < t_end:
                sample = rollout.lines[line_ptr]

            if sample is None:
                token_nlls.append(round(rng.uniform(0.6, 1.2), 4))
            elif sample.is_causal:
                # Novel operational state flip: sustained elevated surprise on sparse subsystem
                base = rng.uniform(2.25, 3.35)
                if rng.random() < 0.22:
                    base += rng.uniform(1.4, 2.3)
                token_nlls.append(round(base, 4))
            elif sample.is_distractor:
                # Unlabeled infra anomaly on recurring noise pool: overlapping elevated & spiky NLL
                base = rng.uniform(2.05, 3.15)
                if rng.random() < 0.30:
                    base += rng.uniform(2.2, 3.4)
                token_nlls.append(round(base, 4))
            else:
                base = rng.uniform(0.70, 1.35)
                if rng.random() < 0.12:
                    base += rng.uniform(0.5, 1.1)
                token_nlls.append(round(base, 4))

        aligned = align_token_nlls_to_line_spans(
            token_nlls,
            offset_mapping,
            line_spans,
            seq_truncated=seq_truncated,
        )
        return [
            ScoredLine(
                sample=ln,
                mean_nll=mean_nll,
                max_nll=max_nll,
                num_tokens=n_tok,
                truncated=trunc,
            )
            for ln, (mean_nll, max_nll, n_tok, trunc) in zip(rollout.lines, aligned)
        ]


class HFTraceNLLScorer:
    """HuggingFace single-forward-pass prompt-side token NLL scorer (Colab GPU ready)."""

    def __init__(self, model_id: str, *, max_seq_len: int = 8192, nll_chunk_size: int = 512) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError(
                "HuggingFace backend requires `torch` and `transformers`. "
                "Use `--backend mock` on local CPU."
            ) from exc

        self._torch = torch
        self._model_id = model_id
        self._max_seq_len = int(max_seq_len)
        self._nll_chunk_size = max(1, int(nll_chunk_size))
        self._tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        self._model.eval()

    def score_episode(self, rollout: EpisodeTraceRollout) -> list[ScoredLine]:  # pragma: no cover
        torch = self._torch
        enc = self._tokenizer(
            rollout.full_text,
            return_offsets_mapping=True,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_seq_len,
            add_special_tokens=True,
        )
        offsets_raw = enc.pop("offset_mapping")[0].tolist()
        offset_mapping = [(int(s), int(e)) for s, e in offsets_raw]
        max_covered_char = max((e for _, e in offset_mapping if e > 0), default=0)
        seq_truncated = max_covered_char < len(rollout.full_text.rstrip())

        device = next(self._model.parameters()).device
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        if input_ids.shape[1] < 2:
            token_nlls: list[float] = []
        else:
            with torch.inference_mode():
                outputs = self._model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
                logits_shifted = outputs.logits[0, :-1, :]
                targets = input_ids[0, 1:]
                # Chunked float32 cross-entropy avoids materializing a full-seq float32
                # [L, vocab_size] log_softmax tensor (~10 GB at 8192x152k on Qwen3).
                n_pred = int(targets.shape[0])
                token_nlls = []
                for start in range(0, n_pred, self._nll_chunk_size):
                    end = min(start + self._nll_chunk_size, n_pred)
                    chunk_nll = torch.nn.functional.cross_entropy(
                        logits_shifted[start:end].float(),
                        targets[start:end],
                        reduction="none",
                    )
                    token_nlls.extend(chunk_nll.detach().cpu().tolist())
                    del chunk_nll
            del outputs, logits_shifted, targets

        # Release GPU memory aggressively between episodes
        del input_ids, attention_mask, enc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        line_spans = [(ln.char_start, ln.char_end) for ln in rollout.lines]
        aligned = align_token_nlls_to_line_spans(
            token_nlls,
            offset_mapping,
            line_spans,
            seq_truncated=seq_truncated,
        )
        return [
            ScoredLine(
                sample=ln,
                mean_nll=mean_nll,
                max_nll=max_nll,
                num_tokens=n_tok,
                truncated=trunc,
            )
            for ln, (mean_nll, max_nll, n_tok, trunc) in zip(rollout.lines, aligned)
        ]


def _median(sorted_vals: Sequence[float]) -> float:
    """Exact median of a non-empty ascending sorted sequence."""
    n = len(sorted_vals)
    mid = n // 2
    if n % 2 == 1:
        return float(sorted_vals[mid])
    return 0.5 * (float(sorted_vals[mid - 1]) + float(sorted_vals[mid]))


def compute_gate_scores_for_episode(
    scored_lines: Sequence[ScoredLine],
    *,
    ema_alpha: float = 0.20,
    eps: float = 0.50,
    warmup_lines: int = 3,
) -> dict[str, list[float]]:
    """Compute per-line anomaly scores for all 4 prompt-side gate scorers.

    Leak-free & strictly online causal contract:
    - No gate scorer accesses `ScoredLine.sample` (zero use of `subsystem`,
      `step_index`, `archetype`, `regime`, `is_causal`, `is_distractor`, or text).
    - Scoring line `i` depends exclusively on `(mean_nll, max_nll, truncated)`
      for lines `0..i` (strictly causal; zero future-line or intra-batch lookahead).

    Gates:
    1. `static_mean_nll`: raw per-line mean token NLL.
    2. `static_max_nll`: raw per-line peak token NLL.
    3. `naive_1step_delta`: unnormalized 1-line jump `max(0, max_nll[i] - max_nll[i-1])`
       (`0.0` at cold start `i == 0`).
    4. `lhopital_diff_ratio`: strictly causal regularized differential ratio
       `max(0, mean_nll[i] - ref_mu) / sqrt(ref_mad^2 + eps^2)`, where
       `(ref_mu, ref_mad)` is the causal running median/MAD over strictly prior
       lines during warmup (`1 <= k < warmup_lines`) and a slow Winsorized EMA
       afterward (`0.0` at cold start `k == 0`).
    """
    n_lines = len(scored_lines)
    static_mean: list[float] = [0.0] * n_lines
    static_max: list[float] = [0.0] * n_lines
    naive_delta: list[float] = [0.0] * n_lines
    lhopital_ratio: list[float] = [0.0] * n_lines

    prev_max: float | None = None
    prior_x: list[float] = []
    ema_mu: float = 0.0
    ema_mad: float = 0.0

    for idx, sl in enumerate(scored_lines):
        if sl.truncated:
            continue

        x = float(sl.mean_nll)
        mx = float(sl.max_nll)
        static_mean[idx] = x
        static_max[idx] = mx

        # 3. Pure online causal 1-line jump in peak NLL
        if prev_max is not None:
            naive_delta[idx] = max(0.0, mx - prev_max)
        prev_max = mx

        # 4. Pure online causal regularized differential ratio on mean NLL
        k = len(prior_x)
        if k > 0:
            if k < warmup_lines:
                sx = sorted(prior_x)
                ref_mu = _median(sx)
                ref_mad = _median(sorted(abs(v - ref_mu) for v in sx))
            else:
                ref_mu = ema_mu
                ref_mad = ema_mad
            denom = math.sqrt(ref_mad * ref_mad + eps * eps)
            lhopital_ratio[idx] = max(0.0, x - ref_mu) / denom

        # Strictly causal state update AFTER scoring line `idx`
        prior_x.append(x)
        if len(prior_x) == warmup_lines:
            sx = sorted(prior_x)
            ema_mu = _median(sx)
            ema_mad = _median(sorted(abs(v - ema_mu) for v in sx))
        elif len(prior_x) > warmup_lines:
            scale = math.sqrt(ema_mad * ema_mad + eps * eps)
            # Winsorize outlier spikes when updating background baseline/dispersion
            x_bg = min(x, ema_mu + 2.0 * scale)
            err = abs(x_bg - ema_mu)
            ema_mu = ema_alpha * x_bg + (1.0 - ema_alpha) * ema_mu
            ema_mad = ema_alpha * err + (1.0 - ema_alpha) * ema_mad

    return {
        "static_mean_nll": static_mean,
        "static_max_nll": static_max,
        "naive_1step_delta": naive_delta,
        "lhopital_diff_ratio": lhopital_ratio,
    }


def compute_roc_auc(y_true: Sequence[bool | int], y_score: Sequence[float]) -> float:
    """Exact tie-aware ROC-AUC (Mann-Whitney U equivalence) in pure Python."""
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have equal length")
    pairs = [(float(s), 1 if y else 0) for y, s in zip(y_true, y_score)]
    n_pos = sum(y for _, y in pairs)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0

    # Assign average (midpoint) ranks in ascending score order (1-indexed)
    pairs.sort(key=lambda item: item[0])
    rank_sum_pos = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        pos_in_group = sum(pairs[k][1] for k in range(i, j))
        rank_sum_pos += pos_in_group * avg_rank
        i = j

    u_stat = rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)
    return float(u_stat / (n_pos * n_neg))


def compute_pr_auc(y_true: Sequence[bool | int], y_score: Sequence[float]) -> float:
    """Exact tie-aware Average Precision (PR-AUC) in pure Python."""
    if len(y_true) != len(y_score):
        raise ValueError("y_true and y_score must have equal length")
    pairs = [(float(s), 1 if y else 0) for y, s in zip(y_true, y_score)]
    n_pos = sum(y for _, y in pairs)
    if n_pos == 0:
        return 0.0

    pairs.sort(key=lambda item: item[0], reverse=True)
    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i + 1
        while j < n and pairs[j][0] == pairs[i][0]:
            j += 1
        for k in range(i, j):
            if pairs[k][1]:
                tp += 1
            else:
                fp += 1
        recall = tp / n_pos
        precision = tp / (tp + fp)
        ap += (recall - prev_recall) * precision
        prev_recall = recall
        i = j
    return float(ap)


def compute_episode_operating_metrics(
    ep_records: Sequence[Mapping[str, Any]],
    *,
    target_recall: float = 0.95,
) -> dict[str, Any]:
    """Compute episode-level ROC-AUC, Clear FPR @ target Foggy Recall, and per-archetype recall."""
    y_true = [bool(r["is_foggy"]) for r in ep_records]
    y_score = [float(r["score"]) for r in ep_records]
    ep_roc = compute_roc_auc(y_true, y_score)
    ep_pr = compute_pr_auc(y_true, y_score)

    foggy = [r for r in ep_records if r["is_foggy"]]
    clear = [r for r in ep_records if not r["is_foggy"]]
    if not foggy:
        return {
            "episode_roc_auc": ep_roc,
            "episode_pr_auc": ep_pr,
            "threshold_at_95_recall": 0.0,
            "achieved_foggy_recall": 0.0,
            "clear_fpr_at_95_recall": 0.0,
            "per_archetype_recall": {short: 0.0 for _, short in _FOG_ARCHETYPE_SHORT},
        }

    # Pick the highest threshold among foggy scores that achieves >= target_recall
    foggy_scores_desc = sorted((float(r["score"]) for r in foggy), reverse=True)
    needed_tp = min(len(foggy), max(1, math.ceil(target_recall * len(foggy))))
    threshold = foggy_scores_desc[needed_tp - 1]

    tp = sum(1 for r in foggy if float(r["score"]) >= threshold)
    fp = sum(1 for r in clear if float(r["score"]) >= threshold)
    achieved_recall = tp / len(foggy)
    clear_fpr = (fp / len(clear)) if clear else 0.0

    per_arch_recall: dict[str, float] = {}
    for arch_full, arch_short in _FOG_ARCHETYPE_SHORT:
        group = [r for r in foggy if r["archetype"] == arch_full]
        per_arch_recall[arch_short] = (
            sum(1 for r in group if float(r["score"]) >= threshold) / len(group) if group else 0.0
        )

    return {
        "episode_roc_auc": ep_roc,
        "episode_pr_auc": ep_pr,
        "threshold_at_95_recall": threshold,
        "achieved_foggy_recall": achieved_recall,
        "clear_fpr_at_95_recall": clear_fpr,
        "per_archetype_recall": per_arch_recall,
    }


def evaluate_output_entropy_baseline(
    jsonl_path: Path,
    *,
    allowed_seeds: set[int] | None = None,
) -> dict[str, Any]:
    """Compute step-level & episode-level ROC-AUC of output token entropy from a trajectories JSONL."""
    step_y: list[bool] = []
    step_ent: list[float] = []
    ep_records: list[dict[str, Any]] = []
    matched_seeds: list[int] = []

    with jsonl_path.open("r", encoding="utf-8") as fp:
        for raw_line in fp:
            stripped = raw_line.strip()
            if not stripped:
                continue
            ep = json.loads(stripped)
            summary = ep.get("episode_summary") or {}
            cfg = summary.get("config") or {}
            seed = int(cfg.get("seed", -1))
            if allowed_seeds is not None and seed not in allowed_seeds:
                continue
            matched_seeds.append(seed)
            is_foggy = cfg.get("regime") == EpisodeRegime.FOGGY.value
            arch = str(cfg.get("archetype", "none"))
            ents_in_ep: list[float] = []
            for st in ep.get("steps", ()):
                lps = (st.get("action") or {}).get("logprobs_summary")
                if isinstance(lps, Mapping) and lps.get("entropy") is not None:
                    ent_val = float(lps["entropy"])
                    if math.isfinite(ent_val):
                        step_y.append(bool(st.get("fog_active_before", False)))
                        step_ent.append(ent_val)
                        ents_in_ep.append(ent_val)
            if ents_in_ep:
                ep_records.append(
                    {
                        "seed": seed,
                        "is_foggy": is_foggy,
                        "archetype": arch,
                        "score": max(ents_in_ep),
                    }
                )

    ep_metrics = compute_episode_operating_metrics(ep_records) if ep_records else {}
    return {
        "source_jsonl": str(jsonl_path),
        "matched_episodes": len(matched_seeds),
        "scored_steps": len(step_ent),
        "step_roc_auc": compute_roc_auc(step_y, step_ent),
        "step_pr_auc": compute_pr_auc(step_y, step_ent),
        **ep_metrics,
    }


def run_trace_surprise_experiment(
    *,
    configs: Sequence[EpisodeConfig],
    backend: str = "mock",
    model_id: str = "Qwen/Qwen3-4B",
    max_seq_len: int = 8192,
    compare_output_entropy_jsonl: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Run prompt-side trace surprise evaluation across all 4 gate scorers."""
    t0 = time.perf_counter()
    if backend == "mock":
        scorer: Any = MockTraceNLLScorer(max_seq_len=max_seq_len)
        model_label = "mock-cpu"
    elif backend == "hf":
        scorer = HFTraceNLLScorer(model_id=model_id, max_seq_len=max_seq_len)
        model_label = model_id
    else:
        raise ValueError(f"Unsupported backend {backend!r}; expected 'hf' or 'mock'")

    gate_names = (
        "static_mean_nll",
        "static_max_nll",
        "naive_1step_delta",
        "lhopital_diff_ratio",
    )

    event_labels: list[bool] = []
    event_distractor_flags: list[bool] = []
    event_snrs: list[float] = []
    event_scores: dict[str, list[float]] = {g: [] for g in gate_names}
    ep_records_by_gate: dict[str, list[dict[str, Any]]] = {g: [] for g in gate_names}
    truncated_episodes = 0
    truncated_lines = 0
    truncated_causal_lines = 0
    total_lines = 0
    max_episode_chars = 0
    max_episode_tokens = 0

    for cfg in configs:
        rollout = generate_episode_trace_rollout(cfg)
        scored_lines = scorer.score_episode(rollout)
        gate_line_scores = compute_gate_scores_for_episode(scored_lines)

        ep_trunc = sum(1 for sl in scored_lines if sl.truncated)
        ep_trunc_causal = sum(1 for sl in scored_lines if sl.truncated and sl.sample.is_causal)
        if ep_trunc > 0:
            truncated_episodes += 1
        truncated_lines += ep_trunc
        truncated_causal_lines += ep_trunc_causal
        total_lines += len(scored_lines)
        max_episode_chars = max(max_episode_chars, len(rollout.full_text))
        max_episode_tokens = max(max_episode_tokens, sum(sl.num_tokens for sl in scored_lines))

        for sl in scored_lines:
            event_labels.append(sl.sample.is_causal)
            event_distractor_flags.append(sl.sample.is_distractor)
            event_snrs.append(cfg.snr_noise_ratio)

        for g in gate_names:
            g_scores = gate_line_scores[g]
            event_scores[g].extend(g_scores)
            ep_records_by_gate[g].append(
                {
                    "seed": cfg.seed,
                    "is_foggy": cfg.regime == EpisodeRegime.FOGGY,
                    "archetype": cfg.archetype.value,
                    "snr": cfg.snr_noise_ratio,
                    "score": max(g_scores) if g_scores else 0.0,
                }
            )

    # Compute overall, causal-vs-distractor, per-archetype, and per-SNR metrics per gate
    unique_snrs = sorted({cfg.snr_noise_ratio for cfg in configs})
    gates_report: dict[str, Any] = {}
    for g in gate_names:
        ev_roc = compute_roc_auc(event_labels, event_scores[g])
        ev_pr = compute_pr_auc(event_labels, event_scores[g])

        # Event-level ROC-AUC & PR-AUC restricted strictly to causal vs unlabeled distractors
        cvd_y = [
            y
            for y, is_d in zip(event_labels, event_distractor_flags)
            if y or is_d
        ]
        cvd_s = [
            s
            for y, is_d, s in zip(event_labels, event_distractor_flags, event_scores[g])
            if y or is_d
        ]
        cvd_roc = compute_roc_auc(cvd_y, cvd_s)
        cvd_pr = compute_pr_auc(cvd_y, cvd_s)

        ep_metrics = compute_episode_operating_metrics(ep_records_by_gate[g], target_recall=0.95)

        per_snr: dict[str, dict[str, float]] = {}
        for snr_val in unique_snrs:
            snr_key = f"{snr_val:.2f}"
            s_y = [y for y, s in zip(event_labels, event_snrs) if s == snr_val]
            s_sc = [sc for sc, s in zip(event_scores[g], event_snrs) if s == snr_val]
            s_eps = [r for r in ep_records_by_gate[g] if r["snr"] == snr_val]
            s_ep_m = compute_episode_operating_metrics(s_eps, target_recall=0.95)
            per_snr[snr_key] = {
                "event_roc_auc": compute_roc_auc(s_y, s_sc),
                "event_pr_auc": compute_pr_auc(s_y, s_sc),
                "clear_fpr_at_95_recall": float(s_ep_m["clear_fpr_at_95_recall"]),
            }

        gates_report[g] = {
            "event_roc_auc": ev_roc,
            "event_pr_auc": ev_pr,
            "causal_vs_distractor_roc_auc": cvd_roc,
            "causal_vs_distractor_pr_auc": cvd_pr,
            **ep_metrics,
            "per_snr": per_snr,
        }

    report: dict[str, Any] = {
        "backend": backend,
        "model": model_label,
        "max_seq_len": int(max_seq_len),
        "num_episodes": len(configs),
        "num_clear": sum(1 for c in configs if c.regime == EpisodeRegime.CLEAR),
        "num_foggy": sum(1 for c in configs if c.regime == EpisodeRegime.FOGGY),
        "total_trace_lines": total_lines,
        "total_causal_lines": sum(1 for y in event_labels if y),
        "total_distractor_lines": sum(1 for d in event_distractor_flags if d),
        "max_episode_chars": max_episode_chars,
        "max_episode_tokens": max_episode_tokens,
        "truncated_episodes": truncated_episodes,
        "truncated_lines": truncated_lines,
        "truncated_causal_lines": truncated_causal_lines,
        "elapsed_seconds": max(0.0, time.perf_counter() - t0),
        "gates": gates_report,
    }

    if compare_output_entropy_jsonl is not None:
        seed_set = {c.seed for c in configs}
        report["output_entropy_comparison"] = evaluate_output_entropy_baseline(
            compare_output_entropy_jsonl,
            allowed_seeds=seed_set,
        )

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        out_file = output_dir / "surprise_report.json"
        out_file.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        report["report_path"] = str(out_file)

    return report


def format_markdown_report(report: Mapping[str, Any]) -> str:
    """Format a publication-ready Markdown summary table for Experiment 1."""
    lines: list[str] = [
        f"### Prompt-Side Trace Surprise Report (`backend={report['backend']}`, `model={report['model']}`, "
        f"`episodes={report['num_episodes']}`, `lines={report['total_trace_lines']}`, "
        f"`causal={report['total_causal_lines']}`, `distractors={report['total_distractor_lines']}`, "
        f"`truncated_ep={report.get('truncated_episodes', 0)}`, `truncated_lines={report.get('truncated_lines', 0)}`)",
        "",
        "| Gate Scorer | Ev ROC-AUC | Ev PR-AUC | CvsD ROC-AUC | Ep ROC-AUC | Clear FPR@95%Rec | Arch Rec (`cfg/lock/wrk/diag`) | SNR ROC-AUC (`0.50/0.80/0.95`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    if report.get("truncated_episodes", 0) > 0:
        lines.insert(
            1,
            f"> WARNING: `{report['truncated_episodes']}` episode(s) truncated at "
            f"`max_seq_len={report.get('max_seq_len')}` (`truncated_lines={report.get('truncated_lines', 0)}`, "
            f"`truncated_causal_lines={report.get('truncated_causal_lines', 0)}`).",
        )
    for g_name, gm in report["gates"].items():
        arch = gm["per_archetype_recall"]
        arch_s = (
            f"{arch.get('config', 0.0) * 100:.0f}%/"
            f"{arch.get('lock', 0.0) * 100:.0f}%/"
            f"{arch.get('worker', 0.0) * 100:.0f}%/"
            f"{arch.get('diag', 0.0) * 100:.0f}%"
        )
        ps = gm["per_snr"]
        snr_s = "/".join(
            f"{ps[k]['event_roc_auc']:.3f}" if k in ps else "—"
            for k in ("0.50", "0.80", "0.95")
        )
        lines.append(
            f"| `{g_name}` | {gm['event_roc_auc']:.3f} | {gm['event_pr_auc']:.3f} | "
            f"{gm['causal_vs_distractor_roc_auc']:.3f} | {gm['episode_roc_auc']:.3f} | "
            f"{gm['clear_fpr_at_95_recall'] * 100:.1f}% | `{arch_s}` | `{snr_s}` |"
        )

    comp = report.get("output_entropy_comparison")
    if isinstance(comp, Mapping):
        lines.extend(
            [
                "",
                f"**A3 Output-Token Entropy Baseline** (`{comp['source_jsonl']}`, "
                f"matched={comp['matched_episodes']} ep, steps={comp['scored_steps']}): "
                f"Step ROC-AUC=`{comp['step_roc_auc']:.3f}`, Step PR-AUC=`{comp['step_pr_auc']:.3f}`, "
                f"Ep ROC-AUC=`{comp.get('episode_roc_auc', 0.0):.3f}`, "
                f"Clear FPR@95%Rec=`{comp.get('clear_fpr_at_95_recall', 0.0) * 100:.1f}%`",
            ]
        )

    return "\n".join(lines)


def _parse_snr_levels(raw: str) -> tuple[float, ...]:
    vals = [float(p.strip()) for p in raw.split(",") if p.strip()]
    if not vals:
        raise argparse.ArgumentTypeError("Must provide at least one SNR level")
    return tuple(vals)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Colab Experiment 1: Prompt-side incoming trace surprise evaluation.",
    )
    parser.add_argument("--backend", choices=("hf", "mock"), default="hf")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-4B")
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--clear-ratio", type=float, default=0.5)
    parser.add_argument("--snr", type=_parse_snr_levels, default=(0.50, 0.80, 0.95))
    parser.add_argument("--seed-start", type=int, default=3000)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--max-seq-len", type=int, default=8192)
    parser.add_argument("--compare-output-entropy-jsonl", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    configs = build_balanced_schedule(
        num_episodes=args.episodes,
        clear_ratio=args.clear_ratio,
        snr_levels=args.snr,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=args.seed_start,
        max_steps=args.max_steps,
    )
    report = run_trace_surprise_experiment(
        configs=configs,
        backend=args.backend,
        model_id=args.model,
        max_seq_len=args.max_seq_len,
        compare_output_entropy_jsonl=args.compare_output_entropy_jsonl,
        output_dir=args.output_dir,
    )
    print(format_markdown_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
