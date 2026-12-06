#!/usr/bin/env python3
"""Colab Experiment 1: Zero-Training Prompt-Side Incoming Trace Surprise Evaluator.

Evaluates whether a single forward pass over incoming A2 `[RAW_MICRO_TRACE]` lines
(computing exact per-line token NLL via tokenizer offset alignment) separates causal
fog events from unlabeled infrastructure distractors — and compares 4 gate scorers
side-by-side:

1. `static_mean_nll`      — raw per-line mean token NLL
2. `static_max_nll`       — raw per-line peak token NLL
3. `naive_1step_delta`    — unnormalized step-to-step jump in peak line NLL
4. `lhopital_diff_ratio`  — preconditioned EMA-smoothed differential ratio
                            `(line_nll - rolling_ema_sub) / (rolling_mad_sub + eps)`
                            gated by unsupervised subsystem rarity/persistence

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
from collections import defaultdict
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
) -> list[tuple[float, float, int, bool]]:
    """Align autoregressive per-token NLLs back to exact line character spans.

    Args:
        token_nlls: Length `L - 1` sequence where `token_nlls[i]` is the NLL of
            token `i + 1` predicted from context `0..i` (standard shifted causal LM).
            Alternatively, if `len(token_nlls) == len(offset_mapping)`, index `j`
            corresponds directly to `offset_mapping[j]` (with `j == 0` ignored if NaN).
        offset_mapping: Length `L` sequence of `(char_start, char_end)` spans for
            every token produced by the tokenizer (`return_offsets_mapping=True`).
        line_spans: Sequence of `(line_start, line_end)` character offsets in the
            exact string tokenized.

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

    results: list[tuple[float, float, int, bool]] = []
    n_tok = len(aligned_pairs)
    tok_ptr = 0
    for l_start, l_end in line_spans:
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

    def score_episode(self, rollout: EpisodeTraceRollout) -> list[ScoredLine]:
        full_text = rollout.full_text
        # Build realistic non-empty token spans across the exact full_text string
        offset_mapping: list[tuple[int, int]] = [
            (m.start(), m.end()) for m in _TOKEN_SPAN_RE.finditer(full_text)
        ]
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

        aligned = align_token_nlls_to_line_spans(token_nlls, offset_mapping, line_spans)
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

    def __init__(self, model_id: str, *, max_seq_len: int = 8192) -> None:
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

        device = next(self._model.parameters()).device
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        if input_ids.shape[1] < 2:
            token_nlls: list[float] = []
        else:
            with torch.no_grad():
                outputs = self._model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
                logits = outputs.logits[0, :-1, :].float()
                targets = input_ids[0, 1:]
                log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
                target_lps = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
                token_nlls = (-target_lps).detach().cpu().tolist()
            del outputs, logits, log_probs, target_lps, targets

        # Release GPU memory aggressively between episodes
        del input_ids, attention_mask, enc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        line_spans = [(ln.char_start, ln.char_end) for ln in rollout.lines]
        aligned = align_token_nlls_to_line_spans(token_nlls, offset_mapping, line_spans)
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


def compute_gate_scores_for_episode(
    scored_lines: Sequence[ScoredLine],
    *,
    ema_alpha: float = 0.20,
    eps: float = 0.25,
) -> dict[str, list[float]]:
    """Compute per-line anomaly scores for all 4 prompt-side gate scorers.

    All 4 scorers are strictly unsupervised and strictly step-causal (at step `t`,
    scoring uses only lines from steps `<= t`, with zero future-step lookahead and
    zero hardcoded subsystem-name leakage):
    1. `static_mean_nll`: raw per-line mean token NLL.
    2. `static_max_nll`: raw per-line peak token NLL.
    3. `naive_1step_delta`: unnormalized step-to-step jump in max line NLL.
    4. `lhopital_diff_ratio`: preconditioned EMA-smoothed differential ratio
       `(line_nll - rolling_ema) / ((rolling_mad + eps) * sqrt(N_sub(<= t)))`
       with Winsorized background updates so transient spikes do not poison
       the rolling reference baseline.
    """
    n_lines = len(scored_lines)
    static_mean: list[float] = [0.0] * n_lines
    static_max: list[float] = [0.0] * n_lines
    naive_delta: list[float] = [0.0] * n_lines
    lhopital_ratio: list[float] = [0.0] * n_lines

    if n_lines == 0:
        return {
            "static_mean_nll": static_mean,
            "static_max_nll": static_max,
            "naive_1step_delta": naive_delta,
            "lhopital_diff_ratio": lhopital_ratio,
        }

    # Group line indices strictly by step_index in ascending causal order
    indices_by_step: dict[int, list[int]] = defaultdict(list)
    for idx, sl in enumerate(scored_lines):
        indices_by_step[sl.sample.step_index].append(idx)
    ordered_steps = sorted(indices_by_step)

    # Strictly causal trackers (updated after each step batch)
    prev_step_peak: float | None = None
    global_ema: float | None = None
    global_mad: float = 0.25
    sub_ema: dict[str, float] = {}
    sub_mad: dict[str, float] = {}
    prior_sub_counts: dict[str, int] = defaultdict(int)
    cum_sub_counts: dict[str, int] = defaultdict(int)
    sub_last_step: dict[str, int] = {}

    for step_idx in ordered_steps:
        step_indices = indices_by_step[step_idx]
        step_batch = [scored_lines[i] for i in step_indices]

        # Update causal cumulative subsystem counts through current step `t` (no >t lookahead)
        for sl in step_batch:
            if not sl.truncated:
                cum_sub_counts[sl.sample.subsystem] += 1

        # Seed step-0 baseline exclusively from step-0 batch (strictly zero future-step lookahead)
        if prev_step_peak is None:
            step0_maxes = sorted(sl.max_nll for sl in step_batch if not sl.truncated)
            ref_prev_peak = step0_maxes[len(step0_maxes) // 2] if step0_maxes else 0.0
        else:
            ref_prev_peak = prev_step_peak

        if global_ema is None:
            step0_means = sorted(sl.mean_nll for sl in step_batch if not sl.truncated)
            if step0_means:
                q25 = step0_means[len(step0_means) // 4]
                med = step0_means[len(step0_means) // 2]
                devs = sorted(abs(v - med) for v in step0_means)
                global_ema = q25
                global_mad = max(0.15, min(0.75, devs[len(devs) // 2]))
            else:
                global_ema = 1.0
                global_mad = 0.25

        # Score every line observed in the current step batch
        for idx in step_indices:
            sl = scored_lines[idx]
            static_mean[idx] = sl.mean_nll
            static_max[idx] = sl.max_nll
            naive_delta[idx] = max(0.0, sl.max_nll - ref_prev_peak)

            if sl.truncated:
                lhopital_ratio[idx] = 0.0
                continue

            sub = sl.sample.subsystem
            x = sl.mean_nll
            if prior_sub_counts[sub] >= 2:
                ref_ema = sub_ema[sub]
                ref_mad = sub_mad[sub]
            else:
                ref_ema = global_ema
                ref_mad = global_mad

            # Preconditioned differential ratio: damp recurring background pools by sqrt(N_sub(<=t))
            n_sub = max(1, cum_sub_counts[sub])
            denom = (ref_mad + eps) * math.sqrt(float(n_sub))
            diff_ratio = max(0.0, x - ref_ema) / denom
            # Mild persistence boost when a sparse subsystem re-fires on a later step
            persistence_boost = (
                1.15 if (1 <= prior_sub_counts[sub] <= 2 and sub_last_step.get(sub) != step_idx) else 1.0
            )
            lhopital_ratio[idx] = diff_ratio * persistence_boost

        # Causal state update AFTER scoring current step batch
        step_non_trunc_max = [sl.max_nll for sl in step_batch if not sl.truncated]
        if step_non_trunc_max:
            prev_step_peak = max(step_non_trunc_max)

        for sl in step_batch:
            if sl.truncated:
                continue
            sub = sl.sample.subsystem
            x = sl.mean_nll
            # Winsorized global update prevents extreme spikes from corrupting background EMA/MAD
            cap = global_ema + 1.5 * (global_mad + eps)
            x_bg = min(x, cap)
            g_err = abs(x_bg - global_ema)
            global_ema = ema_alpha * x_bg + (1.0 - ema_alpha) * global_ema
            global_mad = max(0.10, ema_alpha * g_err + (1.0 - ema_alpha) * global_mad)

            if sub not in sub_ema:
                sub_ema[sub] = x
                sub_mad[sub] = 0.25
            else:
                s_err = abs(x - sub_ema[sub])
                sub_ema[sub] = ema_alpha * x + (1.0 - ema_alpha) * sub_ema[sub]
                sub_mad[sub] = max(0.10, ema_alpha * s_err + (1.0 - ema_alpha) * sub_mad[sub])
            prior_sub_counts[sub] += 1
            sub_last_step[sub] = step_idx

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
        scorer: Any = MockTraceNLLScorer()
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
    truncated_lines = 0
    total_lines = 0

    for cfg in configs:
        rollout = generate_episode_trace_rollout(cfg)
        scored_lines = scorer.score_episode(rollout)
        gate_line_scores = compute_gate_scores_for_episode(scored_lines)

        total_lines += len(scored_lines)
        truncated_lines += sum(1 for sl in scored_lines if sl.truncated)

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
        "num_episodes": len(configs),
        "num_clear": sum(1 for c in configs if c.regime == EpisodeRegime.CLEAR),
        "num_foggy": sum(1 for c in configs if c.regime == EpisodeRegime.FOGGY),
        "total_trace_lines": total_lines,
        "total_causal_lines": sum(1 for y in event_labels if y),
        "total_distractor_lines": sum(1 for d in event_distractor_flags if d),
        "truncated_lines": truncated_lines,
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
        f"`causal={report['total_causal_lines']}`, `distractors={report['total_distractor_lines']}`)",
        "",
        "| Gate Scorer | Ev ROC-AUC | Ev PR-AUC | CvsD ROC-AUC | Ep ROC-AUC | Clear FPR@95%Rec | Arch Rec (`cfg/lock/wrk/diag`) | SNR ROC-AUC (`0.50/0.80/0.95`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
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
