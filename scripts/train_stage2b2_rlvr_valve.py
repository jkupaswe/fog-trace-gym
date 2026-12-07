#!/usr/bin/env python3
"""Stage 2B-2 Strictly Label-Free RLVR (GRPO) Trainer for `TwoScaleSpectralSynapticValve`.

Optimizes the ~1K-parameter `TwoScaleSpectralSynapticValve` (`14 -> 32 (tanh) -> 16 (tanh) -> 3`)
purely via Group Relative Policy Optimization (GRPO) from verifiable environment episode rewards
and observable trace retention cost:
  - `FogRepoEnv`: `R_rlvr = env_episode_reward - lambda_ret * retention_rate`
    (gates `[LATCHED_TRACE_EVENTS]` via `w_logit`, head 0)
  - `LHopitalStreamEnv`: `R_rlvr = env_episode_reward`
    (gates `EXTEND_LEASE` vs. `ADVANCE` via `g_logit`, head 2)

STRICT LABEL-FREE & ANTI-LEAKAGE INVARIANTS:
- NEVER reads `is_causal`, `is_distractor`, `regime`, `archetype`, `episode_confusion_cell`,
  or hidden world state anywhere in scaler fitting, rollout collection, advantage computation,
  checkpoint selection, or gradient updates.
- Hard-asserts seed disjointness against all reserved evaluation/calibration splits:
  * `lhopital_gym` canonical eval seeds: `0..299`
  * `FogRepoEnv` Stage 2A calibration seeds: `2980..2999`
  * `FogRepoEnv` canonical eval seeds: `3000..3039`
  * `FogRepoEnv` OOD `SNR=0.98` eval seeds: `4000..4023`
- Uses exact memoization for deterministic frozen base sensor NLLs (`HFOnlineTraceScorer`
  with `disable_adapter()` or `MockOnlineTraceScorer`) and deterministic greedy reader actions
  (`temperature=0.0`), preserving 100% live environment branching while accelerating multi-epoch
  `G=8` GRPO rollouts by 10–30x.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
import gc
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

# Ensure repo root is importable when invoked as ./scripts/train_stage2b2_rlvr_valve.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    EpisodeConfig,
    ObservationArm,
)
from fog_gym.env import FogRepoEnv
from fog_gym.metrics.reward_and_gate import DEFAULT_REWARD_WEIGHTS, RewardWeights
from fog_gym.runner.harness import _read_contracts_sha256, build_balanced_schedule, run_episode

from a4_memory.backend import (
    A4LatchAgentBackend,
    HFPolicyGenerator,
    MockA4PolicyGenerator,
    PolicyGenerationResult,
    PolicyGenerator,
    load_frozen_hf_sensor_model,
    load_shared_hf_model,
)
from a4_memory.latch import WorkingMemoryLatch, validate_a4_mode
from a4_memory.sensor import (
    HFOnlineTraceScorer,
    MockOnlineTraceScorer,
    OnlineTraceScorer,
    PositionalPrior,
    PriorSeededLHopitalGate,
    ScoredTraceLine,
    StepScoreBatch,
    extract_task_block,
)
from a4_memory.spectral import (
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
    bernoulli_entropy,
    bernoulli_entropy_grad,
    bernoulli_log_prob,
    build_valve_feature_vector,
    extract_lhopital_valve_features,
    sanitize_valve_feature_value,
    sigmoid,
)
from lhopital_gym.env import (
    LHopitalAction,
    LHopitalConfig,
    LHopitalStreamEnv,
    build_lhopital_schedule,
)
from lhopital_gym.gates import evaluate_gate_suite, parse_drain_points, run_lhopital_episode
from scripts.run_a4_stage2a import (
    calibrate_unsupervised_prior_on_disjoint_seeds,
    parse_seed_range,
    parse_snr_levels,
    run_stage2a_benchmark,
)

RESERVED_LHOPITAL_EVAL_SEEDS: frozenset[int] = frozenset(range(0, 300))
RESERVED_FOG_CAL_SEEDS: frozenset[int] = frozenset(range(2980, 3000))
RESERVED_FOG_EVAL_SEEDS: frozenset[int] = frozenset(range(3000, 3040))
RESERVED_FOG_OOD98_SEEDS: frozenset[int] = frozenset(range(4000, 4024))
RESERVED_FOG_SCALEUP_SEEDS: frozenset[int] = frozenset(range(5000, 5200))
ALL_RESERVED_FOG_SEEDS: frozenset[int] = (
    RESERVED_FOG_CAL_SEEDS
    | RESERVED_FOG_EVAL_SEEDS
    | RESERVED_FOG_OOD98_SEEDS
    | RESERVED_FOG_SCALEUP_SEEDS
)


def assert_rlvr_seeds_disjoint(
    *,
    lhopital_train_seeds: Collection[int] = (),
    fog_train_seeds: Collection[int] = (),
    fog_cal_seeds: Collection[int] = (),
) -> None:
    """Enforce strict seed disjointness against all canonical, OOD, and scale-up eval splits."""
    lh_overlap = sorted({int(s) for s in lhopital_train_seeds}.intersection(RESERVED_LHOPITAL_EVAL_SEEDS))
    if lh_overlap:
        raise ValueError(
            f"Seed-disjointness violation: lhopital_gym training seeds overlap canonical "
            f"eval seeds (0..299): {lh_overlap[:10]}"
        )
    fog_overlap = sorted({int(s) for s in fog_train_seeds}.intersection(ALL_RESERVED_FOG_SEEDS))
    if fog_overlap:
        raise ValueError(
            f"Seed-disjointness violation: FogRepoEnv training seeds overlap reserved "
            f"seeds (2980..3039, 4000..4023, 5000..5199): {fog_overlap[:10]}"
        )
    cal_overlap = sorted({int(s) for s in fog_cal_seeds}.intersection(ALL_RESERVED_FOG_SEEDS))
    if cal_overlap:
        raise ValueError(
            f"Seed-disjointness violation: FogRepoEnv calibration seeds overlap reserved "
            f"seeds (2980..3039, 4000..4023, 5000..5199): {cal_overlap[:10]}"
        )


class MemoizedOnlineTraceScorer(OnlineTraceScorer):
    """Exact memoizing wrapper around a frozen base `OnlineTraceScorer`.

    Caches immutable `StepScoreBatch` objects (with precomputed intra-line spectral
    features attached) keyed strictly by `(sha256(task_block + cumulative_lines), start_line_index)`.
    Preserves 100% live branching on unseen prefixes while avoiding redundant 4B sensor
    forward passes across `G=8` GRPO rollouts and multiple epochs.
    """

    def __init__(self, inner: OnlineTraceScorer) -> None:
        self._inner = inner
        self._cache: dict[tuple[str, int], StepScoreBatch] = {}
        self.memo_hits: int = 0
        self.memo_misses: int = 0

    @property
    def inner(self) -> OnlineTraceScorer:
        return self._inner

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def max_seq_len(self) -> int:
        return self._inner.max_seq_len

    def reset_episode(self) -> None:
        self._inner.reset_episode()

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
                episode_tokens=0,
                seq_truncated=False,
                truncated_lines=0,
                prefill_tokens=0,
                kv_cache_hit=False,
            )

        digest = hashlib.sha256(
            (task_block + "\x00" + "\n".join(cumulative_lines)).encode("utf-8")
        ).hexdigest()
        key = (digest, int(start_line_index))
        cached = self._cache.get(key)
        if cached is not None:
            self.memo_hits += 1
            return StepScoreBatch(
                step_index=step_index,
                scored_lines=cached.scored_lines,
                episode_tokens=cached.episode_tokens,
                seq_truncated=cached.seq_truncated,
                truncated_lines=cached.truncated_lines,
                prefill_tokens=0,
                kv_cache_hit=True,
            )

        self.memo_misses += 1
        raw_batch = self._inner.score_new_lines(
            task_block=task_block,
            cumulative_lines=cumulative_lines,
            start_line_index=start_line_index,
            step_index=step_index,
        )
        # Precompute intra-line spectral features once per unique scored line
        enriched_lines = tuple(
            ScoredTraceLine(
                line_index=sl.line_index,
                step_index=sl.step_index,
                text=sl.text,
                mean_nll=sl.mean_nll,
                max_nll=sl.max_nll,
                num_tokens=sl.num_tokens,
                truncated=sl.truncated,
                lh_score=sl.lh_score,
                latched=sl.latched,
                token_nlls=sl.token_nlls,
                spectral_features=(
                    dict(sl.spectral_features)
                    if sl.spectral_features is not None
                    else extract_intra_line_spectral_features(sl.token_nlls)
                ),
                gate_score=sl.gate_score,
            )
            for sl in raw_batch.scored_lines
        )
        stored = StepScoreBatch(
            step_index=step_index,
            scored_lines=enriched_lines,
            episode_tokens=raw_batch.episode_tokens,
            seq_truncated=raw_batch.seq_truncated,
            truncated_lines=raw_batch.truncated_lines,
            prefill_tokens=raw_batch.effective_prefill_tokens,
            kv_cache_hit=raw_batch.kv_cache_hit,
        )
        self._cache[key] = stored
        return stored


class MemoizedPolicyGenerator(PolicyGenerator):
    """Exact memoizing wrapper around a deterministic greedy (`temperature=0.0`) `PolicyGenerator`."""

    def __init__(self, inner: PolicyGenerator) -> None:
        self._inner = inner
        self._cache: dict[str, PolicyGenerationResult] = {}
        self.memo_hits: int = 0
        self.memo_misses: int = 0

    @property
    def inner(self) -> PolicyGenerator:
        return self._inner

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    def reset(self) -> None:
        self._inner.reset()

    def generate(
        self,
        *,
        messages: Sequence[Mapping[str, str]],
        available_commands: tuple[ActionCommand, ...],
    ) -> PolicyGenerationResult:
        payload = json.dumps(
            {
                "messages": [
                    {"role": str(m.get("role", "")), "content": str(m.get("content", ""))}
                    for m in messages
                ],
                "cmds": [c.value for c in available_commands],
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        key = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            self.memo_hits += 1
            return cached
        self.memo_misses += 1
        res = self._inner.generate(
            messages=messages,
            available_commands=available_commands,
        )
        self._cache[key] = res
        return res


@dataclass(frozen=True)
class GRPORollout:
    """Strictly label-free rollout record: scalar verifiable reward, pass flag & valve decisions."""

    reward: float
    decisions: tuple[ValveDecision, ...]
    retention_rate: float = 0.0
    env_reward: float = 0.0
    passed: bool = False
    balanced_retention: float | None = None
    total_lines_seen: int = 0


def compute_effective_lambda_ret(
    obs_pass_rate: float,
    *,
    lambda_ret: float,
    ramp_low: float = 0.65,
    ramp_high: float = 0.90,
) -> float:
    """Compute strictly observable R5-safe conditional sparsity weight.

    Depends ONLY on the verifiable overall pass rate (`obs_pass_rate` in `[0, 1]`) —
    ZERO access to `regime`, `archetype`, `is_causal`, or `is_distractor`.
    When the valve is shut (`0%` retention), Clear passes (~50%) and Fog fails, yielding
    `obs_pass_rate <= 0.55 < ramp_low`, so `effective_lambda_ret = 0.0` (breaking the 0%
    absorbing trap). As `obs_pass_rate` climbs across `[ramp_low, ramp_high]`, sparsity
    ramps linearly from `0.0` to `lambda_ret`.
    """
    lam = max(0.0, float(lambda_ret))
    if lam == 0.0:
        return 0.0
    low = float(ramp_low)
    high = float(ramp_high)
    if high <= low:
        return lam if float(obs_pass_rate) >= high else 0.0
    frac = (float(obs_pass_rate) - low) / (high - low)
    clamped = max(0.0, min(1.0, frac))
    return lam * clamped


def grpo_update_from_groups(
    valve: TwoScaleSpectralSynapticValve,
    optimizer: ValveAdamW,
    groups: Sequence[Sequence[GRPORollout]],
    *,
    clip_eps: float = 0.2,
    beta_ent: float = 0.01,
    lambda_ret_rb: float = 0.0,
    min_ret_denom: int = 1,
    ppo_epochs: int = 2,
    lr_override: float | None = None,
    min_entropy: float = 0.0,
    obs_pass_rate: float | None = None,
    entropy_boost_factor: float = 3.0,
    entropy_pass_cutoff: float | None = 0.90,
) -> dict[str, float]:
    """Perform `ppo_epochs` clipped GRPO updates on a batch of label-free rollout groups.

    Each group contains `G` rollouts of the same episode; group-standardized advantages
    `A_i = (R_i - mean_G) / (std_G + 1e-6)` depend strictly on scalar verifiable rewards.
    When `lambda_ret_rb > 0`, adds the exact Rao-Blackwellized gradient of the observable
    length-balanced expected retention cost `lambda_ret_rb * sum_t(p_write(x_t)) / max(n_lines, min_ret_denom)`
    on head 0.
    When `min_entropy > 0` and pre-update write-head entropy drops below `min_entropy`
    (unconditionally when `entropy_pass_cutoff is None`, or while `obs_pass_rate < entropy_pass_cutoff`),
    boosts `beta_ent` by `entropy_boost_factor` (default 3x) and retains zero-variance groups
    with `adv=0` so write-head margins never over-collapse.
    """
    write_ent_sum = 0.0
    write_ent_count = 0
    for grp in groups:
        for rollout in grp:
            for dec in rollout.decisions:
                if dec.head_index == 0:
                    write_ent_sum += bernoulli_entropy(dec.old_logit)
                    write_ent_count += 1
    pre_write_entropy = (write_ent_sum / write_ent_count) if write_ent_count > 0 else 0.0
    pass_gate_ok = (
        True
        if entropy_pass_cutoff is None
        else (obs_pass_rate is not None and float(obs_pass_rate) < float(entropy_pass_cutoff))
    )
    entropy_boost_active = bool(
        float(min_entropy) > 0.0
        and write_ent_count > 0
        and pass_gate_ok
        and pre_write_entropy < float(min_entropy)
    )
    eff_beta_ent = float(beta_ent) * (float(entropy_boost_factor) if entropy_boost_active else 1.0)

    active_groups: list[tuple[list[float], Sequence[GRPORollout]]] = []
    for grp in groups:
        if len(grp) < 2:
            continue
        rewards = [float(r.reward) for r in grp]
        mean_r = sum(rewards) / len(rewards)
        var_r = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(max(0.0, var_r))
        if std_r < 1e-8:
            if lambda_ret_rb <= 0.0 and not entropy_boost_active:
                continue
            advs = [0.0 for _ in rewards]
        else:
            advs = [(r - mean_r) / (std_r + 1e-6) for r in rewards]
        active_groups.append((advs, grp))

    if not active_groups:
        return {
            "active_groups": 0.0,
            "mean_surrogate_loss": 0.0,
            "mean_entropy": float(pre_write_entropy),
            "pre_write_entropy": float(pre_write_entropy),
            "effective_beta_ent": float(eff_beta_ent),
            "entropy_boost_active": 1.0 if entropy_boost_active else 0.0,
            "mean_grad_norm": 0.0,
            "clip_fraction": 0.0,
        }

    total_surr_loss = 0.0
    total_ent = 0.0
    total_grad_norm = 0.0
    total_clipped = 0
    total_decisions = 0
    n_active = len(active_groups)

    n_ppo = max(1, int(ppo_epochs))
    rb_scale = min(1.0, 2.0 / float(n_ppo))
    ret_denom_floor = max(1, int(min_ret_denom))
    for _ in range(n_ppo):
        grads = valve.zero_grads()
        for advs, grp in active_groups:
            g_size = len(grp)
            for adv, rollout in zip(advs, grp):
                n_dec = len(rollout.decisions)
                if n_dec == 0:
                    continue
                obs_lines = max(n_dec, int(rollout.total_lines_seen))
                bal_denom = float(max(obs_lines, ret_denom_floor))
                w_pg = 1.0 / float(n_active * g_size * math.sqrt(n_dec))
                w_ent = 1.0 / float(n_active * g_size * bal_denom)
                w_ret = 1.0 / float(n_active * g_size * bal_denom)
                for dec in rollout.decisions:
                    logits, cache = valve.forward_with_cache(dec.raw_features)
                    z = logits[dec.head_index]
                    p = sigmoid(z)
                    log_p = bernoulli_log_prob(z, dec.action)
                    ratio = math.exp(max(-20.0, min(20.0, log_p - dec.old_log_prob)))
                    surr1 = ratio * adv
                    clipped_ratio = max(1.0 - clip_eps, min(1.0 + clip_eps, ratio))
                    surr2 = clipped_ratio * adv

                    unclipped_active = (
                        (adv >= 0.0 and ratio <= 1.0 + clip_eps)
                        or (adv < 0.0 and ratio >= 1.0 - clip_eps)
                    )
                    if not unclipped_active:
                        total_clipped += 1
                        d_pg = 0.0
                    else:
                        d_pg = -ratio * adv * (float(dec.action) - p)

                    ent = bernoulli_entropy(z)
                    d_ent = -float(eff_beta_ent) * bernoulli_entropy_grad(z)
                    # Exact Rao-Blackwellized gradient of observable length-balanced retention cost
                    d_ret = (
                        rb_scale * float(lambda_ret_rb) * p * (1.0 - p)
                        if (lambda_ret_rb > 0.0 and dec.head_index == 0)
                        else 0.0
                    )
                    dz = w_pg * d_pg + w_ent * d_ent + w_ret * d_ret

                    d_logits = [0.0, 0.0, 0.0]
                    d_logits[dec.head_index] = dz
                    valve.accumulate_backward(
                        cache,
                        (d_logits[0], d_logits[1], d_logits[2]),
                        grads,
                    )

                    total_surr_loss += -min(surr1, surr2)
                    total_ent += ent
                    total_decisions += 1

        total_grad_norm += optimizer.step(grads, lr_override=lr_override)

    denom = max(1, total_decisions)
    n_steps = max(1, int(ppo_epochs))
    return {
        "active_groups": float(n_active),
        "mean_surrogate_loss": total_surr_loss / denom,
        "mean_entropy": total_ent / denom,
        "pre_write_entropy": float(pre_write_entropy),
        "effective_beta_ent": float(eff_beta_ent),
        "entropy_boost_active": 1.0 if entropy_boost_active else 0.0,
        "mean_grad_norm": total_grad_norm / n_steps,
        "clip_fraction": total_clipped / denom,
    }


def _collect_unsupervised_lhopital_features(
    configs: Sequence[LHopitalConfig],
    *,
    window: int = 8,
) -> list[list[float]]:
    """Collect strictly observable raw 14-dim feature vectors from unlabeled `lhopital_gym` advances."""
    rows: list[list[float]] = []
    env = LHopitalStreamEnv()
    for cfg in configs:
        obs = env.reset(cfg)
        while not obs.done:
            pts = parse_drain_points(obs.cumulative_trace_lines)
            if pts and pts[-1][1] == 0:
                break
            if len(pts) >= 2:
                feats = extract_lhopital_valve_features(pts, window=window)
                rows.append(
                    [sanitize_valve_feature_value(name, feats[name]) for name in VALVE_FEATURE_NAMES]
                )
            obs, _rew, done, _info = env.step(LHopitalAction.ADVANCE)
            if done:
                break
    return rows


def _collect_unsupervised_fog_features(
    configs: Sequence[EpisodeConfig],
    *,
    scorer: OnlineTraceScorer,
    prior: PositionalPrior,
    eps: float = 0.50,
    ema_alpha: float = 0.20,
    window: int = 8,
    env_factory: Callable[[], Any] | None = None,
) -> list[list[float]]:
    """Collect strictly observable raw 14-dim feature vectors from unlabeled `FogRepoEnv` rollouts.

    Never accesses `is_causal`, `is_distractor`, `regime`, or `archetype`.
    """
    rows: list[list[float]] = []
    env_ctx = env_factory() if env_factory is not None else FogRepoEnv()
    with env_ctx as env:
        for cfg in configs:
            scorer.reset_episode()
            lh_gate = PriorSeededLHopitalGate(prior=prior, eps=eps, ema_alpha=ema_alpha)
            lh_history: list[float] = []
            obs = env.reset(config=cfg)
            task_block = extract_task_block(obs)
            cursor = 0
            # Collect unlabeled lines across standard macro steps (reset -> stage -> inspect)
            macro_cmds: tuple[ActionCommand | None, ...] = (
                None,
                ActionCommand.STAGE_RELEASE,
                ActionCommand.INSPECT_STATUS,
            )
            for cmd in macro_cmds:
                if cmd is not None:
                    if obs.done:
                        break
                    obs, _rew, _done, _info = env.step(
                        AgentAction(command=cmd, horizon=ActionHorizon.MACRO_COMMIT),
                        policy_name="stage2b2_unsupervised_scaler",
                    )
                total_raw = len(obs.raw_micro_trace)
                if total_raw <= cursor:
                    continue
                batch = scorer.score_new_lines(
                    task_block=task_block,
                    cumulative_lines=obs.raw_micro_trace,
                    start_line_index=cursor,
                    step_index=obs.step_index,
                )
                cursor = total_raw
                for sl in batch.scored_lines:
                    lh, _ = lh_gate.score_line(sl.mean_nll, truncated=sl.truncated)
                    if sl.truncated or not math.isfinite(float(sl.mean_nll)):
                        continue
                    lh_history.append(float(lh))
                    if len(lh_history) > window:
                        lh_history = lh_history[-window:]
                    intra = (
                        sl.spectral_features
                        if sl.spectral_features is not None
                        else extract_intra_line_spectral_features(sl.token_nlls)
                    )
                    ac = compute_cross_step_ac_spectrum(lh_history, window=window)
                    rows.append(
                        build_valve_feature_vector(
                            lh=lh,
                            intra_features=intra,
                            cross_step_features=ac,
                            feature_names=VALVE_FEATURE_NAMES,
                        )
                    )
    scorer.reset_episode()
    return rows


def _rollout_lhopital_group(
    env: LHopitalStreamEnv,
    gate: LHopitalSynapticValveGate,
    config: LHopitalConfig,
    *,
    group_size: int,
    rng: random.Random,
) -> list[GRPORollout]:
    """Run `group_size` live stochastic rollouts on one `LHopitalStreamEnv` episode."""
    rollouts: list[GRPORollout] = []
    gate.set_stochastic(True, rng)
    try:
        for _ in range(group_size):
            summary = run_lhopital_episode(env, gate, config)
            decisions = tuple(gate.consume_episode_decisions())
            # Strictly verifiable scalar episode reward (zero regime/confusion access)
            r = float(summary.total_reward)
            rollouts.append(
                GRPORollout(
                    reward=r,
                    decisions=decisions,
                    retention_rate=0.0,
                    env_reward=r,
                )
            )
    finally:
        gate.set_stochastic(False)
    return rollouts


def _rollout_fog_group(
    env: Any,
    backend: A4LatchAgentBackend,
    valve_gate: SynapticValveGate,
    config: EpisodeConfig,
    *,
    group_size: int,
    lambda_ret: float,
    rng: random.Random,
    max_latched_per_rollout: int | None = None,
    min_ret_denom: int = 100,
) -> list[GRPORollout]:
    """Run `group_size` live stochastic rollouts on one `FogRepoEnv` episode.

    Strictly label-free reward with length-balanced sparsity denominator (Calibration Addendum #1):
      `R_rlvr = env_episode_reward - lambda_ret * (latched_count / max(total_lines_seen, min_ret_denom))`
    where `latched_count`, `total_lines_seen`, and `passed` are 100% observable (ZERO label access).
    """
    rollouts: list[GRPORollout] = []
    denom_floor = max(1, int(min_ret_denom))
    valve_gate.set_stochastic(
        True,
        rng,
        max_latched_per_rollout=max_latched_per_rollout,
    )
    try:
        for _ in range(group_size):
            traj = run_episode(env, backend, config)
            decisions = tuple(valve_gate.consume_episode_decisions())
            ep_summary = traj["episode_summary"]
            env_reward = float(ep_summary["total_reward"])
            passed = bool(ep_summary.get("passed", False))
            retention_rate = float(backend.latch.retention_rate)
            total_lines = int(backend.latch.total_lines_seen)
            balanced_ret = (
                float(backend.latch.latched_count) / float(max(total_lines, denom_floor))
                if total_lines > 0
                else 0.0
            )
            shaped_reward = env_reward - float(lambda_ret) * balanced_ret
            rollouts.append(
                GRPORollout(
                    reward=shaped_reward,
                    decisions=decisions,
                    retention_rate=retention_rate,
                    env_reward=env_reward,
                    passed=passed,
                    balanced_retention=balanced_ret,
                    total_lines_seen=total_lines,
                )
            )
    finally:
        valve_gate.set_stochastic(False)
    return rollouts


def _shape_fog_groups_with_effective_lambda(
    groups: Sequence[Sequence[GRPORollout]],
    effective_lambda_ret: float,
) -> list[list[GRPORollout]]:
    """Apply strictly observable `effective_lambda_ret` to raw FogRepoEnv rollout groups."""
    lam = float(effective_lambda_ret)
    return [
        [
            GRPORollout(
                reward=float(r.env_reward)
                - lam
                * float(
                    r.balanced_retention
                    if r.balanced_retention is not None
                    else r.retention_rate
                ),
                decisions=r.decisions,
                retention_rate=r.retention_rate,
                env_reward=r.env_reward,
                passed=r.passed,
                balanced_retention=r.balanced_retention,
                total_lines_seen=r.total_lines_seen,
            )
            for r in grp
        ]
        for grp in groups
    ]


def _eval_fog_valve_unlabeled_objective(
    env: Any,
    backend: A4LatchAgentBackend,
    configs: Sequence[EpisodeConfig],
    *,
    lambda_ret: float,
    min_ret_denom: int = 100,
) -> tuple[float, float, float]:
    """Deterministic label-free validation stats `(mean_obj, pass_rate, mean_retention)`."""
    if not configs:
        return 0.0, 0.0, 0.0
    total_obj = 0.0
    total_passed = 0
    total_ret = 0.0
    denom_floor = max(1, int(min_ret_denom))
    for cfg in configs:
        traj = run_episode(env, backend, cfg)
        ep_summary = traj["episode_summary"]
        env_r = float(ep_summary["total_reward"])
        passed = bool(ep_summary.get("passed", False))
        ret = float(backend.latch.retention_rate)
        total_lines = int(backend.latch.total_lines_seen)
        bal_ret = (
            float(backend.latch.latched_count) / float(max(total_lines, denom_floor))
            if total_lines > 0
            else 0.0
        )
        total_obj += env_r - float(lambda_ret) * bal_ret
        total_passed += 1 if passed else 0
        total_ret += ret
    n = float(len(configs))
    return total_obj / n, total_passed / n, total_ret / n


def _eval_lhopital_valve_unlabeled_objective(
    env: LHopitalStreamEnv,
    gate: LHopitalSynapticValveGate,
    configs: Sequence[LHopitalConfig],
) -> float:
    """Deterministic label-free validation score (`mean(env_reward)`) for checkpointing."""
    if not configs:
        return 0.0
    total = 0.0
    for cfg in configs:
        summary = run_lhopital_episode(env, gate, cfg)
        total += float(summary.total_reward)
    return total / len(configs)


def train_stage2b2_rlvr_valve(
    *,
    env_mode: str = "joint",
    output_dir: Path | str,
    policy_backend: str = "mock",
    model_id: str = "Qwen/Qwen3-4B",
    sensor_model_id: str | None = None,
    adapter_path: Path | str | None = None,
    prior_json: Path | str | None = None,
    cal_seed_range: tuple[int, int] = (960, 979),
    lhopital_train_range: tuple[int, int] = (1000, 1199),
    lhopital_eval_range: tuple[int, int] = (0, 299),
    fog_train_range: tuple[int, int] = (1000, 1079),
    fog_eval_seed_start: int = 3000,
    fog_eval_episodes: int = 40,
    fog_snr_levels: Sequence[float] = (0.50, 0.80, 0.95, 0.98),
    fog_eval_snr_levels: Sequence[float] = (0.50, 0.80, 0.95),
    a4_mode: str = "latched_trace",
    max_seq_len: int = 16384,
    max_new_tokens: int = 384,
    max_steps_fog: int = 12,
    group_size: int = 8,
    epochs: int = 10,
    batch_episodes: int = 8,
    ppo_epochs: int = 2,
    clip_eps: float = 0.2,
    beta_ent: float = 0.03,
    min_entropy: float = 0.10,
    entropy_pass_cutoff: float | None = 0.90,
    lambda_ret: float = 2.0,
    min_ret_denom: int = 1,
    ckpt_tie_tol: float = 0.0,
    sparsity_ramp_low: float = 0.65,
    sparsity_ramp_high: float = 0.90,
    write_bias_init: float = -1.5,
    max_latched_per_rollout: int | None = 12,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
    eps: float = 0.50,
    ema_alpha: float = 0.20,
    window: int = 8,
    threshold: float = 0.5,
    seed: int = 42,
    use_incremental_kv: bool = True,
    reward_weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
    shared_hf_model: Any | None = None,
    shared_hf_tokenizer: Any | None = None,
    shared_sensor_model: Any | None = None,
    shared_sensor_tokenizer: Any | None = None,
    custom_scorer: OnlineTraceScorer | None = None,
    custom_generator: PolicyGenerator | None = None,
    env_factory: Callable[[], Any] | None = None,
    evaluate_unseen: bool = True,
    evaluate_fog_unseen: bool = True,
) -> dict[str, Any]:
    """Train `TwoScaleSpectralSynapticValve` strictly via label-free GRPO and evaluate unseen splits."""
    if env_mode not in ("lhopital_gym", "fog_repo", "joint"):
        raise ValueError(
            f"Unsupported env_mode {env_mode!r}; expected 'lhopital_gym', 'fog_repo', or 'joint'"
        )
    if policy_backend not in ("hf", "mock"):
        raise ValueError(f"Unsupported policy_backend {policy_backend!r}; expected 'hf' or 'mock'")
    validate_a4_mode(a4_mode)
    if group_size < 2:
        raise ValueError(f"group_size must be >= 2 for GRPO, got {group_size}")
    if epochs < 1:
        raise ValueError(f"epochs must be >= 1, got {epochs}")

    use_lhopital = env_mode in ("lhopital_gym", "joint")
    use_fog = env_mode in ("fog_repo", "joint")

    lh_train_seeds = (
        list(range(lhopital_train_range[0], lhopital_train_range[1] + 1)) if use_lhopital else []
    )
    fog_train_seeds = list(range(fog_train_range[0], fog_train_range[1] + 1)) if use_fog else []
    fog_cal_seeds = (
        list(range(cal_seed_range[0], cal_seed_range[1] + 1))
        if (use_fog and prior_json is None)
        else []
    )
    assert_rlvr_seeds_disjoint(
        lhopital_train_seeds=lh_train_seeds,
        fog_train_seeds=fog_train_seeds,
        fog_cal_seeds=fog_cal_seeds,
    )

    t_start = time.perf_counter()
    rng = random.Random(int(seed))
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # 1. Build training/eval schedules
    lh_train_configs: list[LHopitalConfig] = (
        build_lhopital_schedule(
            num_episodes=len(lh_train_seeds),
            snr_levels=(0.50, 0.80, 0.95),
            seed_start=lhopital_train_range[0],
            max_steps=8,
        )
        if use_lhopital
        else []
    )
    lh_eval_configs: list[LHopitalConfig] = (
        build_lhopital_schedule(
            num_episodes=lhopital_eval_range[1] - lhopital_eval_range[0] + 1,
            snr_levels=(0.50, 0.80, 0.95),
            seed_start=lhopital_eval_range[0],
            max_steps=8,
        )
        if (use_lhopital and evaluate_unseen)
        else []
    )

    fog_train_configs: list[EpisodeConfig] = (
        build_balanced_schedule(
            num_episodes=len(fog_train_seeds),
            clear_ratio=0.5,
            snr_levels=fog_snr_levels,
            arm=ObservationArm.A2_RAW_MICRO_TRACE,
            seed_start=fog_train_range[0],
            max_steps=max_steps_fog,
        )
        if use_fog
        else []
    )

    # 2. Initialize FogRepoEnv frozen sensor + fixed greedy policy (memoized!)
    raw_scorer: OnlineTraceScorer | None = None
    memo_scorer: MemoizedOnlineTraceScorer | None = None
    raw_generator: PolicyGenerator | None = None
    memo_generator: MemoizedPolicyGenerator | None = None
    prior: PositionalPrior | None = None
    resolved_model = "pure_cpu_lhopital"
    resolved_sensor_model_id: str | None = (
        str(sensor_model_id).strip()
        if (sensor_model_id is not None and str(sensor_model_id).strip())
        else None
    )
    resolved_sensor_model = "pure_cpu_lhopital"
    hf_model: Any | None = shared_hf_model
    hf_tok: Any | None = shared_hf_tokenizer
    sensor_hf_model: Any | None = shared_sensor_model
    sensor_hf_tok: Any | None = shared_sensor_tokenizer
    owns_sensor_model = False

    if use_fog:
        if custom_scorer is not None and custom_generator is not None:
            raw_scorer = custom_scorer
            raw_generator = custom_generator
            resolved_model = getattr(custom_generator, "model_name", model_id)
            resolved_sensor_model = resolved_sensor_model_id or custom_scorer.model_name
        elif policy_backend == "hf":  # pragma: no cover
            if hf_model is None or hf_tok is None:
                loaded_model, loaded_tok = load_shared_hf_model(
                    model_id,
                    adapter_path=adapter_path,
                )
                hf_model = hf_model if hf_model is not None else loaded_model
                hf_tok = hf_tok if hf_tok is not None else loaded_tok

            ear_id = resolved_sensor_model_id or model_id
            if custom_scorer is not None:
                raw_scorer = custom_scorer
                resolved_sensor_model = custom_scorer.model_name
            else:
                if sensor_hf_model is not None and sensor_hf_tok is not None:
                    ear_model = sensor_hf_model
                    ear_tok = sensor_hf_tok
                elif ear_id != model_id:
                    ear_model, ear_tok = load_frozen_hf_sensor_model(ear_id)
                    sensor_hf_model = ear_model
                    sensor_hf_tok = ear_tok
                    owns_sensor_model = True
                else:
                    ear_model = hf_model
                    ear_tok = hf_tok
                    sensor_hf_model = hf_model
                    sensor_hf_tok = hf_tok
                raw_scorer = HFOnlineTraceScorer(
                    model_id=ear_id,
                    model=ear_model,
                    tokenizer=ear_tok,
                    max_seq_len=max_seq_len,
                    use_incremental_kv=use_incremental_kv,
                )
                resolved_sensor_model = ear_id

            raw_generator = (
                custom_generator
                if custom_generator is not None
                else HFPolicyGenerator(
                    model_id=model_id,
                    model=hf_model,
                    tokenizer=hf_tok,
                    temperature=0.0,
                    max_new_tokens=max_new_tokens,
                    enable_thinking=False,
                )
            )
            resolved_model = model_id
        else:
            raw_scorer = (
                custom_scorer
                if custom_scorer is not None
                else MockOnlineTraceScorer(
                    max_seq_len=max_seq_len,
                    use_incremental_kv=use_incremental_kv,
                    model_name=resolved_sensor_model_id or "mock-online-cpu",
                )
            )
            raw_generator = (
                custom_generator
                if custom_generator is not None
                else MockA4PolicyGenerator(model_name=f"mock-{a4_mode}")
            )
            resolved_model = raw_generator.model_name
            resolved_sensor_model = raw_scorer.model_name

        memo_scorer = MemoizedOnlineTraceScorer(raw_scorer)
        memo_generator = MemoizedPolicyGenerator(raw_generator)

        if prior_json is not None:
            prior = PositionalPrior.load_json(prior_json)
            prior.assert_disjoint_from(ALL_RESERVED_FOG_SEEDS)
        else:
            prior = calibrate_unsupervised_prior_on_disjoint_seeds(
                scorer=raw_scorer,
                seed_start=cal_seed_range[0],
                seed_end=cal_seed_range[1],
                eval_seeds=sorted(ALL_RESERVED_FOG_SEEDS),
                snr_levels=fog_eval_snr_levels,
                clear_ratio=0.5,
                max_steps=max_steps_fog,
            )
            prior.assert_disjoint_from(ALL_RESERVED_FOG_SEEDS)

    # 3. Initialize valve & fit strictly unsupervised scaler on observable raw streams
    valve = TwoScaleSpectralSynapticValve.create_random(
        seed=seed,
        init_bias=(float(write_bias_init), 0.0, -1.0),
    )
    scaler_rows: list[list[float]] = []
    if use_lhopital:
        scaler_rows.extend(_collect_unsupervised_lhopital_features(lh_train_configs, window=window))
    if use_fog:
        assert memo_scorer is not None and prior is not None
        scaler_rows.extend(
            _collect_unsupervised_fog_features(
                fog_train_configs,
                scorer=memo_scorer,
                prior=prior,
                eps=eps,
                ema_alpha=ema_alpha,
                window=window,
                env_factory=env_factory,
            )
        )
    valve.fit_unsupervised_scaler(scaler_rows)
    initial_valve = valve.clone()

    # Build gates and live backends
    lh_env = LHopitalStreamEnv()
    lh_gate = (
        LHopitalSynapticValveGate(
            valve=valve,
            threshold=threshold,
            window=window,
            training_seeds=lh_train_seeds,
            name="synaptic_valve_lhopital",
        )
        if use_lhopital
        else None
    )

    fog_valve_gate: SynapticValveGate | None = None
    fog_backend: A4LatchAgentBackend | None = None
    if use_fog:
        assert prior is not None and memo_scorer is not None and memo_generator is not None
        fog_valve_gate = SynapticValveGate(
            prior=prior,
            valve=valve,
            threshold=threshold,
            eps=eps,
            ema_alpha=ema_alpha,
            window=window,
            training_seeds=fog_train_seeds,
            unsupervised_scaler_seeds=fog_train_seeds,
            model=resolved_sensor_model,
            protocol=f"stage2b2_rlvr_grpo_{env_mode}",
        )
        fog_backend = A4LatchAgentBackend(
            scorer=memo_scorer,
            gate=fog_valve_gate,
            generator=memo_generator,
            mode=a4_mode,
            latch=WorkingMemoryLatch(),
            max_history_turns=12,
            name=f"rlvr_{a4_mode}:{resolved_sensor_model}->{resolved_model}",
        )

    # 4. Pre-training baseline evaluation on unseen canonical splits (read-only!)
    initial_eval: dict[str, Any] = {}
    if evaluate_unseen:
        if use_lhopital:
            init_lh_gate = LHopitalSynapticValveGate(
                valve=initial_valve.clone(),
                threshold=threshold,
                window=window,
                training_seeds=lh_train_seeds,
                name="synaptic_valve_lhopital_init",
            )
            initial_eval["lhopital_gym"] = evaluate_gate_suite(init_lh_gate, lh_eval_configs)
        if use_fog and evaluate_fog_unseen:
            assert prior is not None
            init_gate_path = out_path / "_tmp_init_valve.json"
            init_fog_gate = SynapticValveGate(
                prior=prior,
                valve=initial_valve.clone(),
                threshold=threshold,
                eps=eps,
                ema_alpha=ema_alpha,
                window=window,
                training_seeds=fog_train_seeds,
                unsupervised_scaler_seeds=fog_train_seeds,
                model=resolved_sensor_model,
                protocol="init_random_valve",
            )
            init_fog_gate.save_json(init_gate_path)
            try:
                initial_eval["fog_repo"] = run_stage2a_benchmark(
                    a4_mode=a4_mode,
                    policy_backend=policy_backend,
                    model_id=model_id,
                    sensor_model_id=resolved_sensor_model_id,
                    adapter_path=adapter_path,
                    gate_type="synaptic_valve",
                    synaptic_valve_json=init_gate_path,
                    use_incremental_kv=use_incremental_kv,
                    episodes=fog_eval_episodes,
                    clear_ratio=0.5,
                    snr_levels=fog_eval_snr_levels,
                    seed_start=fog_eval_seed_start,
                    max_steps=max_steps_fog,
                    max_seq_len=max_seq_len,
                    temperature=0.0,
                    max_new_tokens=max_new_tokens,
                    reward_weights=reward_weights,
                    shared_hf_model=hf_model,
                    shared_hf_tokenizer=hf_tok,
                    shared_sensor_model=sensor_hf_model,
                    shared_sensor_tokenizer=sensor_hf_tok,
                    custom_scorer=custom_scorer,
                    custom_generator=custom_generator,
                )
            finally:
                init_gate_path.unlink(missing_ok=True)

    # 5. Strictly Label-Free GRPO Training Loop
    optimizer = ValveAdamW(
        valve,
        lr=lr,
        weight_decay=weight_decay,
        max_grad_norm=1.0,
    )

    best_valve = valve.clone()
    best_obj = float("-inf")
    best_det_fog_pass_rate = 0.0
    best_pass_tier = 0
    best_entropy = float("-inf")
    best_epoch = 0
    epoch_history: list[dict[str, Any]] = []
    total_live_episodes = 0

    # Deterministic unlabeled subset of training configs for label-free best-checkpoint tracking
    lh_ckpt_subset = lh_train_configs[: min(60, len(lh_train_configs))]
    fog_ckpt_subset = fog_train_configs[: min(32, len(fog_train_configs))]

    env_ctx = env_factory() if env_factory is not None else FogRepoEnv(reward_weights=reward_weights)
    with env_ctx as fog_env:
        # Evaluate initial deterministic label-free objective
        init_det_lh_obj = (
            _eval_lhopital_valve_unlabeled_objective(lh_env, lh_gate, lh_ckpt_subset)
            if (use_lhopital and lh_gate is not None)
            else 0.0
        )
        init_det_fog_obj, init_det_fog_pass, init_det_fog_ret = (
            _eval_fog_valve_unlabeled_objective(
                fog_env,
                fog_backend,
                fog_ckpt_subset,
                lambda_ret=lambda_ret,
                min_ret_denom=min_ret_denom,
            )
            if (use_fog and fog_backend is not None)
            else (0.0, 0.0, 0.0)
        )
        init_det_obj = init_det_lh_obj + init_det_fog_obj
        best_obj = init_det_obj
        best_det_fog_pass_rate = init_det_fog_pass
        cur_det_fog_pass_rate = init_det_fog_pass
        best_pass_tier = 1 if (use_fog and init_det_fog_pass >= 0.85) else 0

        for ep_idx in range(1, int(epochs) + 1):
            t_ep = time.perf_counter()
            # Mild cosine LR decay to 40% of peak LR so late sparsity pruning retains sharp steps
            progress = (ep_idx - 1) / max(1, int(epochs) - 1) if epochs > 1 else 0.0
            cur_lr = float(lr) * (0.4 + 0.6 * 0.5 * (1.0 + math.cos(math.pi * progress)))

            ep_lh_rewards: list[float] = []
            ep_fog_rewards: list[float] = []
            ep_fog_rets: list[float] = []
            ep_fog_passed: list[float] = []
            ep_fog_eff_lambdas: list[float] = []
            ep_update_stats: list[dict[str, float]] = []

            if use_lhopital and lh_gate is not None:
                shuffled_lh = list(lh_train_configs)
                rng.shuffle(shuffled_lh)
                for start in range(0, len(shuffled_lh), max(1, int(batch_episodes))):
                    batch_cfgs = shuffled_lh[start : start + max(1, int(batch_episodes))]
                    groups = [
                        _rollout_lhopital_group(
                            lh_env,
                            lh_gate,
                            cfg,
                            group_size=group_size,
                            rng=rng,
                        )
                        for cfg in batch_cfgs
                    ]
                    total_live_episodes += len(batch_cfgs) * group_size
                    for grp in groups:
                        ep_lh_rewards.extend(r.reward for r in grp)
                    upd = grpo_update_from_groups(
                        valve,
                        optimizer,
                        groups,
                        clip_eps=clip_eps,
                        beta_ent=beta_ent,
                        ppo_epochs=ppo_epochs,
                        lr_override=cur_lr,
                    )
                    ep_update_stats.append(upd)

            if use_fog and fog_backend is not None and fog_valve_gate is not None:
                shuffled_fog = list(fog_train_configs)
                rng.shuffle(shuffled_fog)
                for start in range(0, len(shuffled_fog), max(1, int(batch_episodes))):
                    batch_cfgs = shuffled_fog[start : start + max(1, int(batch_episodes))]
                    raw_groups = [
                        _rollout_fog_group(
                            fog_env,
                            fog_backend,
                            fog_valve_gate,
                            cfg,
                            group_size=group_size,
                            lambda_ret=0.0,
                            rng=rng,
                            max_latched_per_rollout=max_latched_per_rollout,
                            min_ret_denom=min_ret_denom,
                        )
                        for cfg in batch_cfgs
                    ]
                    total_live_episodes += len(batch_cfgs) * group_size
                    for grp in raw_groups:
                        ep_fog_passed.extend(1.0 if r.passed else 0.0 for r in grp)
                    rollout_obs_pass = (
                        sum(ep_fog_passed) / len(ep_fog_passed) if ep_fog_passed else 0.0
                    )
                    ramp_pass_rate = (
                        cur_det_fog_pass_rate if fog_ckpt_subset else rollout_obs_pass
                    )
                    eff_lambda_ret = compute_effective_lambda_ret(
                        ramp_pass_rate,
                        lambda_ret=lambda_ret,
                        ramp_low=sparsity_ramp_low,
                        ramp_high=sparsity_ramp_high,
                    )
                    ep_fog_eff_lambdas.append(eff_lambda_ret)
                    shaped_groups = _shape_fog_groups_with_effective_lambda(
                        raw_groups,
                        eff_lambda_ret,
                    )
                    for grp in shaped_groups:
                        ep_fog_rewards.extend(r.reward for r in grp)
                        ep_fog_rets.extend(r.retention_rate for r in grp)
                    upd = grpo_update_from_groups(
                        valve,
                        optimizer,
                        shaped_groups,
                        clip_eps=clip_eps,
                        beta_ent=beta_ent,
                        lambda_ret_rb=eff_lambda_ret,
                        min_ret_denom=min_ret_denom,
                        ppo_epochs=ppo_epochs,
                        lr_override=cur_lr,
                        min_entropy=min_entropy,
                        obs_pass_rate=ramp_pass_rate,
                        entropy_pass_cutoff=entropy_pass_cutoff,
                    )
                    ep_update_stats.append(upd)

            mean_ent = (
                sum(u["mean_entropy"] for u in ep_update_stats) / len(ep_update_stats)
                if ep_update_stats
                else 0.0
            )
            mean_gn = (
                sum(u["mean_grad_norm"] for u in ep_update_stats) / len(ep_update_stats)
                if ep_update_stats
                else 0.0
            )

            # Label-free deterministic checkpoint selection with Calibration Addendum #3:
            # Earliest / higher-entropy high-margin tie-break within `ckpt_tie_tol` (0.005)
            det_lh_obj = (
                _eval_lhopital_valve_unlabeled_objective(lh_env, lh_gate, lh_ckpt_subset)
                if (use_lhopital and lh_gate is not None)
                else 0.0
            )
            det_fog_obj, det_fog_pass_rate, det_fog_ret = (
                _eval_fog_valve_unlabeled_objective(
                    fog_env,
                    fog_backend,
                    fog_ckpt_subset,
                    lambda_ret=lambda_ret,
                    min_ret_denom=min_ret_denom,
                )
                if (use_fog and fog_backend is not None)
                else (0.0, 0.0, 0.0)
            )
            cur_det_fog_pass_rate = det_fog_pass_rate
            det_obj = det_lh_obj + det_fog_obj
            pass_tier = 1 if (use_fog and det_fog_pass_rate >= 0.85) else 0
            if float(ckpt_tie_tol) > 0.0:
                if pass_tier != best_pass_tier:
                    is_best = pass_tier > best_pass_tier
                elif use_fog and abs(det_fog_pass_rate - best_det_fog_pass_rate) > 1e-9:
                    is_best = det_fog_pass_rate > best_det_fog_pass_rate
                elif det_obj > best_obj + float(ckpt_tie_tol):
                    is_best = True
                elif abs(det_obj - best_obj) <= float(ckpt_tie_tol):
                    is_best = (best_epoch == 0) or (mean_ent > best_entropy + 1e-6)
                else:
                    is_best = False
            else:
                is_best = (pass_tier, det_obj) >= (best_pass_tier, best_obj)

            if is_best:
                best_pass_tier = pass_tier
                best_obj = det_obj
                best_det_fog_pass_rate = det_fog_pass_rate
                best_entropy = mean_ent
                best_epoch = ep_idx
                best_valve = valve.clone()

            ep_elapsed = max(0.0, time.perf_counter() - t_ep)
            ent_boost_steps = int(
                sum(1 for u in ep_update_stats if u.get("entropy_boost_active", 0.0) > 0.5)
            )
            ep_obs_pass_rate = (
                sum(ep_fog_passed) / len(ep_fog_passed) if ep_fog_passed else None
            )
            ep_mean_eff_lambda = (
                sum(ep_fog_eff_lambdas) / len(ep_fog_eff_lambdas) if ep_fog_eff_lambdas else None
            )
            ep_mean_fog_ret = sum(ep_fog_rets) / len(ep_fog_rets) if ep_fog_rets else None
            sens_tot = (
                (memo_scorer.memo_hits + memo_scorer.memo_misses)
                if memo_scorer is not None
                else 0
            )
            pol_tot = (
                (memo_generator.memo_hits + memo_generator.memo_misses)
                if memo_generator is not None
                else 0
            )
            sens_hit_rate = (memo_scorer.memo_hits / sens_tot) if (memo_scorer is not None and sens_tot > 0) else 0.0
            pol_hit_rate = (memo_generator.memo_hits / pol_tot) if (memo_generator is not None and pol_tot > 0) else 0.0
            ep_rec: dict[str, Any] = {
                "epoch": ep_idx,
                "lr": cur_lr,
                "mean_lhopital_rollout_reward": (
                    sum(ep_lh_rewards) / len(ep_lh_rewards) if ep_lh_rewards else None
                ),
                "mean_fog_rollout_reward": (
                    sum(ep_fog_rewards) / len(ep_fog_rewards) if ep_fog_rewards else None
                ),
                "mean_fog_rollout_retention": ep_mean_fog_ret,
                "obs_pass_rate": ep_obs_pass_rate,
                "effective_lambda_ret": ep_mean_eff_lambda,
                "det_lhopital_obj": float(det_lh_obj) if use_lhopital else None,
                "det_fog_obj": float(det_fog_obj) if use_fog else None,
                "det_fog_pass_rate": float(det_fog_pass_rate) if use_fog else None,
                "det_fog_retention": float(det_fog_ret) if use_fog else None,
                "det_total_obj": float(det_obj),
                "mean_entropy": float(mean_ent),
                "entropy_boost_steps": ent_boost_steps,
                "mean_grad_norm": float(mean_gn),
                "memo_sensor_hit_rate": float(sens_hit_rate) if use_fog else None,
                "memo_policy_hit_rate": float(pol_hit_rate) if use_fog else None,
                "is_best": bool(is_best),
                "elapsed_seconds": ep_elapsed,
            }
            epoch_history.append(ep_rec)
            fog_log = ""
            if use_fog:
                fog_log = (
                    f" | obs_pass={(ep_obs_pass_rate or 0.0) * 100:.1f}%"
                    f" eff_lam={(ep_mean_eff_lambda or 0.0):.2f}"
                    f" ret={(ep_mean_fog_ret or 0.0) * 100:.2f}%"
                    f" det_pass={det_fog_pass_rate * 100:.1f}%"
                    f" det_ret={det_fog_ret * 100:.2f}%"
                    f" memo_s={sens_hit_rate * 100:.0f}% memo_p={pol_hit_rate * 100:.0f}%"
                )
            print(
                f"[RLVR Epoch {ep_idx:02d}/{epochs}] lr={cur_lr:.4f} | "
                f"det_obj={det_obj:.3f} (lh={det_lh_obj:.2f}, fog={det_fog_obj:.2f}){fog_log} | "
                f"ent={mean_ent:.3f} (boost={ent_boost_steps}) | gnorm={mean_gn:.3f} | "
                f"{'BEST' if is_best else 'kept'} ({ep_elapsed:.2f}s)",
                flush=True,
            )

    # 6. Persist best valve checkpoints
    files_written: dict[str, str | None] = {
        "synaptic_valve_json": None,
        "lhopital_valve_json": None,
        "raw_valve_json": None,
        "rlvr_train_metrics_json": str(out_path / "rlvr_train_metrics.json"),
    }

    raw_valve_path = best_valve.save_json(out_path / "raw_valve.json")
    files_written["raw_valve_json"] = str(raw_valve_path)

    best_lh_gate: LHopitalSynapticValveGate | None = None
    if use_lhopital:
        best_lh_gate = LHopitalSynapticValveGate(
            valve=best_valve.clone(),
            threshold=threshold,
            window=window,
            training_seeds=lh_train_seeds,
            name="synaptic_valve_lhopital_rlvr",
        )
        lh_path = best_lh_gate.save_json(out_path / "lhopital_valve.json")
        files_written["lhopital_valve_json"] = str(lh_path)

    best_fog_gate_path: Path | None = None
    if use_fog:
        assert prior is not None
        best_fog_gate = SynapticValveGate(
            prior=prior,
            valve=best_valve.clone(),
            threshold=threshold,
            eps=eps,
            ema_alpha=ema_alpha,
            window=window,
            training_seeds=fog_train_seeds,
            unsupervised_scaler_seeds=fog_train_seeds,
            model=resolved_sensor_model,
            protocol=f"stage2b2_rlvr_grpo_{env_mode}",
        )
        best_fog_gate_path = best_fog_gate.save_json(out_path / "synaptic_valve.json")
        files_written["synaptic_valve_json"] = str(best_fog_gate_path)
    else:
        # In pure lhopital_gym mode, also save raw valve under synaptic_valve.json for convenience
        files_written["synaptic_valve_json"] = str(best_valve.save_json(out_path / "synaptic_valve.json"))

    # 7. Final post-training evaluation on unseen canonical splits (read-only!)
    final_eval: dict[str, Any] = {}
    if evaluate_unseen:
        if use_lhopital and best_lh_gate is not None:
            final_eval["lhopital_gym"] = evaluate_gate_suite(best_lh_gate, lh_eval_configs)
        if use_fog and evaluate_fog_unseen and best_fog_gate_path is not None:
            final_eval["fog_repo"] = run_stage2a_benchmark(
                a4_mode=a4_mode,
                policy_backend=policy_backend,
                model_id=model_id,
                sensor_model_id=resolved_sensor_model_id,
                adapter_path=adapter_path,
                gate_type="synaptic_valve",
                synaptic_valve_json=best_fog_gate_path,
                use_incremental_kv=use_incremental_kv,
                episodes=fog_eval_episodes,
                clear_ratio=0.5,
                snr_levels=fog_eval_snr_levels,
                seed_start=fog_eval_seed_start,
                max_steps=max_steps_fog,
                max_seq_len=max_seq_len,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                reward_weights=reward_weights,
                shared_hf_model=hf_model,
                shared_hf_tokenizer=hf_tok,
                shared_sensor_model=sensor_hf_model,
                shared_sensor_tokenizer=sensor_hf_tok,
                custom_scorer=custom_scorer,
                custom_generator=custom_generator,
            )

    if owns_sensor_model:  # pragma: no cover
        raw_scorer = None
        memo_scorer = None
        sensor_hf_model = None
        sensor_hf_tok = None
        gc.collect()
        torch_mod = sys.modules.get("torch")
        if torch_mod is not None and torch_mod.cuda.is_available():
            torch_mod.cuda.empty_cache()

    total_elapsed = max(0.0, time.perf_counter() - t_start)
    metrics: dict[str, Any] = {
        "stage": "stage2b2_rlvr_synaptic_valve",
        "env_mode": env_mode,
        "label_free": True,
        "policy_backend": policy_backend,
        "model": resolved_model,
        "sensor_model_id": resolved_sensor_model if use_fog else None,
        "adapter_path": str(adapter_path) if adapter_path is not None else None,
        "a4_mode": a4_mode if use_fog else None,
        "valve_architecture": {
            "feature_names": list(best_valve.feature_names),
            "input_dim": best_valve.input_dim,
            "hidden_dims": list(best_valve.hidden_dims),
            "num_parameters": best_valve.num_parameters,
            "unsupervised_scaler_rows": len(scaler_rows),
        },
        "hyperparams": {
            "group_size": int(group_size),
            "epochs": int(epochs),
            "batch_episodes": int(batch_episodes),
            "ppo_epochs": int(ppo_epochs),
            "clip_eps": float(clip_eps),
            "beta_ent": float(beta_ent),
            "min_entropy": float(min_entropy),
            "lambda_ret": float(lambda_ret),
            "sparsity_ramp_low": float(sparsity_ramp_low),
            "sparsity_ramp_high": float(sparsity_ramp_high),
            "write_bias_init": float(write_bias_init),
            "max_latched_per_rollout": (
                int(max_latched_per_rollout)
                if (max_latched_per_rollout is not None and int(max_latched_per_rollout) > 0)
                else None
            ),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "threshold": float(threshold),
            "window": int(window),
            "seed": int(seed),
        },
        "seeds": {
            "lhopital_train_range": list(lhopital_train_range) if use_lhopital else None,
            "lhopital_eval_range": list(lhopital_eval_range) if use_lhopital else None,
            "fog_train_range": list(fog_train_range) if use_fog else None,
            "fog_eval_range": (
                [fog_eval_seed_start, fog_eval_seed_start + fog_eval_episodes - 1]
                if use_fog
                else None
            ),
            "fog_cal_range": list(cal_seed_range) if (use_fog and prior_json is None) else None,
            "reserved_excluded": {
                "lhopital_eval": [0, 299],
                "fog_cal": [2980, 2999],
                "fog_canonical_eval": [3000, 3039],
                "fog_ood_snr98_eval": [4000, 4023],
                "fog_scaleup_eval": [5000, 5199],
            },
        },
        "memoization_stats": {
            "total_live_episodes": int(total_live_episodes),
            "memo_sensor_hits": int(memo_scorer.memo_hits) if memo_scorer is not None else 0,
            "memo_sensor_misses": int(memo_scorer.memo_misses) if memo_scorer is not None else 0,
            "memo_policy_hits": int(memo_generator.memo_hits) if memo_generator is not None else 0,
            "memo_policy_misses": int(memo_generator.memo_misses) if memo_generator is not None else 0,
        },
        "best_epoch": int(best_epoch),
        "best_det_obj": float(best_obj),
        "best_det_fog_pass_rate": float(best_det_fog_pass_rate) if use_fog else None,
        "init_det_obj": float(init_det_obj),
        "init_det_fog_pass_rate": float(init_det_fog_pass) if use_fog else None,
        "epochs": epoch_history,
        "initial_eval": initial_eval,
        "final_eval": final_eval,
        "files": files_written,
        "elapsed_seconds": total_elapsed,
        "contracts_sha256": _read_contracts_sha256(),
    }

    (out_path / "rlvr_train_metrics.json").write_text(
        json.dumps(metrics, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def format_rlvr_summary(metrics: dict[str, Any]) -> str:
    """Format a compact Markdown initial-vs-final comparison table for RLVR convergence."""
    lines: list[str] = [
        f"### Stage 2B-2 Label-Free RLVR Synaptic Valve (`env={metrics['env_mode']}`, "
        f"`params={metrics['valve_architecture']['num_parameters']}`, "
        f"`best_epoch={metrics['best_epoch']}/{metrics['hyperparams']['epochs']}`, "
        f"`elapsed={metrics['elapsed_seconds']:.2f}s`)",
        "",
    ]
    init_e = metrics.get("initial_eval", {})
    fin_e = metrics.get("final_eval", {})

    if "lhopital_gym" in init_e and "lhopital_gym" in fin_e:
        il = init_e["lhopital_gym"]
        fl = fin_e["lhopital_gym"]
        lines.extend(
            [
                "#### `lhopital_gym` Unseen Canonical Eval (`n=" + str(fl["num_episodes"]) + "`)",
                "| Stage | Pass Rate | Mean Reward | Fog Recall | Precond FPR | Osc FPR | Clear FPR | Ep CM |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
                f"| Initial (Random Valve) | {il['overall_pass_rate']*100:.1f}% | {il['mean_reward']:.3f} | {il['coupled_drift_recall']*100:.1f}% | {il['precondition_fpr']*100:.1f}% | {il['oscillation_fpr']*100:.1f}% | {il['fpr']*100:.1f}% | `TP={il['tp']} TN={il['tn']} FP={il['fp']} FN={il['fn']}` |",
                f"| **Final (Label-Free GRPO)** | **{fl['overall_pass_rate']*100:.1f}%** | **{fl['mean_reward']:.3f}** | **{fl['coupled_drift_recall']*100:.1f}%** | **{fl['precondition_fpr']*100:.1f}%** | **{fl['oscillation_fpr']*100:.1f}%** | **{fl['fpr']*100:.1f}%** | `TP={fl['tp']} TN={fl['tn']} FP={fl['fp']} FN={fl['fn']}` |",
                "",
            ]
        )

    if "fog_repo" in init_e and "fog_repo" in fin_e:
        ig = init_e["fog_repo"]
        fg = fin_e["fog_repo"]

        def _row(label: str, rep: dict[str, Any]) -> str:
            pr = rep["pass_rates"]
            mr = rep["mean_rewards"]
            cm = rep["episode_confusion"]
            tf = rep["stage2a_metrics"]["trace_filtering"]
            arch = rep["sft_decision_gate"]["archetype_short_pass_rates"]
            arch_s = f"{arch['config']*100:.0f}/{arch['lock']*100:.0f}/{arch['worker']*100:.0f}/{arch['diag']*100:.0f}%"
            return (
                f"| {label} | {pr['overall']*100:.1f}% / {pr['clear']*100:.1f}% / {pr['foggy']*100:.1f}% | "
                f"{mr['overall']:.3f} | {cm['fpr']*100:.1f}% | {tf['trace_line_retention_rate']*100:.2f}% | "
                f"`{arch_s}` | `TP={cm['tp']} TN={cm['tn']} FP={cm['fp']} FN={cm['fn']}` |"
            )

        lines.extend(
            [
                f"#### `FogRepoEnv` Unseen Canonical Eval (`n={fg['num_episodes']}`, `mode={fg['a4_mode']}`)",
                "| Stage | Pass (All/Clr/Fog) | Mean Reward | Clear FPR | Retention % | Arch (`c/l/w/d`) | Ep CM |",
                "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
                _row("Initial (Random Valve)", ig),
                _row("**Final (Label-Free GRPO)**", fg),
                "",
            ]
        )
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 2B-2 Strictly Label-Free RLVR (GRPO) Synaptic Valve Trainer."
    )
    parser.add_argument(
        "--env",
        choices=("lhopital_gym", "fog_repo", "joint"),
        default="joint",
        help="Training environment(s): 'lhopital_gym', 'fog_repo', or 'joint' (default).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("runs/stage2b2_rlvr_valve"),
        help="Output directory for synaptic_valve.json, lhopital_valve.json, and rlvr_train_metrics.json.",
    )
    parser.add_argument(
        "--policy-backend",
        choices=("hf", "mock"),
        default="mock",
        help="Policy & sensor backend for FogRepoEnv ('hf' on GPU or 'mock' on CPU).",
    )
    parser.add_argument("--model", default="Qwen/Qwen3-4B", help="Base HuggingFace policy model ID.")
    parser.add_argument(
        "--sensor-model-id",
        default=None,
        help="Optional separate frozen HF sensory ear model ID (e.g. Qwen/Qwen3-0.6B or Qwen/Qwen3-1.7B). Defaults to --model.",
    )
    parser.add_argument(
        "--adapter-path",
        type=Path,
        default=None,
        help="Optional PEFT LoRA adapter path (e.g., Stage 2B-1 LoRA reader).",
    )
    parser.add_argument(
        "--prior-json",
        type=Path,
        default=None,
        help="Optional pre-fitted disjoint positional_prior.json (avoids recalibration).",
    )
    parser.add_argument(
        "--cal-seed-range",
        type=parse_seed_range,
        default=(960, 979),
        help="Disjoint calibration seed range START:END when --prior-json is omitted (default: 960:979).",
    )
    parser.add_argument(
        "--lhopital-train-seeds",
        type=parse_seed_range,
        default=(1000, 1199),
        help="Disjoint lhopital_gym training seed range (default: 1000:1199).",
    )
    parser.add_argument(
        "--fog-train-seeds",
        type=parse_seed_range,
        default=(1000, 1079),
        help="Disjoint FogRepoEnv training seed range (default: 1000:1079).",
    )
    parser.add_argument(
        "--fog-snr",
        type=parse_snr_levels,
        default=(0.50, 0.80, 0.95, 0.98),
        help="Comma-separated SNR levels for FogRepoEnv RLVR training (default: 0.50,0.80,0.95,0.98).",
    )
    parser.add_argument(
        "--a4-mode",
        choices=("latched_trace", "structured_latch"),
        default="latched_trace",
        help="A4 prompt mode during FogRepoEnv RLVR training/eval (default: latched_trace).",
    )
    parser.add_argument("--max-seq-len", type=int, default=16384, help="Sensor max sequence length.")
    parser.add_argument("--max-new-tokens", type=int, default=384, help="Policy max new tokens.")
    parser.add_argument("--group-size", type=int, default=8, help="GRPO group size G (default: 8).")
    parser.add_argument("--epochs", type=int, default=10, help="GRPO training epochs (default: 10).")
    parser.add_argument("--batch-episodes", type=int, default=8, help="Episodes per GRPO update batch.")
    parser.add_argument("--ppo-epochs", type=int, default=2, help="PPO/GRPO inner epochs per batch.")
    parser.add_argument("--clip-eps", type=float, default=0.2, help="GRPO clip epsilon (default: 0.2).")
    parser.add_argument("--beta-ent", type=float, default=0.03, help="Entropy bonus coefficient (default: 0.03).")
    parser.add_argument(
        "--min-entropy",
        type=float,
        default=0.10,
        help="Adaptive write-head binary entropy floor while obs_pass_rate < 0.85 (default: 0.10).",
    )
    parser.add_argument("--lambda-ret", type=float, default=2.0, help="Observable retention penalty weight (default: 2.0).")
    parser.add_argument(
        "--sparsity-ramp-low",
        type=float,
        default=0.65,
        help="Observable pass rate below which conditional sparsity pauses at 0.0 (default: 0.65).",
    )
    parser.add_argument(
        "--sparsity-ramp-high",
        type=float,
        default=0.90,
        help="Observable pass rate above which conditional sparsity reaches full lambda_ret (default: 0.90).",
    )
    parser.add_argument(
        "--write-bias-init",
        type=float,
        default=-1.5,
        help="Initial write-head output bias logit (default: -1.5, ~18%% initial write prob).",
    )
    parser.add_argument(
        "--max-latched-per-rollout",
        type=int,
        default=12,
        help="Per-step stochastic rollout safety cap keeping top-p_write sampled lines (default: 12; 0 disables).",
    )
    parser.add_argument("--lr", type=float, default=5e-3, help="Peak AdamW learning rate (default: 5e-3).")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
    parser.add_argument("--no-incremental-kv", action="store_true", help="Disable incremental KV caching.")
    parser.add_argument(
        "--skip-unseen-eval",
        action="store_true",
        help="Skip initial/final canonical unseen evaluation suites.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    max_latched = int(args.max_latched_per_rollout) if int(args.max_latched_per_rollout) > 0 else None
    metrics = train_stage2b2_rlvr_valve(
        env_mode=args.env,
        output_dir=args.output_dir,
        policy_backend=args.policy_backend,
        model_id=args.model,
        sensor_model_id=args.sensor_model_id,
        adapter_path=args.adapter_path,
        prior_json=args.prior_json,
        cal_seed_range=args.cal_seed_range,
        lhopital_train_range=args.lhopital_train_seeds,
        fog_train_range=args.fog_train_seeds,
        fog_snr_levels=args.fog_snr,
        a4_mode=args.a4_mode,
        max_seq_len=args.max_seq_len,
        max_new_tokens=args.max_new_tokens,
        group_size=args.group_size,
        epochs=args.epochs,
        batch_episodes=args.batch_episodes,
        ppo_epochs=args.ppo_epochs,
        clip_eps=args.clip_eps,
        beta_ent=args.beta_ent,
        min_entropy=args.min_entropy,
        lambda_ret=args.lambda_ret,
        sparsity_ramp_low=args.sparsity_ramp_low,
        sparsity_ramp_high=args.sparsity_ramp_high,
        write_bias_init=args.write_bias_init,
        max_latched_per_rollout=max_latched,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        use_incremental_kv=not args.no_incremental_kv,
        evaluate_unseen=not args.skip_unseen_eval,
    )
    print(format_rlvr_summary(metrics))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
