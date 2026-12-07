#!/usr/bin/env python3
"""Greenfield Experiment 2.1b: Peripheral-to-Foveal Cascade (`0.6B -> 4B -> 4B Cortex`).

Tests whether a two-stage peripheral-to-foveal cascade:
  - Peripheral `Qwen/Qwen3-0.6B` (streaming KV-cropped across 100% of telemetry) ->
  - Anchor-Cached `Qwen/Qwen3-4B` Foveal Verifier (`with policy_model.disable_adapter():`,
    `0.0 MB` extra model weights, woken ONLY on the ~2%–5% peripheral candidate spans) ->
  - Unchanged Stage 2B-1 `Qwen/Qwen3-4B` LoRA Cortex
separates structured benign SRE domain novelty ("Striped Go Board" idioms) from true
contract-breaking causal drift while preserving `0.6B`-class wall-clock latency & compute.

Three checkpointed phases (each writes a verified `done.marker` and fires `on_phase_complete`):
  1. `phase1_cascade_rlvr`:
     - Live `verify_anchor_cache_parity` on `HFAnchorFovealScorer` (`R4` & `R6`).
     - Label-free GRPO (`R5` + Exp 2.1 Calibration Addendum: `max(lines, 100)` balanced
       sparsity denominator, unconditional `min_entropy=0.08`, earliest high-margin `0.005`
       checkpoint tie-break, `--lambda-zoom 0.25` foveal compute tax) on disjoint `1000..1031`
       (`n=32`, mixed 50% plain + 50% `TRAIN_CONFOUNDER_TEMPLATES`, `G=8`, `6` epochs).
     - Clean ablation: `Solo-0.6B` RLVR trained on the exact same mixed confounder distribution
       and Calibration Addendum recipe (sharing memoized `0.6B` sensor + `4B` policy caches).
  2. `phase2_three_split_matrix`:
     - Cross-scale epistemic physics probe (`epistemic_physics_split_c.json`) across
       (a) 3-UUID white noise, (b) unseen benign confounders, and (c) true 1st-onset causal faults.
     - Head-to-head evaluation of `A2-LoRA`, `P1.3.2 4B Solo`, `Exp 2.1 0.6B Solo`,
       `Exp 2.1b 0.6B Solo (Conf-Trained)`, and `Exp 2.1b 0.6B->4B Foveal Cascade` across:
       * Split A: Canonical Unseen (`3000..3039`, `n=40`)
       * Split B: OOD `SNR=0.98` White-Noise (`4000..4023`, `n=24`)
       * Split C: OOD `SNR=0.98` + Unseen Striped Go Board Confounders (`4000..4023`, `n=24`)
  3. `phase3_matched_gpu_benchmark`:
     - Matched-GPU 3-way stopwatch (`0.6B periph` + `4B foveal` + `4B policy`) & single-deployment
       peak CUDA VRAM audit across all arms on `SNR=0.98` (`4000..4011`, `n=12`) and
       `SNR=0.98 + Striped Go Board` (`4000..4011`, `n=12`).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import gc
import json
import math
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

# Ensure repo root is importable when invoked as ./scripts/exp21b_foveal_cascade.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    EpisodeConfig,
    EpisodeRegime,
    EpisodeSummary,
    FogArchetype,
    NOISE_EVENT_KINDS,
    ObservationArm,
    TraceEvent,
)
from fog_gym.env import FogRepoEnv
from fog_gym.metrics.reward_and_gate import DEFAULT_REWARD_WEIGHTS, RewardWeights
from fog_gym.metrics.scorer import aggregate_episode_summaries
from fog_gym.runner.harness import _read_contracts_sha256, build_balanced_schedule, run_episode

from a4_memory.backend import (
    A4LatchAgentBackend,
    BaselinePolicyAgentBackend,
    HFPolicyGenerator,
    MockA4PolicyGenerator,
    PolicyGenerator,
    load_frozen_hf_sensor_model,
    load_shared_hf_model,
)
from a4_memory.confounder_stress import (
    ConfounderStressEnv,
    assert_confounder_banks_disjoint,
)
from a4_memory.foveal_cascade import (
    AnchorFovealScorer,
    CASCADE_FEATURE_NAMES,
    CascadeGRPORollout,
    FOVEAL_CROSS_SCALE_FEATURES,
    FovealCascadeAgentBackend,
    FovealCascadeGate,
    FovealCascadeSynapticValve,
    HFAnchorFovealScorer,
    MemoizedAnchorFovealScorer,
    MockAnchorFovealScorer,
    PERIPHERAL_FEATURE_NAMES,
    cascade_grpo_update_from_groups,
    verify_anchor_cache_parity,
)
from a4_memory.latch import WorkingMemoryLatch
from a4_memory.sensor import (
    HFOnlineTraceScorer,
    MockOnlineTraceScorer,
    OnlineTraceScorer,
    PositionalPrior,
    PriorSeededLHopitalGate,
    extract_task_block,
    infer_model_params_billions,
)
from a4_memory.spectral import (
    compute_cross_step_ac_spectrum,
    extract_intra_line_spectral_features,
)
from a4_memory.synaptic_valve import (
    SynapticValveGate,
    ValveAdamW,
    build_valve_feature_vector,
    sanitize_valve_feature_value,
)
from scripts.build_stage2b1_sft_data import ALL_RESERVED_SEEDS
from scripts.colab_trace_surprise import compute_roc_auc
from scripts.run_a4_stage2a import (
    calibrate_unsupervised_prior_on_disjoint_seeds,
    compute_sft_decision_gate,
)
from scripts.train_stage2b2_rlvr_valve import (
    MemoizedOnlineTraceScorer,
    MemoizedPolicyGenerator,
    compute_effective_lambda_ret,
    train_stage2b2_rlvr_valve,
)

DEFAULT_PERIPH_MODEL_ID = "Qwen/Qwen3-0.6B"
DEFAULT_POLICY_MODEL_ID = "Qwen/Qwen3-4B"

_PROTECTED_OUTPUT_SUBDIRS: frozenset[str] = frozenset(
    {
        "stage2b2_unified",
        "stage2b2_p132_fog_rlvr",
        "stage2b2_exp21_asymmetric_ear",
    }
)


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


def _write_done_marker(phase_dir: Path, payload: Mapping[str, Any]) -> Path:
    return _write_json(phase_dir / "done.marker", {"status": "done", **payload})


def _is_phase_done(phase_dir: Path, required_files: Sequence[Path]) -> bool:
    if not (phase_dir / "done.marker").is_file():
        return False
    return all(Path(p).is_file() for p in required_files)


def _cuda_release() -> None:
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
        torch_mod.cuda.synchronize()


def _mixed_train_confounder_enabled(cfg: EpisodeConfig) -> bool:
    """Deterministic balanced 50/50 split across Clear & Foggy pairs (`(seed % 4) in {0, 1}`)."""
    return (int(cfg.seed) % 4) in (0, 1)


def make_mixed_train_env(
    *,
    reward_weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
    min_confounders: int = 16,
    max_confounders: int = 24,
) -> ConfounderStressEnv:
    """Create R1/R2-safe mixed plain + `TRAIN_CONFOUNDER_TEMPLATES` training environment."""
    return ConfounderStressEnv(
        bank="train",
        min_per_episode=min_confounders,
        max_per_episode=max_confounders,
        reward_weights=reward_weights,
        enabled_for_config=_mixed_train_confounder_enabled,
        enforce_seed_bank_disjointness=True,
    )


def make_eval_confounder_env(
    *,
    reward_weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
    min_confounders: int = 16,
    max_confounders: int = 24,
) -> ConfounderStressEnv:
    """Create R1/R2-safe unseen `EVAL_UNSEEN_CONFOUNDER_TEMPLATES` evaluation environment."""
    return ConfounderStressEnv(
        bank="eval",
        min_per_episode=min_confounders,
        max_per_episode=max_confounders,
        reward_weights=reward_weights,
        enabled_for_config=None,
        enforce_seed_bank_disjointness=True,
    )


# ---------------------------------------------------------------------------
# Phase 1: Strictly Label-Free Cascade RLVR Trainer (`R5` + Calibration Addendum)
# ---------------------------------------------------------------------------


def _collect_unsupervised_cascade_features(
    configs: Sequence[EpisodeConfig],
    *,
    periph_scorer: OnlineTraceScorer,
    periph_prior: PositionalPrior,
    foveal_scorer: AnchorFovealScorer,
    env_factory: Callable[[], Any],
    eps: float = 0.50,
    ema_alpha: float = 0.20,
    window: int = 8,
    k_anchor: int = 6,
    top_k_per_episode: int = 8,
    include_prev_context_line: bool = True,
) -> tuple[list[list[float]], list[list[float]]]:
    """Collect strictly unsupervised 14-dim peripheral and 19-dim cascade scaler rows (ZERO labels)."""
    periph_rows: list[list[float]] = []
    foveal_rows: list[list[float]] = []

    with env_factory() as env:
        for cfg in configs:
            periph_scorer.reset_episode()
            foveal_scorer.reset_episode()
            lh_gate = PriorSeededLHopitalGate(prior=periph_prior, eps=eps, ema_alpha=ema_alpha)
            lh_history: list[float] = []
            obs = env.reset(config=cfg)
            task_block = extract_task_block(obs)
            cursor = 0
            ep_records: list[tuple[int, str, float, float, list[float]]] = []

            for cmd in (None, ActionCommand.STAGE_RELEASE, ActionCommand.INSPECT_STATUS):
                if cmd is not None:
                    if obs.done:
                        break
                    obs, _rew, _done, _info = env.step(
                        AgentAction(command=cmd, horizon=ActionHorizon.MACRO_COMMIT),
                        policy_name="exp21b_unsupervised_scaler",
                    )
                total_raw = len(obs.raw_micro_trace)
                if total_raw <= cursor:
                    continue
                batch = periph_scorer.score_new_lines(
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
                    p_vec = build_valve_feature_vector(
                        lh=lh,
                        intra_features=intra,
                        cross_step_features=ac,
                        feature_names=PERIPHERAL_FEATURE_NAMES,
                    )
                    periph_rows.append(p_vec)
                    ep_records.append(
                        (int(sl.line_index), sl.text, float(sl.mean_nll), float(lh), p_vec)
                    )

            if not ep_records:
                continue
            # Strictly unsupervised: select top-K highest-lh lines (plus 2 routine lines for scaler spread)
            sorted_by_lh = sorted(ep_records, key=lambda r: r[3], reverse=True)
            top_recs = sorted_by_lh[: min(top_k_per_episode, len(sorted_by_lh))]
            low_recs = sorted_by_lh[-min(2, len(sorted_by_lh)) :]
            chosen_indices = {r[0] for r in top_recs} | {r[0] for r in low_recs}
            anchor_lines = [r[1] for r in ep_records if r[0] not in chosen_indices][:k_anchor]
            if not anchor_lines:
                anchor_lines = [r[1] for r in ep_records[:k_anchor]]

            cum_lines = obs.raw_micro_trace
            for line_idx, text, mean_nll_06, lh_06, p_vec in ep_records:
                if line_idx not in chosen_indices:
                    continue
                span: list[str] = []
                if include_prev_context_line and line_idx > 0 and line_idx - 1 < len(cum_lines):
                    prev_ln = str(cum_lines[line_idx - 1])
                    if (not anchor_lines) or prev_ln != anchor_lines[-1]:
                        span.append(prev_ln)
                span.append(text)
                fov_res = foveal_scorer.score_candidate(
                    task_block=task_block,
                    anchor_lines=anchor_lines,
                    span_lines=span,
                    candidate_line_index=line_idx,
                    periph_mean_nll=mean_nll_06,
                    periph_lh=lh_06,
                )
                f_map = fov_res.cross_scale_feature_map()
                f_vec = list(p_vec) + [
                    sanitize_valve_feature_value(name, f_map[name])
                    for name in FOVEAL_CROSS_SCALE_FEATURES
                ]
                foveal_rows.append(f_vec)

    periph_scorer.reset_episode()
    foveal_scorer.reset_episode()
    return periph_rows, foveal_rows


def _rollout_cascade_group(
    env: Any,
    backend: FovealCascadeAgentBackend,
    cascade_gate: FovealCascadeGate,
    config: EpisodeConfig,
    *,
    group_size: int,
    rng: random.Random,
    max_zoom_per_step: int = 10,
    max_latched_per_rollout: int = 12,
    min_ret_denom: int = 100,
) -> list[CascadeGRPORollout]:
    """Collect `group_size` strictly label-free stochastic cascade rollouts."""
    rollouts: list[CascadeGRPORollout] = []
    denom_floor = max(1, int(min_ret_denom))
    cascade_gate.set_stochastic(
        True,
        rng,
        max_zoom_per_step=max_zoom_per_step,
        max_latched_per_rollout=max_latched_per_rollout,
    )
    try:
        for _ in range(group_size):
            traj = run_episode(env, backend, config)
            p_decs, f_decs = cascade_gate.consume_episode_decisions()
            ep_summary = traj["episode_summary"]
            env_reward = float(ep_summary["total_reward"])
            passed = bool(ep_summary.get("passed", False))
            total_lines = max(
                int(backend.latch.total_lines_seen),
                int(cascade_gate.episode_periph_lines_seen),
            )
            ret_rate = float(backend.latch.retention_rate)
            bal_ret = (
                float(backend.latch.latched_count) / float(max(total_lines, denom_floor))
                if total_lines > 0
                else 0.0
            )
            zoom_rate = float(cascade_gate.episode_foveal_zoom_rate)
            bal_zoom = (
                float(cascade_gate.episode_foveal_zoomed_count)
                / float(max(total_lines, denom_floor))
                if total_lines > 0
                else 0.0
            )
            rollouts.append(
                CascadeGRPORollout(
                    reward=env_reward,
                    periph_decisions=tuple(p_decs),
                    foveal_decisions=tuple(f_decs),
                    retention_rate=ret_rate,
                    balanced_retention=bal_ret,
                    zoom_rate=zoom_rate,
                    balanced_zoom=bal_zoom,
                    total_lines_seen=total_lines,
                    env_reward=env_reward,
                    passed=passed,
                )
            )
    finally:
        cascade_gate.set_stochastic(False)
    return rollouts


def _shape_cascade_groups(
    groups: Sequence[Sequence[CascadeGRPORollout]],
    *,
    effective_lambda_ret: float,
    effective_lambda_zoom: float,
) -> list[list[CascadeGRPORollout]]:
    lam_r = float(effective_lambda_ret)
    lam_z = float(effective_lambda_zoom)
    return [
        [
            CascadeGRPORollout(
                reward=float(r.env_reward) - lam_r * float(r.balanced_retention) - lam_z * float(r.balanced_zoom),
                periph_decisions=r.periph_decisions,
                foveal_decisions=r.foveal_decisions,
                retention_rate=r.retention_rate,
                balanced_retention=r.balanced_retention,
                zoom_rate=r.zoom_rate,
                balanced_zoom=r.balanced_zoom,
                total_lines_seen=r.total_lines_seen,
                env_reward=r.env_reward,
                passed=r.passed,
            )
            for r in grp
        ]
        for grp in groups
    ]


def _eval_cascade_unlabeled_objective(
    env: Any,
    backend: FovealCascadeAgentBackend,
    cascade_gate: FovealCascadeGate,
    configs: Sequence[EpisodeConfig],
    *,
    lambda_ret: float,
    lambda_zoom: float,
    min_ret_denom: int = 100,
) -> tuple[float, float, float, float]:
    """Deterministic label-free stats `(mean_obj, pass_rate, mean_ret, mean_zoom)`."""
    if not configs:
        return 0.0, 0.0, 0.0, 0.0
    tot_obj = 0.0
    tot_pass = 0
    tot_ret = 0.0
    tot_zoom = 0.0
    denom_floor = max(1, int(min_ret_denom))
    for cfg in configs:
        traj = run_episode(env, backend, cfg)
        ep_summary = traj["episode_summary"]
        env_r = float(ep_summary["total_reward"])
        passed = bool(ep_summary.get("passed", False))
        total_lines = max(
            int(backend.latch.total_lines_seen),
            int(cascade_gate.episode_periph_lines_seen),
        )
        ret = float(backend.latch.retention_rate)
        bal_ret = (
            float(backend.latch.latched_count) / float(max(total_lines, denom_floor))
            if total_lines > 0
            else 0.0
        )
        zoom = float(cascade_gate.episode_foveal_zoom_rate)
        bal_zoom = (
            float(cascade_gate.episode_foveal_zoomed_count) / float(max(total_lines, denom_floor))
            if total_lines > 0
            else 0.0
        )
        tot_obj += env_r - float(lambda_ret) * bal_ret - float(lambda_zoom) * bal_zoom
        tot_pass += 1 if passed else 0
        tot_ret += ret
        tot_zoom += zoom
    n = float(len(configs))
    return tot_obj / n, tot_pass / n, tot_ret / n, tot_zoom / n


def train_foveal_cascade_rlvr(
    *,
    output_dir: Path | str,
    periph_scorer: MemoizedOnlineTraceScorer,
    foveal_scorer: MemoizedAnchorFovealScorer,
    policy_generator: MemoizedPolicyGenerator,
    periph_prior: PositionalPrior,
    four_b_prior: PositionalPrior | None = None,
    env_factory: Callable[[], Any] = make_mixed_train_env,
    train_seed_range: tuple[int, int] = (1000, 1031),
    snr_levels: Sequence[float] = (0.50, 0.80, 0.95, 0.98),
    a4_mode: str = "latched_trace",
    group_size: int = 8,
    epochs: int = 6,
    batch_episodes: int = 8,
    ppo_epochs: int = 4,
    clip_eps: float = 0.2,
    lr: float = 5e-3,
    weight_decay: float = 1e-4,
    beta_ent: float = 0.03,
    min_entropy: float = 0.08,
    lambda_ret: float = 2.0,
    lambda_zoom: float = 0.25,
    min_ret_denom: int = 100,
    ckpt_tie_tol: float = 0.005,
    sparsity_ramp_low: float = 0.65,
    sparsity_ramp_high: float = 0.90,
    zoom_bias_init: float = -1.8,
    zoom_lh_init_scale: float = 1.5,
    write_bias_init: float = 0.0,
    max_zoom_per_step: int = 10,
    max_latched_per_rollout: int = 12,
    k_anchor: int = 6,
    include_prev_context_line: bool = True,
    seed: int = 42,
    periph_model_id: str = DEFAULT_PERIPH_MODEL_ID,
    foveal_model_id: str = DEFAULT_POLICY_MODEL_ID,
) -> dict[str, Any]:
    """Train `FovealCascadeSynapticValve` strictly via label-free GRPO (`R5`)."""
    train_seeds = list(range(train_seed_range[0], train_seed_range[1] + 1))
    overlap = sorted(set(train_seeds).intersection(ALL_RESERVED_SEEDS))
    if overlap:
        raise ValueError(f"R2 seed violation: cascade train seeds overlap reserved seeds {overlap}")
    periph_prior.assert_disjoint_from(ALL_RESERVED_SEEDS)
    if four_b_prior is not None:
        four_b_prior.assert_disjoint_from(ALL_RESERVED_SEEDS)

    t_start = time.perf_counter()
    rng = random.Random(int(seed))
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_configs = build_balanced_schedule(
        num_episodes=len(train_seeds),
        clear_ratio=0.5,
        snr_levels=snr_levels,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=train_seed_range[0],
        max_steps=12,
    )

    cascade_valve = FovealCascadeSynapticValve.create_random(
        seed=seed,
        zoom_bias_init=zoom_bias_init,
        zoom_lh_init_scale=zoom_lh_init_scale,
        write_bias_init=write_bias_init,
    )

    periph_rows, foveal_rows = _collect_unsupervised_cascade_features(
        train_configs,
        periph_scorer=periph_scorer,
        periph_prior=periph_prior,
        foveal_scorer=foveal_scorer,
        env_factory=env_factory,
        k_anchor=k_anchor,
        include_prev_context_line=include_prev_context_line,
    )
    cascade_valve.periph_valve.fit_unsupervised_scaler(periph_rows)
    if foveal_rows:
        cascade_valve.foveal_valve.fit_unsupervised_scaler(foveal_rows)

    cascade_gate = FovealCascadeGate(
        periph_prior=periph_prior,
        foveal_scorer=foveal_scorer,
        cascade_valve=cascade_valve,
        four_b_prior=four_b_prior,
        k_anchor=k_anchor,
        include_prev_context_line=include_prev_context_line,
        training_seeds=train_seeds,
        unsupervised_scaler_seeds=train_seeds,
        periph_model=periph_model_id,
        foveal_model=foveal_model_id,
    )
    backend = FovealCascadeAgentBackend(
        periph_scorer=periph_scorer,
        cascade_gate=cascade_gate,
        generator=policy_generator,
        mode=a4_mode,
        latch=WorkingMemoryLatch(),
        max_history_turns=12,
        name=f"rlvr_cascade:{periph_model_id}->{foveal_model_id}",
    )

    p_opt = ValveAdamW(cascade_valve.periph_valve, lr=lr, weight_decay=weight_decay, max_grad_norm=1.0)
    f_opt = ValveAdamW(cascade_valve.foveal_valve, lr=lr, weight_decay=weight_decay, max_grad_norm=1.0)

    best_valve = cascade_valve.clone()
    best_pass_tier = 0
    best_det_pass = 0.0
    best_obj = float("-inf")
    best_entropy = float("-inf")
    best_epoch = 0
    epoch_history: list[dict[str, Any]] = []
    total_live_episodes = 0

    ckpt_subset = train_configs[: min(32, len(train_configs))]

    with env_factory() as train_env:
        init_obj, init_pass, init_ret, init_zoom = _eval_cascade_unlabeled_objective(
            train_env,
            backend,
            cascade_gate,
            ckpt_subset,
            lambda_ret=lambda_ret,
            lambda_zoom=lambda_zoom,
            min_ret_denom=min_ret_denom,
        )
        best_obj = init_obj
        best_det_pass = init_pass
        cur_det_pass = init_pass
        best_pass_tier = 1 if init_pass >= 0.85 else 0

        for ep_idx in range(1, int(epochs) + 1):
            t_ep = time.perf_counter()
            progress = (ep_idx - 1) / max(1, int(epochs) - 1) if epochs > 1 else 0.0
            cur_lr = float(lr) * (0.4 + 0.6 * 0.5 * (1.0 + math.cos(math.pi * progress)))

            shuffled = list(train_configs)
            rng.shuffle(shuffled)
            ep_passed: list[float] = []
            ep_rets: list[float] = []
            ep_zooms: list[float] = []
            ep_eff_lam_r: list[float] = []
            ep_eff_lam_z: list[float] = []
            ep_upds: list[dict[str, float]] = []

            for start in range(0, len(shuffled), max(1, int(batch_episodes))):
                batch_cfgs = shuffled[start : start + max(1, int(batch_episodes))]
                raw_groups = [
                    _rollout_cascade_group(
                        train_env,
                        backend,
                        cascade_gate,
                        cfg,
                        group_size=group_size,
                        rng=rng,
                        max_zoom_per_step=max_zoom_per_step,
                        max_latched_per_rollout=max_latched_per_rollout,
                        min_ret_denom=min_ret_denom,
                    )
                    for cfg in batch_cfgs
                ]
                total_live_episodes += len(batch_cfgs) * group_size
                for grp in raw_groups:
                    ep_passed.extend(1.0 if r.passed else 0.0 for r in grp)

                ramp_pass = cur_det_pass if ckpt_subset else (
                    sum(ep_passed) / len(ep_passed) if ep_passed else 0.0
                )
                eff_lam_r = compute_effective_lambda_ret(
                    ramp_pass,
                    lambda_ret=lambda_ret,
                    ramp_low=sparsity_ramp_low,
                    ramp_high=sparsity_ramp_high,
                )
                eff_lam_z = compute_effective_lambda_ret(
                    ramp_pass,
                    lambda_ret=lambda_zoom,
                    ramp_low=sparsity_ramp_low,
                    ramp_high=sparsity_ramp_high,
                )
                ep_eff_lam_r.append(eff_lam_r)
                ep_eff_lam_z.append(eff_lam_z)
                shaped_groups = _shape_cascade_groups(
                    raw_groups,
                    effective_lambda_ret=eff_lam_r,
                    effective_lambda_zoom=eff_lam_z,
                )
                for grp in shaped_groups:
                    ep_rets.extend(r.retention_rate for r in grp)
                    ep_zooms.extend(r.zoom_rate for r in grp)

                upd = cascade_grpo_update_from_groups(
                    cascade_valve,
                    p_opt,
                    f_opt,
                    shaped_groups,
                    clip_eps=clip_eps,
                    beta_ent=beta_ent,
                    lambda_ret_rb=eff_lam_r,
                    lambda_zoom_rb=eff_lam_z,
                    min_ret_denom=min_ret_denom,
                    ppo_epochs=ppo_epochs,
                    lr_override=cur_lr,
                    min_entropy=min_entropy,
                )
                ep_upds.append(upd)

            mean_p_ent = (
                sum(u["mean_periph_entropy"] for u in ep_upds) / len(ep_upds) if ep_upds else 0.0
            )
            mean_f_ent = (
                sum(u["mean_foveal_entropy"] for u in ep_upds) / len(ep_upds) if ep_upds else 0.0
            )
            mean_ent = 0.5 * (mean_p_ent + mean_f_ent)
            mean_gn = sum(u["mean_grad_norm"] for u in ep_upds) / len(ep_upds) if ep_upds else 0.0
            boost_steps = int(
                sum(
                    1
                    for u in ep_upds
                    if (u.get("periph_ent_boost", 0.0) > 0.5 or u.get("foveal_ent_boost", 0.0) > 0.5)
                )
            )

            det_obj, det_pass, det_ret, det_zoom = _eval_cascade_unlabeled_objective(
                train_env,
                backend,
                cascade_gate,
                ckpt_subset,
                lambda_ret=lambda_ret,
                lambda_zoom=lambda_zoom,
                min_ret_denom=min_ret_denom,
            )
            cur_det_pass = det_pass
            pass_tier = 1 if det_pass >= 0.85 else 0

            # Calibration Addendum #3: Earliest / higher-entropy high-margin tie-break (`0.005`)
            if pass_tier != best_pass_tier:
                is_best = pass_tier > best_pass_tier
            elif abs(det_pass - best_det_pass) > 1e-9:
                is_best = det_pass > best_det_pass
            elif det_obj > best_obj + float(ckpt_tie_tol):
                is_best = True
            elif abs(det_obj - best_obj) <= float(ckpt_tie_tol):
                is_best = (best_epoch == 0) or (mean_ent > best_entropy + 1e-6)
            else:
                is_best = False

            if is_best:
                best_pass_tier = pass_tier
                best_det_pass = det_pass
                best_obj = det_obj
                best_entropy = mean_ent
                best_epoch = ep_idx
                best_valve = cascade_valve.clone()

            ep_elapsed = round(time.perf_counter() - t_ep, 2)
            s_tot = periph_scorer.memo_hits + periph_scorer.memo_misses
            f_tot = foveal_scorer.memo_hits + foveal_scorer.memo_misses
            p_tot = policy_generator.memo_hits + policy_generator.memo_misses
            ep_rec = {
                "epoch": ep_idx,
                "lr": float(cur_lr),
                "obs_pass_rate": sum(ep_passed) / len(ep_passed) if ep_passed else 0.0,
                "effective_lambda_ret": sum(ep_eff_lam_r) / len(ep_eff_lam_r) if ep_eff_lam_r else 0.0,
                "effective_lambda_zoom": sum(ep_eff_lam_z) / len(ep_eff_lam_z) if ep_eff_lam_z else 0.0,
                "mean_rollout_ret": sum(ep_rets) / len(ep_rets) if ep_rets else 0.0,
                "mean_rollout_zoom": sum(ep_zooms) / len(ep_zooms) if ep_zooms else 0.0,
                "det_pass_rate": float(det_pass),
                "det_ret": float(det_ret),
                "det_zoom": float(det_zoom),
                "det_obj": float(det_obj),
                "mean_periph_entropy": float(mean_p_ent),
                "mean_foveal_entropy": float(mean_f_ent),
                "mean_entropy": float(mean_ent),
                "entropy_boost_steps": boost_steps,
                "mean_grad_norm": float(mean_gn),
                "memo_periph_hit_rate": periph_scorer.memo_hits / s_tot if s_tot > 0 else 0.0,
                "memo_foveal_hit_rate": foveal_scorer.memo_hits / f_tot if f_tot > 0 else 0.0,
                "memo_policy_hit_rate": policy_generator.memo_hits / p_tot if p_tot > 0 else 0.0,
                "is_best": bool(is_best),
                "elapsed_seconds": ep_elapsed,
            }
            epoch_history.append(ep_rec)
            print(
                f"[Cascade RLVR Ep {ep_idx:02d}/{epochs}] lr={cur_lr:.4f} | det_obj={det_obj:.3f} "
                f"det_pass={det_pass*100:.1f}% det_ret={det_ret*100:.2f}% det_zoom={det_zoom*100:.2f}% | "
                f"obs_pass={ep_rec['obs_pass_rate']*100:.1f}% lam_r={ep_rec['effective_lambda_ret']:.2f} "
                f"lam_z={ep_rec['effective_lambda_zoom']:.2f} | "
                f"ent={mean_p_ent:.3f}/{mean_f_ent:.3f} (boost={boost_steps}) | "
                f"memo={ep_rec['memo_periph_hit_rate']*100:.0f}%/{ep_rec['memo_foveal_hit_rate']*100:.0f}%/{ep_rec['memo_policy_hit_rate']*100:.0f}% | "
                f"{'BEST' if is_best else 'kept'} ({ep_elapsed:.1f}s)",
                flush=True,
            )

    best_gate = FovealCascadeGate(
        periph_prior=periph_prior,
        foveal_scorer=foveal_scorer,
        cascade_valve=best_valve.clone(),
        four_b_prior=four_b_prior,
        k_anchor=k_anchor,
        include_prev_context_line=include_prev_context_line,
        training_seeds=train_seeds,
        unsupervised_scaler_seeds=train_seeds,
        periph_model=periph_model_id,
        foveal_model=foveal_model_id,
    )
    gate_path = best_gate.save_json(out_path / "foveal_cascade_gate.json")

    metrics = {
        "stage": "exp21b_foveal_cascade_rlvr",
        "label_free": True,
        "periph_model_id": periph_model_id,
        "foveal_model_id": foveal_model_id,
        "num_parameters": best_valve.num_parameters,
        "periph_params": best_valve.periph_valve.num_parameters,
        "foveal_params": best_valve.foveal_valve.num_parameters,
        "unsupervised_scaler_rows": {
            "periph": len(periph_rows),
            "foveal": len(foveal_rows),
        },
        "hyperparams": {
            "group_size": int(group_size),
            "epochs": int(epochs),
            "batch_episodes": int(batch_episodes),
            "ppo_epochs": int(ppo_epochs),
            "lr": float(lr),
            "beta_ent": float(beta_ent),
            "min_entropy": float(min_entropy),
            "lambda_ret": float(lambda_ret),
            "lambda_zoom": float(lambda_zoom),
            "min_ret_denom": int(min_ret_denom),
            "ckpt_tie_tol": float(ckpt_tie_tol),
            "k_anchor": int(k_anchor),
            "include_prev_context_line": bool(include_prev_context_line),
            "seed": int(seed),
        },
        "train_seed_range": list(train_seed_range),
        "init_det_obj": float(init_obj),
        "init_det_pass": float(init_pass),
        "init_det_ret": float(init_ret),
        "init_det_zoom": float(init_zoom),
        "best_epoch": int(best_epoch),
        "best_det_obj": float(best_obj),
        "best_det_pass_rate": float(best_det_pass),
        "total_live_episodes": int(total_live_episodes),
        "memoization_stats": {
            "periph_hits": int(periph_scorer.memo_hits),
            "periph_misses": int(periph_scorer.memo_misses),
            "foveal_hits": int(foveal_scorer.memo_hits),
            "foveal_misses": int(foveal_scorer.memo_misses),
            "policy_hits": int(policy_generator.memo_hits),
            "policy_misses": int(policy_generator.memo_misses),
        },
        "epochs": epoch_history,
        "foveal_cascade_gate_json": str(gate_path),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "contracts_sha256": _read_contracts_sha256(),
    }
    _write_json(out_path / "cascade_rlvr_metrics.json", metrics)
    return metrics


# ---------------------------------------------------------------------------
# Phase 2 & 3: Unified 3-Split Evaluator & Epistemic Physics Probe
# ---------------------------------------------------------------------------


def evaluate_backend_on_split(
    *,
    arm_name: str,
    backend: Any,
    configs: Sequence[EpisodeConfig],
    env_factory: Callable[[], Any],
    periph_params_b: float,
    foveal_params_b: float = 4.0,
    is_cascade: bool = False,
    is_solo_4b: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate any arm (`A2-LoRA`, `4B Solo`, `0.6B Solo`, `0.6B->4B Cascade`) on any split."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()
        torch_mod.cuda.reset_peak_memory_stats()

    t_eval_start = time.perf_counter()
    ep_summaries: list[EpisodeSummary] = []
    trajectories: list[dict[str, Any]] = []
    ep_walls: list[float] = []

    tot_pol_tok = 0
    tot_periph_prefill = 0
    tot_foveal_prefill = 0
    tot_periph_wall = 0.0
    tot_foveal_wall = 0.0
    tot_pol_wall = 0.0
    tot_lines_seen = 0
    tot_latched = 0
    tot_foveal_lines = 0
    tot_kv_hits = 0
    tot_foveal_crop_hits = 0
    tot_conf_injected = 0
    tot_conf_latched = 0

    with env_factory() as env:
        for idx, cfg in enumerate(configs, start=1):
            t_ep = time.perf_counter()
            traj = run_episode(env, backend, cfg)
            ep_dt = max(0.0, time.perf_counter() - t_ep)
            ep_walls.append(ep_dt)
            trajectories.append(traj)
            ep_summaries.append(EpisodeSummary.from_dict(traj["episode_summary"]))

            ep_lines = 0
            ep_latched = 0
            ep_latched_indices: set[int] = set()
            ep_p_tok = 0
            ep_s_tok = 0
            ep_f_tok = 0
            ep_p_w = 0.0
            ep_f_w = 0.0
            ep_pol_w = 0.0

            for st in traj.get("steps", ()):
                meta = st.get("backend_meta") or {}
                usage = meta.get("usage") or {}
                p_tok = int(usage.get("total_tokens") or 0)
                tot_pol_tok += p_tok
                ep_p_tok += p_tok

                timing = meta.get("timing") or {}
                if is_cascade:
                    pw = float(timing.get("periph_sensor_wall_seconds") or 0.0)
                    fw = float(timing.get("foveal_zoom_wall_seconds") or 0.0)
                elif is_solo_4b:
                    pw = 0.0
                    fw = float(timing.get("sensor_wall_seconds") or 0.0)
                else:
                    pw = float(timing.get("sensor_wall_seconds") or 0.0)
                    fw = 0.0
                pol_w = float(timing.get("policy_wall_seconds") or 0.0)
                tot_periph_wall += pw
                tot_foveal_wall += fw
                tot_pol_wall += pol_w
                ep_p_w += pw
                ep_f_w += fw
                ep_pol_w += pol_w

                s_meta = meta.get("sensor") or {}
                if s_meta:
                    s_pre = int(s_meta.get("prefill_tokens") or 0)
                    if is_solo_4b:
                        tot_foveal_prefill += s_pre
                        ep_f_tok += s_pre
                    else:
                        tot_periph_prefill += s_pre
                        ep_s_tok += s_pre
                    if s_meta.get("kv_cache_hit"):
                        tot_kv_hits += 1

                c_meta = meta.get("cascade") or {}
                if c_meta:
                    tot_foveal_lines += int(c_meta.get("foveal_lines_scored") or 0)
                    f_pre = int(c_meta.get("foveal_prefill_tokens") or 0)
                    tot_foveal_prefill += f_pre
                    ep_f_tok += f_pre
                    tot_foveal_crop_hits += int(c_meta.get("foveal_crop_hits") or 0)

                l_meta = meta.get("latch") or {}
                if l_meta:
                    ep_lines = max(ep_lines, int(l_meta.get("total_lines_seen") or 0))
                    ep_latched = max(ep_latched, int(l_meta.get("latched_count") or 0))
                    for li in l_meta.get("latched_line_indices") or ():
                        ep_latched_indices.add(int(li))

            tot_lines_seen += ep_lines
            tot_latched += ep_latched
            if is_solo_4b:
                tot_foveal_lines += ep_lines

            if isinstance(env, ConfounderStressEnv) and env.episode_confounders_active:
                conf_idx = env.confounder_line_indices
                tot_conf_injected += int(env.total_confounders_injected)
                tot_conf_latched += len(ep_latched_indices & conf_idx)

            es = traj["episode_summary"]
            print(
                f"[exp21b:{arm_name} #{idx:02d}/{len(configs)}] seed={cfg.seed} "
                f"reg={cfg.regime.value} snr={cfg.snr_noise_ratio:.2f} pass={es['passed']} "
                f"cm={es['episode_confusion_cell']} lat={ep_latched} pol={ep_p_tok} "
                f"p_tok={ep_s_tok} f_tok={ep_f_tok} t={ep_p_w:.2f}/{ep_f_w:.2f}/{ep_pol_w:.2f}s dt={ep_dt:.2f}s",
                flush=True,
            )

    tot_wall = max(0.0, time.perf_counter() - t_eval_start)
    peak_alloc_mb = 0.0
    peak_res_mb = 0.0
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()
        peak_alloc_mb = round(torch_mod.cuda.max_memory_allocated() / (1024**2), 2)
        peak_res_mb = round(torch_mod.cuda.max_memory_reserved() / (1024**2), 2)

    agg = aggregate_episode_summaries(ep_summaries)
    pr = agg["pass_rates"]
    mr = agg["mean_rewards"]
    cm = agg["episode_confusion"]
    sft_gate = compute_sft_decision_gate(agg["per_archetype_pass_rates"])
    n_ep = max(1, len(configs))

    four_b_equiv = (
        float(tot_pol_tok)
        + float(tot_periph_prefill) * (float(periph_params_b) / 4.0)
        + float(tot_foveal_prefill) * (float(foveal_params_b) / 4.0)
    )
    ret_rate = (tot_latched / float(tot_lines_seen)) if tot_lines_seen > 0 else 0.0
    zoom_rate = (tot_foveal_lines / float(tot_lines_seen)) if tot_lines_seen > 0 else 0.0
    conf_flr = (tot_conf_latched / float(tot_conf_injected)) if tot_conf_injected > 0 else 0.0

    report = {
        "arm_name": arm_name,
        "num_episodes": len(configs),
        "pass_overall": float(pr["overall"]),
        "pass_clear": float(pr["clear"]),
        "pass_foggy": float(pr["foggy"]),
        "mean_reward_overall": float(mr["overall"]),
        "mean_reward_clear": float(mr["clear"]),
        "mean_reward_foggy": float(mr["foggy"]),
        "clear_fpr": float(cm["fpr"]),
        "fog_recall": float(cm["recall"]),
        "ep_cm": {
            "tp": int(cm["tp"]),
            "tn": int(cm["tn"]),
            "fp": int(cm["fp"]),
            "fn": int(cm["fn"]),
        },
        "arch_short": {k: float(v) for k, v in sft_gate["archetype_short_pass_rates"].items()},
        "policy_total_tokens": int(tot_pol_tok),
        "periph_prefill_tokens": int(tot_periph_prefill),
        "foveal_prefill_tokens": int(tot_foveal_prefill),
        "four_b_equiv_tokens": round(four_b_equiv, 1),
        "mean_four_b_equiv_tokens": round(four_b_equiv / n_ep, 1),
        "total_lines_seen": int(tot_lines_seen),
        "latched_events": int(tot_latched),
        "trace_line_retention_rate": float(ret_rate),
        "foveal_lines_scored": int(tot_foveal_lines),
        "foveal_zoom_rate": float(zoom_rate),
        "kv_cache_hits": int(tot_kv_hits),
        "foveal_crop_hits": int(tot_foveal_crop_hits),
        "confounders_injected": int(tot_conf_injected),
        "confounders_latched": int(tot_conf_latched),
        "confounder_false_latch_rate": float(conf_flr),
        "mean_episode_wall_seconds": round(sum(ep_walls) / n_ep, 4),
        "median_episode_wall_seconds": round(float(statistics.median(ep_walls)) if ep_walls else 0.0, 4),
        "periph_sensor_wall_s": round(tot_periph_wall / n_ep, 4),
        "foveal_zoom_wall_s": round(tot_foveal_wall / n_ep, 4),
        "policy_wall_s": round(tot_pol_wall / n_ep, 4),
        "total_eval_wall_seconds": round(tot_wall, 2),
        "peak_cuda_memory_mb": float(peak_alloc_mb),
        "peak_cuda_reserved_mb": float(peak_res_mb),
    }

    if output_dir is not None:
        out_p = Path(output_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        _write_json(out_p / "summary.json", report)
        with (out_p / "trajectories.jsonl").open("w", encoding="utf-8") as fp:
            for tr in trajectories:
                fp.write(json.dumps(tr, sort_keys=True, separators=(",", ":")) + "\n")
    return report


def run_epistemic_physics_probe(
    *,
    periph_scorer: OnlineTraceScorer,
    periph_prior: PositionalPrior,
    foveal_scorer: AnchorFovealScorer,
    configs: Sequence[EpisodeConfig],
    k_anchor: int = 6,
    max_white_noise_per_ep: int = 20,
    eps: float = 0.50,
    ema_alpha: float = 0.20,
) -> dict[str, Any]:
    """Measure cross-scale `NLL_0.6B`, `NLL_4B`, `Delta_NLL`, and `spec_entropy` across 3 regimes.

    Directly tests whether `Delta_NLL = NLL_0.6B - NLL_4B` separates:
      - Regime 1: 3-UUID broadband white noise
      - Regime 2: Unseen structured benign SRE confounders (`EVAL_UNSEEN_CONFOUNDER_TEMPLATES`)
      - Regime 3: True first-onset causal contract-breaking faults
    """
    buckets: dict[str, list[dict[str, float]]] = {
        "white_noise_3uuid": [],
        "unseen_benign_confounder": [],
        "causal_onset_fault": [],
    }

    with make_eval_confounder_env() as env:
        for cfg in configs:
            periph_scorer.reset_episode()
            foveal_scorer.reset_episode()
            lh_gate = PriorSeededLHopitalGate(prior=periph_prior, eps=eps, ema_alpha=ema_alpha)

            obs = env.reset(config=cfg)
            task_block = extract_task_block(obs)
            for cmd in (ActionCommand.STAGE_RELEASE, ActionCommand.INSPECT_STATUS):
                if obs.done:
                    break
                obs, _rew, _done, _info = env.step(
                    AgentAction(command=cmd, horizon=ActionHorizon.MACRO_COMMIT),
                    policy_name="exp21b_epistemic_probe",
                )

            traj = env.export_trajectory_dict(policy_name="exp21b_epistemic_probe")
            events: list[TraceEvent] = [
                TraceEvent.from_dict(d) for d in traj.get("reset_events", ())
            ]
            for st in traj.get("steps", ()):
                for d in st.get("emitted_events", ()):
                    events.append(TraceEvent.from_dict(d))

            conf_indices = env.confounder_line_indices
            cum_lines = obs.raw_micro_trace
            batch = periph_scorer.score_new_lines(
                task_block=task_block,
                cumulative_lines=cum_lines,
                start_line_index=0,
                step_index=obs.step_index,
            )

            # Map non-confounder line positions back to exact FogRepoEnv TraceEvents in order
            raw_evt_cursor = 0
            line_regimes: dict[int, str] = {}
            seen_first_causal = False
            for idx in range(len(cum_lines)):
                if idx in conf_indices:
                    line_regimes[idx] = "unseen_benign_confounder"
                else:
                    if raw_evt_cursor < len(events):
                        evt = events[raw_evt_cursor]
                        raw_evt_cursor += 1
                        if evt.kind not in NOISE_EVENT_KINDS:
                            if not seen_first_causal:
                                line_regimes[idx] = "causal_onset_fault"
                                seen_first_causal = True
                            else:
                                line_regimes[idx] = "causal_repeat"
                        else:
                            line_regimes[idx] = "white_noise_3uuid"
                    else:
                        line_regimes[idx] = "white_noise_3uuid"

            # Anchor lines = first K_anchor pure routine white-noise lines
            anchor_lines = [
                cum_lines[i]
                for i in range(len(cum_lines))
                if line_regimes.get(i) == "white_noise_3uuid"
            ][:k_anchor]

            noise_sampled = 0
            for sl in batch.scored_lines:
                lh_06, _ = lh_gate.score_line(sl.mean_nll, truncated=sl.truncated)
                if sl.truncated or not math.isfinite(float(sl.mean_nll)):
                    continue
                reg = line_regimes.get(int(sl.line_index), "white_noise_3uuid")
                if reg == "causal_repeat":
                    continue
                if reg == "white_noise_3uuid":
                    if noise_sampled >= max_white_noise_per_ep:
                        continue
                    noise_sampled += 1

                intra_06 = extract_intra_line_spectral_features(sl.token_nlls)
                span: list[str] = []
                li = int(sl.line_index)
                if li > 0 and li - 1 < len(cum_lines):
                    prev_ln = str(cum_lines[li - 1])
                    if (not anchor_lines) or prev_ln != anchor_lines[-1]:
                        span.append(prev_ln)
                span.append(sl.text)
                fov = foveal_scorer.score_candidate(
                    task_block=task_block,
                    anchor_lines=anchor_lines,
                    span_lines=span,
                    candidate_line_index=li,
                    periph_mean_nll=float(sl.mean_nll),
                    periph_lh=float(lh_06),
                )
                if fov.truncated or not math.isfinite(fov.mean_nll_4b):
                    continue
                buckets[reg].append(
                    {
                        "nll_06b": float(sl.mean_nll),
                        "nll_4b": float(fov.mean_nll_4b),
                        "delta_nll": float(fov.delta_mean_nll),
                        "lh_06b": float(lh_06),
                        "lh_4b": float(fov.lh_4b),
                        "delta_lh": float(fov.delta_lh),
                        "spec_entropy_06b": float(intra_06.get("spec_entropy", 0.0)),
                        "spec_entropy_4b": float(fov.spec_entropy_4b),
                        "hf_power_ratio_4b": float(fov.hf_power_ratio_4b),
                    }
                )

    periph_scorer.reset_episode()
    foveal_scorer.reset_episode()

    def _summarize_bucket(rows: Sequence[Mapping[str, float]]) -> dict[str, Any]:
        if not rows:
            return {"count": 0}
        out: dict[str, Any] = {"count": len(rows)}
        for key in (
            "nll_06b",
            "nll_4b",
            "delta_nll",
            "lh_06b",
            "lh_4b",
            "delta_lh",
            "spec_entropy_06b",
            "spec_entropy_4b",
            "hf_power_ratio_4b",
        ):
            vals = [float(r[key]) for r in rows]
            out[key] = {
                "mean": round(sum(vals) / len(vals), 4),
                "median": round(float(statistics.median(vals)), 4),
                "std": round(float(statistics.pstdev(vals)), 4),
            }
        return out

    # Direct ROC-AUC separating Regime 3 (causal_onset_fault, y=1) vs Regime 2 (unseen_benign_confounder, y=0)
    r3 = buckets["causal_onset_fault"]
    r2 = buckets["unseen_benign_confounder"]
    sep_rocs: dict[str, float] = {}
    if r3 and r2:
        y = [1] * len(r3) + [0] * len(r2)
        for feat_key, sign in (
            ("lh_06b", 1.0),
            ("lh_4b", 1.0),
            ("nll_06b", 1.0),
            ("nll_4b", 1.0),
            ("neg_delta_nll", -1.0),
            ("neg_delta_lh", -1.0),
        ):
            src_key = feat_key[4:] if feat_key.startswith("neg_") else feat_key
            scores = [sign * float(r[src_key]) for r in r3] + [sign * float(r[src_key]) for r in r2]
            sep_rocs[feat_key] = round(float(compute_roc_auc(y, scores)), 4)

    return {
        "num_episodes": len(configs),
        "regimes": {k: _summarize_bucket(v) for k, v in buckets.items()},
        "causal_vs_unseen_confounder_roc_auc": sep_rocs,
    }


# ---------------------------------------------------------------------------
# Full 3-Phase Orchestrator
# ---------------------------------------------------------------------------


def run_exp21b_foveal_cascade(
    *,
    output_root: Path | str,
    backend: str = "hf",
    periph_model_id: str = DEFAULT_PERIPH_MODEL_ID,
    policy_model_id: str = DEFAULT_POLICY_MODEL_ID,
    stage2b1_adapter_dir: Path | str | None = None,
    a2_lora_adapter_dir: Path | str | None = None,
    four_b_prior_json: Path | str | None = None,
    p132_4b_valve_json: Path | str | None = None,
    exp21_0p6b_prior_json: Path | str | None = None,
    exp21_0p6b_valve_json: Path | str | None = None,
    train_seed_range: tuple[int, int] = (1000, 1031),
    train_snr_levels: Sequence[float] = (0.50, 0.80, 0.95, 0.98),
    rlvr_epochs: int = 6,
    rlvr_group_size: int = 8,
    rlvr_batch_episodes: int = 8,
    rlvr_ppo_epochs: int = 4,
    rlvr_lr: float = 5e-3,
    rlvr_lambda_ret: float = 2.0,
    rlvr_lambda_zoom: float = 0.25,
    rlvr_beta_ent: float = 0.03,
    rlvr_min_entropy: float = 0.08,
    rlvr_min_ret_denom: int = 100,
    rlvr_ckpt_tie_tol: float = 0.005,
    rlvr_max_new_tokens: int = 192,
    eval_max_new_tokens: int = 384,
    canonical_episodes: int = 40,
    ood_episodes: int = 24,
    benchmark_slice_episodes: int = 12,
    k_anchor: int = 6,
    seed: int = 42,
    force_rerun: bool = False,
    on_phase_complete: Callable[[int, Path], None] | None = None,
) -> dict[str, Any]:
    """Run all 3 checkpointed phases of Greenfield Experiment 2.1b."""
    assert_confounder_banks_disjoint()
    if backend not in ("hf", "mock"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'hf' or 'mock'")
    out_root = Path(output_root)
    if out_root.name in _PROTECTED_OUTPUT_SUBDIRS:
        raise ValueError(f"Refusing to write Exp 2.1b outputs into protected dir {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    train_seeds = set(range(train_seed_range[0], train_seed_range[1] + 1))
    overlap = sorted(train_seeds.intersection(ALL_RESERVED_SEEDS))
    if overlap:
        raise ValueError(f"R2 seed disjointness violation in train_seed_range: {overlap}")

    if backend == "hf":  # pragma: no cover
        for lbl, p, is_dir in (
            ("Stage 2B-1 4B LoRA adapter", stage2b1_adapter_dir, True),
            ("A2-LoRA adapter", a2_lora_adapter_dir, True),
            ("4B positional prior", four_b_prior_json, False),
            ("P1.3.2 4B Solo valve", p132_4b_valve_json, False),
            ("Exp 2.1 0.6B prior", exp21_0p6b_prior_json, False),
            ("Exp 2.1 0.6B Solo valve", exp21_0p6b_valve_json, False),
        ):
            if p is None or (not (Path(p).is_dir() if is_dir else Path(p).is_file())):
                raise FileNotFoundError(f"Required warm-start artifact missing ({lbl}): {p}")

    t0 = time.perf_counter()
    p1_dir = out_root / "phase1_cascade_rlvr"
    p2_dir = out_root / "phase2_three_split_matrix"
    p3_dir = out_root / "phase3_matched_gpu_benchmark"
    p1_summary_path = p1_dir / "phase1_summary.json"
    p2_summary_path = p2_dir / "phase2_summary.json"
    p3_summary_path = p3_dir / "exp21b_matched_gpu_benchmark.json"
    top_bench_path = out_root / "exp21b_matched_gpu_benchmark.json"

    cortex_model: Any | None = None
    cortex_tok: Any | None = None
    periph_model: Any | None = None
    periph_tok: Any | None = None
    a2_model: Any | None = None
    a2_tok: Any | None = None

    def _ensure_cortex() -> tuple[Any | None, Any | None]:
        nonlocal cortex_model, cortex_tok
        if backend != "hf":
            return None, None
        if cortex_model is None or cortex_tok is None:  # pragma: no cover
            print(
                f"[exp21b] Loading Stage 2B-1 {policy_model_id} LoRA cortex from {stage2b1_adapter_dir}...",
                flush=True,
            )
            cortex_model, cortex_tok = load_shared_hf_model(
                policy_model_id,
                adapter_path=stage2b1_adapter_dir,
            )
        return cortex_model, cortex_tok

    def _ensure_periph() -> tuple[Any | None, Any | None]:
        nonlocal periph_model, periph_tok
        if backend != "hf":
            return None, None
        if periph_model is None or periph_tok is None:  # pragma: no cover
            print(f"[exp21b] Loading strictly frozen peripheral ear: {periph_model_id}...", flush=True)
            periph_model, periph_tok = load_frozen_hf_sensor_model(periph_model_id)
        return periph_model, periph_tok

    def _unload_periph() -> None:
        nonlocal periph_model, periph_tok
        if periph_model is not None or periph_tok is not None:
            periph_model = None
            periph_tok = None
            _cuda_release()

    def _unload_cortex() -> None:
        nonlocal cortex_model, cortex_tok
        if cortex_model is not None or cortex_tok is not None:
            cortex_model = None
            cortex_tok = None
            _cuda_release()

    def _build_periph_scorer(*, max_seq_len: int) -> OnlineTraceScorer:
        if backend == "hf":  # pragma: no cover
            pm, pt = _ensure_periph()
            return HFOnlineTraceScorer(
                model_id=periph_model_id,
                model=pm,
                tokenizer=pt,
                max_seq_len=max_seq_len,
                use_incremental_kv=True,
            )
        return MockOnlineTraceScorer(
            max_seq_len=max_seq_len,
            use_incremental_kv=True,
            model_name=periph_model_id,
        )

    def _build_foveal_scorer(*, four_b_prior: PositionalPrior | None) -> AnchorFovealScorer:
        if backend == "hf":  # pragma: no cover
            cm, ct = _ensure_cortex()
            return HFAnchorFovealScorer(
                model_id=policy_model_id,
                model=cm,
                tokenizer=ct,
                four_b_prior=four_b_prior,
                k_anchor=k_anchor,
                max_seq_len=8192,
                use_anchor_kv=True,
            )
        return MockAnchorFovealScorer(model_id=f"mock-4b-foveal", k_anchor=k_anchor)

    def _build_4b_solo_scorer(*, max_seq_len: int) -> OnlineTraceScorer:
        if backend == "hf":  # pragma: no cover
            cm, ct = _ensure_cortex()
            return HFOnlineTraceScorer(
                model_id=policy_model_id,
                model=cm,
                tokenizer=ct,
                max_seq_len=max_seq_len,
                use_incremental_kv=True,
            )
        return MockOnlineTraceScorer(
            max_seq_len=max_seq_len,
            use_incremental_kv=True,
            model_name=policy_model_id,
        )

    def _build_cortex_gen(*, max_new_tokens: int) -> PolicyGenerator:
        if backend == "hf":  # pragma: no cover
            cm, ct = _ensure_cortex()
            return HFPolicyGenerator(
                model_id=policy_model_id,
                model=cm,
                tokenizer=ct,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                enable_thinking=False,
            )
        return MockA4PolicyGenerator(model_name=f"mock-{policy_model_id}")

    try:
        # Resolve priors (load warm priors on HF; calibrate disjoint on CPU mock if omitted)
        if four_b_prior_json is not None and Path(four_b_prior_json).is_file():
            four_b_prior = PositionalPrior.load_json(four_b_prior_json)
            four_b_prior.assert_disjoint_from(ALL_RESERVED_SEEDS)
        else:
            four_b_prior = calibrate_unsupervised_prior_on_disjoint_seeds(
                scorer=_build_4b_solo_scorer(max_seq_len=4096),
                seed_start=960,
                seed_end=965,
                eval_seeds=sorted(ALL_RESERVED_SEEDS),
                snr_levels=(0.50, 0.95),
            )

        if exp21_0p6b_prior_json is not None and Path(exp21_0p6b_prior_json).is_file():
            periph_prior = PositionalPrior.load_json(exp21_0p6b_prior_json)
            periph_prior.assert_disjoint_from(ALL_RESERVED_SEEDS)
        else:
            periph_prior = calibrate_unsupervised_prior_on_disjoint_seeds(
                scorer=_build_periph_scorer(max_seq_len=4096),
                seed_start=960,
                seed_end=965,
                eval_seeds=sorted(ALL_RESERVED_SEEDS),
                snr_levels=(0.50, 0.95),
            )
        resolved_periph_prior_path = periph_prior.save_json(out_root / "periph_0p6b_prior.json")

        # ==================================================================
        # PHASE 1: Label-Free RLVR Cascade + Solo-0.6B Confounder-Trained Ablation
        # ==================================================================
        cascade_gate_path = p1_dir / "cascade_rlvr" / "foveal_cascade_gate.json"
        solo_06_conf_valve_path = p1_dir / "solo_0p6b_conf_rlvr" / "synaptic_valve.json"

        if (not force_rerun) and _is_phase_done(
            p1_dir, [p1_summary_path, cascade_gate_path, solo_06_conf_valve_path]
        ):
            print(f"[exp21b] Phase 1 already complete ({p1_summary_path}); reusing.", flush=True)
            phase1_summary = json.loads(p1_summary_path.read_text(encoding="utf-8"))
        else:
            p1_dir.mkdir(parents=True, exist_ok=True)
            t_p1 = time.perf_counter()

            # 1a. Live Anchor-Cache KV Parity check on 4B Foveal Scorer (`R4` & `R6`)
            raw_fov = _build_foveal_scorer(four_b_prior=four_b_prior)
            anchor_parity: dict[str, Any] = {"checked": False, "passed": True}
            if isinstance(raw_fov, HFAnchorFovealScorer):  # pragma: no cover
                with FogRepoEnv() as parity_env:
                    p_cfg = EpisodeConfig(
                        seed=960,
                        regime=EpisodeRegime.FOGGY,
                        archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
                        snr_noise_ratio=0.95,
                        max_steps=12,
                        skill_staleness_rate=0.0,
                        arm=ObservationArm.A2_RAW_MICRO_TRACE,
                    )
                    p_obs = parity_env.reset(config=p_cfg)
                    p_task = extract_task_block(p_obs)
                    p_obs, *_ = parity_env.step(
                        AgentAction(command=ActionCommand.STAGE_RELEASE, horizon=ActionHorizon.MACRO_COMMIT)
                    )
                    p_lines = list(p_obs.raw_micro_trace)
                    p_anchors = p_lines[:k_anchor]
                    p_cands = [
                        [p_lines[i - 1], p_lines[i]]
                        for i in range(k_anchor + 1, min(len(p_lines), k_anchor + 5))
                    ]
                anchor_parity = verify_anchor_cache_parity(
                    raw_fov,
                    task_block=p_task,
                    anchor_lines=p_anchors,
                    candidate_spans=p_cands,
                    max_abs_diff_tolerance=0.05,
                    require_crop_hits=True,
                )
                print(
                    f"[exp21b-p1] 4B Anchor-Cache Parity PASSED | crop_hits={anchor_parity['crop_hits']}/{anchor_parity['num_candidates']} "
                    f"prefill_red={anchor_parity['prefill_reduction_pct']:.1f}% "
                    f"max_diff={anchor_parity['max_abs_mean_nll_diff']:.5f} "
                    f"disable_adapter_calls={raw_fov.disable_adapter_calls}",
                    flush=True,
                )
            _write_json(p1_dir / "anchor_cache_parity.json", anchor_parity)

            # Shared deterministic memoization caches across Cascade RLVR and Solo-0.6B Ablation!
            raw_periph = _build_periph_scorer(max_seq_len=24576)
            raw_pol = _build_cortex_gen(max_new_tokens=rlvr_max_new_tokens)
            memo_periph = MemoizedOnlineTraceScorer(raw_periph)
            memo_foveal = MemoizedAnchorFovealScorer(raw_fov, k_anchor=k_anchor)
            memo_pol = MemoizedPolicyGenerator(raw_pol)

            print(
                f"[exp21b-p1] Training 100% label-free Foveal Cascade RLVR on disjoint {train_seed_range} "
                f"(mixed plain + TRAIN_CONFOUNDER_TEMPLATES, G={rlvr_group_size}, epochs={rlvr_epochs}, "
                f"lam_ret={rlvr_lambda_ret}, lam_zoom={rlvr_lambda_zoom}, min_denom={rlvr_min_ret_denom}, "
                f"min_ent={rlvr_min_entropy}, tie_tol={rlvr_ckpt_tie_tol})...",
                flush=True,
            )
            cascade_metrics = train_foveal_cascade_rlvr(
                output_dir=p1_dir / "cascade_rlvr",
                periph_scorer=memo_periph,
                foveal_scorer=memo_foveal,
                policy_generator=memo_pol,
                periph_prior=periph_prior,
                four_b_prior=four_b_prior,
                env_factory=make_mixed_train_env,
                train_seed_range=train_seed_range,
                snr_levels=train_snr_levels,
                group_size=rlvr_group_size,
                epochs=rlvr_epochs,
                batch_episodes=rlvr_batch_episodes,
                ppo_epochs=rlvr_ppo_epochs,
                lr=rlvr_lr,
                beta_ent=rlvr_beta_ent,
                min_entropy=rlvr_min_entropy,
                lambda_ret=rlvr_lambda_ret,
                lambda_zoom=rlvr_lambda_zoom,
                min_ret_denom=rlvr_min_ret_denom,
                ckpt_tie_tol=rlvr_ckpt_tie_tol,
                k_anchor=k_anchor,
                seed=seed,
                periph_model_id=periph_model_id,
                foveal_model_id=policy_model_id,
            )

            # 1b. Clean Ablation: Solo-0.6B RLVR trained on EXACT same mixed confounder distribution
            # Reuses already-warmed `memo_periph` and `memo_pol` for ~4x faster training!
            print(
                f"[exp21b-p1] Training Solo-0.6B confounder-trained ablation on identical mixed distribution...",
                flush=True,
            )
            solo_conf_metrics = train_stage2b2_rlvr_valve(
                env_mode="fog_repo",
                output_dir=p1_dir / "solo_0p6b_conf_rlvr",
                policy_backend=backend,
                model_id=policy_model_id,
                sensor_model_id=periph_model_id,
                adapter_path=stage2b1_adapter_dir if backend == "hf" else None,
                prior_json=resolved_periph_prior_path,
                fog_train_range=train_seed_range,
                fog_snr_levels=train_snr_levels,
                a4_mode="latched_trace",
                max_seq_len=24576,
                max_new_tokens=rlvr_max_new_tokens,
                group_size=rlvr_group_size,
                epochs=rlvr_epochs,
                batch_episodes=rlvr_batch_episodes,
                ppo_epochs=rlvr_ppo_epochs,
                clip_eps=0.2,
                beta_ent=rlvr_beta_ent,
                min_entropy=rlvr_min_entropy,
                entropy_pass_cutoff=None,
                lambda_ret=rlvr_lambda_ret,
                min_ret_denom=rlvr_min_ret_denom,
                ckpt_tie_tol=rlvr_ckpt_tie_tol,
                sparsity_ramp_low=0.65,
                sparsity_ramp_high=0.90,
                write_bias_init=-1.5,
                max_latched_per_rollout=12,
                lr=rlvr_lr,
                seed=seed,
                use_incremental_kv=True,
                custom_scorer=memo_periph,
                custom_generator=memo_pol,
                env_factory=make_mixed_train_env,
                evaluate_unseen=False,
            )

            phase1_summary = {
                "phase": 1,
                "name": "phase1_cascade_rlvr",
                "anchor_cache_parity": anchor_parity,
                "cascade_rlvr": cascade_metrics,
                "solo_0p6b_conf_rlvr": {
                    "synaptic_valve_json": str(solo_06_conf_valve_path),
                    "best_epoch": int(solo_conf_metrics["best_epoch"]),
                    "best_det_obj": float(solo_conf_metrics["best_det_obj"]),
                    "best_det_fog_pass_rate": solo_conf_metrics.get("best_det_fog_pass_rate"),
                    "epochs": solo_conf_metrics.get("epochs", []),
                    "elapsed_seconds": float(solo_conf_metrics["elapsed_seconds"]),
                },
                "elapsed_seconds": round(time.perf_counter() - t_p1, 2),
                "contracts_sha256": _read_contracts_sha256(),
            }
            _write_json(p1_summary_path, phase1_summary)
            _write_done_marker(
                p1_dir,
                {
                    "phase": 1,
                    "cascade_best_epoch": cascade_metrics["best_epoch"],
                    "solo_conf_best_epoch": solo_conf_metrics["best_epoch"],
                    "elapsed_seconds": phase1_summary["elapsed_seconds"],
                },
            )
            if on_phase_complete is not None:
                on_phase_complete(1, p1_dir)

        # Fallback valve paths in mock mode when warm Exp 2.1 / P1.3.2 valves aren't passed
        resolved_4b_valve_path = (
            Path(p132_4b_valve_json)
            if (p132_4b_valve_json is not None and Path(p132_4b_valve_json).is_file())
            else solo_06_conf_valve_path
        )
        resolved_exp21_06_valve_path = (
            Path(exp21_0p6b_valve_json)
            if (exp21_0p6b_valve_json is not None and Path(exp21_0p6b_valve_json).is_file())
            else solo_06_conf_valve_path
        )

        # ==================================================================
        # PHASE 2: 3-Split Unseen Head-to-Head Matrix + Cross-Scale Physics Probe
        # ==================================================================
        if (not force_rerun) and _is_phase_done(p2_dir, [p2_summary_path]):
            print(f"[exp21b] Phase 2 already complete ({p2_summary_path}); reusing.", flush=True)
            phase2_summary = json.loads(p2_summary_path.read_text(encoding="utf-8"))
        else:
            p2_dir.mkdir(parents=True, exist_ok=True)
            t_p2 = time.perf_counter()

            split_specs: tuple[tuple[str, list[EpisodeConfig], int, Callable[[], Any]], ...] = (
                (
                    "split_a_canon",
                    build_balanced_schedule(
                        num_episodes=canonical_episodes,
                        clear_ratio=0.5,
                        snr_levels=(0.50, 0.80, 0.95),
                        arm=ObservationArm.A2_RAW_MICRO_TRACE,
                        seed_start=3000,
                        max_steps=12,
                    ),
                    16384,
                    lambda: FogRepoEnv(),
                ),
                (
                    "split_b_ood98",
                    build_balanced_schedule(
                        num_episodes=ood_episodes,
                        clear_ratio=0.5,
                        snr_levels=(0.98,),
                        arm=ObservationArm.A2_RAW_MICRO_TRACE,
                        seed_start=4000,
                        max_steps=12,
                    ),
                    24576,
                    lambda: FogRepoEnv(),
                ),
                (
                    "split_c_ood98_confounders",
                    build_balanced_schedule(
                        num_episodes=ood_episodes,
                        clear_ratio=0.5,
                        snr_levels=(0.98,),
                        arm=ObservationArm.A2_RAW_MICRO_TRACE,
                        seed_start=4000,
                        max_steps=12,
                    ),
                    24576,
                    make_eval_confounder_env,
                ),
            )

            # 2a. Cross-Scale Epistemic Physics Probe on Split C (for Table 2!)
            print("[exp21b-p2] Running Cross-Scale Epistemic Physics Probe on Split C...", flush=True)
            probe_periph = _build_periph_scorer(max_seq_len=24576)
            probe_foveal = _build_foveal_scorer(four_b_prior=four_b_prior)
            epistemic_physics = run_epistemic_physics_probe(
                periph_scorer=probe_periph,
                periph_prior=periph_prior,
                foveal_scorer=probe_foveal,
                configs=split_specs[2][1],
                k_anchor=k_anchor,
            )
            _write_json(p2_dir / "epistemic_physics_split_c.json", epistemic_physics)
            print(
                f"[exp21b-p2] Epistemic Physics ROC (Causal vs Unseen Confounder): "
                f"{json.dumps(epistemic_physics.get('causal_vs_unseen_confounder_roc_auc'))}",
                flush=True,
            )

            matrix_results: dict[str, dict[str, Any]] = {s[0]: {} for s in split_specs}
            cortex_gen = _build_cortex_gen(max_new_tokens=eval_max_new_tokens)

            # Arm 1: 0.6B -> 4B Foveal Cascade RLVR
            for s_name, s_cfgs, s_max_seq, s_env_fn in split_specs:
                _cuda_release()
                fov_s = _build_foveal_scorer(four_b_prior=four_b_prior)
                c_gate = FovealCascadeGate.load_json(cascade_gate_path, foveal_scorer=fov_s)
                c_backend = FovealCascadeAgentBackend(
                    periph_scorer=_build_periph_scorer(max_seq_len=s_max_seq),
                    cascade_gate=c_gate,
                    generator=cortex_gen,
                    mode="latched_trace",
                    name="exp21b_foveal_cascade",
                )
                matrix_results[s_name]["exp21b_foveal_cascade"] = evaluate_backend_on_split(
                    arm_name=f"cascade_{s_name}",
                    backend=c_backend,
                    configs=s_cfgs,
                    env_factory=s_env_fn,
                    periph_params_b=infer_model_params_billions(periph_model_id),
                    foveal_params_b=infer_model_params_billions(policy_model_id),
                    is_cascade=True,
                    output_dir=p2_dir / f"exp21b_foveal_cascade_{s_name}",
                )

            # Arm 2: Exp 2.1b Solo-0.6B (Confounder-Trained Ablation)
            for s_name, s_cfgs, s_max_seq, s_env_fn in split_specs:
                _cuda_release()
                g_06c = SynapticValveGate.load_json(solo_06_conf_valve_path)
                b_06c = A4LatchAgentBackend(
                    scorer=_build_periph_scorer(max_seq_len=s_max_seq),
                    gate=g_06c,
                    generator=cortex_gen,
                    mode="latched_trace",
                    name="exp21b_0p6b_solo_conf",
                )
                matrix_results[s_name]["exp21b_0p6b_solo_conf"] = evaluate_backend_on_split(
                    arm_name=f"0p6b_conf_{s_name}",
                    backend=b_06c,
                    configs=s_cfgs,
                    env_factory=s_env_fn,
                    periph_params_b=infer_model_params_billions(periph_model_id),
                    output_dir=p2_dir / f"exp21b_0p6b_solo_conf_{s_name}",
                )

            # Arm 3: Exp 2.1 Solo-0.6B RLVR (Zero-Shot on Confounders)
            for s_name, s_cfgs, s_max_seq, s_env_fn in split_specs:
                _cuda_release()
                g_06 = SynapticValveGate.load_json(resolved_exp21_06_valve_path)
                b_06 = A4LatchAgentBackend(
                    scorer=_build_periph_scorer(max_seq_len=s_max_seq),
                    gate=g_06,
                    generator=cortex_gen,
                    mode="latched_trace",
                    name="exp21_0p6b_solo",
                )
                matrix_results[s_name]["exp21_0p6b_solo"] = evaluate_backend_on_split(
                    arm_name=f"0p6b_solo_{s_name}",
                    backend=b_06,
                    configs=s_cfgs,
                    env_factory=s_env_fn,
                    periph_params_b=infer_model_params_billions(periph_model_id),
                    output_dir=p2_dir / f"exp21_0p6b_solo_{s_name}",
                )

            # Unload 0.6B ear before running 4B Solo so 4B Solo has true 1-model VRAM
            _unload_periph()

            # Arm 4: P1.3.2 4B Solo Ear RLVR
            for s_name, s_cfgs, s_max_seq, s_env_fn in split_specs:
                _cuda_release()
                g_4b = SynapticValveGate.load_json(resolved_4b_valve_path)
                b_4b = A4LatchAgentBackend(
                    scorer=_build_4b_solo_scorer(max_seq_len=s_max_seq),
                    gate=g_4b,
                    generator=cortex_gen,
                    mode="latched_trace",
                    name="p132_4b_solo",
                )
                matrix_results[s_name]["p132_4b_solo"] = evaluate_backend_on_split(
                    arm_name=f"4b_solo_{s_name}",
                    backend=b_4b,
                    configs=s_cfgs,
                    env_factory=s_env_fn,
                    periph_params_b=0.0,
                    foveal_params_b=infer_model_params_billions(policy_model_id),
                    is_solo_4b=True,
                    output_dir=p2_dir / f"p132_4b_solo_{s_name}",
                )

            # Unload Stage 2B-1 4B cortex before loading A2-LoRA
            cortex_gen = None
            _unload_cortex()

            # Arm 5: A2-LoRA (`4B` raw control)
            if backend == "hf":  # pragma: no cover
                print(f"[exp21b-p2] Loading A2-LoRA control from {a2_lora_adapter_dir}...", flush=True)
                a2_model, a2_tok = load_shared_hf_model(policy_model_id, adapter_path=a2_lora_adapter_dir)
                a2_gen: PolicyGenerator = HFPolicyGenerator(
                    model_id=policy_model_id,
                    model=a2_model,
                    tokenizer=a2_tok,
                    temperature=0.0,
                    max_new_tokens=eval_max_new_tokens,
                    enable_thinking=False,
                )
            else:
                a2_gen = MockA4PolicyGenerator(model_name="mock-baseline_a2")

            for s_name, s_cfgs, _s_max_seq, s_env_fn in split_specs:
                _cuda_release()
                b_a2 = BaselinePolicyAgentBackend(
                    generator=a2_gen,
                    arm=ObservationArm.A2_RAW_MICRO_TRACE,
                    mode="baseline_a2",
                    name="baseline_a2_lora",
                )
                matrix_results[s_name]["baseline_a2_lora"] = evaluate_backend_on_split(
                    arm_name=f"a2_lora_{s_name}",
                    backend=b_a2,
                    configs=s_cfgs,
                    env_factory=s_env_fn,
                    periph_params_b=0.0,
                    foveal_params_b=0.0,
                    output_dir=p2_dir / f"baseline_a2_lora_{s_name}",
                )

            a2_gen = None
            a2_model = None
            a2_tok = None
            _cuda_release()

            phase2_summary = {
                "phase": 2,
                "name": "phase2_three_split_matrix",
                "epistemic_physics_split_c": epistemic_physics,
                "splits": matrix_results,
                "elapsed_seconds": round(time.perf_counter() - t_p2, 2),
                "contracts_sha256": _read_contracts_sha256(),
            }
            _write_json(p2_summary_path, phase2_summary)
            _write_done_marker(
                p2_dir,
                {
                    "phase": 2,
                    "elapsed_seconds": phase2_summary["elapsed_seconds"],
                },
            )
            if on_phase_complete is not None:
                on_phase_complete(2, p2_dir)

        # ==================================================================
        # PHASE 3: Matched-GPU Stopwatch, 3-Way Component Split & Peak VRAM Audit
        # ==================================================================
        if (not force_rerun) and _is_phase_done(p3_dir, [p3_summary_path, top_bench_path]):
            print(f"[exp21b] Phase 3 already complete ({p3_summary_path}); reusing.", flush=True)
            phase3_summary = json.loads(p3_summary_path.read_text(encoding="utf-8"))
        else:
            p3_dir.mkdir(parents=True, exist_ok=True)
            t_p3 = time.perf_counter()
            bench_slices: tuple[tuple[str, list[EpisodeConfig], int, Callable[[], Any]], ...] = (
                (
                    "snr_098_plain",
                    build_balanced_schedule(
                        num_episodes=benchmark_slice_episodes,
                        clear_ratio=0.5,
                        snr_levels=(0.98,),
                        arm=ObservationArm.A2_RAW_MICRO_TRACE,
                        seed_start=4000,
                        max_steps=12,
                    ),
                    24576,
                    lambda: FogRepoEnv(),
                ),
                (
                    "snr_098_confounders",
                    build_balanced_schedule(
                        num_episodes=benchmark_slice_episodes,
                        clear_ratio=0.5,
                        snr_levels=(0.98,),
                        arm=ObservationArm.A2_RAW_MICRO_TRACE,
                        seed_start=4000,
                        max_steps=12,
                    ),
                    24576,
                    make_eval_confounder_env,
                ),
            )
            p3_slices: dict[str, dict[str, Any]] = {s[0]: {} for s in bench_slices}

            # Arm 1: P1.3.2 4B Solo (ONLY 4B cortex in VRAM)
            _unload_periph()
            cortex_gen3 = _build_cortex_gen(max_new_tokens=eval_max_new_tokens)
            for s_name, s_cfgs, s_max_seq, s_env_fn in bench_slices:
                _cuda_release()
                g_4b = SynapticValveGate.load_json(resolved_4b_valve_path)
                b_4b = A4LatchAgentBackend(
                    scorer=_build_4b_solo_scorer(max_seq_len=s_max_seq),
                    gate=g_4b,
                    generator=cortex_gen3,
                    mode="latched_trace",
                    name="p132_4b_solo",
                )
                p3_slices[s_name]["p132_4b_solo"] = evaluate_backend_on_split(
                    arm_name=f"bench_4b_{s_name}",
                    backend=b_4b,
                    configs=s_cfgs,
                    env_factory=s_env_fn,
                    periph_params_b=0.0,
                    foveal_params_b=infer_model_params_billions(policy_model_id),
                    is_solo_4b=True,
                    output_dir=p3_dir / f"p132_4b_solo_{s_name}",
                )

            # Arms 2, 3, 4: 0.6B ear + 4B cortex in VRAM (0.0 MB extra model weights for foveal 4B!)
            for s_name, s_cfgs, s_max_seq, s_env_fn in bench_slices:
                _cuda_release()
                g_06 = SynapticValveGate.load_json(resolved_exp21_06_valve_path)
                b_06 = A4LatchAgentBackend(
                    scorer=_build_periph_scorer(max_seq_len=s_max_seq),
                    gate=g_06,
                    generator=cortex_gen3,
                    mode="latched_trace",
                    name="exp21_0p6b_solo",
                )
                p3_slices[s_name]["exp21_0p6b_solo"] = evaluate_backend_on_split(
                    arm_name=f"bench_0p6b_{s_name}",
                    backend=b_06,
                    configs=s_cfgs,
                    env_factory=s_env_fn,
                    periph_params_b=infer_model_params_billions(periph_model_id),
                    output_dir=p3_dir / f"exp21_0p6b_solo_{s_name}",
                )

                _cuda_release()
                g_06c = SynapticValveGate.load_json(solo_06_conf_valve_path)
                b_06c = A4LatchAgentBackend(
                    scorer=_build_periph_scorer(max_seq_len=s_max_seq),
                    gate=g_06c,
                    generator=cortex_gen3,
                    mode="latched_trace",
                    name="exp21b_0p6b_solo_conf",
                )
                p3_slices[s_name]["exp21b_0p6b_solo_conf"] = evaluate_backend_on_split(
                    arm_name=f"bench_0p6b_conf_{s_name}",
                    backend=b_06c,
                    configs=s_cfgs,
                    env_factory=s_env_fn,
                    periph_params_b=infer_model_params_billions(periph_model_id),
                    output_dir=p3_dir / f"exp21b_0p6b_solo_conf_{s_name}",
                )

                _cuda_release()
                fov_s3 = _build_foveal_scorer(four_b_prior=four_b_prior)
                c_gate3 = FovealCascadeGate.load_json(cascade_gate_path, foveal_scorer=fov_s3)
                b_casc = FovealCascadeAgentBackend(
                    periph_scorer=_build_periph_scorer(max_seq_len=s_max_seq),
                    cascade_gate=c_gate3,
                    generator=cortex_gen3,
                    mode="latched_trace",
                    name="exp21b_foveal_cascade",
                )
                p3_slices[s_name]["exp21b_foveal_cascade"] = evaluate_backend_on_split(
                    arm_name=f"bench_cascade_{s_name}",
                    backend=b_casc,
                    configs=s_cfgs,
                    env_factory=s_env_fn,
                    periph_params_b=infer_model_params_billions(periph_model_id),
                    foveal_params_b=infer_model_params_billions(policy_model_id),
                    is_cascade=True,
                    output_dir=p3_dir / f"exp21b_foveal_cascade_{s_name}",
                )

            # Unload 0.6B + 4B Stage 2B-1 cortex before loading A2-LoRA
            cortex_gen3 = None
            _unload_periph()
            _unload_cortex()

            if backend == "hf":  # pragma: no cover
                a2_model, a2_tok = load_shared_hf_model(policy_model_id, adapter_path=a2_lora_adapter_dir)
                a2_gen3: PolicyGenerator = HFPolicyGenerator(
                    model_id=policy_model_id,
                    model=a2_model,
                    tokenizer=a2_tok,
                    temperature=0.0,
                    max_new_tokens=eval_max_new_tokens,
                    enable_thinking=False,
                )
            else:
                a2_gen3 = MockA4PolicyGenerator(model_name="mock-baseline_a2")

            for s_name, s_cfgs, _s_max_seq, s_env_fn in bench_slices:
                _cuda_release()
                b_a2 = BaselinePolicyAgentBackend(
                    generator=a2_gen3,
                    arm=ObservationArm.A2_RAW_MICRO_TRACE,
                    mode="baseline_a2",
                    name="baseline_a2_lora",
                )
                p3_slices[s_name]["baseline_a2_lora"] = evaluate_backend_on_split(
                    arm_name=f"bench_a2_{s_name}",
                    backend=b_a2,
                    configs=s_cfgs,
                    env_factory=s_env_fn,
                    periph_params_b=0.0,
                    foveal_params_b=0.0,
                    output_dir=p3_dir / f"baseline_a2_lora_{s_name}",
                )

            a2_gen3 = None
            a2_model = None
            a2_tok = None
            _cuda_release()

            torch_mod = sys.modules.get("torch")
            gpu_device = (
                torch_mod.cuda.get_device_name(0)
                if (torch_mod is not None and torch_mod.cuda.is_available())
                else "cpu-mock"
            )
            gpu_vram_gb = (
                round(torch_mod.cuda.get_device_properties(0).total_memory / (1024**3), 2)
                if (torch_mod is not None and torch_mod.cuda.is_available())
                else 0.0
            )
            phase3_summary = {
                "phase": 3,
                "name": "phase3_matched_gpu_benchmark",
                "gpu_device": gpu_device,
                "gpu_vram_gb": gpu_vram_gb,
                "episodes_per_slice": int(benchmark_slice_episodes),
                "slices": p3_slices,
                "elapsed_seconds": round(time.perf_counter() - t_p3, 2),
                "contracts_sha256": _read_contracts_sha256(),
            }
            _write_json(p3_summary_path, phase3_summary)
            _write_json(top_bench_path, phase3_summary)
            _write_done_marker(
                p3_dir,
                {
                    "phase": 3,
                    "gpu_device": gpu_device,
                    "episodes_per_slice": int(benchmark_slice_episodes),
                    "elapsed_seconds": phase3_summary["elapsed_seconds"],
                },
            )
            if on_phase_complete is not None:
                on_phase_complete(3, p3_dir)

        overall_summary = {
            "experiment": "exp21b_foveal_cascade",
            "backend": backend,
            "periph_model_id": periph_model_id,
            "policy_model_id": policy_model_id,
            "phase1": phase1_summary,
            "phase2": phase2_summary,
            "phase3": phase3_summary,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "contracts_sha256": _read_contracts_sha256(),
        }
        _write_json(out_root / "exp21b_summary.json", overall_summary)
        return overall_summary
    finally:
        _unload_periph()
        _unload_cortex()
        a2_model = None
        a2_tok = None
        _cuda_release()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Experiment 2.1b: 0.6B->4B Anchor-Cached Foveal Cascade & Striped Go Board Stress Split."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/stage2b2_exp21b_foveal_cascade"),
    )
    parser.add_argument("--backend", choices=("hf", "mock"), default="mock")
    parser.add_argument("--periph-model", default=DEFAULT_PERIPH_MODEL_ID)
    parser.add_argument("--policy-model", default=DEFAULT_POLICY_MODEL_ID)
    parser.add_argument("--rlvr-epochs", type=int, default=6)
    parser.add_argument("--rlvr-group-size", type=int, default=8)
    parser.add_argument("--lambda-zoom", type=float, default=0.25)
    parser.add_argument("--canonical-episodes", type=int, default=40)
    parser.add_argument("--ood-episodes", type=int, default=24)
    parser.add_argument("--benchmark-slice-episodes", type=int, default=12)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    summary = run_exp21b_foveal_cascade(
        output_root=args.output_root,
        backend=args.backend,
        periph_model_id=args.periph_model,
        policy_model_id=args.policy_model,
        rlvr_epochs=args.rlvr_epochs,
        rlvr_group_size=args.rlvr_group_size,
        rlvr_lambda_zoom=args.lambda_zoom,
        canonical_episodes=args.canonical_episodes,
        ood_episodes=args.ood_episodes,
        benchmark_slice_episodes=args.benchmark_slice_episodes,
        force_rerun=args.force_rerun,
        seed=args.seed,
    )
    print(f"[exp21b] Complete | elapsed={summary['elapsed_seconds']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
