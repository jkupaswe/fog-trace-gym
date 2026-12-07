#!/usr/bin/env python3
"""Greenfield Experiment 2.1 (Step A): Asymmetric Small Sensory Ears -> Frozen 4B Cortex.

Attacks the 93.3% sensor-prefill compute bottleneck uncovered in `T1.1.1b` (`SNR=0.98`) by
decoupling the always-on sensory ear (`Qwen/Qwen3-0.6B` or `Qwen/Qwen3-1.7B`, strictly frozen,
no LoRA adapters) from the unchanged Stage 2B-1 `Qwen/Qwen3-4B` LoRA cortex (zero cortex
retraining).

Three checkpointed phases (each writes a verified `done.marker` and invokes `on_phase_complete`):
  1. `phase1_dual_ear_screening`:
     For each ear (`Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`):
       - Live `verify_incremental_kv_parity` (`seed=960`, `require_kv_hits=True`, `max_abs_diff <= 0.05`)
       - Unsupervised `PositionalPrior` fit on disjoint `960..979` (`n=20`)
       - Offline `F3_no_pkmed` spectral separability (5-fold episode-grouped CV + full-fit) and
         `SpectralLineGate` fit strictly on disjoint `1000..1159` (`n=160`, `DEFAULT_SPECTRAL_FEATURES`)
       - Unseen Canonical (`3000..3039`, `n=40`) & OOD `SNR=0.98` (`4000..4023`, `n=24`) evaluation
         feeding the unchanged Stage 2B-1 `Qwen3-4B` LoRA cortex.
  2. `phase2_winning_ear_rlvr`:
     - Auto-selects the smallest viable ear (`0.6B` if Canon >=95%, OOD98 >=95%, Clear FPR == 0%;
       else `1.7B` if it clears; else higher-scoring ear with explicit physics gap note).
     - Trains a dedicated 100% label-free `TwoScaleSpectralSynapticValve` (`1,059` params) via the
       exact `P1.3.2` `R5`-safe GRPO recipe (`env_mode='fog_repo'`, disjoint `1000..1031`).
     - Evaluates the trained asymmetric RLVR ear on unseen Canonical (`n=40`) and OOD `0.98` (`n=24`).
  3. `phase3_matched_gpu_benchmark`:
     - Matched-GPU stopwatch, CUDA-synchronized sensor/policy timing split, and single-deployment
       peak CUDA VRAM audit across 4 arms on `SNR=0.95` (`3000..3011`, `n=12`) and `SNR=0.98`
       (`4000..4011`, `n=12`):
         1. `p132_4b_rlvr` (`4B` ear + `4B` cortex, `P1.3.2` label-free valve)
         2. `asymmetric_0p6b_ear` (`0.6B` frozen ear + `4B` cortex; RLVR if winner else spectral)
         3. `asymmetric_1p7b_ear` (`1.7B` frozen ear + `4B` cortex; RLVR if winner else spectral)
         4. `baseline_a2_lora` (`4B` raw-trace `A2-LoRA` control)

STRICT R1–R8 INVARIANTS:
- Zero modifications to `fog_gym/` or `CONTRACTS.sha256`.
- Zero overlap with reserved splits (`0..299`, `2980..2999`, `3000..3039`, `4000..4023`, `5000..5199`).
- Zero line-length shortcuts (`DEFAULT_SPECTRAL_FEATURES` only).
- Strictly frozen sensory ears (`eval()`, `requires_grad_(False)`, zero adapters).
- 100% label-free RLVR in Phase 2 (`R5`).
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import gc
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

# Ensure repo root is importable when invoked as ./scripts/exp21_asymmetric_ear.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    EpisodeConfig,
    EpisodeRegime,
    FogArchetype,
    NOISE_EVENT_KINDS,
    ObservationArm,
    TraceEvent,
)
from fog_gym.env import FogRepoEnv
from fog_gym.runner.harness import _read_contracts_sha256, build_balanced_schedule

from a4_memory.backend import load_frozen_hf_sensor_model, load_shared_hf_model
from a4_memory.sensor import (
    HFOnlineTraceScorer,
    MockOnlineTraceScorer,
    OnlineTraceScorer,
    PositionalPrior,
    extract_task_block,
    infer_model_params_billions,
)
from a4_memory.spectral import DEFAULT_SPECTRAL_FEATURES, SpectralLineGate
from scripts.build_stage2b1_sft_data import (
    ALL_RESERVED_SEEDS,
    verify_incremental_kv_parity,
)
from scripts.colab_trace_surprise import (
    _is_distractor_event,
    compute_episode_operating_metrics,
    compute_pr_auc,
    compute_roc_auc,
)
from scripts.run_a4_stage2a import (
    calibrate_unsupervised_prior_on_disjoint_seeds,
    format_stage2a_summary,
    run_stage2a_benchmark,
)
from scripts.train_stage2b2_rlvr_valve import train_stage2b2_rlvr_valve

DEFAULT_EAR_MODELS: tuple[str, ...] = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B")
DEFAULT_POLICY_MODEL_ID: str = "Qwen/Qwen3-4B"

_PROTECTED_OUTPUT_SUBDIRS: frozenset[str] = frozenset(
    {"stage2b2_unified", "stage2b2_p132_fog_rlvr"}
)


def ear_slug(model_id: str) -> str:
    """Convert an HF model ID like `Qwen/Qwen3-0.6B` to a clean filesystem slug `qwen3_0p6b`."""
    tail = str(model_id).strip().split("/")[-1].lower()
    tail = tail.replace(".", "p")
    slug = re.sub(r"[^a-z0-9]+", "_", tail).strip("_")
    return slug or "ear"


def _write_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


def _write_done_marker(phase_dir: Path, payload: Mapping[str, Any]) -> Path:
    marker = phase_dir / "done.marker"
    data = {"status": "done", **payload}
    return _write_json(marker, data)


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


def compact_eval_telemetry(rep: Mapping[str, Any]) -> dict[str, Any]:
    """Extract compact accuracy, token, 4B-equiv compute, component latency, and VRAM telemetry."""
    pr = rep["pass_rates"]
    mr = rep["mean_rewards"]
    cm = rep["episode_confusion"]
    ta = rep["stage2a_metrics"]["token_accounting"]
    tf = rep["stage2a_metrics"]["trace_filtering"]
    rt = rep.get("runtime", {}) or {}
    arch = rep["sft_decision_gate"]["archetype_short_pass_rates"]
    return {
        "a4_mode": rep.get("a4_mode"),
        "model": rep.get("model"),
        "sensor_model_id": rep.get("sensor_model_id"),
        "sensor_params_b": float(rep.get("sensor_params_b", ta.get("sensor_params_b", 0.0))),
        "gate_type": rep.get("gate_type"),
        "num_episodes": int(rep["num_episodes"]),
        "pass_overall": float(pr["overall"]),
        "pass_clear": float(pr["clear"]),
        "pass_foggy": float(pr["foggy"]),
        "mean_reward_overall": float(mr["overall"]),
        "clear_fpr": float(cm["fpr"]),
        "ep_cm": {
            "tp": int(cm["tp"]),
            "tn": int(cm["tn"]),
            "fp": int(cm["fp"]),
            "fn": int(cm["fn"]),
        },
        "arch_short": {k: float(v) for k, v in arch.items()},
        "policy_total_tokens": int(ta["policy_total_tokens"]),
        "sensor_prefill_tokens": int(ta["sensor_prefill_tokens"]),
        "combined_forward_tokens": int(ta["combined_forward_tokens"]),
        "four_b_equiv_tokens": float(ta.get("four_b_equiv_tokens", ta["combined_forward_tokens"])),
        "mean_four_b_equiv_tokens": float(
            ta.get(
                "mean_four_b_equiv_tokens",
                float(ta.get("four_b_equiv_tokens", ta["combined_forward_tokens"]))
                / max(1, int(rep["num_episodes"])),
            )
        ),
        "trace_line_retention_rate": float(tf["trace_line_retention_rate"]),
        "latched_events": int(tf.get("total_latched_events", tf.get("latched_events", 0))),
        "total_lines_seen": int(tf.get("total_lines_seen", 0)),
        "kv_cache_hits": int(tf.get("kv_cache_hits", 0)),
        "mean_episode_wall_seconds": float(
            rep.get("mean_episode_wall_seconds", rt.get("mean_episode_wall_seconds", 0.0))
        ),
        "median_episode_wall_seconds": float(rt.get("median_episode_wall_seconds", 0.0)),
        "mean_sensor_wall_seconds": float(
            rep.get("mean_sensor_wall_seconds", rt.get("mean_sensor_wall_seconds", 0.0))
        ),
        "mean_policy_wall_seconds": float(
            rep.get("mean_policy_wall_seconds", rt.get("mean_policy_wall_seconds", 0.0))
        ),
        "total_sensor_wall_seconds": float(rt.get("total_sensor_wall_seconds", 0.0)),
        "total_policy_wall_seconds": float(rt.get("total_policy_wall_seconds", 0.0)),
        "total_eval_wall_seconds": float(
            rep.get("total_eval_wall_seconds", rep.get("elapsed_seconds", 0.0))
        ),
        "peak_cuda_memory_mb": float(
            rep.get("peak_cuda_memory_mb", rt.get("peak_cuda_memory_mb", 0.0))
        ),
        "peak_cuda_reserved_mb": float(rt.get("peak_cuda_reserved_mb", 0.0)),
    }


def _score_episodes_with_gate(
    episodes: Sequence[Mapping[str, Any]],
    gate: SpectralLineGate,
) -> tuple[list[int], list[float], list[int], list[float], list[dict[str, Any]]]:
    """Score episodes causally with `gate` for event, causal-vs-distractor, and episode ROC."""
    ev_y: list[int] = []
    ev_s: list[float] = []
    cvsd_y: list[int] = []
    cvsd_s: list[float] = []
    ep_records: list[dict[str, Any]] = []

    for ep in episodes:
        gate.reset()
        seen_first_causal = False
        max_z = float("-inf")
        for ln in ep["lines"]:
            truncated = bool(ln.get("truncated", False))
            _lh, z, _latched = gate.score_line_with_tokens(
                float(ln["mean_nll"]),
                ln["token_nlls"],
                truncated=truncated,
            )
            if truncated or not (z == z) or z == float("-inf"):
                continue
            if z > max_z:
                max_z = z
            is_causal = bool(ln["is_causal"])
            is_distractor = bool(ln.get("is_distractor", False))
            if is_causal:
                if not seen_first_causal:
                    ev_y.append(1)
                    ev_s.append(float(z))
                    cvsd_y.append(1)
                    cvsd_s.append(float(z))
                    seen_first_causal = True
            else:
                ev_y.append(0)
                ev_s.append(float(z))
                if is_distractor:
                    cvsd_y.append(0)
                    cvsd_s.append(float(z))

        ep_records.append(
            {
                "seed": int(ep["seed"]),
                "is_foggy": bool(ep["is_foggy"]),
                "archetype": str(ep["archetype"]),
                "score": float(max_z if max_z > float("-inf") else -1e9),
            }
        )

    return ev_y, ev_s, cvsd_y, cvsd_s, ep_records


def _summarize_roc_bundle(
    ev_y: Sequence[int],
    ev_s: Sequence[float],
    cvsd_y: Sequence[int],
    cvsd_s: Sequence[float],
    ep_records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    op100 = compute_episode_operating_metrics(ep_records, target_recall=1.0)
    op95 = compute_episode_operating_metrics(ep_records, target_recall=0.95)
    return {
        "ev_roc_auc": float(compute_roc_auc(ev_y, ev_s)),
        "ev_pr_auc": float(compute_pr_auc(ev_y, ev_s)),
        "cvsd_roc_auc": float(compute_roc_auc(cvsd_y, cvsd_s)),
        "cvsd_pr_auc": float(compute_pr_auc(cvsd_y, cvsd_s)),
        "ep_roc_auc": float(op100["episode_roc_auc"]),
        "ep_pr_auc": float(op100["episode_pr_auc"]),
        "clear_fpr_at_100_recall": float(op100["clear_fpr_at_95_recall"]),
        "achieved_recall_at_100_target": float(op100["achieved_foggy_recall"]),
        "clear_fpr_at_95_recall": float(op95["clear_fpr_at_95_recall"]),
        "num_episodes": len(ep_records),
        "num_events_scored": len(ev_y),
        "num_causal_onset": int(sum(ev_y)),
        "num_distractors": int(sum(1 for y in cvsd_y if y == 0)),
    }


def compute_offline_f3_spectral_roc(
    spectral_episodes: Sequence[Mapping[str, Any]],
    *,
    prior: PositionalPrior,
    feature_names: Sequence[str] = DEFAULT_SPECTRAL_FEATURES,
    c_reg: float = 1.0,
    threshold: float = 0.0,
    eps: float = 0.50,
    ema_alpha: float = 0.20,
    n_folds: int = 5,
    eval_seeds_for_disjoint_check: Sequence[int] = (),
    model_name: str = "unknown",
    protocol: str = "exp21_disjoint_spectral",
) -> tuple[SpectralLineGate, dict[str, Any]]:
    """Compute strictly out-of-sample k-fold episode-grouped CV `F3_no_pkmed` ROC and fit full gate.

    Uses strictly `DEFAULT_SPECTRAL_FEATURES` (`R3`: zero line-length shortcuts) and hard-asserts
    disjointness against `eval_seeds_for_disjoint_check` (`R2`).
    """
    if not spectral_episodes:
        raise ValueError("spectral_episodes must be non-empty")

    full_gate = SpectralLineGate.fit_disjoint(
        spectral_episodes,
        prior=prior,
        feature_names=feature_names,
        c_reg=c_reg,
        threshold=threshold,
        eps=eps,
        ema_alpha=ema_alpha,
        eval_seeds_for_disjoint_check=eval_seeds_for_disjoint_check,
        model=model_name,
        protocol=protocol,
    )

    # Full-fit diagnostic metrics
    f_ev_y, f_ev_s, f_cvsd_y, f_cvsd_s, f_ep = _score_episodes_with_gate(
        spectral_episodes, full_gate
    )
    full_metrics = _summarize_roc_bundle(f_ev_y, f_ev_s, f_cvsd_y, f_cvsd_s, f_ep)

    # Stratified episode-grouped k-fold CV (each fold has both Clear and Foggy episodes)
    foggy_eps = sorted(
        (ep for ep in spectral_episodes if bool(ep["is_foggy"])),
        key=lambda e: int(e["seed"]),
    )
    clear_eps = sorted(
        (ep for ep in spectral_episodes if not bool(ep["is_foggy"])),
        key=lambda e: int(e["seed"]),
    )
    k = max(2, min(int(n_folds), len(foggy_eps), len(clear_eps)))
    folds: list[list[Mapping[str, Any]]] = [[] for _ in range(k)]
    for idx, ep in enumerate(foggy_eps):
        folds[idx % k].append(ep)
    for idx, ep in enumerate(clear_eps):
        folds[idx % k].append(ep)

    cv_ev_y: list[int] = []
    cv_ev_s: list[float] = []
    cv_cvsd_y: list[int] = []
    cv_cvsd_s: list[float] = []
    cv_ep_records: list[dict[str, Any]] = []

    for f_idx in range(k):
        val_eps = folds[f_idx]
        train_eps = [ep for j in range(k) if j != f_idx for ep in folds[j]]
        val_seeds = [int(ep["seed"]) for ep in val_eps]
        fold_gate = SpectralLineGate.fit_disjoint(
            train_eps,
            prior=prior,
            feature_names=feature_names,
            c_reg=c_reg,
            threshold=threshold,
            eps=eps,
            ema_alpha=ema_alpha,
            eval_seeds_for_disjoint_check=list(eval_seeds_for_disjoint_check) + val_seeds,
            model=model_name,
            protocol=f"{protocol}_cv_fold{f_idx}",
        )
        ev_y, ev_s, cvsd_y, cvsd_s, ep_recs = _score_episodes_with_gate(val_eps, fold_gate)
        cv_ev_y.extend(ev_y)
        cv_ev_s.extend(ev_s)
        cv_cvsd_y.extend(cvsd_y)
        cv_cvsd_s.extend(cvsd_s)
        cv_ep_records.extend(ep_recs)

    cv_metrics = _summarize_roc_bundle(cv_ev_y, cv_ev_s, cv_cvsd_y, cv_cvsd_s, cv_ep_records)
    return full_gate, {
        "feature_set": "F3_no_pkmed",
        "feature_names": list(full_gate.feature_names),
        "n_folds": int(k),
        "cv": cv_metrics,
        "full_fit": full_metrics,
    }


def _collect_disjoint_spectral_episodes(
    *,
    scorer: OnlineTraceScorer,
    seed_start: int,
    num_episodes: int,
    snr_levels: Sequence[float] = (0.50, 0.80, 0.95),
    clear_ratio: float = 0.5,
    max_steps: int = 12,
    forbidden_eval_seeds: Sequence[int] = (),
) -> tuple[list[dict[str, Any]], int]:
    """Roll out `stage_release -> inspect_status` on disjoint seeds and score lines with `scorer`."""
    seeds = list(range(seed_start, seed_start + num_episodes))
    overlap = sorted(set(seeds).intersection(int(s) for s in forbidden_eval_seeds))
    if overlap:
        raise ValueError(
            f"Spectral scoring seeds {seed_start}..{seed_start + num_episodes - 1} overlap "
            f"forbidden eval seeds {overlap}"
        )

    configs = build_balanced_schedule(
        num_episodes=num_episodes,
        clear_ratio=clear_ratio,
        snr_levels=snr_levels,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=seed_start,
        max_steps=max_steps,
    )
    episodes: list[dict[str, Any]] = []
    prefill_tokens = 0
    with FogRepoEnv() as env:
        for cfg in configs:
            scorer.reset_episode()
            obs = env.reset(config=cfg)
            task_block = extract_task_block(obs)
            for cmd in (ActionCommand.STAGE_RELEASE, ActionCommand.INSPECT_STATUS):
                if obs.done:
                    break
                obs, _rew, _done, _info = env.step(
                    AgentAction(command=cmd, horizon=ActionHorizon.MACRO_COMMIT),
                    policy_name="exp21_spectral_screening",
                )
            traj = env.export_trajectory_dict(policy_name="exp21_spectral_screening")
            events: list[TraceEvent] = [
                TraceEvent.from_dict(d) for d in traj.get("reset_events", ())
            ]
            for step_dict in traj.get("steps", ()):
                for d in step_dict.get("emitted_events", ()):
                    events.append(TraceEvent.from_dict(d))
            if len(events) != len(obs.raw_micro_trace):
                raise RuntimeError(
                    f"Event/raw-trace alignment mismatch on seed={cfg.seed}: "
                    f"{len(events)} events vs {len(obs.raw_micro_trace)} raw lines"
                )

            batch = scorer.score_new_lines(
                task_block=task_block,
                cumulative_lines=obs.raw_micro_trace,
                start_line_index=0,
                step_index=obs.step_index,
            )
            prefill_tokens += int(batch.effective_prefill_tokens)
            ep_lines: list[dict[str, Any]] = []
            for sl, evt in zip(batch.scored_lines, events):
                ep_lines.append(
                    {
                        "mean_nll": float(sl.mean_nll),
                        "token_nlls": list(sl.token_nlls),
                        "truncated": bool(sl.truncated),
                        "is_causal": bool(evt.kind not in NOISE_EVENT_KINDS),
                        "is_distractor": bool(_is_distractor_event(evt)),
                    }
                )
            episodes.append(
                {
                    "seed": int(cfg.seed),
                    "regime": cfg.regime.value,
                    "is_foggy": bool(cfg.regime == EpisodeRegime.FOGGY),
                    "archetype": cfg.archetype.value,
                    "snr": float(cfg.snr_noise_ratio),
                    "lines": ep_lines,
                }
            )
    scorer.reset_episode()
    return episodes, prefill_tokens


def select_smallest_viable_ear(
    phase1_ears: Mapping[str, Mapping[str, Any]],
    *,
    ear_order: Sequence[str] = DEFAULT_EAR_MODELS,
    min_canon_pass: float = 0.95,
    min_ood98_pass: float = 0.95,
    max_clear_fpr: float = 0.0,
) -> dict[str, Any]:
    """Select the smallest ear meeting >=95% Canon, >=95% OOD98, and 0% Clear FPR.

    Iterates in ascending parameter size order (`ear_order`). If no ear meets the full gate,
    picks the highest-scoring ear by `(canon_pass + ood98_pass, -(canon_fpr + ood98_fpr),
    canon_reward + ood98_reward)` and flags `cleared_gate=False` with a diagnostic note.
    """
    ordered_ids = [eid for eid in ear_order if eid in phase1_ears]
    for eid in phase1_ears:
        if eid not in ordered_ids:
            ordered_ids.append(eid)
    if not ordered_ids:
        raise ValueError("phase1_ears must contain at least one screened ear")

    # Sort ascending by inferred parameter size while keeping ear_order tie-break
    order_rank = {eid: idx for idx, eid in enumerate(ordered_ids)}
    ordered_ids.sort(key=lambda eid: (infer_model_params_billions(eid), order_rank[eid]))

    evaluations: dict[str, dict[str, Any]] = {}
    for eid in ordered_ids:
        rec = phase1_ears[eid]
        c = rec["eval_canon"]
        o = rec["eval_ood98"]
        c_pass = float(c["pass_overall"])
        o_pass = float(o["pass_overall"])
        c_fpr = float(c["clear_fpr"])
        o_fpr = float(o["clear_fpr"])
        c_rew = float(c["mean_reward_overall"])
        o_rew = float(o["mean_reward_overall"])
        cleared = (
            c_pass >= float(min_canon_pass)
            and o_pass >= float(min_ood98_pass)
            and c_fpr <= float(max_clear_fpr)
            and o_fpr <= float(max_clear_fpr)
        )
        evaluations[eid] = {
            "params_b": float(infer_model_params_billions(eid)),
            "canon_pass": c_pass,
            "ood98_pass": o_pass,
            "canon_clear_fpr": c_fpr,
            "ood98_clear_fpr": o_fpr,
            "canon_mean_reward": c_rew,
            "ood98_mean_reward": o_rew,
            "cleared_gate": bool(cleared),
        }

    for eid in ordered_ids:
        if evaluations[eid]["cleared_gate"]:
            ev = evaluations[eid]
            return {
                "selected_ear_model_id": eid,
                "selected_ear_slug": ear_slug(eid),
                "selected_params_b": ev["params_b"],
                "cleared_gate": True,
                "selection_reason": (
                    f"Smallest ear clearing gate (Canon {ev['canon_pass']*100:.1f}% >= {min_canon_pass*100:.0f}%, "
                    f"OOD98 {ev['ood98_pass']*100:.1f}% >= {min_ood98_pass*100:.0f}%, "
                    f"Clear FPR {ev['canon_clear_fpr']*100:.1f}%/{ev['ood98_clear_fpr']*100:.1f}% <= {max_clear_fpr*100:.0f}%)."
                ),
                "physics_gap_note": None,
                "candidates": evaluations,
            }

    best_id = max(
        ordered_ids,
        key=lambda eid: (
            evaluations[eid]["canon_pass"] + evaluations[eid]["ood98_pass"],
            -(evaluations[eid]["canon_clear_fpr"] + evaluations[eid]["ood98_clear_fpr"]),
            evaluations[eid]["canon_mean_reward"] + evaluations[eid]["ood98_mean_reward"],
            -evaluations[eid]["params_b"],
        ),
    )
    ev = evaluations[best_id]
    gap_note = (
        f"PHYSICS GAP: Neither ear cleared the full >=95% Canon & >=95% OOD98 @ 0% Clear FPR gate. "
        f"Selected highest-scoring ear {best_id} "
        f"(Canon {ev['canon_pass']*100:.1f}% / FPR {ev['canon_clear_fpr']*100:.1f}%, "
        f"OOD98 {ev['ood98_pass']*100:.1f}% / FPR {ev['ood98_clear_fpr']*100:.1f}%)."
    )
    return {
        "selected_ear_model_id": best_id,
        "selected_ear_slug": ear_slug(best_id),
        "selected_params_b": ev["params_b"],
        "cleared_gate": False,
        "selection_reason": gap_note,
        "physics_gap_note": gap_note,
        "candidates": evaluations,
    }


def run_exp21_asymmetric_ear(
    *,
    output_root: Path | str,
    backend: str = "hf",
    policy_model_id: str = DEFAULT_POLICY_MODEL_ID,
    ear_models: Sequence[str] = DEFAULT_EAR_MODELS,
    stage2b1_adapter_dir: Path | str | None = None,
    a2_lora_adapter_dir: Path | str | None = None,
    p132_4b_valve_json: Path | str | None = None,
    cal_seed_range: tuple[int, int] = (960, 979),
    spectral_seed_start: int = 1000,
    spectral_episodes: int = 160,
    canonical_episodes: int = 40,
    ood_episodes: int = 24,
    rlvr_fog_train_range: tuple[int, int] = (1000, 1031),
    rlvr_fog_snr_levels: Sequence[float] = (0.50, 0.80, 0.95, 0.98),
    rlvr_epochs: int = 6,
    rlvr_group_size: int = 8,
    rlvr_batch_episodes: int = 8,
    rlvr_ppo_epochs: int = 4,
    rlvr_lr: float = 5e-3,
    rlvr_lambda_ret: float = 2.0,
    rlvr_beta_ent: float = 0.03,
    rlvr_min_entropy: float = 0.10,
    rlvr_write_bias_init: float = -1.5,
    rlvr_max_latched_per_rollout: int = 12,
    rlvr_sparsity_ramp_low: float = 0.65,
    rlvr_sparsity_ramp_high: float = 0.90,
    rlvr_max_new_tokens: int = 192,
    eval_max_new_tokens: int = 384,
    benchmark_slice_episodes: int = 12,
    seed: int = 42,
    force_rerun: bool = False,
    on_phase_complete: Callable[[int, Path], None] | None = None,
) -> dict[str, Any]:
    """Run all 3 checkpointed phases of Experiment 2.1 (Asymmetric Sensory Ears -> 4B Cortex)."""
    if backend not in ("hf", "mock"):
        raise ValueError(f"Unsupported backend {backend!r}; expected 'hf' or 'mock'")
    out_root = Path(output_root)
    if out_root.name in _PROTECTED_OUTPUT_SUBDIRS:
        raise ValueError(
            f"Refusing to write Experiment 2.1 outputs into protected directory {out_root}"
        )
    out_root.mkdir(parents=True, exist_ok=True)

    # Hard-assert R2 seed disjointness across all training/calibration splits upfront
    cal_seeds = set(range(cal_seed_range[0], cal_seed_range[1] + 1))
    spec_seeds = set(range(spectral_seed_start, spectral_seed_start + spectral_episodes))
    rlvr_seeds = set(range(rlvr_fog_train_range[0], rlvr_fog_train_range[1] + 1))
    for split_name, split_set in (
        ("cal_seed_range", cal_seeds),
        ("spectral_episodes", spec_seeds),
        ("rlvr_fog_train_range", rlvr_seeds),
    ):
        overlap = sorted(split_set.intersection(ALL_RESERVED_SEEDS))
        if overlap:
            raise ValueError(
                f"R2 seed disjointness violation in {split_name}: overlaps reserved seeds {overlap}"
            )
    cal_spec_overlap = sorted(cal_seeds.intersection(spec_seeds))
    if cal_spec_overlap:
        raise ValueError(
            f"R2 violation: cal_seed_range overlaps spectral_episodes on {cal_spec_overlap}"
        )

    if backend == "hf":  # pragma: no cover
        if stage2b1_adapter_dir is None or not Path(stage2b1_adapter_dir).is_dir():
            raise FileNotFoundError(
                f"Stage 2B-1 LoRA cortex adapter missing: {stage2b1_adapter_dir}"
            )
        if p132_4b_valve_json is None or not Path(p132_4b_valve_json).is_file():
            raise FileNotFoundError(
                f"P1.3.2 4B RLVR valve checkpoint missing for Phase 3 arm: {p132_4b_valve_json}"
            )
        if a2_lora_adapter_dir is None or not Path(a2_lora_adapter_dir).is_dir():
            raise FileNotFoundError(
                f"A2-LoRA baseline adapter missing for Phase 3 arm: {a2_lora_adapter_dir}"
            )

    t0 = time.perf_counter()
    phase1_dir = out_root / "phase1_dual_ear_screening"
    phase2_dir = out_root / "phase2_winning_ear_rlvr"
    phase3_dir = out_root / "phase3_matched_gpu_benchmark"
    phase1_summary_path = phase1_dir / "phase1_summary.json"
    phase2_summary_path = phase2_dir / "phase2_summary.json"
    phase3_summary_path = phase3_dir / "exp21_matched_gpu_benchmark.json"
    top_level_bench_path = out_root / "exp21_matched_gpu_benchmark.json"

    cortex_model: Any | None = None
    cortex_tok: Any | None = None
    a2_model: Any | None = None
    a2_tok: Any | None = None

    def _ensure_cortex_loaded() -> tuple[Any | None, Any | None]:
        nonlocal cortex_model, cortex_tok
        if backend != "hf":
            return None, None
        if cortex_model is None or cortex_tok is None:  # pragma: no cover
            print(
                f"[exp21] Loading frozen Stage 2B-1 {policy_model_id} LoRA cortex from {stage2b1_adapter_dir}...",
                flush=True,
            )
            cortex_model, cortex_tok = load_shared_hf_model(
                policy_model_id,
                adapter_path=stage2b1_adapter_dir,
            )
        return cortex_model, cortex_tok

    def _unload_cortex() -> None:
        nonlocal cortex_model, cortex_tok
        if cortex_model is not None or cortex_tok is not None:
            cortex_model = None
            cortex_tok = None
            _cuda_release()

    def _load_ear(ear_id: str, *, max_seq_len: int) -> tuple[OnlineTraceScorer, Any | None, Any | None]:
        if backend == "hf":  # pragma: no cover
            print(f"[exp21] Loading strictly frozen sensory ear: {ear_id} ...", flush=True)
            e_model, e_tok = load_frozen_hf_sensor_model(ear_id)
            scorer: OnlineTraceScorer = HFOnlineTraceScorer(
                model_id=ear_id,
                model=e_model,
                tokenizer=e_tok,
                max_seq_len=max_seq_len,
                use_incremental_kv=True,
            )
            return scorer, e_model, e_tok
        return (
            MockOnlineTraceScorer(
                max_seq_len=max_seq_len,
                use_incremental_kv=True,
                model_name=ear_id,
            ),
            None,
            None,
        )

    try:
        # ==================================================================
        # PHASE 1: Dual-Ear Physics & Supervised Spectral Screening
        # ==================================================================
        if (not force_rerun) and _is_phase_done(phase1_dir, [phase1_summary_path]):
            print(f"[exp21] Phase 1 already complete ({phase1_summary_path}); reusing.", flush=True)
            phase1_summary = json.loads(phase1_summary_path.read_text(encoding="utf-8"))
        else:
            phase1_dir.mkdir(parents=True, exist_ok=True)
            t_p1 = time.perf_counter()
            c_model, c_tok = _ensure_cortex_loaded()
            ears_results: dict[str, Any] = {}

            for ear_id in ear_models:
                slug = ear_slug(ear_id)
                ear_dir = phase1_dir / slug
                ear_dir.mkdir(parents=True, exist_ok=True)
                t_ear = time.perf_counter()
                scorer: OnlineTraceScorer | None = None
                ear_model: Any | None = None
                ear_tok: Any | None = None

                try:
                    scorer, ear_model, ear_tok = _load_ear(ear_id, max_seq_len=24576)

                    # 1a. Live incremental KV parity check on disjoint seed=960 (R6)
                    kv_cfg = EpisodeConfig(
                        seed=cal_seed_range[0],
                        regime=EpisodeRegime.FOGGY,
                        archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
                        snr_noise_ratio=0.95,
                        max_steps=12,
                        skill_staleness_rate=0.0,
                        arm=ObservationArm.A2_RAW_MICRO_TRACE,
                    )
                    kv_parity = verify_incremental_kv_parity(
                        scorer,
                        kv_cfg,
                        max_abs_diff_tolerance=0.05,
                        require_kv_hits=True,
                    )
                    _write_json(ear_dir / "kv_parity.json", kv_parity)
                    print(
                        f"[exp21-p1:{slug}] KV parity PASSED | hits={kv_parity['kv_cache_hits']} "
                        f"crop_hits={kv_parity.get('kv_cache_crop_hits', 0)} "
                        f"prefill_red={kv_parity['kv_prefill_reduction_pct']:.1f}% "
                        f"max_diff={kv_parity['max_abs_mean_nll_diff']:.5f}",
                        flush=True,
                    )

                    # 1b. Fit unsupervised PositionalPrior strictly on disjoint 960..979 (R2)
                    prior = calibrate_unsupervised_prior_on_disjoint_seeds(
                        scorer=scorer,
                        seed_start=cal_seed_range[0],
                        seed_end=cal_seed_range[1],
                        eval_seeds=sorted(ALL_RESERVED_SEEDS),
                        snr_levels=(0.50, 0.80, 0.95),
                        clear_ratio=0.5,
                        max_steps=12,
                    )
                    prior.assert_disjoint_from(ALL_RESERVED_SEEDS)
                    prior_path = prior.save_json(ear_dir / f"positional_prior_{slug}.json")

                    # 1c. Score disjoint 1000..1159 (n=160) -> offline F3_no_pkmed ROC & SpectralLineGate
                    spectral_eps, spec_prefill = _collect_disjoint_spectral_episodes(
                        scorer=scorer,
                        seed_start=spectral_seed_start,
                        num_episodes=spectral_episodes,
                        snr_levels=(0.50, 0.80, 0.95),
                        clear_ratio=0.5,
                        max_steps=12,
                        forbidden_eval_seeds=sorted(ALL_RESERVED_SEEDS),
                    )
                    spectral_gate, f3_roc = compute_offline_f3_spectral_roc(
                        spectral_eps,
                        prior=prior,
                        feature_names=DEFAULT_SPECTRAL_FEATURES,
                        c_reg=1.0,
                        threshold=0.0,
                        eps=0.50,
                        ema_alpha=0.20,
                        n_folds=5,
                        eval_seeds_for_disjoint_check=sorted(ALL_RESERVED_SEEDS),
                        model_name=ear_id,
                        protocol=f"exp21_disjoint_train_{spectral_seed_start}_{spectral_seed_start + spectral_episodes - 1}",
                    )
                    spectral_gate.assert_disjoint_from(ALL_RESERVED_SEEDS)
                    gate_path = spectral_gate.save_json(ear_dir / f"spectral_gate_{slug}.json")
                    _write_json(ear_dir / f"f3_offline_roc_{slug}.json", f3_roc)
                    cv_m = f3_roc["cv"]
                    print(
                        f"[exp21-p1:{slug}] F3_no_pkmed 5-fold CV | "
                        f"Ev_ROC={cv_m['ev_roc_auc']:.4f} CvsD_ROC={cv_m['cvsd_roc_auc']:.4f} "
                        f"Ep_ROC={cv_m['ep_roc_auc']:.4f} ClearFPR@100%={cv_m['clear_fpr_at_100_recall']*100:.1f}%",
                        flush=True,
                    )

                    # 1d. Evaluate ear + spectral_gate feeding unchanged Stage 2B-1 4B LoRA cortex
                    _cuda_release()
                    eval_canon = run_stage2a_benchmark(
                        a4_mode="latched_trace",
                        policy_backend=backend,
                        model_id=policy_model_id,
                        sensor_model_id=ear_id,
                        adapter_path=stage2b1_adapter_dir if backend == "hf" else None,
                        gate_type="spectral",
                        spectral_gate_json=gate_path,
                        use_incremental_kv=True,
                        episodes=canonical_episodes,
                        clear_ratio=0.5,
                        snr_levels=(0.50, 0.80, 0.95),
                        seed_start=3000,
                        max_steps=12,
                        max_seq_len=16384,
                        temperature=0.0,
                        max_new_tokens=eval_max_new_tokens,
                        shared_hf_model=c_model,
                        shared_hf_tokenizer=c_tok,
                        shared_sensor_model=ear_model,
                        shared_sensor_tokenizer=ear_tok,
                        output_dir=ear_dir / "eval_canon_spectral",
                    )
                    print("\n" + format_stage2a_summary(eval_canon), flush=True)

                    _cuda_release()
                    eval_ood98 = run_stage2a_benchmark(
                        a4_mode="latched_trace",
                        policy_backend=backend,
                        model_id=policy_model_id,
                        sensor_model_id=ear_id,
                        adapter_path=stage2b1_adapter_dir if backend == "hf" else None,
                        gate_type="spectral",
                        spectral_gate_json=gate_path,
                        use_incremental_kv=True,
                        episodes=ood_episodes,
                        clear_ratio=0.5,
                        snr_levels=(0.98,),
                        seed_start=4000,
                        max_steps=12,
                        max_seq_len=24576,
                        temperature=0.0,
                        max_new_tokens=eval_max_new_tokens,
                        shared_hf_model=c_model,
                        shared_hf_tokenizer=c_tok,
                        shared_sensor_model=ear_model,
                        shared_sensor_tokenizer=ear_tok,
                        output_dir=ear_dir / "eval_ood98_spectral",
                    )
                    print("\n" + format_stage2a_summary(eval_ood98), flush=True)

                    ears_results[ear_id] = {
                        "ear_model_id": ear_id,
                        "ear_slug": slug,
                        "sensor_params_b": float(infer_model_params_billions(ear_id)),
                        "kv_parity": kv_parity,
                        "prior_json": str(prior_path),
                        "spectral_gate_json": str(gate_path),
                        "spectral_fit_episodes": int(spectral_episodes),
                        "spectral_fit_prefill_tokens": int(spec_prefill),
                        "f3_offline_roc": f3_roc,
                        "eval_canon": compact_eval_telemetry(eval_canon),
                        "eval_ood98": compact_eval_telemetry(eval_ood98),
                        "elapsed_seconds": round(time.perf_counter() - t_ear, 2),
                    }
                finally:
                    # Cleanly unload this ear before loading the next ear
                    if scorer is not None:
                        scorer.reset_episode()
                    scorer = None
                    ear_model = None
                    ear_tok = None
                    _cuda_release()

            selection = select_smallest_viable_ear(ears_results, ear_order=ear_models)
            phase1_summary = {
                "phase": 1,
                "name": "phase1_dual_ear_screening",
                "policy_model_id": policy_model_id,
                "cal_seed_range": list(cal_seed_range),
                "spectral_seed_range": [
                    spectral_seed_start,
                    spectral_seed_start + spectral_episodes - 1,
                ],
                "ears": ears_results,
                "selection": selection,
                "elapsed_seconds": round(time.perf_counter() - t_p1, 2),
                "contracts_sha256": _read_contracts_sha256(),
            }
            _write_json(phase1_summary_path, phase1_summary)
            _write_done_marker(
                phase1_dir,
                {
                    "phase": 1,
                    "selected_ear": selection["selected_ear_model_id"],
                    "cleared_gate": selection["cleared_gate"],
                    "elapsed_seconds": phase1_summary["elapsed_seconds"],
                },
            )
            if on_phase_complete is not None:
                on_phase_complete(1, phase1_dir)

        selection = phase1_summary["selection"]
        winning_ear_id = str(selection["selected_ear_model_id"])
        winning_slug = ear_slug(winning_ear_id)
        winning_p1 = phase1_summary["ears"][winning_ear_id]
        winning_prior_json = Path(winning_p1["prior_json"])
        print(
            f"[exp21] Phase 1 selection -> {winning_ear_id} (cleared_gate={selection['cleared_gate']}): "
            f"{selection['selection_reason']}",
            flush=True,
        )

        # ==================================================================
        # PHASE 2: Label-Free RLVR (`P1.3.2` Recipe) on Smallest Viable Ear
        # ==================================================================
        rlvr_dir = phase2_dir / f"rlvr_{winning_slug}"
        winning_valve_json = rlvr_dir / "synaptic_valve.json"

        if (not force_rerun) and _is_phase_done(
            phase2_dir, [phase2_summary_path, winning_valve_json]
        ):
            print(f"[exp21] Phase 2 already complete ({phase2_summary_path}); reusing.", flush=True)
            phase2_summary = json.loads(phase2_summary_path.read_text(encoding="utf-8"))
        else:
            phase2_dir.mkdir(parents=True, exist_ok=True)
            t_p2 = time.perf_counter()
            c_model, c_tok = _ensure_cortex_loaded()
            scorer2: OnlineTraceScorer | None = None
            ear_model2: Any | None = None
            ear_tok2: Any | None = None

            try:
                scorer2, ear_model2, ear_tok2 = _load_ear(winning_ear_id, max_seq_len=24576)
                print(
                    f"[exp21-p2] Training 100% label-free RLVR valve on winning ear {winning_ear_id} "
                    f"(seeds={rlvr_fog_train_range}, snr={rlvr_fog_snr_levels}, G={rlvr_group_size}, "
                    f"epochs={rlvr_epochs}, ppo_epochs={rlvr_ppo_epochs})...",
                    flush=True,
                )
                rlvr_metrics = train_stage2b2_rlvr_valve(
                    env_mode="fog_repo",
                    output_dir=rlvr_dir,
                    policy_backend=backend,
                    model_id=policy_model_id,
                    sensor_model_id=winning_ear_id,
                    adapter_path=stage2b1_adapter_dir if backend == "hf" else None,
                    prior_json=winning_prior_json,
                    fog_train_range=rlvr_fog_train_range,
                    fog_snr_levels=rlvr_fog_snr_levels,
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
                    lambda_ret=rlvr_lambda_ret,
                    sparsity_ramp_low=rlvr_sparsity_ramp_low,
                    sparsity_ramp_high=rlvr_sparsity_ramp_high,
                    write_bias_init=rlvr_write_bias_init,
                    max_latched_per_rollout=rlvr_max_latched_per_rollout,
                    lr=rlvr_lr,
                    seed=seed,
                    use_incremental_kv=True,
                    shared_hf_model=c_model,
                    shared_hf_tokenizer=c_tok,
                    shared_sensor_model=ear_model2,
                    shared_sensor_tokenizer=ear_tok2,
                    evaluate_unseen=False,
                )
                if not winning_valve_json.is_file():
                    raise FileNotFoundError(
                        f"Expected winning ear RLVR valve at {winning_valve_json}"
                    )

                _cuda_release()
                eval_canon_rlvr = run_stage2a_benchmark(
                    a4_mode="latched_trace",
                    policy_backend=backend,
                    model_id=policy_model_id,
                    sensor_model_id=winning_ear_id,
                    adapter_path=stage2b1_adapter_dir if backend == "hf" else None,
                    gate_type="synaptic_valve",
                    synaptic_valve_json=winning_valve_json,
                    use_incremental_kv=True,
                    episodes=canonical_episodes,
                    clear_ratio=0.5,
                    snr_levels=(0.50, 0.80, 0.95),
                    seed_start=3000,
                    max_steps=12,
                    max_seq_len=16384,
                    temperature=0.0,
                    max_new_tokens=eval_max_new_tokens,
                    shared_hf_model=c_model,
                    shared_hf_tokenizer=c_tok,
                    shared_sensor_model=ear_model2,
                    shared_sensor_tokenizer=ear_tok2,
                    output_dir=phase2_dir / f"eval_canon_rlvr_{winning_slug}",
                )
                print("\n" + format_stage2a_summary(eval_canon_rlvr), flush=True)

                _cuda_release()
                eval_ood98_rlvr = run_stage2a_benchmark(
                    a4_mode="latched_trace",
                    policy_backend=backend,
                    model_id=policy_model_id,
                    sensor_model_id=winning_ear_id,
                    adapter_path=stage2b1_adapter_dir if backend == "hf" else None,
                    gate_type="synaptic_valve",
                    synaptic_valve_json=winning_valve_json,
                    use_incremental_kv=True,
                    episodes=ood_episodes,
                    clear_ratio=0.5,
                    snr_levels=(0.98,),
                    seed_start=4000,
                    max_steps=12,
                    max_seq_len=24576,
                    temperature=0.0,
                    max_new_tokens=eval_max_new_tokens,
                    shared_hf_model=c_model,
                    shared_hf_tokenizer=c_tok,
                    shared_sensor_model=ear_model2,
                    shared_sensor_tokenizer=ear_tok2,
                    output_dir=phase2_dir / f"eval_ood98_rlvr_{winning_slug}",
                )
                print("\n" + format_stage2a_summary(eval_ood98_rlvr), flush=True)

                phase2_summary = {
                    "phase": 2,
                    "name": "phase2_winning_ear_rlvr",
                    "winning_ear_model_id": winning_ear_id,
                    "winning_ear_slug": winning_slug,
                    "sensor_params_b": float(infer_model_params_billions(winning_ear_id)),
                    "cleared_phase1_gate": bool(selection["cleared_gate"]),
                    "physics_gap_note": selection.get("physics_gap_note"),
                    "synaptic_valve_json": str(winning_valve_json),
                    "rlvr_train_metrics_json": str(rlvr_dir / "rlvr_train_metrics.json"),
                    "rlvr_best_epoch": int(rlvr_metrics["best_epoch"]),
                    "rlvr_best_det_obj": float(rlvr_metrics["best_det_obj"]),
                    "rlvr_best_det_fog_pass_rate": rlvr_metrics.get("best_det_fog_pass_rate"),
                    "rlvr_memoization_stats": rlvr_metrics.get("memoization_stats"),
                    "rlvr_epochs": rlvr_metrics.get("epochs", []),
                    "eval_canon_rlvr": compact_eval_telemetry(eval_canon_rlvr),
                    "eval_ood98_rlvr": compact_eval_telemetry(eval_ood98_rlvr),
                    "elapsed_seconds": round(time.perf_counter() - t_p2, 2),
                    "contracts_sha256": _read_contracts_sha256(),
                }
                _write_json(phase2_summary_path, phase2_summary)
                _write_done_marker(
                    phase2_dir,
                    {
                        "phase": 2,
                        "winning_ear": winning_ear_id,
                        "best_epoch": phase2_summary["rlvr_best_epoch"],
                        "elapsed_seconds": phase2_summary["elapsed_seconds"],
                    },
                )
                if on_phase_complete is not None:
                    on_phase_complete(2, phase2_dir)
            finally:
                if scorer2 is not None:
                    scorer2.reset_episode()
                scorer2 = None
                ear_model2 = None
                ear_tok2 = None
                _cuda_release()

        # ==================================================================
        # PHASE 3: Matched-GPU Stopwatch, Sensor/Policy Split & Peak VRAM Audit
        # ==================================================================
        if (not force_rerun) and _is_phase_done(
            phase3_dir, [phase3_summary_path, top_level_bench_path]
        ):
            print(f"[exp21] Phase 3 already complete ({phase3_summary_path}); reusing.", flush=True)
            phase3_summary = json.loads(phase3_summary_path.read_text(encoding="utf-8"))
        else:
            phase3_dir.mkdir(parents=True, exist_ok=True)
            t_p3 = time.perf_counter()
            slices_spec: tuple[tuple[str, int, tuple[float, ...], int], ...] = (
                ("snr_095", 3000, (0.95,), 16384),
                ("snr_098", 4000, (0.98,), 24576),
            )
            slice_results: dict[str, dict[str, Any]] = {
                s_name: {} for s_name, _, _, _ in slices_spec
            }
            arm_metadata: dict[str, dict[str, Any]] = {}

            # Arm 1: P1.3.2 4B RLVR (`4B` ear + `4B` cortex sharing single model in VRAM)
            c_model, c_tok = _ensure_cortex_loaded()
            four_b_gate_type = "synaptic_valve" if p132_4b_valve_json is not None else "spectral"
            four_b_spec_fallback = (
                None
                if p132_4b_valve_json is not None
                else Path(phase1_summary["ears"][winning_ear_id]["spectral_gate_json"])
            )
            arm_metadata["p132_4b_rlvr"] = {
                "sensor_model_id": policy_model_id,
                "policy_model_id": policy_model_id,
                "gate_type": four_b_gate_type,
                "gate_checkpoint": str(p132_4b_valve_json or four_b_spec_fallback),
            }
            for s_name, s_start, s_snrs, s_max_seq in slices_spec:
                _cuda_release()
                rep_4b = run_stage2a_benchmark(
                    a4_mode="latched_trace",
                    policy_backend=backend,
                    model_id=policy_model_id,
                    sensor_model_id=policy_model_id,
                    adapter_path=stage2b1_adapter_dir if backend == "hf" else None,
                    gate_type=four_b_gate_type,
                    synaptic_valve_json=p132_4b_valve_json,
                    spectral_gate_json=four_b_spec_fallback,
                    use_incremental_kv=True,
                    episodes=benchmark_slice_episodes,
                    clear_ratio=0.5,
                    snr_levels=s_snrs,
                    seed_start=s_start,
                    max_steps=12,
                    max_seq_len=s_max_seq,
                    temperature=0.0,
                    max_new_tokens=eval_max_new_tokens,
                    shared_hf_model=c_model,
                    shared_hf_tokenizer=c_tok,
                    output_dir=phase3_dir / f"p132_4b_rlvr_{s_name}",
                )
                slice_results[s_name]["p132_4b_rlvr"] = compact_eval_telemetry(rep_4b)

            # Arms 2 & 3: Each asymmetric ear (`0.6B`, `1.7B`) loaded cleanly one at a time
            for ear_id in ear_models:
                slug = ear_slug(ear_id)
                arm_key = f"asymmetric_{slug}"
                is_winner = ear_id == winning_ear_id
                ear_gate_type = "synaptic_valve" if is_winner else "spectral"
                ear_valve_path = Path(phase2_summary["synaptic_valve_json"]) if is_winner else None
                ear_spec_path = (
                    None
                    if is_winner
                    else Path(phase1_summary["ears"][ear_id]["spectral_gate_json"])
                )
                arm_metadata[arm_key] = {
                    "sensor_model_id": ear_id,
                    "policy_model_id": policy_model_id,
                    "gate_type": ear_gate_type,
                    "is_phase2_winner": bool(is_winner),
                    "gate_checkpoint": str(ear_valve_path or ear_spec_path),
                }

                e_scorer: OnlineTraceScorer | None = None
                e_model: Any | None = None
                e_tok: Any | None = None
                try:
                    _cuda_release()
                    e_scorer, e_model, e_tok = _load_ear(ear_id, max_seq_len=24576)
                    for s_name, s_start, s_snrs, s_max_seq in slices_spec:
                        _cuda_release()
                        rep_ear = run_stage2a_benchmark(
                            a4_mode="latched_trace",
                            policy_backend=backend,
                            model_id=policy_model_id,
                            sensor_model_id=ear_id,
                            adapter_path=stage2b1_adapter_dir if backend == "hf" else None,
                            gate_type=ear_gate_type,
                            synaptic_valve_json=ear_valve_path,
                            spectral_gate_json=ear_spec_path,
                            use_incremental_kv=True,
                            episodes=benchmark_slice_episodes,
                            clear_ratio=0.5,
                            snr_levels=s_snrs,
                            seed_start=s_start,
                            max_steps=12,
                            max_seq_len=s_max_seq,
                            temperature=0.0,
                            max_new_tokens=eval_max_new_tokens,
                            shared_hf_model=c_model,
                            shared_hf_tokenizer=c_tok,
                            shared_sensor_model=e_model,
                            shared_sensor_tokenizer=e_tok,
                            output_dir=phase3_dir / f"{arm_key}_{s_name}",
                        )
                        slice_results[s_name][arm_key] = compact_eval_telemetry(rep_ear)
                finally:
                    if e_scorer is not None:
                        e_scorer.reset_episode()
                    e_scorer = None
                    e_model = None
                    e_tok = None
                    _cuda_release()

            # Unload Stage 2B-1 4B cortex completely before loading A2-LoRA for true 1:1 VRAM audit
            _unload_cortex()

            # Arm 4: Baseline A2-LoRA (`4B` raw control)
            if backend == "hf":  # pragma: no cover
                print(
                    f"[exp21-p3] Loading A2-LoRA control from {a2_lora_adapter_dir}...",
                    flush=True,
                )
                a2_model, a2_tok = load_shared_hf_model(
                    policy_model_id,
                    adapter_path=a2_lora_adapter_dir,
                )
            arm_metadata["baseline_a2_lora"] = {
                "sensor_model_id": None,
                "policy_model_id": policy_model_id,
                "gate_type": "none",
                "adapter_path": str(a2_lora_adapter_dir) if a2_lora_adapter_dir is not None else None,
            }
            for s_name, s_start, s_snrs, s_max_seq in slices_spec:
                _cuda_release()
                rep_a2 = run_stage2a_benchmark(
                    a4_mode="baseline_a2",
                    policy_backend=backend,
                    model_id=policy_model_id,
                    adapter_path=a2_lora_adapter_dir if backend == "hf" else None,
                    use_incremental_kv=False,
                    episodes=benchmark_slice_episodes,
                    clear_ratio=0.5,
                    snr_levels=s_snrs,
                    seed_start=s_start,
                    max_steps=12,
                    max_seq_len=s_max_seq,
                    temperature=0.0,
                    max_new_tokens=eval_max_new_tokens,
                    shared_hf_model=a2_model,
                    shared_hf_tokenizer=a2_tok,
                    output_dir=phase3_dir / f"baseline_a2_lora_{s_name}",
                )
                slice_results[s_name]["baseline_a2_lora"] = compact_eval_telemetry(rep_a2)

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
                "winning_ear_model_id": winning_ear_id,
                "arms": arm_metadata,
                "slices": slice_results,
                "elapsed_seconds": round(time.perf_counter() - t_p3, 2),
                "contracts_sha256": _read_contracts_sha256(),
            }
            _write_json(phase3_summary_path, phase3_summary)
            _write_json(top_level_bench_path, phase3_summary)
            _write_done_marker(
                phase3_dir,
                {
                    "phase": 3,
                    "gpu_device": gpu_device,
                    "episodes_per_slice": int(benchmark_slice_episodes),
                    "elapsed_seconds": phase3_summary["elapsed_seconds"],
                },
            )
            if on_phase_complete is not None:
                on_phase_complete(3, phase3_dir)

        overall_summary = {
            "experiment": "exp21_asymmetric_sensory_ear",
            "backend": backend,
            "policy_model_id": policy_model_id,
            "ear_models": list(ear_models),
            "winning_ear_model_id": winning_ear_id,
            "phase1": phase1_summary,
            "phase2": phase2_summary,
            "phase3": phase3_summary,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "contracts_sha256": _read_contracts_sha256(),
        }
        _write_json(out_root / "exp21_summary.json", overall_summary)
        return overall_summary
    finally:
        _unload_cortex()
        a2_model = None
        a2_tok = None
        _cuda_release()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Experiment 2.1: Decoupled Asymmetric Sensory Ears (0.6B/1.7B -> 4B Cortex)."
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/stage2b2_exp21_asymmetric_ear"),
        help="Output root directory (default: runs/stage2b2_exp21_asymmetric_ear).",
    )
    parser.add_argument(
        "--backend",
        choices=("hf", "mock"),
        default="mock",
        help="Execution backend ('hf' on GPU or 'mock' on CPU).",
    )
    parser.add_argument(
        "--policy-model",
        default=DEFAULT_POLICY_MODEL_ID,
        help="Frozen Stage 2B-1 policy cortex base model ID (default: Qwen/Qwen3-4B).",
    )
    parser.add_argument(
        "--ear-models",
        default=",".join(DEFAULT_EAR_MODELS),
        help="Comma-separated frozen sensory ear model IDs in ascending size order.",
    )
    parser.add_argument("--stage2b1-adapter-dir", type=Path, default=None)
    parser.add_argument("--a2-lora-adapter-dir", type=Path, default=None)
    parser.add_argument("--p132-4b-valve-json", type=Path, default=None)
    parser.add_argument("--spectral-episodes", type=int, default=160)
    parser.add_argument("--canonical-episodes", type=int, default=40)
    parser.add_argument("--ood-episodes", type=int, default=24)
    parser.add_argument("--rlvr-epochs", type=int, default=6)
    parser.add_argument("--rlvr-group-size", type=int, default=8)
    parser.add_argument("--benchmark-slice-episodes", type=int, default=12)
    parser.add_argument("--force-rerun", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    ears = tuple(s.strip() for s in str(args.ear_models).split(",") if s.strip())
    summary = run_exp21_asymmetric_ear(
        output_root=args.output_root,
        backend=args.backend,
        policy_model_id=args.policy_model,
        ear_models=ears,
        stage2b1_adapter_dir=args.stage2b1_adapter_dir,
        a2_lora_adapter_dir=args.a2_lora_adapter_dir,
        p132_4b_valve_json=args.p132_4b_valve_json,
        spectral_episodes=args.spectral_episodes,
        canonical_episodes=args.canonical_episodes,
        ood_episodes=args.ood_episodes,
        rlvr_epochs=args.rlvr_epochs,
        rlvr_group_size=args.rlvr_group_size,
        benchmark_slice_episodes=args.benchmark_slice_episodes,
        force_rerun=args.force_rerun,
        seed=args.seed,
    )
    print(
        f"[exp21] Complete | winner={summary['winning_ear_model_id']} "
        f"| elapsed={summary['elapsed_seconds']:.1f}s",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
