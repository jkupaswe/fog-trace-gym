#!/usr/bin/env python3
"""Greenfield Experiment 2.2: Bitter-Lesson Baseline on Blind `RCAEval` RE2/RE3.

Strictly zero hand-crafted sensory equations (no STFT/FFT, no `PositionalPrior`, no `L'Hopital`
MAD ratios, no `Delta_NLL` anchor rules, no conditional sparsity ramps):
  - Frozen `Qwen/Qwen3-0.6B` ear -> tiny generic neural gate (`RawNLLConvGate`, `2,498` params,
    strictly causal 1D ConvNet over raw `token_nlls` with fixed-budget Plackett-Luce top-10%) ->
    clean base `Qwen/Qwen3-4B` diagnosis cortex (ZERO LoRA adapters, `R4`).

Four checkpointed phases (each writes `done.marker` and fires `on_phase_complete`):
  0. `phase0_split_and_export`:
     - Cache `phamquiluan/RCAEval` `cases.parquet` + only the `75` stratified selected cases
       (`15` cal + `60` blind across `RE2-{OB,SS,TT}` & `RE3-{OB,SS,TT}`, `0` overlap, `R2`).
     - Export strict blind case views (ZERO `root_cause_service`, `fault_type`, `inject_time`)
       and separate post-hoc answers + out-of-band forensic span sidecars.
  1. `phase1_ear_cache`:
     - Single-pass frozen `Qwen/Qwen3-0.6B` streaming over all `75` blind streams caching
       `token_nlls`, `W=64` `block_mean_nlls`, and mid-layer `block_hidden_states` (`fp16`).
     - Fully unloads `0.6B` afterward so Phase 3 VRAM is 100% clean.
  2. `phase2_arm_d_cal_rlvr`:
     - Live `verify_conv_gate_strict_causality` check (`R6`).
     - Outcome-only Plackett-Luce GRPO (`R5`) on the `15` disjoint cal cases (`G=4`, `4` epochs,
       reward `+1.0` AC@1 / `+0.5` AC@3 / `+0.25` AC@5 / `0.0` miss from clean base `Qwen3-4B`).
  3. `phase3_blind_eval_4arms`:
     - Evaluates all 4 apples-to-apples arms on the `60` blind cases (ZERO memoization, ZERO
       ground-truth access, strict per-arm GPU load/reset/unload isolation):
         * `arm_a_raw_telemetry`: Unfiltered chronological/tail telemetry -> base `Qwen3-4B`
         * `arm_b_sre_regex`: SRE error/warn regex capped to `10%` budget -> base `Qwen3-4B`
         * `arm_c_raw_nll_top10`: Raw `0.6B` `W=64` block NLL top-`10%` -> base `Qwen3-4B`
         * `arm_d_conv_gate_top10`: Learned `RawNLLConvGate` top-`10%` -> base `Qwen3-4B`
  4. `phase4_posthoc_forensics`:
     - Read-only official `RCAEval` scoreboard (`AC@1`, `AC@3`, `AC@5`, `Avg@5`, `Inspected@root`),
       Root-Cause Span Recall & Signal Concentration Lift, Failure-Mode Taxonomy Autopsy
       (`(a)` Opening Prefix, `(b)` Pre-Inject Static/UUID, `(c)` Downstream Chatter,
       `(d)` True Root-Cause Spans), and zero-training `0.6B` Hidden-State Cosine-Drift Probe.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import gc
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

# Ensure repo root is importable when invoked as ./scripts/exp22_rcaeval_bitter_lesson.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from a4_memory.backend import load_frozen_hf_sensor_model
from a4_memory.neural_gate import (
    CachedEarCase,
    ConvGateAdamW,
    DEFAULT_BLOCK_SIZE,
    DEFAULT_KEEP_FRACTION,
    HFChunkedNLLHiddenScorer,
    MockChunkedNLLHiddenScorer,
    PlackettLuceRollout,
    RawNLLConvGate,
    compute_diagnosis_outcome_reward,
    compute_keep_budget,
    plackett_luce_grpo_update,
    plackett_luce_sample,
    render_selected_blocks,
    select_top_k_deterministic,
    verify_conv_gate_strict_causality,
)
from a4_memory.sensor import infer_model_params_billions
from eval_adapters.rcaeval_bridge import (
    BLIND_COUNT_PER_SUITE,
    BlindCaseView,
    CAL_COUNTS_PER_SUITE,
    CaseGroundTruth,
    CaseIndexRecord,
    DEFAULT_MAX_AGENT_STEPS,
    DEFAULT_MAX_TOOL_CHARS,
    DiagnosisGenerator,
    HFBaseDiagnosisGenerator,
    MemoizedDiagnosisGenerator,
    MockDiagnosisGenerator,
    StreamSpanMeta,
    assert_blind_view_clean,
    build_stratified_rcaeval_split,
    ensure_selected_cases_cached,
    load_case_from_parquet,
    load_rcaeval_cases_index,
    run_blind_diagnosis_case,
    run_posthoc_forensics,
    score_blind_predictions,
    select_sre_regex_blocks,
)
from fog_gym.runner.harness import _read_contracts_sha256

DEFAULT_EAR_MODEL_ID: str = "Qwen/Qwen3-0.6B"
DEFAULT_CORTEX_MODEL_ID: str = "Qwen/Qwen3-4B"


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return path


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _cuda_full_cleanup() -> float:
    """Release CUDA cache cleanly and return remaining allocated VRAM in MB."""
    gc.collect()
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.empty_cache()
        torch_mod.cuda.synchronize()
        return float(torch_mod.cuda.memory_allocated()) / (1024.0 * 1024.0)
    return 0.0


def _cuda_reset_peak() -> None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()
        torch_mod.cuda.reset_peak_memory_stats()


def _cuda_peak_mb() -> tuple[float, float]:
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and torch_mod.cuda.is_available():
        torch_mod.cuda.synchronize()
        alloc = float(torch_mod.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        res = float(torch_mod.cuda.max_memory_reserved()) / (1024.0 * 1024.0)
        return round(alloc, 2), round(res, 2)
    return 0.0, 0.0


# ---------------------------------------------------------------------------
# Phase 2 Helper: Arm D Calibration RLVR (Outcome-Only Plackett-Luce GRPO, R5)
# ---------------------------------------------------------------------------


def train_arm_d_conv_gate_rlvr(
    *,
    cal_views: Sequence[BlindCaseView],
    cal_ear_by_id: Mapping[str, CachedEarCase],
    cal_root_cause_by_id: Mapping[str, str],
    generator: DiagnosisGenerator,
    output_dir: Path | str,
    block_size: int = DEFAULT_BLOCK_SIZE,
    keep_fraction: float = DEFAULT_KEEP_FRACTION,
    group_size: int = 4,
    epochs: int = 4,
    ppo_epochs: int = 4,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    temperature: float = 1.0,
    clip_eps: float = 0.2,
    beta_ent: float = 0.01,
    max_steps: int = DEFAULT_MAX_AGENT_STEPS,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
    seed: int = 42,
    force_python: bool = False,
) -> tuple[RawNLLConvGate, dict[str, Any]]:
    """Train `RawNLLConvGate` strictly via outcome-only Plackett-Luce GRPO on `15` cal cases (`R5`).

    Notice the signature enforces `R5` structurally: this function receives ONLY
    `cal_root_cause_by_id` (for verifiable end-to-end `AC@1`/`AC@3`/`AC@5` outcome reward) —
    ZERO `inject_time`, ZERO `fault_type`, and ZERO ground-truth span/line labels!
    """
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(seed))

    gate = RawNLLConvGate.create_random(seed=seed, block_size=block_size)
    # Live strict causality verification on the first calibration stream (R6)
    first_cid = cal_views[0].case_id
    causality_report = verify_conv_gate_strict_causality(
        gate,
        cal_ear_by_id[first_cid].token_nlls[: min(512, cal_ear_by_id[first_cid].num_tokens)],
        force_python=force_python,
    )
    if not causality_report["passed"]:
        raise RuntimeError(f"RawNLLConvGate failed strict causality check: {causality_report}")
    print(
        f"[exp22-p2] RawNLLConvGate strict causality PASSED | params={gate.num_parameters} "
        f"max_tok_diff={causality_report['max_prefix_token_diff']:.2e} "
        f"max_blk_diff={causality_report['max_prefix_block_diff']:.2e}",
        flush=True,
    )

    memo_gen = MemoizedDiagnosisGenerator(generator)
    case_token_nlls: dict[str, Sequence[float]] = {
        v.case_id: cal_ear_by_id[v.case_id].token_nlls for v in cal_views
    }

    def _eval_subset(view: BlindCaseView, selected_blocks: Sequence[int]) -> tuple[float, bool, bool, bool, list[str]]:
        ear = cal_ear_by_id[view.case_id]
        rendered = render_selected_blocks(
            view.stream_text,
            ear.block_char_spans,
            selected_blocks,
            max_chars=max_tool_chars,
        )
        retained_tok = len(set(selected_blocks)) * ear.block_size
        pred = run_blind_diagnosis_case(
            blind_view=view,
            arm_name="arm_d_cal_rollout",
            filtered_stream_text=rendered,
            total_stream_tokens=ear.num_tokens,
            retained_stream_tokens=retained_tok,
            generator=memo_gen,
            max_steps=max_steps,
            max_tool_chars=max_tool_chars,
        )
        ranks = pred["ranks"]
        rc = cal_root_cause_by_id[view.case_id]
        rew = compute_diagnosis_outcome_reward(ranks, rc)
        return rew, (rew >= 1.0), (rew >= 0.5), (rew >= 0.25), ranks

    def _eval_deterministic(cur_gate: RawNLLConvGate) -> dict[str, float]:
        rewards: list[float] = []
        ac1s = 0
        ac3s = 0
        ac5s = 0
        for v in cal_views:
            ear = cal_ear_by_id[v.case_id]
            logits = cur_gate.score_blocks(ear.token_nlls, force_python=force_python)
            k = compute_keep_budget(ear.num_blocks, keep_fraction=keep_fraction)
            top_b = select_top_k_deterministic(logits, k)
            rew, is1, is3, is5, _ = _eval_subset(v, top_b)
            rewards.append(rew)
            ac1s += int(is1)
            ac3s += int(is3)
            ac5s += int(is5)
        n = float(max(1, len(cal_views)))
        return {
            "det_mean_reward": round(sum(rewards) / n, 4),
            "det_ac1": round(ac1s / n, 4),
            "det_ac3": round(ac3s / n, 4),
            "det_ac5": round(ac5s / n, 4),
        }

    init_det = _eval_deterministic(gate)
    print(
        f"[exp22-p2] Epoch 00 (init) | det_rew={init_det['det_mean_reward']:.4f} "
        f"AC@1={init_det['det_ac1']*100:.1f}% AC@3={init_det['det_ac3']*100:.1f}% "
        f"AC@5={init_det['det_ac5']*100:.1f}% | memo={memo_gen.hit_rate*100:.0f}%",
        flush=True,
    )

    best_gate = gate.clone()
    best_key = (init_det["det_mean_reward"], init_det["det_ac1"], init_det["det_ac5"])
    best_epoch = 0
    py_opt = ConvGateAdamW(gate, lr=lr, weight_decay=weight_decay, max_grad_norm=1.0)
    history: list[dict[str, Any]] = []
    total_rollouts = 0

    for ep in range(1, int(epochs) + 1):
        t_ep = time.perf_counter()
        progress = (ep - 1) / float(max(1, int(epochs) - 1)) if epochs > 1 else 0.0
        cur_lr = float(lr) * (0.4 + 0.6 * 0.5 * (1.0 + math.cos(math.pi * progress)))

        groups: list[list[PlackettLuceRollout]] = []
        ep_rollout_rews: list[float] = []
        ep_rollout_ac1 = 0

        for v in cal_views:
            ear = cal_ear_by_id[v.case_id]
            logits = gate.score_blocks(ear.token_nlls, force_python=force_python)
            k = compute_keep_budget(ear.num_blocks, keep_fraction=keep_fraction)
            grp: list[PlackettLuceRollout] = []
            for _ in range(int(group_size)):
                sel, step_lps, _tot_lp = plackett_luce_sample(
                    logits, k, temperature=temperature, rng=rng
                )
                rew, is1, is3, is5, _ = _eval_subset(v, sel)
                grp.append(
                    PlackettLuceRollout(
                        case_id=v.case_id,
                        selected_blocks=tuple(sel),
                        old_step_log_probs=tuple(step_lps),
                        reward=float(rew),
                        ac1=bool(is1),
                        ac3=bool(is3),
                        ac5=bool(is5),
                    )
                )
                ep_rollout_rews.append(float(rew))
                ep_rollout_ac1 += int(is1)
                total_rollouts += 1
            groups.append(grp)

        upd = plackett_luce_grpo_update(
            gate,
            case_token_nlls,
            groups,
            lr=cur_lr,
            weight_decay=weight_decay,
            temperature=temperature,
            clip_eps=clip_eps,
            beta_ent=beta_ent,
            ppo_epochs=ppo_epochs,
            python_optimizer=py_opt,
            force_python=force_python,
        )

        det_stats = _eval_deterministic(gate)
        cur_key = (det_stats["det_mean_reward"], det_stats["det_ac1"], det_stats["det_ac5"])
        is_best = cur_key > best_key
        if is_best:
            best_key = cur_key
            best_epoch = ep
            best_gate = gate.clone()

        ep_dt = max(0.0, time.perf_counter() - t_ep)
        mean_ro_rew = sum(ep_rollout_rews) / float(max(1, len(ep_rollout_rews)))
        mean_ro_ac1 = ep_rollout_ac1 / float(max(1, len(ep_rollout_rews)))
        rec = {
            "epoch": int(ep),
            "lr": round(cur_lr, 6),
            "rollout_mean_reward": round(mean_ro_rew, 4),
            "rollout_ac1": round(mean_ro_ac1, 4),
            "det_mean_reward": det_stats["det_mean_reward"],
            "det_ac1": det_stats["det_ac1"],
            "det_ac3": det_stats["det_ac3"],
            "det_ac5": det_stats["det_ac5"],
            "active_groups": int(upd["active_groups"]),
            "mean_grad_norm": round(float(upd["mean_grad_norm"]), 4),
            "mean_first_step_entropy": round(float(upd["mean_first_step_entropy"]), 4),
            "clip_fraction": round(float(upd["clip_fraction"]), 4),
            "memo_hit_rate": round(float(memo_gen.hit_rate), 4),
            "is_best": bool(is_best),
            "elapsed_seconds": round(ep_dt, 2),
        }
        history.append(rec)
        tag = "BEST" if is_best else "kept"
        print(
            f"[Arm D RLVR Ep {ep:02d}/{epochs}] lr={cur_lr:.4f} | "
            f"det_rew={rec['det_mean_reward']:.4f} AC@1={rec['det_ac1']*100:.1f}% "
            f"AC@3={rec['det_ac3']*100:.1f}% AC@5={rec['det_ac5']*100:.1f}% | "
            f"ro_rew={mean_ro_rew:.4f} active_grps={rec['active_groups']}/{len(cal_views)} "
            f"ent0={rec['mean_first_step_entropy']:.2f} gn={rec['mean_grad_norm']:.3f} "
            f"memo={memo_gen.hit_rate*100:.0f}% | {tag} ({ep_dt:.1f}s)",
            flush=True,
        )

    gate_path = best_gate.save_json(out_dir / "raw_nll_conv_gate.json")
    metrics = {
        "stage": "exp22_arm_d_cal_rlvr",
        "label_free_span_r5": True,
        "num_cal_cases": len(cal_views),
        "num_parameters": best_gate.num_parameters,
        "causality_check": causality_report,
        "hyperparams": {
            "block_size": int(block_size),
            "keep_fraction": float(keep_fraction),
            "group_size": int(group_size),
            "epochs": int(epochs),
            "ppo_epochs": int(ppo_epochs),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "temperature": float(temperature),
            "clip_eps": float(clip_eps),
            "beta_ent": float(beta_ent),
            "seed": int(seed),
        },
        "init_det": init_det,
        "best_epoch": int(best_epoch),
        "best_det_mean_reward": float(best_key[0]),
        "best_det_ac1": float(best_key[1]),
        "best_det_ac5": float(best_key[2]),
        "total_rollouts": int(total_rollouts),
        "memo_hits": int(memo_gen.hits),
        "memo_misses": int(memo_gen.misses),
        "memo_hit_rate": round(float(memo_gen.hit_rate), 4),
        "gate_json": str(gate_path),
        "history": history,
        "elapsed_seconds": round(max(0.0, time.perf_counter() - t0), 2),
    }
    _write_json(out_dir / "cal_rlvr_history.json", metrics)
    return best_gate, metrics


# ---------------------------------------------------------------------------
# Phase 3 Helper: Strictly Isolated Single-Arm Blind Evaluation
# ---------------------------------------------------------------------------


def _run_isolated_blind_arm(
    *,
    arm_name: str,
    blind_views: Sequence[BlindCaseView],
    blind_ear_by_id: Mapping[str, CachedEarCase],
    filtered_text_by_case: Mapping[str, str | None],
    retained_tokens_by_case: Mapping[str, int],
    backend: str,
    cortex_model_id: str,
    max_steps: int,
    max_tool_chars: int,
    max_new_tokens: int,
    output_dir: Path,
) -> dict[str, Any]:
    """Run one arm on all `60` blind cases in a strictly isolated local scope for clean VRAM."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_arm = time.perf_counter()

    rem_before = _cuda_full_cleanup()
    _cuda_reset_peak()

    cortex_model: Any = None
    cortex_tok: Any = None
    gen: DiagnosisGenerator | None = None
    preds: dict[str, dict[str, Any]] = {}
    peak_alloc_mb = 0.0
    peak_res_mb = 0.0

    try:
        if backend == "hf":  # pragma: no cover
            print(
                f"[exp22-p3:{arm_name}] Loading clean base {cortex_model_id} (ZERO LoRA, pre_alloc={rem_before:.1f} MB)...",
                flush=True,
            )
            cortex_model, cortex_tok = load_frozen_hf_sensor_model(cortex_model_id)
            gen = HFBaseDiagnosisGenerator(
                model_id=cortex_model_id,
                model=cortex_model,
                tokenizer=cortex_tok,
                max_new_tokens=max_new_tokens,
            )
        else:
            gen = MockDiagnosisGenerator(model_name=f"mock-{cortex_model_id}")

        for idx, view in enumerate(blind_views, start=1):
            ear = blind_ear_by_id[view.case_id]
            pred = run_blind_diagnosis_case(
                blind_view=view,
                arm_name=arm_name,
                filtered_stream_text=filtered_text_by_case[view.case_id],
                total_stream_tokens=ear.num_tokens,
                retained_stream_tokens=retained_tokens_by_case[view.case_id],
                generator=gen,
                max_steps=max_steps,
                max_tool_chars=max_tool_chars,
            )
            preds[view.case_id] = pred
            if idx % 10 == 0 or idx == len(blind_views):
                print(
                    f"[exp22-p3:{arm_name} #{idx:02d}/{len(blind_views)}] "
                    f"case={view.case_id} ({view.dataset}) top1={pred['ranks'][:1]} "
                    f"tok={pred['cortex_total_tokens']} wall={pred['cortex_wall_seconds']:.2f}s",
                    flush=True,
                )

        peak_alloc_mb, peak_res_mb = _cuda_peak_mb()
    finally:
        gen = None
        cortex_model = None
        cortex_tok = None
        rem_after = _cuda_full_cleanup()
        if backend == "hf":  # pragma: no cover
            print(
                f"[exp22-p3:{arm_name}] Unloaded {cortex_model_id} | "
                f"peak_alloc={peak_alloc_mb:.1f}MB peak_res={peak_res_mb:.1f}MB post_cleanup_alloc={rem_after:.1f}MB",
                flush=True,
            )

    # Save locked blind predictions JSONL
    preds_path = out_dir / "predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as fp:
        for view in blind_views:
            fp.write(json.dumps(preds[view.case_id], sort_keys=True, separators=(",", ":")) + "\n")

    arm_meta = {
        "arm_name": arm_name,
        "num_cases": len(blind_views),
        "peak_cuda_memory_mb": float(peak_alloc_mb),
        "peak_cuda_reserved_mb": float(peak_res_mb),
        "elapsed_seconds": round(max(0.0, time.perf_counter() - t_arm), 2),
        "predictions_jsonl": str(preds_path),
    }
    _write_json(out_dir / "arm_meta.json", arm_meta)
    return {
        "meta": arm_meta,
        "predictions": preds,
    }


# ---------------------------------------------------------------------------
# Full 4-Phase Orchestrator
# ---------------------------------------------------------------------------


def run_exp22_rcaeval_bitter_lesson(
    *,
    output_root: Path | str,
    dataset_cache_dir: Path | str,
    backend: str = "hf",
    ear_model_id: str = DEFAULT_EAR_MODEL_ID,
    cortex_model_id: str = DEFAULT_CORTEX_MODEL_ID,
    block_size: int = DEFAULT_BLOCK_SIZE,
    keep_fraction: float = DEFAULT_KEEP_FRACTION,
    cal_counts_per_suite: Mapping[str, int] = CAL_COUNTS_PER_SUITE,
    blind_count_per_suite: int = BLIND_COUNT_PER_SUITE,
    rlvr_group_size: int = 4,
    rlvr_epochs: int = 4,
    rlvr_ppo_epochs: int = 4,
    rlvr_lr: float = 3e-3,
    rlvr_temperature: float = 1.0,
    max_agent_steps: int = DEFAULT_MAX_AGENT_STEPS,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
    max_new_tokens: int = 220,
    seed: int = 42,
    force_rerun: bool = False,
    on_phase_complete: Callable[[int, Path], None] | None = None,
    # Optional offline fixture injection strictly for local CPU unit tests (R6)
    preloaded_cal_bundle: Sequence[tuple[BlindCaseView, CaseGroundTruth, list[StreamSpanMeta]]] | None = None,
    preloaded_blind_bundle: Sequence[tuple[BlindCaseView, CaseGroundTruth, list[StreamSpanMeta]]] | None = None,
) -> dict[str, Any]:
    """Run Greenfield Experiment 2.2 across all 4 checkpointed phases."""
    t_total = time.perf_counter()
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    contracts_sha = _read_contracts_sha256()

    p0_dir = out_root / "phase0_split_and_export"
    p1_dir = out_root / "phase1_ear_cache"
    p2_dir = out_root / "phase2_arm_d_cal_rlvr"
    p3_dir = out_root / "phase3_blind_eval_4arms"
    p4_dir = out_root / "phase4_posthoc_forensics"

    # =========================================================================
    # PHASE 0: Stratified Split Lock & Strict Blind Export (R2)
    # =========================================================================
    p0_done = p0_dir / "done.marker"
    if p0_done.is_file() and not force_rerun:
        print("[exp22] Phase 0 already completed; loading exported blind views...", flush=True)
    else:
        t_p0 = time.perf_counter()
        p0_dir.mkdir(parents=True, exist_ok=True)
        (p0_dir / "blind_views").mkdir(parents=True, exist_ok=True)
        (p0_dir / "cal_views").mkdir(parents=True, exist_ok=True)
        (p0_dir / "forensics").mkdir(parents=True, exist_ok=True)

        if preloaded_cal_bundle is not None and preloaded_blind_bundle is not None:
            cal_bundles = list(preloaded_cal_bundle)
            blind_bundles = list(preloaded_blind_bundle)
            cal_ids = {v.case_id for v, _, _ in cal_bundles}
            blind_ids = {v.case_id for v, _, _ in blind_bundles}
            if cal_ids & blind_ids:
                raise AssertionError(f"R2 overlap between preloaded cal & blind: {cal_ids & blind_ids}")
            for v, gt, _ in cal_bundles + blind_bundles:
                assert_blind_view_clean(v, gt)
        else:
            index_records = load_rcaeval_cases_index(dataset_cache_dir)
            cal_items, blind_items = build_stratified_rcaeval_split(
                index_records,
                cal_counts_per_suite=cal_counts_per_suite,
                blind_count_per_suite=blind_count_per_suite,
                seed=seed,
            )
            all_raw_names = [r.raw_case_name for _, r in cal_items] + [
                r.raw_case_name for _, r in blind_items
            ]
            ensure_selected_cases_cached(dataset_cache_dir, all_raw_names)

            cal_bundles = []
            for cid, rec in cal_items:
                cal_bundles.append(
                    load_case_from_parquet(
                        Path(dataset_cache_dir) / rec.raw_case_name,
                        case_id=cid,
                        record=rec,
                    )
                )
            blind_bundles = []
            for cid, rec in blind_items:
                blind_bundles.append(
                    load_case_from_parquet(
                        Path(dataset_cache_dir) / rec.raw_case_name,
                        case_id=cid,
                        record=rec,
                    )
                )

        # Persist strict blind views cleanly separate from answers & forensic sidecars
        for view, gt, spans in cal_bundles:
            _write_json(p0_dir / "cal_views" / f"{view.case_id}.json", view.to_dict())
            _write_json(p0_dir / "forensics" / f"{view.case_id}.spans.json", [s.to_dict() for s in spans])
        for view, gt, spans in blind_bundles:
            _write_json(p0_dir / "blind_views" / f"{view.case_id}.json", view.to_dict())
            _write_json(p0_dir / "forensics" / f"{view.case_id}.spans.json", [s.to_dict() for s in spans])

        with (p0_dir / "cal_answers.jsonl").open("w", encoding="utf-8") as fp:
            for _, gt, _ in cal_bundles:
                fp.write(json.dumps(gt.to_dict(), sort_keys=True) + "\n")
        with (p0_dir / "blind_answers.jsonl").open("w", encoding="utf-8") as fp:
            for _, gt, _ in blind_bundles:
                fp.write(json.dumps(gt.to_dict(), sort_keys=True) + "\n")

        split_manifest = {
            "phase": 0,
            "name": "phase0_split_and_export",
            "seed": int(seed),
            "num_cal": len(cal_bundles),
            "num_blind": len(blind_bundles),
            "cal_case_ids": [v.case_id for v, _, _ in cal_bundles],
            "blind_case_ids": [v.case_id for v, _, _ in blind_bundles],
            "cal_by_dataset": {
                ds: sum(1 for v, _, _ in cal_bundles if v.dataset == ds)
                for ds in sorted({v.dataset for v, _, _ in cal_bundles})
            },
            "blind_by_dataset": {
                ds: sum(1 for v, _, _ in blind_bundles if v.dataset == ds)
                for ds in sorted({v.dataset for v, _, _ in blind_bundles})
            },
            "elapsed_seconds": round(max(0.0, time.perf_counter() - t_p0), 2),
        }
        _write_json(p0_dir / "split_manifest.json", split_manifest)
        p0_done.write_text("ok\n", encoding="utf-8")
        if on_phase_complete is not None:
            on_phase_complete(0, p0_dir)

    split_manifest = _read_json(p0_dir / "split_manifest.json")
    cal_views = [
        BlindCaseView.from_dict(_read_json(p0_dir / "cal_views" / f"{cid}.json"))
        for cid in split_manifest["cal_case_ids"]
    ]
    blind_views = [
        BlindCaseView.from_dict(_read_json(p0_dir / "blind_views" / f"{cid}.json"))
        for cid in split_manifest["blind_case_ids"]
    ]
    cal_answers = [
        CaseGroundTruth.from_dict(json.loads(ln))
        for ln in (p0_dir / "cal_answers.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    blind_answers = [
        CaseGroundTruth.from_dict(json.loads(ln))
        for ln in (p0_dir / "blind_answers.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]

    # Hard R2 verification before any sensory scoring or diagnosis
    assert set(v.case_id for v in cal_views).isdisjoint(set(v.case_id for v in blind_views))
    for v in cal_views + blind_views:
        assert_blind_view_clean(v)

    # =========================================================================
    # PHASE 1: Single-Pass Frozen Qwen3-0.6B Ear + Mid-Layer Hidden Cache
    # =========================================================================
    p1_done = p1_dir / "done.marker"
    if p1_done.is_file() and not force_rerun:
        print("[exp22] Phase 1 already completed; loading cached 0.6B outputs...", flush=True)
        p1_summary = _read_json(p1_dir / "phase1_summary.json")
    else:
        t_p1 = time.perf_counter()
        p1_dir.mkdir(parents=True, exist_ok=True)
        _cuda_full_cleanup()
        _cuda_reset_peak()

        ear_model: Any = None
        ear_tok: Any = None
        ear_scorer: Any = None
        all_views = [*cal_views, *blind_views]
        ear_peak_alloc_mb = 0.0
        ear_peak_res_mb = 0.0
        tot_ear_prefill = 0
        tot_ear_wall = 0.0

        try:
            if backend == "hf":  # pragma: no cover
                print(f"[exp22-p1] Loading strictly frozen sensory ear: {ear_model_id}...", flush=True)
                ear_model, ear_tok = load_frozen_hf_sensor_model(ear_model_id)
                ear_scorer = HFChunkedNLLHiddenScorer(
                    model_id=ear_model_id,
                    model=ear_model,
                    tokenizer=ear_tok,
                    block_size=block_size,
                )
            else:
                ear_scorer = MockChunkedNLLHiddenScorer(
                    model_id=f"mock-{ear_model_id}",
                    block_size=block_size,
                )

            for idx, v in enumerate(all_views, start=1):
                cached = ear_scorer.score_stream(v.case_id, v.stream_text)
                cached.save(p1_dir)
                tot_ear_prefill += int(cached.prefill_tokens)
                tot_ear_wall += float(cached.ear_wall_seconds)
                ear_peak_alloc_mb = max(ear_peak_alloc_mb, float(cached.ear_peak_cuda_memory_mb))
                ear_peak_res_mb = max(ear_peak_res_mb, float(cached.ear_peak_cuda_reserved_mb))
                if idx % 15 == 0 or idx == len(all_views):
                    print(
                        f"[exp22-p1 #{idx:02d}/{len(all_views)}] case={v.case_id} ({v.dataset}) "
                        f"toks={cached.num_tokens} blks={cached.num_blocks} "
                        f"prefill={cached.prefill_tokens} wall={cached.ear_wall_seconds:.2f}s",
                        flush=True,
                    )

            g_alloc, g_res = _cuda_peak_mb()
            ear_peak_alloc_mb = max(ear_peak_alloc_mb, g_alloc)
            ear_peak_res_mb = max(ear_peak_res_mb, g_res)
        finally:
            ear_scorer = None
            ear_model = None
            ear_tok = None
            rem_after = _cuda_full_cleanup()
            if backend == "hf":  # pragma: no cover
                print(
                    f"[exp22-p1] Unloaded {ear_model_id} | ear_peak_alloc={ear_peak_alloc_mb:.1f}MB "
                    f"ear_peak_res={ear_peak_res_mb:.1f}MB post_cleanup={rem_after:.1f}MB",
                    flush=True,
                )

        p1_summary = {
            "phase": 1,
            "name": "phase1_ear_cache",
            "ear_model_id": ear_model_id,
            "block_size": int(block_size),
            "num_cases_cached": len(all_views),
            "total_ear_prefill_tokens": int(tot_ear_prefill),
            "mean_ear_prefill_tokens": round(tot_ear_prefill / float(max(1, len(all_views))), 1),
            "total_ear_wall_seconds": round(tot_ear_wall, 2),
            "mean_ear_wall_s_per_case": round(tot_ear_wall / float(max(1, len(all_views))), 4),
            "ear_peak_cuda_memory_mb": round(ear_peak_alloc_mb, 2),
            "ear_peak_cuda_reserved_mb": round(ear_peak_res_mb, 2),
            "elapsed_seconds": round(max(0.0, time.perf_counter() - t_p1), 2),
        }
        _write_json(p1_dir / "phase1_summary.json", p1_summary)
        p1_done.write_text("ok\n", encoding="utf-8")
        if on_phase_complete is not None:
            on_phase_complete(1, p1_dir)

    cal_ear_by_id = {v.case_id: CachedEarCase.load(p1_dir, v.case_id) for v in cal_views}
    blind_ear_by_id = {v.case_id: CachedEarCase.load(p1_dir, v.case_id) for v in blind_views}

    # =========================================================================
    # PHASE 2: Arm D Outcome-Only Plackett-Luce GRPO on 15 Disjoint Cal Cases (R5)
    # =========================================================================
    p2_done = p2_dir / "done.marker"
    if p2_done.is_file() and not force_rerun:
        print("[exp22] Phase 2 already completed; loading trained RawNLLConvGate...", flush=True)
        conv_gate = RawNLLConvGate.load_json(p2_dir / "raw_nll_conv_gate.json")
        p2_summary = _read_json(p2_dir / "cal_rlvr_history.json")
    else:
        p2_dir.mkdir(parents=True, exist_ok=True)
        _cuda_full_cleanup()
        cal_rc_by_id = {gt.case_id: gt.root_cause_service for gt in cal_answers}
        cal_model: Any = None
        cal_tok: Any = None
        cal_gen: DiagnosisGenerator | None = None
        try:
            if backend == "hf":  # pragma: no cover
                print(
                    f"[exp22-p2] Loading clean base {cortex_model_id} (ZERO LoRA) for 15-case Arm D calibration RLVR...",
                    flush=True,
                )
                cal_model, cal_tok = load_frozen_hf_sensor_model(cortex_model_id)
                cal_gen = HFBaseDiagnosisGenerator(
                    model_id=cortex_model_id,
                    model=cal_model,
                    tokenizer=cal_tok,
                    max_new_tokens=max_new_tokens,
                )
            else:
                cal_gen = MockDiagnosisGenerator(model_name=f"mock-{cortex_model_id}")

            conv_gate, p2_summary = train_arm_d_conv_gate_rlvr(
                cal_views=cal_views,
                cal_ear_by_id=cal_ear_by_id,
                cal_root_cause_by_id=cal_rc_by_id,
                generator=cal_gen,
                output_dir=p2_dir,
                block_size=block_size,
                keep_fraction=keep_fraction,
                group_size=rlvr_group_size,
                epochs=rlvr_epochs,
                ppo_epochs=rlvr_ppo_epochs,
                lr=rlvr_lr,
                temperature=rlvr_temperature,
                max_steps=max_agent_steps,
                max_tool_chars=max_tool_chars,
                seed=seed,
                force_python=(backend != "hf"),
            )
        finally:
            cal_gen = None
            cal_model = None
            cal_tok = None
            _cuda_full_cleanup()

        p2_done.write_text("ok\n", encoding="utf-8")
        if on_phase_complete is not None:
            on_phase_complete(2, p2_dir)

    # =========================================================================
    # PHASE 3: Strictly Isolated 4-Arm Blind Evaluation on 60 Blind Cases (R2)
    # =========================================================================
    # Pre-compute deterministic block selections for Arms B, C, D strictly from blind views & 0.6B cache!
    arm_b_blocks: dict[str, list[int]] = {}
    arm_b_scores: dict[str, list[float]] = {}
    arm_c_blocks: dict[str, list[int]] = {}
    arm_c_scores: dict[str, list[float]] = {}
    arm_d_blocks: dict[str, list[int]] = {}
    arm_d_scores: dict[str, list[float]] = {}

    arm_filtered_texts: dict[str, dict[str, str | None]] = {
        "arm_a_raw_telemetry": {},
        "arm_b_sre_regex": {},
        "arm_c_raw_nll_top10": {},
        "arm_d_conv_gate_top10": {},
    }
    arm_retained_tokens: dict[str, dict[str, int]] = {k: {} for k in arm_filtered_texts}

    for v in blind_views:
        cid = v.case_id
        ear = blind_ear_by_id[cid]
        k_budget = compute_keep_budget(ear.num_blocks, keep_fraction=keep_fraction)

        # Arm A: unfiltered raw stream
        arm_filtered_texts["arm_a_raw_telemetry"][cid] = None
        arm_retained_tokens["arm_a_raw_telemetry"][cid] = int(ear.num_tokens)

        # Arm B: SRE Regex capped to exact 10% budget
        b_sel, b_cnts = select_sre_regex_blocks(
            v.stream_text, ear.block_char_spans, keep_fraction=keep_fraction
        )
        arm_b_blocks[cid] = b_sel
        arm_b_scores[cid] = b_cnts
        arm_filtered_texts["arm_b_sre_regex"][cid] = render_selected_blocks(
            v.stream_text, ear.block_char_spans, b_sel, max_chars=max_tool_chars
        )
        arm_retained_tokens["arm_b_sre_regex"][cid] = len(set(b_sel)) * ear.block_size

        # Arm C: 0.6B Raw NLL Top-10% (zero formulas, zero training)
        c_scores = list(ear.block_mean_nlls)
        c_sel = select_top_k_deterministic(c_scores, k_budget)
        arm_c_blocks[cid] = c_sel
        arm_c_scores[cid] = c_scores
        arm_filtered_texts["arm_c_raw_nll_top10"][cid] = render_selected_blocks(
            v.stream_text, ear.block_char_spans, c_sel, max_chars=max_tool_chars
        )
        arm_retained_tokens["arm_c_raw_nll_top10"][cid] = len(set(c_sel)) * ear.block_size

        # Arm D: 0.6B Learned 1D Causal Conv Top-10% (zero formulas, outcome-only GRPO)
        d_scores = conv_gate.score_blocks(ear.token_nlls, force_python=(backend != "hf"))
        d_sel = select_top_k_deterministic(d_scores, k_budget)
        arm_d_blocks[cid] = d_sel
        arm_d_scores[cid] = d_scores
        arm_filtered_texts["arm_d_conv_gate_top10"][cid] = render_selected_blocks(
            v.stream_text, ear.block_char_spans, d_sel, max_chars=max_tool_chars
        )
        arm_retained_tokens["arm_d_conv_gate_top10"][cid] = len(set(d_sel)) * ear.block_size

    p3_done = p3_dir / "done.marker"
    arm_order = (
        "arm_a_raw_telemetry",
        "arm_b_sre_regex",
        "arm_c_raw_nll_top10",
        "arm_d_conv_gate_top10",
    )
    if p3_done.is_file() and not force_rerun:
        print("[exp22] Phase 3 already completed; loading locked 4-arm predictions...", flush=True)
        p3_summary = _read_json(p3_dir / "phase3_summary.json")
        preds_by_arm: dict[str, dict[str, dict[str, Any]]] = {}
        for arm in arm_order:
            preds_by_arm[arm] = {}
            for ln in (p3_dir / arm / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    preds_by_arm[arm][rec["case_id"]] = rec
    else:
        t_p3 = time.perf_counter()
        p3_dir.mkdir(parents=True, exist_ok=True)
        preds_by_arm = {}
        arm_metas: dict[str, dict[str, Any]] = {}
        for arm in arm_order:
            arm_done = p3_dir / arm / "done.marker"
            if arm_done.is_file() and not force_rerun:
                arm_metas[arm] = _read_json(p3_dir / arm / "arm_meta.json")
                preds_by_arm[arm] = {}
                for ln in (p3_dir / arm / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        rec = json.loads(ln)
                        preds_by_arm[arm][rec["case_id"]] = rec
            else:
                res = _run_isolated_blind_arm(
                    arm_name=arm,
                    blind_views=blind_views,
                    blind_ear_by_id=blind_ear_by_id,
                    filtered_text_by_case=arm_filtered_texts[arm],
                    retained_tokens_by_case=arm_retained_tokens[arm],
                    backend=backend,
                    cortex_model_id=cortex_model_id,
                    max_steps=max_agent_steps,
                    max_tool_chars=max_tool_chars,
                    max_new_tokens=max_new_tokens,
                    output_dir=p3_dir / arm,
                )
                arm_metas[arm] = res["meta"]
                preds_by_arm[arm] = res["predictions"]
                arm_done.write_text("ok\n", encoding="utf-8")

        p3_summary = {
            "phase": 3,
            "name": "phase3_blind_eval_4arms",
            "arms": arm_metas,
            "elapsed_seconds": round(max(0.0, time.perf_counter() - t_p3), 2),
        }
        _write_json(p3_dir / "phase3_summary.json", p3_summary)
        p3_done.write_text("ok\n", encoding="utf-8")
        if on_phase_complete is not None:
            on_phase_complete(3, p3_dir)

    # =========================================================================
    # PHASE 4: Read-Only Post-Hoc Scoring, Failure-Mode Autopsy & Hidden-Drift Probe
    # =========================================================================
    t_p4 = time.perf_counter()
    p4_dir.mkdir(parents=True, exist_ok=True)
    ear_params_b = infer_model_params_billions(ear_model_id)
    ear_prefill_map = {cid: int(ear.prefill_tokens) for cid, ear in blind_ear_by_id.items()}
    ear_wall_map = {cid: float(ear.ear_wall_seconds) for cid, ear in blind_ear_by_id.items()}
    ear_peak_alloc = float(p1_summary["ear_peak_cuda_memory_mb"])
    ear_peak_res = float(p1_summary["ear_peak_cuda_reserved_mb"])

    scoreboard: dict[str, dict[str, Any]] = {}
    ac1_by_arm_and_case: dict[str, dict[str, bool]] = {}
    for arm in arm_order:
        uses_ear = arm in ("arm_c_raw_nll_top10", "arm_d_conv_gate_top10")
        arm_meta = p3_summary["arms"][arm]
        # Clean single-arm deployment peak VRAM (sequential ear -> cortex on single GPU)
        c_alloc = float(arm_meta["peak_cuda_memory_mb"])
        c_res = float(arm_meta["peak_cuda_reserved_mb"])
        sc = score_blind_predictions(
            answers=blind_answers,
            predictions_by_case=preds_by_arm[arm],
            ear_prefill_tokens_by_case=ear_prefill_map if uses_ear else None,
            ear_wall_seconds_by_case=ear_wall_map if uses_ear else None,
            ear_params_b=ear_params_b if uses_ear else 0.0,
            peak_cuda_memory_mb=max(c_alloc, ear_peak_alloc) if uses_ear else c_alloc,
            peak_cuda_reserved_mb=max(c_res, ear_peak_res) if uses_ear else c_res,
        )
        sc["efficiency"]["cortex_peak_cuda_memory_mb"] = round(c_alloc, 2)
        sc["efficiency"]["ear_peak_cuda_memory_mb"] = round(ear_peak_alloc if uses_ear else 0.0, 2)
        scoreboard[arm] = sc
        ac1_by_arm_and_case[arm] = {r["case_id"]: bool(r["ac1"]) for r in sc["per_case"]}

    # Load out-of-band forensic span sidecars strictly post-hoc
    blind_spans_by_id = {
        gt.case_id: [
            StreamSpanMeta.from_dict(r)
            for r in _read_json(p0_dir / "forensics" / f"{gt.case_id}.spans.json")
        ]
        for gt in blind_answers
    }

    forensics = run_posthoc_forensics(
        answers=blind_answers,
        ear_cases_by_id=blind_ear_by_id,
        span_metas_by_id=blind_spans_by_id,
        selector_blocks_by_method={
            "arm_b_sre_regex": arm_b_blocks,
            "arm_c_raw_nll_top10": arm_c_blocks,
            "arm_d_conv_gate_top10": arm_d_blocks,
        },
        selector_scores_by_method={
            "arm_b_sre_regex": arm_b_scores,
            "arm_c_raw_nll_top10": arm_c_scores,
            "arm_d_conv_gate_top10": arm_d_scores,
        },
        ac1_by_arm_and_case=ac1_by_arm_and_case,
    )

    p4_summary = {
        "phase": 4,
        "name": "phase4_posthoc_forensics",
        "scoreboard": scoreboard,
        "forensics": forensics,
        "elapsed_seconds": round(max(0.0, time.perf_counter() - t_p4), 2),
    }
    _write_json(p4_dir / "posthoc_forensics.json", p4_summary)
    (p4_dir / "done.marker").write_text("ok\n", encoding="utf-8")
    if on_phase_complete is not None:
        on_phase_complete(4, p4_dir)

    summary = {
        "experiment": "exp22_rcaeval_bitter_lesson",
        "contracts_sha256": contracts_sha,
        "backend": backend,
        "ear_model_id": ear_model_id,
        "cortex_model_id": cortex_model_id,
        "zero_lora_cortex_r4": True,
        "zero_handcrafted_sensory_equations": True,
        "block_size": int(block_size),
        "keep_fraction": float(keep_fraction),
        "seed": int(seed),
        "phase0": split_manifest,
        "phase1": p1_summary,
        "phase2": p2_summary,
        "phase3": p3_summary,
        "phase4": p4_summary,
        "total_elapsed_seconds": round(max(0.0, time.perf_counter() - t_total), 2),
    }
    _write_json(out_root / "exp22_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Greenfield Experiment 2.2: Bitter-Lesson Baseline on Blind RCAEval RE2/RE3"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/stage2b2_exp22_rcaeval_bitter_lesson"),
    )
    parser.add_argument(
        "--dataset-cache-dir",
        type=Path,
        default=Path("runs/datasets/rcaeval_cache"),
    )
    parser.add_argument("--backend", choices=("hf", "mock"), default="hf")
    parser.add_argument("--ear-model-id", default=DEFAULT_EAR_MODEL_ID)
    parser.add_argument("--cortex-model-id", default=DEFAULT_CORTEX_MODEL_ID)
    parser.add_argument("--rlvr-epochs", type=int, default=4)
    parser.add_argument("--rlvr-group-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-rerun", action="store_true")
    args = parser.parse_args(argv)

    summary = run_exp22_rcaeval_bitter_lesson(
        output_root=args.output_root,
        dataset_cache_dir=args.dataset_cache_dir,
        backend=args.backend,
        ear_model_id=args.ear_model_id,
        cortex_model_id=args.cortex_model_id,
        rlvr_epochs=args.rlvr_epochs,
        rlvr_group_size=args.rlvr_group_size,
        seed=args.seed,
        force_rerun=args.force_rerun,
    )
    print(
        "EXP22_DONE:"
        + json.dumps(
            {
                arm: summary["phase4"]["scoreboard"][arm]["overall"]
                for arm in summary["phase4"]["scoreboard"]
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
