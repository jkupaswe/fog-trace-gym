#!/usr/bin/env python3
"""Greenfield Experiment 2.2b: Surgical `RCAEval` Follow-Up.

Fixes and falsifies the 4 exact `Exp 2.2` failure modes under strict `R1`–`R8` invariants:
  1. Isolated Per-Service `0.6B` Ear + Lazy Scoring:
       - Partition blind telemetry strictly by `service_name` (fresh context & fresh causal
         running baseline per service — zero cross-service contamination).
       - Charge `0.6B` ear tokens strictly lazily ONLY for services touched during the episode.
  2. Anti-UUID Per-Service Hidden+Spectral Physics (`Arm C2`) & Neural Gate (`Arm D2`):
       - Combine per-service causal `z_cos_svc` (EMA `alpha=0.15`, cold-start masked),
         intra-block Wiener spectral concentration `z_struct_svc` (suppresses flat UUID white noise),
         and `z_nll_svc` into zero-training `score_c2` and learned `PerServiceHiddenSpectralGate`
         (`~18.8k` params at `d=1024`, zero-init final conv layer so `Epoch 0 == Arm C2`).
  3. Unmasked `Logs+Traces-Only` (Mode 1) vs. `Full-Toolkit` (Mode 2) Head-to-Head vs. `grep`:
       - Mode 1 disables `get_metric_anomalies()` completely (`ToolError` if called; stripped from
         toolkit & prompt) and evaluates `Arm A (Raw)`, `Arm B (1973 grep)`, `Arm C2`, `Arm D2`
         with shared `get_trace_callgraph_overview()` + arm-specific `triage_service_logs()`
         (lazy `M=4` candidate services for `C2`/`D2`) + `inspect_logs_and_traces(service)`.
       - Mode 2 verifies 3-case deterministic parity for `Arm A`/`Arm B` against cached `Exp 2.2`
         (reusing if score-identical) and evaluates `Arm C2`/`Arm D2` lazily ONLY on explicitly
         queried services (zero upfront cluster scan).
  4. Non-Degenerate `Arm D2` Calibration RLVR (`Logs+Traces-Only`, `R5`-Safe):
       - Trains on the `15` disjoint calibration cases (`G=6`, `4` epochs, per-service Plackett-Luce
         `temp=0.20`, `lr=3e-3`) maximizing dense verifiable `MRR@5` (ZERO `inject_time` or span
         labels), keeping `best_epoch > 0` strictly when deterministic cal `MRR@5` improves.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import gc
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any

# Ensure repo root is importable when invoked as ./scripts/exp22b_rcaeval_surgical.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from a4_memory.backend import load_frozen_hf_sensor_model
from a4_memory.neural_gate import (
    CachedEarCase,
    CachedPerServiceEarCase,
    CachedServiceEar,
    DEFAULT_BLOCK_SIZE,
    DEFAULT_KEEP_FRACTION,
    DEFAULT_PERSVC_EMA_ALPHA,
    HFChunkedNLLHiddenScorer,
    MockChunkedNLLHiddenScorer,
    PerServiceGateAdamW,
    PerServiceHiddenSpectralGate,
    PerServicePlackettLuceRollout,
    build_cached_service_ear,
    compute_keep_budget,
    compute_mrr5_reward,
    per_service_plackett_luce_grpo_update,
    plackett_luce_sample,
    render_selected_blocks,
    select_top_k_deterministic,
    verify_per_service_gate_strict_causality,
)
from a4_memory.sensor import infer_model_params_billions
from eval_adapters.rcaeval_bridge import (
    BLIND_COUNT_PER_SUITE,
    BlindCaseView,
    CAL_COUNTS_PER_SUITE,
    CaseGroundTruth,
    DEFAULT_LAZY_TRIAGE_M,
    DEFAULT_MAX_AGENT_STEPS,
    DEFAULT_MAX_TOOL_CHARS,
    DiagnosisGenerator,
    HFBaseDiagnosisGenerator,
    MemoizedDiagnosisGenerator,
    MockDiagnosisGenerator,
    MockSurgicalDiagnosisGenerator,
    RCAEVAL_SUITES,
    StreamSpanMeta,
    assert_blind_view_clean,
    build_stratified_rcaeval_split,
    ensure_selected_cases_cached,
    load_case_from_parquet,
    load_rcaeval_cases_index,
    normalize_service_ranks,
    partition_blind_stream_by_service,
    partition_spans_by_service,
    run_blind_diagnosis_case,
    run_per_service_posthoc_forensics,
    run_surgical_diagnosis_case,
    score_blind_predictions,
    select_lazy_triage_candidates,
    select_sre_regex_blocks,
    to_service,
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


def _make_cached_service_scorer(
    *,
    persvc_ear: CachedPerServiceEarCase,
    gate: PerServiceHiddenSpectralGate | None,
    keep_fraction: float,
    stochastic: bool = False,
    temperature: float = 0.20,
    rng: random.Random | None = None,
    force_python: bool = False,
) -> Callable[[str], tuple[CachedServiceEar, list[float], list[int], list[float]]]:
    """Create a lazy per-service scorer callback over cached `0.6B` per-service features."""

    def _score(svc_name: str) -> tuple[CachedServiceEar, list[float], list[int], list[float]]:
        se = persvc_ear.services[svc_name]
        if gate is None:
            scores = list(se.score_c2)
        else:
            scores = gate.score_service(se, force_python=force_python)
        k_s = compute_keep_budget(se.num_blocks, keep_fraction=keep_fraction)
        if stochastic:
            sel, step_lps, _tot = plackett_luce_sample(
                scores, k_s, temperature=temperature, rng=rng
            )
            return se, scores, sel, step_lps
        sel = select_top_k_deterministic(scores, k_s)
        return se, scores, sel, []

    return _score


# ---------------------------------------------------------------------------
# Phase 2: Arm D2 Outcome-Only Per-Service RLVR in Logs+Traces-Only Mode (R5)
# ---------------------------------------------------------------------------


def train_arm_d2_persvc_gate_rlvr(
    *,
    cal_views: Sequence[BlindCaseView],
    cal_persvc_streams_by_id: Mapping[str, Mapping[str, str]],
    cal_persvc_ears_by_id: Mapping[str, CachedPerServiceEarCase],
    cal_lazy_candidates_by_id: Mapping[str, Sequence[str]],
    cal_root_cause_by_id: Mapping[str, str],
    generator: DiagnosisGenerator,
    output_dir: Path | str,
    keep_fraction: float = DEFAULT_KEEP_FRACTION,
    group_size: int = 6,
    epochs: int = 4,
    ppo_epochs: int = 4,
    lr: float = 3e-3,
    weight_decay: float = 1e-4,
    temperature: float = 0.20,
    clip_eps: float = 0.2,
    beta_ent: float = 0.005,
    max_steps: int = DEFAULT_MAX_AGENT_STEPS,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
    seed: int = 42,
    force_python: bool = False,
) -> tuple[PerServiceHiddenSpectralGate, dict[str, Any]]:
    """Train `PerServiceHiddenSpectralGate` in `Logs+Traces-Only` mode strictly via `MRR@5` (`R5`).

    Structural `R5` enforcement: receives ONLY `cal_root_cause_by_id` (for verifiable end-to-end
    `MRR@5` diagnosis outcome reward) — ZERO `inject_time`, ZERO `fault_type`, ZERO span labels!
    """
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(int(seed))

    # Infer hidden_dim cleanly from cached per-service features
    hidden_dim = 0
    first_check_se: CachedServiceEar | None = None
    for v in cal_views:
        pe = cal_persvc_ears_by_id[v.case_id]
        if pe.hidden_dim > 0 and hidden_dim == 0:
            hidden_dim = int(pe.hidden_dim)
        for se in pe.services.values():
            if se.num_blocks >= 4 and first_check_se is None:
                first_check_se = se
                break
        if hidden_dim > 0 and first_check_se is not None:
            break
    if hidden_dim <= 0:
        hidden_dim = 1024

    gate = PerServiceHiddenSpectralGate.create_random(hidden_dim=hidden_dim, seed=seed)

    # Live strict block causality & Epoch-0 == Arm C2 identity check (R6)
    causality_report: dict[str, Any] = {"checked": False, "passed": True}
    epoch0_c2_max_diff = 0.0
    if first_check_se is not None:
        causality_report = verify_per_service_gate_strict_causality(
            gate, first_check_se, force_python=force_python
        )
        if not causality_report["passed"]:
            raise RuntimeError(f"PerServiceHiddenSpectralGate failed strict causality check: {causality_report}")
        d2_init = gate.score_service(first_check_se, force_python=force_python)
        epoch0_c2_max_diff = max(
            abs(a - b) for a, b in zip(d2_init, first_check_se.score_c2)
        )
        if epoch0_c2_max_diff > 1e-6:
            raise RuntimeError(
                f"Epoch 0 Arm D2 must start identical to Arm C2 (max_diff={epoch0_c2_max_diff:.2e})"
            )
    print(
        f"[exp22b-p2] PerServiceHiddenSpectralGate causality PASSED | hidden_dim={hidden_dim} "
        f"params={gate.num_parameters} epoch0_c2_diff={epoch0_c2_max_diff:.2e} "
        f"max_blk_diff={causality_report.get('max_prefix_block_diff', 0.0):.2e}",
        flush=True,
    )

    memo_gen = MemoizedDiagnosisGenerator(generator)

    def _run_cal_episode(
        view: BlindCaseView,
        cur_gate: PerServiceHiddenSpectralGate,
        *,
        stochastic: bool,
    ) -> tuple[float, bool, bool, bool, dict[str, Any]]:
        pe = cal_persvc_ears_by_id[view.case_id]
        scorer_fn = _make_cached_service_scorer(
            persvc_ear=pe,
            gate=cur_gate,
            keep_fraction=keep_fraction,
            stochastic=stochastic,
            temperature=temperature,
            rng=rng,
            force_python=force_python,
        )
        pred = run_surgical_diagnosis_case(
            blind_view=view,
            arm_name="arm_d2_cal_rollout",
            arm_kind="lazy_0p6b",
            mode="logs_traces_only",
            per_service_streams=cal_persvc_streams_by_id[view.case_id],
            generator=memo_gen,
            score_service_fn=scorer_fn,
            lazy_triage_candidates=cal_lazy_candidates_by_id[view.case_id],
            keep_fraction=keep_fraction,
            max_steps=max_steps,
            max_tool_chars=max_tool_chars,
        )
        ranks = normalize_service_ranks(pred["ranks"])
        rc = to_service(cal_root_cause_by_id[view.case_id])
        mrr5 = compute_mrr5_reward(ranks, rc)
        rank = (ranks.index(rc) + 1) if rc in ranks else None
        return (
            float(mrr5),
            bool(rank == 1),
            bool(rank is not None and rank <= 3),
            bool(rank is not None and rank <= 5),
            pred,
        )

    def _eval_deterministic(cur_gate: PerServiceHiddenSpectralGate) -> dict[str, float]:
        mrrs: list[float] = []
        ac1s = 0
        ac3s = 0
        ac5s = 0
        for v in cal_views:
            mrr5, is1, is3, is5, _ = _run_cal_episode(v, cur_gate, stochastic=False)
            mrrs.append(mrr5)
            ac1s += int(is1)
            ac3s += int(is3)
            ac5s += int(is5)
        n = float(max(1, len(cal_views)))
        return {
            "det_mrr5": round(sum(mrrs) / n, 4),
            "det_ac1": round(ac1s / n, 4),
            "det_ac3": round(ac3s / n, 4),
            "det_ac5": round(ac5s / n, 4),
        }

    # Measure Epoch-0 initial first-step entropy across calibration triage services
    init_ents: list[float] = []
    temp_f = max(1e-4, float(temperature))
    for v in cal_views:
        pe = cal_persvc_ears_by_id[v.case_id]
        for svc in cal_lazy_candidates_by_id[v.case_id]:
            se = pe.services.get(svc)
            if se is None or se.num_blocks == 0:
                continue
            z = gate.score_service(se, force_python=force_python)
            scaled = [val / temp_f for val in z]
            mx = max(scaled)
            lse = mx + math.log(sum(math.exp(u - mx) for u in scaled))
            probs = [math.exp(u - lse) for u in scaled]
            init_ents.append(-sum(p * (u - lse) for p, u in zip(probs, scaled) if p > 0.0))
    init_ent0 = round(sum(init_ents) / float(max(1, len(init_ents))), 4)

    init_det = _eval_deterministic(gate)
    init_det["mean_first_step_entropy"] = init_ent0
    print(
        f"[exp22b-p2] Epoch 00 (init=Arm C2) | det_MRR@5={init_det['det_mrr5']:.4f} "
        f"AC@1={init_det['det_ac1']*100:.1f}% AC@3={init_det['det_ac3']*100:.1f}% "
        f"AC@5={init_det['det_ac5']*100:.1f}% | ent0={init_ent0:.3f} | memo={memo_gen.hit_rate*100:.0f}%",
        flush=True,
    )

    best_gate = gate.clone()
    best_mrr = float(init_det["det_mrr5"])
    best_det = dict(init_det)
    best_epoch = 0
    py_opt = PerServiceGateAdamW(gate, lr=lr, weight_decay=weight_decay, max_grad_norm=1.0)
    history: list[dict[str, Any]] = []
    total_rollouts = 0

    for ep in range(1, int(epochs) + 1):
        t_ep = time.perf_counter()
        progress = (ep - 1) / float(max(1, int(epochs) - 1)) if epochs > 1 else 0.0
        cur_lr = float(lr) * (0.4 + 0.6 * 0.5 * (1.0 + math.cos(math.pi * progress)))

        groups: list[list[PerServicePlackettLuceRollout]] = []
        ep_ro_mrrs: list[float] = []
        ep_ro_ac1 = 0

        for v in cal_views:
            grp: list[PerServicePlackettLuceRollout] = []
            for _ in range(int(group_size)):
                mrr5, is1, is3, is5, pred = _run_cal_episode(v, gate, stochastic=True)
                trajs_dict = pred.get("plackett_luce_trajectories") or {}
                svc_trajs = tuple(
                    (
                        str(svc),
                        tuple(int(b) for b in payload["blocks"]),
                        tuple(float(lp) for lp in payload["old_step_log_probs"]),
                    )
                    for svc, payload in sorted(trajs_dict.items())
                    if payload.get("blocks") and payload.get("old_step_log_probs")
                )
                grp.append(
                    PerServicePlackettLuceRollout(
                        case_id=v.case_id,
                        service_trajectories=svc_trajs,
                        reward=float(mrr5),
                        ac1=bool(is1),
                        ac3=bool(is3),
                        ac5=bool(is5),
                    )
                )
                ep_ro_mrrs.append(float(mrr5))
                ep_ro_ac1 += int(is1)
                total_rollouts += 1
            groups.append(grp)

        upd = per_service_plackett_luce_grpo_update(
            gate,
            cal_persvc_ears_by_id,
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
        # Strictly require deterministic cal MRR@5 improvement to advance past Epoch 0!
        is_best = float(det_stats["det_mrr5"]) > (best_mrr + 1e-9)
        if is_best:
            best_mrr = float(det_stats["det_mrr5"])
            best_det = dict(det_stats)
            best_epoch = ep
            best_gate = gate.clone()

        ep_dt = max(0.0, time.perf_counter() - t_ep)
        mean_ro_mrr = sum(ep_ro_mrrs) / float(max(1, len(ep_ro_mrrs)))
        mean_ro_ac1 = ep_ro_ac1 / float(max(1, len(ep_ro_mrrs)))
        rec = {
            "epoch": int(ep),
            "lr": round(cur_lr, 6),
            "rollout_mrr5": round(mean_ro_mrr, 4),
            "rollout_ac1": round(mean_ro_ac1, 4),
            "det_mrr5": det_stats["det_mrr5"],
            "det_ac1": det_stats["det_ac1"],
            "det_ac3": det_stats["det_ac3"],
            "det_ac5": det_stats["det_ac5"],
            "active_groups": int(upd["active_groups"]),
            "total_groups": len(cal_views),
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
            f"[Arm D2 RLVR Ep {ep:02d}/{epochs}] lr={cur_lr:.4f} | "
            f"det_MRR@5={rec['det_mrr5']:.4f} AC@1={rec['det_ac1']*100:.1f}% "
            f"AC@3={rec['det_ac3']*100:.1f}% AC@5={rec['det_ac5']*100:.1f}% | "
            f"ro_MRR@5={mean_ro_mrr:.4f} active_grps={rec['active_groups']}/{len(cal_views)} "
            f"ent0={rec['mean_first_step_entropy']:.3f} gn={rec['mean_grad_norm']:.3f} "
            f"memo={memo_gen.hit_rate*100:.0f}% | {tag} ({ep_dt:.1f}s)",
            flush=True,
        )

    gate_path = best_gate.save_json(out_dir / "persvc_hidden_spectral_gate.json")
    metrics = {
        "stage": "exp22b_arm_d2_cal_rlvr",
        "training_mode": "logs_traces_only",
        "reward_signal": "MRR@5",
        "label_free_span_r5": True,
        "num_cal_cases": len(cal_views),
        "hidden_dim": int(hidden_dim),
        "num_parameters": best_gate.num_parameters,
        "epoch0_c2_max_diff": float(epoch0_c2_max_diff),
        "causality_check": causality_report,
        "hyperparams": {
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
        "best_det_mrr5": float(best_mrr),
        "best_det_ac1": float(best_det["det_ac1"]),
        "best_det_ac3": float(best_det["det_ac3"]),
        "best_det_ac5": float(best_det["det_ac5"]),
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
# Strictly Isolated Single-Arm Blind Evaluation Helper (Clean Single-Arm VRAM)
# ---------------------------------------------------------------------------


def _run_isolated_surgical_arm(
    *,
    arm_name: str,
    arm_kind: str,
    mode: str,
    blind_views: Sequence[BlindCaseView],
    persvc_streams_by_id: Mapping[str, Mapping[str, str]],
    persvc_ears_by_id: Mapping[str, CachedPerServiceEarCase],
    lazy_candidates_by_id: Mapping[str, Sequence[str]],
    gate: PerServiceHiddenSpectralGate | None,
    backend: str,
    cortex_model_id: str,
    keep_fraction: float,
    max_steps: int,
    max_tool_chars: int,
    max_new_tokens: int,
    output_dir: Path,
) -> dict[str, Any]:
    """Run one arm cleanly on all `60` blind cases in isolated scope for zero VRAM carryover."""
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
                f"[exp22b:{mode}:{arm_name}] Loading clean base {cortex_model_id} "
                f"(ZERO LoRA, pre_alloc={rem_before:.1f} MB)...",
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
            gen = MockSurgicalDiagnosisGenerator(model_name=f"mock-{cortex_model_id}")

        for idx, view in enumerate(blind_views, start=1):
            cid = view.case_id
            pe = persvc_ears_by_id[cid]
            block_spans_map = {svc: se.block_char_spans for svc, se in pe.services.items()}
            scorer_fn = (
                _make_cached_service_scorer(
                    persvc_ear=pe,
                    gate=gate,
                    keep_fraction=keep_fraction,
                    stochastic=False,
                    force_python=(backend != "hf"),
                )
                if arm_kind == "lazy_0p6b"
                else None
            )
            pred = run_surgical_diagnosis_case(
                blind_view=view,
                arm_name=arm_name,
                arm_kind=arm_kind,
                mode=mode,
                per_service_streams=persvc_streams_by_id[cid],
                generator=gen,
                per_service_block_spans=block_spans_map,
                score_service_fn=scorer_fn,
                lazy_triage_candidates=lazy_candidates_by_id[cid],
                keep_fraction=keep_fraction,
                max_steps=max_steps,
                max_tool_chars=max_tool_chars,
            )
            # Strip training-only rollout log-probs from blind prediction JSONL
            pred.pop("plackett_luce_trajectories", None)
            preds[cid] = pred
            if idx % 15 == 0 or idx == len(blind_views):
                print(
                    f"[exp22b:{mode}:{arm_name} #{idx:02d}/{len(blind_views)}] "
                    f"case={cid} ({view.dataset}) top1={pred['ranks'][:1]} "
                    f"lazy_svcs={pred['num_lazy_services_scanned']} "
                    f"ear_tok={pred['lazy_ear_prefill_tokens']} c_tok={pred['cortex_total_tokens']} "
                    f"c_wall={pred['cortex_wall_seconds']:.2f}s",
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
                f"[exp22b:{mode}:{arm_name}] Unloaded {cortex_model_id} | "
                f"peak_alloc={peak_alloc_mb:.1f}MB peak_res={peak_res_mb:.1f}MB post_cleanup={rem_after:.1f}MB",
                flush=True,
            )

    preds_path = out_dir / "predictions.jsonl"
    with preds_path.open("w", encoding="utf-8") as fp:
        for view in blind_views:
            fp.write(json.dumps(preds[view.case_id], sort_keys=True, separators=(",", ":")) + "\n")

    arm_meta = {
        "arm_name": arm_name,
        "arm_kind": arm_kind,
        "mode": mode,
        "num_cases": len(blind_views),
        "peak_cuda_memory_mb": float(peak_alloc_mb),
        "peak_cuda_reserved_mb": float(peak_res_mb),
        "elapsed_seconds": round(max(0.0, time.perf_counter() - t_arm), 2),
        "predictions_jsonl": str(preds_path),
    }
    _write_json(out_dir / "arm_meta.json", arm_meta)
    return {"meta": arm_meta, "predictions": preds}


# ---------------------------------------------------------------------------
# Phase 4 Helper: 3-Case Full-Toolkit Parity Audit Against Cached Exp 2.2
# ---------------------------------------------------------------------------


def _run_exp22_full_toolkit_parity_check(
    *,
    exp22_baseline_dir: Path | None,
    blind_views: Sequence[BlindCaseView],
    blind_answers_by_id: Mapping[str, CaseGroundTruth],
    backend: str,
    cortex_model_id: str,
    keep_fraction: float,
    max_steps: int,
    max_tool_chars: int,
    max_new_tokens: int,
    parity_case_count: int = 3,
) -> dict[str, Any]:
    """Verify deterministic parity on `3` blind cases against cached `Exp 2.2` Arm A & Arm B."""
    if exp22_baseline_dir is None:
        return {"available": False, "reusable_arms": [], "reason": "no_exp22_baseline_dir"}

    p3_base = Path(exp22_baseline_dir) / "phase3_blind_eval_4arms"
    p1_base = Path(exp22_baseline_dir) / "phase1_ear_cache"
    req_files = [
        p3_base / "arm_a_raw_telemetry" / "predictions.jsonl",
        p3_base / "arm_a_raw_telemetry" / "arm_meta.json",
        p3_base / "arm_b_sre_regex" / "predictions.jsonl",
        p3_base / "arm_b_sre_regex" / "arm_meta.json",
    ]
    if not all(p.is_file() for p in req_files):
        return {"available": False, "reusable_arms": [], "reason": "missing_exp22_predictions"}

    # Pick 3 stratified blind cases spanning RE2-OB, RE2-SS, RE3-TT (or first N if small)
    chosen_views: list[BlindCaseView] = []
    for target_ds in ("RE2-OB", "RE2-SS", "RE3-TT"):
        match = next((v for v in blind_views if v.dataset == target_ds), None)
        if match is not None and match not in chosen_views:
            chosen_views.append(match)
    for v in blind_views:
        if len(chosen_views) >= int(parity_case_count):
            break
        if v not in chosen_views:
            chosen_views.append(v)

    cached_preds: dict[str, dict[str, dict[str, Any]]] = {}
    cached_metas: dict[str, dict[str, Any]] = {}
    for arm in ("arm_a_raw_telemetry", "arm_b_sre_regex"):
        cached_metas[arm] = _read_json(p3_base / arm / "arm_meta.json")
        cached_preds[arm] = {}
        for ln in (p3_base / arm / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
            if ln.strip():
                rec = json.loads(ln)
                cached_preds[arm][rec["case_id"]] = rec
        if not all(v.case_id in cached_preds[arm] for v in blind_views):
            return {"available": False, "reusable_arms": [], "reason": f"incomplete_exp22_{arm}"}

    _cuda_full_cleanup()
    cortex_model: Any = None
    cortex_tok: Any = None
    gen: DiagnosisGenerator | None = None
    arm_reports: dict[str, Any] = {}
    reusable: list[str] = []

    try:
        if backend == "hf":  # pragma: no cover
            cortex_model, cortex_tok = load_frozen_hf_sensor_model(cortex_model_id)
            gen = HFBaseDiagnosisGenerator(
                model_id=cortex_model_id,
                model=cortex_model,
                tokenizer=cortex_tok,
                max_new_tokens=max_new_tokens,
            )
        else:
            gen = MockDiagnosisGenerator(model_name=f"mock-{cortex_model_id}")

        for arm in ("arm_a_raw_telemetry", "arm_b_sre_regex"):
            case_checks: list[dict[str, Any]] = []
            exact_ranks_matches = 0
            score_matches = 0
            for v in chosen_views:
                cid = v.case_id
                gt = blind_answers_by_id[cid]
                ear_meta_p = p1_base / f"{cid}.ear.json"
                if ear_meta_p.is_file():
                    ear_c = CachedEarCase.load(p1_base, cid)
                    tot_tok = ear_c.num_tokens
                    b_spans = ear_c.block_char_spans
                    b_size = ear_c.block_size
                else:
                    tot_tok = max(1, len(v.stream_text) // 4)
                    b_spans = [(s, min(len(v.stream_text), s + 256)) for s in range(0, len(v.stream_text), 256)]
                    b_size = DEFAULT_BLOCK_SIZE

                if arm == "arm_a_raw_telemetry":
                    filt_txt: str | None = None
                    ret_tok = tot_tok
                else:
                    b_sel, _ = select_sre_regex_blocks(
                        v.stream_text, b_spans, keep_fraction=keep_fraction
                    )
                    filt_txt = render_selected_blocks(
                        v.stream_text, b_spans, b_sel, max_chars=max_tool_chars
                    )
                    ret_tok = len(set(b_sel)) * b_size

                fresh = run_blind_diagnosis_case(
                    blind_view=v,
                    arm_name=arm,
                    filtered_stream_text=filt_txt,
                    total_stream_tokens=tot_tok,
                    retained_stream_tokens=ret_tok,
                    generator=gen,
                    max_steps=max_steps,
                    max_tool_chars=max_tool_chars,
                )
                old = cached_preds[arm][cid]
                fresh_ranks = normalize_service_ranks(fresh["ranks"])[:5]
                old_ranks = normalize_service_ranks(old["ranks"])[:5]
                rc = to_service(gt.root_cause_service)
                f_rank = (fresh_ranks.index(rc) + 1) if rc in fresh_ranks else None
                o_rank = (old_ranks.index(rc) + 1) if rc in old_ranks else None
                exact_ok = fresh_ranks == old_ranks
                score_ok = f_rank == o_rank
                exact_ranks_matches += int(exact_ok)
                score_matches += int(score_ok)
                case_checks.append(
                    {
                        "case_id": cid,
                        "dataset": v.dataset,
                        "cached_ranks": old_ranks,
                        "fresh_ranks": fresh_ranks,
                        "cached_service_rank": o_rank,
                        "fresh_service_rank": f_rank,
                        "exact_ranks_match": bool(exact_ok),
                        "score_identical": bool(score_ok),
                    }
                )

            all_score_ok = score_matches == len(chosen_views)
            if all_score_ok:
                reusable.append(arm)
            arm_reports[arm] = {
                "num_checked": len(chosen_views),
                "exact_ranks_matches": int(exact_ranks_matches),
                "score_matches": int(score_matches),
                "reused_exp22_cache": bool(all_score_ok),
                "cases": case_checks,
            }
            print(
                f"[exp22b-p4-parity:{arm}] exact_ranks={exact_ranks_matches}/{len(chosen_views)} "
                f"score_match={score_matches}/{len(chosen_views)} -> reused={all_score_ok}",
                flush=True,
            )
    finally:
        gen = None
        cortex_model = None
        cortex_tok = None
        _cuda_full_cleanup()

    return {
        "available": True,
        "checked_case_ids": [v.case_id for v in chosen_views],
        "reusable_arms": reusable,
        "arms": arm_reports,
        "cached_metas": cached_metas,
        "cached_predictions": cached_preds,
    }


# ---------------------------------------------------------------------------
# Phase 5 Helper: Live Uncached Lazy 0.6B Stopwatch Verification (12 Cases)
# ---------------------------------------------------------------------------


def _run_live_uncached_lazy_stopwatch(
    *,
    blind_views: Sequence[BlindCaseView],
    persvc_streams_by_id: Mapping[str, Mapping[str, str]],
    persvc_ears_by_id: Mapping[str, CachedPerServiceEarCase],
    lazy_candidates_by_id: Mapping[str, Sequence[str]],
    backend: str,
    ear_model_id: str,
    cortex_model_id: str,
    block_size: int,
    keep_fraction: float,
    max_steps: int,
    max_tool_chars: int,
    max_new_tokens: int,
    cases_per_suite: int = 2,
) -> dict[str, Any]:
    """Measure TRUE uncached lazy on-demand `0.6B` + `4B` latency on `12` stratified blind cases."""
    t0 = time.perf_counter()
    selected_views: list[BlindCaseView] = []
    for ds in RCAEVAL_SUITES:
        ds_views = [v for v in blind_views if v.dataset == ds]
        selected_views.extend(ds_views[: int(cases_per_suite)])
    if not selected_views:
        selected_views = list(blind_views[:12])

    _cuda_full_cleanup()
    _cuda_reset_peak()

    ear_model: Any = None
    ear_tok: Any = None
    cortex_model: Any = None
    cortex_tok: Any = None
    ear_scorer: Any = None
    cortex_gen: DiagnosisGenerator | None = None
    peak_alloc_mb = 0.0
    peak_res_mb = 0.0
    mode_results: dict[str, dict[str, Any]] = {}
    max_score_c2_parity_diff = 0.0
    parity_services_checked = 0

    try:
        if backend == "hf":  # pragma: no cover
            print(
                f"[exp22b-p5] Loading live co-resident {ear_model_id} + {cortex_model_id} for "
                f"{len(selected_views)}-case uncached lazy stopwatch...",
                flush=True,
            )
            ear_model, ear_tok = load_frozen_hf_sensor_model(ear_model_id)
            ear_scorer = HFChunkedNLLHiddenScorer(
                model_id=ear_model_id,
                model=ear_model,
                tokenizer=ear_tok,
                block_size=block_size,
            )
            cortex_model, cortex_tok = load_frozen_hf_sensor_model(cortex_model_id)
            cortex_gen = HFBaseDiagnosisGenerator(
                model_id=cortex_model_id,
                model=cortex_model,
                tokenizer=cortex_tok,
                max_new_tokens=max_new_tokens,
            )
        else:
            first_pe = persvc_ears_by_id[selected_views[0].case_id]
            ear_scorer = MockChunkedNLLHiddenScorer(
                model_id=f"mock-{ear_model_id}",
                block_size=block_size,
                hidden_dim=max(4, int(first_pe.hidden_dim or 16)),
            )
            cortex_gen = MockSurgicalDiagnosisGenerator(model_name=f"mock-{cortex_model_id}")

        for mode_name in ("logs_traces_only", "full_toolkit"):
            case_timings: list[dict[str, Any]] = []
            for v in selected_views:
                cid = v.case_id
                svc_streams = persvc_streams_by_id[cid]
                cached_pe = persvc_ears_by_id[cid]

                def _live_uncached_score_fn(
                    svc_name: str,
                    _cid: str = cid,
                    _svc_streams: Mapping[str, str] = svc_streams,
                    _cached_pe: CachedPerServiceEarCase = cached_pe,
                ) -> tuple[CachedServiceEar, list[float], list[int], list[float]]:
                    nonlocal max_score_c2_parity_diff, parity_services_checked
                    raw_ear = ear_scorer.score_stream(f"{_cid}__{svc_name}", _svc_streams[svc_name])
                    se = build_cached_service_ear(
                        svc_name, raw_ear, ema_alpha=DEFAULT_PERSVC_EMA_ALPHA
                    )
                    if svc_name in _cached_pe.services:
                        ref_c2 = _cached_pe.services[svc_name].score_c2
                        if len(ref_c2) == len(se.score_c2) and ref_c2:
                            diff = max(abs(a - b) for a, b in zip(se.score_c2, ref_c2))
                            max_score_c2_parity_diff = max(max_score_c2_parity_diff, float(diff))
                            parity_services_checked += 1
                    k_s = compute_keep_budget(se.num_blocks, keep_fraction=keep_fraction)
                    sel = select_top_k_deterministic(se.score_c2, k_s)
                    return se, list(se.score_c2), sel, []

                t_case = time.perf_counter()
                pred = run_surgical_diagnosis_case(
                    blind_view=v,
                    arm_name="arm_c2_live_uncached",
                    arm_kind="lazy_0p6b",
                    mode=mode_name,
                    per_service_streams=svc_streams,
                    generator=cortex_gen,
                    score_service_fn=_live_uncached_score_fn,
                    lazy_triage_candidates=lazy_candidates_by_id[cid],
                    keep_fraction=keep_fraction,
                    max_steps=max_steps,
                    max_tool_chars=max_tool_chars,
                )
                case_wall = max(0.0, time.perf_counter() - t_case)
                c_alloc, c_res = _cuda_peak_mb()
                peak_alloc_mb = max(peak_alloc_mb, c_alloc)
                peak_res_mb = max(peak_res_mb, c_res)
                case_timings.append(
                    {
                        "case_id": cid,
                        "dataset": v.dataset,
                        "num_lazy_services_scanned": int(pred["num_lazy_services_scanned"]),
                        "lazy_ear_prefill_tokens": int(pred["lazy_ear_prefill_tokens"]),
                        "live_ear_wall_seconds": round(float(pred["lazy_ear_wall_seconds"]), 4),
                        "live_cortex_wall_seconds": round(float(pred["cortex_wall_seconds"]), 4),
                        "live_total_wall_seconds": round(float(case_wall), 4),
                    }
                )

            n_c = float(max(1, len(case_timings)))
            mode_results[mode_name] = {
                "num_cases": len(case_timings),
                "mean_lazy_services_scanned": round(
                    sum(r["num_lazy_services_scanned"] for r in case_timings) / n_c, 2
                ),
                "mean_lazy_ear_prefill_tokens": round(
                    sum(r["lazy_ear_prefill_tokens"] for r in case_timings) / n_c, 1
                ),
                "mean_live_ear_wall_s_per_case": round(
                    sum(r["live_ear_wall_seconds"] for r in case_timings) / n_c, 4
                ),
                "mean_live_cortex_wall_s_per_case": round(
                    sum(r["live_cortex_wall_seconds"] for r in case_timings) / n_c, 4
                ),
                "mean_live_total_wall_s_per_case": round(
                    sum(r["live_total_wall_seconds"] for r in case_timings) / n_c, 4
                ),
                "per_case": case_timings,
            }
            print(
                f"[exp22b-p5:{mode_name}] n={len(case_timings)} "
                f"lazy_svcs={mode_results[mode_name]['mean_lazy_services_scanned']:.2f} "
                f"live_ear={mode_results[mode_name]['mean_live_ear_wall_s_per_case']:.3f}s "
                f"live_cortex={mode_results[mode_name]['mean_live_cortex_wall_s_per_case']:.3f}s "
                f"live_total={mode_results[mode_name]['mean_live_total_wall_s_per_case']:.3f}s/case",
                flush=True,
            )

        end_alloc, end_res = _cuda_peak_mb()
        peak_alloc_mb = max(peak_alloc_mb, end_alloc)
        peak_res_mb = max(peak_res_mb, end_res)
    finally:
        ear_scorer = None
        cortex_gen = None
        ear_model = None
        ear_tok = None
        cortex_model = None
        cortex_tok = None
        _cuda_full_cleanup()

    return {
        "phase": 5,
        "name": "phase5_live_uncached_lazy_stopwatch",
        "num_cases": len(selected_views),
        "case_ids": [v.case_id for v in selected_views],
        "parity_services_checked": int(parity_services_checked),
        "max_score_c2_cache_parity_diff": round(float(max_score_c2_parity_diff), 6),
        "coresident_peak_cuda_memory_mb": float(peak_alloc_mb),
        "coresident_peak_cuda_reserved_mb": float(peak_res_mb),
        "modes": mode_results,
        "elapsed_seconds": round(max(0.0, time.perf_counter() - t0), 2),
    }


# ---------------------------------------------------------------------------
# Full 6-Phase Orchestrator
# ---------------------------------------------------------------------------


def run_exp22b_rcaeval_surgical(
    *,
    output_root: Path | str,
    dataset_cache_dir: Path | str,
    exp22_baseline_dir: Path | str | None = None,
    backend: str = "hf",
    ear_model_id: str = DEFAULT_EAR_MODEL_ID,
    cortex_model_id: str = DEFAULT_CORTEX_MODEL_ID,
    block_size: int = DEFAULT_BLOCK_SIZE,
    keep_fraction: float = DEFAULT_KEEP_FRACTION,
    ema_alpha: float = DEFAULT_PERSVC_EMA_ALPHA,
    lazy_triage_m: int = DEFAULT_LAZY_TRIAGE_M,
    cal_counts_per_suite: Mapping[str, int] = CAL_COUNTS_PER_SUITE,
    blind_count_per_suite: int = BLIND_COUNT_PER_SUITE,
    rlvr_group_size: int = 6,
    rlvr_epochs: int = 4,
    rlvr_ppo_epochs: int = 4,
    rlvr_lr: float = 3e-3,
    rlvr_temperature: float = 0.20,
    max_agent_steps: int = DEFAULT_MAX_AGENT_STEPS,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
    max_new_tokens: int = 220,
    stopwatch_cases_per_suite: int = 2,
    seed: int = 42,
    force_rerun: bool = False,
    on_phase_complete: Callable[[int, Path], None] | None = None,
    # Optional offline fixtures strictly for local CPU unit tests (R6)
    preloaded_cal_bundle: Sequence[tuple[BlindCaseView, CaseGroundTruth, list[StreamSpanMeta]]] | None = None,
    preloaded_blind_bundle: Sequence[tuple[BlindCaseView, CaseGroundTruth, list[StreamSpanMeta]]] | None = None,
) -> dict[str, Any]:
    """Execute Greenfield Experiment 2.2b across all 6 checkpointed phases."""
    t_total = time.perf_counter()
    out_root = Path(output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    contracts_sha = _read_contracts_sha256()
    exp22_dir = Path(exp22_baseline_dir) if exp22_baseline_dir is not None else None

    p0_dir = out_root / "phase0_split_and_export"
    p1_dir = out_root / "phase1_persvc_ear_cache"
    p2_dir = out_root / "phase2_arm_d2_cal_rlvr"
    p3_dir = out_root / "phase3_logs_traces_only_4arms"
    p4_dir = out_root / "phase4_full_toolkit_comparison"
    p5_dir = out_root / "phase5_live_uncached_lazy_stopwatch"
    p6_dir = out_root / "phase6_posthoc_forensics"

    # =========================================================================
    # PHASE 0: Reuse Locked Exp 2.2 15/60 Split & Strict Blind Views (R2)
    # =========================================================================
    p0_done = p0_dir / "done.marker"
    if p0_done.is_file() and not force_rerun:
        print("[exp22b] Phase 0 already completed; loading exported blind views...", flush=True)
    else:
        t_p0 = time.perf_counter()
        p0_dir.mkdir(parents=True, exist_ok=True)
        (p0_dir / "blind_views").mkdir(parents=True, exist_ok=True)
        (p0_dir / "cal_views").mkdir(parents=True, exist_ok=True)
        (p0_dir / "forensics").mkdir(parents=True, exist_ok=True)

        reused_p0 = False
        if (
            preloaded_cal_bundle is None
            and preloaded_blind_bundle is None
            and exp22_dir is not None
            and (exp22_dir / "phase0_split_and_export" / "done.marker").is_file()
        ):
            src_p0 = exp22_dir / "phase0_split_and_export"
            src_man = _read_json(src_p0 / "split_manifest.json")
            for sub in ("cal_views", "blind_views", "forensics"):
                for fpath in (src_p0 / sub).glob("*.json"):
                    shutil.copy2(fpath, p0_dir / sub / fpath.name)
            shutil.copy2(src_p0 / "cal_answers.jsonl", p0_dir / "cal_answers.jsonl")
            shutil.copy2(src_p0 / "blind_answers.jsonl", p0_dir / "blind_answers.jsonl")
            split_manifest = dict(src_man)
            split_manifest["reused_from_exp22"] = True
            split_manifest["elapsed_seconds"] = round(max(0.0, time.perf_counter() - t_p0), 2)
            _write_json(p0_dir / "split_manifest.json", split_manifest)
            reused_p0 = True
            print(
                f"[exp22b-p0] Reused exact locked Exp 2.2 split ({src_man['num_cal']} cal / "
                f"{src_man['num_blind']} blind) from {src_p0}",
                flush=True,
            )

        if not reused_p0:
            if preloaded_cal_bundle is not None and preloaded_blind_bundle is not None:
                cal_bundles = list(preloaded_cal_bundle)
                blind_bundles = list(preloaded_blind_bundle)
            else:
                index_records = load_rcaeval_cases_index(dataset_cache_dir)
                cal_items, blind_items = build_stratified_rcaeval_split(
                    index_records,
                    cal_counts_per_suite=cal_counts_per_suite,
                    blind_count_per_suite=blind_count_per_suite,
                    seed=seed,
                )
                all_raw = [r.raw_case_name for _, r in cal_items] + [
                    r.raw_case_name for _, r in blind_items
                ]
                ensure_selected_cases_cached(dataset_cache_dir, all_raw)
                cal_bundles = [
                    load_case_from_parquet(
                        Path(dataset_cache_dir) / rec.raw_case_name, case_id=cid, record=rec
                    )
                    for cid, rec in cal_items
                ]
                blind_bundles = [
                    load_case_from_parquet(
                        Path(dataset_cache_dir) / rec.raw_case_name, case_id=cid, record=rec
                    )
                    for cid, rec in blind_items
                ]

            for view, gt, spans in cal_bundles:
                assert_blind_view_clean(view, gt)
                _write_json(p0_dir / "cal_views" / f"{view.case_id}.json", view.to_dict())
                _write_json(p0_dir / "forensics" / f"{view.case_id}.spans.json", [s.to_dict() for s in spans])
            for view, gt, spans in blind_bundles:
                assert_blind_view_clean(view, gt)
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
                "reused_from_exp22": False,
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
    blind_answers_by_id = {gt.case_id: gt for gt in blind_answers}

    # Strict R2 disjointness & blindness assertions
    assert set(v.case_id for v in cal_views).isdisjoint(set(v.case_id for v in blind_views))
    for v in cal_views + blind_views:
        assert_blind_view_clean(v)

    # Partition every blind telemetry stream strictly per service & select blind M=4 lazy candidates
    cal_persvc_streams = {v.case_id: partition_blind_stream_by_service(v.stream_text) for v in cal_views}
    blind_persvc_streams = {v.case_id: partition_blind_stream_by_service(v.stream_text) for v in blind_views}
    cal_lazy_cands = {
        v.case_id: select_lazy_triage_candidates(
            v, cal_persvc_streams[v.case_id], max_candidates=lazy_triage_m
        )
        for v in cal_views
    }
    blind_lazy_cands = {
        v.case_id: select_lazy_triage_candidates(
            v, blind_persvc_streams[v.case_id], max_candidates=lazy_triage_m
        )
        for v in blind_views
    }

    # =========================================================================
    # PHASE 1: Isolated Per-Service Frozen Qwen3-0.6B Ear + Hidden+Spectral Cache
    # =========================================================================
    p1_done = p1_dir / "done.marker"
    if p1_done.is_file() and not force_rerun:
        print("[exp22b] Phase 1 already completed; loading cached per-service 0.6B features...", flush=True)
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
        all_streams = {**cal_persvc_streams, **blind_persvc_streams}
        ear_peak_alloc_mb = 0.0
        ear_peak_res_mb = 0.0
        tot_services_scored = 0
        tot_prefill_tokens = 0
        tot_ear_wall = 0.0

        try:
            if backend == "hf":  # pragma: no cover
                print(
                    f"[exp22b-p1] Loading strictly frozen sensory ear: {ear_model_id} "
                    f"(isolated per-service scoring across {len(all_views)} cases)...",
                    flush=True,
                )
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
                    hidden_dim=16,
                )

            for idx, v in enumerate(all_views, start=1):
                cid = v.case_id
                svc_streams = all_streams[cid]
                svc_ears: dict[str, CachedServiceEar] = {}
                case_hidden_dim = 0
                case_alloc_mb = 0.0
                case_res_mb = 0.0
                case_prefill = 0
                case_wall = 0.0

                for svc, svc_txt in sorted(svc_streams.items()):
                    if not svc_txt.strip():
                        continue
                    raw_ear = ear_scorer.score_stream(f"{cid}__{svc}", svc_txt)
                    se = build_cached_service_ear(svc, raw_ear, ema_alpha=ema_alpha)
                    svc_ears[svc] = se
                    if se.hidden_dim > 0:
                        case_hidden_dim = se.hidden_dim
                    case_alloc_mb = max(case_alloc_mb, float(raw_ear.ear_peak_cuda_memory_mb))
                    case_res_mb = max(case_res_mb, float(raw_ear.ear_peak_cuda_reserved_mb))
                    case_prefill += int(se.prefill_tokens)
                    case_wall += float(se.ear_wall_seconds)
                    tot_services_scored += 1

                pe_case = CachedPerServiceEarCase(
                    case_id=cid,
                    model_id=ear_scorer.model_name,
                    block_size=block_size,
                    hidden_dim=case_hidden_dim,
                    services=svc_ears,
                    ear_peak_cuda_memory_mb=case_alloc_mb,
                    ear_peak_cuda_reserved_mb=case_res_mb,
                )
                pe_case.save(p1_dir)
                tot_prefill_tokens += case_prefill
                tot_ear_wall += case_wall
                ear_peak_alloc_mb = max(ear_peak_alloc_mb, case_alloc_mb)
                ear_peak_res_mb = max(ear_peak_res_mb, case_res_mb)

                if idx % 15 == 0 or idx == len(all_views):
                    print(
                        f"[exp22b-p1 #{idx:02d}/{len(all_views)}] case={cid} ({v.dataset}) "
                        f"svcs={len(svc_ears)} prefill={case_prefill} wall={case_wall:.2f}s",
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
                    f"[exp22b-p1] Unloaded {ear_model_id} | ear_peak_alloc={ear_peak_alloc_mb:.1f}MB "
                    f"ear_peak_res={ear_peak_res_mb:.1f}MB post_cleanup={rem_after:.1f}MB",
                    flush=True,
                )

        p1_summary = {
            "phase": 1,
            "name": "phase1_persvc_ear_cache",
            "ear_model_id": ear_model_id,
            "block_size": int(block_size),
            "ema_alpha": float(ema_alpha),
            "num_cases_cached": len(all_views),
            "total_services_scored": int(tot_services_scored),
            "mean_services_per_case": round(tot_services_scored / float(max(1, len(all_views))), 2),
            "total_ear_prefill_tokens_all_services": int(tot_prefill_tokens),
            "mean_ear_prefill_tokens_all_services": round(
                tot_prefill_tokens / float(max(1, len(all_views))), 1
            ),
            "total_ear_wall_seconds": round(tot_ear_wall, 2),
            "ear_peak_cuda_memory_mb": round(ear_peak_alloc_mb, 2),
            "ear_peak_cuda_reserved_mb": round(ear_peak_res_mb, 2),
            "elapsed_seconds": round(max(0.0, time.perf_counter() - t_p1), 2),
        }
        _write_json(p1_dir / "phase1_summary.json", p1_summary)
        p1_done.write_text("ok\n", encoding="utf-8")
        if on_phase_complete is not None:
            on_phase_complete(1, p1_dir)

    cal_persvc_ears = {v.case_id: CachedPerServiceEarCase.load(p1_dir, v.case_id) for v in cal_views}
    blind_persvc_ears = {v.case_id: CachedPerServiceEarCase.load(p1_dir, v.case_id) for v in blind_views}

    # =========================================================================
    # PHASE 2: Arm D2 Outcome-Only Per-Service RLVR (Logs+Traces-Only, MRR@5, R5)
    # =========================================================================
    p2_done = p2_dir / "done.marker"
    if p2_done.is_file() and not force_rerun:
        print("[exp22b] Phase 2 already completed; loading trained PerServiceHiddenSpectralGate...", flush=True)
        d2_gate = PerServiceHiddenSpectralGate.load_json(p2_dir / "persvc_hidden_spectral_gate.json")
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
                    f"[exp22b-p2] Loading clean base {cortex_model_id} (ZERO LoRA) for 15-case "
                    f"Logs+Traces-Only Arm D2 calibration RLVR (G={rlvr_group_size}, temp={rlvr_temperature})...",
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
                cal_gen = MockSurgicalDiagnosisGenerator(model_name=f"mock-{cortex_model_id}")

            d2_gate, p2_summary = train_arm_d2_persvc_gate_rlvr(
                cal_views=cal_views,
                cal_persvc_streams_by_id=cal_persvc_streams,
                cal_persvc_ears_by_id=cal_persvc_ears,
                cal_lazy_candidates_by_id=cal_lazy_cands,
                cal_root_cause_by_id=cal_rc_by_id,
                generator=cal_gen,
                output_dir=p2_dir,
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
    # PHASE 3: Mode 1 — Unmasked `Logs+Traces-Only` 4-Arm Blind Eval (60 Cases)
    # =========================================================================
    p3_done = p3_dir / "done.marker"
    mode1_arm_specs: tuple[tuple[str, str, PerServiceHiddenSpectralGate | None], ...] = (
        ("arm_a_raw_telemetry", "raw", None),
        ("arm_b_sre_regex", "regex", None),
        ("arm_c2_persvc_zero_train", "lazy_0p6b", None),
        ("arm_d2_persvc_learned", "lazy_0p6b", d2_gate),
    )
    if p3_done.is_file() and not force_rerun:
        print("[exp22b] Phase 3 (Logs+Traces-Only) already completed; loading predictions...", flush=True)
        p3_summary = _read_json(p3_dir / "phase3_summary.json")
        mode1_preds: dict[str, dict[str, dict[str, Any]]] = {}
        for arm_name, _, _ in mode1_arm_specs:
            mode1_preds[arm_name] = {}
            for ln in (p3_dir / arm_name / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    mode1_preds[arm_name][rec["case_id"]] = rec
    else:
        t_p3 = time.perf_counter()
        p3_dir.mkdir(parents=True, exist_ok=True)
        mode1_preds = {}
        mode1_metas: dict[str, dict[str, Any]] = {}
        for arm_name, arm_kind, arm_gate in mode1_arm_specs:
            arm_done = p3_dir / arm_name / "done.marker"
            if arm_done.is_file() and not force_rerun:
                mode1_metas[arm_name] = _read_json(p3_dir / arm_name / "arm_meta.json")
                mode1_preds[arm_name] = {}
                for ln in (p3_dir / arm_name / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        rec = json.loads(ln)
                        mode1_preds[arm_name][rec["case_id"]] = rec
            else:
                res = _run_isolated_surgical_arm(
                    arm_name=arm_name,
                    arm_kind=arm_kind,
                    mode="logs_traces_only",
                    blind_views=blind_views,
                    persvc_streams_by_id=blind_persvc_streams,
                    persvc_ears_by_id=blind_persvc_ears,
                    lazy_candidates_by_id=blind_lazy_cands,
                    gate=arm_gate,
                    backend=backend,
                    cortex_model_id=cortex_model_id,
                    keep_fraction=keep_fraction,
                    max_steps=max_agent_steps,
                    max_tool_chars=max_tool_chars,
                    max_new_tokens=max_new_tokens,
                    output_dir=p3_dir / arm_name,
                )
                mode1_metas[arm_name] = res["meta"]
                mode1_preds[arm_name] = res["predictions"]
                arm_done.write_text("ok\n", encoding="utf-8")

        p3_summary = {
            "phase": 3,
            "name": "phase3_logs_traces_only_4arms",
            "mode": "logs_traces_only",
            "arms": mode1_metas,
            "elapsed_seconds": round(max(0.0, time.perf_counter() - t_p3), 2),
        }
        _write_json(p3_dir / "phase3_summary.json", p3_summary)
        p3_done.write_text("ok\n", encoding="utf-8")
        if on_phase_complete is not None:
            on_phase_complete(3, p3_dir)

    # =========================================================================
    # PHASE 4: Mode 2 — `Full-Toolkit` Comparison (3-Case Parity + Lazy C2/D2)
    # =========================================================================
    p4_done = p4_dir / "done.marker"
    mode2_arm_names = (
        "arm_a_raw_telemetry",
        "arm_b_sre_regex",
        "arm_c2_persvc_zero_train",
        "arm_d2_persvc_learned",
    )
    if p4_done.is_file() and not force_rerun:
        print("[exp22b] Phase 4 (Full-Toolkit) already completed; loading predictions...", flush=True)
        p4_summary = _read_json(p4_dir / "phase4_summary.json")
        mode2_preds: dict[str, dict[str, dict[str, Any]]] = {}
        for arm_name in mode2_arm_names:
            mode2_preds[arm_name] = {}
            for ln in (p4_dir / arm_name / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    mode2_preds[arm_name][rec["case_id"]] = rec
    else:
        t_p4 = time.perf_counter()
        p4_dir.mkdir(parents=True, exist_ok=True)

        parity = _run_exp22_full_toolkit_parity_check(
            exp22_baseline_dir=exp22_dir,
            blind_views=blind_views,
            blind_answers_by_id=blind_answers_by_id,
            backend=backend,
            cortex_model_id=cortex_model_id,
            keep_fraction=keep_fraction,
            max_steps=max_agent_steps,
            max_tool_chars=max_tool_chars,
            max_new_tokens=max_new_tokens,
            parity_case_count=3,
        )
        reusable_arms = set(parity.get("reusable_arms") or [])
        parity_report_clean = {
            k: v for k, v in parity.items() if k not in ("cached_predictions", "cached_metas")
        }
        _write_json(p4_dir / "exp22_parity_audit.json", parity_report_clean)

        mode2_preds = {}
        mode2_metas: dict[str, dict[str, Any]] = {}
        mode2_specs: tuple[tuple[str, str, PerServiceHiddenSpectralGate | None], ...] = (
            ("arm_a_raw_telemetry", "raw", None),
            ("arm_b_sre_regex", "regex", None),
            ("arm_c2_persvc_zero_train", "lazy_0p6b", None),
            ("arm_d2_persvc_learned", "lazy_0p6b", d2_gate),
        )
        for arm_name, arm_kind, arm_gate in mode2_specs:
            arm_dir = p4_dir / arm_name
            arm_done = arm_dir / "done.marker"
            if arm_done.is_file() and not force_rerun:
                mode2_metas[arm_name] = _read_json(arm_dir / "arm_meta.json")
                mode2_preds[arm_name] = {}
                for ln in (arm_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        rec = json.loads(ln)
                        mode2_preds[arm_name][rec["case_id"]] = rec
            elif arm_name in reusable_arms:
                arm_dir.mkdir(parents=True, exist_ok=True)
                preds_map = parity["cached_predictions"][arm_name]
                old_meta = dict(parity["cached_metas"][arm_name])
                old_meta["reused_from_exp22"] = True
                old_meta["mode"] = "full_toolkit"
                preds_path = arm_dir / "predictions.jsonl"
                with preds_path.open("w", encoding="utf-8") as fp:
                    for v in blind_views:
                        fp.write(
                            json.dumps(preds_map[v.case_id], sort_keys=True, separators=(",", ":")) + "\n"
                        )
                old_meta["predictions_jsonl"] = str(preds_path)
                _write_json(arm_dir / "arm_meta.json", old_meta)
                arm_done.write_text("ok\n", encoding="utf-8")
                mode2_metas[arm_name] = old_meta
                mode2_preds[arm_name] = preds_map
                print(
                    f"[exp22b-p4:{arm_name}] Reused verified 60-case Exp 2.2 Full-Toolkit results!",
                    flush=True,
                )
            else:
                res = _run_isolated_surgical_arm(
                    arm_name=arm_name,
                    arm_kind=arm_kind,
                    mode="full_toolkit",
                    blind_views=blind_views,
                    persvc_streams_by_id=blind_persvc_streams,
                    persvc_ears_by_id=blind_persvc_ears,
                    lazy_candidates_by_id=blind_lazy_cands,
                    gate=arm_gate,
                    backend=backend,
                    cortex_model_id=cortex_model_id,
                    keep_fraction=keep_fraction,
                    max_steps=max_agent_steps,
                    max_tool_chars=max_tool_chars,
                    max_new_tokens=max_new_tokens,
                    output_dir=arm_dir,
                )
                mode2_metas[arm_name] = res["meta"]
                mode2_preds[arm_name] = res["predictions"]
                arm_done.write_text("ok\n", encoding="utf-8")

        p4_summary = {
            "phase": 4,
            "name": "phase4_full_toolkit_comparison",
            "mode": "full_toolkit",
            "exp22_parity_audit": parity_report_clean,
            "arms": mode2_metas,
            "elapsed_seconds": round(max(0.0, time.perf_counter() - t_p4), 2),
        }
        _write_json(p4_dir / "phase4_summary.json", p4_summary)
        p4_done.write_text("ok\n", encoding="utf-8")
        if on_phase_complete is not None:
            on_phase_complete(4, p4_dir)

    # =========================================================================
    # PHASE 5: Live Uncached On-Demand Lazy 0.6B Stopwatch Verification (12 Cases)
    # =========================================================================
    p5_done = p5_dir / "done.marker"
    if p5_done.is_file() and not force_rerun:
        print("[exp22b] Phase 5 (live uncached stopwatch) already completed; loading...", flush=True)
        p5_summary = _read_json(p5_dir / "live_stopwatch.json")
    else:
        p5_dir.mkdir(parents=True, exist_ok=True)
        p5_summary = _run_live_uncached_lazy_stopwatch(
            blind_views=blind_views,
            persvc_streams_by_id=blind_persvc_streams,
            persvc_ears_by_id=blind_persvc_ears,
            lazy_candidates_by_id=blind_lazy_cands,
            backend=backend,
            ear_model_id=ear_model_id,
            cortex_model_id=cortex_model_id,
            block_size=block_size,
            keep_fraction=keep_fraction,
            max_steps=max_agent_steps,
            max_tool_chars=max_tool_chars,
            max_new_tokens=max_new_tokens,
            cases_per_suite=stopwatch_cases_per_suite,
        )
        _write_json(p5_dir / "live_stopwatch.json", p5_summary)
        p5_done.write_text("ok\n", encoding="utf-8")
        if on_phase_complete is not None:
            on_phase_complete(5, p5_dir)

    # =========================================================================
    # PHASE 6: Read-Only Post-Hoc Scoreboards & Anti-UUID Per-Service Forensics
    # =========================================================================
    t_p6 = time.perf_counter()
    p6_dir.mkdir(parents=True, exist_ok=True)
    ear_params_b = infer_model_params_billions(ear_model_id)
    ear_peak_alloc = float(p1_summary["ear_peak_cuda_memory_mb"])
    ear_peak_res = float(p1_summary["ear_peak_cuda_reserved_mb"])

    def _score_mode_arms(
        preds_by_arm: Mapping[str, Mapping[str, dict[str, Any]]],
        arm_metas: Mapping[str, Mapping[str, Any]],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, bool]]]:
        sb: dict[str, dict[str, Any]] = {}
        ac1_map: dict[str, dict[str, bool]] = {}
        for arm_name, pred_map in preds_by_arm.items():
            uses_ear = arm_name in ("arm_c2_persvc_zero_train", "arm_d2_persvc_learned")
            meta = arm_metas[arm_name]
            c_alloc = float(meta["peak_cuda_memory_mb"])
            c_res = float(meta["peak_cuda_reserved_mb"])
            sc = score_blind_predictions(
                answers=blind_answers,
                predictions_by_case=pred_map,
                ear_prefill_tokens_by_case=None if uses_ear else {g.case_id: 0 for g in blind_answers},
                ear_wall_seconds_by_case=None if uses_ear else {g.case_id: 0.0 for g in blind_answers},
                ear_params_b=ear_params_b if uses_ear else 0.0,
                peak_cuda_memory_mb=max(c_alloc, ear_peak_alloc) if uses_ear else c_alloc,
                peak_cuda_reserved_mb=max(c_res, ear_peak_res) if uses_ear else c_res,
                lazy_services_scanned_by_case=None if uses_ear else {g.case_id: 0 for g in blind_answers},
            )
            sc["efficiency"]["cortex_peak_cuda_memory_mb"] = round(c_alloc, 2)
            sc["efficiency"]["ear_peak_cuda_memory_mb"] = round(ear_peak_alloc if uses_ear else 0.0, 2)
            sb[arm_name] = sc
            ac1_map[arm_name] = {r["case_id"]: bool(r["ac1"]) for r in sc["per_case"]}
        return sb, ac1_map

    scoreboard_mode1, ac1_mode1 = _score_mode_arms(mode1_preds, p3_summary["arms"])
    scoreboard_mode2, ac1_mode2 = _score_mode_arms(mode2_preds, p4_summary["arms"])

    # Build per-service out-of-band forensic span sidecars strictly post-hoc
    blind_persvc_spans: dict[str, dict[str, list[StreamSpanMeta]]] = {}
    for v in blind_views:
        raw_spans = [
            StreamSpanMeta.from_dict(r)
            for r in _read_json(p0_dir / "forensics" / f"{v.case_id}.spans.json")
        ]
        blind_persvc_spans[v.case_id] = partition_spans_by_service(v.stream_text, raw_spans)

    # Compute per-service block scores for all 4 sensory selectors on the exact same W=64 grid
    regex_scores_by_cs: dict[str, dict[str, list[float]]] = {}
    cos_scores_by_cs: dict[str, dict[str, list[float]]] = {}
    c2_scores_by_cs: dict[str, dict[str, list[float]]] = {}
    d2_scores_by_cs: dict[str, dict[str, list[float]]] = {}

    for v in blind_views:
        cid = v.case_id
        pe = blind_persvc_ears[cid]
        svc_streams = blind_persvc_streams[cid]
        regex_scores_by_cs[cid] = {}
        cos_scores_by_cs[cid] = {}
        c2_scores_by_cs[cid] = {}
        d2_scores_by_cs[cid] = {}
        for svc, se in pe.services.items():
            _, r_cnts = select_sre_regex_blocks(
                svc_streams[svc], se.block_char_spans, keep_fraction=keep_fraction
            )
            regex_scores_by_cs[cid][svc] = r_cnts
            cos_scores_by_cs[cid][svc] = list(se.z_cos_svc)
            c2_scores_by_cs[cid][svc] = list(se.score_c2)
            d2_scores_by_cs[cid][svc] = d2_gate.score_service(se, force_python=(backend != "hf"))

    forensics = run_per_service_posthoc_forensics(
        answers=blind_answers,
        persvc_ears_by_id=blind_persvc_ears,
        persvc_streams_by_id=blind_persvc_streams,
        persvc_spans_by_id=blind_persvc_spans,
        method_scores_by_case_svc={
            "arm_b_sre_regex_persvc": regex_scores_by_cs,
            "probe_persvc_cos_drift": cos_scores_by_cs,
            "arm_c2_persvc_zero_train": c2_scores_by_cs,
            "arm_d2_persvc_learned": d2_scores_by_cs,
        },
        lazy_candidates_by_id=blind_lazy_cands,
        ac1_by_method_and_case={
            "arm_b_sre_regex_persvc": ac1_mode1["arm_b_sre_regex"],
            "arm_c2_persvc_zero_train": ac1_mode1["arm_c2_persvc_zero_train"],
            "arm_d2_persvc_learned": ac1_mode1["arm_d2_persvc_learned"],
        },
        keep_fraction=keep_fraction,
    )

    # Optionally include Exp 2.2 baseline summary reference if present
    exp22_ref: dict[str, Any] = {}
    if exp22_dir is not None and (exp22_dir / "exp22_summary.json").is_file():
        e22 = _read_json(exp22_dir / "exp22_summary.json")
        e22_sb = (e22.get("phase4") or {}).get("scoreboard") or {}
        e22_fo = ((e22.get("phase4") or {}).get("forensics") or {}).get("methods") or {}
        exp22_ref = {
            "arm_d_full_toolkit_overall": (e22_sb.get("arm_d_conv_gate_top10") or {}).get("overall"),
            "arm_d_full_toolkit_efficiency": (e22_sb.get("arm_d_conv_gate_top10") or {}).get("efficiency"),
            "arm_c_forensics_overall": (e22_fo.get("arm_c_raw_nll_top10") or {}).get("overall"),
            "arm_d_forensics_overall": (e22_fo.get("arm_d_conv_gate_top10") or {}).get("overall"),
            "arm_b_forensics_re2": ((e22_fo.get("arm_b_sre_regex") or {}).get("by_suite") or {}).get("RE2"),
            "probe_hidden_drift_tt": ((e22_fo.get("probe_0p6b_hidden_drift") or {}).get("by_system") or {}).get("TT"),
        }

    p6_summary = {
        "phase": 6,
        "name": "phase6_posthoc_forensics",
        "scoreboard_logs_traces_only": scoreboard_mode1,
        "scoreboard_full_toolkit": scoreboard_mode2,
        "forensics": forensics,
        "exp22_reference": exp22_ref,
        "elapsed_seconds": round(max(0.0, time.perf_counter() - t_p6), 2),
    }
    _write_json(p6_dir / "posthoc_forensics.json", p6_summary)
    (p6_dir / "done.marker").write_text("ok\n", encoding="utf-8")
    if on_phase_complete is not None:
        on_phase_complete(6, p6_dir)

    summary = {
        "experiment": "exp22b_rcaeval_surgical",
        "contracts_sha256": contracts_sha,
        "backend": backend,
        "ear_model_id": ear_model_id,
        "cortex_model_id": cortex_model_id,
        "zero_lora_cortex_r4": True,
        "block_size": int(block_size),
        "keep_fraction": float(keep_fraction),
        "ema_alpha": float(ema_alpha),
        "lazy_triage_m": int(lazy_triage_m),
        "seed": int(seed),
        "phase0": split_manifest,
        "phase1": p1_summary,
        "phase2": p2_summary,
        "phase3": p3_summary,
        "phase4": p4_summary,
        "phase5": p5_summary,
        "phase6": p6_summary,
        "total_elapsed_seconds": round(max(0.0, time.perf_counter() - t_total), 2),
    }
    _write_json(out_root / "exp22b_summary.json", summary)
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Greenfield Experiment 2.2b: Surgical Per-Service Hidden+Spectral Anti-UUID Gate on Blind RCAEval"
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/stage2b2_exp22b_rcaeval_surgical"),
    )
    parser.add_argument(
        "--dataset-cache-dir",
        type=Path,
        default=Path("runs/datasets/rcaeval_cache"),
    )
    parser.add_argument(
        "--exp22-baseline-dir",
        type=Path,
        default=Path("runs/stage2b2_exp22_rcaeval_bitter_lesson"),
    )
    parser.add_argument("--backend", choices=("hf", "mock"), default="hf")
    parser.add_argument("--ear-model-id", default=DEFAULT_EAR_MODEL_ID)
    parser.add_argument("--cortex-model-id", default=DEFAULT_CORTEX_MODEL_ID)
    parser.add_argument("--rlvr-epochs", type=int, default=4)
    parser.add_argument("--rlvr-group-size", type=int, default=6)
    parser.add_argument("--rlvr-temperature", type=float, default=0.20)
    parser.add_argument("--rlvr-lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-rerun", action="store_true")
    args = parser.parse_args(argv)

    summary = run_exp22b_rcaeval_surgical(
        output_root=args.output_root,
        dataset_cache_dir=args.dataset_cache_dir,
        exp22_baseline_dir=args.exp22_baseline_dir if args.exp22_baseline_dir.is_dir() else None,
        backend=args.backend,
        ear_model_id=args.ear_model_id,
        cortex_model_id=args.cortex_model_id,
        rlvr_epochs=args.rlvr_epochs,
        rlvr_group_size=args.rlvr_group_size,
        rlvr_temperature=args.rlvr_temperature,
        rlvr_lr=args.rlvr_lr,
        seed=args.seed,
        force_rerun=args.force_rerun,
    )
    print(
        "EXP22B_DONE:"
        + json.dumps(
            {
                "logs_traces_only": {
                    arm: summary["phase6"]["scoreboard_logs_traces_only"][arm]["overall"]
                    for arm in summary["phase6"]["scoreboard_logs_traces_only"]
                },
                "full_toolkit": {
                    arm: summary["phase6"]["scoreboard_full_toolkit"][arm]["overall"]
                    for arm in summary["phase6"]["scoreboard_full_toolkit"]
                },
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
