#!/usr/bin/env python3
"""Stage 2A Zero-Training A4 Working-Memory Latch benchmark runner.

Runs the canonical 40-episode Clear/Foggy benchmark on `FogRepoEnv` under
`ObservationArm.A2_RAW_MICRO_TRACE` (so the online surprise sensor sees the raw
cumulative micro-trace) while delivering ONLY the compressed A4 prompt
(`latched_trace` or `structured_latch`) to the policy model.

STRICT ANTI-LEAKAGE & ZERO-ORACLE INVARIANT:
- Neither the positional prior, surprise gate, rising-edge latch, nor policy generator
  ever reads `is_causal`, `is_distractor`, `regime`, `archetype`, or hidden world state.
- Every evaluation episode is strictly verified out-of-sample (`eval_seed not in cal_seeds`).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import sys
import time
from typing import Any

# Ensure repo root is importable when invoked as ./scripts/run_a4_stage2a.py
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
    FOG_ARCHETYPES,
    FogArchetype,
    ObservationArm,
)
from fog_gym.env import FogRepoEnv
from fog_gym.metrics.reward_and_gate import DEFAULT_REWARD_WEIGHTS, RewardWeights
from fog_gym.metrics.scorer import aggregate_episode_summaries
from fog_gym.runner.harness import (
    _aggregate_backend_stats,
    _read_contracts_sha256,
    build_balanced_schedule,
    pack_run_archive,
    run_episode,
)

from a4_memory.backend import (
    A4LatchAgentBackend,
    HFPolicyGenerator,
    MockA4PolicyGenerator,
    PolicyGenerator,
    load_shared_hf_model,
)
from a4_memory.latch import VALID_A4_MODES, WorkingMemoryLatch, validate_a4_mode
from a4_memory.sensor import (
    HFOnlineTraceScorer,
    MockOnlineTraceScorer,
    OnlineTraceScorer,
    PositionalPrior,
    PriorSeededLHopitalGate,
    UnsupervisedLOOPriorProvider,
    extract_task_block,
)

# Phase 1 canonical 40-episode token reference ranges (for compression reporting)
PHASE1_A2_TOKENS_LOW: int = 644_672
PHASE1_A2_TOKENS_HIGH: int = 994_635
PHASE1_A0_TOKENS_LOW: int = 135_381
PHASE1_A0_TOKENS_HIGH: int = 193_901
PHASE1_REFERENCE_EPISODES: int = 40

_ARCH_SHORT_KEYS: tuple[tuple[str, FogArchetype], ...] = (
    ("config", FogArchetype.CONFIG_PRECEDENCE_INVERSION),
    ("lock", FogArchetype.LOCK_EXPIRATION_SILENT_FAIL),
    ("worker", FogArchetype.CONCURRENT_WORKER_MUTATION),
    ("diag", FogArchetype.MISLEADING_TRUNCATED_ERROR),
)


def parse_snr_levels(raw: str) -> tuple[float, ...]:
    parts = [chunk.strip() for chunk in raw.split(",") if chunk.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("--snr must specify at least one float in [0.0, 1.0)")
    values: list[float] = []
    for part in parts:
        try:
            val = float(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid SNR value: {part!r}") from exc
        if not (0.0 <= val < 1.0):
            raise argparse.ArgumentTypeError(f"SNR must be in [0.0, 1.0), got {val}")
        values.append(val)
    return tuple(values)


def parse_seed_range(raw: str) -> tuple[int, int]:
    """Parse inclusive `START:END` integer seed range (e.g. `2980:2999`)."""
    cleaned = raw.strip()
    if ":" not in cleaned:
        raise argparse.ArgumentTypeError(
            f"Expected inclusive START:END seed range (e.g. 2980:2999), got {raw!r}"
        )
    lo_s, hi_s = cleaned.split(":", 1)
    try:
        lo = int(lo_s.strip())
        hi = int(hi_s.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid integer seed range {raw!r}") from exc
    if hi < lo:
        raise argparse.ArgumentTypeError(f"Seed range END must be >= START, got {raw!r}")
    return lo, hi


def calibrate_unsupervised_prior_on_disjoint_seeds(
    *,
    scorer: OnlineTraceScorer,
    seed_start: int,
    seed_end: int,
    eval_seeds: Sequence[int],
    snr_levels: Sequence[float] = (0.50, 0.80, 0.95),
    clear_ratio: float = 0.5,
    max_steps: int = 12,
) -> PositionalPrior:
    """Run unlabeled `stage_release -> inspect_status` rollouts on disjoint seeds and fit prior.

    Never reads `regime`, `archetype`, `is_causal`, or `is_distractor` when fitting.
    Asserts strict disjointness between `[seed_start..seed_end]` and `eval_seeds`.
    """
    num_cal = seed_end - seed_start + 1
    cal_seeds = list(range(seed_start, seed_end + 1))
    overlap = sorted(set(cal_seeds).intersection(int(s) for s in eval_seeds))
    if overlap:
        raise ValueError(
            f"Calibration seed range {seed_start}:{seed_end} overlaps eval seeds {overlap}"
        )

    cal_configs = build_balanced_schedule(
        num_episodes=num_cal,
        clear_ratio=clear_ratio,
        snr_levels=snr_levels,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=seed_start,
        max_steps=max_steps,
    )

    streams: list[tuple[int, list[tuple[float, bool]]]] = []
    with FogRepoEnv() as env:
        for cfg in cal_configs:
            obs = env.reset(config=cfg)
            task_block = extract_task_block(obs)
            for cmd in (ActionCommand.STAGE_RELEASE, ActionCommand.INSPECT_STATUS):
                if obs.done:
                    break
                obs, _rew, _done, _info = env.step(
                    AgentAction(command=cmd, horizon=ActionHorizon.MACRO_COMMIT),
                    policy_name="stage2a_unsupervised_calibration",
                )
            batch = scorer.score_new_lines(
                task_block=task_block,
                cumulative_lines=obs.raw_micro_trace,
                start_line_index=0,
                step_index=obs.step_index,
            )
            streams.append(
                (cfg.seed, [(sl.mean_nll, sl.truncated) for sl in batch.scored_lines])
            )

    prior = PositionalPrior.fit_unsupervised(
        streams,
        model=scorer.model_name,
        protocol=f"disjoint_unsupervised_{seed_start}_{seed_end}",
        eval_seeds_for_disjoint_check=eval_seeds,
    )
    prior.assert_disjoint_from(eval_seeds)
    return prior


def compute_sft_decision_gate(
    per_archetype_pass_rates: dict[str, float],
    *,
    min_arch_pass_rate: float = 0.20,
) -> dict[str, Any]:
    """Compute explicit Stage 2A SFT-vs-Pure-RL decision gate.

    Rule:
    - `SKIP_SFT_GO_PURE_GRPO` iff every canonical Fog archetype pass rate is `>= 20%`
      (`min_arch_pass_rate`).
    - `RUN_ORACLE_SFT_WARMSTART` otherwise.
    """
    arch_rates: dict[str, float] = {}
    short_rates: dict[str, float] = {}
    failing: list[str] = []

    for short_key, arch_enum in _ARCH_SHORT_KEYS:
        rate = float(per_archetype_pass_rates.get(arch_enum.value, 0.0))
        arch_rates[arch_enum.value] = rate
        short_rates[short_key] = rate
        if rate < min_arch_pass_rate:
            failing.append(arch_enum.value)

    observed_min = min(arch_rates.values()) if arch_rates else 0.0
    decision = (
        "SKIP_SFT_GO_PURE_GRPO"
        if not failing
        else "RUN_ORACLE_SFT_WARMSTART"
    )
    return {
        "decision": decision,
        "min_archetype_pass_rate_threshold": float(min_arch_pass_rate),
        "observed_min_archetype_pass_rate": float(observed_min),
        "archetype_fog_pass_rates": arch_rates,
        "archetype_short_pass_rates": short_rates,
        "failing_archetypes": failing,
    }


def _aggregate_stage2a_telemetry(
    trajectories: Sequence[dict[str, Any]],
    *,
    total_policy_tokens: int,
    num_episodes: int,
) -> dict[str, Any]:
    """Roll up trace retention, truncation counters, and Phase 1 token compression ratios."""
    total_lines_seen = 0
    total_latched_events = 0
    clear_lines_seen = 0
    clear_latched_events = 0
    foggy_lines_seen = 0
    foggy_latched_events = 0
    truncated_steps = 0
    truncated_lines = 0
    max_sensor_episode_tokens = 0
    episodes_with_any_latch_clear = 0
    episodes_with_any_latch_foggy = 0
    num_clear = 0
    num_foggy = 0

    for traj in trajectories:
        summary = traj.get("episode_summary") or {}
        cfg = summary.get("config") or {}
        regime = cfg.get("regime")
        is_clear = regime == EpisodeRegime.CLEAR.value
        if is_clear:
            num_clear += 1
        else:
            num_foggy += 1

        ep_lines_seen = 0
        ep_latched = 0
        for step in traj.get("steps", ()):
            if not isinstance(step, dict):
                continue
            meta = step.get("backend_meta")
            if not isinstance(meta, dict):
                continue
            sensor_meta = meta.get("sensor")
            if isinstance(sensor_meta, dict):
                if sensor_meta.get("step_truncated"):
                    truncated_steps += 1
                truncated_lines += int(sensor_meta.get("truncated_lines", 0) or 0)
                max_sensor_episode_tokens = max(
                    max_sensor_episode_tokens,
                    int(sensor_meta.get("episode_tokens", 0) or 0),
                )
            latch_meta = meta.get("latch")
            if isinstance(latch_meta, dict):
                ep_lines_seen = max(ep_lines_seen, int(latch_meta.get("total_lines_seen", 0) or 0))
                ep_latched = max(ep_latched, int(latch_meta.get("latched_count", 0) or 0))

        total_lines_seen += ep_lines_seen
        total_latched_events += ep_latched
        if is_clear:
            clear_lines_seen += ep_lines_seen
            clear_latched_events += ep_latched
            if ep_latched > 0:
                episodes_with_any_latch_clear += 1
        else:
            foggy_lines_seen += ep_lines_seen
            foggy_latched_events += ep_latched
            if ep_latched > 0:
                episodes_with_any_latch_foggy += 1

    scale = (num_episodes / PHASE1_REFERENCE_EPISODES) if num_episodes > 0 else 1.0
    ref_a2_low = PHASE1_A2_TOKENS_LOW * scale
    ref_a2_high = PHASE1_A2_TOKENS_HIGH * scale
    ref_a0_low = PHASE1_A0_TOKENS_LOW * scale
    ref_a0_high = PHASE1_A0_TOKENS_HIGH * scale

    vs_a2_low_ratio = (total_policy_tokens / ref_a2_low) if ref_a2_low > 0 else 0.0
    vs_a2_high_ratio = (total_policy_tokens / ref_a2_high) if ref_a2_high > 0 else 0.0
    vs_a0_low_ratio = (total_policy_tokens / ref_a0_low) if ref_a0_low > 0 else 0.0
    vs_a0_high_ratio = (total_policy_tokens / ref_a0_high) if ref_a0_high > 0 else 0.0

    return {
        "trace_filtering": {
            "total_lines_seen": total_lines_seen,
            "total_latched_events": total_latched_events,
            "trace_line_retention_rate": (
                total_latched_events / total_lines_seen if total_lines_seen > 0 else 0.0
            ),
            "clear_retention_rate": (
                clear_latched_events / clear_lines_seen if clear_lines_seen > 0 else 0.0
            ),
            "foggy_retention_rate": (
                foggy_latched_events / foggy_lines_seen if foggy_lines_seen > 0 else 0.0
            ),
            "clear_latch_episode_rate": (
                episodes_with_any_latch_clear / num_clear if num_clear > 0 else 0.0
            ),
            "foggy_latch_episode_rate": (
                episodes_with_any_latch_foggy / num_foggy if num_foggy > 0 else 0.0
            ),
            "truncated_steps": truncated_steps,
            "truncated_lines": truncated_lines,
            "max_sensor_episode_tokens": max_sensor_episode_tokens,
        },
        "token_compression": {
            "total_tokens": int(total_policy_tokens),
            "mean_tokens_per_episode": (
                total_policy_tokens / num_episodes if num_episodes > 0 else 0.0
            ),
            "phase1_reference_episodes": PHASE1_REFERENCE_EPISODES,
            "reference_a2_tokens_40ep": [PHASE1_A2_TOKENS_LOW, PHASE1_A2_TOKENS_HIGH],
            "reference_a0_tokens_40ep": [PHASE1_A0_TOKENS_LOW, PHASE1_A0_TOKENS_HIGH],
            "vs_a2_low_ratio": vs_a2_low_ratio,
            "vs_a2_high_ratio": vs_a2_high_ratio,
            "vs_a2_low_reduction_pct": (1.0 - vs_a2_low_ratio) * 100.0,
            "vs_a2_high_reduction_pct": (1.0 - vs_a2_high_ratio) * 100.0,
            "vs_a0_low_ratio": vs_a0_low_ratio,
            "vs_a0_high_ratio": vs_a0_high_ratio,
        },
    }


def run_stage2a_benchmark(
    *,
    a4_mode: str = "structured_latch",
    policy_backend: str = "mock",
    model_id: str = "Qwen/Qwen3-4B",
    episodes: int = 40,
    clear_ratio: float = 0.5,
    snr_levels: Sequence[float] = (0.50, 0.80, 0.95),
    seed_start: int = 3000,
    max_steps: int = 12,
    threshold: float = 1.65,
    eps: float = 0.50,
    ema_alpha: float = 0.20,
    max_seq_len: int = 8192,
    temperature: float = 0.0,
    max_new_tokens: int = 256,
    max_history_turns: int = 12,
    prior_from_jsonl: Path | str | None = None,
    prior_json: Path | str | None = None,
    calibrate_disjoint_seeds: tuple[int, int] | None = None,
    output_dir: Path | str | None = None,
    pack_archive: bool = False,
    sft_min_arch_pass_rate: float = 0.20,
    reward_weights: RewardWeights = DEFAULT_REWARD_WEIGHTS,
    shared_hf_model: Any | None = None,
    shared_hf_tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Execute the Stage 2A zero-training A4 Working-Memory Latch benchmark."""
    resolved_mode = validate_a4_mode(a4_mode)
    if policy_backend not in ("hf", "mock"):
        raise ValueError(f"Unsupported policy_backend {policy_backend!r}; expected 'hf' or 'mock'")
    if pack_archive and output_dir is None:
        raise ValueError("pack_archive=True requires output_dir")

    provided_prior_sources = sum(
        1
        for src in (prior_from_jsonl, prior_json, calibrate_disjoint_seeds)
        if src is not None
    )
    if provided_prior_sources > 1:
        raise ValueError(
            "Specify at most one of prior_from_jsonl, prior_json, or calibrate_disjoint_seeds"
        )
    if provided_prior_sources == 0:
        calibrate_disjoint_seeds = (2980, 2999)

    configs: list[EpisodeConfig] = build_balanced_schedule(
        num_episodes=episodes,
        clear_ratio=clear_ratio,
        snr_levels=snr_levels,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=seed_start,
        max_steps=max_steps,
    )
    eval_seeds = [cfg.seed for cfg in configs]

    # Build paired scorer + policy generator (sharing a single HF model load when backend == "hf")
    scorer: OnlineTraceScorer
    generator: PolicyGenerator
    if policy_backend == "hf":  # pragma: no cover
        if shared_hf_model is None or shared_hf_tokenizer is None:
            loaded_model, loaded_tok = load_shared_hf_model(model_id)
            hf_model = shared_hf_model if shared_hf_model is not None else loaded_model
            hf_tok = shared_hf_tokenizer if shared_hf_tokenizer is not None else loaded_tok
        else:
            hf_model = shared_hf_model
            hf_tok = shared_hf_tokenizer

        scorer = HFOnlineTraceScorer(
            model_id=model_id,
            model=hf_model,
            tokenizer=hf_tok,
            max_seq_len=max_seq_len,
        )
        generator = HFPolicyGenerator(
            model_id=model_id,
            model=hf_model,
            tokenizer=hf_tok,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            enable_thinking=False,
        )
        resolved_model = model_id
    else:
        scorer = MockOnlineTraceScorer(max_seq_len=max_seq_len)
        generator = MockA4PolicyGenerator(model_name=f"mock-a4-{resolved_mode}")
        resolved_model = generator.model_name

    # Resolve strictly out-of-sample unsupervised positional prior
    loo_provider: UnsupervisedLOOPriorProvider | None = None
    fixed_prior: PositionalPrior | None = None
    prior_meta: dict[str, Any]
    t_cal_start = time.perf_counter()

    if prior_from_jsonl is not None:
        loo_provider = UnsupervisedLOOPriorProvider(prior_from_jsonl)
        # Seed initial gate with first eval seed's LOO prior
        initial_prior = loo_provider.prior_for_eval_seed(eval_seeds[0]) if eval_seeds else PositionalPrior.from_scored_jsonl(prior_from_jsonl)
        prior_meta = {
            "mode": "unsupervised_loo_jsonl",
            "source_path": str(prior_from_jsonl),
            "available_seeds_count": len(loo_provider.available_seeds),
        }
    elif prior_json is not None:
        fixed_prior = PositionalPrior.load_json(prior_json)
        fixed_prior.assert_disjoint_from(eval_seeds)
        initial_prior = fixed_prior
        prior_meta = {
            "mode": "prior_json",
            "source_path": str(prior_json),
            "calibration_seeds_count": len(fixed_prior.calibration_seeds),
            "calibration_seeds_min": min(fixed_prior.calibration_seeds) if fixed_prior.calibration_seeds else None,
            "calibration_seeds_max": max(fixed_prior.calibration_seeds) if fixed_prior.calibration_seeds else None,
            "protocol": fixed_prior.protocol,
        }
    else:
        assert calibrate_disjoint_seeds is not None
        cal_lo, cal_hi = calibrate_disjoint_seeds
        fixed_prior = calibrate_unsupervised_prior_on_disjoint_seeds(
            scorer=scorer,
            seed_start=cal_lo,
            seed_end=cal_hi,
            eval_seeds=eval_seeds,
            snr_levels=snr_levels,
            clear_ratio=clear_ratio,
            max_steps=max_steps,
        )
        initial_prior = fixed_prior
        prior_meta = {
            "mode": "disjoint_unsupervised_calibration",
            "seed_range": f"{cal_lo}:{cal_hi}",
            "calibration_seeds_count": len(fixed_prior.calibration_seeds),
            "protocol": fixed_prior.protocol,
        }
    prior_meta["calibration_elapsed_seconds"] = max(0.0, time.perf_counter() - t_cal_start)

    gate = PriorSeededLHopitalGate(
        prior=initial_prior,
        eps=eps,
        ema_alpha=ema_alpha,
        threshold=threshold,
    )
    latch = WorkingMemoryLatch()
    backend = A4LatchAgentBackend(
        scorer=scorer,
        gate=gate,
        generator=generator,
        mode=resolved_mode,
        latch=latch,
        max_history_turns=max_history_turns,
        name=f"a4_{resolved_mode}:{resolved_model}",
    )

    trajectories: list[dict[str, Any]] = []
    summaries: list[EpisodeSummary] = []

    t_eval_start = time.perf_counter()
    with FogRepoEnv(reward_weights=reward_weights) as env:
        for cfg in configs:
            if loo_provider is not None:
                ep_prior = loo_provider.prior_for_eval_seed(cfg.seed)
                ep_prior.assert_disjoint_from((cfg.seed,))
                backend.set_positional_prior(ep_prior)
            elif fixed_prior is not None:
                fixed_prior.assert_disjoint_from((cfg.seed,))
                backend.set_positional_prior(fixed_prior)

            traj = run_episode(env, backend, cfg)
            trajectories.append(traj)
            summaries.append(EpisodeSummary.from_dict(traj["episode_summary"]))

    elapsed_seconds = max(0.0, time.perf_counter() - t_eval_start)
    episodes_per_second = (len(configs) / elapsed_seconds) if elapsed_seconds > 0.0 else 0.0

    aggregated = aggregate_episode_summaries(summaries)
    backend_stats = _aggregate_backend_stats(trajectories)
    total_policy_tokens = int(aggregated["token_budgets"]["overall"]["total_tokens"])
    stage2a_telemetry = _aggregate_stage2a_telemetry(
        trajectories,
        total_policy_tokens=total_policy_tokens,
        num_episodes=len(configs),
    )
    sft_gate = compute_sft_decision_gate(
        aggregated["per_archetype_pass_rates"],
        min_arch_pass_rate=sft_min_arch_pass_rate,
    )

    report: dict[str, Any] = {
        **aggregated,
        "backend_name": backend.name,
        "arm": f"A4_{resolved_mode}",
        "env_arm": ObservationArm.A2_RAW_MICRO_TRACE.value,
        "a4_mode": resolved_mode,
        "policy_backend": policy_backend,
        "model": resolved_model,
        "elapsed_seconds": elapsed_seconds,
        "episodes_per_second": episodes_per_second,
        "runtime": {
            "elapsed_seconds": elapsed_seconds,
            "episodes_per_second": episodes_per_second,
        },
        "reward_weights": reward_weights.to_dict(),
        "gate_config": {
            "eps": float(eps),
            "ema_alpha": float(ema_alpha),
            "threshold": float(threshold),
            "max_seq_len": int(max_seq_len),
        },
        "prior_source": prior_meta,
        "stage2a_metrics": {
            **stage2a_telemetry,
            "sft_decision_gate": sft_gate,
        },
        "sft_decision_gate": sft_gate,
    }
    if backend_stats is not None:
        report["backend_stats"] = backend_stats

    if output_dir is not None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        files_written = ["manifest.json", "summary.json", "trajectories.jsonl"]

        if fixed_prior is not None:
            prior_file = fixed_prior.save_json(out_path / "positional_prior.json")
            report["positional_prior_path"] = str(prior_file)
            files_written.append("positional_prior.json")

        trajectories_path = out_path / "trajectories.jsonl"
        with trajectories_path.open("w", encoding="utf-8") as fp:
            for traj in trajectories:
                fp.write(json.dumps(traj, sort_keys=True, separators=(",", ":")))
                fp.write("\n")

        contracts_sha256 = _read_contracts_sha256()
        report["output_dir"] = str(out_path)
        report["contracts_sha256"] = contracts_sha256

        summary_path = out_path / "summary.json"
        summary_path.write_text(
            json.dumps(report, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )

        manifest: dict[str, Any] = {
            "backend_name": backend.name,
            "arm": f"A4_{resolved_mode}",
            "env_arm": ObservationArm.A2_RAW_MICRO_TRACE.value,
            "a4_mode": resolved_mode,
            "policy_backend": policy_backend,
            "model": resolved_model,
            "num_episodes": len(configs),
            "seed_start": int(seed_start),
            "clear_ratio": float(clear_ratio),
            "snr_levels": [float(s) for s in snr_levels],
            "gate_config": report["gate_config"],
            "prior_source": prior_meta,
            "contracts_sha256": contracts_sha256,
            "elapsed_seconds": elapsed_seconds,
            "episodes_per_second": episodes_per_second,
            "sft_decision_gate": sft_gate["decision"],
            "files": sorted(files_written),
            "reward_weights": reward_weights.to_dict(),
        }
        manifest_path = out_path / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )

        if pack_archive:
            archive_path = pack_run_archive(out_path)
            report["archive_path"] = str(archive_path)

    return report


def format_stage2a_summary(report: dict[str, Any]) -> str:
    """Format a compact Markdown summary table for Stage 2A evaluation readouts."""
    pr = report["pass_rates"]
    mr = report["mean_rewards"]
    ep_cm = report["episode_confusion"]
    s2a = report["stage2a_metrics"]
    tf = s2a["trace_filtering"]
    tc = s2a["token_compression"]
    gate = s2a["sft_decision_gate"]
    arch = gate["archetype_short_pass_rates"]
    arch_str = (
        f"{arch['config'] * 100:.0f}%/"
        f"{arch['lock'] * 100:.0f}%/"
        f"{arch['worker'] * 100:.0f}%/"
        f"{arch['diag'] * 100:.0f}%"
    )
    cm_str = f"TP={ep_cm['tp']} TN={ep_cm['tn']} FP={ep_cm['fp']} FN={ep_cm['fn']}"

    lines: list[str] = [
        f"### Stage 2A A4 Working-Memory Latch Report (`mode={report['a4_mode']}`, "
        f"`backend={report['policy_backend']}`, `model={report['model']}`, `n={report['num_episodes']}`)",
        "",
        "| Metric | Value |",
        "| :--- | :--- |",
        f"| Pass Rate (All / Clear / Foggy) | **{pr['overall'] * 100:.1f}%** / {pr['clear'] * 100:.1f}% / {pr['foggy'] * 100:.1f}% |",
        f"| Mean Reward (All / Clear / Foggy) | {mr['overall']:.3f} / {mr['clear']:.3f} / {mr['foggy']:.3f} |",
        f"| Episode Confusion Matrix | `{cm_str}` (Clear FPR={ep_cm['fpr'] * 100:.1f}%, Fog Recall={ep_cm['recall'] * 100:.1f}%) |",
        f"| Fog Pass by Archetype (`cfg/lock/wrk/diag`) | `{arch_str}` (min={gate['observed_min_archetype_pass_rate'] * 100:.1f}%) |",
        f"| Policy Total Tokens | **{tc['total_tokens']:,}** ({tc['mean_tokens_per_episode']:,.1f}/ep) |",
        f"| Compression vs. Phase 1 A2 (`644,672–994,635`) | `{tc['vs_a2_low_ratio']:.2f}x` to `{tc['vs_a2_high_ratio']:.2f}x` (`-{tc['vs_a2_low_reduction_pct']:.1f}%` to `-{tc['vs_a2_high_reduction_pct']:.1f}%`) |",
        f"| Ratio vs. Phase 1 A0 (`135,381–193,901`) | `{tc['vs_a0_low_ratio']:.2f}x` to `{tc['vs_a0_high_ratio']:.2f}x` |",
        f"| Trace Line Retention Rate | **{tf['trace_line_retention_rate'] * 100:.2f}%** (`{tf['total_latched_events']}/{tf['total_lines_seen']}` lines; Clear={tf['clear_retention_rate'] * 100:.2f}%, Fog={tf['foggy_retention_rate'] * 100:.2f}%) |",
        f"| Sensor Truncation | `truncated_steps={tf['truncated_steps']}`, `truncated_lines={tf['truncated_lines']}`, `max_sensor_tok={tf['max_sensor_episode_tokens']}/{report['gate_config']['max_seq_len']}` |",
        f"| **SFT-vs-Pure-RL Decision Gate** (`min >= {gate['min_archetype_pass_rate_threshold'] * 100:.0f}%`) | **`{gate['decision']}`** |",
    ]
    if gate["failing_archetypes"]:
        lines.append(f"| Archetypes below threshold | `{', '.join(gate['failing_archetypes'])}` |")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Stage 2A Zero-Training A4 Working-Memory Latch benchmark on fog-trace-gym."
    )
    parser.add_argument(
        "--a4-mode",
        choices=VALID_A4_MODES,
        default="structured_latch",
        help="Working-memory prompt mode: pure sensory filter or filter + observable ledger.",
    )
    parser.add_argument(
        "--policy-backend",
        choices=("hf", "mock"),
        default="mock",
        help="Execution backend: shared HuggingFace GPU model ('hf') or deterministic CPU mock ('mock').",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-4B",
        help="HuggingFace model ID when --policy-backend hf.",
    )
    parser.add_argument("--episodes", type=int, default=40, help="Number of evaluation episodes.")
    parser.add_argument("--clear-ratio", type=float, default=0.5, help="Fraction of Clear episodes.")
    parser.add_argument(
        "--snr",
        type=parse_snr_levels,
        default=(0.50, 0.80, 0.95),
        help="Comma-separated SNR noise ratios (default: 0.50,0.80,0.95).",
    )
    parser.add_argument("--seed-start", type=int, default=3000, help="Starting evaluation seed.")
    parser.add_argument("--max-steps", type=int, default=12, help="Max steps per episode.")
    parser.add_argument("--threshold", type=float, default=1.65, help="Prior-seeded L'Hopital latch threshold.")
    parser.add_argument("--eps", type=float, default=0.50, help="L'Hopital denominator stabilizer epsilon.")
    parser.add_argument("--ema-alpha", type=float, default=0.20, help="Winsorized causal EMA smoothing alpha.")
    parser.add_argument("--max-seq-len", type=int, default=8192, help="Sensor max sequence length before truncation.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Policy generation temperature (hf backend).")
    parser.add_argument("--max-new-tokens", type=int, default=256, help="Max new tokens per action (hf backend).")
    parser.add_argument("--max-history-turns", type=int, default=12, help="Compact multi-turn history window.")

    prior_group = parser.add_mutually_exclusive_group()
    prior_group.add_argument(
        "--prior-from-jsonl",
        type=Path,
        default=None,
        help="Fit strict leave-one-out unsupervised positional prior per eval seed from scored_lines.jsonl.",
    )
    prior_group.add_argument(
        "--prior-json",
        type=Path,
        default=None,
        help="Load a pre-fitted out-of-sample positional_prior.json (verifies zero seed overlap).",
    )
    prior_group.add_argument(
        "--calibrate-disjoint-seeds",
        type=parse_seed_range,
        default=None,
        help="Calibrate unsupervised prior on inclusive disjoint seed range START:END (default: 2980:2999).",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to persist summary.json, trajectories.jsonl, manifest.json, positional_prior.json.",
    )
    parser.add_argument(
        "--pack-archive",
        action="store_true",
        help="Also create a deterministic .tar.gz archive of --output-dir.",
    )
    parser.add_argument(
        "--sft-min-arch-pass-rate",
        type=float,
        default=0.20,
        help="Minimum per-archetype Fog pass rate required to skip SFT (default: 0.20).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    report = run_stage2a_benchmark(
        a4_mode=args.a4_mode,
        policy_backend=args.policy_backend,
        model_id=args.model,
        episodes=args.episodes,
        clear_ratio=args.clear_ratio,
        snr_levels=args.snr,
        seed_start=args.seed_start,
        max_steps=args.max_steps,
        threshold=args.threshold,
        eps=args.eps,
        ema_alpha=args.ema_alpha,
        max_seq_len=args.max_seq_len,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        max_history_turns=args.max_history_turns,
        prior_from_jsonl=args.prior_from_jsonl,
        prior_json=args.prior_json,
        calibrate_disjoint_seeds=args.calibrate_disjoint_seeds,
        output_dir=args.output_dir,
        pack_archive=args.pack_archive,
        sft_min_arch_pass_rate=args.sft_min_arch_pass_rate,
    )
    print(format_stage2a_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
