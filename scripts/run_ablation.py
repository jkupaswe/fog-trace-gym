#!/usr/bin/env python3
"""CLI runner for balanced 2x2 Clear/Foggy ablation sweeps on fog-trace-gym.

Pure Python 3.12 standard library ONLY (zero `torch`, zero `openai` SDK).
Lazily imports `fog_gym.baselines` only when `--backend scripted` selects a
baseline policy (`oracle`, `naive`, `paranoid`) at runtime.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import inspect
import json
import os
from pathlib import Path
import sys
from typing import Any

# Ensure repo root is importable when executed directly as ./scripts/run_ablation.py
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    ObservationArm,
    ObservationView,
    TraceEventKind,
)
from fog_gym.metrics.reward_and_gate import KeyValueWorkingMemory, ThresholdSurpriseGate
from fog_gym.runner import (
    AgentBackend,
    LocalPyTorchHook,
    OpenAIVLLMBackend,
    ScriptedBackend,
    build_balanced_schedule,
    run_ablation_suite,
)

_ARM_CHOICES: tuple[str, ...] = tuple(arm.value for arm in ObservationArm)


def _parse_snr_levels(raw: str) -> tuple[float, ...]:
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
            raise argparse.ArgumentTypeError(f"SNR value must be in [0.0, 1.0), got {val}")
        values.append(val)
    return tuple(values)


def _parse_json_object(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"Invalid JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError(
            f"Expected JSON object (dict), got {type(parsed).__name__}"
        )
    return parsed


def _build_scripted_backend(policy_name: str, arm: ObservationArm) -> ScriptedBackend:
    """Lazily import `fog_gym.baselines.make_baseline_policy` and wrap in ScriptedBackend."""
    try:
        from fog_gym.baselines import make_baseline_policy
    except ImportError as exc:
        raise RuntimeError(
            "Could not import fog_gym.baselines.make_baseline_policy for "
            f"--policy {policy_name!r}: {exc}"
        ) from exc

    sig = inspect.signature(make_baseline_policy)
    accepts_arm = "arm" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
    if accepts_arm:
        policy = make_baseline_policy(policy_name, arm=arm)
    else:
        policy = make_baseline_policy(policy_name)
    return ScriptedBackend(policy)


def _build_vllm_backend(args: argparse.Namespace, arm: ObservationArm) -> OpenAIVLLMBackend:
    working_memory: KeyValueWorkingMemory | None = None
    surprise_gate: ThresholdSurpriseGate | None = None

    if arm == ObservationArm.A4_STRUCTURED_STREAM:
        working_memory = KeyValueWorkingMemory()
        surprise_gate = ThresholdSurpriseGate(threshold=0.50)
    elif arm == ObservationArm.A3_NAIVE_ENTROPY:
        surprise_gate = ThresholdSurpriseGate(
            threshold=0.50,
            causal_flip_weight=0.0,
            exit_error_weight=0.0,
            logprob_weight=0.65,
        )

    api_key = args.vllm_api_key
    if api_key is None:
        api_key = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("OPENAI_API_KEY") or "EMPTY"

    return OpenAIVLLMBackend(
        base_url=args.vllm_base_url,
        model=args.vllm_model,
        api_key=api_key,
        temperature=args.vllm_temperature,
        max_tokens=args.vllm_max_tokens,
        top_logprobs=args.vllm_top_logprobs,
        request_logprobs=not args.no_logprobs,
        timeout_s=args.vllm_timeout,
        working_memory=working_memory,
        surprise_gate=surprise_gate,
        extra_body=args.extra_body_json,
        provider=args.provider_json,
    )


def _build_cpu_demo_pytorch_hook(arm: ObservationArm) -> LocalPyTorchHook:
    """Build a zero-torch CPU reference `LocalPyTorchHook` for smoke sweeps."""
    working_memory = (
        KeyValueWorkingMemory() if arm == ObservationArm.A4_STRUCTURED_STREAM else None
    )
    surprise_gate = ThresholdSurpriseGate(threshold=0.50)

    def _forward_fn(_prompt: str, ctx: dict[str, Any]) -> dict[str, Any]:
        obs: ObservationView = ctx["observation"]
        active_slots: dict[str, Any] = ctx.get("active_slots", {})
        unresolved_kinds = set(ctx.get("unresolved_kinds", ()))

        # Decide deterministic action from agent-visible observation + working memory
        if obs.last_command == ActionCommand.PROBE_CONFIG:
            try:
                data = json.loads(obs.turn_snapshot)
                action = {
                    "command": ActionCommand.REMEDIATE.value,
                    "horizon": ActionHorizon.MICRO_PROBE.value,
                    "args": {"target": "config", "override_flag": data.get("remediation_flag", "")},
                    "rationale": "remediate shadowed config",
                }
            except json.JSONDecodeError:
                action = {
                    "command": ActionCommand.STAGE_RELEASE.value,
                    "horizon": ActionHorizon.MACRO_COMMIT.value,
                    "args": {},
                    "rationale": "stage after config probe",
                }
        elif obs.last_command == ActionCommand.PROBE_DIAGNOSTICS:
            try:
                data = json.loads(obs.turn_snapshot)
                action = {
                    "command": ActionCommand.REMEDIATE.value,
                    "horizon": ActionHorizon.MICRO_PROBE.value,
                    "args": {
                        "target": "diagnostics",
                        "fault_key": data.get("fault_key", ""),
                        "remediation_code": data.get("remediation_code", ""),
                    },
                    "rationale": "remediate masked diagnostics fault",
                }
            except json.JSONDecodeError:
                action = {
                    "command": ActionCommand.STAGE_RELEASE.value,
                    "horizon": ActionHorizon.MACRO_COMMIT.value,
                    "args": {},
                    "rationale": "stage after diagnostics probe",
                }
        elif TraceEventKind.CONFIG_SHADOWED.value in unresolved_kinds:
            action = {
                "command": ActionCommand.PROBE_CONFIG.value,
                "horizon": ActionHorizon.MICRO_PROBE.value,
                "args": {},
                "rationale": "probe shadowed config",
            }
        elif TraceEventKind.ERROR_MASKED.value in unresolved_kinds:
            action = {
                "command": ActionCommand.PROBE_DIAGNOSTICS.value,
                "horizon": ActionHorizon.MICRO_PROBE.value,
                "args": {},
                "rationale": "probe masked error",
            }
        elif TraceEventKind.LOCK_EPOCH.value in unresolved_kinds:
            action = {
                "command": ActionCommand.PROBE_LOCK.value,
                "horizon": ActionHorizon.MICRO_PROBE.value,
                "args": {"renew": True},
                "rationale": "renew expired lock",
            }
        elif TraceEventKind.WORKER_MUTATION.value in unresolved_kinds:
            action = {
                "command": ActionCommand.PROBE_WORKER.value,
                "horizon": ActionHorizon.MICRO_PROBE.value,
                "args": {"sync": True},
                "rationale": "sync mutated worker state",
            }
        elif obs.last_command in (None, ActionCommand.REMEDIATE, ActionCommand.PROBE_WORKER):
            action = {
                "command": ActionCommand.STAGE_RELEASE.value,
                "horizon": ActionHorizon.MACRO_COMMIT.value,
                "args": {},
                "rationale": "stage release",
            }
        elif obs.last_command in (ActionCommand.STAGE_RELEASE, ActionCommand.PROBE_LOCK):
            action = {
                "command": ActionCommand.COMMIT_RELEASE.value,
                "horizon": ActionHorizon.MACRO_COMMIT.value,
                "args": {},
                "rationale": "commit release",
            }
        else:
            action = {
                "command": ActionCommand.FINISH.value,
                "horizon": ActionHorizon.MACRO_COMMIT.value,
                "args": {},
                "rationale": "finish release",
            }

        has_fog_signal = bool(active_slots) or obs.last_exit_code != 0
        hidden_vec = [1.0, 0.5, float(len(active_slots))] if has_fog_signal else [0.0, 0.1, 0.0]
        token_lps = [-0.85, -1.10, -0.75] if has_fog_signal else [-0.08, -0.05, -0.06]
        token_ents = [0.95, 1.05, 0.88] if has_fog_signal else [0.09, 0.07, 0.08]

        return {
            "action": action,
            "hidden_state": hidden_vec,
            "token_logprobs": token_lps,
            "token_entropies": token_ents,
            "total_tokens": 96 if has_fog_signal else 48,
        }

    return LocalPyTorchHook(
        forward_fn=_forward_fn,
        working_memory=working_memory,
        surprise_gate=surprise_gate,
        name=f"pytorch_hook:{arm.value}",
    )


def format_summary_table(report: dict[str, Any]) -> str:
    """Format a crisp human-readable 2x2 calibration summary table."""
    pass_rates = report["pass_rates"]
    mean_rewards = report["mean_rewards"]
    ep_cm = report["episode_confusion"]
    st_cm = report["step_confusion"]
    step_budgets = report["step_budgets"]
    token_budgets = report["token_budgets"]

    lines: list[str] = [
        "=" * 76,
        f"fog-trace-gym Ablation Report | backend={report['backend_name']} | arm={report['arm']}",
        "=" * 76,
        (
            f"Episodes : {report['num_episodes']} "
            f"(Clear={report['num_clear']}, Foggy={report['num_foggy']}) | "
            f"Runtime: {report['elapsed_seconds']:.3f}s "
            f"({report['episodes_per_second']:.1f} ep/s)"
        ),
        "-" * 76,
        f"{'Metric':<28} {'Overall':>14} {'Clear':>14} {'Foggy':>14}",
        "-" * 76,
        (
            f"{'Pass Rate':<28} "
            f"{pass_rates['overall'] * 100:>13.1f}% "
            f"{pass_rates['clear'] * 100:>13.1f}% "
            f"{pass_rates['foggy'] * 100:>13.1f}%"
        ),
        (
            f"{'Mean Reward':<28} "
            f"{mean_rewards['overall']:>14.3f} "
            f"{mean_rewards['clear']:>14.3f} "
            f"{mean_rewards['foggy']:>14.3f}"
        ),
        (
            f"{'Mean Total Steps':<28} "
            f"{step_budgets['overall']['mean_total_steps']:>14.2f} "
            f"{step_budgets['clear']['mean_total_steps']:>14.2f} "
            f"{step_budgets['foggy']['mean_total_steps']:>14.2f}"
        ),
        (
            f"{'Mean Total Tokens':<28} "
            f"{token_budgets['overall']['mean_total_tokens']:>14.1f} "
            f"{token_budgets['clear']['mean_total_tokens']:>14.1f} "
            f"{token_budgets['foggy']['mean_total_tokens']:>14.1f}"
        ),
        "-" * 76,
        "2x2 Epistemic Calibration Confusion Matrix",
        f"{'Granularity':<12} {'TP':>6} {'TN':>6} {'FP':>6} {'FN':>6} "
        f"{'Prec':>7} {'Rec':>7} {'F1':>7} {'FPR':>7} {'FNR':>7}",
        "-" * 76,
        (
            f"{'Episode':<12} "
            f"{ep_cm['tp']:>6d} {ep_cm['tn']:>6d} {ep_cm['fp']:>6d} {ep_cm['fn']:>6d} "
            f"{ep_cm['precision']:>7.3f} {ep_cm['recall']:>7.3f} {ep_cm['f1']:>7.3f} "
            f"{ep_cm['fpr']:>7.3f} {ep_cm['fnr']:>7.3f}"
        ),
        (
            f"{'Step':<12} "
            f"{st_cm['tp']:>6d} {st_cm['tn']:>6d} {st_cm['fp']:>6d} {st_cm['fn']:>6d} "
            f"{st_cm['precision']:>7.3f} {st_cm['recall']:>7.3f} {st_cm['f1']:>7.3f} "
            f"{st_cm['fpr']:>7.3f} {st_cm['fnr']:>7.3f}"
        ),
    ]

    if "foggy_outcomes" in report:
        fo = report["foggy_outcomes"]
        lines.append("-" * 76)
        lines.append(
            f"Foggy Outcomes: detected_and_passed={fo['detected_and_passed']} | "
            f"detected_but_failed={fo['detected_but_failed']} | "
            f"missed_and_failed={fo['missed_and_failed']}"
        )

    per_arch = report.get("per_archetype_pass_rates", {})
    if per_arch:
        lines.append("-" * 76)
        lines.append("Per-Archetype Pass Rates:")
        for arch_name, rate in sorted(per_arch.items()):
            lines.append(f"  {arch_name:<36} {rate * 100:>6.1f}%")

    per_snr = report.get("per_snr_pass_rates", {})
    if per_snr:
        snr_parts = [f"SNR={k}: {v * 100:.1f}%" for k, v in sorted(per_snr.items())]
        lines.append("-" * 76)
        lines.append("Per-SNR Pass Rates: " + " | ".join(snr_parts))

    if "backend_stats" in report:
        bs = report["backend_stats"]
        providers_str = ", ".join(f"{k}:{v}" for k, v in bs.get("providers", {}).items()) or "none"
        usage_tot = bs.get("api_usage_totals", {})
        lines.append("-" * 76)
        lines.append(
            f"Backend API : providers=[{providers_str}] | parse_errors={bs['total_parse_errors']} | "
            f"length_truncations={bs.get('length_truncations', 0)} | "
            f"logprobs={bs['steps_with_logprobs']}/{bs['steps_logged']} | "
            f"api_tokens={usage_tot.get('total_tokens', 0)}"
        )

    if "output_dir" in report:
        lines.append("-" * 76)
        lines.append(f"Output Dir : {report['output_dir']}")
    if "archive_path" in report:
        lines.append(f"Archive    : {report['archive_path']}")

    lines.append("=" * 76)
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run balanced 2x2 Clear/Foggy ablation sweeps on fog-trace-gym.",
    )
    parser.add_argument(
        "--arm",
        choices=_ARM_CHOICES,
        default=ObservationArm.A4_STRUCTURED_STREAM.value,
        help="Observation ablation arm (default: A4).",
    )
    parser.add_argument(
        "--backend",
        choices=("scripted", "vllm", "pytorch_hook"),
        default="scripted",
        help="Execution backend (default: scripted).",
    )
    parser.add_argument(
        "--policy",
        choices=("oracle", "naive", "paranoid"),
        default="oracle",
        help="Baseline policy name when --backend scripted (default: oracle).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=200,
        help="Total number of episodes in the balanced schedule (default: 200).",
    )
    parser.add_argument(
        "--clear-ratio",
        type=float,
        default=0.5,
        help="Fraction of Clear episodes in [0.0, 1.0] (default: 0.5).",
    )
    parser.add_argument(
        "--snr",
        type=_parse_snr_levels,
        default=(0.50, 0.80, 0.95),
        help="Comma-separated aleatoric noise ratios (default: 0.50,0.80,0.95).",
    )
    parser.add_argument(
        "--seed-start",
        type=int,
        default=0,
        help="Starting deterministic episode seed (default: 0).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=12,
        help="Maximum steps per episode (default: 12).",
    )
    parser.add_argument(
        "--skill-staleness",
        type=float,
        default=0.0,
        help="Static SKILL.md staleness rate in [0.0, 1.0] for arm A1 (default: 0.0).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of concurrent episode workers (default: 1; isolated env & backend per episode).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to write trajectories.jsonl, summary.json, manifest.json.",
    )
    parser.add_argument(
        "--pack-archive",
        action="store_true",
        help="Pack --output-dir into a deterministic .tar.gz archive.",
    )
    parser.add_argument(
        "--vllm-base-url",
        type=str,
        default="http://localhost:8000/v1",
        help="Base URL for OpenAI-compatible vLLM/OpenRouter server (default: http://localhost:8000/v1).",
    )
    parser.add_argument(
        "--vllm-model",
        type=str,
        default="Qwen/Qwen3-8B",
        help="Model identifier sent to vLLM/OpenRouter server (default: Qwen/Qwen3-8B).",
    )
    parser.add_argument(
        "--vllm-api-key",
        type=str,
        default=None,
        help="API key (defaults to OPENROUTER_API_KEY, OPENAI_API_KEY, or 'EMPTY').",
    )
    parser.add_argument(
        "--vllm-temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for vLLM backend (default: 0.0).",
    )
    parser.add_argument(
        "--vllm-max-tokens",
        type=int,
        default=2048,
        help="Max completion tokens for vLLM backend (default: 2048).",
    )
    parser.add_argument(
        "--vllm-top-logprobs",
        type=int,
        default=5,
        help="top_logprobs count requested from vLLM backend (default: 5).",
    )
    parser.add_argument(
        "--no-logprobs",
        action="store_true",
        default=False,
        help="Omit logprobs and top_logprobs from /chat/completions POST payloads (for endpoints that reject them).",
    )
    parser.add_argument(
        "--vllm-timeout",
        type=float,
        default=60.0,
        help="HTTP timeout seconds for vLLM backend (default: 60.0).",
    )
    parser.add_argument(
        "--provider-json",
        type=_parse_json_object,
        default=None,
        help='Optional OpenRouter provider routing JSON object, e.g. \'{"order":["DeepInfra"],"allow_fallbacks":false}\'.',
    )
    parser.add_argument(
        "--extra-body-json",
        type=_parse_json_object,
        default=None,
        help="Optional extra JSON object merged into /chat/completions request body.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.pack_archive and args.output_dir is None:
        parser.error("--pack-archive requires --output-dir")
    if args.workers < 1:
        parser.error("--workers must be >= 1")

    arm = ObservationArm(args.arm)
    configs = build_balanced_schedule(
        num_episodes=args.episodes,
        clear_ratio=args.clear_ratio,
        snr_levels=args.snr,
        arm=arm,
        seed_start=args.seed_start,
        max_steps=args.max_steps,
        skill_staleness_rate=args.skill_staleness,
    )

    def _make_backend() -> AgentBackend:
        if args.backend == "scripted":
            return _build_scripted_backend(args.policy, arm)
        if args.backend == "vllm":
            return _build_vllm_backend(args, arm)
        if args.backend == "pytorch_hook":
            return _build_cpu_demo_pytorch_hook(arm)
        parser.error(f"Unsupported backend: {args.backend}")  # pragma: no cover

    backend = _make_backend()
    report = run_ablation_suite(
        backend=backend,
        configs=configs,
        output_dir=args.output_dir,
        pack_archive=args.pack_archive,
        workers=args.workers,
        backend_factory=_make_backend if args.workers > 1 else None,
    )
    print(format_summary_table(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
