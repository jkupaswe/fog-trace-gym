#!/usr/bin/env python3
"""Local CPU benchmark & real-time Colab checkpoint monitor for `lhopital_gym`.

Usage examples:
    # 300-episode CPU comparison across all 3 local deterministic gates
    python3 scripts/run_lhopital_local.py --episodes 300 --snr 0.50,0.80,0.95

    # Real-time watch mode polling a directory for exported Colab gate/checkpoint JSONs
    python3 scripts/run_lhopital_local.py --watch-dir runs/colab_checkpoints --episodes 300

    # Optional vLLM / OpenRouter endpoint probe on the exact same stream
    OPENROUTER_API_KEY=... python3 scripts/run_lhopital_local.py \
        --backend vllm --vllm-base-url https://openrouter.ai/api/v1 \
        --vllm-model "qwen/qwen4-35b-a3b" --episodes 15 --snr 0.50,0.80,0.95
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

# Allow running directly as `python3 scripts/run_lhopital_local.py` without editable install
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lhopital_gym.env import build_lhopital_schedule
from lhopital_gym.gates import (
    BlindMacroGate,
    LHopitalGate,
    NaiveOneStepDerivativeGate,
    SmoothedLHopitalGate,
    VLLMLHopitalGate,
    evaluate_gate_suite,
    load_gate_from_json,
    make_local_gate,
)


def _parse_snr_levels(raw: str) -> tuple[float, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("SNR list must contain at least one float")
    vals: list[float] = []
    for p in parts:
        try:
            v = float(p)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid SNR float {p!r}") from exc
        if not (0.0 <= v < 1.0):
            raise argparse.ArgumentTypeError(f"SNR must be in [0.0, 1.0), got {v}")
        vals.append(v)
    return tuple(vals)


def _parse_json_object(raw: str) -> dict[str, Any]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"Invalid JSON object: {exc}") from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError(f"Expected JSON object, got {type(parsed).__name__}")
    return parsed


def format_comparison_table(
    rows: Sequence[dict[str, Any]],
    *,
    title: str = "lhopital_gym Continuous Rate-of-Change Benchmark",
) -> str:
    """Format a compact terminal comparison table across gates / checkpoints."""
    width = 108
    lines = [
        "=" * width,
        title,
        "=" * width,
        (
            f"{'Gate / Checkpoint':<28} {'Drift Rec':>10} {'Precond FPR':>12} "
            f"{'Oscill FPR':>11} {'Overall F1':>11} {'Pass Rate':>10} {'Reward':>10} {'Time':>8}"
        ),
        "-" * width,
    ]
    for r in rows:
        name = str(r["gate_name"])
        if len(name) > 27:
            name = name[:24] + "..."
        lines.append(
            f"{name:<28} "
            f"{r['coupled_drift_recall'] * 100:>9.1f}% "
            f"{r['precondition_fpr'] * 100:>11.1f}% "
            f"{r['oscillation_fpr'] * 100:>10.1f}% "
            f"{r['f1']:>11.3f} "
            f"{r['overall_pass_rate'] * 100:>9.1f}% "
            f"{r['mean_reward']:>+10.3f} "
            f"{r['elapsed_seconds']:>7.2f}s"
        )
    lines.append("=" * width)
    return "\n".join(lines)


def watch_checkpoint_dir(
    watch_dir: Path,
    *,
    configs: Sequence[Any],
    poll_interval_s: float = 2.0,
    max_polls: int | None = None,
    include_baselines: bool = True,
    output_json: Path | None = None,
) -> list[dict[str, Any]]:
    """Poll `watch_dir` for newly exported Colab gate/checkpoint JSON configs and update table."""
    watch_dir.mkdir(parents=True, exist_ok=True)
    baseline_rows: list[dict[str, Any]] = []
    if include_baselines:
        for gate in (BlindMacroGate(), NaiveOneStepDerivativeGate(), SmoothedLHopitalGate()):
            baseline_rows.append(evaluate_gate_suite(gate, configs))

    seen_mtimes: dict[Path, float] = {}
    checkpoint_rows: dict[Path, dict[str, Any]] = {}
    polls = 0

    def _emit_table(note: str) -> None:
        all_rows = [*baseline_rows, *(checkpoint_rows[p] for p in sorted(checkpoint_rows))]
        print(
            format_comparison_table(
                all_rows,
                title=f"lhopital_gym Live Monitor | watch_dir={watch_dir} | {note}",
            ),
            flush=True,
        )
        if output_json is not None:
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(json.dumps(all_rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    _emit_table(f"initialized ({len(configs)} ep)")

    while max_polls is None or polls < max_polls:
        polls += 1
        changed = False
        for path in sorted(watch_dir.glob("*.json")):
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue
            if seen_mtimes.get(path) == mtime:
                continue
            try:
                gate = load_gate_from_json(path)
                metrics = evaluate_gate_suite(gate, configs)
                metrics["source_file"] = str(path)
                checkpoint_rows[path] = metrics
                seen_mtimes[path] = mtime
                changed = True
            except Exception as exc:
                seen_mtimes[path] = mtime
                print(f"[watch] skipped invalid config {path.name}: {exc}", flush=True)

        if changed:
            _emit_table(f"poll={polls} | checkpoints={len(checkpoint_rows)}")
        if max_polls is not None and polls >= max_polls:
            break
        if poll_interval_s > 0.0:
            time.sleep(poll_interval_s)

    return [*baseline_rows, *(checkpoint_rows[p] for p in sorted(checkpoint_rows))]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run local CPU benchmarks or watch Colab checkpoints on lhopital_gym.",
    )
    parser.add_argument(
        "--backend",
        choices=("local", "vllm"),
        default="local",
        help="Evaluation backend: 'local' deterministic gates or 'vllm' HTTP adapter (default: local).",
    )
    parser.add_argument(
        "--gate",
        choices=("all", "blind_macro", "naive_1step_derivative", "smoothed_lhopital_gate"),
        default="all",
        help="Local gate to evaluate when --backend local (default: all).",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=300,
        help="Total balanced 3-regime episodes (default: 300).",
    )
    parser.add_argument(
        "--snr",
        type=_parse_snr_levels,
        default=(0.50, 0.80, 0.95),
        help="Comma-separated noise ratios (default: 0.50,0.80,0.95).",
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
        default=8,
        help="Maximum steps per episode (default: 8).",
    )
    parser.add_argument(
        "--watch-dir",
        type=Path,
        default=None,
        help="Poll this directory for exported Colab checkpoint/gate JSON files and print live updates.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=2.0,
        help="Polling interval in seconds for --watch-dir (default: 2.0).",
    )
    parser.add_argument(
        "--max-polls",
        type=int,
        default=None,
        help="Optional finite poll count for --watch-dir (default: run until Ctrl-C).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to persist comparison metrics JSON.",
    )
    parser.add_argument(
        "--vllm-base-url",
        type=str,
        default="http://localhost:8000/v1",
        help="Base URL for OpenAI-compatible vLLM/OpenRouter server.",
    )
    parser.add_argument(
        "--vllm-model",
        type=str,
        default="qwen/qwen4-35b-a3b",
        help="Model identifier for --backend vllm.",
    )
    parser.add_argument(
        "--vllm-api-key",
        type=str,
        default=None,
        help="API key (defaults to OPENROUTER_API_KEY, OPENAI_API_KEY, or 'EMPTY').",
    )
    parser.add_argument(
        "--vllm-max-tokens",
        type=int,
        default=1024,
        help="Max completion tokens for --backend vllm (default: 1024).",
    )
    parser.add_argument(
        "--no-logprobs",
        action="store_true",
        default=False,
        help="Omit logprobs/top_logprobs for closed endpoints.",
    )
    parser.add_argument(
        "--provider-json",
        type=_parse_json_object,
        default=None,
        help="Optional OpenRouter provider routing JSON object.",
    )
    parser.add_argument(
        "--extra-body-json",
        type=_parse_json_object,
        default=None,
        help="Optional extra JSON merged into /chat/completions request body.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    configs = build_lhopital_schedule(
        num_episodes=args.episodes,
        snr_levels=args.snr,
        seed_start=args.seed_start,
        max_steps=args.max_steps,
    )

    if args.watch_dir is not None:
        try:
            watch_checkpoint_dir(
                args.watch_dir,
                configs=configs,
                poll_interval_s=args.poll_interval,
                max_polls=args.max_polls,
                output_json=args.output_json,
            )
        except KeyboardInterrupt:
            pass
        return 0

    gates: list[LHopitalGate]
    if args.backend == "vllm":
        api_key = (
            args.vllm_api_key
            or os.environ.get("OPENROUTER_API_KEY")
            or os.environ.get("OPENAI_API_KEY")
            or "EMPTY"
        )
        gates = [
            VLLMLHopitalGate(
                base_url=args.vllm_base_url,
                model=args.vllm_model,
                api_key=api_key,
                max_tokens=args.vllm_max_tokens,
                request_logprobs=not args.no_logprobs,
                provider=args.provider_json,
                extra_body=args.extra_body_json,
            )
        ]
    elif args.gate == "all":
        gates = [
            BlindMacroGate(),
            NaiveOneStepDerivativeGate(),
            SmoothedLHopitalGate(),
        ]
    else:
        gates = [make_local_gate(args.gate)]

    rows = [evaluate_gate_suite(g, configs) for g in gates]
    print(
        format_comparison_table(
            rows,
            title=(
                f"lhopital_gym Benchmark | episodes={len(configs)} | "
                f"snr={','.join(f'{s:.2f}' for s in args.snr)} | seed_start={args.seed_start}"
            ),
        )
    )
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
