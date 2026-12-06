"""Unit tests for Colab Experiment 1 (`scripts/colab_trace_surprise.py`)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

from fog_gym.contracts import ObservationArm
from fog_gym.runner.harness import build_balanced_schedule


def _load_exp1_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "colab_trace_surprise.py"
    spec = importlib.util.spec_from_file_location("colab_trace_surprise_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_align_token_nlls_to_line_spans_exact_shifted_math() -> None:
    mod = _load_exp1_module()
    # Text: "[RAW]\nlineA foo\nlineB bar"
    # Tokens:
    #   0: (0, 5)   "[RAW]"   (prefix, unscored)
    #   1: (6, 11)  "lineA"   -> nll=1.0
    #   2: (12, 15) "foo"     -> nll=3.0
    #   3: (16, 21) "lineB"   -> nll=2.0
    #   4: (22, 25) "bar"     -> nll=6.0
    offsets = [(0, 5), (6, 11), (12, 15), (16, 21), (22, 25)]
    shifted_nlls = [1.0, 3.0, 2.0, 6.0]
    line_spans = [(6, 15), (16, 25), (30, 40)]  # 3rd line truncated past sequence end

    aligned = mod.align_token_nlls_to_line_spans(shifted_nlls, offsets, line_spans)
    assert len(aligned) == 3
    # Line 1: mean(1.0, 3.0)=2.0, max=3.0, n_tok=2, truncated=False
    assert aligned[0][0] == pytest.approx(2.0)
    assert aligned[0][1] == pytest.approx(3.0)
    assert aligned[0][2] == 2
    assert aligned[0][3] is False
    # Line 2: mean(2.0, 6.0)=4.0, max=6.0, n_tok=2, truncated=False
    assert aligned[1][0] == pytest.approx(4.0)
    assert aligned[1][1] == pytest.approx(6.0)
    assert aligned[1][2] == 2
    assert aligned[1][3] is False
    # Line 3: truncated
    assert aligned[2] == (0.0, 0.0, 0, True)


def test_roc_auc_and_pr_auc_exact_with_ties() -> None:
    mod = _load_exp1_module()
    # Perfect separation
    assert mod.compute_roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert mod.compute_pr_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    # Inverted separation
    assert mod.compute_roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    # Complete ties -> ROC-AUC == 0.5
    assert mod.compute_roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    # Single-class guard
    assert mod.compute_roc_auc([0, 0, 0], [0.1, 0.2, 0.3]) == 0.0
    assert mod.compute_pr_auc([0, 0, 0], [0.1, 0.2, 0.3]) == 0.0


def test_mock_backend_end_to_end_and_output_entropy_comparison(tmp_path: Path) -> None:
    mod = _load_exp1_module()
    configs = build_balanced_schedule(
        num_episodes=16,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.80, 0.95),
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=3000,
    )

    # Create a tiny synthetic OpenRouter trajectories.jsonl matching seeds 3000..3015
    synth_jsonl = tmp_path / "synth_trajectories.jsonl"
    with synth_jsonl.open("w", encoding="utf-8") as fp:
        for cfg in configs:
            is_fog = cfg.regime.value == "foggy"
            steps = [
                {
                    "step_index": 1,
                    "fog_active_before": is_fog,
                    "action": {"logprobs_summary": {"entropy": 0.32 if is_fog else 0.18}},
                },
                {
                    "step_index": 2,
                    "fog_active_before": False,
                    "action": {"logprobs_summary": {"entropy": 0.15}},
                },
            ]
            fp.write(
                json.dumps(
                    {
                        "episode_summary": {
                            "config": {
                                "seed": cfg.seed,
                                "regime": cfg.regime.value,
                                "archetype": cfg.archetype.value,
                            }
                        },
                        "steps": steps,
                    }
                )
                + "\n"
            )

    out_dir = tmp_path / "exp1_out"
    report = mod.run_trace_surprise_experiment(
        configs=configs,
        backend="mock",
        compare_output_entropy_jsonl=synth_jsonl,
        output_dir=out_dir,
    )

    # 1. Artifact written and valid JSON
    report_path = out_dir / "surprise_report.json"
    assert report_path.is_file()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["backend"] == "mock"
    assert loaded["num_episodes"] == 16
    assert loaded["total_causal_lines"] > 0
    assert loaded["total_distractor_lines"] > 0
    assert loaded["truncated_lines"] == 0

    # 2. All 4 gate scorers present with expected metric structure
    gates = loaded["gates"]
    assert set(gates.keys()) == {
        "static_mean_nll",
        "static_max_nll",
        "naive_1step_delta",
        "lhopital_diff_ratio",
    }
    for g_name, gm in gates.items():
        assert 0.0 <= gm["event_roc_auc"] <= 1.0
        assert 0.0 <= gm["event_pr_auc"] <= 1.0
        assert 0.0 <= gm["clear_fpr_at_95_recall"] <= 1.0
        assert set(gm["per_archetype_recall"].keys()) == {"config", "lock", "worker", "diag"}
        assert set(gm["per_snr"].keys()) == {"0.50", "0.80", "0.95"}

    # L'Hopital differential ratio should outperform naive peak NLL on causal-vs-distractor
    assert (
        gates["lhopital_diff_ratio"]["causal_vs_distractor_roc_auc"]
        > gates["static_max_nll"]["causal_vs_distractor_roc_auc"]
    )
    assert gates["lhopital_diff_ratio"]["event_roc_auc"] >= 0.90

    # 3. Output-entropy comparison parsed cleanly
    comp = loaded["output_entropy_comparison"]
    assert comp["matched_episodes"] == 16
    assert comp["scored_steps"] == 32
    assert comp["step_roc_auc"] == pytest.approx(1.0)
    assert comp["episode_roc_auc"] == pytest.approx(1.0)

    # 4. Markdown table renders cleanly
    md = mod.format_markdown_report(loaded)
    assert "| `lhopital_diff_ratio` |" in md
    assert "A3 Output-Token Entropy Baseline" in md
