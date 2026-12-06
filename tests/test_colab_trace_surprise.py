"""Unit tests for Colab Experiment 1 (`scripts/colab_trace_surprise.py`)."""

from __future__ import annotations

import importlib.util
import json
import math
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
    # Line 1: mean(1.0, 3.0)=2.0, max=3.0, n_tok=2, truncated=False, token_nlls=(1.0, 3.0)
    assert aligned[0][0] == pytest.approx(2.0)
    assert aligned[0][1] == pytest.approx(3.0)
    assert aligned[0][2] == 2
    assert aligned[0][3] is False
    assert aligned[0][4] == pytest.approx((1.0, 3.0))
    # Line 2: mean(2.0, 6.0)=4.0, max=6.0, n_tok=2, truncated=False, token_nlls=(2.0, 6.0)
    assert aligned[1][0] == pytest.approx(4.0)
    assert aligned[1][1] == pytest.approx(6.0)
    assert aligned[1][2] == 2
    assert aligned[1][3] is False
    assert aligned[1][4] == pytest.approx((2.0, 6.0))
    # Line 3: truncated
    assert aligned[2] == (0.0, 0.0, 0, True, ())


def test_align_special_zero_offsets_and_cross_newline_bpe_tokens() -> None:
    mod = _load_exp1_module()
    # Simulated Qwen/BPE text:
    #   "[H]\nline0 foo\nline1 bar\nline2 baz"
    #    0123 456789012 3 456789012 3 456789012
    # Line spans (excluding '\n' at 3, 13, 23):
    #   line0: (4, 13)   "line0 foo"
    #   line1: (14, 23)  "line1 bar"
    #   line2: (24, 33)  "line2 baz"
    offsets = [
        (0, 0),    # BOS (unscored token 0)
        (0, 4),    # "[H]\n"  -> nll=9.9 (header, excluded from line0)
        (4, 9),    # "line0" -> nll=1.0
        (0, 0),    # mid special token -> nll=99.0 (must be ignored!)
        (9, 14),   # " foo\n" -> nll=3.0 (line0 only, must NOT leak into line1)
        (13, 14),  # "\n"    -> nll=88.0 (pure separator, excluded from line0 & line1)
        (13, 19),  # "\nline1" -> nll=2.0 (line1 only, must NOT leak into line0)
        (19, 23),  # " bar"  -> nll=4.0
        (21, 27),  # "ar\nlin" -> nll=6.0 (overlaps BOTH line1 and line2)
        (27, 33),  # "e2 baz" -> nll=2.0
        (0, 0),    # EOS -> nll=77.0 (must be ignored!)
    ]
    shifted_nlls = [9.9, 1.0, 99.0, 3.0, 88.0, 2.0, 4.0, 6.0, 2.0, 77.0]
    line_spans = [(4, 13), (14, 23), (24, 33)]

    aligned = mod.align_token_nlls_to_line_spans(shifted_nlls, offsets, line_spans)
    assert len(aligned) == 3
    # line0 gets (4,9)=1.0 and (9,14)=3.0 only -> mean=2.0, max=3.0, n=2
    assert aligned[0][0] == pytest.approx(2.0)
    assert aligned[0][1] == pytest.approx(3.0)
    assert aligned[0][2] == 2
    assert aligned[0][3] is False
    assert aligned[0][4] == pytest.approx((1.0, 3.0))
    # line1 gets (13,19)=2.0, (19,23)=4.0, (21,27)=6.0 -> mean=4.0, max=6.0, n=3
    assert aligned[1][0] == pytest.approx(4.0)
    assert aligned[1][1] == pytest.approx(6.0)
    assert aligned[1][2] == 3
    assert aligned[1][3] is False
    assert aligned[1][4] == pytest.approx((2.0, 4.0, 6.0))
    # line2 gets (21,27)=6.0 and (27,33)=2.0 -> mean=4.0, max=6.0, n=2
    assert aligned[2][0] == pytest.approx(4.0)
    assert aligned[2][1] == pytest.approx(6.0)
    assert aligned[2][2] == 2
    assert aligned[2][3] is False
    assert aligned[2][4] == pytest.approx((6.0, 2.0))


def test_align_partial_and_full_line_truncation() -> None:
    mod = _load_exp1_module()
    # Suppose max_seq_len clipped mid-way through line 1 (last covered char = 20 < line1_end=25)
    offsets = [(0, 5), (6, 11), (12, 15), (16, 20)]
    shifted_nlls = [1.0, 3.0, 5.0]
    line_spans = [(6, 15), (16, 25), (26, 35)]

    aligned = mod.align_token_nlls_to_line_spans(
        shifted_nlls,
        offsets,
        line_spans,
        seq_truncated=True,
    )
    # line0 completely covered (15 <= 20)
    assert aligned[0][0] == pytest.approx(2.0)
    assert aligned[0][3] is False
    assert aligned[0][4] == pytest.approx((1.0, 3.0))
    # line1 partially clipped (25 > 20) -> must be marked truncated rather than partially scored
    assert aligned[1] == (0.0, 0.0, 0, True, ())
    # line2 fully clipped (35 > 20) -> marked truncated
    assert aligned[2] == (0.0, 0.0, 0, True, ())


def test_task_prefix_conditioning_and_line0_shifted_alignment() -> None:
    mod = _load_exp1_module()
    configs = build_balanced_schedule(
        num_episodes=8,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.80, 0.95),
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=3000,
    )
    cfg3001 = next(c for c in configs if c.seed == 3001)
    rollout = mod.generate_episode_trace_rollout(cfg3001)

    # 1. [TASK] block appears strictly ahead of [RAW_MICRO_TRACE] with all target fields
    task_pos = rollout.full_text.find("[TASK]\n")
    trace_pos = rollout.full_text.find("[RAW_MICRO_TRACE]\n")
    assert task_pos == 0
    assert trace_pos > task_pos
    task_section = rollout.full_text[:trace_pos]
    for field in ("service:", "target_version:", "target_profile:", "target_checksum:", "instructions:"):
        assert field in task_section

    # 2. Every TraceLineSample span aligns strictly to [RAW_MICRO_TRACE] lines (never [TASK] lines)
    trace_body_start = trace_pos + len("[RAW_MICRO_TRACE]\n")
    assert len(rollout.lines) > 0
    assert rollout.lines[0].char_start == trace_body_start
    for ln in rollout.lines:
        assert ln.char_start >= trace_body_start
        assert rollout.full_text[ln.char_start : ln.char_end] == ln.text
        assert not ln.text.startswith("[TASK]")
        assert not ln.text.startswith("target_profile:")

    # 3. Shifted token alignment scores 100% of line 0 tokens cleanly because [TASK] precedes it
    scored = mod.MockTraceNLLScorer().score_episode_with_meta(rollout)
    assert scored.seq_truncated is False
    line0 = scored.lines[0]
    expected_line0_toks = len(list(mod._TOKEN_SPAN_RE.finditer(rollout.lines[0].text)))
    assert line0.truncated is False
    assert line0.num_tokens == expected_line0_toks
    assert len(line0.token_nlls) == expected_line0_toks
    assert line0.mean_nll == pytest.approx(sum(line0.token_nlls) / len(line0.token_nlls))


def test_gates_zero_leakage_strict_causality_and_small_denom_stability() -> None:
    mod = _load_exp1_module()

    def _make_line(
        idx: int,
        mean_nll: float,
        max_nll: float,
        *,
        subsystem: str,
        step_index: int,
        is_causal: bool,
        is_distractor: bool,
        archetype: str = "lock_expiration_silent_fail",
        regime: str = "foggy",
        truncated: bool = False,
    ):
        sample = mod.TraceLineSample(
            episode_seed=123,
            regime=regime,
            archetype=archetype,
            snr=0.80,
            step_index=step_index,
            seq=idx,
            subsystem=subsystem,
            kind="causal" if is_causal else "noise",
            is_causal=is_causal,
            is_distractor=is_distractor,
            text=f"line-{idx}",
            char_start=idx * 10,
            char_end=idx * 10 + 6,
        )
        return mod.ScoredLine(
            sample=sample,
            mean_nll=mean_nll,
            max_nll=max_nll,
            num_tokens=4 if not truncated else 0,
            truncated=truncated,
        )

    # 1. Zero-leakage metadata invariance: altering subsystem, step_index, labels, archetype,
    #    and regime must produce BIT-IDENTICAL scores for all 4 gates.
    orig_lines = [
        _make_line(0, 1.0, 2.0, subsystem="heartbeat", step_index=0, is_causal=False, is_distractor=False),
        _make_line(1, 1.0, 2.1, subsystem="metrics", step_index=0, is_causal=False, is_distractor=False),
        _make_line(2, 1.0, 1.9, subsystem="heartbeat", step_index=1, is_causal=False, is_distractor=False),
        _make_line(3, 1.0, 2.0, subsystem="runtime", step_index=1, is_causal=False, is_distractor=False),
        _make_line(4, 3.0, 4.5, subsystem="lock", step_index=2, is_causal=True, is_distractor=False),
        _make_line(5, 1.5, 5.2, subsystem="heartbeat", step_index=2, is_causal=False, is_distractor=True),
    ]
    scrubbed_lines = [
        _make_line(
            i,
            sl.mean_nll,
            sl.max_nll,
            subsystem="anon",
            step_index=0,
            is_causal=not sl.sample.is_causal,
            is_distractor=not sl.sample.is_distractor,
            archetype="none",
            regime="clear",
        )
        for i, sl in enumerate(orig_lines)
    ]
    scores_orig = mod.compute_gate_scores_for_episode(orig_lines)
    scores_scrubbed = mod.compute_gate_scores_for_episode(scrubbed_lines)
    assert scores_orig == scores_scrubbed

    # 2. Strict online causality: mutating future lines j > k must NOT alter scores at 0..k.
    mutated_future = list(orig_lines)
    mutated_future[5] = _make_line(
        5, 99.0, 150.0, subsystem="anon", step_index=9, is_causal=True, is_distractor=False
    )
    scores_future_mut = mod.compute_gate_scores_for_episode(mutated_future)
    for g_name in scores_orig:
        assert scores_orig[g_name][:5] == scores_future_mut[g_name][:5]

    # 3. Cold-start honesty & L2 denominator regularization on zero-variance prefix [1.0, 1.0, 1.0, 1.0]:
    assert scores_orig["naive_1step_delta"][0] == 0.0
    assert scores_orig["lhopital_diff_ratio"][0] == 0.0
    assert math.isfinite(scores_orig["lhopital_diff_ratio"][4])
    assert scores_orig["lhopital_diff_ratio"][4] == pytest.approx(4.0)


def test_roc_auc_and_pr_auc_exact_with_ties() -> None:
    mod = _load_exp1_module()
    assert mod.compute_roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert mod.compute_pr_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    assert mod.compute_roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)
    assert mod.compute_roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)
    assert mod.compute_roc_auc([0, 0, 0], [0.1, 0.2, 0.3]) == 0.0
    assert mod.compute_pr_auc([0, 0, 0], [0.1, 0.2, 0.3]) == 0.0


def test_mock_backend_scored_lines_export_and_jsonl_replay_parity(tmp_path: Path) -> None:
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
    mock_report = mod.run_trace_surprise_experiment(
        configs=configs,
        backend="mock",
        compare_output_entropy_jsonl=synth_jsonl,
        output_dir=out_dir,
    )

    # 1. Both surprise_report.json and scored_lines.jsonl written cleanly
    report_path = out_dir / "surprise_report.json"
    scored_path = out_dir / "scored_lines.jsonl"
    assert report_path.is_file()
    assert scored_path.is_file()

    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    assert loaded["backend"] == "mock"
    assert loaded["num_episodes"] == 16
    assert loaded["max_seq_len"] == 8192
    assert loaded["max_episode_chars"] > 0
    assert loaded["max_episode_tokens"] > 0
    assert loaded["total_causal_lines"] > 0
    assert loaded["total_distractor_lines"] > 0
    assert loaded["truncated_episodes"] == 0
    assert loaded["truncated_lines"] == 0
    assert loaded["truncated_causal_lines"] == 0

    # Verify scored_lines.jsonl schema & non-empty token_nlls per line
    ep_rows = [json.loads(ln) for ln in scored_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(ep_rows) == 16
    required_ep_keys = {
        "seed",
        "regime",
        "archetype",
        "snr_noise_ratio",
        "backend",
        "model",
        "max_seq_len",
        "seq_truncated",
        "episode_chars",
        "episode_tokens",
        "lines",
    }
    required_line_keys = {
        "step_index",
        "subsystem",
        "kind",
        "is_causal",
        "is_distractor",
        "text",
        "mean_nll",
        "max_nll",
        "num_tokens",
        "truncated",
        "token_nlls",
    }
    for row in ep_rows:
        assert required_ep_keys.issubset(row.keys())
        assert len(row["lines"]) > 0
        for ln in row["lines"]:
            assert required_line_keys.issubset(ln.keys())
            assert ln["truncated"] is False
            assert len(ln["token_nlls"]) == ln["num_tokens"]
            assert ln["num_tokens"] > 0

    # 2. Offline CPU replay via `--backend jsonl --scored-jsonl` produces exact metric parity
    replay_dir = tmp_path / "exp1_replay"
    rc = mod.main(
        [
            "--backend",
            "jsonl",
            "--scored-jsonl",
            str(scored_path),
            "--compare-output-entropy-jsonl",
            str(synth_jsonl),
            "--output-dir",
            str(replay_dir),
        ]
    )
    assert rc == 0
    replay_loaded = json.loads((replay_dir / "surprise_report.json").read_text(encoding="utf-8"))
    assert replay_loaded["backend"] == "jsonl"
    assert replay_loaded["source_backend"] == "mock"
    assert replay_loaded["model"] == "mock-cpu"
    assert replay_loaded["num_episodes"] == 16
    assert replay_loaded["total_trace_lines"] == loaded["total_trace_lines"]
    assert replay_loaded["max_episode_chars"] == loaded["max_episode_chars"]
    assert replay_loaded["max_episode_tokens"] == loaded["max_episode_tokens"]
    assert replay_loaded["gates"] == loaded["gates"]
    assert replay_loaded["output_entropy_comparison"] == loaded["output_entropy_comparison"]
    # Replay should not needlessly overwrite/duplicate scored_lines.jsonl in replay_dir
    assert not (replay_dir / "scored_lines.jsonl").exists()

    # 3. Markdown table renders cleanly
    md = mod.format_markdown_report(mock_report)
    assert "| `lhopital_diff_ratio` |" in md
    assert "A3 Output-Token Entropy Baseline" in md
    assert "WARNING:" not in md

    # 4. Tight max_seq_len triggers explicit truncation logging & Markdown warning
    trunc_report = mod.run_trace_surprise_experiment(
        configs=configs[:4],
        backend="mock",
        max_seq_len=80,
    )
    assert trunc_report["truncated_episodes"] > 0
    assert trunc_report["truncated_lines"] > 0
    trunc_md = mod.format_markdown_report(trunc_report)
    assert "WARNING:" in trunc_md
