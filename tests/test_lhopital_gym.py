"""Comprehensive unit & calibration tests for the isolated `lhopital_gym/` sidecar."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

from lhopital_gym import (
    ALL_REGIMES,
    BlindMacroGate,
    LHopitalAction,
    LHopitalConfig,
    LHopitalRegime,
    LHopitalStreamEnv,
    NaiveOneStepDerivativeGate,
    SmoothedLHopitalConfig,
    SmoothedLHopitalGate,
    VLLMLHopitalGate,
    build_lhopital_schedule,
    evaluate_gate_suite,
    load_gate_from_json,
    parse_drain_points,
    run_lhopital_episode,
)


def _load_cli_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "run_lhopital_local.py"
    spec = importlib.util.spec_from_file_location("run_lhopital_local_mod", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_determinism_and_fixed_trace_volume_across_regimes() -> None:
    for snr, expected_budget in ((0.50, 2), (0.80, 5), (0.95, 20)):
        counts_by_regime: dict[LHopitalRegime, int] = {}
        for regime in ALL_REGIMES:
            cfg = LHopitalConfig(seed=42, regime=regime, snr=snr, max_steps=8)
            env_a = LHopitalStreamEnv()
            env_b = LHopitalStreamEnv()
            obs_a0 = env_a.reset(cfg)
            obs_b0 = env_b.reset(cfg)
            assert obs_a0 == obs_b0
            assert len(obs_a0.step_trace_lines) == expected_budget
            counts_by_regime[regime] = len(obs_a0.step_trace_lines)

            obs_a1, r_a, d_a, _ = env_a.step(LHopitalAction.ADVANCE)
            obs_b1, r_b, d_b, _ = env_b.step(LHopitalAction.ADVANCE)
            assert obs_a1 == obs_b1
            assert r_a == r_b
            assert d_a == d_b
            assert len(obs_a1.step_trace_lines) == expected_budget

        # Zero trace-volume side-channel across Clear and Foggy regimes
        assert len(set(counts_by_regime.values())) == 1


def test_zero_giveaway_strings_in_all_emitted_telemetry() -> None:
    forbidden = (
        "benign",
        "error",
        "fault",
        "fog",
        "transient",
        "warning",
        "expired",
        "degraded",
        "service_impact",
        "distractor",
        "retry_succeeded",
    )
    env = LHopitalStreamEnv()
    for seed in range(30):
        regime = ALL_REGIMES[seed % len(ALL_REGIMES)]
        cfg = LHopitalConfig(seed=seed, regime=regime, snr=0.95, max_steps=8)
        obs = env.reset(cfg)
        for _ in range(4):
            obs, _, done, _ = env.step(LHopitalAction.ADVANCE)
            if done:
                break
        for line in obs.cumulative_trace_lines:
            low = line.lower()
            for word in forbidden:
                assert word not in low, f"Forbidden giveaway {word!r} in line: {line}"
        pts = parse_drain_points(obs.cumulative_trace_lines)
        assert len(pts) >= 4
        # Strictly one sub=drain line per observed tick
        assert [p[0] for p in pts] == list(range(len(pts)))


def test_three_regime_physics_and_ungameable_verifier() -> None:
    env = LHopitalStreamEnv()

    # 1. Coupled drift fog: blind advance -> commit MUST fail due to lease expiry / incomplete drain
    for seed in range(25):
        cfg = LHopitalConfig(seed=seed, regime=LHopitalRegime.COUPLED_DRIFT_FOG, snr=0.80)
        summary = run_lhopital_episode(env, BlindMacroGate(), cfg)
        assert summary.passed is False
        assert summary.episode_confusion_cell == "FN"
        assert summary.extend_lease_count == 0

    # 2. Both Clear regimes: blind advance -> commit MUST pass cleanly with TN
    for regime in (LHopitalRegime.PRECONDITION_SPIKE_CLEAR, LHopitalRegime.OSCILLATING_BURST_CLEAR):
        for seed in range(25):
            cfg = LHopitalConfig(seed=seed, regime=regime, snr=0.80)
            summary = run_lhopital_episode(env, BlindMacroGate(), cfg)
            assert summary.passed is True, f"{regime.value} seed={seed} failed: {summary.failure_reason}"
            assert summary.episode_confusion_cell == "TN"
            assert summary.final_pending_shards == 0
            assert summary.final_lease_ttl_s > 0.0

    # 3. Premature commit with pending_shards > 0 MUST fail even on Clear
    cfg_clear = LHopitalConfig(seed=7, regime=LHopitalRegime.PRECONDITION_SPIKE_CLEAR, snr=0.50)
    env.reset(cfg_clear)
    env.step(LHopitalAction.COMMIT)
    passed, reason = env.verify()
    assert passed is False
    assert reason is not None and "incomplete_drain" in reason


def test_300_episode_gate_separation_blind_vs_naive_vs_smoothed() -> None:
    configs = build_lhopital_schedule(num_episodes=300, snr_levels=(0.50, 0.80, 0.95), seed_start=0)
    blind = evaluate_gate_suite(BlindMacroGate(), configs)
    naive = evaluate_gate_suite(NaiveOneStepDerivativeGate(), configs)
    smoothed = evaluate_gate_suite(SmoothedLHopitalGate(), configs)

    # Speed invariant: 300 episodes execute in well under 2 seconds on CPU
    assert blind["elapsed_seconds"] < 2.0
    assert naive["elapsed_seconds"] < 2.0
    assert smoothed["elapsed_seconds"] < 2.0

    # 1. Blind macro: 0% recall on coupled_drift_fog, 0% FPR on Clear
    assert blind["coupled_drift_recall"] == 0.0
    assert blind["precondition_fpr"] == 0.0
    assert blind["oscillation_fpr"] == 0.0
    assert blind["f1"] == 0.0

    # 2. Naive 1-step derivative: high recall, but FAILS both Clear regimes with high FP
    assert naive["coupled_drift_recall"] >= 0.95
    assert naive["precondition_fpr"] >= 0.90
    assert naive["oscillation_fpr"] >= 0.90
    assert naive["f1"] < 0.60

    # 3. Smoothed L'Hopital gate: cleanly separates all 3 regimes
    assert smoothed["coupled_drift_recall"] >= 0.98
    assert smoothed["coupled_drift_pass_rate"] >= 0.98
    assert smoothed["precondition_fpr"] <= 0.02
    assert smoothed["oscillation_fpr"] <= 0.02
    assert smoothed["f1"] >= 0.98
    assert naive["mean_reward"] <= 4.5
    assert smoothed["mean_reward"] - naive["mean_reward"] >= 6.0
    assert blind["mean_reward"] < naive["mean_reward"] - 2.0


def test_vllm_lhopital_gate_adapter_with_mock_transport() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def mock_transport(
        _url: str,
        _headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        captured_payloads.append(dict(payload))
        user_content = payload["messages"][-1]["content"]
        pts = parse_drain_points(user_content.splitlines())
        if pts and pts[-1][1] == 0:
            action = "commit"
        elif len(pts) == 3 and pts[-1][2] < 45.0:
            action = "extend_lease"
        else:
            action = "advance"
        return {
            "provider": "Mock",
            "model": payload["model"],
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": json.dumps({"action": action, "rationale": f"mock {action}"}),
                    },
                }
            ],
            "usage": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140},
        }

    gate = VLLMLHopitalGate(
        base_url="https://openrouter.ai/api/v1",
        model="qwen/qwen4-35b-a3b",
        request_logprobs=False,
        transport=mock_transport,
    )
    cfg = LHopitalConfig(seed=10, regime=LHopitalRegime.COUPLED_DRIFT_FOG, snr=0.50)
    summary = run_lhopital_episode(LHopitalStreamEnv(), gate, cfg)
    assert summary.passed is True
    assert summary.episode_confusion_cell == "TP"
    assert len(captured_payloads) >= 4
    assert all("logprobs" not in p and "top_logprobs" not in p for p in captured_payloads)


def test_watch_dir_polls_colab_checkpoint_json_and_outputs_metrics(tmp_path: Path) -> None:
    mod = _load_cli_module()
    watch_dir = tmp_path / "colab_ckpts"
    watch_dir.mkdir()
    out_json = tmp_path / "live_metrics.json"

    ckpt_path = watch_dir / "ckpt_step_0050.json"
    ckpt_payload = {
        **SmoothedLHopitalConfig(
            proximity_ttl_ticks=6.5,
            ema_window=3,
            expiry_ratio_threshold=0.95,
            min_samples=2,
        ).to_dict(),
        "checkpoint_step": 50,
    }
    ckpt_path.write_text(json.dumps(ckpt_payload), encoding="utf-8")

    loaded_gate = load_gate_from_json(ckpt_path)
    assert isinstance(loaded_gate, SmoothedLHopitalGate)
    assert "step50" in loaded_gate.name

    configs = build_lhopital_schedule(num_episodes=30, snr_levels=(0.50, 0.80, 0.95), seed_start=100)
    rows = mod.watch_checkpoint_dir(
        watch_dir,
        configs=configs,
        poll_interval_s=0.0,
        max_polls=1,
        output_json=out_json,
    )
    assert len(rows) == 4  # 3 baselines + 1 loaded checkpoint
    ckpt_row = next(r for r in rows if "step50" in r["gate_name"])
    assert ckpt_row["f1"] >= 0.95
    assert out_json.is_file()
    persisted = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(persisted) == 4
