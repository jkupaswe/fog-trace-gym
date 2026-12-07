"""Unit tests for Greenfield Experiment 2.1: Decoupled Asymmetric Sensory Ears -> 4B Cortex."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from a4_memory.backend import MockA4PolicyGenerator
from a4_memory.sensor import (
    HFOnlineTraceScorer,
    MockOnlineTraceScorer,
    PositionalPrior,
    infer_model_params_billions,
)
from a4_memory.spectral import DEFAULT_SPECTRAL_FEATURES, FORBIDDEN_LENGTH_SHORTCUT_FEATURES
from fog_gym.contracts import EpisodeConfig, EpisodeRegime, FogArchetype, ObservationArm
from scripts.build_stage2b1_sft_data import ALL_RESERVED_SEEDS, verify_incremental_kv_parity
from scripts.exp21_asymmetric_ear import (
    _collect_disjoint_spectral_episodes,
    compute_offline_f3_spectral_roc,
    ear_slug,
    run_exp21_asymmetric_ear,
    select_smallest_viable_ear,
)
from scripts.run_a4_stage2a import (
    calibrate_unsupervised_prior_on_disjoint_seeds,
    run_stage2a_benchmark,
)
from scripts.train_stage2b2_rlvr_valve import train_stage2b2_rlvr_valve
from tests.test_stage2b2_preflight import (
    _BpeTrailingNewlineTokenizer,
    _FakeTorch,
    _LegacySignatureLM,
)


def test_infer_model_params_billions_and_ear_slug() -> None:
    assert infer_model_params_billions("Qwen/Qwen3-0.6B") == pytest.approx(0.6)
    assert infer_model_params_billions("Qwen/Qwen3-1.7B") == pytest.approx(1.7)
    assert infer_model_params_billions("Qwen/Qwen3-4B") == pytest.approx(4.0)
    assert infer_model_params_billions("meta-llama/Llama-3.2-1B") == pytest.approx(1.0)
    assert infer_model_params_billions("mock-online-cpu", default=4.0) == pytest.approx(4.0)

    assert ear_slug("Qwen/Qwen3-0.6B") == "qwen3_0p6b"
    assert ear_slug("Qwen/Qwen3-1.7B") == "qwen3_1p7b"


def test_decoupled_frozen_ear_and_separate_cortex_stage2a_and_rlvr(tmp_path: Path) -> None:
    """Decoupled non-PEFT frozen toy ear (vocab=48) + separate policy cortex (4B) preserves R2/R4/R6 + telemetry."""
    # Non-PEFT ear model (no `disable_adapter()` attribute) with distinct vocab_size=48
    ear_lm = _LegacySignatureLM(vocab_size=48, cache_mode="dynamic")
    assert not hasattr(ear_lm, "disable_adapter")
    ear_tok = _BpeTrailingNewlineTokenizer(vocab_size=48)

    ear_scorer = HFOnlineTraceScorer(
        model_id="Qwen/Qwen3-0.6B",
        model=ear_lm,
        tokenizer=ear_tok,
        max_seq_len=4096,
        use_incremental_kv=True,
        _torch_module=_FakeTorch,
    )
    cortex_gen = MockA4PolicyGenerator(model_name="Qwen/Qwen3-4B")

    # R6: Live incremental KV parity on disjoint seed 960 with BPE boundary merges
    kv_cfg = EpisodeConfig(
        seed=960,
        regime=EpisodeRegime.FOGGY,
        archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
        snr_noise_ratio=0.95,
        max_steps=12,
        skill_staleness_rate=0.0,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
    )
    parity = verify_incremental_kv_parity(
        ear_scorer,
        kv_cfg,
        max_abs_diff_tolerance=0.05,
        require_kv_hits=True,
    )
    assert parity["passed"] is True
    assert parity["kv_cache_hits"] > 0
    assert parity["kv_cache_crop_hits"] > 0
    assert parity["max_abs_mean_nll_diff"] < 1e-6

    # Fit disjoint prior on 960..963
    prior = calibrate_unsupervised_prior_on_disjoint_seeds(
        scorer=ear_scorer,
        seed_start=960,
        seed_end=963,
        eval_seeds=sorted(ALL_RESERVED_SEEDS),
        snr_levels=(0.50, 0.95),
    )
    prior_path = prior.save_json(tmp_path / "prior_0p6b.json")

    # Run Stage 2A eval with decoupled ear + cortex
    eval_dir = tmp_path / "eval_0p6b"
    rep = run_stage2a_benchmark(
        a4_mode="latched_trace",
        policy_backend="mock",
        model_id="Qwen/Qwen3-4B",
        sensor_model_id="Qwen/Qwen3-0.6B",
        prior_json=prior_path,
        use_incremental_kv=True,
        episodes=4,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.95),
        seed_start=3000,
        max_steps=12,
        max_seq_len=4096,
        custom_scorer=ear_scorer,
        custom_generator=cortex_gen,
        output_dir=eval_dir,
    )

    assert rep["model"] == "Qwen/Qwen3-4B"
    assert rep["sensor_model_id"] == "Qwen/Qwen3-0.6B"
    assert rep["sensor_params_b"] == pytest.approx(0.6)
    assert rep["stage2a_metrics"]["trace_filtering"]["kv_cache_hits"] > 0
    assert rep["mean_sensor_wall_seconds"] > 0.0
    assert rep["mean_policy_wall_seconds"] >= 0.0

    ta = rep["stage2a_metrics"]["token_accounting"]
    expected_4b_equiv = round(
        float(ta["policy_total_tokens"]) + float(ta["sensor_prefill_tokens"]) * (0.6 / 4.0),
        1,
    )
    assert ta["four_b_equiv_tokens"] == pytest.approx(expected_4b_equiv)
    assert rep["four_b_equiv_tokens"] == pytest.approx(expected_4b_equiv)

    summary_disk = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    manifest_disk = json.loads((eval_dir / "manifest.json").read_text(encoding="utf-8"))
    for doc in (summary_disk, manifest_disk):
        assert doc["sensor_model_id"] == "Qwen/Qwen3-0.6B"
        assert doc["sensor_params_b"] == pytest.approx(0.6)
        assert doc["four_b_equiv_tokens"] == pytest.approx(expected_4b_equiv)
        assert doc["mean_sensor_wall_seconds"] > 0.0
        assert "mean_policy_wall_seconds" in doc
        assert doc["runtime"]["mean_sensor_wall_seconds"] > 0.0

    # Verify decoupled ear wiring in label-free RLVR trainer (R5)
    rlvr_dir = tmp_path / "rlvr_0p6b"
    rlvr_metrics = train_stage2b2_rlvr_valve(
        env_mode="fog_repo",
        output_dir=rlvr_dir,
        policy_backend="mock",
        model_id="Qwen/Qwen3-4B",
        sensor_model_id="Qwen/Qwen3-0.6B",
        prior_json=prior_path,
        fog_train_range=(1000, 1003),
        fog_snr_levels=(0.50, 0.95),
        max_seq_len=4096,
        group_size=2,
        epochs=2,
        batch_episodes=2,
        ppo_epochs=2,
        custom_scorer=ear_scorer,
        custom_generator=cortex_gen,
        evaluate_unseen=False,
    )
    assert rlvr_metrics["sensor_model_id"] == "Qwen/Qwen3-0.6B"
    assert rlvr_metrics["model"] == "Qwen/Qwen3-4B"
    saved_valve = json.loads((rlvr_dir / "synaptic_valve.json").read_text(encoding="utf-8"))
    assert saved_valve["model"] == "Qwen/Qwen3-0.6B"


def test_select_smallest_viable_ear_rules() -> None:
    def _ear_rec(c_pass: float, c_fpr: float, o_pass: float, o_fpr: float, rew: float = 10.0) -> dict[str, Any]:
        return {
            "eval_canon": {"pass_overall": c_pass, "clear_fpr": c_fpr, "mean_reward_overall": rew},
            "eval_ood98": {"pass_overall": o_pass, "clear_fpr": o_fpr, "mean_reward_overall": rew},
        }

    # Both clear -> picks smallest (0.6B)
    res_both = select_smallest_viable_ear(
        {
            "Qwen/Qwen3-1.7B": _ear_rec(1.0, 0.0, 1.0, 0.0, 12.0),
            "Qwen/Qwen3-0.6B": _ear_rec(0.95, 0.0, 0.958, 0.0, 11.0),
        }
    )
    assert res_both["selected_ear_model_id"] == "Qwen/Qwen3-0.6B"
    assert res_both["cleared_gate"] is True
    assert res_both["physics_gap_note"] is None

    # 0.6B fails FPR or OOD98, 1.7B clears -> picks 1.7B
    res_mid = select_smallest_viable_ear(
        {
            "Qwen/Qwen3-0.6B": _ear_rec(0.95, 0.05, 0.917, 0.0),
            "Qwen/Qwen3-1.7B": _ear_rec(0.975, 0.0, 1.0, 0.0),
        }
    )
    assert res_mid["selected_ear_model_id"] == "Qwen/Qwen3-1.7B"
    assert res_mid["cleared_gate"] is True

    # Neither clears -> picks higher scorer and flags physics gap
    res_gap = select_smallest_viable_ear(
        {
            "Qwen/Qwen3-0.6B": _ear_rec(0.80, 0.05, 0.75, 0.0),
            "Qwen/Qwen3-1.7B": _ear_rec(0.925, 0.0, 0.917, 0.0),
        }
    )
    assert res_gap["selected_ear_model_id"] == "Qwen/Qwen3-1.7B"
    assert res_gap["cleared_gate"] is False
    assert res_gap["physics_gap_note"] is not None
    assert "PHYSICS GAP" in res_gap["physics_gap_note"]


def test_offline_f3_spectral_roc_and_r2_r3_guards() -> None:
    scorer = MockOnlineTraceScorer(model_name="Qwen/Qwen3-0.6B")
    prior = calibrate_unsupervised_prior_on_disjoint_seeds(
        scorer=scorer,
        seed_start=960,
        seed_end=965,
        eval_seeds=sorted(ALL_RESERVED_SEEDS),
        snr_levels=(0.50, 0.95),
    )
    episodes, prefill = _collect_disjoint_spectral_episodes(
        scorer=scorer,
        seed_start=1000,
        num_episodes=10,
        snr_levels=(0.50, 0.95),
        forbidden_eval_seeds=sorted(ALL_RESERVED_SEEDS),
    )
    assert prefill > 0
    gate, f3_roc = compute_offline_f3_spectral_roc(
        episodes,
        prior=prior,
        feature_names=DEFAULT_SPECTRAL_FEATURES,
        n_folds=5,
        eval_seeds_for_disjoint_check=sorted(ALL_RESERVED_SEEDS),
        model_name="Qwen/Qwen3-0.6B",
    )
    assert f3_roc["feature_set"] == "F3_no_pkmed"
    assert not set(gate.feature_names).intersection(FORBIDDEN_LENGTH_SHORTCUT_FEATURES)
    for split_key in ("cv", "full_fit"):
        m = f3_roc[split_key]
        for key in ("ev_roc_auc", "cvsd_roc_auc", "ep_roc_auc", "clear_fpr_at_100_recall"):
            assert key in m
            assert 0.0 <= float(m[key]) <= 1.0

    # R2 guard: overlapping reserved seed (5000..5199 or 3000..3039) must fail hard
    with pytest.raises(ValueError, match="overlap"):
        _collect_disjoint_spectral_episodes(
            scorer=scorer,
            seed_start=5000,
            num_episodes=2,
            forbidden_eval_seeds=sorted(ALL_RESERVED_SEEDS),
        )


def test_exp21_end_to_end_mock_checkpointing_and_r8_guards(tmp_path: Path) -> None:
    # R8 guard: refusing protected baseline output subdirs
    with pytest.raises(ValueError, match="protected"):
        run_exp21_asymmetric_ear(
            output_root=tmp_path / "stage2b2_unified",
            backend="mock",
        )
    with pytest.raises(ValueError, match="protected"):
        run_exp21_asymmetric_ear(
            output_root=tmp_path / "stage2b2_p132_fog_rlvr",
            backend="mock",
        )

    # R2 guard: overlapping scaleup reserved seeds 5000..5199
    with pytest.raises(ValueError, match="R2"):
        run_exp21_asymmetric_ear(
            output_root=tmp_path / "exp21_bad",
            backend="mock",
            spectral_seed_start=5000,
            spectral_episodes=4,
        )

    out_root = tmp_path / "stage2b2_exp21_asymmetric_ear"
    phases_completed: list[tuple[int, str]] = []

    def _on_phase(p_num: int, p_dir: Path) -> None:
        assert (p_dir / "done.marker").is_file()
        phases_completed.append((p_num, p_dir.name))

    summary = run_exp21_asymmetric_ear(
        output_root=out_root,
        backend="mock",
        cal_seed_range=(960, 963),
        spectral_seed_start=1000,
        spectral_episodes=10,
        canonical_episodes=4,
        ood_episodes=4,
        rlvr_fog_train_range=(1000, 1003),
        rlvr_fog_snr_levels=(0.50, 0.95),
        rlvr_epochs=2,
        rlvr_group_size=2,
        rlvr_batch_episodes=2,
        rlvr_ppo_epochs=2,
        benchmark_slice_episodes=2,
        on_phase_complete=_on_phase,
    )

    assert phases_completed == [
        (1, "phase1_dual_ear_screening"),
        (2, "phase2_winning_ear_rlvr"),
        (3, "phase3_matched_gpu_benchmark"),
    ]
    assert (out_root / "exp21_summary.json").is_file()
    assert (out_root / "exp21_matched_gpu_benchmark.json").is_file()

    p1 = summary["phase1"]
    assert set(p1["ears"].keys()) == {"Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"}
    for ear_id, ear_rec in p1["ears"].items():
        assert ear_rec["kv_parity"]["passed"] is True
        assert ear_rec["eval_canon"]["sensor_model_id"] == ear_id
        assert ear_rec["eval_ood98"]["sensor_model_id"] == ear_id
        assert ear_rec["f3_offline_roc"]["feature_set"] == "F3_no_pkmed"

    p3 = summary["phase3"]
    for slice_name in ("snr_095", "snr_098"):
        assert set(p3["slices"][slice_name].keys()) == {
            "p132_4b_rlvr",
            "asymmetric_qwen3_0p6b",
            "asymmetric_qwen3_1p7b",
            "baseline_a2_lora",
        }
        assert p3["slices"][slice_name]["baseline_a2_lora"]["sensor_prefill_tokens"] == 0
        assert p3["slices"][slice_name]["asymmetric_qwen3_0p6b"]["sensor_params_b"] == pytest.approx(0.6)
        assert p3["slices"][slice_name]["asymmetric_qwen3_1p7b"]["sensor_params_b"] == pytest.approx(1.7)

    # Re-running with force_rerun=False skips all 3 completed phases via done.marker
    phases_completed.clear()
    summary_cached = run_exp21_asymmetric_ear(
        output_root=out_root,
        backend="mock",
        cal_seed_range=(960, 963),
        spectral_seed_start=1000,
        spectral_episodes=10,
        canonical_episodes=4,
        ood_episodes=4,
        rlvr_fog_train_range=(1000, 1003),
        rlvr_fog_snr_levels=(0.50, 0.95),
        rlvr_epochs=2,
        rlvr_group_size=2,
        rlvr_batch_episodes=2,
        rlvr_ppo_epochs=2,
        benchmark_slice_episodes=2,
        force_rerun=False,
        on_phase_complete=_on_phase,
    )
    assert phases_completed == []
    assert summary_cached["winning_ear_model_id"] == summary["winning_ear_model_id"]
