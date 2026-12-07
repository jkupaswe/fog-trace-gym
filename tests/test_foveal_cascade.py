"""Unit tests for Greenfield Experiment 2.1b: 0.6B->4B Anchor-Cached Foveal Cascade & Striped Go Board."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

import pytest

from a4_memory.backend import MockA4PolicyGenerator
from a4_memory.confounder_stress import (
    ConfounderStressEnv,
    EVAL_UNSEEN_CONFOUNDER_SUBSYSTEMS,
    EVAL_UNSEEN_CONFOUNDER_TEMPLATES,
    TRAIN_CONFOUNDER_SUBSYSTEMS,
    TRAIN_CONFOUNDER_TEMPLATES,
    assert_confounder_banks_disjoint,
)
from a4_memory.foveal_cascade import (
    CASCADE_FEATURE_NAMES,
    FOVEAL_CROSS_SCALE_FEATURES,
    FovealCascadeSynapticValve,
    HFAnchorFovealScorer,
    MemoizedAnchorFovealScorer,
    MockAnchorFovealScorer,
    PERIPHERAL_FEATURE_NAMES,
    verify_anchor_cache_parity,
)
from a4_memory.sensor import MockOnlineTraceScorer, PositionalPrior, extract_task_block
from a4_memory.spectral import FORBIDDEN_LENGTH_SHORTCUT_FEATURES
from a4_memory.synaptic_valve import (
    TwoScaleSpectralSynapticValve,
    ValveAdamW,
    ValveDecision,
    bernoulli_log_prob,
)
from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    EpisodeConfig,
    EpisodeRegime,
    FogArchetype,
    ObservationArm,
)
from fog_gym.env import FogRepoEnv
from fog_gym.runner.harness import build_balanced_schedule
import scripts.exp21b_foveal_cascade as exp21b_mod
from scripts.exp21b_foveal_cascade import (
    _mixed_train_confounder_enabled,
    make_mixed_train_env,
    run_exp21b_foveal_cascade,
    train_foveal_cascade_rlvr,
)
from scripts.run_a4_stage2a import calibrate_unsupervised_prior_on_disjoint_seeds
from scripts.train_stage2b2_rlvr_valve import (
    GRPORollout,
    MemoizedOnlineTraceScorer,
    MemoizedPolicyGenerator,
    grpo_update_from_groups,
)
from tests.test_stage2b2_preflight import (
    _BpeTrailingNewlineTokenizer,
    _FakeTorch,
    _LegacySignatureLM,
    _TransformersV5CacheKwargLM,
)


class _PeftAdapterGuardMixin:
    """Wraps a toy causal LM with a PEFT `disable_adapter()` toggle to enforce R4."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.adapter_disabled: bool = False
        self.disable_ctx_entries: int = 0
        self.forward_with_adapter_enabled: int = 0

    @contextlib.contextmanager
    def disable_adapter(self) -> Any:
        self.disable_ctx_entries += 1
        prev = self.adapter_disabled
        self.adapter_disabled = True
        try:
            yield
        finally:
            self.adapter_disabled = prev

    def _run(self, *args: Any, **kwargs: Any) -> Any:
        if not self.adapter_disabled:
            self.forward_with_adapter_enabled += 1
            raise AssertionError("R4 violation: foveal 4B forward called without disable_adapter()!")
        return super()._run(*args, **kwargs)  # type: ignore[misc]


class _PeftLegacyLM(_PeftAdapterGuardMixin, _LegacySignatureLM):
    pass


class _PeftV5CacheLM(_PeftAdapterGuardMixin, _TransformersV5CacheKwargLM):
    pass


@pytest.mark.parametrize(
    ("cache_mode", "model_cls"),
    [
        ("dynamic", _PeftLegacyLM),
        ("v5_cache", _PeftV5CacheLM),
        ("v5_neg_crop", _PeftV5CacheLM),
    ],
)
def test_anchor_cache_dynamic_crop_multi_candidate_parity_and_r4(
    cache_mode: str,
    model_cls: Any,
) -> None:
    """Anchor-cached 4B foveal scorer achieves <=1e-4 parity across multiple candidates under R4."""
    tok = _BpeTrailingNewlineTokenizer(vocab_size=64)
    lm = model_cls(vocab_size=64, cache_mode=cache_mode)
    prior = PositionalPrior.fit_unsupervised(
        [(960, [(1.0 + 0.01 * i, False) for i in range(12)])]
    )
    foveal = HFAnchorFovealScorer(
        model_id=f"toy-4b-{cache_mode}",
        model=lm,
        tokenizer=tok,
        four_b_prior=prior,
        k_anchor=4,
        max_seq_len=4096,
        use_anchor_kv=True,
        _torch_module=_FakeTorch,
    )

    with FogRepoEnv() as env:
        cfg = EpisodeConfig(
            seed=960,
            regime=EpisodeRegime.FOGGY,
            archetype=FogArchetype.CONFIG_PRECEDENCE_INVERSION,
            snr_noise_ratio=0.80,
            max_steps=12,
            arm=ObservationArm.A2_RAW_MICRO_TRACE,
        )
        obs = env.reset(config=cfg)
        task_block = extract_task_block(obs)
        obs, *_ = env.step(
            AgentAction(command=ActionCommand.STAGE_RELEASE, horizon=ActionHorizon.MACRO_COMMIT)
        )
        lines = list(obs.raw_micro_trace)

    anchor_lines = lines[:4]
    candidate_spans = [
        [lines[4]],
        [lines[4], lines[5]],
        [lines[5], lines[6]],
        [lines[6], lines[7]],
    ]
    parity = verify_anchor_cache_parity(
        foveal,
        task_block=task_block,
        anchor_lines=anchor_lines,
        candidate_spans=candidate_spans,
        max_abs_diff_tolerance=1e-4,
        require_crop_hits=True,
    )
    assert parity["passed"] is True
    assert parity["crop_hits"] == len(candidate_spans)
    assert parity["max_abs_mean_nll_diff"] <= 1e-4
    assert parity["prefill_reduction_pct"] > 30.0
    # R4: every single forward pass ran inside disable_adapter()
    assert lm.disable_ctx_entries > 0
    assert lm.forward_with_adapter_enabled == 0
    assert foveal.disable_adapter_calls > 0

    # R3: zero length-shortcut features anywhere in peripheral or foveal schemas
    for schema in (PERIPHERAL_FEATURE_NAMES, FOVEAL_CROSS_SCALE_FEATURES, CASCADE_FEATURE_NAMES):
        assert not set(schema).intersection(FORBIDDEN_LENGTH_SHORTCUT_FEATURES)


def test_confounder_banks_disjoint_r1_verifier_invariance_and_append_only() -> None:
    """R1/R2: Train (12) & Eval (16) banks are strictly disjoint, append-only, and verifier-invariant."""
    assert_confounder_banks_disjoint()
    assert len(TRAIN_CONFOUNDER_TEMPLATES) == 12
    assert len(EVAL_UNSEEN_CONFOUNDER_TEMPLATES) == 16
    assert TRAIN_CONFOUNDER_SUBSYSTEMS.isdisjoint(EVAL_UNSEEN_CONFOUNDER_SUBSYSTEMS)

    # R2: train bank rejects eval seeds; eval bank rejects train seeds
    with ConfounderStressEnv(bank="train") as env_tr:
        with pytest.raises(ValueError, match="R2 violation"):
            env_tr.reset(
                EpisodeConfig(
                    seed=4000,
                    regime=EpisodeRegime.CLEAR,
                    archetype=FogArchetype.NONE,
                    snr_noise_ratio=0.98,
                    arm=ObservationArm.A2_RAW_MICRO_TRACE,
                )
            )
    with ConfounderStressEnv(bank="eval") as env_ev:
        with pytest.raises(ValueError, match="R2 violation"):
            env_ev.reset(
                EpisodeConfig(
                    seed=1000,
                    regime=EpisodeRegime.CLEAR,
                    archetype=FogArchetype.NONE,
                    snr_noise_ratio=0.80,
                    arm=ObservationArm.A2_RAW_MICRO_TRACE,
                )
            )

    # Balanced 50/50 mixed training confounder mask across BOTH Clear and Foggy
    sched = build_balanced_schedule(
        num_episodes=32,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.80, 0.95, 0.98),
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=1000,
    )
    clear_enabled = sum(1 for c in sched if c.regime == EpisodeRegime.CLEAR and _mixed_train_confounder_enabled(c))
    foggy_enabled = sum(1 for c in sched if c.regime == EpisodeRegime.FOGGY and _mixed_train_confounder_enabled(c))
    assert clear_enabled == 8
    assert foggy_enabled == 8

    # R1: Identical actions produce bit-identical FogRepoEnv rewards, verifier, and summary
    actions = [
        AgentAction(command=ActionCommand.STAGE_RELEASE, horizon=ActionHorizon.MACRO_COMMIT),
        AgentAction(command=ActionCommand.INSPECT_STATUS, horizon=ActionHorizon.MICRO_PROBE),
        AgentAction(command=ActionCommand.COMMIT_RELEASE, horizon=ActionHorizon.MACRO_COMMIT),
    ]
    for seed, regime, arch in (
        (4000, EpisodeRegime.CLEAR, FogArchetype.NONE),
        (4001, EpisodeRegime.FOGGY, FogArchetype.CONFIG_PRECEDENCE_INVERSION),
    ):
        cfg = EpisodeConfig(
            seed=seed,
            regime=regime,
            archetype=arch,
            snr_noise_ratio=0.80,
            max_steps=12,
            arm=ObservationArm.A2_RAW_MICRO_TRACE,
        )
        with FogRepoEnv() as raw_env, ConfounderStressEnv(bank="eval") as conf_env:
            obs_r = raw_env.reset(config=cfg)
            obs_c = conf_env.reset(config=cfg)
            prev_prefix = obs_c.raw_micro_trace
            for act in actions:
                if obs_r.done:
                    break
                obs_r, rew_r, done_r, _ = raw_env.step(act)
                obs_c, rew_c, done_c, _ = conf_env.step(act)
                assert rew_r == rew_c
                assert done_r == done_c
                # Strictly append-only prefix invariant for incremental KV caching
                assert obs_c.raw_micro_trace[: len(prev_prefix)] == prev_prefix
                prev_prefix = obs_c.raw_micro_trace
            traj_r = raw_env.export_trajectory_dict(policy_name="test")
            traj_c = conf_env.export_trajectory_dict(policy_name="test")
            assert traj_r["episode_summary"] == traj_c["episode_summary"]
            assert 16 <= conf_env.total_confounders_injected <= 24
            assert len(conf_env.confounder_line_indices) == conf_env.total_confounders_injected


def test_r5_cascade_grpo_bit_identical_under_label_and_confounder_corruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R5: Cascade RLVR weights & gradients are bit-identical under ground-truth & confounder label corruption."""
    scorer = MockOnlineTraceScorer(model_name="Qwen/Qwen3-0.6B")
    prior = calibrate_unsupervised_prior_on_disjoint_seeds(
        scorer=scorer,
        seed_start=960,
        seed_end=963,
        eval_seeds=sorted(range(3000, 3040)),
        snr_levels=(0.50, 0.95),
    )

    def _run_once(out_dir: Path) -> dict[str, Any]:
        return train_foveal_cascade_rlvr(
            output_dir=out_dir,
            periph_scorer=MemoizedOnlineTraceScorer(MockOnlineTraceScorer(model_name="Qwen/Qwen3-0.6B")),
            foveal_scorer=MemoizedAnchorFovealScorer(MockAnchorFovealScorer()),
            policy_generator=MemoizedPolicyGenerator(MockA4PolicyGenerator(model_name="Qwen/Qwen3-4B")),
            periph_prior=prior,
            env_factory=make_mixed_train_env,
            train_seed_range=(1000, 1007),
            snr_levels=(0.50, 0.80),
            group_size=4,
            epochs=2,
            batch_episodes=4,
            ppo_epochs=2,
            seed=77,
        )

    m_clean = _run_once(tmp_path / "r5_clean")

    orig_run_episode = exp21b_mod.run_episode

    def _corrupted_run_episode(env: Any, backend: Any, cfg: Any) -> dict[str, Any]:
        traj = orig_run_episode(env, backend, cfg)
        ep_sum = dict(traj["episode_summary"])
        cfg_d = dict(ep_sum.get("config", {}))
        cfg_d["regime"] = "foggy" if cfg_d.get("regime") == "clear" else "clear"
        cfg_d["archetype"] = "concurrent_worker_mutation"
        ep_sum["config"] = cfg_d
        ep_sum["episode_confusion_cell"] = "FP"
        corrupted_steps = []
        for st in traj.get("steps", ()):
            st_c = dict(st)
            st_c["is_causal"] = not bool(st_c.get("is_causal", False))
            st_c["is_distractor"] = not bool(st_c.get("is_distractor", False))
            st_c["is_confounder"] = True
            corrupted_steps.append(st_c)
        return {**traj, "episode_summary": ep_sum, "steps": corrupted_steps}

    monkeypatch.setattr(exp21b_mod, "run_episode", _corrupted_run_episode)
    m_corrupt = _run_once(tmp_path / "r5_corrupt")

    g_clean = json.loads((tmp_path / "r5_clean" / "foveal_cascade_gate.json").read_text(encoding="utf-8"))
    g_corrupt = json.loads((tmp_path / "r5_corrupt" / "foveal_cascade_gate.json").read_text(encoding="utf-8"))
    assert g_clean == g_corrupt
    assert [e["mean_grad_norm"] for e in m_clean["epochs"]] == [
        e["mean_grad_norm"] for e in m_corrupt["epochs"]
    ]
    assert [e["det_obj"] for e in m_clean["epochs"]] == [
        e["det_obj"] for e in m_corrupt["epochs"]
    ]
    assert [e["effective_lambda_zoom"] for e in m_clean["epochs"]] == [
        e["effective_lambda_zoom"] for e in m_corrupt["epochs"]
    ]


def test_calibration_addendum_balanced_denom_and_unconditional_entropy_floor() -> None:
    """Verify Calibration Addendum #1 (`max(lines, 100)`) and #2 (unconditional `min_entropy=0.08`)."""
    # 1. Unconditional entropy boost fires even at obs_pass_rate=0.98 (>= 0.85)
    v = TwoScaleSpectralSynapticValve.create_random(seed=11, init_bias=(-6.0, 0.0, -1.0))
    opt = ValveAdamW(v, lr=1e-2)
    z0 = v.forward_logits([0.0] * 14)[0]
    dec = ValveDecision(
        raw_features=(0.0,) * 14,
        head_index=0,
        action=0,
        old_logit=z0,
        old_prob=0.0025,
        old_log_prob=bernoulli_log_prob(z0, 0),
    )
    grp = [
        GRPORollout(
            reward=12.0,
            decisions=(dec,),
            retention_rate=0.0,
            env_reward=12.0,
            passed=True,
            balanced_retention=0.0,
            total_lines_seen=10,
        )
        for _ in range(4)
    ]
    upd = grpo_update_from_groups(
        v,
        opt,
        [grp],
        beta_ent=0.03,
        lambda_ret_rb=0.0,
        min_entropy=0.08,
        obs_pass_rate=0.98,
        entropy_pass_cutoff=None,
    )
    assert upd["entropy_boost_active"] == 1.0
    assert upd["effective_beta_ent"] == pytest.approx(0.09)

    # 2. Length-balanced denominator max(10, 100) makes short-episode RB gradient 10x gentler than min_ret_denom=1
    v_short_unbal = TwoScaleSpectralSynapticValve.create_random(seed=19, init_bias=(0.0, 0.0, -1.0))
    v_short_bal = v_short_unbal.clone()
    z_m = v_short_unbal.forward_logits([0.0] * 14)[0]
    ten_decs = tuple(
        ValveDecision(
            raw_features=(0.0,) * 14,
            head_index=0,
            action=0,
            old_logit=z_m,
            old_prob=0.5,
            old_log_prob=bernoulli_log_prob(z_m, 0),
            line_index=i,
        )
        for i in range(10)
    )
    grp10 = [
        GRPORollout(
            reward=10.0,
            decisions=ten_decs,
            retention_rate=0.0,
            env_reward=10.0,
            passed=True,
            balanced_retention=0.0,
            total_lines_seen=10,
        )
        for _ in range(4)
    ]
    u_unbal = grpo_update_from_groups(
        v_short_unbal,
        ValveAdamW(v_short_unbal, lr=5e-3),
        [grp10],
        beta_ent=0.0,
        lambda_ret_rb=2.0,
        min_ret_denom=1,
        ppo_epochs=1,
    )
    u_bal = grpo_update_from_groups(
        v_short_bal,
        ValveAdamW(v_short_bal, lr=5e-3),
        [grp10],
        beta_ent=0.0,
        lambda_ret_rb=2.0,
        min_ret_denom=100,
        ppo_epochs=1,
    )
    assert u_unbal["mean_grad_norm"] == pytest.approx(10.0 * u_bal["mean_grad_norm"], rel=1e-4)


def test_exp21b_end_to_end_mock_three_phases_physics_and_resume(tmp_path: Path) -> None:
    """End-to-end 3-phase Exp 2.1b mock run verifies checkpoints, Split C confounders, physics probe & R8."""
    for bad in ("stage2b2_unified", "stage2b2_p132_fog_rlvr", "stage2b2_exp21_asymmetric_ear"):
        with pytest.raises(ValueError, match="protected"):
            run_exp21b_foveal_cascade(output_root=tmp_path / bad, backend="mock")

    out_root = tmp_path / "stage2b2_exp21b_foveal_cascade"
    completed: list[tuple[int, str]] = []

    def _on_phase(p_num: int, p_dir: Path) -> None:
        assert (p_dir / "done.marker").is_file()
        completed.append((p_num, p_dir.name))

    summary = run_exp21b_foveal_cascade(
        output_root=out_root,
        backend="mock",
        train_seed_range=(1000, 1003),
        train_snr_levels=(0.50, 0.80),
        rlvr_epochs=2,
        rlvr_group_size=2,
        rlvr_batch_episodes=2,
        rlvr_ppo_epochs=2,
        canonical_episodes=4,
        ood_episodes=4,
        benchmark_slice_episodes=2,
        on_phase_complete=_on_phase,
    )

    assert completed == [
        (1, "phase1_cascade_rlvr"),
        (2, "phase2_three_split_matrix"),
        (3, "phase3_matched_gpu_benchmark"),
    ]
    assert (out_root / "exp21b_summary.json").is_file()
    assert (out_root / "exp21b_matched_gpu_benchmark.json").is_file()

    # Check Phase 1 cascade valve size (~1.4k params)
    p1 = summary["phase1"]
    assert 1000 <= p1["cascade_rlvr"]["num_parameters"] <= 2000

    # Check Phase 2 epistemic physics probe & 3-split 5-arm matrix
    p2 = summary["phase2"]
    phys = p2["epistemic_physics_split_c"]
    for reg_key in ("white_noise_3uuid", "unseen_benign_confounder", "causal_onset_fault"):
        assert phys["regimes"][reg_key]["count"] > 0
        assert "delta_nll" in phys["regimes"][reg_key]
    assert "neg_delta_nll" in phys["causal_vs_unseen_confounder_roc_auc"]

    expected_arms = {
        "exp21b_foveal_cascade",
        "exp21b_0p6b_solo_conf",
        "exp21_0p6b_solo",
        "p132_4b_solo",
        "baseline_a2_lora",
    }
    for split_key in ("split_a_canon", "split_b_ood98", "split_c_ood98_confounders"):
        assert set(p2["splits"][split_key].keys()) == expected_arms
    c_casc = p2["splits"]["split_c_ood98_confounders"]["exp21b_foveal_cascade"]
    assert c_casc["confounders_injected"] > 0
    assert "foveal_zoom_rate" in c_casc
    assert "periph_sensor_wall_s" in c_casc
    assert "foveal_zoom_wall_s" in c_casc
    assert "policy_wall_s" in c_casc

    # Check Phase 3 resume skips cleanly
    completed.clear()
    run_exp21b_foveal_cascade(
        output_root=out_root,
        backend="mock",
        train_seed_range=(1000, 1003),
        train_snr_levels=(0.50, 0.80),
        rlvr_epochs=2,
        rlvr_group_size=2,
        rlvr_batch_episodes=2,
        rlvr_ppo_epochs=2,
        canonical_episodes=4,
        ood_episodes=4,
        benchmark_slice_episodes=2,
        force_rerun=False,
        on_phase_complete=_on_phase,
    )
    assert completed == []
