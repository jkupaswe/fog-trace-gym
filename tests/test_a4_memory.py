"""Unit, anti-leakage, causality, latch, and end-to-end CPU smoke tests for Stage 2A."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from fog_gym.contracts import (
    ActionCommand,
    ActionHorizon,
    AgentAction,
    EpisodeConfig,
    EpisodeRegime,
    FogArchetype,
    ObservationArm,
    ObservationView,
    TaskPrompt,
)
from fog_gym.env import FogRepoEnv
from fog_gym.runner.harness import build_balanced_schedule

from a4_memory import (
    A4LatchAgentBackend,
    BaselinePolicyAgentBackend,
    HFPolicyGenerator,
    MockA4PolicyGenerator,
    MockOnlineTraceScorer,
    POSITIONAL_BUCKETS,
    PositionalPrior,
    PriorSeededLHopitalGate,
    ScoredTraceLine,
    UnsupervisedLOOPriorProvider,
    WorkingMemoryLatch,
    bucket_for_line_index,
    build_trace_prompt_and_spans,
    extract_task_block,
    format_a4_observation_prompt,
    parse_policy_action_text,
    strip_think_blocks,
)
from scripts.colab_trace_surprise import generate_episode_trace_rollout
from scripts.run_a4_stage2a import (
    compute_sft_decision_gate,
    format_stage2a_summary,
    main as stage2a_main,
    run_stage2a_benchmark,
)


def _make_dummy_obs(
    *,
    step_index: int = 0,
    last_command: ActionCommand | None = None,
    last_exit_code: int = 0,
    turn_snapshot: str = "ready",
    raw_micro_trace: tuple[str, ...] = (),
) -> ObservationView:
    task = TaskPrompt(
        task_id="task-test-001",
        repo_name="acme-release",
        cli_name="acme-cli",
        service_name="billing-api",
        target_version="2.4.0",
        target_profile="prod-us",
        target_checksum="sha256:abc123",
        workspace_hint="/workspace/acme",
        instructions="Stage and commit the release cleanly.",
    )
    return ObservationView(
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        step_index=step_index,
        max_steps=12,
        task=task,
        last_command=last_command,
        last_exit_code=last_exit_code,
        turn_snapshot=turn_snapshot,
        raw_micro_trace=raw_micro_trace,
    )


def _make_sample_prior(cal_seeds: tuple[int, ...] = (2980, 2981, 2982)) -> PositionalPrior:
    return PositionalPrior(
        mu_pos={
            "0": 3.50,
            "1": 2.00,
            "2": 1.70,
            "3": 1.55,
            "4": 1.45,
            "5": 1.30,
            "6..15": 1.15,
            "16+": 1.05,
        },
        mad_pos={
            "0": 0.25,
            "1": 0.18,
            "2": 0.16,
            "3": 0.15,
            "4": 0.14,
            "5": 0.14,
            "6..15": 0.12,
            "16+": 0.10,
        },
        bucket_counts={b: 10 for b in POSITIONAL_BUCKETS},
        calibration_seeds=cal_seeds,
        model="test-model",
        protocol="unit_test",
    )


def _write_synthetic_scored_jsonl(path: Path, *, scramble_labels: bool = False) -> Path:
    records = []
    for idx, seed in enumerate((3000, 3001, 3002, 3003, 3004, 3005)):
        n_lines = 20
        lines = []
        for li in range(n_lines):
            base = 3.4 if li == 0 else (2.0 if li == 1 else max(1.0, 1.8 - 0.04 * li))
            val = base + 0.05 * ((seed + li) % 3)
            if scramble_labels:
                regime = "foggy" if idx % 2 == 0 else "clear"
                arch = "config_precedence_inversion" if li % 2 == 0 else "none"
                is_causal = bool((li + idx) % 2 == 0)
                is_distractor = not is_causal
                subsystem = f"scrambled_{li}"
                text = f"SCRAMBLED_TEXT_{seed}_{li}"
            else:
                regime = "clear" if idx % 2 == 0 else "foggy"
                arch = "none" if regime == "clear" else "lock_expiration_silent_fail"
                is_causal = regime == "foggy" and li == 3
                is_distractor = li == 5
                subsystem = "heartbeat"
                text = f"ts={li} seq={li} step=0 id=e{li} sub=heartbeat ok=true"
            lines.append(
                {
                    "step_index": li // 5 if not scramble_labels else 99,
                    "subsystem": subsystem,
                    "kind": "HEARTBEAT",
                    "is_causal": is_causal,
                    "is_distractor": is_distractor,
                    "text": text,
                    "mean_nll": val,
                    "max_nll": val + 2.0,
                    "num_tokens": 12,
                    "truncated": False,
                }
            )
        records.append(
            {
                "seed": seed,
                "regime": regime,
                "archetype": arch,
                "snr_noise_ratio": 0.80,
                "backend": "mock",
                "model": "test-synth",
                "max_seq_len": 8192,
                "seq_truncated": False,
                "episode_chars": 1000,
                "episode_tokens": 250,
                "lines": lines,
            }
        )
    with path.open("w", encoding="utf-8") as fp:
        for rec in records:
            fp.write(json.dumps(rec, sort_keys=True) + "\n")
    return path


# ---------------------------------------------------------------------------
# 1. Zero Leakage, Out-of-Sample PositionalPrior, & Causal PriorSeededLHopitalGate
# ---------------------------------------------------------------------------


def test_bucket_mapping_and_validation() -> None:
    assert bucket_for_line_index(0) == "0"
    assert bucket_for_line_index(1) == "1"
    assert bucket_for_line_index(5) == "5"
    assert bucket_for_line_index(6) == "6..15"
    assert bucket_for_line_index(15) == "6..15"
    assert bucket_for_line_index(16) == "16+"
    assert bucket_for_line_index(999) == "16+"
    with pytest.raises(ValueError):
        bucket_for_line_index(-1)
    with pytest.raises(ValueError):
        bucket_for_line_index(True)  # type: ignore[arg-type]


def test_positional_prior_zero_leakage_label_invariance_and_loo_disjointness(tmp_path: Path) -> None:
    clean_jsonl = _write_synthetic_scored_jsonl(tmp_path / "clean.jsonl", scramble_labels=False)
    scrambled_jsonl = _write_synthetic_scored_jsonl(tmp_path / "scrambled.jsonl", scramble_labels=True)

    prov_clean = UnsupervisedLOOPriorProvider(clean_jsonl)
    prov_scrambled = UnsupervisedLOOPriorProvider(scrambled_jsonl)

    for eval_seed in (3000, 3001, 3002, 3005):
        p1 = prov_clean.prior_for_eval_seed(eval_seed)
        p2 = prov_scrambled.prior_for_eval_seed(eval_seed)

        # Bit-identical unsupervised prior regardless of regime/archetype/causal/text labels
        assert p1.mu_pos == p2.mu_pos
        assert p1.mad_pos == p2.mad_pos
        assert p1.bucket_counts == p2.bucket_counts

        # Strict leave-one-out disjointness
        assert eval_seed not in p1.calibration_seeds
        p1.assert_disjoint_from((eval_seed,))
        with pytest.raises(ValueError, match="Out-of-sample prior violation"):
            p1.assert_disjoint_from(p1.calibration_seeds[:1])

    # JSON round-trip fidelity
    saved = tmp_path / "positional_prior.json"
    p_ref = prov_clean.prior_for_eval_seed(3000)
    p_ref.save_json(saved)
    loaded = PositionalPrior.load_json(saved)
    assert loaded == p_ref


def test_positional_prior_ignores_truncated_lines_and_rejects_eval_overlap() -> None:
    streams = [
        (2980, [(3.0, False), (2.0, False), (999.0, True)]),
        (2981, [(3.2, False), (2.2, False), (1.8, False)]),
        (2982, [(3.4, False), (2.4, False), (1.6, False)]),
    ]
    prior = PositionalPrior.fit_unsupervised(
        streams,
        eval_seeds_for_disjoint_check=(3000, 3001),
    )
    assert math.isclose(prior.mu_pos["0"], 3.2, abs_tol=1e-9)
    assert math.isclose(prior.mu_pos["1"], 2.2, abs_tol=1e-9)
    assert math.isclose(prior.mu_pos["2"], 1.7, abs_tol=1e-9)  # 999.0 truncated ignored
    assert prior.bucket_counts["2"] == 2

    with pytest.raises(ValueError, match="Out-of-sample prior violation"):
        PositionalPrior.fit_unsupervised(streams, eval_seeds_for_disjoint_check=(2981, 3000))


def test_prior_seeded_lhopital_gate_formula_causality_and_truncation_safety() -> None:
    prior = _make_sample_prior()
    gate = PriorSeededLHopitalGate(prior, eps=0.50, ema_alpha=0.20, threshold=1.65)

    # Line 0 anomaly: cold start is fixed (unlike unseeded baseline lh[0]==0.0)
    # r = 4.65 - 3.50 = 1.15; eff_mad = max(0.10, 0.25) = 0.25; denom = sqrt(0.25^2 + 0.50^2)
    lh0, latched0 = gate.score_line(4.65)
    expected_lh0 = (4.65 - 3.50) / math.sqrt(0.25**2 + 0.50**2)
    assert math.isclose(lh0, expected_lh0, rel_tol=1e-9)
    assert lh0 > 1.65
    assert latched0 is True

    # Strict causality: prefix scores are bit-identical regardless of arbitrary future suffixes
    prefix = [3.52, 2.01, 1.71, 3.10, 1.46]
    suffix_a = [1.30, 1.15, 1.05]
    suffix_b = [99.0, 0.01, 50.0]

    gate_a = PriorSeededLHopitalGate(prior, eps=0.50, ema_alpha=0.20, threshold=1.65)
    scores_a = [gate_a.score_line(v) for v in prefix + suffix_a][: len(prefix)]

    gate_b = PriorSeededLHopitalGate(prior, eps=0.50, ema_alpha=0.20, threshold=1.65)
    scores_b = [gate_b.score_line(v) for v in prefix + suffix_b][: len(prefix)]
    assert scores_a == scores_b

    # Truncation safety: truncated line returns (0.0, False) without corrupting EMA stats
    gate_t = PriorSeededLHopitalGate(prior, eps=0.50, ema_alpha=0.20, threshold=1.65)
    gate_t.score_line(3.55)
    mu_before, mad_before, idx_before = gate_t.ema_mu, gate_t.ema_mad, gate_t.line_index
    lh_trunc, lat_trunc = gate_t.score_line(999.0, truncated=True)
    assert (lh_trunc, lat_trunc) == (0.0, False)
    assert gate_t.ema_mu == mu_before
    assert gate_t.ema_mad == mad_before
    assert gate_t.line_index == idx_before + 1


def test_mock_online_trace_scorer_induction_collapse_and_truncation() -> None:
    scorer = MockOnlineTraceScorer(max_seq_len=8192)
    task_block = "[TASK]\ntask_id: t1\nservice: billing"
    line_anomaly = 'ts=1 seq=0 step=0 id=e0 sub=config precedence_active="env_first" source_layer="env"'
    line_repeat = 'ts=2 seq=1 step=1 id=e1 sub=config precedence_active="env_first" source_layer="env"'

    b0 = scorer.score_new_lines(
        task_block=task_block,
        cumulative_lines=(line_anomaly,),
        start_line_index=0,
        step_index=0,
    )
    b1 = scorer.score_new_lines(
        task_block=task_block,
        cumulative_lines=(line_anomaly, line_repeat),
        start_line_index=1,
        step_index=1,
    )
    assert len(b0.scored_lines) == 1
    assert len(b1.scored_lines) == 1
    # First onset spikes well above bucket-0 decay; verbatim repeat collapses under induction
    assert b0.scored_lines[0].mean_nll > 4.5
    assert b1.scored_lines[0].mean_nll < 0.6

    # Truncation tracking under tight sequence cap
    tight_scorer = MockOnlineTraceScorer(max_seq_len=12)
    bt = tight_scorer.score_new_lines(
        task_block=task_block,
        cumulative_lines=(line_anomaly, line_repeat),
        start_line_index=0,
        step_index=0,
    )
    assert bt.seq_truncated is True
    assert bt.truncated_lines >= 1
    assert tight_scorer.truncated_steps == 1


# ---------------------------------------------------------------------------
# 2. Persistent Rising-Edge WorkingMemoryLatch
# ---------------------------------------------------------------------------


def test_working_memory_latch_rising_edge_persistence_and_dedup() -> None:
    latch = WorkingMemoryLatch()
    anom_s0 = 'ts=1 seq=0 step=0 id=e0 sub=config precedence_active="env_first"'
    anom_s1_repeat = 'ts=2 seq=3 step=1 id=e3 sub=config precedence_active="env_first"'
    noise_s2 = "ts=3 seq=4 step=2 id=e4 sub=heartbeat ok=true"
    noise_s3 = "ts=4 seq=5 step=3 id=e5 sub=metrics cpu_pct=12.4"

    # Step 0: anomaly crosses threshold -> latches
    added0 = latch.ingest_scored_lines(
        step_index=0,
        scored_lines=(
            ScoredTraceLine(0, 0, anom_s0, mean_nll=5.2, max_nll=14.0, num_tokens=10, lh_score=2.85, latched=True),
        ),
    )
    assert len(added0) == 1
    assert latch.latched_count == 1

    # Step 1: verbatim repeat collapses via induction heads to lh=0.0 (latched=False)
    added1 = latch.ingest_scored_lines(
        step_index=1,
        scored_lines=(
            ScoredTraceLine(1, 1, anom_s1_repeat, mean_nll=0.28, max_nll=5.0, num_tokens=10, lh_score=0.0, latched=False),
        ),
    )
    assert len(added1) == 0
    assert latch.latched_count == 1
    assert latch.latched_events[0].text == anom_s0

    # Steps 2 & 3: routine noise lines do NOT evict latched event
    latch.ingest_scored_lines(
        step_index=2,
        scored_lines=(
            ScoredTraceLine(2, 2, noise_s2, mean_nll=1.1, max_nll=7.0, num_tokens=8, lh_score=0.1, latched=False),
        ),
    )
    latch.ingest_scored_lines(
        step_index=3,
        scored_lines=(
            ScoredTraceLine(3, 3, noise_s3, mean_nll=1.0, max_nll=6.0, num_tokens=8, lh_score=0.0, latched=False),
        ),
    )
    assert latch.latched_count == 1
    assert latch.latched_events[0].step_index == 0
    assert latch.total_lines_seen == 4
    assert math.isclose(latch.retention_rate, 0.25, abs_tol=1e-9)

    # Deduplication even if an identical normalized payload re-crosses threshold later
    added4 = latch.ingest_scored_lines(
        step_index=4,
        scored_lines=(
            ScoredTraceLine(4, 4, anom_s1_repeat, mean_nll=5.0, max_nll=14.0, num_tokens=10, lh_score=2.5, latched=True),
        ),
    )
    assert len(added4) == 0
    assert latch.latched_count == 1
    assert latch.total_crossings == 2


# ---------------------------------------------------------------------------
# 3. Observable Ledger Transitions & Prompt Isolation
# ---------------------------------------------------------------------------


def test_ledger_transitions_and_prompt_isolation() -> None:
    latch = WorkingMemoryLatch()
    assert latch.staged_since_last_latched_event is False
    assert latch.last_probe_tool is None
    assert latch.probed_history == ()
    assert latch.remediated_targets == ()

    # Failed stage_release must NOT flip staged flag
    latch.record_action_outcome(
        step_index=1,
        action=AgentAction(command=ActionCommand.STAGE_RELEASE, horizon=ActionHorizon.MACRO_COMMIT),
        exit_code=1,
        turn_snapshot="ERR 500",
    )
    assert latch.staged_since_last_latched_event is False

    # Successful stage_release flips staged flag to True
    latch.record_action_outcome(
        step_index=2,
        action=AgentAction(command=ActionCommand.STAGE_RELEASE, horizon=ActionHorizon.MACRO_COMMIT),
        exit_code=0,
        turn_snapshot="200 OK: staged",
    )
    assert latch.staged_since_last_latched_event is True

    # Routine unlatched noise preserves staged_since_last_latched_event == True
    latch.ingest_scored_lines(
        step_index=2,
        scored_lines=(
            ScoredTraceLine(0, 2, "ts=2 seq=0 step=2 id=e0 sub=heartbeat UNLATCHED_SENTINEL_XYZ", 1.1, 5.0, 8, lh_score=0.0, latched=False),
        ),
    )
    assert latch.staged_since_last_latched_event is True

    # New post-staging latched event resets staged_since_last_latched_event to False
    latch.ingest_scored_lines(
        step_index=3,
        scored_lines=(
            ScoredTraceLine(1, 3, 'ts=3 seq=1 step=3 id=e1 sub=worker policy_revision_changed=true', 4.9, 15.0, 9, lh_score=2.7, latched=True),
        ),
    )
    assert latch.staged_since_last_latched_event is False

    # Probe outcome updates probed_history & last_probe_tool while preserving JSON fields
    latch.record_action_outcome(
        step_index=4,
        action=AgentAction(command=ActionCommand.PROBE_WORKER, horizon=ActionHorizon.MICRO_PROBE, args={"sync": True}),
        exit_code=0,
        turn_snapshot='STDOUT:\n{"synced": true, "required_policy_tag": "pol-v9", "expected_checksum": "sha256:new"}',
    )
    assert latch.last_probe_tool == "probe_worker"
    assert len(latch.probed_history) == 1
    assert latch.probed_history_tuples[0][0] == 4
    assert latch.probed_history_tuples[0][1] == "probe_worker"
    assert '"required_policy_tag":"pol-v9"' in latch.probed_history_tuples[0][2]

    # Re-staging sets True, then remediate resets False and records target only on exit_code==0
    latch.record_action_outcome(
        step_index=5,
        action=AgentAction(command=ActionCommand.STAGE_RELEASE, horizon=ActionHorizon.MACRO_COMMIT),
        exit_code=0,
        turn_snapshot="200 OK: staged",
    )
    assert latch.staged_since_last_latched_event is True

    latch.record_action_outcome(
        step_index=6,
        action=AgentAction(
            command=ActionCommand.REMEDIATE,
            horizon=ActionHorizon.MICRO_PROBE,
            args={"target": "config", "override_flag": "bad"},
        ),
        exit_code=1,
        turn_snapshot="ERR",
    )
    assert latch.staged_since_last_latched_event is False
    assert latch.remediated_targets == ()

    latch.record_action_outcome(
        step_index=7,
        action=AgentAction(
            command=ActionCommand.REMEDIATE,
            horizon=ActionHorizon.MICRO_PROBE,
            args={"target": "config", "override_flag": "--ok"},
        ),
        exit_code=0,
        turn_snapshot="OK",
    )
    assert latch.staged_since_last_latched_event is False
    assert latch.remediated_targets == ("config",)

    # Prompt isolation: unlatched raw trace lines NEVER appear in either A4 mode
    obs = _make_dummy_obs(
        step_index=7,
        last_command=ActionCommand.REMEDIATE,
        last_exit_code=0,
        turn_snapshot="OK",
        raw_micro_trace=(
            "ts=2 seq=0 step=2 id=e0 sub=heartbeat UNLATCHED_SENTINEL_XYZ",
            'ts=3 seq=1 step=3 id=e1 sub=worker policy_revision_changed=true',
            "ts=7 seq=9 step=7 id=e9 sub=metrics NEVER_SHOW_THIS_NOISE_999",
        ),
    )

    p_latched = format_a4_observation_prompt(obs, latch, mode="latched_trace")
    p_structured = format_a4_observation_prompt(obs, latch, mode="structured_latch")

    for prompt in (p_latched, p_structured):
        assert "[RAW_MICRO_TRACE]" not in prompt
        assert "UNLATCHED_SENTINEL_XYZ" not in prompt
        assert "NEVER_SHOW_THIS_NOISE_999" not in prompt
        assert "[LATCHED_TRACE_EVENTS]" in prompt
        assert "policy_revision_changed=true" in prompt

    assert "[WORKING_MEMORY_LEDGER]" not in p_latched
    assert "[WORKING_MEMORY_LEDGER]" in p_structured
    assert "staged_since_last_latched_event: false" in p_structured
    assert "last_probe_tool: probe_worker" in p_structured
    assert "remediated_targets: config" in p_structured


# ---------------------------------------------------------------------------
# 4. End-to-End CPU Smoke Tests, Decision Gate, & Colab Notebook Checks
# ---------------------------------------------------------------------------


def test_sft_decision_gate_logic() -> None:
    pass_all = {
        FogArchetype.CONFIG_PRECEDENCE_INVERSION.value: 0.40,
        FogArchetype.LOCK_EXPIRATION_SILENT_FAIL.value: 0.20,
        FogArchetype.CONCURRENT_WORKER_MUTATION.value: 0.60,
        FogArchetype.MISLEADING_TRUNCATED_ERROR.value: 0.80,
    }
    res_skip = compute_sft_decision_gate(pass_all, min_arch_pass_rate=0.20)
    assert res_skip["decision"] == "SKIP_SFT_GO_PURE_GRPO"
    assert res_skip["failing_archetypes"] == []
    assert math.isclose(res_skip["observed_min_archetype_pass_rate"], 0.20, abs_tol=1e-9)

    fail_one = dict(pass_all)
    fail_one[FogArchetype.CONCURRENT_WORKER_MUTATION.value] = 0.0
    res_sft = compute_sft_decision_gate(fail_one, min_arch_pass_rate=0.20)
    assert res_sft["decision"] == "RUN_ORACLE_SFT_WARMSTART"
    assert res_sft["failing_archetypes"] == [FogArchetype.CONCURRENT_WORKER_MUTATION.value]


@pytest.mark.parametrize("a4_mode", ("latched_trace", "structured_latch"))
def test_stage2a_end_to_end_mock_smoke(tmp_path: Path, a4_mode: str) -> None:
    out_dir = tmp_path / f"run_{a4_mode}"
    report = run_stage2a_benchmark(
        a4_mode=a4_mode,
        policy_backend="mock",
        episodes=8,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.80, 0.95),
        seed_start=3000,
        max_steps=12,
        threshold=1.65,
        calibrate_disjoint_seeds=(2980, 2987),
        output_dir=out_dir,
    )

    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "trajectories.jsonl").is_file()
    assert (out_dir / "manifest.json").is_file()
    assert (out_dir / "positional_prior.json").is_file()

    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    traj_lines = (out_dir / "trajectories.jsonl").read_text(encoding="utf-8").strip().splitlines()

    assert len(traj_lines) == 8
    assert manifest["a4_mode"] == a4_mode
    assert manifest["env_arm"] == ObservationArm.A2_RAW_MICRO_TRACE.value
    assert manifest["num_episodes"] == 8
    assert manifest["contracts_sha256"] == summary["contracts_sha256"]

    tf = summary["stage2a_metrics"]["trace_filtering"]
    tc = summary["stage2a_metrics"]["token_compression"]
    gate = summary["sft_decision_gate"]

    assert tf["truncated_steps"] == 0
    assert tf["total_lines_seen"] > 0
    assert 0.0 < tf["trace_line_retention_rate"] < 0.50
    assert tc["total_tokens"] > 0
    assert tc["vs_a2_low_ratio"] < 0.60  # Significant compression vs Phase 1 A2
    assert gate["decision"] in ("SKIP_SFT_GO_PURE_GRPO", "RUN_ORACLE_SFT_WARMSTART")
    # 8 balanced episodes cover all 4 archetypes (1 each) + 4 Clear; mock should solve >= 75%
    assert summary["pass_rates"]["overall"] >= 0.75
    assert summary["pass_rates"]["clear"] == 1.0


def test_stage2a_cli_loo_jsonl_and_disjoint_overlap_guard(tmp_path: Path) -> None:
    # Overlapping disjoint calibration range must fail fast
    with pytest.raises(ValueError, match="overlaps eval seeds"):
        run_stage2a_benchmark(
            a4_mode="latched_trace",
            policy_backend="mock",
            episodes=4,
            seed_start=3000,
            calibrate_disjoint_seeds=(2998, 3001),
        )

    # CLI execution with strict LOO JSONL
    synth_jsonl = _write_synthetic_scored_jsonl(tmp_path / "exp1_synth.jsonl")
    out_dir = tmp_path / "cli_loo_out"
    rc = stage2a_main(
        [
            "--a4-mode",
            "structured_latch",
            "--policy-backend",
            "mock",
            "--episodes",
            "4",
            "--seed-start",
            "3000",
            "--prior-from-jsonl",
            str(synth_jsonl),
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    saved_summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved_summary["prior_source"]["mode"] == "unsupervised_loo_jsonl"
    assert saved_summary["num_episodes"] == 4


def test_backend_never_leaks_raw_trace_to_policy_prompt() -> None:
    prior = _make_sample_prior()
    scorer = MockOnlineTraceScorer()
    gate = PriorSeededLHopitalGate(prior, threshold=1.65)
    gen = MockA4PolicyGenerator()
    backend = A4LatchAgentBackend(scorer=scorer, gate=gate, generator=gen, mode="structured_latch")

    cfg = EpisodeConfig(
        seed=3000,
        regime=EpisodeRegime.CLEAR,
        archetype=FogArchetype.NONE,
        snr_noise_ratio=0.95,
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
    )
    with FogRepoEnv() as env:
        obs = env.reset(config=cfg)
        assert len(obs.raw_micro_trace) > 0
        _action = backend.select_action(obs)
        assert "[RAW_MICRO_TRACE]" not in backend.last_user_prompt
        assert "[LATCHED_TRACE_EVENTS]" in backend.last_user_prompt
        assert "[WORKING_MEMORY_LEDGER]" in backend.last_user_prompt


def test_exp1_sensor_prompt_parity_and_no_double_scoring() -> None:
    schedule = build_balanced_schedule(
        num_episodes=8,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.80, 0.95),
        arm=ObservationArm.A2_RAW_MICRO_TRACE,
        seed_start=3000,
        max_steps=12,
    )
    for cfg in schedule:
        exp1_rollout = generate_episode_trace_rollout(cfg)
        with FogRepoEnv() as env:
            obs0 = env.reset(config=cfg)
            tb = extract_task_block(obs0)
            obs = obs0
            for cmd in (ActionCommand.STAGE_RELEASE, ActionCommand.INSPECT_STATUS):
                if obs.done:
                    break
                obs, *_ = env.step(AgentAction(command=cmd, horizon=ActionHorizon.MACRO_COMMIT))
            a4_text, a4_spans = build_trace_prompt_and_spans(tb, obs.raw_micro_trace)
        exp1_spans = [(ln.char_start, ln.char_end) for ln in exp1_rollout.lines]
        assert a4_text == exp1_rollout.full_text
        assert a4_spans == exp1_spans

    # Verify multi-step cumulative cursor never double-scores prior steps' lines
    scored_indices: list[int] = []

    class TrackingScorer(MockOnlineTraceScorer):
        def score_new_lines(self, *, task_block, cumulative_lines, start_line_index, step_index):
            batch = super().score_new_lines(
                task_block=task_block,
                cumulative_lines=cumulative_lines,
                start_line_index=start_line_index,
                step_index=step_index,
            )
            scored_indices.extend(sl.line_index for sl in batch.scored_lines)
            return batch

    backend = A4LatchAgentBackend(
        scorer=TrackingScorer(),
        gate=PriorSeededLHopitalGate(_make_sample_prior(), threshold=1.65),
        generator=MockA4PolicyGenerator(),
        mode="structured_latch",
    )
    with FogRepoEnv() as env:
        obs = env.reset(config=schedule[5])
        while not obs.done:
            act = backend.select_action(obs)
            obs, _r, done, _info = env.step(act, policy_name=backend.name)
            if done:
                break
    assert len(scored_indices) > 0
    assert scored_indices == list(range(len(scored_indices)))


def test_qwen3_think_parsing_and_deterministic_generate_kwargs() -> None:
    # Closed think block containing distracting fenced JSON MUST NOT override final action JSON
    tricky = (
        '<think>Maybe I could do:\n```json\n{"command": "finish", "horizon": "macro_commit", "args": {}}\n```\n'
        "No, better sync worker first.</think>\n"
        '```json\n{"command": "probe_worker", "horizon": "micro_probe", "args": {"sync": true}, "rationale": "sync"}\n```'
    )
    act, perr, reason = parse_policy_action_text(tricky, available_commands=tuple(ActionCommand))
    assert perr is False
    assert reason is None
    assert act.command == ActionCommand.PROBE_WORKER
    assert act.args == {"sync": True}
    assert "<think>" not in strip_think_blocks(tricky)

    # Verify greedy generate kwargs explicitly clear sampling flags for Qwen3 determinism
    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 1

    dummy_gen = object.__new__(HFPolicyGenerator)
    dummy_gen._temperature = 0.0
    dummy_gen._max_new_tokens = 384
    dummy_gen._top_p = 1.0
    dummy_gen._tokenizer = _DummyTok()
    kwargs = dummy_gen._build_generate_kwargs(input_ids="IDS", attention_mask="MASK")
    assert kwargs["do_sample"] is False
    assert kwargs["max_new_tokens"] == 384
    assert kwargs["temperature"] is None
    assert kwargs["top_p"] is None
    assert kwargs["top_k"] is None


def test_dual_token_accounting_and_baseline_control_modes(tmp_path: Path) -> None:
    # Passing calibration flags to baseline controls must raise ValueError
    with pytest.raises(ValueError, match="not used for control mode"):
        run_stage2a_benchmark(
            a4_mode="baseline_a0",
            policy_backend="mock",
            episodes=4,
            seed_start=3000,
            calibrate_disjoint_seeds=(2980, 2983),
        )

    rep_a0 = run_stage2a_benchmark(
        a4_mode="baseline_a0",
        policy_backend="mock",
        episodes=8,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.80, 0.95),
        seed_start=3000,
        output_dir=tmp_path / "run_a0",
    )
    rep_a2 = run_stage2a_benchmark(
        a4_mode="baseline_a2",
        policy_backend="mock",
        episodes=8,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.80, 0.95),
        seed_start=3000,
        output_dir=tmp_path / "run_a2",
    )
    rep_latch = run_stage2a_benchmark(
        a4_mode="latched_trace",
        policy_backend="mock",
        episodes=8,
        clear_ratio=0.5,
        snr_levels=(0.50, 0.80, 0.95),
        seed_start=3000,
        calibrate_disjoint_seeds=(2980, 2987),
        output_dir=tmp_path / "run_latched",
    )

    assert rep_a0["env_arm"] == ObservationArm.A0_TURN_SNAPSHOT.value
    assert rep_a2["env_arm"] == ObservationArm.A2_RAW_MICRO_TRACE.value
    assert not (tmp_path / "run_a0" / "positional_prior.json").exists()
    assert not (tmp_path / "run_a2" / "positional_prior.json").exists()

    ta_a0 = rep_a0["token_accounting"]
    ta_a2 = rep_a2["token_accounting"]
    ta_latch = rep_latch["token_accounting"]

    for ta in (ta_a0, ta_a2, ta_latch):
        assert ta["policy_prompt_tokens"] + ta["policy_completion_tokens"] == ta["policy_total_tokens"]
        assert ta["combined_forward_tokens"] == ta["policy_total_tokens"] + ta["sensor_prefill_tokens"]

    # Zero sensor prefill on controls; non-zero prefill on latched_trace
    assert ta_a0["sensor_prefill_tokens"] == 0
    assert ta_a2["sensor_prefill_tokens"] == 0
    assert ta_latch["sensor_prefill_tokens"] > 0

    # Raw A2 control must consume far more policy tokens than A0 or latched_trace
    # (even though latched_trace takes extra probe/remediate steps to actually solve Foggy!)
    assert ta_a2["policy_total_tokens"] > 2.0 * ta_a0["policy_total_tokens"]
    assert ta_a2["policy_total_tokens"] > 1.5 * ta_latch["policy_total_tokens"]
    a2_tok_per_step = ta_a2["policy_total_tokens"] / rep_a2["step_budgets"]["overall"]["total_steps"]
    latch_tok_per_step = (
        ta_latch["policy_total_tokens"] / rep_latch["step_budgets"]["overall"]["total_steps"]
    )
    assert a2_tok_per_step > 2.0 * latch_tok_per_step

    # Markdown report prints Policy Tokens & Sensor Prefill Tokens side-by-side
    md = format_stage2a_summary(rep_latch)
    assert "Policy Tokens vs. Sensor Prefill Tokens" in md
    assert "Combined Forward Tokens" in md

    # Direct check of BaselinePolicyAgentBackend prompt formatting
    gen = MockA4PolicyGenerator()
    b_a0 = BaselinePolicyAgentBackend(generator=gen, arm=ObservationArm.A0_TURN_SNAPSHOT, mode="baseline_a0")
    b_a2 = BaselinePolicyAgentBackend(generator=gen, arm=ObservationArm.A2_RAW_MICRO_TRACE, mode="baseline_a2")
    with FogRepoEnv() as env:
        obs_a0 = env.reset(seed=3000, regime=EpisodeRegime.CLEAR, arm=ObservationArm.A0_TURN_SNAPSHOT)
        b_a0.select_action(obs_a0)
        assert "[RAW_MICRO_TRACE]" not in b_a0.last_user_prompt
        obs_a2 = env.reset(seed=3000, regime=EpisodeRegime.CLEAR, arm=ObservationArm.A2_RAW_MICRO_TRACE)
        b_a2.select_action(obs_a2)
        assert "[RAW_MICRO_TRACE]" in b_a2.last_user_prompt


def test_colab_stage2a_notebook_safety_invariants() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "colab_exp2a_a4_latch.ipynb"
    assert nb_path.is_file()
    nb: dict[str, Any] = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["accelerator"] == "GPU"
    assert nb["metadata"]["colab"]["gpuType"] == "G4"
    assert len(nb["cells"]) == 3

    all_source = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    code_lines = [ln for ln in all_source.splitlines() if not ln.lstrip().startswith("#")]
    code_only = "\n".join(code_lines)
    assert "pip install torch" not in code_only
    assert '"torch"' not in code_only
    assert "GITHUB_TOKEN" in all_source
    assert 'remote", "set-url", "origin", clean_url' in all_source
    assert "sha256sum" in all_source
    for arm_name in ("baseline_a0", "baseline_a2", "latched_trace", "structured_latch"):
        assert arm_name in all_source
    assert "sensor_prefill_tokens" in all_source
    assert "combined_forward_tokens" in all_source
    assert "Qwen/Qwen3-4B" in all_source
    assert "runtime.unassign()" in all_source
