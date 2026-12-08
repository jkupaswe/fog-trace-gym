"""Unit & integration tests for Greenfield Experiment 2.2 (Bitter Lesson on Blind RCAEval RE2/RE3)."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
import random
from typing import Any

import pytest

from a4_memory.neural_gate import (
    MockChunkedNLLHiddenScorer,
    PlackettLuceRollout,
    RawNLLConvGate,
    compute_diagnosis_outcome_reward,
    compute_hidden_cosine_drift_scores,
    compute_keep_budget,
    plackett_luce_grpo_update,
    plackett_luce_log_prob_steps_python,
    plackett_luce_sample,
    render_selected_blocks,
    select_top_k_deterministic,
    verify_conv_gate_strict_causality,
)
from eval_adapters.rcaeval_bridge import (
    BLIND_COUNT_PER_SUITE,
    BlindCaseView,
    CAL_COUNTS_PER_SUITE,
    CaseGroundTruth,
    CaseIndexRecord,
    MockDiagnosisGenerator,
    RCAEVAL_SUITES,
    RE2_FAULT_ORDER,
    RE3_FAULT_ORDER,
    SUITE_SYSTEM_MAP,
    StreamSpanMeta,
    assert_blind_view_clean,
    build_stratified_rcaeval_split,
    classify_blocks_posthoc,
    compute_blind_metric_summary_from_columns,
    inspected_root_from_calls,
    run_posthoc_forensics,
    score_blind_predictions,
    select_sre_regex_blocks,
    serialize_blind_telemetry_stream,
    to_service,
)
from scripts.exp22_rcaeval_bitter_lesson import (
    run_exp22_rcaeval_bitter_lesson,
    train_arm_d_conv_gate_rlvr,
)


def _make_synthetic_case_bundle(
    *,
    case_id: str,
    dataset: str,
    root_cause_service: str,
    fault_type: str,
    seed: int,
    n_rows_per_half: int = 16,
) -> tuple[BlindCaseView, CaseGroundTruth, list[StreamSpanMeta]]:
    """Build a synthetic multi-service blind case with known prefix, UUID static, chatter & root fault."""
    rng = random.Random(seed)
    suite, sys_name = SUITE_SYSTEM_MAP[dataset]
    sys_short = dataset.split("-")[-1]
    services = ["frontend", "checkoutservice", "cartservice", "paymentservice", "shippingservice"]
    if root_cause_service not in services:
        services[0] = root_cause_service
    services = sorted(set(services))

    t0 = 1705311000.0
    t_inject = t0 + 600.0
    times = [t0 + 10.0 * i for i in range(120)]
    metric_cols: dict[str, list[float]] = {}
    for svc in services:
        base_cpu = [15.0 + rng.uniform(-1.0, 1.0) for _ in range(120)]
        base_lat = [12.0 + rng.uniform(-1.0, 1.0) for _ in range(120)]
        if svc == root_cause_service:
            for i in range(60, 120):
                base_cpu[i] += 70.0
                base_lat[i] += 180.0
        elif svc == "frontend":
            for i in range(62, 120):
                base_lat[i] += 35.0
        metric_cols[f"{svc}_cpu"] = base_cpu
        metric_cols[f"{svc}_latency-90"] = base_lat

    cands, top_m, per_svc_m = compute_blind_metric_summary_from_columns(times, metric_cols)

    log_rows: list[tuple[float, str, str]] = []
    trace_rows: list[tuple[float, str, str, float, str, str, str]] = []
    # Pre-inject routine + high-entropy UUID noise
    step_s = 580.0 / float(max(1, n_rows_per_half))
    for i in range(n_rows_per_half):
        t = t0 + i * step_s
        svc = services[i % len(services)]
        uid = f"{rng.getrandbits(32):08x}-{rng.getrandbits(16):04x}-4abc-9def-{rng.getrandbits(48):012x}"
        log_rows.append((t, svc, f"INFO healthcheck ok req_id={uid} shard=a1b2c3d4e5f6"))
        if sys_short != "SS" and i % 3 == 0:
            trace_rows.append((t, svc, "GET /health", 8.0, "200", f"sp{i:04x}", "root"))

    # Post-inject downstream symptom chatter + true root-cause errors
    for i in range(n_rows_per_half):
        t = t_inject + i * step_s
        if i % 4 == 0:
            log_rows.append(
                (
                    t,
                    root_cause_service,
                    f"ERROR fatal {fault_type} exception in {root_cause_service}: connection refused / OOM crash",
                )
            )
            if sys_short != "SS":
                trace_rows.append((t, root_cause_service, "POST /commit", 950.0, "500", f"rc{i:04x}", "fe01"))
        else:
            other = [s for s in services if s != root_cause_service][i % (len(services) - 1)]
            log_rows.append((t, other, f"WARN upstream slow response retrying request #{i}"))
            if sys_short != "SS" and i % 2 == 0:
                trace_rows.append((t, other, "GET /catalog", 120.0, "200", f"ds{i:04x}", "fe01"))

    stream_text, spans, dur = serialize_blind_telemetry_stream(log_rows, trace_rows)
    view = BlindCaseView(
        case_id=case_id,
        dataset=dataset,
        suite=suite,
        system_short=sys_short,
        system_name=sys_name,
        candidate_services=cands,
        stream_text=stream_text,
        blind_metric_anomalies=top_m,
        per_service_metrics=per_svc_m,
        has_logs=True,
        has_traces=(sys_short != "SS"),
        n_raw_logs=len(log_rows),
        n_raw_traces=len(trace_rows),
        n_stream_events=len(spans),
        stream_duration_seconds=dur,
    )
    gt = CaseGroundTruth(
        case_id=case_id,
        raw_case_name=f"{dataset.lower().replace('-', '')}_{root_cause_service}_{fault_type}_1",
        dataset=dataset,
        suite=suite,
        system_short=sys_short,
        system_name=sys_name,
        root_cause_service=to_service(root_cause_service),
        fault_type=fault_type,
        inject_time=t_inject,
        n_candidate_services=len(cands),
        answer_in_candidates=(to_service(root_cause_service) in cands),
    )
    assert_blind_view_clean(view, gt)
    return view, gt, spans


def test_raw_nll_conv_gate_strict_causality_param_budget_and_zero_formulas(tmp_path: Path) -> None:
    """Verify RawNLLConvGate has ~1.5k-3k params, strict 0.0 causality, and zero spectral imports."""
    src_text = (Path(__file__).resolve().parents[1] / "a4_memory" / "neural_gate.py").read_text(
        encoding="utf-8"
    )
    for forbidden in (
        "a4_memory.spectral",
        "PositionalPrior",
        "PriorSeededLHopitalGate",
        "spec_entropy",
        "spectral_flatness",
        "lf_hf_ratio",
        "hann_window",
    ):
        assert forbidden not in src_text, f"Bitter-Lesson violation: found {forbidden!r} in neural_gate.py"

    gate = RawNLLConvGate.create_random(seed=7, block_size=64)
    assert 1500 <= gate.num_parameters <= 3000
    assert gate.num_parameters == 2498

    rng = random.Random(123)
    seq = [rng.uniform(0.2, 5.0) for _ in range(260)]
    for t0 in (64, 128, 137, 192):
        rep = verify_conv_gate_strict_causality(gate, seq, perturb_start_idx=t0, tol=0.0, force_python=True)
        assert rep["passed"] is True
        assert rep["max_prefix_token_diff"] == 0.0
        assert rep["max_prefix_block_diff"] == 0.0

    # Save / load roundtrip preserves exact logits
    saved = gate.save_json(tmp_path / "gate.json")
    loaded = RawNLLConvGate.load_json(saved)
    assert gate.score_blocks(seq, force_python=True) == loaded.score_blocks(seq, force_python=True)


def test_plackett_luce_exact_normalization_and_gradient_flow() -> None:
    """Verify exact Plackett-Luce probability normalization (sums to 1.0) and finite gradient flow."""
    logits = [0.4, -0.7, 1.3, 0.1]
    total_prob = 0.0
    for perm in itertools.permutations(range(len(logits)), 2):
        step_lps, _ = plackett_luce_log_prob_steps_python(logits, perm, temperature=0.8)
        total_prob += math.exp(sum(step_lps))
    assert abs(total_prob - 1.0) < 1e-12

    # Verify numerical finite-difference gradient parity on RawNLLConvGate backward
    gate = RawNLLConvGate.create_random(seed=19, block_size=16)
    rng = random.Random(99)
    nlls = [rng.uniform(0.5, 4.0) for _ in range(64)]  # 4 blocks of W=16
    tok_z, cache = gate.forward_token_logits_python(nlls)
    blk_z = [sum(tok_z[i * 16 : (i + 1) * 16]) / 16.0 for i in range(4)]
    weights = [0.7, -0.4, 1.2, -0.9]
    grads = gate.zero_grads()
    gate.backward_from_block_grads_python(cache, weights, grads)

    def _loss(g: RawNLLConvGate) -> float:
        bz = g.score_blocks(nlls, force_python=True)
        return sum(w * z for w, z in zip(weights, bz))

    eps = 1e-5
    # Check conv1_w, conv2_w, head_w, and skip_weight against central finite differences
    for name, getter, setter, g_val in (
        (
            "conv1_w",
            lambda g: g.conv1_w[2][0][4],
            lambda g, v: g.conv1_w[2][0].__setitem__(4, v),
            grads["conv1_w"][2][0][4],
        ),
        (
            "conv2_w",
            lambda g: g.conv2_w[3][5][6],
            lambda g, v: g.conv2_w[3][5].__setitem__(6, v),
            grads["conv2_w"][3][5][6],
        ),
        (
            "head_w",
            lambda g: g.head_w[0][4][0],
            lambda g, v: g.head_w[0][4].__setitem__(0, v),
            grads["head_w"][0][4][0],
        ),
        (
            "skip_weight",
            lambda g: g.skip_weight,
            lambda g, v: setattr(g, "skip_weight", v),
            grads["skip_weight"],
        ),
    ):
        g_plus = gate.clone()
        g_minus = gate.clone()
        orig = getter(gate)
        setter(g_plus, orig + eps)
        setter(g_minus, orig - eps)
        num_grad = (_loss(g_plus) - _loss(g_minus)) / (2.0 * eps)
        assert abs(num_grad - g_val) < 1e-4, f"Gradient mismatch for {name}: num={num_grad}, ana={g_val}"

    # Verify Plackett-Luce GRPO update flows non-zero gradients into conv & skip params
    before = gate.to_dict()
    sel_hi, lps_hi, _ = plackett_luce_sample(blk_z, 2, rng=random.Random(1))
    sel_lo, lps_lo, _ = plackett_luce_sample(blk_z, 2, rng=random.Random(2))
    upd = plackett_luce_grpo_update(
        gate,
        {"c0": nlls},
        [
            [
                PlackettLuceRollout("c0", tuple(sel_hi), tuple(lps_hi), 1.0, True, True, True),
                PlackettLuceRollout("c0", tuple(sel_lo), tuple(lps_lo), 0.0, False, False, False),
            ]
        ],
        lr=1e-2,
        ppo_epochs=2,
        force_python=True,
    )
    assert upd["active_groups"] == 1.0
    assert upd["mean_grad_norm"] > 0.0
    assert gate.to_dict() != before


def test_r5_outcome_only_grpo_bit_invariant_under_span_and_timestamp_corruption(tmp_path: Path) -> None:
    """R5: Arm D calibration GRPO must be bit-identical under inject_time / span-label corruption."""
    scorer = MockChunkedNLLHiddenScorer(block_size=32, hidden_dim=8)
    bundles_clean = [
        _make_synthetic_case_bundle(
            case_id=f"exp22-re2-ob-cal{i}",
            dataset="RE2-OB",
            root_cause_service=["checkoutservice", "cartservice", "paymentservice"][i % 3],
            fault_type=["cpu", "mem", "delay"][i % 3],
            seed=100 + i,
        )
        for i in range(3)
    ]
    views = [b[0] for b in bundles_clean]
    ear_by_id = {v.case_id: scorer.score_stream(v.case_id, v.stream_text) for v in views}
    rc_by_id = {b[1].case_id: b[1].root_cause_service for b in bundles_clean}

    # Run 1: Clean metadata
    gate_a, m_a = train_arm_d_conv_gate_rlvr(
        cal_views=views,
        cal_ear_by_id=ear_by_id,
        cal_root_cause_by_id=rc_by_id,
        generator=MockDiagnosisGenerator(),
        output_dir=tmp_path / "run_clean",
        block_size=32,
        group_size=3,
        epochs=2,
        ppo_epochs=2,
        seed=42,
        force_python=True,
    )

    # Run 2: Completely corrupt inject_time, fault_type, and span metadata (must NOT affect trainer!)
    corrupted_gts = [
        CaseGroundTruth(
            case_id=gt.case_id,
            raw_case_name="CORRUPTED_PATH",
            dataset=gt.dataset,
            suite=gt.suite,
            system_short=gt.system_short,
            system_name=gt.system_name,
            root_cause_service=gt.root_cause_service,
            fault_type="CORRUPTED_FAULT",
            inject_time=9999999999.0,
            n_candidate_services=gt.n_candidate_services,
            answer_in_candidates=gt.answer_in_candidates,
        )
        for _, gt, _ in bundles_clean
    ]
    rc_corrupt_check = {gt.case_id: gt.root_cause_service for gt in corrupted_gts}
    gate_b, m_b = train_arm_d_conv_gate_rlvr(
        cal_views=views,
        cal_ear_by_id=ear_by_id,
        cal_root_cause_by_id=rc_corrupt_check,
        generator=MockDiagnosisGenerator(),
        output_dir=tmp_path / "run_corrupt",
        block_size=32,
        group_size=3,
        epochs=2,
        ppo_epochs=2,
        seed=42,
        force_python=True,
    )

    assert gate_a.to_dict() == gate_b.to_dict()
    hist_a = [{k: v for k, v in r.items() if k != "elapsed_seconds"} for r in m_a["history"]]
    hist_b = [{k: v for k, v in r.items() if k != "elapsed_seconds"} for r in m_b["history"]]
    assert hist_a == hist_b


def test_r2_stratified_split_zero_overlap_and_blind_view_guard() -> None:
    """R2: 15 cal + 60 blind stratified across all 6 suites with 0 overlap and strict blindness."""
    records: list[CaseIndexRecord] = []
    for ds in RCAEVAL_SUITES:
        suite, sys_name = SUITE_SYSTEM_MAP[ds]
        sys_short = ds.split("-")[-1]
        if suite == "RE2":
            svcs = ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e"]
            for svc in svcs:
                for flt in RE2_FAULT_ORDER:
                    for rep in (1, 2, 3):
                        raw = f"{ds.lower().replace('-', '')}_{svc}_{flt}_{rep}"
                        # Mimic real RCAEval missing logs case on RE2-TT
                        has_logs = not (ds == "RE2-TT" and svc == "svc-a" and flt == "cpu" and rep == 1)
                        records.append(
                            CaseIndexRecord(
                                raw_case_name=raw,
                                dataset=ds,
                                suite=suite,
                                system_short=sys_short,
                                system_name=sys_name,
                                root_cause_service=svc,
                                fault_type=flt,
                                inject_time=1700000000.0,
                                has_logs=has_logs,
                                has_traces=(sys_short != "SS"),
                            )
                        )
        else:
            svcs = ["svc-a", "svc-b", "svc-c"]
            for idx in range(30):
                flt = RE3_FAULT_ORDER[idx % len(RE3_FAULT_ORDER)]
                svc = svcs[idx % len(svcs)]
                raw = f"{ds.lower().replace('-', '')}_{svc}_{flt}_{idx}"
                records.append(
                    CaseIndexRecord(
                        raw_case_name=raw,
                        dataset=ds,
                        suite=suite,
                        system_short=sys_short,
                        system_name=sys_name,
                        root_cause_service=svc,
                        fault_type=flt,
                        inject_time=1700000000.0,
                        has_logs=True,
                        has_traces=(sys_short != "SS"),
                    )
                )

    cal, blind = build_stratified_rcaeval_split(records, seed=42)
    assert len(cal) == sum(CAL_COUNTS_PER_SUITE.values()) == 15
    assert len(blind) == len(RCAEVAL_SUITES) * BLIND_COUNT_PER_SUITE == 60

    cal_raw = {r.raw_case_name for _, r in cal}
    blind_raw = {r.raw_case_name for _, r in blind}
    cal_ids = {cid for cid, _ in cal}
    blind_ids = {cid for cid, _ in blind}
    assert cal_raw.isdisjoint(blind_raw)
    assert cal_ids.isdisjoint(blind_ids)

    # Every suite gets 10 blind cases covering all RE2 fault types / RE3 fault types
    for ds in RCAEVAL_SUITES:
        ds_blind = [r for _, r in blind if r.dataset == ds]
        assert len(ds_blind) == 10
        faults_seen = {r.fault_type for r in ds_blind}
        expected_faults = set(RE2_FAULT_ORDER if ds.startswith("RE2") else RE3_FAULT_ORDER)
        assert faults_seen == expected_faults

    # BlindCaseView must reject any leaked ground-truth keys or raw directory names
    view, gt, _ = _make_synthetic_case_bundle(
        case_id="exp22-re2-ob-deadbeef",
        dataset="RE2-OB",
        root_cause_service="checkoutservice",
        fault_type="cpu",
        seed=7,
    )
    assert_blind_view_clean(view, gt)
    serialized = json.dumps(view.to_dict())
    assert "inject_time" not in serialized
    assert "root_cause_service" not in serialized
    assert "fault_type" not in serialized
    assert gt.raw_case_name not in serialized

    # Verify guard catches a deliberate leak
    leaked_view = BlindCaseView.from_dict(view.to_dict())
    leaked_view.blind_metric_anomalies.append({"inject_time": 1705311600})
    with pytest.raises(AssertionError, match="R2 blindness violation"):
        assert_blind_view_clean(leaked_view, gt)


def test_posthoc_forensics_taxonomy_and_hidden_drift_probe() -> None:
    """Verify exhaustive 4-way block taxonomy, hidden-state cosine drift, and RCAEval scoring."""
    scorer = MockChunkedNLLHiddenScorer(block_size=32, hidden_dim=8)
    view, gt, spans = _make_synthetic_case_bundle(
        case_id="exp22-re3-ob-probe01",
        dataset="RE3-OB",
        root_cause_service="paymentservice",
        fault_type="f2",
        seed=55,
    )
    ear = scorer.score_stream(view.case_id, view.stream_text)
    cats, is_rc, _is_hi = classify_blocks_posthoc(
        block_char_spans=ear.block_char_spans,
        span_metas=spans,
        ground_truth=gt,
    )
    assert len(cats) == ear.num_blocks
    assert any(is_rc), "Expected synthetic post-inject root-cause spans"
    assert set(cats).issubset(
        {"opening_prefix", "pre_inject_static", "downstream_chatter", "true_root_cause"}
    )

    # Inject a crisp mid-layer representation shift on post-inject RC blocks to test hidden-drift probe
    shifted_h = []
    for b in range(ear.num_blocks):
        if is_rc[b]:
            shifted_h.append([0.0, 0.0, 0.0, 0.0, 5.0, 5.0, 5.0, 5.0])
        else:
            shifted_h.append([5.0, 5.0, 5.0, 5.0, 0.0, 0.0, 0.0, 0.0])
    ear.block_hidden_states = shifted_h
    drift = compute_hidden_cosine_drift_scores(ear.block_hidden_states)
    assert len(drift) == ear.num_blocks
    assert drift[0] == 0.0

    k = compute_keep_budget(ear.num_blocks, 0.10)
    b_sel, b_cnts = select_sre_regex_blocks(view.stream_text, ear.block_char_spans, keep_fraction=0.10)
    c_sel = select_top_k_deterministic(ear.block_mean_nlls, k)
    forensics = run_posthoc_forensics(
        answers=[gt],
        ear_cases_by_id={gt.case_id: ear},
        span_metas_by_id={gt.case_id: spans},
        selector_blocks_by_method={"arm_b_sre_regex": {gt.case_id: b_sel}, "arm_c_raw_nll_top10": {gt.case_id: c_sel}},
        selector_scores_by_method={"arm_b_sre_regex": {gt.case_id: b_cnts}, "arm_c_raw_nll_top10": {gt.case_id: ear.block_mean_nlls}},
        ac1_by_arm_and_case={"arm_b_sre_regex": {gt.case_id: True}, "arm_c_raw_nll_top10": {gt.case_id: False}},
    )
    probe_ov = forensics["methods"]["probe_0p6b_hidden_drift"]["overall"]
    assert probe_ov["mean_block_roc_auc"] > 0.90

    # Mutually exclusive taxonomy sums to 100.0%
    tax = forensics["methods"]["arm_c_raw_nll_top10"]["overall"]["taxonomy_all"]
    total_pct = (
        tax["opening_prefix_pct"]
        + tax["pre_inject_static_pct"]
        + tax["downstream_chatter_pct"]
        + tax["true_root_cause_pct"]
    )
    assert abs(total_pct - 100.0) < 0.1

    # Verify official RCAEval outcome reward & Inspected@root
    assert compute_diagnosis_outcome_reward(["paymentservice", "frontend"], "paymentservice") == 1.0
    assert compute_diagnosis_outcome_reward(["frontend", "paymentservice"], "paymentservice") == 0.5
    assert compute_diagnosis_outcome_reward(["a", "b", "c", "paymentservice"], "paymentservice") == 0.25
    assert compute_diagnosis_outcome_reward(["a", "b", "c", "d", "e"], "paymentservice") == 0.0
    assert inspected_root_from_calls(
        [{"tool": "get_metric_anomalies", "args": {"service": "paymentservice-db"}}, {"tool": "submit", "args": {}}],
        "paymentservice",
    )


def test_exp22_end_to_end_four_arm_mock_pipeline(tmp_path: Path) -> None:
    """Full 4-phase mock smoke test verifying all 4 arms, checkpoint resume & summary schema."""
    cal_bundles = [
        _make_synthetic_case_bundle(
            case_id=f"exp22-cal-{i:02d}",
            dataset=RCAEVAL_SUITES[i % len(RCAEVAL_SUITES)],
            root_cause_service=["checkoutservice", "cartservice", "paymentservice"][i % 3],
            fault_type="cpu" if i % 2 == 0 else "f1",
            seed=200 + i,
        )
        for i in range(6)
    ]
    blind_bundles = [
        _make_synthetic_case_bundle(
            case_id=f"exp22-blind-{i:02d}",
            dataset=RCAEVAL_SUITES[i % len(RCAEVAL_SUITES)],
            root_cause_service=["checkoutservice", "cartservice", "paymentservice", "shippingservice"][i % 4],
            fault_type="delay" if (i % 6) < 3 else "f3",
            seed=500 + i,
        )
        for i in range(12)
    ]

    phases_committed: list[int] = []
    out_root = tmp_path / "exp22_out"
    summary = run_exp22_rcaeval_bitter_lesson(
        output_root=out_root,
        dataset_cache_dir=tmp_path / "cache",
        backend="mock",
        block_size=32,
        rlvr_group_size=3,
        rlvr_epochs=2,
        rlvr_ppo_epochs=2,
        seed=42,
        on_phase_complete=lambda p, _d: phases_committed.append(p),
        preloaded_cal_bundle=cal_bundles,
        preloaded_blind_bundle=blind_bundles,
    )

    assert phases_committed == [0, 1, 2, 3, 4]
    assert summary["zero_lora_cortex_r4"] is True
    assert summary["zero_handcrafted_sensory_equations"] is True
    assert (out_root / "exp22_summary.json").is_file()

    sb = summary["phase4"]["scoreboard"]
    for arm in (
        "arm_a_raw_telemetry",
        "arm_b_sre_regex",
        "arm_c_raw_nll_top10",
        "arm_d_conv_gate_top10",
    ):
        assert arm in sb
        assert sb[arm]["overall"]["n"] == 12
        assert "RE2" in sb[arm]["by_suite"] and "RE3" in sb[arm]["by_suite"]
        assert set(sb[arm]["by_system"].keys()) == {"OB", "SS", "TT"}

    forensics = summary["phase4"]["forensics"]["methods"]
    for m in (
        "arm_b_sre_regex",
        "arm_c_raw_nll_top10",
        "arm_d_conv_gate_top10",
        "probe_0p6b_hidden_drift",
    ):
        assert m in forensics
        assert "taxonomy_all" in forensics[m]["overall"]
        assert "signal_concentration_lift" in forensics[m]["overall"]

    # Checkpointing resume should skip Phases 0-3 and re-emit Phase 4 cleanly
    resumed_phases: list[int] = []
    run_exp22_rcaeval_bitter_lesson(
        output_root=out_root,
        dataset_cache_dir=tmp_path / "cache",
        backend="mock",
        block_size=32,
        rlvr_group_size=3,
        rlvr_epochs=2,
        rlvr_ppo_epochs=2,
        seed=42,
        on_phase_complete=lambda p, _d: resumed_phases.append(p),
    )
    assert resumed_phases == [4]
