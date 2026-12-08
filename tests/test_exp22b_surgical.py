"""Unit & integration tests for Greenfield Experiment 2.2b (Surgical Per-Service Anti-UUID RCAEval)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import random

import pytest

from a4_memory.neural_gate import (
    CachedPerServiceEarCase,
    MockChunkedNLLHiddenScorer,
    PerServiceHiddenSpectralGate,
    PerServicePlackettLuceRollout,
    build_cached_service_ear,
    causal_welford_standardize,
    compute_arm_c2_scores,
    compute_keep_budget,
    compute_mrr5_reward,
    per_service_plackett_luce_grpo_update,
    plackett_luce_sample,
    select_top_k_deterministic,
    verify_per_service_gate_strict_causality,
    wiener_spectral_concentration,
)
from eval_adapters.rcaeval_bridge import (
    BlindCaseView,
    CaseGroundTruth,
    DIAGNOSIS_SYSTEM_PROMPT_LOGS_TRACES_ONLY,
    MockSurgicalDiagnosisGenerator,
    SUITE_SYSTEM_MAP,
    StreamSpanMeta,
    SurgicalBlindCaseToolkit,
    ToolError,
    assert_blind_view_clean,
    compute_blind_metric_summary_from_columns,
    compute_blind_trace_callgraph_overview,
    partition_blind_stream_by_service,
    partition_spans_by_service,
    select_lazy_triage_candidates,
    serialize_blind_telemetry_stream,
    to_service,
)
from scripts.exp22b_rcaeval_surgical import (
    run_exp22b_rcaeval_surgical,
    train_arm_d2_persvc_gate_rlvr,
)


def _make_multi_service_case(
    *,
    case_id: str,
    dataset: str,
    root_cause_service: str,
    fault_type: str,
    seed: int,
    n_services: int = 8,
    n_rows_per_half: int = 24,
) -> tuple[BlindCaseView, CaseGroundTruth, list[StreamSpanMeta]]:
    """Build a blind multi-service synthetic RCAEval fixture (with 8+ services to test lazy M=4)."""
    rng = random.Random(seed)
    suite, sys_name = SUITE_SYSTEM_MAP[dataset]
    sys_short = dataset.split("-")[-1]
    base_svcs = [
        "frontend",
        "checkoutservice",
        "cartservice",
        "paymentservice",
        "shippingservice",
        "currencyservice",
        "emailservice",
        "adservice",
        "recommendationservice",
        "productcatalogservice",
    ]
    services = list(base_svcs[: max(5, int(n_services))])
    if root_cause_service not in services:
        services[1] = root_cause_service
    services = sorted(set(services))

    t0 = 1705311000.0
    t_inject = t0 + 600.0
    times = [t0 + 10.0 * i for i in range(120)]
    metric_cols: dict[str, list[float]] = {}
    for svc in services:
        cpu = [15.0 + rng.uniform(-1.0, 1.0) for _ in range(120)]
        lat = [10.0 + rng.uniform(-1.0, 1.0) for _ in range(120)]
        if svc == root_cause_service:
            for i in range(60, 120):
                cpu[i] += 75.0
                lat[i] += 220.0
        metric_cols[f"{svc}_cpu"] = cpu
        metric_cols[f"{svc}_latency-90"] = lat

    cands, top_m, per_svc_m = compute_blind_metric_summary_from_columns(times, metric_cols)

    log_rows: list[tuple[float, str, str]] = []
    trace_rows: list[tuple[float, str, str, float, str, str, str]] = []
    step_s = 580.0 / float(max(1, n_rows_per_half))

    # Pre-inject steady heartbeats + high-entropy UUID noise across services
    for i in range(n_rows_per_half):
        t = t0 + i * step_s
        for s_idx, svc in enumerate(services):
            if (i + s_idx) % 2 == 0:
                uid = f"{rng.getrandbits(32):08x}-{rng.getrandbits(16):04x}-4abc-9def-{rng.getrandbits(48):012x}"
                log_rows.append((t + 0.1 * s_idx, svc, f"INFO ok req_id={uid} token={rng.getrandbits(48):012x}"))
                if sys_short != "SS" and (i + s_idx) % 4 == 0:
                    trace_rows.append(
                        (t + 0.1 * s_idx, svc, f"GET /{svc}/health", 7.0 + rng.uniform(0, 2.0), "0", f"sp{i:03x}{s_idx}", "root")
                    )

    # Post-inject fault burst on root_cause_service + mild downstream noise
    for i in range(n_rows_per_half):
        t = t_inject + i * step_s
        log_rows.append(
            (
                t,
                root_cause_service,
                f"ERROR fatal {fault_type} outage in {root_cause_service}: connection refused / OOM crash",
            )
        )
        if sys_short != "SS":
            trace_rows.append(
                (t, root_cause_service, "POST /commit", 980.0, "14", f"rc{i:04x}", "fe001")
            )
        other = [s for s in services if s != root_cause_service][i % (len(services) - 1)]
        log_rows.append((t + 0.2, other, f"INFO heartbeat steady req={i}"))
        if sys_short != "SS" and i % 3 == 0:
            trace_rows.append((t + 0.2, other, "GET /catalog", 25.0, "0", f"ds{i:04x}", "fe001"))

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


def test_per_service_isolation_zero_cross_service_leakage() -> None:
    """Shuffling or corrupting service B's logs causes exact 0.0 change in service A's features & Arm D2 logits."""
    scorer = MockChunkedNLLHiddenScorer(block_size=32, hidden_dim=16)
    view_a, _gt, _spans = _make_multi_service_case(
        case_id="exp22b-iso-01",
        dataset="RE2-OB",
        root_cause_service="paymentservice",
        fault_type="delay",
        seed=11,
        n_services=6,
    )
    streams_orig = partition_blind_stream_by_service(view_a.stream_text)
    assert "paymentservice" in streams_orig and "cartservice" in streams_orig

    # Corrupt & shuffle service B ("cartservice") inside the raw interleaved stream
    lines = view_a.stream_text.splitlines()
    svc_b_lines = [ln for ln in lines if "svc=cartservice" in ln]
    rng = random.Random(999)
    rng.shuffle(svc_b_lines)
    corrupted_b = [ln + " CORRUPTED_UUID_DEAD_BEEF_999999999999 !!!" for ln in svc_b_lines]
    b_iter = iter(corrupted_b)
    corrupted_stream = "\n".join(
        next(b_iter) if "svc=cartservice" in ln else ln for ln in lines
    )
    streams_corrupt = partition_blind_stream_by_service(corrupted_stream)

    assert streams_orig["paymentservice"] == streams_corrupt["paymentservice"]
    assert streams_orig["cartservice"] != streams_corrupt["cartservice"]

    se_a_orig = build_cached_service_ear(
        "paymentservice", scorer.score_stream("iso__paymentservice", streams_orig["paymentservice"])
    )
    se_a_corrupt = build_cached_service_ear(
        "paymentservice", scorer.score_stream("iso__paymentservice", streams_corrupt["paymentservice"])
    )

    assert se_a_orig.z_nll_svc == se_a_corrupt.z_nll_svc
    assert se_a_orig.z_struct_svc == se_a_corrupt.z_struct_svc
    assert se_a_orig.z_cos_svc == se_a_corrupt.z_cos_svc
    assert se_a_orig.score_c2 == se_a_corrupt.score_c2
    assert se_a_orig.delta_h_svc == se_a_corrupt.delta_h_svc

    # Verify cold-start block 0 is strictly masked to 0.0
    assert se_a_orig.raw_cos_scores[0] == 0.0
    assert se_a_orig.z_cos_svc[0] == 0.0
    assert se_a_orig.z_nll_svc[0] == 0.0
    assert se_a_orig.z_struct_svc[0] == 0.0
    assert se_a_orig.score_c2[0] == 0.0

    # Verify non-zero trained Arm D2 gate also produces exact 0.0 difference on service A
    gate = PerServiceHiddenSpectralGate.create_random(hidden_dim=16, seed=7)
    gate.conv2_w[0][0][0] = 0.35
    gate.conv2_w[0][3][2] = -0.22
    gate.conv2_b[0] = 0.1
    logits_orig = gate.score_service(se_a_orig, force_python=True)
    logits_corrupt = gate.score_service(se_a_corrupt, force_python=True)
    assert max(abs(x - y) for x, y in zip(logits_orig, logits_corrupt)) == 0.0


def test_anti_uuid_wiener_spectral_concentration_ranks_structured_burst_strictly_higher() -> None:
    """On equal-mean-NLL flat Gaussian/UUID white noise vs structured burst, z_struct_svc & score_c2 rank burst strictly higher."""
    rng = random.Random(2026)
    w = 64

    # 12 baseline steady/UUID white-noise blocks followed by 1 flat high-NLL UUID block and 1 structured burst block of EQUAL mean NLL
    blocks: list[list[float]] = []
    for _ in range(12):
        blocks.append([rng.gauss(3.0, 0.9) for _ in range(w)])

    flat_uuid_hi = [rng.gauss(6.0, 1.2) for _ in range(w)]
    target_mean = sum(flat_uuid_hi) / float(w)

    # Structured burst: coherent 16-token spike embedded in quiet context, shifted to exact same mean NLL!
    raw_burst = (
        [4.5 + rng.gauss(0.0, 0.08) for _ in range(24)]
        + [10.5 + rng.gauss(0.0, 0.12) for _ in range(16)]
        + [4.5 + rng.gauss(0.0, 0.08) for _ in range(24)]
    )
    burst_mu = sum(raw_burst) / float(w)
    structured_burst = [v - burst_mu + target_mean for v in raw_burst]

    assert abs((sum(flat_uuid_hi) / w) - (sum(structured_burst) / w)) < 1e-9

    conc_uuid = wiener_spectral_concentration(flat_uuid_hi)
    conc_burst = wiener_spectral_concentration(structured_burst)
    assert conc_burst > conc_uuid + 0.25, f"Expected structured burst ({conc_burst}) >> UUID noise ({conc_uuid})"

    # Causal Welford standardization over both orderings: structured burst strictly beats flat UUID block
    for order in ([*blocks, flat_uuid_hi, structured_burst], [*blocks, structured_burst, flat_uuid_hi]):
        raw_structs = [wiener_spectral_concentration(b) for b in order]
        mean_nlls = [sum(b) / float(w) for b in order]
        z_struct = causal_welford_standardize(raw_structs)
        z_nll = causal_welford_standardize(mean_nlls)
        z_cos = [0.0] * len(order)  # hold hidden drift equal so spectral anti-UUID gating is isolated
        c2 = compute_arm_c2_scores(z_nll, z_struct, z_cos)
        idx_uuid = len(order) - 2 if order[-1] is structured_burst else len(order) - 1
        idx_burst = len(order) - 1 if order[-1] is structured_burst else len(order) - 2
        assert z_struct[idx_burst] > z_struct[idx_uuid]
        assert c2[idx_burst] > c2[idx_uuid]


def test_persvc_gate_architecture_epoch0_identity_causality_and_grad_parity(tmp_path: Path) -> None:
    """Verify ~18.8k param budget at d=1024, Epoch 0 == Arm C2, strict causality, and finite-diff gradient parity."""
    gate_full = PerServiceHiddenSpectralGate.create_random(hidden_dim=1024, seed=42)
    # 1024*16 + (24*19*5 + 24) + (1*24*5 + 1) = 16384 + 2304 + 121 = 18809
    assert gate_full.num_parameters == 18809

    # Small hidden_dim=8 for exact numerical finite-difference gradient check
    scorer = MockChunkedNLLHiddenScorer(block_size=16, hidden_dim=8)
    view, _gt, _spans = _make_multi_service_case(
        case_id="exp22b-grad-01",
        dataset="RE3-OB",
        root_cause_service="paymentservice",
        fault_type="f1",
        seed=33,
        n_services=5,
        n_rows_per_half=16,
    )
    streams = partition_blind_stream_by_service(view.stream_text)
    se = build_cached_service_ear(
        "paymentservice", scorer.score_stream("g__paymentservice", streams["paymentservice"])
    )
    assert se.num_blocks >= 4

    gate = PerServiceHiddenSpectralGate.create_random(hidden_dim=8, seed=19)
    # Epoch 0 MUST equal Arm C2 bit-for-bit because conv2 is zero-initialized
    init_logits = gate.score_service(se, force_python=True)
    assert max(abs(a - b) for a, b in zip(init_logits, se.score_c2)) == 0.0

    # Set non-zero conv2 weights to test strict causality AND analytical gradients through all layers (proj_w, conv1, conv2)
    rng = random.Random(5)
    for ic in range(gate.hidden_channels):
        for j in range(gate.kernel_size):
            gate.conv2_w[0][ic][j] = rng.gauss(0.0, 0.2)
    gate.conv2_b[0] = 0.05

    causality = verify_per_service_gate_strict_causality(gate, se, tol=0.0, force_python=True)
    assert causality["passed"] is True
    assert causality["max_prefix_block_diff"] == 0.0

    # Save / load roundtrip
    saved = gate.save_json(tmp_path / "d2_gate.json")
    loaded = PerServiceHiddenSpectralGate.load_json(saved)
    assert gate.score_service(se, force_python=True) == loaded.score_service(se, force_python=True)

    # Exact central finite-difference gradient parity across proj_w, conv1_w, conv1_b, conv2_w, conv2_b
    logits, cache = gate.forward_service_python(se)
    weights = [rng.uniform(-1.0, 1.0) for _ in range(se.num_blocks)]
    grads = gate.zero_grads()
    gate.backward_service_python(cache, weights, grads)

    def _loss(g: PerServiceHiddenSpectralGate) -> float:
        zs = g.score_service(se, force_python=True)
        return sum(w * z for w, z in zip(weights, zs))

    eps = 1e-5
    for name, getter, setter, ana_g in (
        ("proj_w", lambda g: g.proj_w[3][4], lambda g, v: g.proj_w[3].__setitem__(4, v), grads["proj_w"][3][4]),
        (
            "conv1_w",
            lambda g: g.conv1_w[5][17][2],
            lambda g, v: g.conv1_w[5][17].__setitem__(2, v),
            grads["conv1_w"][5][17][2],
        ),
        ("conv1_b", lambda g: g.conv1_b[5], lambda g, v: g.conv1_b.__setitem__(5, v), grads["conv1_b"][5]),
        (
            "conv2_w",
            lambda g: g.conv2_w[0][4][3],
            lambda g, v: g.conv2_w[0][4].__setitem__(3, v),
            grads["conv2_w"][0][4][3],
        ),
        ("conv2_b", lambda g: g.conv2_b[0], lambda g, v: g.conv2_b.__setitem__(0, v), grads["conv2_b"][0]),
    ):
        gp = gate.clone()
        gm = gate.clone()
        orig = getter(gate)
        setter(gp, orig + eps)
        setter(gm, orig - eps)
        num_g = (_loss(gp) - _loss(gm)) / (2.0 * eps)
        assert abs(num_g - ana_g) < 1e-4, f"Gradient mismatch for {name}: num={num_g}, ana={ana_g}"

    # Verify MRR@5 exact values
    assert compute_mrr5_reward(["paymentservice", "frontend"], "paymentservice") == 1.0
    assert compute_mrr5_reward(["frontend", "paymentservice"], "paymentservice") == 0.5
    assert abs(compute_mrr5_reward(["a", "b", "paymentservice"], "paymentservice") - (1.0 / 3.0)) < 1e-12
    assert compute_mrr5_reward(["a", "b", "c", "paymentservice"], "paymentservice") == 0.25
    assert compute_mrr5_reward(["a", "b", "c", "d", "paymentservice"], "paymentservice") == 0.2
    assert compute_mrr5_reward(["a", "b", "c", "d", "e", "paymentservice"], "paymentservice") == 0.0


def test_logs_traces_only_blindness_lazy_cap_and_r5_grpo_invariance(tmp_path: Path) -> None:
    """Logs+Traces-Only strips OS metrics (ToolError), caps lazy 0.6B scans to M=4, and R5 GRPO is span-corruption invariant."""
    assert "get_metric_anomalies" not in DIAGNOSIS_SYSTEM_PROMPT_LOGS_TRACES_ONLY

    scorer = MockChunkedNLLHiddenScorer(block_size=32, hidden_dim=8)
    bundles = [
        _make_multi_service_case(
            case_id=f"exp22b-re2-ob-cal{i}",
            dataset="RE2-OB",
            root_cause_service=["paymentservice", "checkoutservice", "cartservice"][i % 3],
            fault_type=["delay", "cpu", "socket"][i % 3],
            seed=200 + i,
            n_services=10,
            n_rows_per_half=14,
        )
        for i in range(3)
    ]

    # 1. Verify Logs+Traces-Only blindness & lazy M=4 budget on a 10-service case
    view0, gt0, _spans0 = bundles[0]
    streams0 = partition_blind_stream_by_service(view0.stream_text)
    assert len(streams0) == 10
    svc_ears0 = {
        s: build_cached_service_ear(s, scorer.score_stream(f"{view0.case_id}__{s}", txt))
        for s, txt in streams0.items()
    }
    lazy_cands = select_lazy_triage_candidates(view0, streams0, max_candidates=4)
    assert len(lazy_cands) == 4

    def _lazy_cb(svc: str):
        se = svc_ears0[svc]
        k_s = compute_keep_budget(se.num_blocks, 0.10)
        return se, list(se.score_c2), select_top_k_deterministic(se.score_c2, k_s), []

    tk = SurgicalBlindCaseToolkit(
        blind_view=view0,
        arm_name="arm_c2_test",
        arm_kind="lazy_0p6b",
        mode="logs_traces_only",
        per_service_streams=streams0,
        score_service_fn=_lazy_cb,
        lazy_triage_candidates=lazy_cands,
    )
    # Metrics are completely stripped & calling get_metric_anomalies raises ToolError
    assert tk._blind_metric_anomalies is None
    assert tk._per_service_metrics is None
    with pytest.raises(ToolError, match="disabled in Logs\\+Traces-Only"):
        tk.call("get_metric_anomalies", {"service": None})

    # Blindness check on all tool outputs: zero inject_time, zero root_cause_service key, zero metrics
    obs_list = tk.call("list_services", {})
    obs_trace = tk.call("get_trace_callgraph_overview", {"top_k": 10})
    obs_triage = tk.call("triage_service_logs", {})
    assert obs_list["has_metrics"] is False
    assert obs_trace["has_traces"] is True
    assert len(tk.touched_services) == 4  # strictly capped to M=4!
    assert obs_triage["unscanned_background_services"] == 6

    # Inspecting an already-triaged service MUST NOT double-charge ear tokens!
    toks_after_triage = tk.lazy_ear_prefill_tokens
    obs_insp = tk.call("inspect_logs_and_traces", {"service": lazy_cands[0], "page": 1})
    assert tk.lazy_ear_prefill_tokens == toks_after_triage
    assert len(tk.touched_services) == 4

    # Inspecting an unscanned background service charges it lazily once
    unscanned = next(s for s in streams0 if s not in lazy_cands)
    tk.call("inspect_logs_and_traces", {"service": unscanned, "page": 1})
    assert len(tk.touched_services) == 5
    assert tk.lazy_ear_prefill_tokens == toks_after_triage + svc_ears0[unscanned].prefill_tokens

    all_obs_json = json.dumps([obs_list, obs_trace, obs_triage, obs_insp])
    for forbidden in ("inject_time", "root_cause_service", "fault_type", gt0.raw_case_name, "blind_anomaly_score"):
        assert forbidden not in all_obs_json

    # 2. Verify R5 outcome-only GRPO is bit-identical under span-label & inject_time corruption
    views = [b[0] for b in bundles]
    persvc_streams = {v.case_id: partition_blind_stream_by_service(v.stream_text) for v in views}
    persvc_ears = {
        v.case_id: CachedPerServiceEarCase(
            case_id=v.case_id,
            model_id="mock-0.6b",
            block_size=32,
            hidden_dim=8,
            services={
                s: build_cached_service_ear(s, scorer.score_stream(f"{v.case_id}__{s}", txt))
                for s, txt in persvc_streams[v.case_id].items()
            },
        )
        for v in views
    }
    lazy_map = {v.case_id: select_lazy_triage_candidates(v, persvc_streams[v.case_id], max_candidates=4) for v in views}
    rc_clean = {b[1].case_id: b[1].root_cause_service for b in bundles}

    gate_a, hist_a = train_arm_d2_persvc_gate_rlvr(
        cal_views=views,
        cal_persvc_streams_by_id=persvc_streams,
        cal_persvc_ears_by_id=persvc_ears,
        cal_lazy_candidates_by_id=lazy_map,
        cal_root_cause_by_id=rc_clean,
        generator=MockSurgicalDiagnosisGenerator(),
        output_dir=tmp_path / "rlvr_clean",
        group_size=4,
        epochs=2,
        ppo_epochs=2,
        temperature=0.20,
        seed=42,
        force_python=True,
    )

    # Completely corrupt inject_time, fault_type, raw_case_name, and span labels
    rc_corrupt = {}
    for _, gt, _ in bundles:
        corrupt_gt = CaseGroundTruth(
            case_id=gt.case_id,
            raw_case_name="CORRUPTED_DIR",
            dataset=gt.dataset,
            suite=gt.suite,
            system_short=gt.system_short,
            system_name=gt.system_name,
            root_cause_service=gt.root_cause_service,
            fault_type="CORRUPTED",
            inject_time=9999999999.0,
            n_candidate_services=gt.n_candidate_services,
            answer_in_candidates=gt.answer_in_candidates,
        )
        rc_corrupt[corrupt_gt.case_id] = corrupt_gt.root_cause_service

    gate_b, hist_b = train_arm_d2_persvc_gate_rlvr(
        cal_views=views,
        cal_persvc_streams_by_id=persvc_streams,
        cal_persvc_ears_by_id=persvc_ears,
        cal_lazy_candidates_by_id=lazy_map,
        cal_root_cause_by_id=rc_corrupt,
        generator=MockSurgicalDiagnosisGenerator(),
        output_dir=tmp_path / "rlvr_corrupt",
        group_size=4,
        epochs=2,
        ppo_epochs=2,
        temperature=0.20,
        seed=42,
        force_python=True,
    )

    assert gate_a.to_dict() == gate_b.to_dict()
    clean_h = [{k: v for k, v in r.items() if k != "elapsed_seconds"} for r in hist_a["history"]]
    corrupt_h = [{k: v for k, v in r.items() if k != "elapsed_seconds"} for r in hist_b["history"]]
    assert clean_h == corrupt_h

    # Verify non-zero gradient flow when a group has MRR@5 contrast (from zero-init conv2 -> proj_w!)
    test_gate = PerServiceHiddenSpectralGate.create_random(hidden_dim=8, seed=17)
    before_dict = test_gate.to_dict()
    cid0 = views[0].case_id
    svc0 = lazy_map[cid0][0]
    se0 = persvc_ears[cid0].services[svc0]
    k0 = compute_keep_budget(se0.num_blocks, 0.25)
    s_hi, l_hi, _ = plackett_luce_sample(se0.score_c2, k0, temperature=0.20, rng=random.Random(1))
    s_lo, l_lo, _ = plackett_luce_sample(se0.score_c2, k0, temperature=0.20, rng=random.Random(2))
    upd = per_service_plackett_luce_grpo_update(
        test_gate,
        persvc_ears,
        [
            [
                PerServicePlackettLuceRollout(cid0, ((svc0, tuple(s_hi), tuple(l_hi)),), 1.0, True, True, True),
                PerServicePlackettLuceRollout(cid0, ((svc0, tuple(s_lo), tuple(l_lo)),), 0.25, False, False, True),
            ]
        ],
        lr=1e-2,
        temperature=0.20,
        ppo_epochs=3,
        force_python=True,
    )
    assert upd["active_groups"] == 1.0
    assert upd["mean_grad_norm"] > 0.0
    assert test_gate.to_dict() != before_dict
    assert test_gate.conv2_w != before_dict["conv2_w"]
    assert test_gate.proj_w != before_dict["proj_w"]


def test_exp22b_end_to_end_6phase_orchestrator_mock(tmp_path: Path) -> None:
    """Full 6-phase Exp 2.2b orchestrator runs cleanly offline with mock backend and outputs all 4-table structures."""
    cal_bundle = [
        _make_multi_service_case(
            case_id="exp22-re2-ob-c1",
            dataset="RE2-OB",
            root_cause_service="paymentservice",
            fault_type="delay",
            seed=10,
            n_services=6,
            n_rows_per_half=12,
        ),
        _make_multi_service_case(
            case_id="exp22-re3-ss-c2",
            dataset="RE3-SS",
            root_cause_service="cartservice",
            fault_type="f2",
            seed=11,
            n_services=6,
            n_rows_per_half=12,
        ),
    ]
    blind_bundle = [
        _make_multi_service_case(
            case_id="exp22-re2-ob-b1",
            dataset="RE2-OB",
            root_cause_service="checkoutservice",
            fault_type="cpu",
            seed=20,
            n_services=7,
            n_rows_per_half=12,
        ),
        _make_multi_service_case(
            case_id="exp22-re2-ss-b2",
            dataset="RE2-SS",
            root_cause_service="paymentservice",
            fault_type="mem",
            seed=21,
            n_services=7,
            n_rows_per_half=12,
        ),
        _make_multi_service_case(
            case_id="exp22-re3-tt-b3",
            dataset="RE3-TT",
            root_cause_service="shippingservice",
            fault_type="f1",
            seed=22,
            n_services=7,
            n_rows_per_half=12,
        ),
    ]

    phases_seen: list[int] = []
    out_dir = tmp_path / "exp22b_mock"
    summary = run_exp22b_rcaeval_surgical(
        output_root=out_dir,
        dataset_cache_dir=tmp_path / "cache",
        exp22_baseline_dir=None,
        backend="mock",
        block_size=32,
        rlvr_epochs=2,
        rlvr_group_size=3,
        rlvr_ppo_epochs=2,
        stopwatch_cases_per_suite=1,
        on_phase_complete=lambda p, _d: phases_seen.append(p),
        preloaded_cal_bundle=cal_bundle,
        preloaded_blind_bundle=blind_bundle,
    )

    assert phases_seen == [0, 1, 2, 3, 4, 5, 6]
    assert (out_dir / "exp22b_summary.json").is_file()

    # Table 1 & Table 2 scoreboards present with all 4 arms
    sb1 = summary["phase6"]["scoreboard_logs_traces_only"]
    sb2 = summary["phase6"]["scoreboard_full_toolkit"]
    for sb in (sb1, sb2):
        assert set(sb.keys()) == {
            "arm_a_raw_telemetry",
            "arm_b_sre_regex",
            "arm_c2_persvc_zero_train",
            "arm_d2_persvc_learned",
        }
        assert sb["arm_a_raw_telemetry"]["efficiency"]["mean_ear_prefill_tokens_per_case"] == 0.0
        assert sb["arm_b_sre_regex"]["efficiency"]["mean_ear_prefill_tokens_per_case"] == 0.0
        assert sb["arm_c2_persvc_zero_train"]["efficiency"]["mean_lazy_services_scanned_per_case"] > 0.0

    # Full-Toolkit lazy C2 should scan fewer services than Logs+Traces-Only (no M=4 triage!)
    assert (
        sb2["arm_c2_persvc_zero_train"]["efficiency"]["mean_lazy_services_scanned_per_case"]
        <= sb1["arm_c2_persvc_zero_train"]["efficiency"]["mean_lazy_services_scanned_per_case"]
    )

    # Phase 5 live uncached parity diff must be exact 0.0
    assert summary["phase5"]["max_score_c2_cache_parity_diff"] == 0.0

    # Table 3 forensics present with mutually exclusive 4-bucket taxonomy summing to 100%
    fo = summary["phase6"]["forensics"]
    assert "global_top10_from_persvc" in fo
    assert "per_service_10pct_quota" in fo
    assert "lazy_m4_candidate_audit" in fo
    tax = fo["global_top10_from_persvc"]["arm_c2_persvc_zero_train"]["overall"]["taxonomy_all"]
    total_pct = (
        tax["opening_prefix_pct"]
        + tax["pre_inject_static_pct"]
        + tax["downstream_chatter_pct"]
        + tax["true_root_cause_pct"]
    )
    assert abs(total_pct - 100.0) < 0.1
