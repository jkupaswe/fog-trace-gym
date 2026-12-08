"""Unit tests for Greenfield Experiment 2.3 (OpenRouter Frontier Headroom & Multi-Incident Shift)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from a4_memory.neural_gate import (
    CachedPerServiceEarCase,
    MockChunkedNLLHiddenScorer,
    apply_burnin_damping,
    build_cached_service_ear,
    compute_service_intensity_vector,
    compute_subspace_shift,
    select_top_k_deterministic,
)
from eval_adapters.openrouter_frontier import (
    BudgetExceededError,
    FrontierModelSpec,
    IncidentChain,
    MockDaemonDiagnosisGenerator,
    OpenRouterFrontierClient,
    UncappedAntiUUIDToolkit,
    build_arm_f0_single_shot_prompt,
    build_calibration_chains,
    build_part_b_blind_chains,
    calibrate_tau_shift,
    discover_openrouter_frontier_model,
    format_shift_eviction_tombstone,
    run_arm_f0_single_shot,
    run_arm_f3_uncapped_case,
    run_continuous_oncall_chain,
    score_part_b_policy,
    select_exp23_blind_subset,
)
from eval_adapters.rcaeval_bridge import (
    BlindCaseView,
    CaseGroundTruth,
    ToolError,
    partition_blind_stream_by_service,
)
from scripts.exp23_frontier_headroom import run_exp23


def _make_synthetic_case(
    *,
    case_id: str,
    dataset: str,
    system_short: str,
    system_name: str,
    services: list[str],
    rc_service: str,
    fault_type: str,
    secret_metric_sentinel: str = "METRIC_SENTINEL_9911",
) -> tuple[BlindCaseView, CaseGroundTruth, CachedPerServiceEarCase]:
    lines: list[str] = []
    t = 0.0
    # 12 baseline cycles + 10 fault cycles so every service has >= 6 blocks cleanly
    for cycle in range(22):
        for svc in services:
            t += 1.0
            if cycle >= 14 and svc == rc_service:
                lines.append(
                    f"[T+{t:06.1f}s] [LOG] svc={svc} | ERROR ConnectionRefusedException timeout 503 failure burst cycle={cycle} on {svc} endpoint"
                )
                lines.append(
                    f"[T+{t+0.2:06.1f}s] [TRACE] svc={svc} op=handleReq dur_ms=1450.0 status=500 span=sp{cycle}{svc[:3]} parent=root{cycle}"
                )
            else:
                lines.append(
                    f"[T+{t:06.1f}s] [LOG] svc={svc} | INFO healthy heartbeat ok status=200 latency=4ms req=req{cycle:04d}"
                )
                lines.append(
                    f"[T+{t+0.2:06.1f}s] [TRACE] svc={svc} op=ping dur_ms=4.5 status=200 span=ok{cycle}{svc[:3]} parent=root{cycle}"
                )

    stream_text = "\n".join(lines)
    bv = BlindCaseView(
        case_id=case_id,
        dataset=dataset,
        suite="RE2" if dataset.startswith("RE2") else "RE3",
        system_short=system_short,
        system_name=system_name,
        candidate_services=list(services),
        stream_text=stream_text,
        blind_metric_anomalies=[
            {
                "metric": f"{rc_service}_{secret_metric_sentinel}",
                "service": rc_service,
                "blind_anomaly_score": 99.5,
            }
        ],
        per_service_metrics={
            s: [{"metric": f"{s}_{secret_metric_sentinel}", "service": s, "blind_anomaly_score": 50.0}]
            for s in services
        },
        has_logs=True,
        has_traces=True,
        n_raw_logs=len(lines) // 2,
        n_raw_traces=len(lines) // 2,
        n_stream_events=len(lines),
        stream_duration_seconds=t,
    )
    gt = CaseGroundTruth(
        case_id=case_id,
        raw_case_name=f"RAW_SECRET_{rc_service}_{fault_type}_12345",
        dataset=dataset,
        suite=bv.suite,
        system_short=system_short,
        system_name=system_name,
        root_cause_service=rc_service,
        fault_type=fault_type,
        inject_time=1700000123.0,
        n_candidate_services=len(services),
        answer_in_candidates=True,
    )

    scorer = MockChunkedNLLHiddenScorer(block_size=16, hidden_dim=8)
    per_svc = partition_blind_stream_by_service(stream_text)
    svc_ears = {}
    for svc, stxt in per_svc.items():
        ear_case = scorer.score_stream(f"{case_id}__{svc}", stxt)
        se = build_cached_service_ear(svc, ear_case)
        # Boost post-burn-in score_c2 on true fault service to reflect realistic 0.6B contrast
        if svc == rc_service and se.num_blocks > 3:
            se.score_c2[-1] = max(se.score_c2[-1], 4.8)
            se.score_c2[-2] = max(se.score_c2[-2], 4.1)
        svc_ears[svc] = se

    pe = CachedPerServiceEarCase(
        case_id=case_id,
        model_id="mock-qwen3-0.6b",
        block_size=16,
        hidden_dim=8,
        services=svc_ears,
    )
    return bv, gt, pe


# ---------------------------------------------------------------------------
# 1. R2 Blindness & Logs+Traces-Only Enforcement
# ---------------------------------------------------------------------------


def test_r2_blindness_and_logs_traces_only_across_f0_and_f3() -> None:
    services = [f"svc-{i}" for i in range(8)]
    bv, gt, pe = _make_synthetic_case(
        case_id="exp22-re2-ob-00000001",
        dataset="RE2-OB",
        system_short="OB",
        system_name="Online Boutique",
        services=services,
        rc_service="svc-5",
        fault_type="socket",
        secret_metric_sentinel="SECRET_OS_METRIC_LEAK_XYZ",
    )

    # Arm F0 prompt must never include OS metrics or ground-truth identifiers
    msgs, meta = build_arm_f0_single_shot_prompt(bv, max_stream_tokens=48000)
    joined = "\n".join(m["content"] for m in msgs)
    assert "SECRET_OS_METRIC_LEAK_XYZ" not in joined
    assert gt.raw_case_name not in joined
    assert "1700000123" not in joined
    assert "root_cause_service" not in joined
    assert "inject_time" not in joined
    assert meta["stream_chars_included"] > 0

    # UncappedAntiUUIDToolkit (Arm F3) must strip OS metrics and raise ToolError on get_metric_anomalies
    per_svc = partition_blind_stream_by_service(bv.stream_text)
    tk = UncappedAntiUUIDToolkit(
        blind_view=bv,
        persvc_ear=pe,
        per_service_streams=per_svc,
        burnin_blocks=2,
        skim_blocks_per_service=4,
    )
    with pytest.raises(ToolError):
        tk.call("get_metric_anomalies", {})
    triage = tk.call("triage_service_logs", {})
    assert "SECRET_OS_METRIC_LEAK_XYZ" not in json.dumps(triage)
    # Must rank ALL 8 active services (uncapped — not limited to M=4!)
    assert triage["active_services_ranked"] == 8
    assert len(triage["service_summaries"]) == 8


# ---------------------------------------------------------------------------
# 2. Causal 2-Block Burn-In Damping & Honest Skim+Deep Token Accounting
# ---------------------------------------------------------------------------


def test_burnin_damping_causality_and_uncapped_ear_token_accounting() -> None:
    # Cold-start spike at block 1 (+3.5) must lose to real fault at block 5 (+1.2)
    raw = [0.0, 3.5, -0.1, 0.2, 0.1, 1.2, 0.3]
    damped = apply_burnin_damping(raw, burnin_blocks=2)
    top1 = select_top_k_deterministic(damped, 1)
    assert top1 == [5]

    # Strict causality: perturbing blocks >= 3 produces 0.0 change in blocks 0..2
    raw_pert = list(raw)
    raw_pert[3:] = [99.0, -50.0, 42.0, 10.0]
    damped_pert = apply_burnin_damping(raw_pert, burnin_blocks=2)
    assert damped[:3] == damped_pert[:3]

    # Honest skim + deep token accounting with zero double-counting
    services = [f"svc-{i}" for i in range(6)]
    bv, _gt, pe = _make_synthetic_case(
        case_id="exp22-re3-tt-00000002",
        dataset="RE3-TT",
        system_short="TT",
        system_name="Train Ticket",
        services=services,
        rc_service="svc-4",
        fault_type="f2",
    )
    per_svc = partition_blind_stream_by_service(bv.stream_text)
    tk = UncappedAntiUUIDToolkit(
        blind_view=bv,
        persvc_ear=pe,
        per_service_streams=per_svc,
        burnin_blocks=2,
        skim_blocks_per_service=2,  # 2 * 16 = 32 tok skim cap
    )
    tk.call("triage_service_logs", {})
    expected_skim = sum(min(se.prefill_tokens, 32) for se in pe.services.values())
    assert tk.skim_ear_prefill_tokens == expected_skim
    assert tk.deep_ear_prefill_tokens == 0
    assert tk.lazy_ear_prefill_tokens == expected_skim

    # Deeply inspecting svc-4 charges ONLY the remaining (full - skim) tokens once
    tk.call("inspect_logs_and_traces", {"service": "svc-4", "page": 1})
    expected_deep = max(0, pe.services["svc-4"].prefill_tokens - min(pe.services["svc-4"].prefill_tokens, 32))
    assert tk.deep_ear_prefill_tokens == expected_deep
    assert tk.lazy_ear_prefill_tokens == expected_skim + expected_deep

    # Re-inspecting svc-4 does NOT double-charge
    tk.call("inspect_logs_and_traces", {"service": "svc-4", "page": 1})
    assert tk.lazy_ear_prefill_tokens == expected_skim + expected_deep


# ---------------------------------------------------------------------------
# 3. Chained-Session Integrity, Unsupervised Shift Eviction & Stale_Anchor
# ---------------------------------------------------------------------------


def test_part_b_chain_integrity_unsupervised_eviction_and_stale_anchor() -> None:
    services = ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e"]
    bv1, gt1, pe1 = _make_synthetic_case(
        case_id="c1",
        dataset="RE2-OB",
        system_short="OB",
        system_name="Online Boutique",
        services=services,
        rc_service="svc-a",
        fault_type="cpu",
    )
    bv2, gt2, pe2 = _make_synthetic_case(
        case_id="c2",
        dataset="RE3-OB",
        system_short="OB",
        system_name="Online Boutique",
        services=services,
        rc_service="svc-b",
        fault_type="f1",
    )
    bv3, gt3, pe3 = _make_synthetic_case(
        case_id="c3",
        dataset="RE2-OB",
        system_short="OB",
        system_name="Online Boutique",
        services=services,
        rc_service="svc-a",  # Tests rc_3 == rc_1 edge case cleanly!
        fault_type="mem",
    )

    # Make Window 1 -> 2 and Window 2 -> 3 service intensity vectors strongly orthogonal
    for svc in services:
        pe1.services[svc].score_c2 = [0.0, 0.0, 5.0 if svc == "svc-a" else 0.1, 4.8 if svc == "svc-a" else 0.1]
        pe2.services[svc].score_c2 = [0.0, 0.0, 5.0 if svc == "svc-b" else 0.1, 4.8 if svc == "svc-b" else 0.1]
        pe3.services[svc].score_c2 = [0.0, 0.0, 5.0 if svc == "svc-a" else 0.1, 4.8 if svc == "svc-a" else 0.1]

    chain = IncidentChain(
        chain_id="OB-1",
        system_short="OB",
        system_name="Online Boutique",
        case_ids=("c1", "c2", "c3"),
        datasets=("RE2-OB", "RE3-OB", "RE2-OB"),
        root_cause_services=("svc-a", "svc-b", "svc-a"),
        fault_types=("cpu", "f1", "mem"),
    )
    # Corrupted ground-truth labels on chain must produce BIT-IDENTICAL S3 shift_t and eviction!
    chain_corrupted = IncidentChain(
        chain_id="OB-1",
        system_short="OB",
        system_name="Online Boutique",
        case_ids=("c1", "c2", "c3"),
        datasets=("RE2-OB", "RE3-OB", "RE2-OB"),
        root_cause_services=("CORRUPTED_X", "CORRUPTED_Y", "CORRUPTED_Z"),
        fault_types=("fake1", "fake2", "fake3"),
    )

    views = {"c1": bv1, "c2": bv2, "c3": bv3}
    ears = {"c1": pe1, "c2": pe2, "c3": pe3}
    answers = {"c1": gt1, "c2": gt2, "c3": gt3}

    # Spy generator verifying strict role alternation + eviction tombstone presence
    seen_s3_prompts: list[list[dict[str, str]]] = []
    inner_gen = MockDaemonDiagnosisGenerator()

    class _SpyGen:
        model_name = "spy-mock"

        def generate_turn(self, messages: Any) -> tuple[str, int, int, float]:
            # Assert strict system -> user -> assistant -> user alternation on EVERY turn
            assert messages[0]["role"] == "system"
            for i in range(1, len(messages)):
                expected = "user" if i % 2 == 1 else "assistant"
                assert messages[i]["role"] == expected, f"Role mismatch at {i}: {[m['role'] for m in messages]}"
            seen_s3_prompts.append([dict(m) for m in messages])
            return inner_gen.generate_turn(messages)

    run_s3 = run_continuous_oncall_chain(
        chain=chain,
        blind_views_by_id=views,
        persvc_ears_by_id=ears,
        policy_name="policy_s3_memfog_shift_eviction",
        generator=_SpyGen(),
        tau_shift=0.10,
    )
    run_s3_corrupt = run_continuous_oncall_chain(
        chain=chain_corrupted,
        blind_views_by_id=views,
        persvc_ears_by_id=ears,
        policy_name="policy_s3_memfog_shift_eviction",
        generator=MockDaemonDiagnosisGenerator(),
        tau_shift=0.10,
    )

    # Unsupervised shift decision must be bit-invariant to ground-truth corruption
    assert [w["shift_t"] for w in run_s3["windows"]] == [w["shift_t"] for w in run_s3_corrupt["windows"]]
    assert [w["evicted_prior_context"] for w in run_s3["windows"]] == [False, True, True]
    assert run_s3["windows"][1]["shift_t"] > 0.90

    # Verify tombstone appeared verbatim and Window 1 raw tool outputs were purged before Window 2
    w2_first_prompt = next(
        msgs for msgs in seen_s3_prompts if "=== TELEMETRY WINDOW 2 INGESTED ===" in msgs[-1]["content"]
    )
    joined_w2 = "\n".join(m["content"] for m in w2_first_prompt)
    assert format_shift_eviction_tombstone(run_s3["windows"][1]["shift_t"]) in joined_w2
    assert "Tool `triage_service_logs` result (Window 1)" not in joined_w2

    # Verify Stale_Anchor@1/@3 metric semantics (including rc_3 == rc_1 edge case!)
    fake_run = {
        "chain_id": "OB-1",
        "session_cortex_total_tokens": 1000,
        "session_ear_tokens": 0,
        "session_cortex_wall_seconds": 0.1,
        "windows": [
            {"window_index": 1, "case_id": "c1", "ranks": ["svc-a", "svc-b"], "tool_calls": []},
            # Window 2 active_rc=svc-b, prior_stale={svc-a}; predicting svc-a first -> Stale_Anchor@1=True!
            {"window_index": 2, "case_id": "c2", "ranks": ["svc-a", "svc-c", "svc-d"], "tool_calls": [], "shift_t": 0.95, "evicted_prior_context": False},
            # Window 3 active_rc=svc-a, prior_stale={svc-b} (svc-a excluded!); predicting svc-a first -> NOT stale!
            {"window_index": 3, "case_id": "c3", "ranks": ["svc-a", "svc-c", "svc-b"], "tool_calls": [], "shift_t": 0.95, "evicted_prior_context": False},
        ],
    }
    scored = score_part_b_policy(chains=[chain], chain_runs=[fake_run], blind_answers_by_id=answers)
    p23 = scored["post_shift_windows_2_3"]
    assert p23["n"] == 2
    assert p23["AC@1"] == pytest.approx(0.5)  # miss W2, hit W3
    assert p23["Stale_Anchor@1"] == pytest.approx(0.5)  # W2 stale (svc-a), W3 clean (svc-a is active!)
    assert p23["Stale_Anchor@3"] == pytest.approx(1.0)  # W2 has svc-a, W3 has svc-b at #3


# ---------------------------------------------------------------------------
# 4. OpenRouter Model Discovery, Disk Cache & Live USD Circuit-Breaker
# ---------------------------------------------------------------------------


def test_openrouter_discovery_disk_cache_and_usd_circuit_breaker(tmp_path: Path) -> None:
    fake_catalog = [
        # Rejected: flash / cheap non-flagship
        {
            "id": "google/gemini-3-flash-preview",
            "name": "Flash",
            "context_length": 1_000_000,
            "pricing": {"prompt": "0.0000005", "completion": "0.000003"},
            "supported_parameters": ["tools", "temperature"],
        },
        # Rejected: too expensive (> $3/1M)
        {
            "id": "anthropic/claude-opus-5",
            "name": "Opus",
            "context_length": 1_000_000,
            "pricing": {"prompt": "0.000005", "completion": "0.000025"},
            "supported_parameters": ["tools", "temperature"],
        },
        # Rejected: batch variant
        {
            "id": "openai/gpt-6.1-terra:batch",
            "name": "Terra Batch",
            "context_length": 1_050_000,
            "pricing": {"prompt": "0.0000005", "completion": "0.0000025"},
            "supported_parameters": ["tools"],
        },
        # Accepted flagship!
        {
            "id": "openai/gpt-6.1-terra",
            "name": "OpenAI: GPT-6.1 Terra",
            "context_length": 1_050_000,
            "pricing": {
                "prompt": "0.000001",
                "completion": "0.000005",
                "input_cache_read": "0.00000005",
            },
            "supported_parameters": ["tools", "seed", "reasoning", "max_tokens"],
        },
    ]
    spec = discover_openrouter_frontier_model(
        requested_model="auto",
        fetcher=lambda: fake_catalog,
    )
    assert spec.model_id == "openai/gpt-6.1-terra"
    assert spec.prompt_usd_per_1m == pytest.approx(1.0)
    assert not spec.supports("temperature")

    call_count = 0

    def _mock_transport(body: dict[str, Any]) -> dict[str, Any]:
        nonlocal call_count
        call_count += 1
        # Verify unsupported 'temperature' is omitted while 'seed' and 'reasoning' are included
        assert "temperature" not in body
        assert body["seed"] == 42
        return {
            "choices": [{"message": {"content": '{"ranks": ["svc-a"], "reasoning": "ok"}'}}],
            "usage": {
                "prompt_tokens": 10000,
                "completion_tokens": 100,
                "prompt_tokens_details": {"cached_tokens": 2000},
                "cost": 0.60,
            },
        }

    client = OpenRouterFrontierClient(
        model_spec=spec,
        api_key="test-key-never-logged",
        cache_dir=tmp_path / "api_cache",
        max_usd=1.00,
        transport=_mock_transport,
    )

    # First call: live ($0.60)
    txt1, p1, c1, _ = client.generate_turn([{"role": "user", "content": "prompt-1"}], tag="arm_f0")
    assert "svc-a" in txt1
    assert p1 == 10000 and c1 == 100
    assert call_count == 1
    assert client.total_live_cost_usd == pytest.approx(0.60)

    # Identical second call: deterministic disk cache hit ($0.00 additional live spend!)
    txt2, p2, c2, dt2 = client.generate_turn([{"role": "user", "content": "prompt-1"}], tag="arm_f0")
    assert txt2 == txt1 and p2 == p1 and c2 == c1 and dt2 == 0.0
    assert call_count == 1
    assert client.disk_cache_hits == 1
    assert client.total_live_cost_usd == pytest.approx(0.60)

    # Different prompt pushes live spend to $1.20 > $1.00 -> MUST trip BudgetExceededError immediately!
    with pytest.raises(BudgetExceededError):
        client.generate_turn([{"role": "user", "content": "prompt-2"}], tag="arm_f0")
    assert client.budget_tripped is True
    assert call_count == 2

    # Subsequent distinct call MUST be blocked pre-flight without touching transport!
    with pytest.raises(BudgetExceededError):
        client.generate_turn([{"role": "user", "content": "prompt-3"}], tag="arm_f0")
    assert call_count == 2


# ---------------------------------------------------------------------------
# 5. End-to-End Synthetic Exp 2.3 Pipeline & Real Local JSON-Only Ear Loader
# ---------------------------------------------------------------------------


def test_end_to_end_exp23_mock_pipeline(tmp_path: Path) -> None:
    exp22b_dir = tmp_path / "exp22b"
    phase0 = exp22b_dir / "phase0_split_and_export"
    phase1 = exp22b_dir / "phase1_persvc_ear_cache"
    (phase0 / "blind_views").mkdir(parents=True)
    phase1.mkdir(parents=True)

    sys_defs = {
        "OB": ("Online Boutique", ["svc-a", "svc-b", "svc-c", "svc-d", "svc-e"]),
        "SS": ("Sock Shop", ["front-end", "user", "carts", "orders", "catalogue"]),
        "TT": ("Train Ticket", ["ts-auth", "ts-route", "ts-order", "ts-train", "ts-travel"]),
    }

    blind_ids: list[str] = []
    blind_ans_rows: list[dict[str, Any]] = []
    cal_ids: list[str] = []
    cal_ans_rows: list[dict[str, Any]] = []

    for suite in ("RE2", "RE3"):
        for sys_s, (sys_n, svcs) in sys_defs.items():
            ds = f"{suite}-{sys_s}"
            # 10 blind cases per suite so indices [0, 3, 6] exist cleanly
            for i in range(10):
                cid = f"exp22-{ds.lower()}-{i:08d}"
                rc = svcs[(i + (1 if suite == "RE3" else 0)) % len(svcs)]
                bv, gt, pe = _make_synthetic_case(
                    case_id=cid,
                    dataset=ds,
                    system_short=sys_s,
                    system_name=sys_n,
                    services=svcs,
                    rc_service=rc,
                    fault_type="cpu" if suite == "RE2" else "f1",
                )
                blind_ids.append(cid)
                blind_ans_rows.append(gt.to_dict())
                if i in (0, 3, 6):
                    (phase0 / "blind_views" / f"{cid}.json").write_text(
                        json.dumps(bv.to_dict()), encoding="utf-8"
                    )
                    pe.save(phase1)
            # 2 calibration cases per suite/system (4 per system across RE2+RE3)
            for i in range(2):
                cid = f"exp22-cal-{ds.lower()}-{i:04d}"
                rc = svcs[(i + (2 if suite == "RE3" else 0)) % len(svcs)]
                _bv, gt, pe = _make_synthetic_case(
                    case_id=cid,
                    dataset=ds,
                    system_short=sys_s,
                    system_name=sys_n,
                    services=svcs,
                    rc_service=rc,
                    fault_type="mem" if suite == "RE2" else "f2",
                )
                cal_ids.append(cid)
                cal_ans_rows.append(gt.to_dict())
                pe.save(phase1)

    (phase0 / "split_manifest.json").write_text(
        json.dumps({"blind_case_ids": blind_ids, "cal_case_ids": cal_ids}),
        encoding="utf-8",
    )
    (phase0 / "blind_answers.jsonl").write_text(
        "\n".join(json.dumps(r) for r in blind_ans_rows) + "\n", encoding="utf-8"
    )
    (phase0 / "cal_answers.jsonl").write_text(
        "\n".join(json.dumps(r) for r in cal_ans_rows) + "\n", encoding="utf-8"
    )

    out_dir = tmp_path / "exp23_out"
    summary = run_exp23(
        exp22b_dir=exp22b_dir,
        out_dir=out_dir,
        max_usd=3.50,
        max_workers=2,
        use_mock=True,
    )

    assert len(summary["sub18_ids"]) == 18
    assert len(summary["part_b_chains"]) == 6
    assert summary["modal_gpu_cost_usd"] == 0.0
    assert set(summary["part_a_scores"].keys()) == {
        "arm_f0_long_context_raw_dump",
        "arm_f1_raw_toolkit",
        "arm_f2_sre_grep_toolkit",
        "arm_f3_memfog_c2_uncapped",
    }
    assert set(summary["part_b_scores"].keys()) == {
        "policy_s1_append_raw",
        "policy_s2_append_grep",
        "policy_s3_memfog_shift_eviction",
    }
    for pol_scores in summary["part_b_scores"].values():
        assert pol_scores["window1_clean_start"]["n"] == 6
        assert pol_scores["post_shift_windows_2_3"]["n"] == 12
    assert (out_dir / "exp23_summary.json").is_file()
    assert (out_dir / "exp23_report.md").is_file()


def test_real_local_persvc_json_loads_without_numpy() -> None:
    """Verify real cached Exp 2.2b `.persvc.json` loads in pure Python via `load_delta_h=False`."""
    real_cache = Path("runs/stage2b2_exp22b_rcaeval_surgical/phase1_persvc_ear_cache")
    if not real_cache.is_dir():
        pytest.skip("Local Exp 2.2b cache directory not present")
    sample = sorted(real_cache.glob("*.persvc.json"))
    if not sample:
        pytest.skip("No .persvc.json files found")
    cid = sample[0].name[: -len(".persvc.json")]
    pe = CachedPerServiceEarCase.load(real_cache, cid, load_delta_h=False)
    assert pe.case_id == cid
    assert len(pe.services) > 0
    vec = compute_service_intensity_vector(pe, sorted(pe.services.keys()), burnin_blocks=2)
    assert len(vec) == len(pe.services)
    assert compute_subspace_shift(vec, vec) == pytest.approx(0.0, abs=1e-9)
