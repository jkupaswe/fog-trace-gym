"""Blind `RCAEval` RE2/RE3 Adapter, 4-Arm Shared-Cortex Harness & Post-Hoc Forensics.

Implements Greenfield Experiment 2.2 (`eval_adapters/rcaeval_bridge.py`) under strict
`R1`–`R8` constraints:
  - `R2` Strict Blindness & Deterministic Stratified Split Lock:
      * 6 multi-source suites (`RE2-OB`, `RE2-SS`, `RE2-TT`, `RE3-OB`, `RE3-SS`, `RE3-TT`),
      * `15` calibration cases (`2–3`/suite) & `60` blind test cases (`10`/suite, stratified
        across `RE2` `cpu, mem, disk, delay, loss, socket` and `RE3` `f1..f5`), `0` overlap.
      * `BlindCaseView` contains ZERO `root_cause_service`, `fault_type`, `inject_time`, or
        answer-bearing directory names; ground truth lives strictly in separate answer/forensic
        files loaded ONLY post-hoc.
  - `R4` Clean Base Cortex:
      * Shared base `Qwen/Qwen3-4B` (ZERO LoRA adapters, `enable_thinking=False`) with the
        exact same prompt, lightweight `BlindCaseToolkit` (`list_services`,
        `get_metric_anomalies`, `inspect_logs_and_traces`, `submit`), `max_steps=5`, and
        identical per-step context cap across all 4 arms (`Arm A` Raw, `Arm B` Regex,
        `Arm C` 0.6B Raw-NLL Top-10%, `Arm D` 0.6B 1D-Causal-Conv Top-10%).
  - Official `RCAEval` service-level scoring (`AC@1`, `AC@3`, `AC@5`, `Avg@5`, `Chance@5`,
    `Lift@5`, `Inspected@root`) + read-only Step 2 Span Recall, Signal Concentration Lift,
    Failure-Mode Taxonomy (`(a)` Opening Prefix, `(b)` Pre-Inject Static/UUID, `(c)` Post-Inject
    Downstream Chatter, `(d)` True Root-Cause Spans), and `0.6B` Hidden-State Cosine-Drift Probe.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import time
from typing import Any, Protocol

from a4_memory.neural_gate import (
    CachedEarCase,
    CachedPerServiceEarCase,
    CachedServiceEar,
    DEFAULT_KEEP_FRACTION,
    compute_hidden_cosine_drift_scores,
    compute_keep_budget,
    compute_mrr5_reward,
    render_selected_blocks,
    select_top_k_deterministic,
)
from scripts.colab_trace_surprise import compute_roc_auc

RCAEVAL_HF_REPO_ID: str = "phamquiluan/RCAEval"

RCAEVAL_SUITES: tuple[str, ...] = (
    "RE2-OB",
    "RE2-SS",
    "RE2-TT",
    "RE3-OB",
    "RE3-SS",
    "RE3-TT",
)

SUITE_SYSTEM_MAP: Mapping[str, tuple[str, str]] = {
    "RE2-OB": ("RE2", "Online Boutique"),
    "RE2-SS": ("RE2", "Sock Shop"),
    "RE2-TT": ("RE2", "Train Ticket"),
    "RE3-OB": ("RE3", "Online Boutique"),
    "RE3-SS": ("RE3", "Sock Shop"),
    "RE3-TT": ("RE3", "Train Ticket"),
}

RE2_FAULT_ORDER: tuple[str, ...] = ("cpu", "mem", "disk", "delay", "loss", "socket")
RE3_FAULT_ORDER: tuple[str, ...] = ("f1", "f2", "f3", "f4", "f5")

# Stratified 15 calibration cases across all 6 suites (2-3 per suite, sum = 15)
CAL_COUNTS_PER_SUITE: Mapping[str, int] = {
    "RE2-OB": 3,
    "RE2-SS": 2,
    "RE2-TT": 3,
    "RE3-OB": 2,
    "RE3-SS": 3,
    "RE3-TT": 2,
}
BLIND_COUNT_PER_SUITE: int = 10

# Forbidden ground-truth keys that MUST NEVER appear inside BlindCaseView
FORBIDDEN_BLIND_KEYS: frozenset[str] = frozenset(
    {
        "root_cause_service",
        "fault_type",
        "fault",
        "inject_time",
        "raw_case_name",
        "raw_case_dir",
        "case_dir",
        "answer",
    }
)

# Arm B SRE Regex / grep pattern (verbatim specification)
SRE_REGEX_PATTERN: str = r"ERROR|WARN|Exception|Traceback|timeout|refused|50[0-9]|fail"
SRE_REGEX = re.compile(SRE_REGEX_PATTERN, re.IGNORECASE)

# High-entropy / UUID / hex / timestamp detector used strictly inside post-hoc forensics (Step 2)
_UUID_HEX_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}|\b[0-9a-f]{12,}\b",
    re.IGNORECASE,
)

# Bounded chronological stream ceilings (100% blind uniform stride)
DEFAULT_MAX_LOG_ROWS_WITH_TRACES: int = 1200
DEFAULT_MAX_TRACE_ROWS: int = 600
DEFAULT_MAX_LOG_ROWS_NO_TRACES: int = 1800

# Identical per-step tool output cap across all 4 arms (~12,288 tokens max)
DEFAULT_MAX_TOOL_CHARS: int = 36000
DEFAULT_MAX_AGENT_STEPS: int = 5


# ---------------------------------------------------------------------------
# Official RCAEval Service Normalization & Scoring Helpers
# ---------------------------------------------------------------------------


def to_service(name: str) -> str:
    """Official `RCAEval.benchmark.scoring.to_service`: folds `-db` containers into parent service."""
    return str(name).strip().lower().split("_")[0].replace("-db", "")


def normalize_service_ranks(ranks: Sequence[str]) -> list[str]:
    """Deduplicated service-level ranking preserving first occurrence (`RCAEval` convention)."""
    out: list[str] = []
    for raw in ranks:
        svc = to_service(raw)
        if svc and svc not in out:
            out.append(svc)
    return out


from datetime import datetime, timezone


def _to_unix_seconds(val: Any) -> float | None:
    """Convert datetime, ISO-8601 string, or Unix s/ms/us/ns numeric into float Unix seconds."""
    if val is None:
        return None
    if isinstance(val, datetime):
        dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
        x = float(dt.timestamp())
        return x if (math.isfinite(x) and x > 0.0) else None
    try:
        x = float(val)
    except (TypeError, ValueError):
        if isinstance(val, str):
            s = val.strip()
            if s:
                try:
                    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=timezone.utc)
                    ts = float(dt.timestamp())
                    return ts if (math.isfinite(ts) and ts > 0.0) else None
                except ValueError:
                    return None
        return None
    if not math.isfinite(x) or x <= 0.0:
        return None
    if x > 1e17:
        return x / 1e9
    if x > 1e14:
        return x / 1e6
    if x > 1e11:
        return x / 1e3
    return x


def _stable_hash(seed: int, text: str) -> str:
    return hashlib.sha256(f"{int(seed)}:{text}".encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Data Contracts: Split, Blind View, Ground Truth & Forensic Span Sidecar
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CaseIndexRecord:
    """Metadata row from `phamquiluan/RCAEval/cases.parquet`."""

    raw_case_name: str
    dataset: str
    suite: str
    system_short: str
    system_name: str
    root_cause_service: str
    fault_type: str
    inject_time: float
    has_logs: bool
    has_traces: bool
    n_logs: int = 0
    n_traces: int = 0
    n_metrics: int = 0


@dataclass(frozen=True)
class CaseGroundTruth:
    """Ground-truth answer stored strictly outside `BlindCaseView` (`R2`)."""

    case_id: str
    raw_case_name: str
    dataset: str
    suite: str
    system_short: str
    system_name: str
    root_cause_service: str
    fault_type: str
    inject_time: float
    n_candidate_services: int
    answer_in_candidates: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "raw_case_name": self.raw_case_name,
            "dataset": self.dataset,
            "suite": self.suite,
            "system_short": self.system_short,
            "system_name": self.system_name,
            "root_cause_service": self.root_cause_service,
            "fault_type": self.fault_type,
            "inject_time": float(self.inject_time),
            "n_candidate_services": int(self.n_candidate_services),
            "answer_in_candidates": bool(self.answer_in_candidates),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CaseGroundTruth:
        return cls(
            case_id=str(data["case_id"]),
            raw_case_name=str(data["raw_case_name"]),
            dataset=str(data["dataset"]),
            suite=str(data["suite"]),
            system_short=str(data["system_short"]),
            system_name=str(data["system_name"]),
            root_cause_service=str(data["root_cause_service"]),
            fault_type=str(data["fault_type"]),
            inject_time=float(data["inject_time"]),
            n_candidate_services=int(data["n_candidate_services"]),
            answer_in_candidates=bool(data["answer_in_candidates"]),
        )


@dataclass(frozen=True)
class StreamSpanMeta:
    """Out-of-band forensic metadata per serialized stream line (NEVER shown to agent/ear)."""

    char_start: int
    char_end: int
    t_unix: float
    service_norm: str
    event_kind: str  # "log" or "trace"
    high_entropy_alnum: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "char_start": int(self.char_start),
            "char_end": int(self.char_end),
            "t_unix": float(self.t_unix),
            "service_norm": self.service_norm,
            "event_kind": self.event_kind,
            "high_entropy_alnum": bool(self.high_entropy_alnum),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> StreamSpanMeta:
        return cls(
            char_start=int(data["char_start"]),
            char_end=int(data["char_end"]),
            t_unix=float(data["t_unix"]),
            service_norm=str(data["service_norm"]),
            event_kind=str(data["event_kind"]),
            high_entropy_alnum=bool(data["high_entropy_alnum"]),
        )


@dataclass
class BlindCaseView:
    """Strictly blind anonymized case view (`R2`): ZERO root cause, fault type, or inject time."""

    case_id: str
    dataset: str
    suite: str
    system_short: str
    system_name: str
    candidate_services: list[str]
    stream_text: str
    blind_metric_anomalies: list[dict[str, Any]]
    per_service_metrics: dict[str, list[dict[str, Any]]]
    has_logs: bool
    has_traces: bool
    n_raw_logs: int
    n_raw_traces: int
    n_stream_events: int
    stream_duration_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "rcaeval_blind_case_v1",
            "case_id": self.case_id,
            "dataset": self.dataset,
            "suite": self.suite,
            "system_short": self.system_short,
            "system_name": self.system_name,
            "candidate_services": list(self.candidate_services),
            "stream_text": self.stream_text,
            "blind_metric_anomalies": list(self.blind_metric_anomalies),
            "per_service_metrics": {k: list(v) for k, v in self.per_service_metrics.items()},
            "has_logs": bool(self.has_logs),
            "has_traces": bool(self.has_traces),
            "n_raw_logs": int(self.n_raw_logs),
            "n_raw_traces": int(self.n_raw_traces),
            "n_stream_events": int(self.n_stream_events),
            "stream_duration_seconds": round(float(self.stream_duration_seconds), 2),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BlindCaseView:
        return cls(
            case_id=str(data["case_id"]),
            dataset=str(data["dataset"]),
            suite=str(data["suite"]),
            system_short=str(data["system_short"]),
            system_name=str(data["system_name"]),
            candidate_services=[str(s) for s in data["candidate_services"]],
            stream_text=str(data["stream_text"]),
            blind_metric_anomalies=[dict(r) for r in data["blind_metric_anomalies"]],
            per_service_metrics={
                str(k): [dict(r) for r in v] for k, v in data["per_service_metrics"].items()
            },
            has_logs=bool(data["has_logs"]),
            has_traces=bool(data["has_traces"]),
            n_raw_logs=int(data["n_raw_logs"]),
            n_raw_traces=int(data["n_raw_traces"]),
            n_stream_events=int(data["n_stream_events"]),
            stream_duration_seconds=float(data.get("stream_duration_seconds", 0.0)),
        )


def assert_blind_view_clean(
    blind_view: BlindCaseView,
    ground_truth: CaseGroundTruth | None = None,
) -> None:
    """Hard `R2` blindness guard asserting zero ground-truth leakage in `BlindCaseView`."""
    payload = blind_view.to_dict()

    def _walk_keys(obj: Any) -> None:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                if str(k).strip().lower() in FORBIDDEN_BLIND_KEYS:
                    raise AssertionError(
                        f"R2 blindness violation: forbidden key {k!r} found in BlindCaseView!"
                    )
                _walk_keys(v)
        elif isinstance(obj, list):
            for item in obj:
                _walk_keys(item)

    _walk_keys(payload)
    if ground_truth is not None:
        if ground_truth.raw_case_name and ground_truth.raw_case_name in blind_view.case_id:
            raise AssertionError(
                f"R2 blindness violation: raw case name {ground_truth.raw_case_name!r} leaked into case_id!"
            )
        meta_only = json.dumps(
            {
                "case_id": blind_view.case_id,
                "dataset": blind_view.dataset,
                "system_name": blind_view.system_name,
            }
        )
        if ground_truth.raw_case_name and ground_truth.raw_case_name in meta_only:
            raise AssertionError("R2 blindness violation: raw case name leaked into blind metadata!")


# ---------------------------------------------------------------------------
# Deterministic Stratified 15-Cal / 60-Blind Split Lock (R2)
# ---------------------------------------------------------------------------


def make_anonymized_case_id(dataset: str, raw_case_name: str, *, seed: int = 42) -> str:
    """Deterministic anonymized case ID containing zero answer-bearing strings."""
    slug = str(dataset).strip().lower().replace("_", "-")
    digest = _stable_hash(seed, f"{slug}:{raw_case_name}")[:8]
    return f"exp22-{slug}-{digest}"


def _pick_stratified_from_pool(
    pool: Sequence[CaseIndexRecord],
    n_pick: int,
    *,
    fault_order: Sequence[str],
    seed: int,
) -> list[CaseIndexRecord]:
    """Deterministically pick `n_pick` cases stratified across fault types & services."""
    if len(pool) < n_pick:
        raise ValueError(f"Pool size {len(pool)} < requested n_pick={n_pick}")
    by_fault: dict[str, list[CaseIndexRecord]] = {}
    for rec in pool:
        by_fault.setdefault(rec.fault_type.lower(), []).append(rec)
    for f_key in by_fault:
        by_fault[f_key].sort(
            key=lambda r: _stable_hash(seed, f"order:{r.dataset}:{r.raw_case_name}")
        )

    ordered_faults = [f for f in fault_order if f in by_fault] + sorted(
        f for f in by_fault if f not in fault_order
    )
    picked: list[CaseIndexRecord] = []
    picked_raw: set[str] = set()
    svc_counts: dict[str, int] = {}

    # Round-robin across fault strata, preferring under-represented services within each stratum
    while len(picked) < n_pick:
        progressed = False
        for f_key in ordered_faults:
            if len(picked) >= n_pick:
                break
            candidates = [r for r in by_fault[f_key] if r.raw_case_name not in picked_raw]
            if not candidates:
                continue
            candidates.sort(
                key=lambda r: (
                    svc_counts.get(to_service(r.root_cause_service), 0),
                    _stable_hash(seed, f"pick:{r.dataset}:{r.raw_case_name}"),
                )
            )
            chosen = candidates[0]
            picked.append(chosen)
            picked_raw.add(chosen.raw_case_name)
            svc_norm = to_service(chosen.root_cause_service)
            svc_counts[svc_norm] = svc_counts.get(svc_norm, 0) + 1
            progressed = True
        if not progressed:
            break
    if len(picked) != n_pick:
        raise RuntimeError(f"Stratified picker selected {len(picked)} != {n_pick} cases")
    return picked


def build_stratified_rcaeval_split(
    records: Sequence[CaseIndexRecord],
    *,
    cal_counts_per_suite: Mapping[str, int] = CAL_COUNTS_PER_SUITE,
    blind_count_per_suite: int = BLIND_COUNT_PER_SUITE,
    seed: int = 42,
) -> tuple[list[tuple[str, CaseIndexRecord]], list[tuple[str, CaseIndexRecord]]]:
    """Lock deterministic stratified `15` cal + `60` blind split across all 6 RE2/RE3 suites (`R2`).

    Returns `(cal_items, blind_items)` where each entry is `(anonymized_case_id, CaseIndexRecord)`.
    Hard-asserts `0` overlap in both raw case names and anonymized case IDs.
    """
    by_suite: dict[str, list[CaseIndexRecord]] = {s: [] for s in RCAEVAL_SUITES}
    for rec in records:
        ds = str(rec.dataset).strip().upper()
        if ds in by_suite and bool(rec.has_logs):
            by_suite[ds].append(rec)

    cal_items: list[tuple[str, CaseIndexRecord]] = []
    blind_items: list[tuple[str, CaseIndexRecord]] = []

    for suite_ds in RCAEVAL_SUITES:
        pool = by_suite[suite_ds]
        n_blind = int(blind_count_per_suite)
        n_cal = int(cal_counts_per_suite.get(suite_ds, 0))
        if len(pool) < n_blind + n_cal:
            raise ValueError(
                f"Suite {suite_ds} has only {len(pool)} log-bearing cases, need {n_blind + n_cal}"
            )
        fault_order = RE2_FAULT_ORDER if suite_ds.startswith("RE2") else RE3_FAULT_ORDER
        blind_sel = _pick_stratified_from_pool(
            pool, n_blind, fault_order=fault_order, seed=seed
        )
        blind_raw_set = {r.raw_case_name for r in blind_sel}
        rem_pool = [r for r in pool if r.raw_case_name not in blind_raw_set]
        cal_sel = _pick_stratified_from_pool(
            rem_pool, n_cal, fault_order=fault_order, seed=seed + 101
        )

        # Deterministic anonymized order (independent of answer-bearing names!)
        for r in sorted(
            cal_sel, key=lambda x: make_anonymized_case_id(x.dataset, x.raw_case_name, seed=seed)
        ):
            cal_items.append((make_anonymized_case_id(r.dataset, r.raw_case_name, seed=seed), r))
        for r in sorted(
            blind_sel, key=lambda x: make_anonymized_case_id(x.dataset, x.raw_case_name, seed=seed)
        ):
            blind_items.append((make_anonymized_case_id(r.dataset, r.raw_case_name, seed=seed), r))

    cal_raw = {r.raw_case_name for _, r in cal_items}
    blind_raw = {r.raw_case_name for _, r in blind_items}
    cal_ids = {cid for cid, _ in cal_items}
    blind_ids = {cid for cid, _ in blind_items}

    if cal_raw & blind_raw:
        raise AssertionError(f"R2 overlap in raw case names: {sorted(cal_raw & blind_raw)}")
    if cal_ids & blind_ids:
        raise AssertionError(f"R2 overlap in case_ids: {sorted(cal_ids & blind_ids)}")
    if len(cal_ids) != len(cal_items) or len(blind_ids) != len(blind_items):
        raise AssertionError("Duplicate anonymized case_ids detected!")

    return cal_items, blind_items


# ---------------------------------------------------------------------------
# HuggingFace `phamquiluan/RCAEval` Parquet Loading & Caching (R8)
# ---------------------------------------------------------------------------


def load_rcaeval_cases_index(cache_dir: Path | str) -> list[CaseIndexRecord]:
    """Download/load `phamquiluan/RCAEval/cases.parquet` into `cache_dir`."""
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    c_dir = Path(cache_dir)
    c_dir.mkdir(parents=True, exist_ok=True)
    idx_path = c_dir / "cases.parquet"
    if not idx_path.is_file():
        from huggingface_hub import hf_hub_download  # type: ignore[import-not-found]

        hf_hub_download(
            repo_id=RCAEVAL_HF_REPO_ID,
            repo_type="dataset",
            filename="cases.parquet",
            local_dir=str(c_dir),
        )

    table = pq.read_table(idx_path)
    rows = table.to_pylist()
    records: list[CaseIndexRecord] = []
    for row in rows:
        ds = str(row.get("dataset", "")).strip().upper()
        if ds not in SUITE_SYSTEM_MAP:
            continue
        suite, sys_name = SUITE_SYSTEM_MAP[ds]
        sys_short = ds.split("-")[-1]
        records.append(
            CaseIndexRecord(
                raw_case_name=str(row["case"]).strip(),
                dataset=ds,
                suite=suite,
                system_short=sys_short,
                system_name=sys_name,
                root_cause_service=to_service(str(row.get("root_cause_service", ""))),
                fault_type=str(row.get("fault", "")).strip().lower(),
                inject_time=float(row.get("inject_time") or 0.0),
                has_logs=bool(row.get("has_logs", False)),
                has_traces=bool(row.get("has_traces", False)),
                n_logs=int(row.get("n_logs") or 0),
                n_traces=int(row.get("n_traces") or 0),
                n_metrics=int(row.get("n_metrics") or 0),
            )
        )
    return records


def ensure_selected_cases_cached(
    cache_dir: Path | str,
    raw_case_names: Sequence[str],
) -> Path:
    """Download ONLY the selected `75` case directories from `phamquiluan/RCAEval` if not cached."""
    c_dir = Path(cache_dir)
    c_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        name
        for name in raw_case_names
        if not ((c_dir / name / "metrics.parquet").is_file() and (c_dir / name / "logs.parquet").is_file())
    ]
    if missing:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

        patterns = [f"{name}/*" for name in missing]
        print(
            f"[rcaeval] Downloading {len(missing)}/{len(raw_case_names)} selected cases from "
            f"{RCAEVAL_HF_REPO_ID} -> {c_dir}...",
            flush=True,
        )
        snapshot_download(
            repo_id=RCAEVAL_HF_REPO_ID,
            repo_type="dataset",
            allow_patterns=patterns,
            local_dir=str(c_dir),
        )
    else:
        print(
            f"[rcaeval] All {len(raw_case_names)} selected cases already cached in {c_dir}.",
            flush=True,
        )
    return c_dir


# ---------------------------------------------------------------------------
# Blind Telemetry Parsing: Metrics Summary + Chronological Log/Trace Stream
# ---------------------------------------------------------------------------


def _uniform_stride_indices(n: int, cap: int) -> list[int]:
    """Strictly blind chronological uniform stride (`0..n-1`, at most `cap` items)."""
    if n <= cap:
        return list(range(n))
    if cap <= 1:
        return [n - 1] if n > 0 else []
    step = float(n - 1) / float(cap - 1)
    seen: set[int] = set()
    out: list[int] = []
    for i in range(cap):
        idx = min(n - 1, max(0, int(round(i * step))))
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def compute_blind_metric_summary_from_columns(
    times: Sequence[float],
    metric_columns: Mapping[str, Sequence[float | None]],
    *,
    top_k_global: int = 40,
) -> tuple[list[str], list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Compute strictly blind unsupervised metric anomalies (ZERO `inject_time` access!).

    Follows `RCAEval/agent/export.py` column conventions:
      - drops `time`, `time.1`, and `*_latency-50`
      - renames `*_latency-90` -> `*_latency`
      - derives `candidate_services` strictly from metric headers via `to_service(col)`.
    """
    t_vals = [float(t) for t in times if t is not None and math.isfinite(float(t))]
    t_min = min(t_vals) if t_vals else 0.0

    normalized_cols: dict[str, list[float | None]] = {}
    for raw_col, seq in metric_columns.items():
        c = str(raw_col).strip()
        if c in ("time", "time.1") or c.endswith("_latency-50"):
            continue
        if c.endswith("_latency-90"):
            c = c[: -len("-90")]
        if c not in normalized_cols:
            normalized_cols[c] = list(seq)

    candidate_services = sorted({to_service(c) for c in normalized_cols if to_service(c)})
    all_rows: list[dict[str, Any]] = []
    per_svc: dict[str, list[dict[str, Any]]] = {s: [] for s in candidate_services}

    for col_name, raw_seq in normalized_cols.items():
        # Forward-fill then back-fill then 0.0 (same null policy as RCAEval README)
        clean: list[float] = []
        last_v: float | None = None
        for v in raw_seq:
            if v is not None and isinstance(v, (int, float)) and math.isfinite(float(v)):
                last_v = float(v)
                clean.append(last_v)
            else:
                clean.append(last_v if last_v is not None else float("nan"))
        # Back-fill leading NaNs
        first_valid = next((v for v in clean if math.isfinite(v)), 0.0)
        vals = [v if math.isfinite(v) else first_valid for v in clean]
        n = len(vals)
        if n < 4:
            continue

        med = float(statistics.median(vals))
        abs_dev = [abs(v - med) for v in vals]
        mad = float(statistics.median(abs_dev))
        std = float(statistics.pstdev(vals))
        scale = 1.4826 * mad if mad > 1e-9 else std

        mid = n // 2
        early_mean = sum(vals[:mid]) / float(max(1, mid))
        late_mean = sum(vals[mid:]) / float(max(1, n - mid))
        v_min = min(vals)
        v_max = max(vals)
        peak_idx = max(range(n), key=lambda i: abs(vals[i] - med))
        peak_val = vals[peak_idx]
        peak_rel_s = (
            round(float(times[peak_idx]) - t_min, 1)
            if peak_idx < len(times) and times[peak_idx] is not None
            else float(peak_idx)
        )

        if scale > 1e-9:
            max_z = abs(peak_val - med) / scale
            shift_z = (late_mean - early_mean) / (scale + 1e-6)
        else:
            max_z = 0.0
            shift_z = 0.0

        blind_score = max(min(max_z, 500.0), min(abs(shift_z) * 3.0, 500.0))
        svc = to_service(col_name)
        entry = {
            "metric": col_name,
            "service": svc,
            "blind_anomaly_score": round(float(blind_score), 3),
            "robust_z_max": round(float(min(max_z, 500.0)), 3),
            "late_minus_early_z": round(float(max(-500.0, min(500.0, shift_z))), 3),
            "early_mean": round(float(early_mean), 4),
            "late_mean": round(float(late_mean), 4),
            "median": round(float(med), 4),
            "min": round(float(v_min), 4),
            "max": round(float(v_max), 4),
            "peak_rel_s": float(peak_rel_s),
        }
        all_rows.append(entry)
        if svc in per_svc:
            per_svc[svc].append(entry)

    all_rows.sort(key=lambda r: (-float(r["blind_anomaly_score"]), r["metric"]))
    for svc in per_svc:
        per_svc[svc].sort(key=lambda r: (-float(r["blind_anomaly_score"]), r["metric"]))

    return candidate_services, all_rows[: int(top_k_global)], per_svc


def _is_high_entropy_alnum(text: str) -> bool:
    """Post-hoc forensic detector for UUID / hex / high-entropy alphanumeric noise spans."""
    if _UUID_HEX_RE.search(text):
        return True
    toks = text.split()
    if not toks:
        return False
    mixed = sum(
        1 for tok in toks if any(c.isdigit() for c in tok) and any(c.isalpha() for c in tok) and len(tok) >= 6
    )
    return (mixed / float(len(toks))) >= 0.25


def serialize_blind_telemetry_stream(
    log_rows: Sequence[tuple[float, str, str]],
    trace_rows: Sequence[tuple[float, str, str, float, str, str, str]],
    *,
    max_log_rows_with_traces: int = DEFAULT_MAX_LOG_ROWS_WITH_TRACES,
    max_trace_rows: int = DEFAULT_MAX_TRACE_ROWS,
    max_log_rows_no_traces: int = DEFAULT_MAX_LOG_ROWS_NO_TRACES,
) -> tuple[str, list[StreamSpanMeta], float]:
    """Build strictly blind chronological log+trace text stream + out-of-band forensic sidecar.

    `log_rows`: `(t_unix, service_raw, message)`
    `trace_rows`: `(t_unix, service_raw, operation, duration_ms, status, span_id, parent_span_id)`
    """
    logs_sorted = sorted(log_rows, key=lambda r: r[0])
    traces_sorted = sorted(trace_rows, key=lambda r: r[0])

    has_traces = len(traces_sorted) > 0
    log_cap = max_log_rows_with_traces if has_traces else max_log_rows_no_traces
    log_idx = _uniform_stride_indices(len(logs_sorted), log_cap)
    trace_idx = _uniform_stride_indices(len(traces_sorted), max_trace_rows) if has_traces else []

    events: list[tuple[float, int, str, str, str, bool]] = []
    for i in log_idx:
        t_u, svc_raw, msg = logs_sorted[i]
        svc = to_service(svc_raw) if svc_raw else "unknown"
        clean_msg = " ".join(str(msg).split())[:220]
        events.append((float(t_u), 0, "log", svc, clean_msg, _is_high_entropy_alnum(clean_msg)))

    for i in trace_idx:
        t_u, svc_raw, op, dur_ms, status, span_id, parent_id = traces_sorted[i]
        svc = to_service(svc_raw) if svc_raw else "unknown"
        clean_op = " ".join(str(op).split())[:80]
        body = (
            f"op={clean_op} dur_ms={float(dur_ms):.1f} status={status} "
            f"span={str(span_id)[:16]} parent={str(parent_id)[:16]}"
        )
        events.append((float(t_u), 1, "trace", svc, body, _is_high_entropy_alnum(body)))

    events.sort(key=lambda e: (e[0], e[1]))
    if not events:
        return "", [], 0.0

    t_min = events[0][0]
    t_max = events[-1][0]
    duration_s = max(0.0, t_max - t_min)

    parts: list[str] = []
    metas: list[StreamSpanMeta] = []
    cursor = 0
    for idx, (t_u, _ord, kind, svc, body, hi_ent) in enumerate(events):
        rel_s = max(0.0, t_u - t_min)
        if kind == "log":
            line = f"[T+{rel_s:06.1f}s] [LOG] svc={svc} | {body}"
        else:
            line = f"[T+{rel_s:06.1f}s] [TRACE] svc={svc} {body}"
        if idx > 0:
            parts.append("\n")
            cursor += 1
        c_start = cursor
        parts.append(line)
        cursor += len(line)
        metas.append(
            StreamSpanMeta(
                char_start=c_start,
                char_end=cursor,
                t_unix=float(t_u),
                service_norm=svc,
                event_kind=kind,
                high_entropy_alnum=bool(hi_ent),
            )
        )

    return "".join(parts), metas, float(duration_s)


def _pick_first_col(cols: Sequence[str], candidates: Sequence[str]) -> str | None:
    lower_map = {str(c).strip().lower(): str(c) for c in cols}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def load_case_from_parquet(
    case_dir: Path | str,
    *,
    case_id: str,
    record: CaseIndexRecord,
) -> tuple[BlindCaseView, CaseGroundTruth, list[StreamSpanMeta]]:
    """Load one cached `RCAEval` Parquet directory into `(BlindCaseView, GroundTruth, SpanMeta)`."""
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    c_dir = Path(case_dir)
    # 1. Metrics
    m_table = pq.read_table(c_dir / "metrics.parquet")
    m_dict = m_table.to_pydict()
    time_col = _pick_first_col(m_table.column_names, ["time", "timestamp"])
    raw_times = m_dict.get(time_col, []) if time_col else []
    times = [_to_unix_seconds(t) or float(i) for i, t in enumerate(raw_times)]
    metric_cols = {k: v for k, v in m_dict.items() if k != time_col}
    candidate_services, top_metrics, per_svc_metrics = compute_blind_metric_summary_from_columns(
        times, metric_cols
    )

    # 2. Logs
    log_rows: list[tuple[float, str, str]] = []
    n_raw_logs = 0
    logs_path = c_dir / "logs.parquet"
    if logs_path.is_file():
        l_table = pq.read_table(logs_path)
        l_cols = l_table.column_names
        ts_c = _pick_first_col(l_cols, ["timestamp", "time"])
        svc_c = _pick_first_col(l_cols, ["container_name", "service", "container", "serviceName"])
        msg_c = _pick_first_col(l_cols, ["message", "log", "msg"])
        if ts_c is not None and msg_c is not None:
            ts_list = l_table[ts_c].to_pylist()
            svc_list = l_table[svc_c].to_pylist() if svc_c is not None else [""] * len(ts_list)
            msg_list = l_table[msg_c].to_pylist()
            n_raw_logs = len(ts_list)
            for t_raw, s_raw, m_raw in zip(ts_list, svc_list, msg_list):
                tu = _to_unix_seconds(t_raw)
                if tu is None:
                    continue
                log_rows.append((tu, str(s_raw or ""), str(m_raw or "")))

    # 3. Traces (OB & TT)
    trace_rows: list[tuple[float, str, str, float, str, str, str]] = []
    n_raw_traces = 0
    traces_path = c_dir / "traces.parquet"
    if traces_path.is_file():
        t_table = pq.read_table(traces_path)
        t_cols = t_table.column_names
        ts_c = _pick_first_col(t_cols, ["startTime", "startTimeMillis", "time", "timestamp"])
        svc_c = _pick_first_col(t_cols, ["serviceName", "service", "container_name"])
        op_c = _pick_first_col(t_cols, ["operationName", "methodName", "operation"])
        dur_c = _pick_first_col(t_cols, ["duration", "durationMs"])
        st_c = _pick_first_col(t_cols, ["statusCode", "status"])
        sp_c = _pick_first_col(t_cols, ["spanID", "spanId"])
        pa_c = _pick_first_col(t_cols, ["parentSpanID", "parentSpanId"])
        if ts_c is not None:
            n_raw_traces = t_table.num_rows
            ts_list = t_table[ts_c].to_pylist()
            svc_list = t_table[svc_c].to_pylist() if svc_c else [""] * n_raw_traces
            op_list = t_table[op_c].to_pylist() if op_c else [""] * n_raw_traces
            dur_list = t_table[dur_c].to_pylist() if dur_c else [0.0] * n_raw_traces
            st_list = t_table[st_c].to_pylist() if st_c else [""] * n_raw_traces
            sp_list = t_table[sp_c].to_pylist() if sp_c else [""] * n_raw_traces
            pa_list = t_table[pa_c].to_pylist() if pa_c else [""] * n_raw_traces
            for t_raw, s_raw, o_raw, d_raw, st_raw, sp_raw, pa_raw in zip(
                ts_list, svc_list, op_list, dur_list, st_list, sp_list, pa_list
            ):
                tu = _to_unix_seconds(t_raw)
                if tu is None:
                    continue
                try:
                    dur_ms = float(d_raw) / 1000.0 if (d_raw is not None and dur_c == "duration") else float(d_raw or 0.0)
                except (TypeError, ValueError):
                    dur_ms = 0.0
                trace_rows.append(
                    (
                        tu,
                        str(s_raw or ""),
                        str(o_raw or ""),
                        dur_ms,
                        str(st_raw if st_raw is not None else ""),
                        str(sp_raw or ""),
                        str(pa_raw or ""),
                    )
                )

    stream_text, span_metas, duration_s = serialize_blind_telemetry_stream(log_rows, trace_rows)

    # Ensure candidate_services is non-empty even on sparse synthetic fixtures
    if not candidate_services:
        candidate_services = sorted({m.service_norm for m in span_metas if m.service_norm and m.service_norm != "unknown"})

    blind_view = BlindCaseView(
        case_id=str(case_id),
        dataset=record.dataset,
        suite=record.suite,
        system_short=record.system_short,
        system_name=record.system_name,
        candidate_services=candidate_services,
        stream_text=stream_text,
        blind_metric_anomalies=top_metrics,
        per_service_metrics=per_svc_metrics,
        has_logs=len(log_rows) > 0,
        has_traces=len(trace_rows) > 0,
        n_raw_logs=int(n_raw_logs),
        n_raw_traces=int(n_raw_traces),
        n_stream_events=len(span_metas),
        stream_duration_seconds=float(duration_s),
    )

    rc_norm = to_service(record.root_cause_service)
    gt = CaseGroundTruth(
        case_id=str(case_id),
        raw_case_name=record.raw_case_name,
        dataset=record.dataset,
        suite=record.suite,
        system_short=record.system_short,
        system_name=record.system_name,
        root_cause_service=rc_norm,
        fault_type=record.fault_type,
        inject_time=float(record.inject_time),
        n_candidate_services=len(candidate_services),
        answer_in_candidates=(rc_norm in candidate_services),
    )
    assert_blind_view_clean(blind_view, gt)
    return blind_view, gt, span_metas


# ---------------------------------------------------------------------------
# Arm B SRE Regex Block Selector (Exact 10% Token Budget)
# ---------------------------------------------------------------------------


def select_sre_regex_blocks(
    stream_text: str,
    block_char_spans: Sequence[tuple[int, int]],
    *,
    keep_fraction: float = DEFAULT_KEEP_FRACTION,
) -> tuple[list[int], list[float]]:
    """Select up to `K = max(1, ceil(keep_fraction * num_blocks))` blocks matching `SRE_REGEX`.

    Returns `(selected_block_indices, per_block_regex_match_counts)` on the exact same `W=64`
    block coordinate system as `Arm C` and `Arm D`.
    """
    n_blocks = len(block_char_spans)
    if n_blocks == 0:
        return [], []
    k_budget = compute_keep_budget(n_blocks, keep_fraction=keep_fraction)
    counts: list[float] = []
    matching: list[tuple[int, int]] = []  # (match_count, block_idx)
    for b_idx, (c_s, c_e) in enumerate(block_char_spans):
        seg = stream_text[c_s:c_e] if c_e > c_s else ""
        n_hits = len(SRE_REGEX.findall(seg))
        counts.append(float(n_hits))
        if n_hits > 0:
            matching.append((n_hits, b_idx))
    if not matching:
        return [], counts
    # Prefer blocks with highest regex match density, tie-break by later timestamp (recency)
    matching.sort(key=lambda pair: (-pair[0], -pair[1]))
    chosen = [b for _, b in matching[:k_budget]]
    return chosen, counts


# ---------------------------------------------------------------------------
# Lightweight BlindCaseToolkit & 4-Arm Shared Base Qwen3-4B Diagnosis Cortex
# ---------------------------------------------------------------------------


DIAGNOSIS_SYSTEM_PROMPT: str = """You are an SRE root-cause localization agent diagnosing a live microservice incident from blind telemetry.
You have NO access to fault injection timestamps or ground-truth labels.
Use the available tools to identify the single root-cause microservice and rank the top 5 most likely root-cause services from `candidate_services` (most likely first).

Available tools (reply with ONLY ONE valid JSON object per turn, no extra text):
1. {"tool": "list_services", "args": {}}
   Returns system name, candidate_services, available modalities, and telemetry budget.
2. {"tool": "get_metric_anomalies", "args": {"service": null, "top_k": 12}}
   Returns top unsupervised metric anomalies across the recording window, or all metrics for one `service`.
3. {"tool": "inspect_logs_and_traces", "args": {"service": null, "page": 1}}
   Returns the retained log/trace telemetry window (optionally filtered to one `service`, `page` >= 1).
4. {"tool": "submit", "args": {"ranks": ["service_1", "service_2", "service_3", "service_4", "service_5"], "reasoning": "brief evidence"}}
   Submits your final ranked candidate services and ends the diagnosis.

Protocol:
- Inspect both `inspect_logs_and_traces` and `get_metric_anomalies`, and inspect your top suspected service directly via `service="<name>"` before calling `submit`.
- Every service in `ranks` MUST come from `candidate_services`.
- You have at most 5 tool calls total; call `submit` on or before step 5."""


class BlindCaseToolkit:
    """Shared lightweight toolkit across all 4 arms with identical per-step context cap."""

    def __init__(
        self,
        *,
        blind_view: BlindCaseView,
        arm_name: str,
        filtered_stream_text: str | None,
        total_stream_tokens: int,
        retained_stream_tokens: int,
        max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
    ) -> None:
        self._view = blind_view
        self._arm_name = str(arm_name)
        self._is_raw = filtered_stream_text is None
        self._telemetry_text = blind_view.stream_text if self._is_raw else str(filtered_stream_text)
        self._total_stream_tokens = int(total_stream_tokens)
        self._retained_stream_tokens = int(retained_stream_tokens)
        self._max_tool_chars = max(1000, int(max_tool_chars))
        self.calls: list[dict[str, Any]] = []
        self.submission: dict[str, Any] | None = None

    def _cap(self, text: str) -> str:
        if len(text) <= self._max_tool_chars:
            return text
        return text[-self._max_tool_chars :]

    def call(self, tool_name: str, args: Mapping[str, Any] | None = None) -> dict[str, Any]:
        clean_args = dict(args or {})
        name = str(tool_name).strip()
        result: dict[str, Any]

        if name == "list_services":
            result = {
                "case_id": self._view.case_id,
                "system": self._view.system_name,
                "dataset": self._view.dataset,
                "candidate_services": list(self._view.candidate_services),
                "has_logs": self._view.has_logs,
                "has_traces": self._view.has_traces,
                "stream_duration_seconds": self._view.stream_duration_seconds,
                "stream_tokens_total": self._total_stream_tokens,
                "telemetry_tokens_available": self._retained_stream_tokens,
            }
        elif name == "get_metric_anomalies":
            svc_arg = clean_args.get("service")
            top_k = max(1, min(30, int(clean_args.get("top_k") or 12)))
            if isinstance(svc_arg, str) and svc_arg.strip():
                svc_norm = to_service(svc_arg)
                rows = self._view.per_service_metrics.get(svc_norm, [])[:top_k]
                result = {
                    "service": svc_norm,
                    "metrics": rows,
                    "note": "Blind unsupervised robust-z and late-vs-early window stats (no inject_time).",
                }
            else:
                result = {
                    "top_anomalous_metrics": self._view.blind_metric_anomalies[:top_k],
                    "note": "Blind unsupervised robust-z and late-vs-early window stats (no inject_time).",
                }
        elif name == "inspect_logs_and_traces":
            svc_arg = clean_args.get("service")
            page = max(1, int(clean_args.get("page") or 1))
            src = self._telemetry_text
            if isinstance(svc_arg, str) and svc_arg.strip():
                svc_norm = to_service(svc_arg)
                matched_lines = [
                    ln
                    for ln in src.splitlines()
                    if (f"svc={svc_norm}" in ln.lower()) or (svc_norm in ln.lower())
                ]
                src = "\n".join(matched_lines)

            if not src.strip():
                snippet = "(No matching log/trace telemetry spans available in this view.)"
                total_pages = 1
            else:
                chunk_chars = max(1000, self._max_tool_chars - 512)
                total_pages = max(1, int(math.ceil(len(src) / float(chunk_chars))))
                p_clamped = min(page, total_pages)
                # Page 1 shows the latest/tail window (or full filtered 10% view when <= chunk_chars);
                # higher pages walk backward chronologically.
                end_pos = len(src) - (p_clamped - 1) * chunk_chars
                start_pos = max(0, end_pos - chunk_chars)
                snippet = src[start_pos:end_pos]
            result = {
                "service_filter": to_service(svc_arg) if isinstance(svc_arg, str) and svc_arg.strip() else None,
                "page": page,
                "total_pages": total_pages,
                "telemetry": self._cap(snippet),
            }
        elif name == "submit":
            raw_ranks = clean_args.get("ranks") or []
            if isinstance(raw_ranks, str):
                raw_ranks = [s.strip() for s in raw_ranks.split(",") if s.strip()]
            ranks = normalize_service_ranks([str(x) for x in raw_ranks])[:5]
            # Restrict to valid candidate_services when possible
            valid_set = set(self._view.candidate_services)
            filtered_ranks = [r for r in ranks if r in valid_set]
            final_ranks = filtered_ranks if filtered_ranks else ranks
            self.submission = {
                "ranks": final_ranks,
                "reasoning": str(clean_args.get("reasoning") or "")[:500],
            }
            result = {"status": "submitted", "ranks": final_ranks}
        else:
            result = {
                "error": f"Unknown tool {name!r}. Valid tools: list_services, get_metric_anomalies, inspect_logs_and_traces, submit."
            }

        self.calls.append({"seq": len(self.calls) + 1, "tool": name, "args": clean_args})
        return result


class DiagnosisGenerator(Protocol):
    """Protocol for clean base `Qwen3-4B` diagnosis cortex (HF or CPU mock)."""

    @property
    def model_name(self) -> str: ...

    def generate_turn(
        self,
        messages: Sequence[Mapping[str, str]],
    ) -> tuple[str, int, int, float]:
        """Return `(assistant_text, prompt_tokens, completion_tokens, wall_seconds)`."""
        ...


class HFBaseDiagnosisGenerator:
    """Clean base `Qwen/Qwen3-4B` cortex (`R4`: ZERO LoRA adapters, `enable_thinking=False`)."""

    def __init__(
        self,
        *,
        model_id: str,
        model: Any,
        tokenizer: Any,
        max_new_tokens: int = 220,
        max_input_tokens: int = 32768,
    ) -> None:
        self._model_id = str(model_id)
        self._model = model
        self._model.eval()
        self._tokenizer = tokenizer
        self._max_new_tokens = int(max_new_tokens)
        self._max_input_tokens = int(max_input_tokens)

    @property
    def model_name(self) -> str:
        return self._model_id

    def generate_turn(
        self,
        messages: Sequence[Mapping[str, str]],
    ) -> tuple[str, int, int, float]:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        try:
            prompt_str = self._tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt_str = self._tokenizer.apply_chat_template(
                list(messages),
                tokenize=False,
                add_generation_prompt=True,
            )

        device = next(self._model.parameters()).device
        enc = self._tokenizer(
            prompt_str,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_input_tokens,
        )
        input_ids = enc["input_ids"].to(device)
        attn = enc.get("attention_mask")
        if attn is not None:
            attn = attn.to(device)
        prompt_tok = int(input_ids.shape[1])

        with torch.inference_mode():
            out = self._model.generate(
                input_ids=input_ids,
                attention_mask=attn,
                max_new_tokens=self._max_new_tokens,
                do_sample=False,
                use_cache=True,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=self._tokenizer.pad_token_id or self._tokenizer.eos_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        gen_ids = out[0, prompt_tok:]
        comp_tok = int(gen_ids.shape[0])
        text = self._tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
        del enc, input_ids, attn, out, gen_ids

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        wall_s = max(0.0, time.perf_counter() - t0)
        return text, prompt_tok, comp_tok, wall_s


class MemoizedDiagnosisGenerator:
    """Prompt-hash memoizer used strictly during `Arm D` calibration RLVR (`15` cal cases)."""

    def __init__(self, inner: DiagnosisGenerator) -> None:
        self._inner = inner
        self._cache: dict[str, tuple[str, int, int]] = {}
        self.hits: int = 0
        self.misses: int = 0

    @property
    def model_name(self) -> str:
        return self._inner.model_name

    @property
    def hit_rate(self) -> float:
        tot = self.hits + self.misses
        return (self.hits / float(tot)) if tot > 0 else 0.0

    def generate_turn(
        self,
        messages: Sequence[Mapping[str, str]],
    ) -> tuple[str, int, int, float]:
        key = hashlib.sha256(
            json.dumps(list(messages), sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        cached = self._cache.get(key)
        if cached is not None:
            self.hits += 1
            return cached[0], cached[1], cached[2], 0.0
        self.misses += 1
        text, p_tok, c_tok, wall_s = self._inner.generate_turn(messages)
        self._cache[key] = (text, int(p_tok), int(c_tok))
        return text, int(p_tok), int(c_tok), float(wall_s)


class MockDiagnosisGenerator:
    """Deterministic zero-dependency mock cortex for local CPU tests (`R6`).

    Reads ONLY the tool outputs inside `messages` (strictly blind!) and ranks services by
    evidence density in the returned telemetry + metric anomalies.
    """

    def __init__(self, model_name: str = "mock-qwen3-4b-base") -> None:
        self._model_name = str(model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate_turn(
        self,
        messages: Sequence[Mapping[str, str]],
    ) -> tuple[str, int, int, float]:
        # Count assistant turns taken so far
        n_asst = sum(1 for m in messages if m.get("role") == "assistant")
        prompt_tok = sum(max(1, len(str(m.get("content", ""))) // 4) for m in messages)

        if n_asst == 0:
            reply = json.dumps({"tool": "inspect_logs_and_traces", "args": {"service": None, "page": 1}})
            return reply, prompt_tok, 20, 0.001
        if n_asst == 1:
            reply = json.dumps({"tool": "get_metric_anomalies", "args": {"service": None, "top_k": 10}})
            return reply, prompt_tok, 20, 0.001

        # Extract candidate services and evidence purely from conversation messages
        full_user = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
        cand_match = re.search(r"candidate_services:\s*(\[[^\]]+\])", full_user)
        cands: list[str] = []
        if cand_match:
            try:
                cands = [str(s) for s in json.loads(cand_match.group(1))]
            except Exception:
                cands = []
        if not cands:
            cands = sorted(set(re.findall(r"svc=([a-z0-9-]+)", full_user.lower())))

        scores: dict[str, float] = {s: 0.0 for s in cands}
        # Score from returned telemetry error/exception/fault density per service
        for ln in full_user.splitlines():
            low = ln.lower()
            if "svc=" in low:
                m_svc = re.search(r"svc=([a-z0-9-]+)", low)
                if m_svc and m_svc.group(1) in scores:
                    svc = m_svc.group(1)
                    if SRE_REGEX.search(ln) or "status=5" in low or "latency" in low or "oom" in low:
                        scores[svc] += 3.0
                    else:
                        scores[svc] += 0.1
        # Add metric anomaly scores if present in JSON tool response
        for m_obj in re.finditer(
            r'"service":\s*"([^"]+)"[^}]*"blind_anomaly_score":\s*([0-9.]+)', full_user
        ):
            svc_m = to_service(m_obj.group(1))
            if svc_m in scores:
                scores[svc_m] += 0.25 * float(m_obj.group(2))

        ranked = sorted(cands, key=lambda s: (-scores.get(s, 0.0), s))
        top_svc = ranked[0] if ranked else "unknown"

        if n_asst == 2:
            reply = json.dumps({"tool": "get_metric_anomalies", "args": {"service": top_svc, "top_k": 8}})
            return reply, prompt_tok, 22, 0.001

        reply = json.dumps(
            {
                "tool": "submit",
                "args": {
                    "ranks": ranked[:5],
                    "reasoning": f"Highest telemetry fault and metric anomaly density on {top_svc}.",
                },
            }
        )
        return reply, prompt_tok, 35, 0.001


def _parse_tool_call(text: str) -> tuple[str | None, dict[str, Any]]:
    """Robustly extract `{"tool": ..., "args": ...}` JSON object from base LLM output."""
    cleaned = str(text or "").strip()
    # Strip markdown fences if present
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    candidates = [fence.group(1)] if fence else []
    # Also scan for outermost balanced JSON objects
    depth = 0
    start = -1
    for i, ch in enumerate(cleaned):
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                candidates.append(cleaned[start : i + 1])
                start = -1
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except Exception:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("tool"), str):
            args = obj.get("args")
            return obj["tool"].strip(), dict(args) if isinstance(args, dict) else {}
    return None, {}


def _fallback_extract_ranks(text: str, candidate_services: Sequence[str]) -> list[str]:
    """Extract ordered mentions of candidate services if model failed to call `submit` cleanly."""
    low = str(text or "").lower()
    hits: list[tuple[int, str]] = []
    for svc in candidate_services:
        pos = low.find(svc.lower())
        if pos >= 0:
            hits.append((pos, svc))
    hits.sort(key=lambda x: (x[0], x[1]))
    return [s for _, s in hits[:5]]


def run_blind_diagnosis_case(
    *,
    blind_view: BlindCaseView,
    arm_name: str,
    filtered_stream_text: str | None,
    total_stream_tokens: int,
    retained_stream_tokens: int,
    generator: DiagnosisGenerator,
    max_steps: int = DEFAULT_MAX_AGENT_STEPS,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
) -> dict[str, Any]:
    """Execute one blind multi-turn diagnosis with clean base `Qwen3-4B` (`max_steps=5`)."""
    toolkit = BlindCaseToolkit(
        blind_view=blind_view,
        arm_name=arm_name,
        filtered_stream_text=filtered_stream_text,
        total_stream_tokens=total_stream_tokens,
        retained_stream_tokens=retained_stream_tokens,
        max_tool_chars=max_tool_chars,
    )

    init_user = (
        f"Incident case_id={blind_view.case_id} | system={blind_view.system_name} ({blind_view.dataset})\n"
        f"candidate_services: {json.dumps(blind_view.candidate_services)}\n"
        f"Available modalities: metrics=True, logs={blind_view.has_logs}, traces={blind_view.has_traces}.\n"
        f"Diagnose the root-cause service in at most {int(max_steps)} tool steps and finish with `submit`."
    )
    messages: list[dict[str, str]] = [
        {"role": "system", "content": DIAGNOSIS_SYSTEM_PROMPT},
        {"role": "user", "content": init_user},
    ]

    tot_prompt_tok = 0
    tot_comp_tok = 0
    tot_cortex_wall = 0.0
    last_text = ""

    for step in range(1, int(max_steps) + 1):
        reply, p_tok, c_tok, dt = generator.generate_turn(messages)
        tot_prompt_tok += int(p_tok)
        tot_comp_tok += int(c_tok)
        tot_cortex_wall += float(dt)
        last_text = reply
        messages.append({"role": "assistant", "content": reply})

        t_name, t_args = _parse_tool_call(reply)
        if t_name is None:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Invalid tool JSON. Reply with ONLY ONE JSON object: "
                        '{"tool": "inspect_logs_and_traces"|"get_metric_anomalies"|"list_services"|"submit", "args": {...}}.'
                    ),
                }
            )
            continue

        obs = toolkit.call(t_name, t_args)
        if toolkit.submission is not None:
            break
        remaining = int(max_steps) - step
        obs_str = json.dumps(obs, sort_keys=True)
        if len(obs_str) > max_tool_chars:
            obs_str = obs_str[:max_tool_chars] + "...}"
        nudge = (
            " FINAL STEP NEXT: You MUST call `submit` on your next turn."
            if remaining == 1
            else f" ({remaining} tool steps remaining.)"
        )
        messages.append({"role": "user", "content": f"Tool `{t_name}` result:\n{obs_str}\n{nudge}"})

    # If model exhausted max_steps without calling submit, run 1 forced synthesis turn
    submitted_cleanly = toolkit.submission is not None
    if not submitted_cleanly:
        messages.append(
            {
                "role": "user",
                "content": (
                    "Step limit reached. Reply ONLY with a `submit` JSON call ranking up to 5 "
                    f"services strictly from {json.dumps(blind_view.candidate_services)}:\n"
                    '{"tool": "submit", "args": {"ranks": ["svc1", "svc2", "svc3", "svc4", "svc5"], "reasoning": "..."}}'
                ),
            }
        )
        reply, p_tok, c_tok, dt = generator.generate_turn(messages)
        tot_prompt_tok += int(p_tok)
        tot_comp_tok += int(c_tok)
        tot_cortex_wall += float(dt)
        last_text = reply
        t_name, t_args = _parse_tool_call(reply)
        if t_name == "submit":
            toolkit.call("submit", t_args)
            submitted_cleanly = toolkit.submission is not None

    if toolkit.submission is not None and toolkit.submission.get("ranks"):
        ranks = list(toolkit.submission["ranks"])
        reasoning = str(toolkit.submission.get("reasoning", ""))
    else:
        ranks = _fallback_extract_ranks(last_text, blind_view.candidate_services)
        reasoning = f"fallback_parse: {last_text[:200]}"

    return {
        "case_id": blind_view.case_id,
        "arm_name": str(arm_name),
        "ranks": ranks[:5],
        "reasoning": reasoning,
        "tool_calls": list(toolkit.calls),
        "num_tool_calls": len(toolkit.calls),
        "submitted_cleanly": bool(submitted_cleanly),
        "cortex_input_tokens": int(tot_prompt_tok),
        "cortex_output_tokens": int(tot_comp_tok),
        "cortex_total_tokens": int(tot_prompt_tok + tot_comp_tok),
        "cortex_wall_seconds": round(float(tot_cortex_wall), 4),
    }


# ---------------------------------------------------------------------------
# Official RCAEval Scoring + Step 2 Post-Hoc Forensics
# ---------------------------------------------------------------------------


def inspected_root_from_calls(calls: Sequence[Mapping[str, Any]], root_cause_service: str) -> bool:
    """Official `RCAEval/agent/trajectory.py` `inspected(calls, service)` definition."""
    target = to_service(root_cause_service)
    for c in calls:
        if str(c.get("tool", "")) == "submit":
            break
        args = c.get("args") or {}
        if not isinstance(args, Mapping):
            continue
        for key in ("service", "name"):
            val = args.get(key)
            if isinstance(val, str) and val.strip() and to_service(val) == target:
                return True
    return False


def _aggregate_rcaeval_subset(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0,
            "AC@1": 0.0,
            "AC@3": 0.0,
            "AC@5": 0.0,
            "Avg@5": 0.0,
            "MRR@5": 0.0,
            "Chance@5": 0.0,
            "Lift@5": 0.0,
            "Inspected@root": 0.0,
        }
    ac_k = {
        k: sum(1 for r in rows if (r["service_rank"] is not None and int(r["service_rank"]) <= k))
        / float(n)
        for k in range(1, 6)
    }
    avg5 = sum(ac_k[k] for k in range(1, 6)) / 5.0
    mrr5 = (
        sum(
            (1.0 / float(r["service_rank"]))
            if (r["service_rank"] is not None and 1 <= int(r["service_rank"]) <= 5)
            else 0.0
            for r in rows
        )
        / float(n)
    )
    chance_k = {
        k: sum(
            (min(k, int(r["n_candidates"])) / float(r["n_candidates"]))
            if (int(r["n_candidates"]) > 0 and bool(r["answer_in_candidates"]))
            else 0.0
            for r in rows
        )
        / float(n)
        for k in range(1, 6)
    }
    chance5 = sum(chance_k[k] for k in range(1, 6)) / 5.0
    insp = sum(1 for r in rows if bool(r["inspected_root"])) / float(n)
    return {
        "n": int(n),
        "AC@1": round(ac_k[1], 4),
        "AC@3": round(ac_k[3], 4),
        "AC@5": round(ac_k[5], 4),
        "Avg@5": round(avg5, 4),
        "MRR@5": round(mrr5, 4),
        "Chance@5": round(chance5, 4),
        "Lift@5": round(avg5 - chance5, 4),
        "Inspected@root": round(insp, 4),
    }


def score_blind_predictions(
    *,
    answers: Sequence[CaseGroundTruth],
    predictions_by_case: Mapping[str, Mapping[str, Any]],
    ear_prefill_tokens_by_case: Mapping[str, int] | None = None,
    ear_wall_seconds_by_case: Mapping[str, float] | None = None,
    ear_params_b: float = 0.0,
    peak_cuda_memory_mb: float = 0.0,
    peak_cuda_reserved_mb: float = 0.0,
    lazy_services_scanned_by_case: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Compute full official `RCAEval` scoreboard + token/wall/VRAM telemetry for one arm."""
    per_case_rows: list[dict[str, Any]] = []
    tot_cortex_tok = 0
    tot_ear_tok = 0
    tot_cortex_wall = 0.0
    tot_ear_wall = 0.0
    tot_lazy_svcs = 0

    for gt in answers:
        pred = predictions_by_case.get(gt.case_id)
        raw_ranks = list(pred.get("ranks", [])) if pred else []
        s_ranks = normalize_service_ranks(raw_ranks)
        target = to_service(gt.root_cause_service)
        rank = (s_ranks.index(target) + 1) if target in s_ranks else None
        calls = list(pred.get("tool_calls", [])) if pred else []
        insp = inspected_root_from_calls(calls, target)

        c_tok = int(pred.get("cortex_total_tokens", 0)) if pred else 0
        c_wall = float(pred.get("cortex_wall_seconds", 0.0)) if pred else 0.0
        if ear_prefill_tokens_by_case is not None:
            e_tok = int(ear_prefill_tokens_by_case.get(gt.case_id, 0))
        else:
            e_tok = int(pred.get("lazy_ear_prefill_tokens", 0)) if pred else 0
        if ear_wall_seconds_by_case is not None:
            e_wall = float(ear_wall_seconds_by_case.get(gt.case_id, 0.0))
        else:
            e_wall = float(pred.get("lazy_ear_wall_seconds", 0.0)) if pred else 0.0
        if lazy_services_scanned_by_case is not None:
            n_lazy_s = int(lazy_services_scanned_by_case.get(gt.case_id, 0))
        else:
            n_lazy_s = int(pred.get("num_lazy_services_scanned", 0)) if pred else 0

        tot_cortex_tok += c_tok
        tot_ear_tok += e_tok
        tot_cortex_wall += c_wall
        tot_ear_wall += e_wall
        tot_lazy_svcs += n_lazy_s

        per_case_rows.append(
            {
                "case_id": gt.case_id,
                "dataset": gt.dataset,
                "suite": gt.suite,
                "system_short": gt.system_short,
                "root_cause_service": target,
                "fault_type": gt.fault_type,
                "top5": s_ranks[:5],
                "service_rank": rank,
                "ac1": bool(rank == 1),
                "ac3": bool(rank is not None and rank <= 3),
                "ac5": bool(rank is not None and rank <= 5),
                "mrr5": round((1.0 / float(rank)) if (rank is not None and 1 <= rank <= 5) else 0.0, 4),
                "inspected_root": bool(insp),
                "n_candidates": int(gt.n_candidate_services),
                "answer_in_candidates": bool(gt.answer_in_candidates),
                "cortex_total_tokens": c_tok,
                "ear_prefill_tokens": e_tok,
                "cortex_wall_seconds": round(c_wall, 4),
                "ear_wall_seconds": round(e_wall, 4),
                "num_lazy_services_scanned": n_lazy_s,
            }
        )

    n = max(1, len(answers))
    four_b_equiv_total = float(tot_cortex_tok) + float(tot_ear_tok) * (float(ear_params_b) / 4.0)
    by_suite = {
        suite: _aggregate_rcaeval_subset([r for r in per_case_rows if r["suite"] == suite])
        for suite in ("RE2", "RE3")
    }
    by_system = {
        sys_s: _aggregate_rcaeval_subset([r for r in per_case_rows if r["system_short"] == sys_s])
        for sys_s in ("OB", "SS", "TT")
    }
    by_dataset = {
        ds: _aggregate_rcaeval_subset([r for r in per_case_rows if r["dataset"] == ds])
        for ds in RCAEVAL_SUITES
    }

    return {
        "overall": _aggregate_rcaeval_subset(per_case_rows),
        "by_suite": by_suite,
        "by_system": by_system,
        "by_dataset": by_dataset,
        "efficiency": {
            "mean_cortex_tokens_per_case": round(tot_cortex_tok / float(n), 1),
            "mean_ear_prefill_tokens_per_case": round(tot_ear_tok / float(n), 1),
            "mean_four_b_equiv_tokens_per_case": round(four_b_equiv_total / float(n), 1),
            "total_four_b_equiv_tokens": round(four_b_equiv_total, 1),
            "mean_ear_wall_s_per_case": round(tot_ear_wall / float(n), 4),
            "mean_cortex_wall_s_per_case": round(tot_cortex_wall / float(n), 4),
            "mean_total_wall_s_per_case": round((tot_ear_wall + tot_cortex_wall) / float(n), 4),
            "mean_lazy_services_scanned_per_case": round(tot_lazy_svcs / float(n), 2),
            "peak_cuda_memory_mb": round(float(peak_cuda_memory_mb), 2),
            "peak_cuda_reserved_mb": round(float(peak_cuda_reserved_mb), 2),
        },
        "per_case": per_case_rows,
    }


def classify_blocks_posthoc(
    *,
    block_char_spans: Sequence[tuple[int, int]],
    span_metas: Sequence[StreamSpanMeta],
    ground_truth: CaseGroundTruth,
    prefix_fraction: float = 0.05,
) -> tuple[list[str], list[bool], list[bool]]:
    """Mutually exclusive post-hoc taxonomy for every `W=64` BPE block (Step 2 read-only audit).

    Categories (exhaustive & disjoint, summing to 100% of blocks):
      - `opening_prefix`: block index `< max(1, ceil(0.05 * num_blocks))`
      - `true_root_cause`: NOT opening_prefix, overlaps >=1 post-inject span of `root_cause_service`
      - `downstream_chatter`: NOT opening_prefix & NOT true_root_cause, overlaps >=1 post-inject span
      - `pre_inject_static`: NOT opening_prefix, all overlapping spans are pre-inject (`< inject_time`)

    Also returns:
      - `is_post_inject_rc_block[b]`: True iff block `b` overlaps a post-inject `root_cause_service` span
        (regardless of prefix, used for exact Root-Cause Span Recall & ROC-AUC!),
      - `is_high_entropy_static[b]`: True iff `category == 'pre_inject_static'` AND overlaps >=1
        high-entropy alphanumeric/UUID/hex span.
    """
    n_blocks = len(block_char_spans)
    prefix_cutoff = max(1, int(math.ceil(float(prefix_fraction) * n_blocks))) if n_blocks > 0 else 0
    rc_target = to_service(ground_truth.root_cause_service)
    t_inj = float(ground_truth.inject_time)

    # Sort span_metas by char_start for fast sweep
    spans = sorted(span_metas, key=lambda m: (m.char_start, m.char_end))
    n_spans = len(spans)
    categories: list[str] = []
    is_rc_block: list[bool] = []
    is_hi_ent_pre: list[bool] = []

    span_ptr = 0
    for b_idx, (c_s, c_e) in enumerate(block_char_spans):
        while span_ptr < n_spans and spans[span_ptr].char_end <= c_s:
            span_ptr += 1
        has_post = False
        has_post_rc = False
        has_hi_ent = False
        j = span_ptr
        while j < n_spans and spans[j].char_start < c_e:
            sp = spans[j]
            if sp.char_end > c_s:
                if sp.t_unix >= t_inj:
                    has_post = True
                    if to_service(sp.service_norm) == rc_target:
                        has_post_rc = True
                if sp.high_entropy_alnum:
                    has_hi_ent = True
            j += 1

        is_rc_block.append(bool(has_post_rc))
        if b_idx < prefix_cutoff:
            categories.append("opening_prefix")
            is_hi_ent_pre.append(False)
        elif has_post_rc:
            categories.append("true_root_cause")
            is_hi_ent_pre.append(False)
        elif has_post:
            categories.append("downstream_chatter")
            is_hi_ent_pre.append(False)
        else:
            categories.append("pre_inject_static")
            is_hi_ent_pre.append(bool(has_hi_ent))

    return categories, is_rc_block, is_hi_ent_pre


def run_posthoc_forensics(
    *,
    answers: Sequence[CaseGroundTruth],
    ear_cases_by_id: Mapping[str, CachedEarCase],
    span_metas_by_id: Mapping[str, Sequence[StreamSpanMeta]],
    selector_blocks_by_method: Mapping[str, Mapping[str, Sequence[int]]],
    selector_scores_by_method: Mapping[str, Mapping[str, Sequence[float]]],
    ac1_by_arm_and_case: Mapping[str, Mapping[str, bool]] | None = None,
) -> dict[str, Any]:
    """Run Step 2 read-only post-hoc Span Recall, Signal Lift, Autopsy & Hidden-Drift Probe.

    Evaluates:
      - `arm_b_sre_regex`
      - `arm_c_raw_nll_top10`
      - `arm_d_conv_gate_top10`
      - `probe_0p6b_hidden_drift` (zero-training cosine drift `1 - cos(h_b, mean(h_{<b}))`)
    """
    # Compute read-only 0.6B Hidden-State Cosine-Drift Probe on the already-cached `h_b`
    probe_scores: dict[str, list[float]] = {}
    probe_blocks: dict[str, list[int]] = {}
    for gt in answers:
        ear = ear_cases_by_id[gt.case_id]
        drift = compute_hidden_cosine_drift_scores(ear.block_hidden_states)
        k_budget = compute_keep_budget(ear.num_blocks, keep_fraction=DEFAULT_KEEP_FRACTION)
        probe_scores[gt.case_id] = drift
        probe_blocks[gt.case_id] = select_top_k_deterministic(drift, k_budget)

    all_blocks: dict[str, Mapping[str, Sequence[int]]] = {
        **selector_blocks_by_method,
        "probe_0p6b_hidden_drift": probe_blocks,
    }
    all_scores: dict[str, Mapping[str, Sequence[float]]] = {
        **selector_scores_by_method,
        "probe_0p6b_hidden_drift": probe_scores,
    }

    # Pre-compute post-hoc block classifications per blind case
    case_class: dict[str, tuple[list[str], list[bool], list[bool]]] = {}
    for gt in answers:
        ear = ear_cases_by_id[gt.case_id]
        case_class[gt.case_id] = classify_blocks_posthoc(
            block_char_spans=ear.block_char_spans,
            span_metas=span_metas_by_id[gt.case_id],
            ground_truth=gt,
        )

    def _eval_method(method_name: str) -> dict[str, Any]:
        sel_map = all_blocks[method_name]
        scr_map = all_scores.get(method_name, {})
        ac1_map = (ac1_by_arm_and_case or {}).get(method_name, {})

        def _summarize(sub_answers: Sequence[CaseGroundTruth]) -> dict[str, Any]:
            n_cases_with_rc = 0
            case_hit_rc = 0
            tot_rc_blocks = 0
            sel_rc_blocks = 0
            tot_stream_blocks = 0
            tot_sel_blocks = 0
            per_case_rocs: list[float] = []

            tax_all = {
                "opening_prefix": 0,
                "pre_inject_static": 0,
                "pre_inject_high_entropy_uuid": 0,
                "downstream_chatter": 0,
                "true_root_cause": 0,
                "total_selected": 0,
            }
            tax_missed = {
                "opening_prefix": 0,
                "pre_inject_static": 0,
                "pre_inject_high_entropy_uuid": 0,
                "downstream_chatter": 0,
                "true_root_cause": 0,
                "total_selected": 0,
                "num_missed_cases": 0,
            }

            for gt in sub_answers:
                cid = gt.case_id
                ear = ear_cases_by_id[cid]
                cats, is_rc, is_hi = case_class[cid]
                chosen = sorted({int(b) for b in sel_map.get(cid, ()) if 0 <= int(b) < ear.num_blocks})
                chosen_set = set(chosen)

                n_rc = sum(1 for flag in is_rc if flag)
                n_rc_sel = sum(1 for b in chosen_set if is_rc[b])
                tot_stream_blocks += ear.num_blocks
                tot_sel_blocks += len(chosen_set)
                tot_rc_blocks += n_rc
                sel_rc_blocks += n_rc_sel
                if n_rc > 0:
                    n_cases_with_rc += 1
                    if n_rc_sel > 0:
                        case_hit_rc += 1

                # Per-case block-level ROC-AUC (only defined when both pos & neg blocks exist)
                sc_vec = scr_map.get(cid)
                if sc_vec is not None and len(sc_vec) == ear.num_blocks and 0 < n_rc < ear.num_blocks:
                    y_true = [1 if f else 0 for f in is_rc]
                    per_case_rocs.append(float(compute_roc_auc(y_true, [float(s) for s in sc_vec])))

                is_missed = (cid in ac1_map) and (not bool(ac1_map[cid]))
                if is_missed:
                    tax_missed["num_missed_cases"] += 1

                for b in chosen_set:
                    cat = cats[b]
                    tax_all[cat] += 1
                    tax_all["total_selected"] += 1
                    if is_hi[b]:
                        tax_all["pre_inject_high_entropy_uuid"] += 1
                    if is_missed:
                        tax_missed[cat] += 1
                        tax_missed["total_selected"] += 1
                        if is_hi[b]:
                            tax_missed["pre_inject_high_entropy_uuid"] += 1

            rc_block_recall = (sel_rc_blocks / float(tot_rc_blocks)) if tot_rc_blocks > 0 else 0.0
            case_rc_capture = (case_hit_rc / float(n_cases_with_rc)) if n_cases_with_rc > 0 else 0.0
            base_rate = (tot_rc_blocks / float(tot_stream_blocks)) if tot_stream_blocks > 0 else 0.0
            sel_rate = (sel_rc_blocks / float(tot_sel_blocks)) if tot_sel_blocks > 0 else 0.0
            conc_lift = (sel_rate / base_rate) if base_rate > 1e-12 else 0.0
            mean_roc = (sum(per_case_rocs) / float(len(per_case_rocs))) if per_case_rocs else 0.0

            def _pct_tax(d: Mapping[str, int]) -> dict[str, Any]:
                denom = float(max(1, d["total_selected"]))
                out: dict[str, Any] = {
                    "total_selected_blocks": int(d["total_selected"]),
                    "opening_prefix_pct": round(100.0 * d["opening_prefix"] / denom, 2),
                    "pre_inject_static_pct": round(100.0 * d["pre_inject_static"] / denom, 2),
                    "pre_inject_high_entropy_uuid_pct": round(
                        100.0 * d["pre_inject_high_entropy_uuid"] / denom, 2
                    ),
                    "downstream_chatter_pct": round(100.0 * d["downstream_chatter"] / denom, 2),
                    "true_root_cause_pct": round(100.0 * d["true_root_cause"] / denom, 2),
                }
                if "num_missed_cases" in d:
                    out["num_missed_cases"] = int(d["num_missed_cases"])
                return out

            return {
                "num_cases": len(sub_answers),
                "num_cases_with_rc_spans": int(n_cases_with_rc),
                "case_rc_capture_rate": round(case_rc_capture, 4),
                "rc_block_recall": round(rc_block_recall, 4),
                "stream_rc_base_rate": round(base_rate, 4),
                "selected_rc_precision": round(sel_rate, 4),
                "signal_concentration_lift": round(conc_lift, 3),
                "mean_block_roc_auc": round(mean_roc, 4),
                "retention_fraction": round(
                    (tot_sel_blocks / float(tot_stream_blocks)) if tot_stream_blocks > 0 else 0.0,
                    4,
                ),
                "taxonomy_all": _pct_tax(tax_all),
                "taxonomy_missed_ac1": _pct_tax(tax_missed),
            }

        return {
            "overall": _summarize(answers),
            "by_suite": {
                s: _summarize([g for g in answers if g.suite == s]) for s in ("RE2", "RE3")
            },
            "by_system": {
                sy: _summarize([g for g in answers if g.system_short == sy]) for sy in ("OB", "SS", "TT")
            },
        }

    return {
        "methods": {m: _eval_method(m) for m in all_blocks},
    }


# ---------------------------------------------------------------------------
# Exp 2.2b: Per-Service Partitioning, Blind Trace Callgraph, Logs+Traces-Only
# Toolkit & Per-Service Anti-UUID Post-Hoc Forensics
# ---------------------------------------------------------------------------


class ToolError(RuntimeError):
    """Raised when an agent attempts to call a disabled tool (e.g. OS metrics in Logs+Traces-Only mode)."""


_STREAM_LINE_RE = re.compile(r"^\[T\+([0-9.]+)s\] \[(LOG|TRACE)\] svc=(\S+)\s*(.*)$")
_TRACE_BODY_RE = re.compile(
    r"op=(.*?)\s+dur_ms=([0-9.eE+-]+)\s+status=(\S*)\s+span=(\S*)\s+parent=(\S*)"
)
_OK_TRACE_STATUSES: frozenset[str] = frozenset({"", "0", "200", "201", "204", "ok", "true"})

DEFAULT_LAZY_TRIAGE_M: int = 4


def parse_blind_stream_events(stream_text: str) -> list[dict[str, Any]]:
    """Parse blind serialized `[T+...] [LOG|TRACE] svc=...` lines (zero ground-truth access)."""
    events: list[dict[str, Any]] = []
    for ln in str(stream_text or "").splitlines():
        if not ln:
            continue
        m = _STREAM_LINE_RE.match(ln)
        if not m:
            continue
        t_rel = float(m.group(1))
        kind = m.group(2).lower()
        svc = to_service(m.group(3))
        rest = m.group(4)
        ev: dict[str, Any] = {
            "t_rel": t_rel,
            "kind": kind,
            "service": svc,
            "raw_service": m.group(3),
            "line": ln,
            "rest": rest,
        }
        if kind == "trace":
            mt = _TRACE_BODY_RE.search(rest)
            if mt:
                try:
                    dur_ms = float(mt.group(2))
                except ValueError:
                    dur_ms = 0.0
                ev["op"] = mt.group(1).strip()
                ev["dur_ms"] = dur_ms
                ev["status"] = mt.group(3).strip()
                ev["span_id"] = mt.group(4).strip()
                ev["parent_id"] = mt.group(5).strip()
        events.append(ev)
    return events


def partition_blind_stream_by_service(stream_text: str) -> dict[str, str]:
    """Partition blind telemetry strictly by `service_name` preserving chronological order.

    Guarantees two different services NEVER share a `0.6B` context window or running baseline.
    """
    grouped: dict[str, list[str]] = {}
    for ln in str(stream_text or "").splitlines():
        if not ln:
            continue
        m = _STREAM_LINE_RE.match(ln)
        if not m:
            continue
        svc = to_service(m.group(3))
        grouped.setdefault(svc, []).append(ln)
    return {svc: "\n".join(lines) for svc, lines in sorted(grouped.items())}


def partition_spans_by_service(
    stream_text: str,
    span_metas: Sequence[StreamSpanMeta],
) -> dict[str, list[StreamSpanMeta]]:
    """Map out-of-band forensic `StreamSpanMeta` entries to per-service local char offsets (post-hoc ONLY)."""
    out: dict[str, list[StreamSpanMeta]] = {}
    cursors: dict[str, int] = {}
    for sp in sorted(span_metas, key=lambda m: (m.char_start, m.char_end)):
        line = stream_text[sp.char_start : sp.char_end]
        if not line:
            continue
        svc = to_service(sp.service_norm)
        prev_c = cursors.get(svc, 0)
        if prev_c > 0:
            prev_c += 1  # account for '\n' separator in per-service stream
        c_end = prev_c + len(line)
        out.setdefault(svc, []).append(
            StreamSpanMeta(
                char_start=prev_c,
                char_end=c_end,
                t_unix=float(sp.t_unix),
                service_norm=svc,
                event_kind=sp.event_kind,
                high_entropy_alnum=bool(sp.high_entropy_alnum),
            )
        )
        cursors[svc] = c_end
    return out


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    pos = max(0, min(len(s) - 1, int(math.ceil(q * len(s))) - 1))
    return float(s[pos])


def compute_blind_trace_callgraph_overview(
    blind_view: BlindCaseView,
    *,
    top_k: int = 10,
) -> dict[str, Any]:
    """Observable Jaeger RPC call-graph latency & status summary (strictly blind, ZERO OS metrics!)."""
    events = parse_blind_stream_events(blind_view.stream_text)
    trace_events = [e for e in events if e["kind"] == "trace" and "dur_ms" in e]
    if not trace_events:
        return {
            "has_traces": False,
            "num_trace_spans": 0,
            "services": [],
            "callgraph_edges": [],
            "note": (
                "No distributed traces recorded for this case (logs-only system). "
                "Use `triage_service_logs` and `inspect_logs_and_traces`."
            ),
        }

    t_max = max((float(e["t_rel"]) for e in trace_events), default=0.0)
    t_mid = 0.5 * t_max
    by_svc: dict[str, list[dict[str, Any]]] = {}
    span_to_svc: dict[str, str] = {}
    for ev in trace_events:
        svc = ev["service"]
        by_svc.setdefault(svc, []).append(ev)
        sid = str(ev.get("span_id", ""))
        if sid:
            span_to_svc[sid] = svc

    # Build caller -> callee RPC edges from observed parent->child span links
    edge_stats: dict[tuple[str, str], list[tuple[float, bool]]] = {}
    for ev in trace_events:
        pid = str(ev.get("parent_id", ""))
        caller = span_to_svc.get(pid)
        callee = ev["service"]
        if caller and caller != callee:
            st = str(ev.get("status", "")).strip().lower()
            is_err = st not in _OK_TRACE_STATUSES
            edge_stats.setdefault((caller, callee), []).append((float(ev["dur_ms"]), is_err))

    edges: list[dict[str, Any]] = []
    for (caller, callee), rows in edge_stats.items():
        durs = [r[0] for r in rows]
        errs = sum(1 for r in rows if r[1])
        edges.append(
            {
                "caller": caller,
                "callee": callee,
                "span_count": len(rows),
                "error_count": errs,
                "p95_dur_ms": round(_percentile(durs, 0.95), 2),
                "max_dur_ms": round(max(durs), 2),
            }
        )
    edges.sort(key=lambda r: (-r["error_count"], -r["p95_dur_ms"], -r["span_count"], r["caller"], r["callee"]))

    svc_rows: list[dict[str, Any]] = []
    for svc, evs in by_svc.items():
        durs = [float(e["dur_ms"]) for e in evs]
        errs = [
            e
            for e in evs
            if str(e.get("status", "")).strip().lower() not in _OK_TRACE_STATUSES
        ]
        err_cnt = len(errs)
        err_rate = err_cnt / float(max(1, len(evs)))
        med = float(statistics.median(durs))
        p95 = _percentile(durs, 0.95)
        max_d = max(durs)

        early_d = [float(e["dur_ms"]) for e in evs if float(e["t_rel"]) < t_mid]
        late_d = [float(e["dur_ms"]) for e in evs if float(e["t_rel"]) >= t_mid]
        if not early_d or not late_d:
            mid_i = max(1, len(durs) // 2)
            early_d = durs[:mid_i]
            late_d = durs[mid_i:] or durs[:mid_i]
        early_p95 = _percentile(early_d, 0.95)
        late_p95 = _percentile(late_d, 0.95)
        surge_ratio = (late_p95 + 1.0) / (early_p95 + 1.0)

        abs_dev = [abs(v - med) for v in durs]
        mad = float(statistics.median(abs_dev))
        std = float(statistics.pstdev(durs)) if len(durs) > 1 else 0.0
        scale = 1.4826 * mad if mad > 1e-6 else max(std, 1.0)
        lat_z = min(100.0, abs(max_d - med) / max(scale, 1.0))

        rpc_score = (
            err_rate * 25.0
            + (4.0 if err_cnt > 0 else 0.0)
            + max(0.0, surge_ratio - 1.0) * 5.0
            + min(lat_z, 50.0) * 0.4
        )

        # Top slow/errored operations for this service
        op_map: dict[str, list[tuple[float, bool]]] = {}
        for e in evs:
            op_name = str(e.get("op", "unknown"))[:60]
            is_e = str(e.get("status", "")).strip().lower() not in _OK_TRACE_STATUSES
            op_map.setdefault(op_name, []).append((float(e["dur_ms"]), is_e))
        top_ops = sorted(
            (
                {
                    "op": op_n,
                    "count": len(vals),
                    "error_count": sum(1 for v in vals if v[1]),
                    "max_dur_ms": round(max(v[0] for v in vals), 2),
                }
                for op_n, vals in op_map.items()
            ),
            key=lambda r: (-r["error_count"], -r["max_dur_ms"], r["op"]),
        )[:2]

        svc_rows.append(
            {
                "service": svc,
                "span_count": len(evs),
                "error_count": err_cnt,
                "error_rate": round(err_rate, 4),
                "median_dur_ms": round(med, 2),
                "p95_dur_ms": round(p95, 2),
                "max_dur_ms": round(max_d, 2),
                "early_p95_ms": round(early_p95, 2),
                "late_p95_ms": round(late_p95, 2),
                "latency_surge_ratio": round(surge_ratio, 3),
                "latency_robust_z": round(lat_z, 2),
                "rpc_anomaly_score": round(rpc_score, 3),
                "top_slow_ops": top_ops,
            }
        )

    svc_rows.sort(key=lambda r: (-float(r["rpc_anomaly_score"]), -r["error_count"], r["service"]))
    return {
        "has_traces": True,
        "num_trace_spans": len(trace_events),
        "services": svc_rows[: max(1, int(top_k))],
        "all_traced_services_count": len(svc_rows),
        "callgraph_edges": edges[:12],
        "note": "Computed strictly from blind Jaeger trace spans (durations/status codes; zero OS metrics).",
    }


def compute_blind_log_burstiness(blind_view: BlindCaseView) -> dict[str, dict[str, Any]]:
    """Compute strictly blind per-service log-volume burstiness from timestamps ONLY (zero regex, zero metrics)."""
    events = parse_blind_stream_events(blind_view.stream_text)
    log_events = [e for e in events if e["kind"] == "log"]
    if not log_events:
        return {}
    t_max = max((float(e["t_rel"]) for e in log_events), default=1.0)
    t_span = max(1.0, t_max)
    n_bins = 10

    by_svc: dict[str, list[float]] = {}
    for ev in log_events:
        by_svc.setdefault(ev["service"], []).append(float(ev["t_rel"]))

    out: dict[str, dict[str, Any]] = {}
    for svc, ts in by_svc.items():
        bins = [0] * n_bins
        for t in ts:
            b = min(n_bins - 1, max(0, int((t / t_span) * n_bins)))
            bins[b] += 1
        early = sum(bins[: n_bins // 2])
        late = sum(bins[n_bins // 2 :])
        late_early_ratio = (float(late) + 1.0) / (float(early) + 1.0)
        shift_mag = abs(math.log(late_early_ratio))
        med = float(statistics.median(bins))
        mad = float(statistics.median([abs(v - med) for v in bins]))
        peak_z = (float(max(bins)) - med) / (1.4826 * mad + 1.0)
        mean_b = sum(bins) / float(n_bins)
        cv = (float(statistics.pstdev(bins)) / (mean_b + 1.0)) if n_bins > 1 else 0.0
        raw_score = 0.5 * peak_z + 1.5 * shift_mag + 1.0 * cv
        # Damp tiny 1-2 line services so isolated heartbeats do not outrank real bursts
        damp = min(1.0, len(ts) / 3.0)
        out[svc] = {
            "service": svc,
            "total_log_lines": len(ts),
            "early_logs": int(early),
            "late_logs": int(late),
            "late_to_early_ratio": round(late_early_ratio, 3),
            "peak_bin_z": round(peak_z, 3),
            "log_burst_score": round(raw_score * damp, 4),
        }
    return out


def select_lazy_triage_candidates(
    blind_view: BlindCaseView,
    per_service_streams: Mapping[str, str],
    *,
    max_candidates: int = DEFAULT_LAZY_TRIAGE_M,
) -> list[str]:
    """Select top `M = 4` candidate services strictly blindly from trace callgraph + log burstiness.

    Zero OS metrics, zero regex/keywords, zero ground truth (`R2`/`R3`).
    Never runs `0.6B` on the remaining `10–50+` quiet background services.
    """
    m_cap = max(1, int(max_candidates))
    active = sorted(s for s, txt in per_service_streams.items() if txt.strip())
    if not active:
        return []
    cand_set = set(blind_view.candidate_services)
    preferred = [s for s in active if s in cand_set]
    pool = preferred if len(preferred) >= min(m_cap, len(active)) else active
    pool_set = set(pool)

    trace_ov = compute_blind_trace_callgraph_overview(blind_view, top_k=len(active) + 5)
    burst_map = compute_blind_log_burstiness(blind_view)

    trace_ranked = [
        str(r["service"])
        for r in trace_ov.get("services", [])
        if str(r["service"]) in pool_set
    ]
    trace_score_map = {
        str(r["service"]): float(r["rpc_anomaly_score"])
        for r in trace_ov.get("services", [])
        if str(r["service"]) in pool_set
    }
    burst_ranked = sorted(
        pool,
        key=lambda s: (
            -float((burst_map.get(s) or {}).get("log_burst_score", 0.0)),
            -int((burst_map.get(s) or {}).get("total_log_lines", 0)),
            s,
        ),
    )

    chosen: list[str] = []
    if trace_ranked:
        # Interleave top 2 trace-anomalous + top 2 log-bursty services so both RE2 infra & RE3 code faults surface
        n_trace_slots = min(max(1, m_cap // 2), len(trace_ranked))
        for svc in trace_ranked[:n_trace_slots]:
            if svc not in chosen:
                chosen.append(svc)
        for svc in burst_ranked:
            if len(chosen) >= m_cap:
                break
            if svc not in chosen:
                chosen.append(svc)
        # Backfill any remainder from combined rank
        for svc in trace_ranked:
            if len(chosen) >= m_cap:
                break
            if svc not in chosen:
                chosen.append(svc)
    else:
        for svc in burst_ranked[:m_cap]:
            if svc not in chosen:
                chosen.append(svc)

    # Final backfill if needed
    for svc in sorted(pool, key=lambda s: (-trace_score_map.get(s, 0.0), -len(per_service_streams[s]), s)):
        if len(chosen) >= m_cap:
            break
        if svc not in chosen:
            chosen.append(svc)

    return chosen[:m_cap]


DIAGNOSIS_SYSTEM_PROMPT_LOGS_TRACES_ONLY: str = """You are an SRE root-cause localization agent diagnosing a live microservice incident from blind logs and distributed traces ONLY.
OS/container metrics are NOT available for this incident, and you have NO access to fault injection timestamps or ground-truth labels.
Use the available tools to identify the single root-cause microservice and rank the top 5 most likely root-cause services from `candidate_services` (most likely first).

Available tools (reply with ONLY ONE valid JSON object per turn, no extra text):
1. {"tool": "list_services", "args": {}}
   Returns system name, candidate_services, available modalities (logs/traces only), and active service counts.
2. {"tool": "get_trace_callgraph_overview", "args": {"top_k": 10}}
   Returns Jaeger RPC call-graph latency/status summaries and caller->callee edges computed strictly from distributed traces.
3. {"tool": "triage_service_logs", "args": {}}
   Returns a log-triage overview highlighting anomalous services and short previews.
4. {"tool": "inspect_logs_and_traces", "args": {"service": "<service_name>", "page": 1}}
   Returns log/trace telemetry for one specific `service` (optionally `page` >= 1).
5. {"tool": "submit", "args": {"ranks": ["service_1", "service_2", "service_3", "service_4", "service_5"], "reasoning": "brief evidence"}}
   Submits your final ranked candidate services and ends the diagnosis.

Protocol:
- Start by calling `triage_service_logs` and (if `traces=True`) `get_trace_callgraph_overview`.
- Inspect your top 1-2 suspected services directly via `inspect_logs_and_traces(service="<name>")` before calling `submit`.
- Every service in `ranks` MUST come from `candidate_services`.
- You have at most 5 tool calls total; call `submit` on or before step 5."""


LazyServiceScorerFn = Callable[
    [str],
    tuple[CachedServiceEar, list[float], list[int], list[float]],
]


class SurgicalBlindCaseToolkit:
    """Per-service lazy toolkit supporting Mode 1 (`logs_traces_only`) & Mode 2 (`full_toolkit`).

    - In `logs_traces_only` mode: OS/container metrics are 100% stripped (never stored on `self`)
      and calling `get_metric_anomalies` raises `ToolError`.
    - For `arm_kind == "lazy_0p6b"`, `score_service_fn(svc)` is invoked LAZILY and cached per
      service within the episode so each touched service is charged to `lazy_ear_prefill_tokens`
      and `lazy_ear_wall_seconds` at most once (zero upfront cluster scan!).
    """

    def __init__(
        self,
        *,
        blind_view: BlindCaseView,
        arm_name: str,
        arm_kind: str,  # "raw" | "regex" | "lazy_0p6b"
        mode: str,  # "logs_traces_only" | "full_toolkit"
        per_service_streams: Mapping[str, str],
        per_service_block_spans: Mapping[str, Sequence[tuple[int, int]]] | None = None,
        score_service_fn: LazyServiceScorerFn | None = None,
        lazy_triage_candidates: Sequence[str] | None = None,
        keep_fraction: float = DEFAULT_KEEP_FRACTION,
        max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
    ) -> None:
        if mode not in ("logs_traces_only", "full_toolkit"):
            raise ValueError(f"Unsupported mode: {mode!r}")
        if arm_kind not in ("raw", "regex", "lazy_0p6b"):
            raise ValueError(f"Unsupported arm_kind: {arm_kind!r}")
        if arm_kind == "lazy_0p6b" and score_service_fn is None:
            raise ValueError("score_service_fn is required when arm_kind == 'lazy_0p6b'")

        self._case_id = blind_view.case_id
        self._dataset = blind_view.dataset
        self._system_name = blind_view.system_name
        self._candidate_services = list(blind_view.candidate_services)
        self._has_logs = bool(blind_view.has_logs)
        self._has_traces = bool(blind_view.has_traces)
        self._stream_duration_seconds = float(blind_view.stream_duration_seconds)
        self._arm_name = str(arm_name)
        self._arm_kind = str(arm_kind)
        self._mode = str(mode)
        self._metrics_enabled = mode == "full_toolkit"
        self._keep_fraction = float(keep_fraction)
        self._max_tool_chars = max(1000, int(max_tool_chars))

        # Strictly strip OS metrics in Logs+Traces-Only mode (R2/Mode-1 structural guarantee!)
        self._blind_metric_anomalies: list[dict[str, Any]] | None = (
            list(blind_view.blind_metric_anomalies) if self._metrics_enabled else None
        )
        self._per_service_metrics: dict[str, list[dict[str, Any]]] | None = (
            {k: list(v) for k, v in blind_view.per_service_metrics.items()}
            if self._metrics_enabled
            else None
        )

        self._per_service_streams = {str(k): str(v) for k, v in per_service_streams.items()}
        self._per_service_block_spans = (
            {str(k): list(v) for k, v in per_service_block_spans.items()}
            if per_service_block_spans is not None
            else {}
        )
        self._score_service_fn = score_service_fn
        self._trace_overview_cache: dict[str, Any] = compute_blind_trace_callgraph_overview(
            blind_view, top_k=max(12, len(self._per_service_streams))
        )
        self._lazy_candidates: list[str] = (
            list(lazy_triage_candidates)
            if lazy_triage_candidates is not None
            else select_lazy_triage_candidates(
                blind_view, self._per_service_streams, max_candidates=DEFAULT_LAZY_TRIAGE_M
            )
        )
        self._raw_stream_text = blind_view.stream_text

        # Episode lazy accounting & Plackett-Luce rollout state
        self._lazy_scored_cache: dict[str, tuple[CachedServiceEar, list[float], list[int], list[float]]] = {}
        self.touched_services: list[str] = []
        self.lazy_ear_prefill_tokens: int = 0
        self.lazy_ear_wall_seconds: float = 0.0
        self.plackett_luce_trajectories: dict[str, tuple[tuple[int, ...], tuple[float, ...]]] = {}
        self.calls: list[dict[str, Any]] = []
        self.submission: dict[str, Any] | None = None

    def _cap(self, text: str) -> str:
        if len(text) <= self._max_tool_chars:
            return text
        return text[-self._max_tool_chars :]

    def _ensure_lazy_scored(
        self,
        svc: str,
    ) -> tuple[CachedServiceEar, list[float], list[int], list[float]] | None:
        svc_norm = to_service(svc)
        if svc_norm not in self._per_service_streams or not self._per_service_streams[svc_norm].strip():
            return None
        cached = self._lazy_scored_cache.get(svc_norm)
        if cached is not None:
            return cached
        assert self._score_service_fn is not None
        se, scores, sel_blocks, step_lps = self._score_service_fn(svc_norm)
        self._lazy_scored_cache[svc_norm] = (se, scores, sel_blocks, step_lps)
        self.touched_services.append(svc_norm)
        self.lazy_ear_prefill_tokens += int(se.prefill_tokens)
        self.lazy_ear_wall_seconds += float(se.ear_wall_seconds)
        if sel_blocks:
            self.plackett_luce_trajectories[svc_norm] = (
                tuple(int(b) for b in sel_blocks),
                tuple(float(lp) for lp in step_lps),
            )
        return se, scores, sel_blocks, step_lps

    def _fallback_char_spans(self, text: str, chunk_chars: int = 256) -> list[tuple[int, int]]:
        n = len(text)
        return [(s, min(n, s + chunk_chars)) for s in range(0, n, chunk_chars)]

    def _render_service_telemetry(self, svc_norm: str) -> str:
        svc_txt = self._per_service_streams.get(svc_norm, "")
        if not svc_txt.strip():
            return ""
        if self._arm_kind == "raw":
            return svc_txt
        if self._arm_kind == "regex":
            spans = self._per_service_block_spans.get(svc_norm) or self._fallback_char_spans(svc_txt)
            sel, _cnts = select_sre_regex_blocks(svc_txt, spans, keep_fraction=self._keep_fraction)
            if not sel:
                return ""
            return render_selected_blocks(svc_txt, spans, sel, max_chars=self._max_tool_chars)
        # lazy_0p6b
        scored = self._ensure_lazy_scored(svc_norm)
        if scored is None:
            return ""
        se, _scores, sel_blocks, _lps = scored
        return render_selected_blocks(
            svc_txt, se.block_char_spans, sel_blocks, max_chars=self._max_tool_chars
        )

    def _triage_service_logs(self) -> dict[str, Any]:
        active_svcs = [s for s in sorted(self._per_service_streams) if self._per_service_streams[s].strip()]
        if self._arm_kind == "raw":
            # Uniform chronological/tail log samples across active services (0 ear tokens)
            cand_set = set(self._candidate_services)
            ordered = sorted(
                active_svcs,
                key=lambda s: (0 if s in cand_set else 1, -len(self._per_service_streams[s].splitlines()), s),
            )
            summaries: list[dict[str, Any]] = []
            for svc in ordered[:8]:
                lines = self._per_service_streams[svc].splitlines()
                idx = _uniform_stride_indices(len(lines), 3)
                sample = [lines[i][:180] for i in idx]
                summaries.append(
                    {
                        "service": svc,
                        "event_count": len(lines),
                        "uniform_samples": sample,
                    }
                )
            return {
                "triage_mode": "raw_uniform_samples",
                "active_services_count": len(active_svcs),
                "service_summaries": summaries,
                "note": "Uniform chronological samples across busiest active services (raw baseline).",
            }

        if self._arm_kind == "regex":
            # Per-service SRE grep match counts & density (0 ear tokens)
            rows: list[dict[str, Any]] = []
            for svc in active_svcs:
                lines = self._per_service_streams[svc].splitlines()
                matched_lines = [ln for ln in lines if SRE_REGEX.search(ln)]
                n_matches = sum(len(SRE_REGEX.findall(ln)) for ln in matched_lines)
                density = len(matched_lines) / float(max(1, len(lines)))
                rows.append(
                    {
                        "service": svc,
                        "event_count": len(lines),
                        "regex_matched_lines": len(matched_lines),
                        "regex_match_count": int(n_matches),
                        "regex_line_density": round(density, 4),
                        "sample_match": matched_lines[-1][:220] if matched_lines else "",
                    }
                )
            rows.sort(
                key=lambda r: (
                    -int(r["regex_match_count"]),
                    -float(r["regex_line_density"]),
                    r["service"],
                )
            )
            return {
                "triage_mode": "sre_regex_grep",
                "regex_pattern": SRE_REGEX_PATTERN,
                "active_services_count": len(active_svcs),
                "service_summaries": rows[:10],
                "note": "Per-service SRE regex match counts and line density (0 ear tokens).",
            }

        # lazy_0p6b: Lazily score ONLY the M=4 candidate services (zero upfront cluster scan!)
        summaries = []
        for svc in self._lazy_candidates:
            scored = self._ensure_lazy_scored(svc)
            if scored is None:
                continue
            se, scores, sel_blocks, _lps = scored
            if not scores or not sel_blocks:
                continue
            svc_txt = self._per_service_streams[svc]
            top_b = int(sel_blocks[0])
            c_s, c_e = se.block_char_spans[top_b]
            preview = svc_txt[c_s:c_e].strip()[:320]
            top3 = [float(scores[b]) for b in sel_blocks[:3]]
            summaries.append(
                {
                    "service": svc,
                    "peak_anomaly_score": round(float(scores[top_b]), 4),
                    "top3_mean_score": round(sum(top3) / float(max(1, len(top3))), 4),
                    "num_blocks": int(se.num_blocks),
                    "top_block_preview": preview,
                }
            )
        summaries.sort(
            key=lambda r: (-float(r["peak_anomaly_score"]), -float(r["top3_mean_score"]), r["service"])
        )
        unscanned = max(0, len(active_svcs) - len(self.touched_services))
        return {
            "triage_mode": "lazy_per_service_0p6b",
            "lazy_services_scanned": list(self._lazy_candidates),
            "unscanned_background_services": int(unscanned),
            "service_summaries": summaries,
            "note": (
                "Lazily scored top M=4 trace/burst candidate services with isolated per-service 0.6B "
                "hidden+spectral gate. Call inspect_logs_and_traces(service=...) on any service for its top-10% blocks."
            ),
        }

    def call(self, tool_name: str, args: Mapping[str, Any] | None = None) -> dict[str, Any]:
        clean_args = dict(args or {})
        name = str(tool_name).strip()

        if name == "get_metric_anomalies":
            if not self._metrics_enabled:
                raise ToolError(
                    "get_metric_anomalies is disabled in Logs+Traces-Only mode (OS metrics unavailable)."
                )
            assert self._blind_metric_anomalies is not None and self._per_service_metrics is not None
            svc_arg = clean_args.get("service")
            top_k = max(1, min(30, int(clean_args.get("top_k") or 12)))
            if isinstance(svc_arg, str) and svc_arg.strip():
                svc_norm = to_service(svc_arg)
                rows = self._per_service_metrics.get(svc_norm, [])[:top_k]
                result: dict[str, Any] = {
                    "service": svc_norm,
                    "metrics": rows,
                    "note": "Blind unsupervised robust-z and late-vs-early window stats (no inject_time).",
                }
            else:
                result = {
                    "top_anomalous_metrics": self._blind_metric_anomalies[:top_k],
                    "note": "Blind unsupervised robust-z and late-vs-early window stats (no inject_time).",
                }

        elif name == "list_services":
            result = {
                "case_id": self._case_id,
                "system": self._system_name,
                "dataset": self._dataset,
                "candidate_services": list(self._candidate_services),
                "services_with_telemetry": sorted(self._per_service_streams.keys()),
                "has_metrics": self._metrics_enabled,
                "has_logs": self._has_logs,
                "has_traces": self._has_traces,
                "stream_duration_seconds": self._stream_duration_seconds,
            }

        elif name == "get_trace_callgraph_overview":
            top_k = max(1, min(25, int(clean_args.get("top_k") or 10)))
            ov = dict(self._trace_overview_cache)
            ov["services"] = list(ov.get("services", []))[:top_k]
            result = ov

        elif name == "triage_service_logs":
            result = self._triage_service_logs()

        elif name == "inspect_logs_and_traces":
            svc_arg = clean_args.get("service")
            page = max(1, int(clean_args.get("page") or 1))
            if isinstance(svc_arg, str) and svc_arg.strip():
                svc_norm = to_service(svc_arg)
                src = self._render_service_telemetry(svc_norm)
                svc_filter: str | None = svc_norm
            else:
                svc_filter = None
                if self._arm_kind == "raw":
                    src = self._raw_stream_text
                elif self._arm_kind == "regex":
                    parts = [
                        f"=== service={s} ===\n{txt}"
                        for s in sorted(self._per_service_streams)
                        if (txt := self._render_service_telemetry(s))
                    ]
                    src = "\n\n".join(parts)
                else:
                    # Lazy cap: even if model passes service=None, never scan > M=4 candidate services!
                    parts = [
                        f"=== service={s} ===\n{txt}"
                        for s in self._lazy_candidates
                        if (txt := self._render_service_telemetry(s))
                    ]
                    src = "\n\n".join(parts)

            if not src.strip():
                snippet = "(No matching log/trace telemetry spans available for this service/view.)"
                total_pages = 1
            else:
                chunk_chars = max(1000, self._max_tool_chars - 512)
                total_pages = max(1, int(math.ceil(len(src) / float(chunk_chars))))
                p_clamped = min(page, total_pages)
                end_pos = len(src) - (p_clamped - 1) * chunk_chars
                start_pos = max(0, end_pos - chunk_chars)
                snippet = src[start_pos:end_pos]
            result = {
                "service_filter": svc_filter,
                "page": page,
                "total_pages": total_pages,
                "telemetry": self._cap(snippet),
            }

        elif name == "submit":
            raw_ranks = clean_args.get("ranks") or []
            if isinstance(raw_ranks, str):
                raw_ranks = [s.strip() for s in raw_ranks.split(",") if s.strip()]
            ranks = normalize_service_ranks([str(x) for x in raw_ranks])[:5]
            valid_set = set(self._candidate_services)
            filtered_ranks = [r for r in ranks if r in valid_set]
            final_ranks = filtered_ranks if filtered_ranks else ranks
            self.submission = {
                "ranks": final_ranks,
                "reasoning": str(clean_args.get("reasoning") or "")[:500],
            }
            result = {"status": "submitted", "ranks": final_ranks}

        else:
            valid_tools = (
                "list_services, get_metric_anomalies, inspect_logs_and_traces, submit"
                if self._metrics_enabled
                else "list_services, get_trace_callgraph_overview, triage_service_logs, inspect_logs_and_traces, submit"
            )
            result = {"error": f"Unknown tool {name!r}. Valid tools: {valid_tools}."}

        self.calls.append({"seq": len(self.calls) + 1, "tool": name, "args": clean_args})
        return result


class MockSurgicalDiagnosisGenerator:
    """Deterministic strictly blind mock cortex supporting `logs_traces_only` and `full_toolkit` (`R6`)."""

    def __init__(self, model_name: str = "mock-qwen3-4b-base") -> None:
        self._model_name = str(model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    def generate_turn(
        self,
        messages: Sequence[Mapping[str, str]],
    ) -> tuple[str, int, int, float]:
        n_asst = sum(1 for m in messages if m.get("role") == "assistant")
        prompt_tok = sum(max(1, len(str(m.get("content", ""))) // 4) for m in messages)
        sys_txt = str(messages[0].get("content", "")) if messages else ""
        logs_only = "triage_service_logs" in sys_txt
        full_user = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
        has_traces = "traces=True" in full_user

        if logs_only:
            if n_asst == 0:
                return json.dumps({"tool": "triage_service_logs", "args": {}}), prompt_tok, 16, 0.001
            if n_asst == 1 and has_traces:
                return (
                    json.dumps({"tool": "get_trace_callgraph_overview", "args": {"top_k": 10}}),
                    prompt_tok,
                    18,
                    0.001,
                )
        else:
            if n_asst == 0:
                return (
                    json.dumps({"tool": "get_metric_anomalies", "args": {"service": None, "top_k": 12}}),
                    prompt_tok,
                    20,
                    0.001,
                )

        # Extract candidate services strictly from conversation messages
        cand_match = re.search(r"candidate_services:\s*(\[[^\]]+\])", full_user)
        cands: list[str] = []
        if cand_match:
            try:
                cands = [str(s) for s in json.loads(cand_match.group(1))]
            except Exception:
                cands = []
        if not cands:
            cands = sorted(set(re.findall(r"svc=([a-z0-9-]+)", full_user.lower())))

        scores: dict[str, float] = {s: 0.0 for s in cands}

        # Parse structured JSON tool outputs cleanly
        for m in messages:
            if m.get("role") != "user":
                continue
            txt = str(m.get("content", ""))
            j_start = txt.find("{")
            if j_start < 0:
                continue
            j_end = txt.rfind("}")
            if j_end <= j_start:
                continue
            try:
                obj = json.loads(txt[j_start : j_end + 1])
            except Exception:
                continue
            if not isinstance(obj, dict):
                continue

            for row in obj.get("service_summaries") or []:
                if not isinstance(row, dict):
                    continue
                svc = to_service(str(row.get("service", "")))
                if svc not in scores:
                    continue
                if "peak_anomaly_score" in row:
                    scores[svc] += 1.5 * float(row["peak_anomaly_score"])
                if "regex_match_count" in row:
                    scores[svc] += 0.5 * float(row["regex_match_count"])
                prev = str(row.get("top_block_preview") or row.get("sample_match") or "")
                if prev and (SRE_REGEX.search(prev) or "oom" in prev.lower() or "status=5" in prev.lower()):
                    scores[svc] += 5.0
                for smp in row.get("uniform_samples") or []:
                    if SRE_REGEX.search(str(smp)):
                        scores[svc] += 2.0

            for row in obj.get("services") or []:
                if not isinstance(row, dict):
                    continue
                svc = to_service(str(row.get("service", "")))
                if svc in scores:
                    scores[svc] += 0.35 * float(row.get("rpc_anomaly_score", 0.0))

            for row in obj.get("top_anomalous_metrics") or []:
                if not isinstance(row, dict):
                    continue
                svc = to_service(str(row.get("service", "")))
                if svc in scores:
                    scores[svc] += 0.25 * float(row.get("blind_anomaly_score", 0.0))

            tel = str(obj.get("telemetry") or "")
            svc_f = obj.get("service_filter")
            if tel:
                for ln in tel.splitlines():
                    low = ln.lower()
                    ms = re.search(r"svc=([a-z0-9-]+)", low)
                    svc = ms.group(1) if ms else (to_service(str(svc_f)) if svc_f else "")
                    if svc in scores:
                        if SRE_REGEX.search(ln) or "status=5" in low or "oom" in low:
                            scores[svc] += 3.5
                        else:
                            scores[svc] += 0.05

        ranked = sorted(cands, key=lambda s: (-scores.get(s, 0.0), s))
        top_svc = ranked[0] if ranked else "unknown"

        # Inspect top service before submitting
        inspect_turn = 2 if (logs_only and has_traces) else 1
        if n_asst == inspect_turn:
            return (
                json.dumps(
                    {"tool": "inspect_logs_and_traces", "args": {"service": top_svc, "page": 1}}
                ),
                prompt_tok,
                22,
                0.001,
            )

        return (
            json.dumps(
                {
                    "tool": "submit",
                    "args": {
                        "ranks": ranked[:5],
                        "reasoning": f"Highest blind telemetry/trace anomaly evidence on {top_svc}.",
                    },
                }
            ),
            prompt_tok,
            34,
            0.001,
        )


def run_surgical_diagnosis_case(
    *,
    blind_view: BlindCaseView,
    arm_name: str,
    arm_kind: str,
    mode: str,
    per_service_streams: Mapping[str, str],
    generator: DiagnosisGenerator,
    per_service_block_spans: Mapping[str, Sequence[tuple[int, int]]] | None = None,
    score_service_fn: LazyServiceScorerFn | None = None,
    lazy_triage_candidates: Sequence[str] | None = None,
    keep_fraction: float = DEFAULT_KEEP_FRACTION,
    max_steps: int = DEFAULT_MAX_AGENT_STEPS,
    max_tool_chars: int = DEFAULT_MAX_TOOL_CHARS,
) -> dict[str, Any]:
    """Run one blind multi-turn surgical diagnosis (`logs_traces_only` or `full_toolkit`)."""
    toolkit = SurgicalBlindCaseToolkit(
        blind_view=blind_view,
        arm_name=arm_name,
        arm_kind=arm_kind,
        mode=mode,
        per_service_streams=per_service_streams,
        per_service_block_spans=per_service_block_spans,
        score_service_fn=score_service_fn,
        lazy_triage_candidates=lazy_triage_candidates,
        keep_fraction=keep_fraction,
        max_tool_chars=max_tool_chars,
    )

    if mode == "logs_traces_only":
        sys_prompt = DIAGNOSIS_SYSTEM_PROMPT_LOGS_TRACES_ONLY
        init_user = (
            f"Incident case_id={blind_view.case_id} | system={blind_view.system_name} ({blind_view.dataset})\n"
            f"candidate_services: {json.dumps(blind_view.candidate_services)}\n"
            f"Available modalities: metrics=DISABLED, logs={blind_view.has_logs}, traces={blind_view.has_traces}.\n"
            f"Diagnose the root-cause service in at most {int(max_steps)} tool steps and finish with `submit`."
        )
        valid_tools_hint = (
            '{"tool": "triage_service_logs"|"get_trace_callgraph_overview"|'
            '"inspect_logs_and_traces"|"list_services"|"submit", "args": {...}}.'
        )
    else:
        sys_prompt = DIAGNOSIS_SYSTEM_PROMPT
        init_user = (
            f"Incident case_id={blind_view.case_id} | system={blind_view.system_name} ({blind_view.dataset})\n"
            f"candidate_services: {json.dumps(blind_view.candidate_services)}\n"
            f"Available modalities: metrics=True, logs={blind_view.has_logs}, traces={blind_view.has_traces}.\n"
            f"Diagnose the root-cause service in at most {int(max_steps)} tool steps and finish with `submit`."
        )
        valid_tools_hint = (
            '{"tool": "inspect_logs_and_traces"|"get_metric_anomalies"|"list_services"|"submit", "args": {...}}.'
        )

    messages: list[dict[str, str]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": init_user},
    ]

    tot_prompt_tok = 0
    tot_comp_tok = 0
    tot_cortex_wall = 0.0
    last_text = ""

    for step in range(1, int(max_steps) + 1):
        reply, p_tok, c_tok, dt = generator.generate_turn(messages)
        tot_prompt_tok += int(p_tok)
        tot_comp_tok += int(c_tok)
        tot_cortex_wall += float(dt)
        last_text = reply
        messages.append({"role": "assistant", "content": reply})

        t_name, t_args = _parse_tool_call(reply)
        if t_name is None:
            messages.append(
                {
                    "role": "user",
                    "content": f"Invalid tool JSON. Reply with ONLY ONE JSON object: {valid_tools_hint}",
                }
            )
            continue

        try:
            obs = toolkit.call(t_name, t_args)
        except ToolError as exc:
            obs = {"error": f"ToolError: {exc}"}
            toolkit.calls.append({"seq": len(toolkit.calls) + 1, "tool": t_name, "args": t_args, "tool_error": True})

        if toolkit.submission is not None:
            break
        remaining = int(max_steps) - step
        obs_str = json.dumps(obs, sort_keys=True)
        if len(obs_str) > max_tool_chars:
            obs_str = obs_str[:max_tool_chars] + "...}"
        nudge = (
            " FINAL STEP NEXT: You MUST call `submit` on your next turn."
            if remaining == 1
            else f" ({remaining} tool steps remaining.)"
        )
        messages.append({"role": "user", "content": f"Tool `{t_name}` result:\n{obs_str}\n{nudge}"})

    submitted_cleanly = toolkit.submission is not None
    if not submitted_cleanly:
        messages.append(
            {
                "role": "user",
                "content": (
                    "Step limit reached. Reply ONLY with a `submit` JSON call ranking up to 5 "
                    f"services strictly from {json.dumps(blind_view.candidate_services)}:\n"
                    '{"tool": "submit", "args": {"ranks": ["svc1", "svc2", "svc3", "svc4", "svc5"], "reasoning": "..."}}'
                ),
            }
        )
        reply, p_tok, c_tok, dt = generator.generate_turn(messages)
        tot_prompt_tok += int(p_tok)
        tot_comp_tok += int(c_tok)
        tot_cortex_wall += float(dt)
        last_text = reply
        t_name, t_args = _parse_tool_call(reply)
        if t_name == "submit":
            toolkit.call("submit", t_args)
            submitted_cleanly = toolkit.submission is not None

    if toolkit.submission is not None and toolkit.submission.get("ranks"):
        ranks = list(toolkit.submission["ranks"])
        reasoning = str(toolkit.submission.get("reasoning", ""))
    else:
        ranks = _fallback_extract_ranks(last_text, blind_view.candidate_services)
        reasoning = f"fallback_parse: {last_text[:200]}"

    return {
        "case_id": blind_view.case_id,
        "arm_name": str(arm_name),
        "mode": str(mode),
        "ranks": ranks[:5],
        "reasoning": reasoning,
        "tool_calls": list(toolkit.calls),
        "num_tool_calls": len(toolkit.calls),
        "submitted_cleanly": bool(submitted_cleanly),
        "touched_services": list(toolkit.touched_services),
        "num_lazy_services_scanned": len(toolkit.touched_services),
        "lazy_ear_prefill_tokens": int(toolkit.lazy_ear_prefill_tokens),
        "lazy_ear_wall_seconds": round(float(toolkit.lazy_ear_wall_seconds), 5),
        "cortex_input_tokens": int(tot_prompt_tok),
        "cortex_output_tokens": int(tot_comp_tok),
        "cortex_total_tokens": int(tot_prompt_tok + tot_comp_tok),
        "cortex_wall_seconds": round(float(tot_cortex_wall), 4),
        "plackett_luce_trajectories": {
            svc: {"blocks": list(blks), "old_step_log_probs": list(lps)}
            for svc, (blks, lps) in toolkit.plackett_luce_trajectories.items()
        },
    }


def run_per_service_posthoc_forensics(
    *,
    answers: Sequence[CaseGroundTruth],
    persvc_ears_by_id: Mapping[str, CachedPerServiceEarCase],
    persvc_streams_by_id: Mapping[str, Mapping[str, str]],
    persvc_spans_by_id: Mapping[str, Mapping[str, Sequence[StreamSpanMeta]]],
    method_scores_by_case_svc: Mapping[str, Mapping[str, Mapping[str, Sequence[float]]]],
    lazy_candidates_by_id: Mapping[str, Sequence[str]] | None = None,
    ac1_by_method_and_case: Mapping[str, Mapping[str, bool]] | None = None,
    keep_fraction: float = DEFAULT_KEEP_FRACTION,
) -> dict[str, Any]:
    """Read-only Table 3 Anti-UUID & Per-Service Sensory Forensics (`60` blind cases).

    Evaluates EVERY method on the exact same per-service `W=64` block grid under TWO views:
      1. `global_top10_from_persvc`: Exact `10%` cluster-wide block budget ranked across all
         services using each method's strictly per-service isolated block scores (1:1 apples-to-apples
         vs Exp 2.2 Table 3 `0.92x / 1.01x` overall, `0.74x` Train Ticket, `43.9%` pre-inject UUIDs!).
      2. `per_service_10pct_quota`: Exact `K_s = max(1, ceil(0.10 * N_s))` selected within each
         service independently, PLUS `within_rc_service` post-inject vs pre-inject UUID precision
         inside the true root-cause service `s*` itself.
    """
    # Pre-classify every `(case_id, svc, b)` block strictly post-hoc
    case_flat_blocks: dict[str, list[tuple[str, int, str, bool, bool]]] = {}
    for gt in answers:
        cid = gt.case_id
        pe = persvc_ears_by_id[cid]
        sp_map = persvc_spans_by_id[cid]
        rows: list[tuple[str, int, str, bool, bool]] = []
        for svc in sorted(pe.services.keys()):
            se = pe.services[svc]
            spans = sp_map.get(svc, [])
            cats, is_rc, is_hi = classify_blocks_posthoc(
                block_char_spans=se.block_char_spans,
                span_metas=spans,
                ground_truth=gt,
            )
            for b in range(se.num_blocks):
                rows.append((svc, b, cats[b], is_rc[b], is_hi[b]))
        case_flat_blocks[cid] = rows

    def _eval_view(method_name: str, selection_mode: str) -> dict[str, Any]:
        scores_by_case = method_scores_by_case_svc[method_name]
        ac1_map = (ac1_by_method_and_case or {}).get(method_name, {})

        def _summarize(sub_answers: Sequence[CaseGroundTruth]) -> dict[str, Any]:
            n_cases_with_rc = 0
            case_hit_rc = 0
            tot_rc_blocks = 0
            sel_rc_blocks = 0
            tot_stream_blocks = 0
            tot_sel_blocks = 0
            per_case_rocs: list[float] = []

            # Within-root-cause-service post-inject vs pre-inject UUID breakdown
            rc_svc_sel_total = 0
            rc_svc_sel_post = 0
            rc_svc_sel_pre_uuid = 0
            rc_svc_sel_prefix = 0

            tax_all = {
                "opening_prefix": 0,
                "pre_inject_static": 0,
                "pre_inject_high_entropy_uuid": 0,
                "downstream_chatter": 0,
                "true_root_cause": 0,
                "total_selected": 0,
            }
            tax_missed = {
                "opening_prefix": 0,
                "pre_inject_static": 0,
                "pre_inject_high_entropy_uuid": 0,
                "downstream_chatter": 0,
                "true_root_cause": 0,
                "total_selected": 0,
                "num_missed_cases": 0,
            }

            for gt in sub_answers:
                cid = gt.case_id
                rc_target = to_service(gt.root_cause_service)
                flat = case_flat_blocks[cid]
                n_total = len(flat)
                if n_total == 0:
                    continue
                svc_score_map = scores_by_case.get(cid, {})
                flat_scores = [
                    float(svc_score_map.get(svc, [0.0] * (b + 1))[b]) for svc, b, _, _, _ in flat
                ]

                if selection_mode == "global_top10_from_persvc":
                    k_tot = compute_keep_budget(n_total, keep_fraction=keep_fraction)
                    if method_name == "arm_b_sre_regex_persvc":
                        matching = [
                            (flat_scores[i], i) for i in range(n_total) if flat_scores[i] > 0.0
                        ]
                        matching.sort(key=lambda pair: (-pair[0], -pair[1]))
                        chosen_idx = {i for _, i in matching[:k_tot]}
                    else:
                        chosen_idx = set(select_top_k_deterministic(flat_scores, k_tot))
                else:
                    # Per-service K_s = max(1, ceil(0.10 * N_s)) quota
                    chosen_idx = set()
                    svc_indices: dict[str, list[int]] = {}
                    for i, (svc, _b, _, _, _) in enumerate(flat):
                        svc_indices.setdefault(svc, []).append(i)
                    for svc, idxs in svc_indices.items():
                        k_s = compute_keep_budget(len(idxs), keep_fraction=keep_fraction)
                        if method_name == "arm_b_sre_regex_persvc":
                            matching = [(flat_scores[i], i) for i in idxs if flat_scores[i] > 0.0]
                            matching.sort(key=lambda pair: (-pair[0], -pair[1]))
                            chosen_idx.update(i for _, i in matching[:k_s])
                        else:
                            local_sc = [flat_scores[i] for i in idxs]
                            for loc in select_top_k_deterministic(local_sc, k_s):
                                chosen_idx.add(idxs[loc])

                n_rc = sum(1 for _, _, _, is_rc, _ in flat if is_rc)
                n_rc_sel = sum(1 for i in chosen_idx if flat[i][3])
                tot_stream_blocks += n_total
                tot_sel_blocks += len(chosen_idx)
                tot_rc_blocks += n_rc
                sel_rc_blocks += n_rc_sel
                if n_rc > 0:
                    n_cases_with_rc += 1
                    if n_rc_sel > 0:
                        case_hit_rc += 1

                if 0 < n_rc < n_total:
                    y_true = [1 if row[3] else 0 for row in flat]
                    per_case_rocs.append(float(compute_roc_auc(y_true, flat_scores)))

                is_missed = (cid in ac1_map) and (not bool(ac1_map[cid]))
                if is_missed:
                    tax_missed["num_missed_cases"] += 1

                for i in chosen_idx:
                    svc, _b, cat, is_rc, is_hi = flat[i]
                    tax_all[cat] += 1
                    tax_all["total_selected"] += 1
                    if is_hi:
                        tax_all["pre_inject_high_entropy_uuid"] += 1
                    if is_missed:
                        tax_missed[cat] += 1
                        tax_missed["total_selected"] += 1
                        if is_hi:
                            tax_missed["pre_inject_high_entropy_uuid"] += 1
                    if svc == rc_target:
                        rc_svc_sel_total += 1
                        if is_rc:
                            rc_svc_sel_post += 1
                        if is_hi:
                            rc_svc_sel_pre_uuid += 1
                        if cat == "opening_prefix":
                            rc_svc_sel_prefix += 1

            rc_block_recall = (sel_rc_blocks / float(tot_rc_blocks)) if tot_rc_blocks > 0 else 0.0
            case_rc_capture = (case_hit_rc / float(n_cases_with_rc)) if n_cases_with_rc > 0 else 0.0
            base_rate = (tot_rc_blocks / float(tot_stream_blocks)) if tot_stream_blocks > 0 else 0.0
            sel_rate = (sel_rc_blocks / float(tot_sel_blocks)) if tot_sel_blocks > 0 else 0.0
            conc_lift = (sel_rate / base_rate) if base_rate > 1e-12 else 0.0
            mean_roc = (sum(per_case_rocs) / float(len(per_case_rocs))) if per_case_rocs else 0.0

            def _pct_tax(d: Mapping[str, int]) -> dict[str, Any]:
                denom = float(max(1, d["total_selected"]))
                res: dict[str, Any] = {
                    "total_selected_blocks": int(d["total_selected"]),
                    "opening_prefix_pct": round(100.0 * d["opening_prefix"] / denom, 2),
                    "pre_inject_static_pct": round(100.0 * d["pre_inject_static"] / denom, 2),
                    "pre_inject_high_entropy_uuid_pct": round(
                        100.0 * d["pre_inject_high_entropy_uuid"] / denom, 2
                    ),
                    "downstream_chatter_pct": round(100.0 * d["downstream_chatter"] / denom, 2),
                    "true_root_cause_pct": round(100.0 * d["true_root_cause"] / denom, 2),
                }
                if "num_missed_cases" in d:
                    res["num_missed_cases"] = int(d["num_missed_cases"])
                return res

            return {
                "num_cases": len(sub_answers),
                "num_cases_with_rc_spans": int(n_cases_with_rc),
                "case_rc_capture_rate": round(case_rc_capture, 4),
                "rc_block_recall": round(rc_block_recall, 4),
                "stream_rc_base_rate": round(base_rate, 4),
                "selected_rc_precision": round(sel_rate, 4),
                "signal_concentration_lift": round(conc_lift, 3),
                "mean_block_roc_auc": round(mean_roc, 4),
                "retention_fraction": round(
                    (tot_sel_blocks / float(tot_stream_blocks)) if tot_stream_blocks > 0 else 0.0,
                    4,
                ),
                "taxonomy_all": _pct_tax(tax_all),
                "taxonomy_missed_ac1": _pct_tax(tax_missed),
                "within_rc_service": {
                    "selected_blocks": int(rc_svc_sel_total),
                    "post_inject_rc_pct": round(
                        100.0 * rc_svc_sel_post / float(max(1, rc_svc_sel_total)), 2
                    ),
                    "pre_inject_uuid_pct": round(
                        100.0 * rc_svc_sel_pre_uuid / float(max(1, rc_svc_sel_total)), 2
                    ),
                    "opening_prefix_pct": round(
                        100.0 * rc_svc_sel_prefix / float(max(1, rc_svc_sel_total)), 2
                    ),
                },
            }

        return {
            "overall": _summarize(answers),
            "by_suite": {
                s: _summarize([g for g in answers if g.suite == s]) for s in ("RE2", "RE3")
            },
            "by_system": {
                sy: _summarize([g for g in answers if g.system_short == sy]) for sy in ("OB", "SS", "TT")
            },
        }

    lazy_m4_audit: dict[str, Any] = {}
    if lazy_candidates_by_id is not None:
        def _m4_cov(sub: Sequence[CaseGroundTruth]) -> dict[str, Any]:
            hits = sum(
                1
                for g in sub
                if to_service(g.root_cause_service) in set(lazy_candidates_by_id.get(g.case_id, ()))
            )
            return {
                "n": len(sub),
                "hits": int(hits),
                "rc_in_m4_rate": round(hits / float(max(1, len(sub))), 4),
            }

        lazy_m4_audit = {
            "overall": _m4_cov(answers),
            "by_suite": {s: _m4_cov([g for g in answers if g.suite == s]) for s in ("RE2", "RE3")},
            "by_system": {sy: _m4_cov([g for g in answers if g.system_short == sy]) for sy in ("OB", "SS", "TT")},
        }

    return {
        "global_top10_from_persvc": {
            m: _eval_view(m, "global_top10_from_persvc") for m in method_scores_by_case_svc
        },
        "per_service_10pct_quota": {
            m: _eval_view(m, "per_service_10pct_quota") for m in method_scores_by_case_svc
        },
        "lazy_m4_candidate_audit": lazy_m4_audit,
    }


__all__ = [
    "BLIND_COUNT_PER_SUITE",
    "BlindCaseToolkit",
    "BlindCaseView",
    "CAL_COUNTS_PER_SUITE",
    "CaseGroundTruth",
    "CaseIndexRecord",
    "DEFAULT_LAZY_TRIAGE_M",
    "DEFAULT_MAX_AGENT_STEPS",
    "DEFAULT_MAX_TOOL_CHARS",
    "DIAGNOSIS_SYSTEM_PROMPT",
    "DIAGNOSIS_SYSTEM_PROMPT_LOGS_TRACES_ONLY",
    "DiagnosisGenerator",
    "FORBIDDEN_BLIND_KEYS",
    "HFBaseDiagnosisGenerator",
    "LazyServiceScorerFn",
    "MemoizedDiagnosisGenerator",
    "MockDiagnosisGenerator",
    "MockSurgicalDiagnosisGenerator",
    "RCAEVAL_HF_REPO_ID",
    "RCAEVAL_SUITES",
    "SRE_REGEX",
    "SRE_REGEX_PATTERN",
    "StreamSpanMeta",
    "SurgicalBlindCaseToolkit",
    "ToolError",
    "assert_blind_view_clean",
    "build_stratified_rcaeval_split",
    "classify_blocks_posthoc",
    "compute_blind_log_burstiness",
    "compute_blind_metric_summary_from_columns",
    "compute_blind_trace_callgraph_overview",
    "ensure_selected_cases_cached",
    "inspected_root_from_calls",
    "load_case_from_parquet",
    "load_rcaeval_cases_index",
    "make_anonymized_case_id",
    "normalize_service_ranks",
    "parse_blind_stream_events",
    "partition_blind_stream_by_service",
    "partition_spans_by_service",
    "run_blind_diagnosis_case",
    "run_per_service_posthoc_forensics",
    "run_posthoc_forensics",
    "run_surgical_diagnosis_case",
    "score_blind_predictions",
    "select_lazy_triage_candidates",
    "select_sre_regex_blocks",
    "serialize_blind_telemetry_stream",
    "to_service",
]

