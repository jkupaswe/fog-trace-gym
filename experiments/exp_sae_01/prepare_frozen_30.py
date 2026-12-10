#!/usr/bin/env python3
"""Stage A Gate 3: Deterministically freeze and pre-tokenize N=30 RCAEval RE2 traces.

Pre-registered protocol (Exp SAE-01):
- SEED = 20261210
- Systems: RE2-OB (10), RE2-SS (10), RE2-TT (10), stratified across distinct fault types
  (`cpu`, `delay`, `disk`, `loss`, `mem`, `socket`) BEFORE running any model.
- Source: `phamquiluan/RCAEval` (`logs.parquet` / `logs.csv` + `inject_time.txt` ONLY;
  zero multi-GB `traces` archives).
- Preserves chronological ordering, raw timestamps, raw container/service names, and
  unedited log messages (all random hex UUIDs/IDs intact).
- Tokenized locally with `google/gemma-2-2b` (`<= 12,288` tokens, `>= 1,024` pre-fault
  tokens `ts < t_inject`, covering `[t_inject, t_inject + 60s]`).
- Precomputes sliding 5-token window metadata `[n-5 : n]` (`n in 64 .. T`):
    * `y`: `0` if `ts < t_inject`; `1` if `t_inject <= ts <= t_inject + 60s` and emitted by
      `root_cause_service`; `-1` (masked) otherwise.
    * `y_any_onset`: `0` if `ts < t_inject`; `1` if `t_inject <= ts <= t_inject + 60s`
      (any service); `-1` otherwise.
    * `has_uuid_or_hex`: `True` if decoded `[n-5 : n]` matches UUID or `\\b[0-9a-fA-F]{8,}\\b`.
"""

from __future__ import annotations

from bisect import bisect_right
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download
import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

SEED = 20261210
MAX_SEQ_TOKENS = 12288
MIN_PRE_FAULT_TOKENS = 1024
BURN_IN_N = 64
WINDOW_LEN = 5
RCAEVAL_REPO = "phamquiluan/RCAEval"
SUITES = ("RE2-OB", "RE2-SS", "RE2-TT")

UUID_OR_HEX_RE = re.compile(
    r"(?:[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
    r"|\b[0-9a-fA-F]{8,}\b)"
)


def load_hf_token(repo_root: Path) -> str:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    env_file = repo_root / ".env.verda"
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            s = line.strip()
            if s.startswith("HF_TOKEN="):
                tok = s.split("=", 1)[1].strip()
                os.environ["HF_TOKEN"] = tok
                return tok
    raise RuntimeError("HF_TOKEN not found in environment or .env.verda")


def to_unix_seconds(val: Any) -> float:
    if hasattr(val, "timestamp"):
        return float(val.timestamp())
    x = float(val)
    if x > 1e17:
        return x / 1e9
    if x > 1e14:
        return x / 1e6
    if x > 1e11:
        return x / 1e3
    return x


def norm_service_group(container_name: str) -> str:
    """Blind container -> service grouping (`-db` / `-mongo` sidecars folded to service)."""
    s = str(container_name).strip().lower().split("_")[0]
    if s.endswith("-db"):
        return s[:-3]
    if s.endswith("-mongo") and s.startswith("ts-"):
        return s[:-6] + "-service"
    return s


def is_root_cause_container(container_name: str, root_cause_service: str) -> bool:
    """Official RCAEval service match (`container` or its `-db` sidecar matches `root_cause_service`)."""
    s = str(container_name).strip().lower().split("_")[0]
    rc = str(root_cause_service).strip().lower()
    if s == rc:
        return True
    if s.endswith("-db") and s[:-3] == rc:
        return True
    return False


def uniform_stride_indices(n: int, cap: int) -> list[int]:
    if cap <= 0 or n <= 0:
        return []
    if n <= cap:
        return list(range(n))
    if cap == 1:
        return [n // 2]
    step = float(n - 1) / float(cap - 1)
    seen: set[int] = set()
    out: list[int] = []
    for i in range(cap):
        idx = min(n - 1, max(0, int(round(i * step))))
        if idx not in seen:
            seen.add(idx)
            out.append(idx)
    return out


def ensure_case_files(cache_dir: Path, raw_case_name: str) -> Path:
    cdir = cache_dir / raw_case_name
    has_logs = (cdir / "logs.parquet").is_file() or (cdir / "logs.csv").is_file()
    has_inj = (cdir / "inject_time.txt").is_file()
    if not (has_logs and has_inj):
        snapshot_download(
            repo_id=RCAEVAL_REPO,
            repo_type="dataset",
            allow_patterns=[
                f"{raw_case_name}/logs.parquet",
                f"{raw_case_name}/logs.csv",
                f"{raw_case_name}/inject_time.txt",
            ],
            local_dir=str(cache_dir),
        )
    return cdir


def read_raw_logs_window(
    case_dir: Path,
    t_inject: float,
    rel_start_s: float = -300.0,
    rel_end_s: float = 120.0,
) -> list[tuple[float, int, str, str, str]]:
    """Read & chronologically sort raw logs in `[t_inject + rel_start_s, t_inject + rel_end_s]`.

    Returns tuples `(ts_sec, orig_idx, raw_ts_str, raw_container, raw_message)`.
    """
    rows: list[tuple[float, int, str, str, str]] = []
    pq_path = case_dir / "logs.parquet"
    csv_path = case_dir / "logs.csv"
    t_lo = t_inject + rel_start_s
    t_hi = t_inject + rel_end_s

    if pq_path.is_file():
        tbl = pq.read_table(pq_path)
        cols = tbl.to_pydict()
        ts_col = "timestamp" if "timestamp" in cols else "time"
        svc_col = "container_name" if "container_name" in cols else "service"
        msg_col = "message" if "message" in cols else "log"
        for i, (t_raw, s_raw, m_raw) in enumerate(zip(cols[ts_col], cols[svc_col], cols[msg_col])):
            if t_raw is None or m_raw is None:
                continue
            tf = to_unix_seconds(t_raw)
            if t_lo <= tf <= t_hi:
                rows.append((tf, i, str(t_raw), str(s_raw or ""), str(m_raw)))
    elif csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", errors="replace") as f:
            reader = csv.DictReader(f)
            for i, r in enumerate(reader):
                t_raw = r.get("timestamp") or r.get("time")
                m_raw = r.get("message") or r.get("log")
                s_raw = r.get("container_name") or r.get("service") or ""
                if not t_raw or m_raw is None:
                    continue
                tf = to_unix_seconds(t_raw)
                if t_lo <= tf <= t_hi:
                    rows.append((tf, i, str(t_raw), str(s_raw), str(m_raw)))
    else:
        return []

    rows.sort(key=lambda x: (x[0], x[1]))
    return rows


def build_stationary_multiplexed_trace(
    rows_300_120: list[tuple[float, int, str, str, str]],
    t_inject: float,
    root_cause_service: str,
    tokenizer: Any,
    max_tokens: int = MAX_SEQ_TOKENS,
) -> dict[str, Any] | None:
    """Build a blind, constant-wall-clock-rate chronological trace <= 12,288 tokens.

    Uses 4.5 equal-density wall-clock bins across `[t_inject - 180s, t_inject + 90s]`
    (within `[t_inject - 300s, t_inject + 120s]`):
      - `[-180, -120)`, `[-120, -60)`, `[-60, 0)`, `[0, +60]`, `(+60, +90]`
    at a constant stationary rate of `~2,720 tokens / 60s` across all bins, with
    blind water-filling equal-service allocation inside each bin (zero knowledge of
    `root_cause_service` or `t_inject`).
    """
    # Bin definitions: (rel_lo, rel_hi, inclusive_hi, weight_minutes)
    bin_specs = [
        (-180.0, -120.0, False, 1.0),
        (-120.0, -60.0, False, 1.0),
        (-60.0, 0.0, False, 1.0),
        (0.0, 60.0, True, 1.0),
        (60.0, 90.0, True, 0.5),
    ]
    total_weight = sum(b[3] for b in bin_specs)  # 4.5 minutes
    usable_budget = max_tokens - 24  # safety margin for BOS and boundary merges

    bins_grouped: list[dict[str, list[tuple[float, int, str, str, str]]]] = [
        {} for _ in bin_specs
    ]
    for r in rows_300_120:
        rel = r[0] - t_inject
        if rel < -180.0 or rel > 90.0:
            continue
        for b_idx, (lo, hi, inc_hi, _w) in enumerate(bin_specs):
            if (rel >= lo and rel < hi) or (inc_hi and rel >= lo and rel <= hi):
                if b_idx == 4 and rel == 60.0:
                    continue  # 60.0 belongs to [0, +60]
                grp = norm_service_group(r[3])
                bins_grouped[b_idx].setdefault(grp, []).append(r)
                break

    chosen_rows: list[tuple[float, int, str, str, str]] = []
    for b_idx, (_lo, _hi, _inc, w_min) in enumerate(bin_specs):
        gmap = bins_grouped[b_idx]
        if not gmap:
            continue
        bin_budget = int(usable_budget * (w_min / total_weight))
        cand_by_g: dict[str, list[tuple[float, int, str, str, str]]] = {}
        lens_by_g: dict[str, list[int]] = {}
        for g, grows in gmap.items():
            c_idxs = uniform_stride_indices(len(grows), min(len(grows), 48))
            c_rows = [grows[k] for k in c_idxs]
            # Format preserving raw timestamp, raw container_name, and raw unedited message
            c_texts = [f"{x[2]} {x[3]} {x[4]}\n" for x in c_rows]
            c_toks = tokenizer(c_texts, add_special_tokens=False)["input_ids"]
            cand_by_g[g] = c_rows
            lens_by_g[g] = [len(ids) for ids in c_toks]

        # Water-filling: sort groups by median line token cost so a single multi-KB stack dump
        # cannot starve 15 normal services on pass k=1 (100% blind to root_cause_service)
        groups = sorted(
            cand_by_g.keys(),
            key=lambda g: (lens_by_g[g][len(lens_by_g[g]) // 2], g),
        )
        k_per_g = {g: 0 for g in groups}
        cost_per_g = {g: 0 for g in groups}
        used_bin = 0
        while True:
            progressed = False
            for g in groups:
                c_rows = cand_by_g[g]
                c_lens = lens_by_g[g]
                nxt_k = k_per_g[g] + 1
                if nxt_k > len(c_rows):
                    continue
                sub = uniform_stride_indices(len(c_rows), nxt_k)
                new_cost = sum(c_lens[u] for u in sub)
                delta = new_cost - cost_per_g[g]
                if used_bin + delta <= bin_budget:
                    k_per_g[g] = nxt_k
                    cost_per_g[g] = new_cost
                    used_bin += delta
                    progressed = True
            if not progressed:
                break

        for g in groups:
            if k_per_g[g] > 0:
                for u in uniform_stride_indices(len(cand_by_g[g]), k_per_g[g]):
                    chosen_rows.append(cand_by_g[g][u])

    if not chosen_rows:
        return None

    chosen_rows.sort(key=lambda x: (x[0], x[1]))

    # Build full raw chronological text and exact character -> line intervals
    lines_str: list[str] = []
    line_starts: list[int] = []
    line_ts: list[float] = []
    line_is_rc: list[bool] = []
    cursor = 0
    for idx_l, (tf, _orig_i, raw_ts, raw_c, raw_msg) in enumerate(chosen_rows):
        clean_line = f"{raw_ts} {raw_c} {raw_msg}".replace("\r", " ").replace("\n", " ")
        if idx_l > 0:
            cursor += 1  # '\n' separator
        line_starts.append(cursor)
        lines_str.append(clean_line)
        line_ts.append(tf)
        line_is_rc.append(is_root_cause_container(raw_c, root_cause_service))
        cursor += len(clean_line)

    full_text = "\n".join(lines_str)
    enc = tokenizer(full_text, add_special_tokens=True, return_offsets_mapping=True)
    input_ids: list[int] = enc["input_ids"]
    offsets: list[tuple[int, int]] = enc["offset_mapping"]

    # Hard cap <= max_tokens if boundary merges exceeded by a few tokens
    if len(input_ids) > max_tokens:
        input_ids = input_ids[:max_tokens]
        offsets = offsets[:max_tokens]

    seq_len = len(input_ids)
    if seq_len < BURN_IN_N + 16:
        return None

    # Map every token t in 0..seq_len-1 to its emitting log line timestamp & service
    tok_ts = np.zeros(seq_len, dtype=np.float64)
    tok_is_rc = np.zeros(seq_len, dtype=bool)
    tok_ts[0] = line_ts[0]
    tok_is_rc[0] = line_is_rc[0]
    for t in range(1, seq_len):
        c0, c1 = offsets[t]
        probe_char = c0 if c1 <= c0 else (c0 + c1 - 1) // 2
        l_idx = max(0, bisect_right(line_starts, probe_char) - 1)
        tok_ts[t] = line_ts[l_idx]
        tok_is_rc[t] = line_is_rc[l_idx]

    n_pre_tokens = int(np.sum(tok_ts[1:] < t_inject))
    n_onset_any_tokens = int(np.sum((tok_ts[1:] >= t_inject) & (tok_ts[1:] <= t_inject + 60.0)))
    n_onset_rc_tokens = int(
        np.sum((tok_ts[1:] >= t_inject) & (tok_ts[1:] <= t_inject + 60.0) & tok_is_rc[1:])
    )

    # Verify protocol structural gates:
    # 1) >= 1,024 pre-fault tokens (ts < t_inject)
    # 2) covers [t_inject, t_inject + 60s] (has tokens before t_inject and >= t_inject + 45s / in onset)
    # 3) has positive primary windows (root_cause_service in [t_inject, t_inject + 60s])
    if n_pre_tokens < MIN_PRE_FAULT_TOKENS or n_onset_rc_tokens < 5:
        return None
    max_ts = float(np.max(tok_ts[1:]))
    if max_ts < t_inject + 50.0:
        return None

    # Precompute sliding 5-token suffix metadata for n in range(64, seq_len + 1)
    # Slice is input_ids[n - 5 : n] (5 tokens ending at token index n - 1)
    n_windows = seq_len - BURN_IN_N + 1
    y_primary = np.full(n_windows, -1, dtype=np.int8)
    y_any_onset = np.full(n_windows, -1, dtype=np.int8)
    has_uuid_or_hex = np.zeros(n_windows, dtype=bool)

    # Batch decode all 5-token windows for exact decoded regex check
    win_token_lists = [input_ids[n - WINDOW_LEN : n] for n in range(BURN_IN_N, seq_len + 1)]
    decoded_windows = tokenizer.batch_decode(win_token_lists, skip_special_tokens=False)

    for w_idx, n in enumerate(range(BURN_IN_N, seq_len + 1)):
        end_tok = n - 1
        ts_n = tok_ts[end_tok]
        rc_n = tok_is_rc[end_tok]
        if ts_n < t_inject:
            y_primary[w_idx] = 0
            y_any_onset[w_idx] = 0
        elif ts_n <= t_inject + 60.0:
            y_any_onset[w_idx] = 1
            if rc_n:
                y_primary[w_idx] = 1
        if UUID_OR_HEX_RE.search(decoded_windows[w_idx]) is not None:
            has_uuid_or_hex[w_idx] = True

    n_y0 = int(np.sum(y_primary == 0))
    n_y1 = int(np.sum(y_primary == 1))
    n_y0_uuid = int(np.sum((y_primary == 0) & has_uuid_or_hex))
    if n_y0 < 100 or n_y1 < 5 or n_y0_uuid < 10:
        return None

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.int32),
        "y_primary": torch.tensor(y_primary, dtype=torch.int8),
        "y_any_onset": torch.tensor(y_any_onset, dtype=torch.int8),
        "has_uuid_or_hex": torch.tensor(has_uuid_or_hex, dtype=torch.bool),
        "seq_len": seq_len,
        "n_lines": len(chosen_rows),
        "n_pre_tokens": n_pre_tokens,
        "n_onset_any_tokens": n_onset_any_tokens,
        "n_onset_rc_tokens": n_onset_rc_tokens,
        "n_windows": n_windows,
        "n_y0": n_y0,
        "n_y1": n_y1,
        "n_y0_uuid": n_y0_uuid,
        "n_any_y1": int(np.sum(y_any_onset == 1)),
        "rel_ts_min_s": round(float(np.min(tok_ts[1:]) - t_inject), 2),
        "rel_ts_max_s": round(float(max_ts - t_inject), 2),
    }


def main() -> None:
    repo_root = Path("/home/antigravity/jkupaswe/fog-trace-gym")
    out_dir = repo_root / "experiments" / "exp_sae_01"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("/home/antigravity/.cache/rcaeval_sae01")
    cache_dir.mkdir(parents=True, exist_ok=True)

    load_hf_token(repo_root)
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
    assert tokenizer.bos_token_id == 2, f"Unexpected bos_token_id={tokenizer.bos_token_id}"

    idx_path = hf_hub_download(
        repo_id=RCAEVAL_REPO, repo_type="dataset", filename="cases.parquet"
    )
    all_rows = pq.read_table(idx_path).to_pylist()

    frozen_cases_meta: list[dict[str, Any]] = []
    bundle_traces: list[dict[str, Any]] = []

    for ds in SUITES:
        avail = [r for r in all_rows if r.get("dataset") == ds and r.get("has_logs")]
        parsed: list[dict[str, Any]] = []
        for r in avail:
            raw_dir = str(r["case"]).strip()
            _, rest = raw_dir.split("_", 1)  # `{service}_{fault}_{instance}`
            svc_parsed, fault_parsed, inst_parsed = rest.rsplit("_", 2)
            parsed.append(
                {
                    "raw_case_name": raw_dir,
                    "case_label": rest,
                    "dataset": ds,
                    "root_cause_service": svc_parsed,
                    "fault_type": fault_parsed,
                    "instance": inst_parsed,
                }
            )
        # Deterministic sort by `{service}_{fault}_{instance}`
        parsed.sort(key=lambda x: x["case_label"])

        rng = random.Random(f"{SEED}:{ds}")
        by_fault: dict[str, list[dict[str, Any]]] = {}
        for item in parsed:
            by_fault.setdefault(item["fault_type"], []).append(item)
        fault_types = sorted(by_fault.keys())
        for ft in fault_types:
            rng.shuffle(by_fault[ft])
        fault_order = list(fault_types)
        rng.shuffle(fault_order)

        picked_ds: list[tuple[dict[str, Any], dict[str, Any], float]] = []
        tried_names: set[str] = set()
        svc_counts: dict[str, int] = {}

        while len(picked_ds) < 10:
            progressed = False
            for ft in fault_order:
                if len(picked_ds) >= 10:
                    break
                cands = [x for x in by_fault[ft] if x["raw_case_name"] not in tried_names]
                if not cands:
                    continue
                cands.sort(key=lambda x: svc_counts.get(x["root_cause_service"], 0))
                for cand in cands:
                    tried_names.add(cand["raw_case_name"])
                    cdir = ensure_case_files(cache_dir, cand["raw_case_name"])
                    t_inj = float((cdir / "inject_time.txt").read_text().strip())
                    raw_rows = read_raw_logs_window(cdir, t_inj, -300.0, 120.0)
                    trace_obj = build_stationary_multiplexed_trace(
                        raw_rows, t_inj, cand["root_cause_service"], tokenizer
                    )
                    if trace_obj is not None:
                        picked_ds.append((cand, trace_obj, t_inj))
                        rc_s = cand["root_cause_service"]
                        svc_counts[rc_s] = svc_counts.get(rc_s, 0) + 1
                        progressed = True
                        break
            if not progressed:
                raise RuntimeError(f"Could not find 10 valid traces for {ds} (got {len(picked_ds)})")

        picked_ds.sort(key=lambda x: x[0]["case_label"])
        for cand, trace_obj, t_inj in picked_ds:
            trace_idx = len(bundle_traces)
            meta = {
                "trace_idx": trace_idx,
                "dataset": ds,
                "raw_case_name": cand["raw_case_name"],
                "case_label": cand["case_label"],
                "root_cause_service": cand["root_cause_service"],
                "fault_type": cand["fault_type"],
                "instance": cand["instance"],
                "t_inject": t_inj,
                "seq_len": trace_obj["seq_len"],
                "n_lines": trace_obj["n_lines"],
                "n_pre_tokens": trace_obj["n_pre_tokens"],
                "n_onset_any_tokens": trace_obj["n_onset_any_tokens"],
                "n_onset_rc_tokens": trace_obj["n_onset_rc_tokens"],
                "n_windows": trace_obj["n_windows"],
                "n_y0": trace_obj["n_y0"],
                "n_y1": trace_obj["n_y1"],
                "n_y0_uuid": trace_obj["n_y0_uuid"],
                "n_any_y1": trace_obj["n_any_y1"],
                "rel_ts_min_s": trace_obj["rel_ts_min_s"],
                "rel_ts_max_s": trace_obj["rel_ts_max_s"],
            }
            frozen_cases_meta.append(meta)
            bundle_traces.append(
                {
                    "trace_idx": trace_idx,
                    "dataset": ds,
                    "raw_case_name": cand["raw_case_name"],
                    "case_label": cand["case_label"],
                    "root_cause_service": cand["root_cause_service"],
                    "fault_type": cand["fault_type"],
                    "input_ids": trace_obj["input_ids"],
                    "y_primary": trace_obj["y_primary"],
                    "y_any_onset": trace_obj["y_any_onset"],
                    "has_uuid_or_hex": trace_obj["has_uuid_or_hex"],
                }
            )
            print(
                f"[{trace_idx+1:02d}/30] {cand['raw_case_name']:38s} | "
                f"fault={cand['fault_type']:6s} | seq={trace_obj['seq_len']:5d} | "
                f"pre_tok={trace_obj['n_pre_tokens']:4d} | y0={trace_obj['n_y0']:4d} "
                f"(uuid={trace_obj['n_y0_uuid']:4d}) | y1={trace_obj['n_y1']:4d} | "
                f"span=[{trace_obj['rel_ts_min_s']}s, +{trace_obj['rel_ts_max_s']}s]"
            )

    bundle_path = out_dir / "frozen_30_bundle.pt"
    bundle_payload = {
        "schema": "exp_sae_01_frozen_30_v1",
        "seed": SEED,
        "tokenizer_name": "google/gemma-2-2b",
        "bos_token_id": int(tokenizer.bos_token_id),
        "burn_in_n": BURN_IN_N,
        "window_len": WINDOW_LEN,
        "max_seq_tokens": MAX_SEQ_TOKENS,
        "traces": bundle_traces,
    }
    torch.save(bundle_payload, bundle_path)
    bundle_bytes = bundle_path.stat().st_size
    bundle_sha256 = hashlib.sha256(bundle_path.read_bytes()).hexdigest()
    assert bundle_bytes < 20 * 1024 * 1024, f"Bundle size {bundle_bytes} exceeds 20 MB!"

    manifest_path = out_dir / "frozen_30_manifest.json"
    fault_dist = {}
    for m in frozen_cases_meta:
        fault_dist[m["fault_type"]] = fault_dist.get(m["fault_type"], 0) + 1

    manifest = {
        "experiment": "Exp SAE-01",
        "seed": SEED,
        "n_cases": len(frozen_cases_meta),
        "suites": {
            ds: sum(1 for m in frozen_cases_meta if m["dataset"] == ds) for ds in SUITES
        },
        "fault_type_counts": dict(sorted(fault_dist.items())),
        "tokenizer": "google/gemma-2-2b",
        "max_seq_tokens": MAX_SEQ_TOKENS,
        "min_pre_fault_tokens_gate": MIN_PRE_FAULT_TOKENS,
        "burn_in_n": BURN_IN_N,
        "window_len": WINDOW_LEN,
        "bundle_file": bundle_path.name,
        "bundle_size_bytes": bundle_bytes,
        "bundle_size_mb": round(bundle_bytes / (1024 * 1024), 4),
        "bundle_sha256": bundle_sha256,
        "cases": frozen_cases_meta,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nWrote {manifest_path} and {bundle_path} "
        f"({manifest['bundle_size_mb']:.3f} MB, sha256={bundle_sha256[:16]}...)"
    )


if __name__ == "__main__":
    main()
