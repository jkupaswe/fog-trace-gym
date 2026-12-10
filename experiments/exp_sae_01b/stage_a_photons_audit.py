#!/usr/bin/env python3
"""Exp SAE-01b — Stage A.1 & A.2: Un-Strided "Photons-in-the-Room" Lexical-Onset Audit.

Scans all 269 `has_logs == True` cases across `RE2-OB`, `RE2-SS`, and `RE2-TT` from
`phamquiluan/RCAEval` at $0.00 GPU spend (reusing `/home/antigravity/.cache/rcaeval_sae01/`).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any

from huggingface_hub import hf_hub_download, snapshot_download
import pyarrow.parquet as pq
from transformers import AutoTokenizer

SEED = 20261210
RCAEVAL_REPO = "phamquiluan/RCAEval"
SUITES = ("RE2-OB", "RE2-SS", "RE2-TT")
FAULT_ORDER = ("cpu", "mem", "disk", "delay", "loss", "socket")
MAX_NEW_DOWNLOAD_BYTES = int(1.5 * (1024**3))

RE_ISO_TS = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
    r"|\b\d{2}/[A-Za-z]{3}/\d{4}:\d{2}:\d{2}:\d{2}(?: [+-]\d{4})?\b"
    r"|\b\d{2}:\d{2}:\d{2}(?:[.,]\d+)?\b"
    r"|\b1[6-9]\d{8}(?:\.\d+|\d{3}|\d{6}|\d{9})?\b"
)
RE_IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}(?::\d+)?\b")
RE_UUID_HEX = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
    r"|\b(?:0x)?[0-9a-fA-F]{8,}\b"
)
RE_NUM = re.compile(r"\b\d+(?:\.\d+)?(?=(?:ns|us|ms|s|m|h|B|KB|MB|GB|%)\b|\b)")
RE_PLACEHOLDERS = re.compile(r"<(?:TS|IP|HEX|NUM)>")
RE_ALPHA_WORD = re.compile(r"\b[a-zA-Z_]{3,}\b")

ERROR_KEYWORDS = (
    "error",
    "exception",
    "traceback",
    "timeout",
    "timed",
    "fail",
    "failed",
    "failure",
    "refused",
    "warn",
    "warning",
    "panic",
    "fatal",
    "oom",
    "outofmemory",
    "enospc",
    "eof",
    "broken",
    "reset",
    "unavailable",
    "deadline",
    "abort",
    "aborted",
    "corrupt",
    "denied",
    "unreachable",
)
RE_ERR_FAST = re.compile(
    r"error|exception|traceback|timeout|timed out|fail|refused|warn|panic|fatal|oom|outofmemory|no space|enospc|eof|broken pipe|reset by peer|unavailable|deadline|abort|corrupt|denied|unreachable|50[0-4]",
    re.IGNORECASE,
)


def load_hf_token(repo_root: Path) -> str:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    env_file = repo_root / ".env.verda"
    for line in env_file.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("HF_TOKEN="):
            tok = s.split("=", 1)[1].strip()
            os.environ["HF_TOKEN"] = tok
            return tok
    raise RuntimeError("HF_TOKEN missing")


def to_service(name: str) -> str:
    """Official `RCAEval.benchmark.scoring.to_service`: folds `-db` sidecars into parent service."""
    return str(name).strip().lower().split("_")[0].replace("-db", "")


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


def skeleton(msg: str) -> str:
    """Normalize raw log message replacing timestamps, IPv4, UUID/hex>=8, and numbers."""
    s = str(msg)
    s = RE_ISO_TS.sub("<TS>", s)
    s = RE_IPV4.sub("<IP>", s)
    s = RE_UUID_HEX.sub("<HEX>", s)
    s = RE_NUM.sub("<NUM>", s)
    return " ".join(s.split())


def extract_alpha_words(skel: str) -> set[str]:
    """Extract lowercase alphabetic tokens `[a-zA-Z_]{3,}` after removing placeholder tags."""
    cleaned = RE_PLACEHOLDERS.sub(" ", skel)
    return {w.lower() for w in RE_ALPHA_WORD.findall(cleaned)}


def dir_size_bytes(path: Path) -> int:
    total = 0
    for p in path.rglob("*"):
        if p.is_file() and not p.is_symlink():
            total += p.stat().st_size
    return total


def _worker_lexical_scan(task: dict[str, Any]) -> dict[str, Any]:
    """Per-case parallel worker performing exact un-strided lexical audit (model-free)."""
    case_dir = Path(task["case_dir"])
    raw_case_name = task["raw_case_name"]
    dataset = task["dataset"]
    root_cause_service = task["root_cause_service"]
    fault_type = task["fault_type"]
    jittered_n_split = int(task["jittered_n_split"])

    t_inj = float((case_dir / "inject_time.txt").read_text(encoding="utf-8").strip())
    tbl = pq.read_table(case_dir / "logs.parquet")
    cols = tbl.to_pydict()
    ts_col = "timestamp" if "timestamp" in cols else "time"
    svc_col = "container_name" if "container_name" in cols else "service"
    msg_col = "message" if "message" in cols else "log"

    rc_norm = to_service(root_cause_service)

    rc_all_rows: list[tuple[float, int, str, str]] = []
    bystander_pre_300: dict[str, list[str]] = {}
    bystander_onset_err: dict[str, list[tuple[float, str, str]]] = {}

    for idx, (t_raw, s_raw, m_raw) in enumerate(zip(cols[ts_col], cols[svc_col], cols[msg_col])):
        if t_raw is None or m_raw is None:
            continue
        tf = to_unix_seconds(t_raw)
        if tf > t_inj + 120.0:
            continue
        cname = str(s_raw or "")
        if to_service(cname) == rc_norm:
            msg_s = str(m_raw).replace("\r", " ").replace("\n", " ")
            rc_all_rows.append((tf, idx, cname, msg_s))
        else:
            if t_inj - 300.0 <= tf < t_inj:
                bystander_pre_300.setdefault(cname, []).append(str(m_raw))
            elif t_inj <= tf <= t_inj + 60.0:
                ms = str(m_raw)
                if RE_ERR_FAST.search(ms) is not None:
                    bystander_onset_err.setdefault(cname, []).append(
                        (tf, cname, ms.replace("\r", " ").replace("\n", " "))
                    )

    rc_all_rows.sort(key=lambda x: (x[0], x[1]))

    s_pre: set[str] = set()
    w_pre: set[str] = set()
    n_rc_pre_300_lines = 0
    n_rc_pre_all_lines = 0
    n_rc_onset_60_lines = 0

    for tf, _idx, _cname, msg_s in rc_all_rows:
        if tf < t_inj:
            n_rc_pre_all_lines += 1
            if tf >= t_inj - 300.0:
                n_rc_pre_300_lines += 1
                sk = skeleton(msg_s)
                if sk not in s_pre:
                    s_pre.add(sk)
                    w_pre.update(extract_alpha_words(sk))
        elif tf <= t_inj + 60.0:
            n_rc_onset_60_lines += 1

    rc_novel_lines: list[dict[str, Any]] = []
    onset_flags: list[bool] = []
    for tf, _orig_i, cname, msg_s in rc_all_rows:
        if t_inj <= tf <= t_inj + 60.0:
            sk = skeleton(msg_s)
            if sk in s_pre:
                onset_flags.append(False)
            else:
                new_words = sorted(extract_alpha_words(sk) - w_pre)
                is_nov = len(new_words) > 0
                onset_flags.append(is_nov)
                if is_nov:
                    rc_novel_lines.append(
                        {
                            "rel_ts_s": round(tf - t_inj, 2),
                            "container": cname,
                            "new_words": new_words[:15],
                            "skeleton": sk[:240],
                            "raw_message": msg_s[:240],
                        }
                    )

    has_rc_lexical_novel = len(rc_novel_lines) > 0

    # Bystander novel error skeleton audit
    bystander_novel_error_containers: list[str] = []
    bystander_sample_novel: list[dict[str, Any]] = []
    for b_cname, err_onset_list in sorted(bystander_onset_err.items()):
        pre_msgs = bystander_pre_300.get(b_cname, [])
        bs_pre: set[str] = set()
        bw_pre: set[str] = set()
        for pm in pre_msgs:
            sk_p = skeleton(pm.replace("\r", " ").replace("\n", " "))
            if sk_p not in bs_pre:
                bs_pre.add(sk_p)
                bw_pre.update(extract_alpha_words(sk_p))
        for tf_b, _cn, msg_b in err_onset_list:
            sk_b = skeleton(msg_b)
            if sk_b not in bs_pre:
                nw_b = sorted(extract_alpha_words(sk_b) - bw_pre)
                if len(nw_b) > 0:
                    bystander_novel_error_containers.append(b_cname)
                    if len(bystander_sample_novel) < 3:
                        bystander_sample_novel.append(
                            {
                                "rel_ts_s": round(tf_b - t_inj, 2),
                                "container": b_cname,
                                "new_words": nw_b[:12],
                                "raw_message": msg_b[:220],
                            }
                        )
                    break

    # Keep the last 350 pre-fault RC lines (enough for >5,000 tokens >> 1,400 / 1,704)
    # and first 150 post-inject RC lines (enough for >2,000 tokens >> 450 / 544) for fast exact tokenization
    pre_rows = [r for r in rc_all_rows if r[0] < t_inj]
    post_rows = [r for r in rc_all_rows if r[0] >= t_inj]
    pre_tail = pre_rows[-350:]
    post_head = post_rows[:150]
    onset_flags_head = onset_flags[: len(post_head)]

    # Also store last 3 pre-fault RC lines and first 3 post-inject RC lines for decoded examples
    sample_pre_rc = [f"{r[2]} {r[3]}"[:220] for r in pre_rows[-3:]]
    sample_post_rc = [
        f"{r[2]} {r[3]}"[:220] for r in [x for x in rc_all_rows if t_inj <= x[0] <= t_inj + 60.0][:3]
    ]

    return {
        "raw_case_name": raw_case_name,
        "dataset": dataset,
        "root_cause_service": root_cause_service,
        "fault_type": fault_type,
        "t_inject": t_inj,
        "n_rc_pre_all_lines": n_rc_pre_all_lines,
        "n_rc_pre_300_lines": n_rc_pre_300_lines,
        "n_rc_onset_60_lines": n_rc_onset_60_lines,
        "n_unique_pre_skeletons": len(s_pre),
        "n_unique_pre_words": len(w_pre),
        "has_rc_lexical_novel": has_rc_lexical_novel,
        "n_rc_lexical_novel_lines": len(rc_novel_lines),
        "jittered_n_split": jittered_n_split,
        "rc_novel_samples": rc_novel_lines[:3],
        "sample_pre_rc": sample_pre_rc,
        "sample_post_rc": sample_post_rc,
        "bystander_novel_error_containers": bystander_novel_error_containers,
        "bystander_novel_error_samples": bystander_sample_novel,
        "_pre_tail": [(r[0], f"{r[2]} {r[3]}\n") for r in pre_tail],
        "_post_head": [(r[0], f"{r[2]} {r[3]}\n") for r in post_head],
        "_onset_flags_head": onset_flags_head,
    }


def main() -> None:
    t0 = time.time()
    repo_root = Path("/home/antigravity/jkupaswe/fog-trace-gym")
    out_dir = repo_root / "experiments" / "exp_sae_01b"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("/home/antigravity/.cache/rcaeval_sae01")

    load_hf_token(repo_root)
    tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")

    idx_path = hf_hub_download(
        repo_id=RCAEVAL_REPO, repo_type="dataset", filename="cases.parquet"
    )
    all_rows = pq.read_table(idx_path).to_pylist()

    candidates: list[dict[str, Any]] = []
    for r in all_rows:
        ds = str(r.get("dataset", "")).strip()
        if ds in SUITES and bool(r.get("has_logs")):
            raw_dir = str(r["case"]).strip()
            _, rest = raw_dir.split("_", 1)
            svc_parsed, fault_parsed, inst_parsed = rest.rsplit("_", 2)
            cdir = cache_dir / raw_dir
            if (cdir / "logs.parquet").is_file() and (cdir / "inject_time.txt").is_file():
                rng_split = random.Random(f"{SEED}:n_split:{raw_dir}")
                candidates.append(
                    {
                        "case_dir": str(cdir),
                        "raw_case_name": raw_dir,
                        "case_label": rest,
                        "dataset": ds,
                        "root_cause_service": svc_parsed,
                        "fault_type": fault_parsed,
                        "instance": inst_parsed,
                        "jittered_n_split": rng_split.randint(480, 680),
                    }
                )
    candidates.sort(key=lambda x: (x["dataset"], x["case_label"]))
    n_workers = min(16, max(2, os.cpu_count() or 4))
    print(f"[stage_a] Auditing {len(candidates)} cached RE2 cases across {n_workers} CPU workers...", flush=True)

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        partial_records = list(pool.map(_worker_lexical_scan, candidates, chunksize=8))

    print(f"[stage_a] Parallel lexical scan finished in {time.time() - t0:.1f}s. Tokenizing tails/heads...", flush=True)

    audit_records: list[dict[str, Any]] = []
    for rec in partial_records:
        t_inj = rec["t_inject"]
        jittered_n_split = rec["jittered_n_split"]
        pre_tail = rec.pop("_pre_tail")
        post_head = rec.pop("_post_head")
        onset_flags_head = rec.pop("_onset_flags_head")

        pre_tail_toks = 0
        pre_300_tail_toks = 0
        if pre_tail:
            plens = [
                len(ids)
                for ids in tokenizer([x[1] for x in pre_tail], add_special_tokens=False)["input_ids"]
            ]
            pre_tail_toks = int(sum(plens))
            pre_300_tail_toks = int(
                sum(ln for (tf, _), ln in zip(pre_tail, plens) if tf >= t_inj - 300.0)
            )

        post_120_head_toks = 0
        post_60_head_toks = 0
        first_novel_post_tok_offset: int | None = None
        novel_in_first_450 = False

        if post_head:
            qlens = [
                len(ids)
                for ids in tokenizer([x[1] for x in post_head], add_special_tokens=False)["input_ids"]
            ]
            post_120_head_toks = int(sum(qlens))
            post_60_head_toks = int(
                sum(ln for (tf, _), ln in zip(post_head, qlens) if tf <= t_inj + 60.0)
            )
            cum_post = 0
            for is_nov, ln_tok in zip(onset_flags_head, qlens[: len(onset_flags_head)]):
                if is_nov:
                    if first_novel_post_tok_offset is None:
                        first_novel_post_tok_offset = cum_post
                    if cum_post < 450:
                        novel_in_first_450 = True
                cum_post += ln_tok

        qualifies_stage_b = False
        max_feasible_L = 0
        if novel_in_first_450 and first_novel_post_tok_offset is not None:
            max_L_from_pre = pre_tail_toks - jittered_n_split
            max_L_from_post = jittered_n_split + post_120_head_toks
            cand_L = min(1024, max_L_from_pre, max_L_from_post)
            needed_post = first_novel_post_tok_offset + 6
            if cand_L >= 768 and (cand_L - jittered_n_split) >= needed_post:
                qualifies_stage_b = True
                max_feasible_L = int(cand_L)

        rec.update(
            {
                "rc_pre_tail350_tokens": pre_tail_toks,
                "rc_pre_300_tail_tokens": pre_300_tail_toks,
                "rc_post_60_head_tokens": post_60_head_toks,
                "rc_post_120_head_tokens": post_120_head_toks,
                "has_ge_1400_pre_tokens": pre_tail_toks >= 1400,
                "first_novel_post_tok_offset": first_novel_post_tok_offset,
                "novel_in_first_450_post_tokens": novel_in_first_450,
                "max_feasible_L": max_feasible_L,
                "qualifies_stage_b": qualifies_stage_b,
            }
        )
        audit_records.append(rec)

    n_scanned = len(audit_records)
    n_novel = sum(1 for r in audit_records if r["has_rc_lexical_novel"])
    n_ge1400 = sum(1 for r in audit_records if r["has_ge_1400_pre_tokens"])
    n_novel_and_1400 = sum(
        1 for r in audit_records if r["has_rc_lexical_novel"] and r["has_ge_1400_pre_tokens"]
    )
    n_qualifying = sum(1 for r in audit_records if r["qualifies_stage_b"])
    n_silent_rc_with_bystander_err = sum(
        1
        for r in audit_records
        if (not r["has_rc_lexical_novel"]) and len(r["bystander_novel_error_containers"]) > 0
    )

    print("\n================ STAGE A RAW-LOG CENSUS SUMMARY ================")
    print(f"Total RE2 has_logs cases scanned:                {n_scanned}")
    print(f"Cases with >=1 lexical-novel onset line on RC:   {n_novel} / {n_scanned}")
    print(f"Cases with >=1,400 pre-fault RC tokens:          {n_ge1400} / {n_scanned}")
    print(f"Cases with BOTH novel RC onset & >=1,400 pre:    {n_novel_and_1400} / {n_scanned}")
    print(f"Cases QUALIFYING for Stage B (exact A.2 gate):   {n_qualifying} / {n_scanned}")
    print(
        f"Silent-RC cases where bystander had novel err:   {n_silent_rc_with_bystander_err} / {n_scanned - n_novel}"
    )

    print("\n--- Breakdown by System ---")
    for ds in SUITES:
        sub = [r for r in audit_records if r["dataset"] == ds]
        print(
            f"  {ds:8s} | scanned={len(sub):3d} | rc_zero_logs={sum(1 for r in sub if r['n_rc_pre_all_lines']==0 and r['n_rc_onset_60_lines']==0):2d} | "
            f"rc_novel={sum(1 for r in sub if r['has_rc_lexical_novel']):2d} | "
            f"ge1400_pre={sum(1 for r in sub if r['has_ge_1400_pre_tokens']):2d} | "
            f"novel+1400={sum(1 for r in sub if r['has_rc_lexical_novel'] and r['has_ge_1400_pre_tokens']):2d} | "
            f"QUALIFY={sum(1 for r in sub if r['qualifies_stage_b']):2d} | "
            f"silent_rc_bystander_err={sum(1 for r in sub if (not r['has_rc_lexical_novel']) and len(r['bystander_novel_error_containers'])>0):2d}"
        )

    print("\n--- Breakdown by Fault Type ---")
    for ft in FAULT_ORDER:
        sub = [r for r in audit_records if r["fault_type"] == ft]
        print(
            f"  {ft:8s} | scanned={len(sub):3d} | rc_novel={sum(1 for r in sub if r['has_rc_lexical_novel']):2d} | "
            f"ge1400_pre={sum(1 for r in sub if r['has_ge_1400_pre_tokens']):2d} | "
            f"novel+1400={sum(1 for r in sub if r['has_rc_lexical_novel'] and r['has_ge_1400_pre_tokens']):2d} | "
            f"QUALIFY={sum(1 for r in sub if r['qualifies_stage_b']):2d} | "
            f"silent_rc_bystander_err={sum(1 for r in sub if (not r['has_rc_lexical_novel']) and len(r['bystander_novel_error_containers'])>0):2d}"
        )

    print("\n--- All Novel / Qualifying Cases ---")
    for r in audit_records:
        if r["qualifies_stage_b"] or r["has_rc_lexical_novel"]:
            sample_nw = r["rc_novel_samples"][0]["new_words"] if r["rc_novel_samples"] else []
            sample_msg = r["rc_novel_samples"][0]["raw_message"][:130] if r["rc_novel_samples"] else ""
            print(
                f"  [{'QUAL' if r['qualifies_stage_b'] else 'NOV_ONLY':8s}] {r['raw_case_name']:38s} | "
                f"pre_tok={r['rc_pre_tail350_tokens']:5d} | post60_tok={r['rc_post_60_head_tokens']:5d} | "
                f"nov_lines={r['n_rc_lexical_novel_lines']:3d} | 1st_off={str(r['first_novel_post_tok_offset']):5s} | "
                f"new_words={sample_nw[:6]} | msg={sample_msg}"
            )

    raw_audit_json = out_dir / "stage_a_census_raw.json"
    raw_audit_json.write_text(
        json.dumps(
            {
                "seed": SEED,
                "elapsed_sec": round(time.time() - t0, 2),
                "cache_total_mb": round(dir_size_bytes(cache_dir) / (1024**2), 2),
                "n_scanned": n_scanned,
                "n_rc_lexical_novel": n_novel,
                "n_ge1400_pre": n_ge1400,
                "n_novel_and_ge1400_pre": n_novel_and_1400,
                "n_qualifying_stage_b": n_qualifying,
                "n_silent_rc_with_bystander_err": n_silent_rc_with_bystander_err,
                "records": audit_records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {raw_audit_json} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
