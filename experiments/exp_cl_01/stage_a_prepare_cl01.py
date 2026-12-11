#!/usr/bin/env python3
"""Exp CL-01 Stage A ($0.00 Local CPU): Passage-Disjoint Split Builder & Prompt Bundle Preparation.

Executes strictly on local CPU with ZERO Verda provisioning:
1. Confirms `verda --agent vm list -o json` and `verda --agent volume list -o json` are `[]`.
2. Loads cached `ucinlp/drop` validation parquet and `google/gemma-2-9b-it` tokenizer (`local_files_only=True`).
3. Extracts exact `60` `Exp SAE-04` Cohort A `group_id`s -> `Eval_Boundary_60` (`N = 60`).
4. Groups all remaining qualifying unambiguous `DROP` items (`280 <= n_prompt <= 720`, unanimous
   gold answer `<= 4` words across `number` and `span`) by `sha256(passage)` so ZERO passages ever
   cross splits:
   - `Eval_Unbiased_140` (`N = 140`: `105` `number` + `35` `span`, `75.0%` / `25.0%`)
   - `Cal_40` (`N_cal = 40`: `30` `number` + `10` `span`, `75.0%` / `25.0%`)
5. Writes `exp_cl_01_dataset.pt` and `manifest.json` (`stage_a_audit.md` finalized after CPU unit tests).
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
sys.path.insert(0, str(EXP_DIR))

from cl01_kalman_and_eval import SEED  # noqa: E402
from cl01_verifiers import (  # noqa: E402
    build_ledger_initial_prompt,
    build_prose_cot_prompt,
    normalize_drop,
)

DROP_PARQUET_PATH = Path("/home/antigravity/.cache/exp_sae_04/data/validation-00000-of-00001.parquet")
SAE04_CSV_PATH = REPO_ROOT / "experiments" / "exp_sae_04" / "per_pair_metrics.csv"
SAE04_PROMPTS_PT = REPO_ROOT / "experiments" / "exp_sae_04" / "exp_sae_04_prompts.pt"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_passage(passage: str) -> str:
    return sha256_bytes(passage.strip().encode("utf-8"))


def unwrap_chat_ids(enc: Any) -> list[int]:
    if isinstance(enc, list):
        return [int(x) for x in enc]
    if isinstance(enc, dict) or hasattr(enc, "keys"):
        return [int(x) for x in enc["input_ids"]]
    if hasattr(enc, "input_ids"):
        return [int(x) for x in enc.input_ids]
    raise TypeError(f"Unsupported chat template output: {type(enc)}")


def verify_zero_verda_resources() -> dict[str, Any]:
    vms = json.loads(
        subprocess.check_output(
            ["verda", "--agent", "vm", "list", "-o", "json"], text=True, timeout=15
        )
    )
    vols = json.loads(
        subprocess.check_output(
            ["verda", "--agent", "volume", "list", "-o", "json"], text=True, timeout=15
        )
    )
    assert vms == [], f"Expected 0 active Verda VMs during Stage A, found: {vms}"
    assert vols == [], f"Expected 0 active Verda volumes during Stage A, found: {vols}"
    return {"active_vms": 0, "active_volumes": 0}


def build_item_record(
    tok: Any,
    query_id: str,
    section_id: str,
    answer_type: str,
    passage: str,
    question: str,
    gold_spans: list[str],
    gold_norm: str,
    split_name: str,
) -> dict[str, Any]:
    prose_msg = build_prose_cot_prompt(passage, question)
    ledger_msg = build_ledger_initial_prompt(passage, question)

    prose_ids = unwrap_chat_ids(
        tok.apply_chat_template(
            [{"role": "user", "content": prose_msg}],
            tokenize=True,
            add_generation_prompt=True,
        )
    )
    ledger_ids = unwrap_chat_ids(
        tok.apply_chat_template(
            [{"role": "user", "content": ledger_msg}],
            tokenize=True,
            add_generation_prompt=True,
        )
    )
    return {
        "prompt_id": query_id,
        "section_id": section_id,
        "split": split_name,
        "answer_type": answer_type,
        "passage": passage,
        "passage_sha256": sha256_passage(passage),
        "question": question,
        "gold_spans": [str(s) for s in gold_spans],
        "gold_norm": gold_norm,
        "prose_prompt_ids": prose_ids,
        "n_prompt_prose": len(prose_ids),
        "ledger_prompt_ids": ledger_ids,
        "n_prompt_ledger": len(ledger_ids),
    }


def sample_stratified_from_passage_pool(
    passages_map: dict[str, list[dict[str, Any]]],
    target_num: int,
    target_span: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample `target_num` number + `target_span` span items preferring 1 item per distinct passage."""
    p_hashes = sorted(passages_map.keys())
    rng.shuffle(p_hashes)

    chosen: list[dict[str, Any]] = []
    used_qids: set[str] = set()
    used_passages: set[str] = set()

    # Pass 1: Draw span items first (since span passages are rarer) at 1 item per passage
    span_selected = 0
    for ph in p_hashes:
        if span_selected >= target_span:
            break
        span_cands = sorted(
            [x for x in passages_map[ph] if x["answer_type"] == "span"],
            key=lambda d: d["query_id"],
        )
        if span_cands:
            pick = rng.choice(span_cands)
            chosen.append(pick)
            used_qids.add(pick["query_id"])
            used_passages.add(ph)
            span_selected += 1

    # Pass 2: Draw number items from unused passages first (1 item per passage)
    num_selected = 0
    for ph in p_hashes:
        if num_selected >= target_num:
            break
        if ph in used_passages:
            continue
        num_cands = sorted(
            [x for x in passages_map[ph] if x["answer_type"] == "number"],
            key=lambda d: d["query_id"],
        )
        if num_cands:
            pick = rng.choice(num_cands)
            chosen.append(pick)
            used_qids.add(pick["query_id"])
            used_passages.add(ph)
            num_selected += 1

    # Pass 3 (only if needed): top up remaining quota strictly within `passages_map`
    if span_selected < target_span:
        rem_spans = sorted(
            [
                x
                for ph in p_hashes
                for x in passages_map[ph]
                if x["answer_type"] == "span" and x["query_id"] not in used_qids
            ],
            key=lambda d: d["query_id"],
        )
        for pick in rng.sample(rem_spans, target_span - span_selected):
            chosen.append(pick)
            used_qids.add(pick["query_id"])
    if num_selected < target_num:
        rem_nums = sorted(
            [
                x
                for ph in p_hashes
                for x in passages_map[ph]
                if x["answer_type"] == "number" and x["query_id"] not in used_qids
            ],
            key=lambda d: d["query_id"],
        )
        for pick in rng.sample(rem_nums, target_num - num_selected):
            chosen.append(pick)
            used_qids.add(pick["query_id"])

    assert sum(1 for x in chosen if x["answer_type"] == "number") == target_num
    assert sum(1 for x in chosen if x["answer_type"] == "span") == target_span
    chosen.sort(key=lambda d: d["query_id"])
    return chosen


def main() -> None:
    verda_zero = verify_zero_verda_resources()
    print(f"[stage_a] Verda zero-resource check: {verda_zero}")

    assert DROP_PARQUET_PATH.is_file(), f"Missing cached DROP parquet: {DROP_PARQUET_PATH}"
    assert SAE04_CSV_PATH.is_file(), f"Missing SAE-04 CSV: {SAE04_CSV_PATH}"
    assert SAE04_PROMPTS_PT.is_file(), f"Missing SAE-04 prompts bundle: {SAE04_PROMPTS_PT}"

    tok = AutoTokenizer.from_pretrained("google/gemma-2-9b-it", local_files_only=True)

    # 1. Load exact 60 Exp SAE-04 Cohort A prompts -> Eval_Boundary_60
    with SAE04_CSV_PATH.open("r", encoding="utf-8") as f:
        sae04_rows = [r for r in csv.DictReader(f) if "Cohort_A" in r.get("cohort", "")]
    assert len(sae04_rows) == 60, f"Expected 60 Cohort A rows, got {len(sae04_rows)}"
    boundary_ids = [r["group_id"] for r in sae04_rows]

    sae04_pt = torch.load(SAE04_PROMPTS_PT, weights_only=False)
    sae04_pool = {d["prompt_id"]: d for d in sae04_pt["cohort_a_drop_candidates"]}

    eval_boundary_60: list[dict[str, Any]] = []
    boundary_passage_hashes: set[str] = set()
    for gid in boundary_ids:
        src = sae04_pool[gid]
        rec = build_item_record(
            tok=tok,
            query_id=src["prompt_id"],
            section_id=src["section_id"],
            answer_type=src["answer_type"],
            passage=src["passage"],
            question=src["question"],
            gold_spans=src["gold_spans"],
            gold_norm=src["gold_norm"],
            split_name="Eval_Boundary_60",
        )
        eval_boundary_60.append(rec)
        boundary_passage_hashes.add(rec["passage_sha256"])

    # 2. Scan DROP validation parquet for all passage-disjoint qualifying items (280 <= n_prompt <= 720)
    tbl = pq.read_table(DROP_PARQUET_PATH)
    raw_cands: list[dict[str, Any]] = []
    for i in range(tbl.num_rows):
        ans_obj = tbl["answers_spans"][i].as_py()
        spans = ans_obj.get("spans") or []
        types = ans_obj.get("types") or []
        if not spans or not types:
            continue
        ans_type = str(types[0])
        if ans_type not in ("number", "span"):
            continue
        norm_set = {normalize_drop(str(s)) for s in spans if normalize_drop(str(s))}
        if len(norm_set) != 1:
            continue
        gold_norm = next(iter(norm_set))
        if len(gold_norm.split()) > 4:
            continue
        passage = str(tbl["passage"][i].as_py()).strip()
        ph = sha256_passage(passage)
        if ph in boundary_passage_hashes:
            continue
        question = str(tbl["question"][i].as_py()).strip()
        qid = str(tbl["query_id"][i].as_py()).strip()
        sec_id = str(tbl["section_id"][i].as_py()).strip()
        raw_cands.append(
            {
                "query_id": qid,
                "section_id": sec_id,
                "answer_type": ans_type,
                "passage": passage,
                "passage_sha256": ph,
                "question": question,
                "gold_spans": [str(s) for s in spans],
                "gold_norm": gold_norm,
            }
        )

    # Batch-check exact chat-templated prose prompt token lengths (`280 <= n_prompt <= 720`)
    templated_texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": build_prose_cot_prompt(c["passage"], c["question"])}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for c in raw_cands
    ]
    batch_enc = tok(templated_texts, add_special_tokens=False)

    disjoint_by_passage: dict[str, list[dict[str, Any]]] = {}
    for cand, ids in zip(raw_cands, batch_enc["input_ids"]):
        if 280 <= len(ids) <= 720:
            disjoint_by_passage.setdefault(cand["passage_sha256"], []).append(cand)

    # 3. Partition passage hashes first so NO passage ever crosses Cal_40 vs Eval_Unbiased_140
    rng = random.Random(SEED)
    all_disjoint_hashes = sorted(disjoint_by_passage.keys())
    rng.shuffle(all_disjoint_hashes)
    assert len(all_disjoint_hashes) >= 240, f"Too few disjoint passages: {len(all_disjoint_hashes)}"

    cal_hash_pool = set(all_disjoint_hashes[:80])
    unbiased_hash_pool = set(all_disjoint_hashes[80:])
    assert (cal_hash_pool & unbiased_hash_pool) == set()
    assert (cal_hash_pool & boundary_passage_hashes) == set()
    assert (unbiased_hash_pool & boundary_passage_hashes) == set()

    cal_raw = sample_stratified_from_passage_pool(
        {ph: disjoint_by_passage[ph] for ph in sorted(cal_hash_pool)},
        target_num=30,
        target_span=10,
        rng=rng,
    )
    unbiased_raw = sample_stratified_from_passage_pool(
        {ph: disjoint_by_passage[ph] for ph in sorted(unbiased_hash_pool)},
        target_num=105,
        target_span=35,
        rng=rng,
    )

    cal_40 = [
        build_item_record(
            tok=tok,
            query_id=c["query_id"],
            section_id=c["section_id"],
            answer_type=c["answer_type"],
            passage=c["passage"],
            question=c["question"],
            gold_spans=c["gold_spans"],
            gold_norm=c["gold_norm"],
            split_name="Cal_40",
        )
        for c in cal_raw
    ]
    eval_unbiased_140 = [
        build_item_record(
            tok=tok,
            query_id=c["query_id"],
            section_id=c["section_id"],
            answer_type=c["answer_type"],
            passage=c["passage"],
            question=c["question"],
            gold_spans=c["gold_spans"],
            gold_norm=c["gold_norm"],
            split_name="Eval_Unbiased_140",
        )
        for c in unbiased_raw
    ]

    # Strict cross-split disjointness assertions (both passage SHA-256 and prompt_id)
    h_cal = {d["passage_sha256"] for d in cal_40}
    h_b60 = {d["passage_sha256"] for d in eval_boundary_60}
    h_u140 = {d["passage_sha256"] for d in eval_unbiased_140}
    assert (h_cal & h_b60) == set()
    assert (h_cal & h_u140) == set()
    assert (h_b60 & h_u140) == set()

    id_all = [d["prompt_id"] for d in (cal_40 + eval_boundary_60 + eval_unbiased_140)]
    assert len(id_all) == 240 and len(set(id_all)) == 240

    bundle_path = EXP_DIR / "exp_cl_01_dataset.pt"
    bundle = {
        "experiment": "Exp_CL_01",
        "seed": SEED,
        "model_id": "google/gemma-2-9b-it",
        "cal_40": cal_40,
        "eval_boundary_60": eval_boundary_60,
        "eval_unbiased_140": eval_unbiased_140,
    }
    torch.save(bundle, bundle_path)

    def _split_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
        np_p = [d["n_prompt_prose"] for d in items]
        np_l = [d["n_prompt_ledger"] for d in items]
        split_digest = sha256_bytes(
            "\n".join(f"{d['prompt_id']}:{d['passage_sha256']}" for d in items).encode("utf-8")
        )
        return {
            "n_items": len(items),
            "n_unique_passages": len({d["passage_sha256"] for d in items}),
            "number_items": sum(1 for d in items if d["answer_type"] == "number"),
            "span_items": sum(1 for d in items if d["answer_type"] == "span"),
            "prose_prompt_tokens_min_med_max": [int(min(np_p)), float(np.median(np_p)), int(max(np_p))],
            "ledger_prompt_tokens_min_med_max": [int(min(np_l)), float(np.median(np_l)), int(max(np_l))],
            "split_manifest_sha256": split_digest,
        }

    manifest = {
        "experiment": "Exp_CL_01",
        "title": "Typed-Ledger Symbolic Verification & Calibrated Kalman-Gain Gating vs. Matched-Budget Sampling on Unforced DROP Errors",
        "seed": SEED,
        "model_id": "google/gemma-2-9b-it",
        "source_parquet_path": str(DROP_PARQUET_PATH),
        "source_parquet_sha256": sha256_file(DROP_PARQUET_PATH),
        "dataset_bundle_path": str(bundle_path),
        "dataset_bundle_sha256": sha256_file(bundle_path),
        "dataset_bundle_bytes": bundle_path.stat().st_size,
        "passage_overlap_counts": {
            "Cal_40_vs_Eval_Boundary_60": len(h_cal & h_b60),
            "Cal_40_vs_Eval_Unbiased_140": len(h_cal & h_u140),
            "Eval_Boundary_60_vs_Eval_Unbiased_140": len(h_b60 & h_u140),
        },
        "splits": {
            "Cal_40": _split_summary(cal_40),
            "Eval_Boundary_60": _split_summary(eval_boundary_60),
            "Eval_Unbiased_140": _split_summary(eval_unbiased_140),
            "N_eval_200_combined": _split_summary(eval_boundary_60 + eval_unbiased_140),
        },
        "stage_a_verda_check": verda_zero,
        "stage_a_gates": {},
    }
    (EXP_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[stage_a] Built exp_cl_01_dataset.pt ({bundle_path.stat().st_size / 1024:.1f} KB) | "
        f"Cal_40={len(cal_40)} ({len(h_cal)} passages), "
        f"Eval_Boundary_60={len(eval_boundary_60)} ({len(h_b60)} passages), "
        f"Eval_Unbiased_140={len(eval_unbiased_140)} ({len(h_u140)} passages) | "
        "Cross-split passage overlap = 0"
    )


if __name__ == "__main__":
    main()
