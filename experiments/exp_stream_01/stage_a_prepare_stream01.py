#!/usr/bin/env python3
"""Exp STREAM-01 Stage A ($0.00 Local CPU): HTTP 206 Preflight & Frozen 160-Stream Bundle Builder.

Executes strictly on local CPU with ZERO Verda provisioning:
1. Confirms `verda --agent vm list -o json` and `verda --agent volume list -o json` are `[]`.
2. Verifies HTTP 206 range access to `Qwen/Qwen2.5-VL-7B-Instruct` (`config.json`,
   `preprocessor_config.json`, `model.safetensors.index.json`).
3. Fetches two lightweight public GUI evaluation slices into `/home/antigravity/.cache/exp_stream_01/`
   keeping local disk strictly `< 1.5 GB`:
   - Cohort G (`OS-Copilot/ScreenSpot-v2`, `N_G = 80`: `40` `icon` + `40` `text` across `desktop` & `web`,
     fetching ONLY the `80` sampled PNGs via HTTP Range ZIP central directory extraction).
   - Cohort M (`osunlp/Multimodal-Mind2Web` `test_task` shard 0, `N_M = 80` sequential transitions
     across `>= 25` multi-step tasks with valid `screenshot`, `cleaned_html`, `operation`, and `pos_candidates` `bbox`).
4. Standardizes all frames to `1008 x 560` (`36 x 20 = 720` merged `28x28` visual KV slots), stores lossless
   PNG bytes + `$0` OS/DOM metadata in `exp_stream_01_bundle.pt`, and writes SHA-256 hashes to `manifest.json`.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import time
from typing import Any
import urllib.request
import zlib

from huggingface_hub import hf_hub_download
import numpy as np
from PIL import Image
import pyarrow.parquet as pq
import torch

EXP_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXP_DIR.parent.parent
CACHE_DIR = Path("/home/antigravity/.cache/exp_stream_01")
sys.path.insert(0, str(EXP_DIR))

from stream01_compiler import (  # noqa: E402
    CANVAS_H,
    CANVAS_W,
    GRID_H,
    GRID_W,
    N_VIS,
    SEED,
    SLOT_PX,
    compute_dom_interactive_hash,
    crop_mind2web_viewport,
    prepare_screenspot_localized_pair,
)
from stream01_kv_register import detect_dirty_slots  # noqa: E402


def load_hf_token() -> str:
    env_p = REPO_ROOT / ".env.verda"
    for ln in env_p.read_text(encoding="utf-8").splitlines():
        s = ln.strip()
        if s.startswith("HF_TOKEN="):
            return s.split("=", 1)[1].strip()
    raise RuntimeError("HF_TOKEN missing from .env.verda")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def encode_rgb_to_png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=4)
    return buf.getvalue()


def verify_zero_verda_resources() -> dict[str, int]:
    vms = json.loads(
        subprocess.check_output(["verda", "--agent", "vm", "list", "-o", "json"], text=True, timeout=15)
    )
    vols = json.loads(
        subprocess.check_output(["verda", "--agent", "volume", "list", "-o", "json"], text=True, timeout=15)
    )
    assert vms == [], f"Expected 0 active Verda VMs during Stage A, found: {vms}"
    assert vols == [], f"Expected 0 active Verda volumes during Stage A, found: {vols}"
    return {"active_vms": 0, "active_volumes": 0}


def verify_qwen25_vl_http_206(hf_tok: str) -> dict[str, Any]:
    statuses: dict[str, int] = {}
    for fname in ("config.json", "preprocessor_config.json", "model.safetensors.index.json"):
        url = f"https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/resolve/main/{fname}"
        req = urllib.request.Request(
            url, headers={"Authorization": f"Bearer {hf_tok}", "Range": "bytes=0-127"}
        )
        with urllib.request.urlopen(req, timeout=20) as resp:
            _ = resp.read()
            statuses[fname] = int(resp.status)
            assert resp.status == 206, f"Expected HTTP 206 on {fname}, got {resp.status}"
    return statuses


class RemoteZipRangeExtractor:
    """Selective HTTP Range ZIP reader so we download ONLY the 80 sampled PNGs (~50 MB vs 1.27 GB)."""

    def __init__(self, zip_url: str, hf_tok: str) -> None:
        req = urllib.request.Request(
            zip_url, headers={"Authorization": f"Bearer {hf_tok}", "Range": "bytes=0-15"}
        )
        with urllib.request.urlopen(req, timeout=20) as r:
            self.cdn_url = r.url
            cr = r.headers.get("Content-Range", "")
            self.total_size = int(cr.split("/")[-1])

        tail_len = min(262144, self.total_size)
        tail_buf = self._fetch_range(self.total_size - tail_len, self.total_size - 1)
        eocd_pos = tail_buf.rfind(b"PK\x05\x06")
        assert eocd_pos >= 0, "ZIP EOCD signature not found"
        _, _, _, _, _, cd_size, cd_offset, _ = struct.unpack(
            "<4sHHHHIIH", tail_buf[eocd_pos : eocd_pos + 22]
        )
        cd_buf = self._fetch_range(cd_offset, cd_offset + cd_size - 1)

        self.entries: dict[str, tuple[int, int, int, int]] = {}
        pos = 0
        while pos < len(cd_buf):
            if cd_buf[pos : pos + 4] != b"PK\x01\x02":
                break
            comp_method = struct.unpack("<H", cd_buf[pos + 10 : pos + 12])[0]
            comp_size, uncomp_size = struct.unpack("<II", cd_buf[pos + 20 : pos + 28])
            fn_len, ex_len, cm_len = struct.unpack("<HHH", cd_buf[pos + 28 : pos + 34])
            lh_offset = struct.unpack("<I", cd_buf[pos + 42 : pos + 46])[0]
            fname = cd_buf[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
            base = Path(fname).name
            if base:
                self.entries[base] = (lh_offset, comp_size, uncomp_size, comp_method)
            pos += 46 + fn_len + ex_len + cm_len

    def _fetch_range(self, start: int, end: int) -> bytes:
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    self.cdn_url, headers={"Range": f"bytes={start}-{end}"}
                )
                with urllib.request.urlopen(req, timeout=30) as r:
                    return r.read()
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError("Unreachable")

    def extract_file_bytes(self, basename: str) -> bytes:
        assert basename in self.entries, f"`{basename}` not found in remote ZIP central directory"
        lh_offset, comp_size, _, comp_method = self.entries[basename]
        # Fetch 30-byte local file header + generous 256-byte extra allowance + compressed payload in ONE HTTP range call
        chunk = self._fetch_range(lh_offset, lh_offset + 30 + 256 + comp_size)
        assert chunk[:4] == b"PK\x03\x04", "Invalid ZIP local header magic"
        fn_len, ex_len = struct.unpack("<HH", chunk[26:30])
        data_start = 30 + fn_len + ex_len
        if data_start + comp_size > len(chunk):
            raw_comp = self._fetch_range(
                lh_offset + data_start, lh_offset + data_start + comp_size - 1
            )
        else:
            raw_comp = chunk[data_start : data_start + comp_size]

        if comp_method == 0:
            return raw_comp
        if comp_method == 8:
            return zlib.decompress(raw_comp, -zlib.MAX_WBITS)
        raise ValueError(f"Unsupported ZIP compression method {comp_method}")


def build_cohort_g_screenspot(hf_tok: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ss_dir = CACHE_DIR / "screenspot_v2"
    img_cache = ss_dir / "imgs"
    img_cache.mkdir(parents=True, exist_ok=True)

    desk_p = Path(
        hf_hub_download(
            "OS-Copilot/ScreenSpot-v2",
            "screenspot_desktop_v2.json",
            repo_type="dataset",
            token=hf_tok,
            local_dir=str(ss_dir),
        )
    )
    web_p = Path(
        hf_hub_download(
            "OS-Copilot/ScreenSpot-v2",
            "screenspot_web_v2.json",
            repo_type="dataset",
            token=hf_tok,
            local_dir=str(ss_dir),
        )
    )
    desk_rows = json.loads(desk_p.read_text(encoding="utf-8"))
    web_rows = json.loads(web_p.read_text(encoding="utf-8"))

    for r in desk_rows:
        r["_domain_split"] = "desktop"
    for r in web_rows:
        r["_domain_split"] = "web"

    rng = random.Random(SEED)
    buckets = {
        ("desktop", "icon"): sorted(
            [r for r in desk_rows if r.get("data_type") == "icon"],
            key=lambda x: (x["img_filename"], x["instruction"]),
        ),
        ("desktop", "text"): sorted(
            [r for r in desk_rows if r.get("data_type") == "text"],
            key=lambda x: (x["img_filename"], x["instruction"]),
        ),
        ("web", "icon"): sorted(
            [r for r in web_rows if r.get("data_type") == "icon"],
            key=lambda x: (x["img_filename"], x["instruction"]),
        ),
        ("web", "text"): sorted(
            [r for r in web_rows if r.get("data_type") == "text"],
            key=lambda x: (x["img_filename"], x["instruction"]),
        ),
    }

    sampled_raw: list[dict[str, Any]] = []
    for key in (("desktop", "icon"), ("desktop", "text"), ("web", "icon"), ("web", "text")):
        pool = list(buckets[key])
        assert len(pool) >= 20, f"Insufficient ScreenSpot-v2 pool for {key}: {len(pool)}"
        sampled_raw.extend(rng.sample(pool, 20))

    zip_url = "https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2/resolve/main/screenspotv2_image.zip"
    rz = RemoteZipRangeExtractor(zip_url=zip_url, hf_tok=hf_tok)

    cohort_g: list[dict[str, Any]] = []
    for idx, row in enumerate(sampled_raw):
        fname = Path(row["img_filename"]).name
        cached_img_p = img_cache / fname
        if not cached_img_p.is_file():
            png_bytes = rz.extract_file_bytes(fname)
            cached_img_p.write_bytes(png_bytes)
        raw_im = Image.open(cached_img_p)

        item_id = f"G_{idx:03d}_{row['_domain_split']}_{row['data_type']}"
        prep = prepare_screenspot_localized_pair(
            raw_img=raw_im,
            orig_bbox_xywh=row["bbox"],
            item_id=item_id,
            data_source=str(row.get("data_source", row["_domain_split"])),
            seed_idx=idx,
        )
        d_f5 = detect_dirty_slots(prep["screen_prev_rgb"], prep["screen_curr_rgb"], halo=1)

        cohort_g.append(
            {
                "item_id": item_id,
                "cohort": "G",
                "benchmark": "OS-Copilot/ScreenSpot-v2",
                "domain_split": row["_domain_split"],
                "data_type": row["data_type"],
                "data_source": str(row.get("data_source", "")),
                "img_filename": fname,
                "instruction": str(row["instruction"]).strip(),
                "compact_history_tape": f"Step 0: CLICK({prep['cursor_cmd_xy'][0]}, {prep['cursor_cmd_xy'][1]})",
                "gold_bbox_xyxy": prep["scaled_target_bbox"],
                "gold_op": "CLICK",
                "gold_value": "",
                "cursor_start_xy": prep["cursor_start_xy"],
                "cursor_cmd_xy": prep["cursor_cmd_xy"],
                "dom_hash_prev": prep["dom_hash_prev"],
                "dom_hash_curr": prep["dom_hash_curr"],
                "f5_halo_dirty_slots": d_f5["n_halo_dirty"],
                "f5_halo_dirty_frac": d_f5["halo_dirty_frac"],
                "is_localized_update": bool(d_f5["halo_dirty_frac"] <= 0.45),
                "screen_prev_png": encode_rgb_to_png_bytes(prep["screen_prev_rgb"]),
                "screen_curr_png": encode_rgb_to_png_bytes(prep["screen_curr_rgb"]),
                "stream_seed": 1000 + idx,
            }
        )

    meta = {
        "n_items": len(cohort_g),
        "n_icon": sum(1 for x in cohort_g if x["data_type"] == "icon"),
        "n_text": sum(1 for x in cohort_g if x["data_type"] == "text"),
        "n_desktop": sum(1 for x in cohort_g if x["domain_split"] == "desktop"),
        "n_web": sum(1 for x in cohort_g if x["domain_split"] == "web"),
        "screenspot_desktop_json_sha256": sha256_file(desk_p),
        "screenspot_web_json_sha256": sha256_file(web_p),
        "f5_halo_dirty_frac_min_med_max": [
            round(float(min(x["f5_halo_dirty_frac"] for x in cohort_g)), 4),
            round(float(np.median([x["f5_halo_dirty_frac"] for x in cohort_g])), 4),
            round(float(max(x["f5_halo_dirty_frac"] for x in cohort_g)), 4),
        ],
        "localized_update_count": sum(1 for x in cohort_g if x["is_localized_update"]),
    }
    return cohort_g, meta


def _parse_m2w_bbox(pos_candidates: list[Any], img_w: int, img_h: int) -> list[float] | None:
    if not pos_candidates:
        return None
    for cand in pos_candidates:
        c_obj = json.loads(cand) if isinstance(cand, str) else cand
        attrs = (
            json.loads(c_obj["attributes"])
            if isinstance(c_obj.get("attributes"), str)
            else c_obj.get("attributes", {})
        )
        rect = str(attrs.get("bounding_box_rect", "")).strip()
        if not rect:
            continue
        parts = [float(v) for v in rect.split(",")]
        if len(parts) != 4:
            continue
        bx, by, bw, bh = parts
        if bw > 3.0 and bh > 3.0 and 0.0 <= bx < (img_w - 2) and 0.0 <= by < (img_h - 2):
            return [bx, by, bw, bh]
    return None


def _parse_m2w_op(op_raw: Any) -> tuple[str, str]:
    obj = json.loads(op_raw) if isinstance(op_raw, str) else dict(op_raw or {})
    op = str(obj.get("op", "CLICK")).strip().upper()
    if op not in ("CLICK", "TYPE", "SELECT"):
        op = "CLICK"
    val = str(obj.get("value", "")).strip()
    return op, val


def _format_compact_action_step(step_num: int, op: str, cx: int, cy: int, val: str) -> str:
    if op in ("TYPE", "SELECT") and val:
        short_v = val.replace('"', "'")[:18]
        return f'S{step_num}:{op}({cx},{cy},"{short_v}")'
    return f"S{step_num}:CLICK({cx},{cy})"


def build_cohort_m_mind2web(hf_tok: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    m2w_dir = CACHE_DIR / "mind2web_raw"
    m2w_dir.mkdir(parents=True, exist_ok=True)
    shard_p = Path(
        hf_hub_download(
            "osunlp/Multimodal-Mind2Web",
            "data/test_task-00000-of-00005-431389419142b606.parquet",
            repo_type="dataset",
            token=hf_tok,
            local_dir=str(m2w_dir),
        )
    )

    pf = pq.ParquetFile(shard_p)
    tbl = pf.read(
        columns=[
            "annotation_id",
            "action_uid",
            "target_action_index",
            "confirmed_task",
            "website",
            "domain",
            "operation",
            "pos_candidates",
            "cleaned_html",
            "screenshot",
        ]
    )

    raw_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for i in range(tbl.num_rows):
        scr = tbl["screenshot"][i].as_py()
        img_bytes = scr.get("bytes") if isinstance(scr, dict) else None
        if not img_bytes:
            continue
        im = Image.open(io.BytesIO(img_bytes))
        bbox = _parse_m2w_bbox(tbl["pos_candidates"][i].as_py(), im.width, im.height)
        if bbox is None:
            continue
        op, val = _parse_m2w_op(tbl["operation"][i].as_py())
        html_s = str(tbl["cleaned_html"][i].as_py() or "")
        if not html_s:
            continue

        vp_rgb, scaled_bbox, y_scroll = crop_mind2web_viewport(im, bbox)
        assert scaled_bbox is not None
        raw_by_task[str(tbl["annotation_id"][i].as_py())].append(
            {
                "step_idx": int(tbl["target_action_index"][i].as_py()),
                "action_uid": str(tbl["action_uid"][i].as_py()),
                "annotation_id": str(tbl["annotation_id"][i].as_py()),
                "confirmed_task": str(tbl["confirmed_task"][i].as_py()).strip(),
                "website": str(tbl["website"][i].as_py()),
                "domain": str(tbl["domain"][i].as_py()),
                "op": op,
                "val": val,
                "vp_rgb": vp_rgb,
                "scaled_bbox": scaled_bbox,
                "y_scroll": y_scroll,
                "dom_hash": compute_dom_interactive_hash(html_s),
            }
        )

    qualifying_tasks: dict[str, list[dict[str, Any]]] = {}
    for aid, steps in sorted(raw_by_task.items()):
        ordered = sorted(steps, key=lambda x: x["step_idx"])
        # Deduplicate any repeated step_idx
        dedup: list[dict[str, Any]] = []
        seen_s: set[int] = set()
        for s in ordered:
            if s["step_idx"] not in seen_s:
                seen_s.add(s["step_idx"])
                dedup.append(s)
        if len(dedup) >= 3:
            qualifying_tasks[aid] = dedup

    assert len(qualifying_tasks) >= 25, (
        f"Expected >= 25 multi-step Mind2Web tasks, got {len(qualifying_tasks)}"
    )

    # Build candidate sequential transitions `step_{k-1} -> step_k` where screen genuinely updates
    transitions_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for aid, steps in sorted(qualifying_tasks.items()):
        history_tokens: list[str] = []
        prev_cursor = (CANVAS_W // 2, CANVAS_H // 2)
        for pos_i in range(len(steps)):
            st = steps[pos_i]
            bx1, by1, bx2, by2 = st["scaled_bbox"]
            cx = int(round(0.5 * (bx1 + bx2)))
            cy = int(round(0.5 * (by1 + by2)))
            if pos_i >= 1:
                prev_st = steps[pos_i - 1]
                d_f5 = detect_dirty_slots(prev_st["vp_rgb"], st["vp_rgb"], halo=1)
                if d_f5["n_raw_dirty"] >= 1:
                    pbx1, pby1, pbx2, pby2 = prev_st["scaled_bbox"]
                    cmd_xy = (int(round(0.5 * (pbx1 + pbx2))), int(round(0.5 * (pby1 + pby2))))
                    # Compact < 24-token history tape (at most last 2 compact step records)
                    tape = "; ".join(history_tokens[-2:]) if history_tokens else "S0:START"
                    transitions_by_task[aid].append(
                        {
                            "annotation_id": aid,
                            "action_uid": st["action_uid"],
                            "step_idx": st["step_idx"],
                            "confirmed_task": st["confirmed_task"],
                            "website": st["website"],
                            "domain": st["domain"],
                            "compact_history_tape": tape,
                            "gold_bbox_xyxy": st["scaled_bbox"],
                            "gold_op": st["op"],
                            "gold_value": st["val"],
                            "cursor_start_xy": prev_cursor,
                            "cursor_cmd_xy": cmd_xy,
                            "dom_hash_prev": prev_st["dom_hash"],
                            "dom_hash_curr": st["dom_hash"],
                            "f5_halo_dirty_slots": d_f5["n_halo_dirty"],
                            "f5_halo_dirty_frac": d_f5["halo_dirty_frac"],
                            "is_localized_update": bool(d_f5["halo_dirty_frac"] <= 0.45),
                            "screen_prev_rgb": prev_st["vp_rgb"],
                            "screen_curr_rgb": st["vp_rgb"],
                        }
                    )
            history_tokens.append(_format_compact_action_step(pos_i + 1, st["op"], cx, cy, st["val"]))
            prev_cursor = (cx, cy)

    # Deterministically round-robin sample 80 transitions across >= 25 distinct tasks (`SEED = 20261214`)
    rng = random.Random(SEED + 77)
    task_ids = sorted(transitions_by_task.keys())
    rng.shuffle(task_ids)
    for aid in task_ids:
        # Keep chronological step order within each task while picking up to 3 transitions per task
        pass

    selected_raw: list[dict[str, Any]] = []
    depth = 0
    while len(selected_raw) < 80:
        progressed = False
        for aid in task_ids:
            t_list = transitions_by_task[aid]
            if depth < len(t_list):
                selected_raw.append(t_list[depth])
                progressed = True
                if len(selected_raw) == 80:
                    break
        if not progressed:
            break
        depth += 1

    assert len(selected_raw) == 80, f"Expected 80 Mind2Web transitions, got {len(selected_raw)}"
    distinct_tasks = len({x["annotation_id"] for x in selected_raw})
    assert distinct_tasks >= 25, f"Expected >= 25 distinct Mind2Web tasks, got {distinct_tasks}"

    cohort_m: list[dict[str, Any]] = []
    for idx, tr in enumerate(selected_raw):
        item_id = f"M_{idx:03d}_{tr['website']}_s{tr['step_idx']}"
        cohort_m.append(
            {
                "item_id": item_id,
                "cohort": "M",
                "benchmark": "osunlp/Multimodal-Mind2Web",
                "annotation_id": tr["annotation_id"],
                "action_uid": tr["action_uid"],
                "step_idx": tr["step_idx"],
                "website": tr["website"],
                "domain": tr["domain"],
                "instruction": tr["confirmed_task"],
                "compact_history_tape": tr["compact_history_tape"],
                "gold_bbox_xyxy": tr["gold_bbox_xyxy"],
                "gold_op": tr["gold_op"],
                "gold_value": tr["gold_value"],
                "cursor_start_xy": tr["cursor_start_xy"],
                "cursor_cmd_xy": tr["cursor_cmd_xy"],
                "dom_hash_prev": tr["dom_hash_prev"],
                "dom_hash_curr": tr["dom_hash_curr"],
                "f5_halo_dirty_slots": tr["f5_halo_dirty_slots"],
                "f5_halo_dirty_frac": tr["f5_halo_dirty_frac"],
                "is_localized_update": tr["is_localized_update"],
                "screen_prev_png": encode_rgb_to_png_bytes(tr["screen_prev_rgb"]),
                "screen_curr_png": encode_rgb_to_png_bytes(tr["screen_curr_rgb"]),
                "stream_seed": 5000 + idx,
            }
        )

    op_counts: dict[str, int] = defaultdict(int)
    for x in cohort_m:
        op_counts[x["gold_op"]] += 1

    meta = {
        "n_transitions": len(cohort_m),
        "n_distinct_tasks": distinct_tasks,
        "op_distribution": dict(op_counts),
        "mind2web_shard_path": str(shard_p),
        "mind2web_shard_sha256": sha256_file(shard_p),
        "native_dom_hash_changed_count": sum(
            1 for x in cohort_m if x["dom_hash_prev"] != x["dom_hash_curr"]
        ),
        "f5_halo_dirty_frac_min_med_max": [
            round(float(min(x["f5_halo_dirty_frac"] for x in cohort_m)), 4),
            round(float(np.median([x["f5_halo_dirty_frac"] for x in cohort_m])), 4),
            round(float(max(x["f5_halo_dirty_frac"] for x in cohort_m)), 4),
        ],
        "localized_update_count": sum(1 for x in cohort_m if x["is_localized_update"]),
    }
    return cohort_m, meta


def compute_dir_size_bytes(root: Path) -> int:
    total = 0
    if root.exists():
        for p in root.rglob("*"):
            if p.is_file():
                total += p.stat().st_size
    return total


def main() -> None:
    t0 = time.time()
    verda_zero = verify_zero_verda_resources()
    print(f"[stage_a_stream01] Verda zero-resource check: {verda_zero}", flush=True)

    hf_tok = load_hf_token()
    os.environ["HF_TOKEN"] = hf_tok
    http_206 = verify_qwen25_vl_http_206(hf_tok)
    print(f"[stage_a_stream01] Qwen/Qwen2.5-VL-7B-Instruct HTTP 206 check: {http_206}", flush=True)

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cohort_g, meta_g = build_cohort_g_screenspot(hf_tok)
    print(f"[stage_a_stream01] Built Cohort G (ScreenSpot-v2): {meta_g}", flush=True)

    cohort_m, meta_m = build_cohort_m_mind2web(hf_tok)
    print(f"[stage_a_stream01] Built Cohort M (Multimodal-Mind2Web): {meta_m}", flush=True)

    cache_bytes = compute_dir_size_bytes(CACHE_DIR)
    cache_mb = round(cache_bytes / (1024.0**2), 2)
    assert cache_bytes < int(1.5 * (1024**3)), f"Cache {cache_mb} MB exceeded 1.5 GB disk cap!"

    all_items = cohort_g + cohort_m
    assert len(all_items) == 160

    bundle_path = EXP_DIR / "exp_stream_01_bundle.pt"
    torch.save(
        {
            "experiment": "Exp_STREAM_01",
            "seed": SEED,
            "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
            "canvas_wh": [CANVAS_W, CANVAS_H],
            "slot_px": SLOT_PX,
            "grid_wh": [GRID_W, GRID_H],
            "n_vis_slots": N_VIS,
            "cohort_g": cohort_g,
            "cohort_m": cohort_m,
        },
        bundle_path,
    )

    manifest = {
        "experiment": "Exp_STREAM_01",
        "title": "In-Place 2D mRoPE Spatial KV Register & Innovation-Gated Wakeup vs. Dense Frame Streaming and Pixel-Diff Snapshots",
        "seed": SEED,
        "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
        "canvas_resolution": f"{CANVAS_W}x{CANVAS_H}",
        "merged_visual_grid": f"{GRID_W}x{GRID_H}={N_VIS}",
        "total_streams": len(all_items),
        "total_streamed_frames": len(all_items) * 6,
        "qwen25_vl_http_206_preflight": http_206,
        "local_cache_dir": str(CACHE_DIR),
        "local_cache_size_mb": cache_mb,
        "local_cache_under_1_5_gb": True,
        "bundle_path": str(bundle_path),
        "bundle_bytes": bundle_path.stat().st_size,
        "bundle_sha256": sha256_file(bundle_path),
        "cohort_g_screenspot_v2": meta_g,
        "cohort_m_multimodal_mind2web": meta_m,
        "total_localized_updates_across_160": int(
            meta_g["localized_update_count"] + meta_m["localized_update_count"]
        ),
        "stage_a_verda_check": verda_zero,
        "stage_a_gates": {},
    }
    (EXP_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[stage_a_stream01] Saved {bundle_path.name} ({bundle_path.stat().st_size / (1024**2):.2f} MB) | "
        f"Cache={cache_mb} MB (< 1,536 MB) | Localized={manifest['total_localized_updates_across_160']}/160 | "
        f"Elapsed={time.time() - t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
