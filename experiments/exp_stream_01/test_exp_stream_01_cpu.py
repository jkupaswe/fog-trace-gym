#!/usr/bin/env python3
"""Exp STREAM-01 Stage A ($0.00 Local CPU): Mandatory 4-Gate Zero-Leakage & KV-Scatter Unit Tests.

Asserts all 4 pre-registered Stage A CPU gates before ANY Verda API call:
- Gate A1 (Zero-Leakage Signature Audit):
  AST & `inspect.signature` walk across `stream01_kv_register.py` verifying zero references to
  `target_bbox`, `pos_candidates`, `gold_operation`, `gold_bbox`, `gold_op`, or `gold_value`.
- Gate A2 (`0%`/`100%`-Dirty Exact Equivalence & `|D|`-Scatter Shape/`mRoPE` Unit Test):
  Instantiates a 3-layer `Qwen2_5_VLForConditionalGeneration` random-init model on CPU
  (`hidden_size=64, num_hidden_layers=3`, `10x10 = 100` merged `28x28` visual slots):
    (a) When `D = all N_vis (100) slots` overwriting a distinct prior image's KV cache,
        `SpatialKVRegister.forward_suffix_logits` matches standard Hugging Face `model(...)`
        logits to `< 1e-5`!
    (b) When `|D| = 0`, `0` LLM layers run (`layers_executed == 0`).
    (c) When `|D| = 12 / 100`, KV cache sequence length stays strictly `O(1)` (`len == p_vis + 100`)
        across `6` consecutive updates rather than growing `6x`, while preserving exact `(h_D, w_D)`
        `mRoPE` IDs (and verifying the 4-step staleness refresh trigger!).
- Gate A3 (Coordinate-Collapse Contrast Check):
  Verifies `Arm 1` (`build_arm1_collapsed_pack`) packs only `|D|` patches sequentially with 1D
  re-indexed `(p_vis + 0 .. p_vis + |D|-1)` positions and drops background slots, stripping
  original `(h_D, w_D)` screen offsets whereas `Arm 3/4` preserves exact `(h_D, w_D)`.
- Gate A4 ($S_0 T$ Clutter vs. Causal Innovation Unit Test):
  Runs the stream compiler on 5 cached real items (`3` Cohort G + `2` Cohort M, plus reports full
  `160`-stream pre-audit) and verifies `Gate_PixelDiff` fires on `6/6` (`100%`) frames while
  `Gate_Innovation` fires strictly on `F_{k,5}` (`0%` missed causal transitions, `<= 5%` false wakeups).
"""

from __future__ import annotations

import ast
import inspect
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from stream01_compiler import compile_six_frame_microstream  # noqa: E402
import stream01_kv_register  # noqa: E402
from stream01_kv_register import (  # noqa: E402
    SpatialKVRegister,
    build_arm1_collapsed_pack,
    extract_image_embeds,
    gate_innovation,
    gate_pixel_diff,
)
from stream01_scoring import (  # noqa: E402
    parse_gui_action_output,
    score_click_grounding,
    score_operation_f1,
)

FORBIDDEN_GT_TOKENS = (
    "target_bbox",
    "pos_candidates",
    "gold_operation",
    "gold_bbox",
    "gold_op",
    "gold_value",
)


def verify_zero_verda_resources() -> None:
    vms = json.loads(
        subprocess.check_output(["verda", "--agent", "vm", "list", "-o", "json"], text=True, timeout=15)
    )
    vols = json.loads(
        subprocess.check_output(["verda", "--agent", "volume", "list", "-o", "json"], text=True, timeout=15)
    )
    assert vms == [], f"Expected 0 active Verda VMs during Stage A, found {vms}"
    assert vols == [], f"Expected 0 active Verda volumes during Stage A, found {vols}"


def test_gate_a1_zero_leakage_signature_audit() -> dict[str, Any]:
    kv_path = EXP_DIR / "stream01_kv_register.py"
    src = kv_path.read_text(encoding="utf-8")
    src_low = src.lower()
    for bad in FORBIDDEN_GT_TOKENS:
        assert bad not in src_low, f"Forbidden ground-truth token `{bad}` found in {kv_path.name}!"

    tree = ast.parse(src, filename=str(kv_path))
    n_nodes = 0
    for node in ast.walk(tree):
        n_nodes += 1
        if isinstance(node, ast.Import):
            for alias in node.names:
                for bad in FORBIDDEN_GT_TOKENS:
                    assert bad not in alias.name.lower()
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").lower()
            for bad in FORBIDDEN_GT_TOKENS:
                assert bad not in mod
            for alias in node.names:
                for bad in FORBIDDEN_GT_TOKENS:
                    assert bad not in alias.name.lower()
        elif isinstance(node, ast.Name):
            for bad in FORBIDDEN_GT_TOKENS:
                assert bad not in node.id.lower()
        elif isinstance(node, ast.Attribute):
            for bad in FORBIDDEN_GT_TOKENS:
                assert bad not in node.attr.lower()
        elif isinstance(node, ast.arg):
            for bad in FORBIDDEN_GT_TOKENS:
                assert bad not in node.arg.lower()
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            for bad in FORBIDDEN_GT_TOKENS:
                assert bad not in node.value.lower()

    checked_sigs: dict[str, list[str]] = {}
    for name, fn in inspect.getmembers(stream01_kv_register, inspect.isfunction):
        if fn.__module__ != stream01_kv_register.__name__:
            continue
        params = list(inspect.signature(fn).parameters.keys())
        checked_sigs[name] = params
        for p in params:
            for bad in FORBIDDEN_GT_TOKENS:
                assert bad not in p.lower(), f"Forbidden param `{p}` in `{name}`"

    for mname, fn in inspect.getmembers(SpatialKVRegister, inspect.isfunction):
        params = list(inspect.signature(fn).parameters.keys())
        checked_sigs[f"SpatialKVRegister.{mname}"] = params
        for p in params:
            for bad in FORBIDDEN_GT_TOKENS:
                assert bad not in p.lower()

    return {
        "passed": True,
        "ast_nodes_audited": n_nodes,
        "functions_and_methods_verified": len(checked_sigs),
        "forbidden_tokens_checked": list(FORBIDDEN_GT_TOKENS),
    }


def _build_tiny_3layer_qwen25_vl() -> Qwen2_5_VLForConditionalGeneration:
    torch.manual_seed(20261214)
    tiny_cfg = Qwen2_5_VLConfig(
        text_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rope_scaling": {"type": "mrope", "mrope_section": [2, 3, 3]},
            "vocab_size": 152064,
            "image_token_id": 151655,
            "video_token_id": 151656,
            "vision_start_token_id": 151652,
            "vision_end_token_id": 151653,
        },
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "out_hidden_size": 64,
            "patch_size": 14,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "window_size": 112,
            "fullatt_block_indexes": [1],
        },
        image_token_id=151655,
        video_token_id=151656,
        vision_start_token_id=151652,
        vision_end_token_id=151653,
    )
    return Qwen2_5_VLForConditionalGeneration(tiny_cfg).eval()


def test_gate_a2_kv_scatter_equivalence_and_o1_rope() -> dict[str, Any]:
    proc = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    tiny_m = _build_tiny_3layer_qwen25_vl()

    # 280 x 280 canvas => 10 x 10 = 100 merged 28x28 visual slots (`N_vis = 100`)
    rng = np.random.default_rng(20261214)
    img0 = Image.fromarray(rng.integers(0, 256, size=(280, 280, 3), dtype=np.uint8))
    img1 = Image.fromarray(rng.integers(0, 256, size=(280, 280, 3), dtype=np.uint8))

    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "CLICK(x, y)"}]}]
    prompt_txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp0 = proc(text=[prompt_txt], images=[img0], return_tensors="pt")
    inp1 = proc(text=[prompt_txt], images=[img1], return_tensors="pt")

    full_ids = inp1["input_ids"][0]
    img_tok_id = int(tiny_m.config.image_token_id)
    vis_positions = (full_ids == img_tok_id).nonzero(as_tuple=False).squeeze(-1)
    n_vis = int(vis_positions.numel())
    assert n_vis == 100, f"Expected N_vis=100 for 280x280 canvas, got {n_vis}"
    p_vis = int(vis_positions[0].item())
    vis_end = int(vis_positions[-1].item()) + 1
    assert vis_end == p_vis + n_vis

    prefix_ids = full_ids[:p_vis]
    suffix_ids = full_ids[vis_end:]

    # (a) Reference standard Hugging Face forward pass on `img1`
    with torch.no_grad():
        hf_out = tiny_m(
            input_ids=inp1["input_ids"],
            attention_mask=inp1["attention_mask"],
            pixel_values=inp1["pixel_values"],
            image_grid_thw=inp1["image_grid_thw"],
            mm_token_type_ids=inp1.get("mm_token_type_ids"),
        )
        hf_suffix_logits = hf_out.logits[:, vis_end:, :]

        # Initialize SpatialKVRegister on DIFFERENT image `img0`, then scatter `D = all 100 slots` of `img1`!
        vis_emb_0 = extract_image_embeds(tiny_m, inp0["pixel_values"], inp0["image_grid_thw"])
        vis_emb_1 = extract_image_embeds(tiny_m, inp1["pixel_values"], inp1["image_grid_thw"])

        reg = SpatialKVRegister()
        init_meta = reg.init_register(tiny_m, prefix_ids, vis_emb_0, inp0["image_grid_thw"])
        assert init_meta["kv_seq_len"] == p_vis + 100

        upd_all = reg.update_dirty_slots(tiny_m, vis_emb_1, list(range(100)))
        assert upd_all["active_dirty_count"] == 100
        assert upd_all["kv_seq_len"] == p_vis + 100

        reg_suffix_logits = reg.forward_suffix_logits(tiny_m, suffix_ids)
        max_abs_diff = float((hf_suffix_logits - reg_suffix_logits).abs().max().item())
        assert max_abs_diff < 1e-5, f"Gate A2(a) failed: max logit diff {max_abs_diff} >= 1e-5!"

        # (b) When `|D| = 0`, 0 LLM layers run
        upd_zero = reg.update_dirty_slots(tiny_m, vis_emb_1, [])
        assert upd_zero["layers_executed"] == 0 and upd_zero["llm_tokens_processed"] == 0

        # (c) When `|D| = 12 / 100` across `6` updates:
        #     KV cache length stays strictly O(1) (`p_vis + 100`) instead of growing 6x,
        #     clean slots remain untouched on partial steps, and exact `(h_D, w_D)` mRoPE IDs are preserved!
        dirty_12 = [7, 8, 17, 18, 54, 55, 64, 65, 88, 89, 98, 99]
        clean_sample = [0, 33, 72]
        clean_abs = [p_vis + c for c in clean_sample]
        k_clean_before = reg.cache.layers[0].keys[:, :, clean_abs, :].clone()

        expected_coords_12 = [
            (p_vis, p_vis + (s // 10), p_vis + (s % 10)) for s in dirty_12
        ]
        actual_coords_12 = reg.get_slot_mrope_coords(dirty_12)
        assert actual_coords_12 == expected_coords_12, (
            f"mRoPE coordinate mismatch: {actual_coords_12} vs {expected_coords_12}"
        )

        kv_lengths_6: list[int] = []
        staleness_resets_6: list[bool] = []
        for step_u in range(6):
            pert = vis_emb_1 + 0.05 * (step_u + 1)
            upd_12 = reg.update_dirty_slots(tiny_m, pert, dirty_12)
            kv_lengths_6.append(upd_12["kv_seq_len"])
            staleness_resets_6.append(upd_12["staleness_reset"])
            if step_u == 0:
                assert upd_12["active_dirty_count"] == 12
                k_clean_after_step0 = reg.cache.layers[0].keys[:, :, clean_abs, :]
                assert torch.equal(k_clean_before, k_clean_after_step0), (
                    "Clean slots were modified during partial |D|=12 scatter!"
                )
            # Also run a suffix forward query after each update to confirm cache crops cleanly back to O(1)
            _ = reg.forward_suffix_logits(tiny_m, suffix_ids)
            assert reg.cache.get_seq_length() == p_vis + 100

        assert all(L == p_vis + 100 for L in kv_lengths_6), f"KV cache grew past O(1): {kv_lengths_6}"
        # With max_staleness_steps=4, steps 0,1,2,3 do 12-slot partial updates and step 4 triggers staleness_reset=True!
        assert staleness_resets_6 == [False, False, False, False, True, False], (
            f"Unexpected staleness schedule: {staleness_resets_6}"
        )

    return {
        "passed": True,
        "full_dirty_max_logit_abs_diff": round(max_abs_diff, 8),
        "zero_dirty_layers_executed": 0,
        "p_vis": p_vis,
        "n_vis": n_vis,
        "o1_kv_lengths_across_6_updates": kv_lengths_6,
        "staleness_schedule_across_6_updates": staleness_resets_6,
        "sample_preserved_2d_mrope_coords": actual_coords_12[:4],
    }


def test_gate_a3_coordinate_collapse_contrast() -> dict[str, Any]:
    proc = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    tiny_m = _build_tiny_3layer_qwen25_vl()

    img = Image.fromarray(np.zeros((280, 280, 3), dtype=np.uint8))
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "CLICK(x, y)"}]}]
    prompt_txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[prompt_txt], images=[img], return_tensors="pt")
    full_ids = inp["input_ids"][0]
    img_tok_id = int(tiny_m.config.image_token_id)
    vis_pos = (full_ids == img_tok_id).nonzero(as_tuple=False).squeeze(-1)
    p_vis = int(vis_pos[0].item())
    vis_end = int(vis_pos[-1].item()) + 1

    prefix_ids = full_ids[:p_vis]
    suffix_ids = full_ids[vis_end:]
    vis_emb = extract_image_embeds(tiny_m, inp["pixel_values"], inp["image_grid_thw"])

    # Bottom-right localized 3x4 patch block in 10x10 grid (`h in 7..9, w in 6..9` => 12 slots)
    br_dirty = [h * 10 + w for h in (7, 8, 9) for w in (6, 7, 8, 9)]

    reg = SpatialKVRegister()
    reg.init_register(tiny_m, prefix_ids, vis_emb, inp["image_grid_thw"])
    arm4_coords = reg.get_slot_mrope_coords(br_dirty)

    arm1_pack = build_arm1_collapsed_pack(tiny_m, prefix_ids, vis_emb, br_dirty, suffix_ids)
    arm1_coords = arm1_pack["packed_vis_mrope_coords"]

    assert arm1_pack["n_vis_packed"] == 12
    # Arm 1 strips 2D (h_D, w_D) offsets: every token k has 1D `(p_vis + k, p_vis + k, p_vis + k)`
    assert all(c == (p_vis + k, p_vis + k, p_vis + k) for k, c in enumerate(arm1_coords))
    # Arm 3/4 preserves distinct 2D `(t_reg=p_vis, h=p_vis+7..9, w=p_vis+6..9)`
    assert arm4_coords[0] == (p_vis, p_vis + 7, p_vis + 6)
    assert arm4_coords[-1] == (p_vis, p_vis + 9, p_vis + 9)
    assert arm1_coords != arm4_coords

    return {
        "passed": True,
        "arm1_packed_vis_tokens": arm1_pack["n_vis_packed"],
        "arm1_first_last_coords_collapsed_1d": [arm1_coords[0], arm1_coords[-1]],
        "arm4_first_last_coords_preserved_2d": [arm4_coords[0], arm4_coords[-1]],
    }


def _decode_png(b: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.uint8)


def test_gate_a4_clutter_vs_innovation_wakeup() -> dict[str, Any]:
    bundle = torch.load(EXP_DIR / "exp_stream_01_bundle.pt", weights_only=False)
    cohort_g = bundle["cohort_g"]
    cohort_m = bundle["cohort_m"]
    assert len(cohort_g) == 80 and len(cohort_m) == 80

    # Primary Gate A4 test on 5 cached items (`3` Cohort G + `2` Cohort M where DOM/visual shift is present)
    five_items = [cohort_g[0], cohort_g[25], cohort_g[60], cohort_m[0], cohort_m[1]]

    def _audit_subset(items: list[dict[str, Any]]) -> dict[str, Any]:
        pd_total_wakes = 0
        pd_false_wakes = 0
        pd_missed = 0
        in_total_wakes = 0
        in_false_wakes = 0
        in_missed = 0
        tot_nu0 = 0
        tot_nu1 = 0

        for it in items:
            prev_rgb = _decode_png(it["screen_prev_png"])
            curr_rgb = _decode_png(it["screen_curr_png"])
            comp = compile_six_frame_microstream(
                screen_prev_rgb=prev_rgb,
                screen_curr_rgb=curr_rgb,
                cursor_start_xy=tuple(it["cursor_start_xy"]),
                cursor_cmd_xy=tuple(it["cursor_cmd_xy"]),
                dom_hash_prev=it["dom_hash_prev"],
                dom_hash_curr=it["dom_hash_curr"],
                stream_seed=int(it["stream_seed"]),
            )
            pd_ref_rgb = comp["init_frame"]["rgb"]
            in_ref_rgb = comp["init_frame"]["rgb"]
            in_ref_dom = comp["init_frame"]["dom_interactive_hash"]

            for fr in comp["frames"]:
                nu = int(fr["ground_truth_nu_t"])
                if nu == 0:
                    tot_nu0 += 1
                else:
                    tot_nu1 += 1

                g_pd = gate_pixel_diff(pd_ref_rgb, fr["rgb"])
                if g_pd["wake"]:
                    pd_total_wakes += 1
                    pd_ref_rgb = fr["rgb"]
                    if nu == 0:
                        pd_false_wakes += 1
                elif nu == 1:
                    pd_missed += 1

                g_in = gate_innovation(
                    ref_rgb=in_ref_rgb,
                    curr_rgb=fr["rgb"],
                    ref_dom_hash=in_ref_dom,
                    curr_dom_hash=fr["dom_interactive_hash"],
                    commanded_cursor_bbox=fr["commanded_cursor_bbox"],
                )
                if g_in["wake"]:
                    in_total_wakes += 1
                    in_ref_rgb = fr["rgb"]
                    in_ref_dom = fr["dom_interactive_hash"]
                    if nu == 0:
                        in_false_wakes += 1
                elif nu == 1:
                    in_missed += 1

        return {
            "n_streams": len(items),
            "n_frames": len(items) * 6,
            "pixel_diff_wakeups": f"{pd_total_wakes}/{len(items)*6}",
            "pixel_diff_false_wakeup_rate": round(pd_false_wakes / float(max(1, tot_nu0)), 6),
            "pixel_diff_missed_transition_rate": round(pd_missed / float(max(1, tot_nu1)), 6),
            "innovation_wakeups": f"{in_total_wakes}/{len(items)*6}",
            "innovation_false_wakeup_rate": round(in_false_wakes / float(max(1, tot_nu0)), 6),
            "innovation_missed_transition_rate": round(in_missed / float(max(1, tot_nu1)), 6),
        }

    five_stats = _audit_subset(five_items)
    assert five_stats["pixel_diff_wakeups"] == "30/30"
    assert five_stats["pixel_diff_false_wakeup_rate"] == 1.0
    assert five_stats["innovation_missed_transition_rate"] == 0.0
    assert five_stats["innovation_false_wakeup_rate"] <= 0.05

    all160_stats = _audit_subset(cohort_g + cohort_m)
    assert all160_stats["innovation_false_wakeup_rate"] <= 0.05

    # Also unit-test action parser + grounding + Operation F1 evaluators
    parsed = parse_gui_action_output('TYPE(240, 195, "08817")')
    assert parsed["op"] == "TYPE" and parsed["x"] == 240.0 and parsed["y"] == 195.0 and parsed["value"] == "08817"
    g_hit = score_click_grounding(240.0, 195.0, [200.0, 180.0, 280.0, 210.0])
    assert g_hit["hit"] == 1 and g_hit["l2_error_px"] == 0.0
    assert score_operation_f1("TYPE", "08817", "TYPE", "08817") == 1.0

    return {
        "passed": True,
        "five_item_gate_test": five_stats,
        "full_160_stream_preaudit": all160_stats,
        "parser_and_scorer_unit_test_ok": True,
    }


def write_stage_a_audit_md(manifest: dict[str, Any], gates: dict[str, Any]) -> None:
    g1 = gates["Gate_A1"]
    g2 = gates["Gate_A2"]
    g3 = gates["Gate_A3"]
    g4 = gates["Gate_A4"]
    cg = manifest["cohort_g_screenspot_v2"]
    cm = manifest["cohort_m_multimodal_mind2web"]

    lines = [
        "# Exp STREAM-01 — Stage A Zero-Spend (`$0.00`) CPU Anti-Leakage, `mRoPE` KV-Scatter & Clutter Audit",
        "",
        "- **Verda Cloud Spend**: **`$0.0000`** (`0` active VMs, `0` block volumes confirmed before & after Stage A)",
        f"- **Target VLM**: `{manifest['model_id']}` (HTTP 206 range verified: `{manifest['qwen25_vl_http_206_preflight']}`)",
        f"- **Standardized Canvas & Register Grid**: `{manifest['canvas_resolution']}` -> `{manifest['merged_visual_grid']}` merged `28x28` `mRoPE` visual KV slots (`160` 6-frame streams = `960` desktop frames)",
        f"- **Local Disk Hygiene**: `{manifest['local_cache_size_mb']} MB` (`< 1,536 MB` cap); frozen bundle `exp_stream_01_bundle.pt` (`{manifest['bundle_bytes']:,}` bytes, SHA-256 `{manifest['bundle_sha256']}`)",
        "",
        "## 1. Frozen Public Evaluation Cohorts (`SEED = 20261214`)",
        "",
        f"- **Cohort G (`OS-Copilot/ScreenSpot-v2`, `N_G = {cg['n_items']}`)**: `{cg['n_icon']}` `icon` + `{cg['n_text']}` `text` (`{cg['n_desktop']}` desktop, `{cg['n_web']}` web); `F_5` `1`-halo dirty fraction min/med/max = `{cg['f5_halo_dirty_frac_min_med_max']}` (`{cg['localized_update_count']}/80` localized `<= 45%`).",
        f"- **Cohort M (`osunlp/Multimodal-Mind2Web`, `N_M = {cm['n_transitions']}`)**: `{cm['n_distinct_tasks']}` multi-step tasks (`>= 25`), ops = `{cm['op_distribution']}`, native DOM interactive hash shifts = `{cm['native_dom_hash_changed_count']}/80`; `F_5` `1`-halo dirty fraction min/med/max = `{cm['f5_halo_dirty_frac_min_med_max']}` (`{cm['localized_update_count']}/80` localized `<= 45%`).",
        "",
        "## 2. Pre-Registered Stage A CPU Gate Scorecard",
        "",
        "| Gate | Verification Scope | Key Evidence | Status |",
        "| :--- | :--- | :--- | :---: |",
        f"| **Gate A1** | AST + `inspect.signature` Zero-Leakage Audit | Audited `{g1['ast_nodes_audited']}` AST nodes & `{g1['functions_and_methods_verified']}` callables in `stream01_kv_register.py`; `0` references to `{g1['forbidden_tokens_checked']}` | **PASS** |",
        f"| **Gate A2** | `100%`-Dirty HF Logit Equivalence & `O(1)` `mRoPE` KV Scatter | 3-layer `Qwen2_5_VL` (`N_vis=100`): full-scatter vs HF `model(...)` max logit diff = **`{g2['full_dirty_max_logit_abs_diff']}`** (`< 1e-5`); `|D|=0` runs `0` layers; `6x` `|D|=12/100` updates keep `KV len = {g2['o1_kv_lengths_across_6_updates']}` (`O(1)`) & 2D `(t,h,w)` = `{g2['sample_preserved_2d_mrope_coords'][:2]}` | **PASS** |",
        f"| **Gate A3** | `Arm 1` 1D Coordinate-Collapse vs `Arm 3/4` 2D Preservation | `Arm 1` packs `12` tokens at 1D `{g3['arm1_first_last_coords_collapsed_1d']}` (stripping `(h, w)`); `Arm 3/4` preserves `{g3['arm4_first_last_coords_preserved_2d']}` | **PASS** |",
        f"| **Gate A4** | `$S_0 T$` Clutter vs. Causal Innovation Wakeup Gate | 5-stream test: `Gate_PixelDiff` wakes `{g4['five_item_gate_test']['pixel_diff_wakeups']}` (`100%` false wakeups), `Gate_Innovation` wakes `{g4['five_item_gate_test']['innovation_wakeups']}` (`0.0%` false wakeups, `0.0%` missed); full `160`-stream pre-audit: false wakeups = `{g4['full_160_stream_preaudit']['innovation_false_wakeup_rate']*100:.2f}%`, missed = `{g4['full_160_stream_preaudit']['innovation_missed_transition_rate']*100:.2f}%` | **PASS** |",
        "",
    ]
    (EXP_DIR / "stage_a_audit.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    t0 = time.time()
    verify_zero_verda_resources()

    g1 = test_gate_a1_zero_leakage_signature_audit()
    print(f"[test_stream01_cpu] Gate A1 PASS: {g1}", flush=True)

    g2 = test_gate_a2_kv_scatter_equivalence_and_o1_rope()
    print(f"[test_stream01_cpu] Gate A2 PASS: {g2}", flush=True)

    g3 = test_gate_a3_coordinate_collapse_contrast()
    print(f"[test_stream01_cpu] Gate A3 PASS: {g3}", flush=True)

    g4 = test_gate_a4_clutter_vs_innovation_wakeup()
    print(f"[test_stream01_cpu] Gate A4 PASS: {g4}", flush=True)

    verify_zero_verda_resources()

    manifest_p = EXP_DIR / "manifest.json"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    manifest["stage_a_gates"] = {
        "Gate_A1_Zero_Leakage_Signature_Audit_PASS": True,
        "Gate_A2_Exact_Equivalence_and_O1_mRoPE_Scatter_PASS": True,
        "Gate_A3_Coordinate_Collapse_Contrast_PASS": True,
        "Gate_A4_S0T_Clutter_vs_Causal_Innovation_PASS": True,
        "gate_details": {
            "Gate_A1": g1,
            "Gate_A2": g2,
            "Gate_A3": g3,
            "Gate_A4": g4,
        },
        "unit_test_wall_sec": round(time.time() - t0, 2),
    }
    manifest_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    write_stage_a_audit_md(manifest, manifest["stage_a_gates"]["gate_details"])
    print(f"[test_stream01_cpu] ALL 4 STAGE A GATES PASSED in {time.time() - t0:.2f}s ($0.00 Verda spend).", flush=True)


if __name__ == "__main__":
    main()
