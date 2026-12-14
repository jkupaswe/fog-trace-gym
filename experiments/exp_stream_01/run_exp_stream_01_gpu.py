#!/usr/bin/env python3
"""Exp STREAM-01 Stage B GPU Benchmark Runner on `Qwen/Qwen2.5-VL-7B-Instruct` (`bfloat16`, `T=0.0`).

Evaluates 6 competing streaming architectures across all `160` 6-frame `10 FPS` desktop micro-streams
(`80` Cohort G `ScreenSpot-v2` + `80` Cohort M `Multimodal-Mind2Web` = `960` streamed frames):
- `Arm 0` (Dense Video-Stream Append — Uncompressed `O(T)` Ceiling):
  Appends every frame into causal multi-frame KV cache (`O(T)` KV growth), running full ViT +
  full `N_vis` LLM prefill + greedy action decode on all `6/6` frames.
- `Arm 1` (1D Coordinate-Collapsed Dirty-Patch Packing):
  Wakes on `Gate_PixelDiff`, encodes & packs ONLY `|D|` changed patches sequentially with 1D
  re-indexed positions (stripping stationary background slots & 2D `(h, w)` `mRoPE` coordinates).
- `Arm 2` (Occam's Razor Snapshot Overwrite: `Gate_PixelDiff` + `O(1)` Full-Frame Prefill):
  Wakes on `Gate_PixelDiff` (`|D_raw| >= 1`), discards prior KV cache, runs fresh single-frame
  full `N_vis` prefill (`O(1)` KV memory, zero mid-layer KV drift).
- `Arm 3` (`Gate_PixelDiff` + In-Place 2D `mRoPE` Spatial KV Register):
  Wakes on `Gate_PixelDiff`, scatter-updates ONLY `|D|` dirty slots (`1`-slot halo + `45%`/`4`-step
  staleness refresh) inside the fixed `O(1)` 2D `mRoPE` KV register.
- `Arm 4` (`Gate_Innovation` `nu_t` + In-Place 2D `mRoPE` Spatial KV Register — Full Thesis):
  Filters ego-cursor & non-structural `S_0 * T` clutter at `$0` prior to VLM, wakes ONLY when
  `nu_t != 0`, and scatter-updates ONLY `|D|` dirty 2D `mRoPE` KV slots in place.
- `Arm 4_fullframe` (Bonus Isolation Check: `Gate_Innovation` `nu_t` + `O(1)` Full-Frame Prefill):
  Wakes ONLY when `nu_t != 0`, discards prior KV cache, and runs a fresh single-frame full `N_vis`
  prefill—isolating innovation wakeup gating from in-place `|D|`-slot KV surgery.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

os.environ["USE_HUB_KERNELS"] = "OFF"

import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, DynamicCache, Qwen2_5_VLForConditionalGeneration

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from stream01_compiler import (  # noqa: E402
    CANVAS_H,
    CANVAS_W,
    GRID_H,
    GRID_W,
    N_VIS,
    SEED,
    compile_six_frame_microstream,
)
from stream01_kv_register import (  # noqa: E402
    SpatialKVRegister,
    build_arm1_collapsed_pack,
    crop_dynamic_cache,
    extract_image_embeds,
    gate_innovation,
    gate_pixel_diff,
)
from stream01_scoring import (  # noqa: E402
    evaluate_stage_c_stream_verdict,
    parse_gui_action_output,
    score_click_grounding,
    score_operation_f1,
    summarize_stream_arm,
)

ARM_ORDER = (
    "Arm_0",
    "Arm_1",
    "Arm_2",
    "Arm_3",
    "Arm_4",
    "Arm_4_fullframe",
)


def decode_png_bytes(b: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(b)).convert("RGB"), dtype=np.uint8)


class FastQwen25VLPatchifier:
    """Exact GPU patchifier matching `Qwen2VLImageProcessor` (`< 1e-4` verified at startup)."""

    def __init__(self, processor: Any, device: torch.device, dtype: torch.dtype) -> None:
        ip = processor.image_processor
        self.processor = processor
        self.device = device
        self.dtype = dtype
        self.patch_size = int(getattr(ip, "patch_size", 14))
        self.merge_size = int(getattr(ip, "merge_size", 2))
        self.temporal_patch_size = int(getattr(ip, "temporal_patch_size", 2))
        mean = getattr(ip, "image_mean", [0.48145466, 0.4578275, 0.40821073])
        std = getattr(ip, "image_std", [0.26862954, 0.26130258, 0.27577711])
        self.mean = torch.tensor(mean, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=device, dtype=torch.float32).view(1, 3, 1, 1)
        self.grid_thw = torch.tensor(
            [[1, CANVAS_H // self.patch_size, CANVAS_W // self.patch_size]],
            device=device,
            dtype=torch.long,
        )
        self.use_gpu_fastpath = False
        self._verify_against_hf()

    def _verify_against_hf(self) -> None:
        rng = np.random.default_rng(SEED)
        test_rgb = rng.integers(0, 256, size=(CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
        hf_pv = self.processor.image_processor(
            images=[Image.fromarray(test_rgb)], return_tensors="pt"
        )["pixel_values"].to(device=self.device, dtype=torch.float32)
        gpu_pv = self._gpu_patchify_f32(test_rgb)
        max_diff = float((hf_pv - gpu_pv).abs().max().item())
        print(f"[stream01_gpu] GPU patchifier parity check max_abs_diff = {max_diff:.7f}", flush=True)
        self.use_gpu_fastpath = (hf_pv.shape == gpu_pv.shape) and (max_diff < 1e-4)

    def _gpu_patchify_f32(self, rgb_u8: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(rgb_u8).to(device=self.device, dtype=torch.float32)  # [H, W, 3]
        x = x.permute(2, 0, 1).unsqueeze(0) / 255.0  # [1, 3, H, W]
        x = (x - self.mean) / self.std
        # Duplicate across temporal_patch_size = 2 -> [2, 3, H, W]
        patches = x.repeat(self.temporal_patch_size, 1, 1, 1)
        gh = CANVAS_H // (self.patch_size * self.merge_size)
        gw = CANVAS_W // (self.patch_size * self.merge_size)
        m = self.merge_size
        p = self.patch_size
        t = self.temporal_patch_size
        patches = patches.view(1, t, 3, gh, m, p, gw, m, p)
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).contiguous()
        return patches.view(gh * gw * m * m, 3 * t * p * p)

    @torch.no_grad()
    def patchify(self, rgb_u8: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        if self.use_gpu_fastpath:
            pv = self._gpu_patchify_f32(rgb_u8).to(dtype=self.dtype)
            return pv, self.grid_thw
        out = self.processor.image_processor(
            images=[Image.fromarray(rgb_u8)], return_tensors="pt"
        )
        return (
            out["pixel_values"].to(device=self.device, dtype=self.dtype),
            out["image_grid_thw"].to(device=self.device, dtype=torch.long),
        )


def build_prefix_and_suffix_ids(
    tok: Any,
    item: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build identical `prefix_ids` (ending `<|vision_start|>`), `suffix_ids` (starting `<|vision_end|>`),
    and `vis_end_only_ids` for streaming append so all arms share 100% identical prompt semantics.
    """
    prefix_str = (
        "<|im_start|>system\nYou are a precise desktop GUI grounding and action agent.<|im_end|>\n"
        "<|im_start|>user\n<|vision_start|>"
    )
    if item["cohort"] == "G":
        query_body = (
            f"\nScreen resolution: {CANVAS_W}x{CANVAS_H} pixels. "
            f"History: {item['compact_history_tape']}\n"
            f'Locate the target UI element for "{item["instruction"]}" and output ONLY one line: CLICK(x, y)'
        )
    else:
        query_body = (
            f"\nScreen resolution: {CANVAS_W}x{CANVAS_H} pixels. "
            f"History: {item['compact_history_tape']}\n"
            f"Task goal: {item['instruction']}\n"
            "Predict the next GUI action on the current screen using exact pixel coordinates (x, y) "
            'as ONLY one line: CLICK(x, y) or TYPE(x, y, "text") or SELECT(x, y, "option")'
        )
    suffix_str = f"<|vision_end|>{query_body}<|im_end|>\n<|im_start|>assistant\n"

    prefix_ids = torch.tensor(
        tok.encode(prefix_str, add_special_tokens=False), device=device, dtype=torch.long
    ).unsqueeze(0)
    suffix_ids = torch.tensor(
        tok.encode(suffix_str, add_special_tokens=False), device=device, dtype=torch.long
    ).unsqueeze(0)
    query_only_ids = torch.tensor(
        tok.encode(f"{query_body}<|im_end|>\n<|im_start|>assistant\n", add_special_tokens=False),
        device=device,
        dtype=torch.long,
    ).unsqueeze(0)
    return prefix_ids, suffix_ids, query_only_ids


@torch.no_grad()
def greedy_decode_from_embeds(
    model: Any,
    inputs_embeds: torch.Tensor,
    position_ids_3d: torch.Tensor,
    stop_token_ids: set[int],
    max_new_tokens: int,
    past_key_values: DynamicCache | None = None,
) -> dict[str, Any]:
    """Run LLM prefill on `inputs_embeds` + greedy autoregressive decode (`T = 0.0`), timing prefill vs decode."""
    device = inputs_embeds.device
    lm = model.model.language_model
    cache = past_key_values if past_key_values is not None else DynamicCache(config=lm.config)

    past_len = int(cache.get_seq_length())
    q_len = int(inputs_embeds.shape[1])
    attn_1d = torch.ones((1, past_len + q_len), device=device, dtype=torch.long)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_pf0 = time.perf_counter()

    out = lm(
        input_ids=None,
        position_ids=position_ids_3d,
        attention_mask=attn_1d,
        past_key_values=cache,
        inputs_embeds=inputs_embeds,
        use_cache=True,
    )
    next_logits = model.lm_head(out.last_hidden_state[:, -1:, :])
    next_tok = int(torch.argmax(next_logits[0, -1, :]).item())

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_pf1 = time.perf_counter()

    generated: list[int] = [next_tok]
    next_pos = int(position_ids_3d.max().item()) + 1

    while len(generated) < max_new_tokens and next_tok not in stop_token_ids:
        step_inp = torch.tensor([[next_tok]], device=device, dtype=torch.long)
        step_pos = torch.full((3, 1, 1), next_pos, device=device, dtype=torch.long)
        cur_kv = int(cache.get_seq_length())
        step_attn = torch.ones((1, cur_kv + 1), device=device, dtype=torch.long)
        out_s = lm(
            input_ids=step_inp,
            position_ids=step_pos,
            attention_mask=step_attn,
            past_key_values=cache,
            use_cache=True,
        )
        next_pos += 1
        next_logits = model.lm_head(out_s.last_hidden_state[:, -1:, :])
        next_tok = int(torch.argmax(next_logits[0, -1, :]).item())
        generated.append(next_tok)

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_dec1 = time.perf_counter()

    return {
        "gen_token_ids": generated,
        "prefill_tokens": q_len,
        "peak_kv_tokens": int(cache.get_seq_length()),
        "prefill_ms": (t_pf1 - t_pf0) * 1000.0,
        "decode_ms": (t_dec1 - t_pf1) * 1000.0,
    }


@torch.no_grad()
def evaluate_single_stream_on_arm(
    arm_name: str,
    item: dict[str, Any],
    compiled_stream: dict[str, Any],
    model: Any,
    tok: Any,
    patchifier: FastQwen25VLPatchifier,
    stop_token_ids: set[int],
) -> dict[str, Any]:
    """Run one 6-frame `10 FPS` micro-stream `[F_1..F_6]` under `arm_name` with synchronized GPU timers."""
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    embed_fn = model.model.get_input_embeddings()
    lm = model.model.language_model

    max_new_toks = 16 if item["cohort"] == "G" else 24
    prefix_ids, suffix_ids, query_only_ids = build_prefix_and_suffix_ids(tok, item, device)
    p_vis = int(prefix_ids.shape[1])
    l_suf = int(suffix_ids.shape[1])

    f0 = compiled_stream["init_frame"]
    frames_6 = compiled_stream["frames"]

    # Pre-initialize `t = 0` baseline state (`F_0`) prior to the 6-frame micro-stream timer
    reg: SpatialKVRegister | None = None
    arm0_cache: DynamicCache | None = None
    arm0_next_pos: int = 0
    vis_start_id = int(model.config.vision_start_token_id)
    vis_end_id = int(model.config.vision_end_token_id)
    img_tok_id = int(model.config.image_token_id)

    # Single-frame template `position_ids` (`[3, 1, p_vis + N_vis + l_suf]`) used by Arm 2 & Arm 4_fullframe
    pv0, thw0 = patchifier.patchify(f0["rgb"])
    vis_pad_ids = torch.full((1, N_VIS), img_tok_id, device=device, dtype=torch.long)
    single_full_ids = torch.cat([prefix_ids, vis_pad_ids, suffix_ids], dim=1)
    single_mm_type = torch.zeros_like(single_full_ids, dtype=torch.int32)
    single_mm_type[single_full_ids == img_tok_id] = 1
    single_pos_3d = model.model.compute_3d_position_ids(
        input_ids=single_full_ids,
        image_grid_thw=thw0,
        video_grid_thw=None,
        second_per_grid_ts=None,
        inputs_embeds=embed_fn(single_full_ids),
        attention_mask=torch.ones_like(single_full_ids),
        past_key_values=None,
        mm_token_type_ids=single_mm_type,
    )
    if single_pos_3d.shape[0] == 4:
        single_pos_3d = single_pos_3d[1:]

    if arm_name in ("Arm_3", "Arm_4"):
        vis0 = extract_image_embeds(model, pv0, thw0)
        reg = SpatialKVRegister()
        reg.init_register(
            model=model,
            prefix_ids=prefix_ids,
            vis_embeds_0=vis0,
            image_grid_thw=thw0,
            init_rgb=f0["rgb"],
            init_dom_hash=f0["dom_interactive_hash"],
        )
    elif arm_name == "Arm_0":
        # Initialize growing multi-frame stream cache with `[prefix_ids (<|vision_start|>), F_0 (720), <|vision_end|>]`
        vis0 = extract_image_embeds(model, pv0, thw0)
        ve_tok = torch.tensor([[vis_end_id]], device=device, dtype=torch.long)
        f0_ids = torch.cat([prefix_ids, vis_pad_ids, ve_tok], dim=1)
        f0_embeds = torch.cat(
            [embed_fn(prefix_ids).to(dtype), vis0.unsqueeze(0), embed_fn(ve_tok).to(dtype)],
            dim=1,
        )
        f0_mm = torch.zeros_like(f0_ids, dtype=torch.int32)
        f0_mm[f0_ids == img_tok_id] = 1
        f0_pos = model.model.compute_3d_position_ids(
            input_ids=f0_ids,
            image_grid_thw=thw0,
            video_grid_thw=None,
            second_per_grid_ts=None,
            inputs_embeds=f0_embeds,
            attention_mask=torch.ones_like(f0_ids),
            past_key_values=None,
            mm_token_type_ids=f0_mm,
        )
        if f0_pos.shape[0] == 4:
            f0_pos = f0_pos[1:]
        arm0_cache = DynamicCache(config=lm.config)
        _ = lm(
            input_ids=None,
            position_ids=f0_pos,
            attention_mask=torch.ones((1, f0_embeds.shape[1]), device=device, dtype=torch.long),
            past_key_values=arm0_cache,
            inputs_embeds=f0_embeds,
            use_cache=True,
        )
        arm0_next_pos = int(f0_pos.max().item()) + 1

    ref_rgb = f0["rgb"]
    ref_dom_hash = f0["dom_interactive_hash"]

    n_nu0 = 0
    n_nu1 = 0
    n_false_wakeups = 0
    n_missed_transitions = 0
    total_prefill_tokens = 0
    peak_kv_tokens = int(
        reg.cache.get_seq_length()
        if (reg is not None and reg.cache is not None)
        else (arm0_cache.get_seq_length() if arm0_cache is not None else 0)
    )
    vit_ms_sum = 0.0
    llm_prefill_ms_sum = 0.0
    llm_decode_ms_sum = 0.0

    f5_pred_text = ""
    post_transition_pred_text = ""
    per_frame_trace: list[dict[str, Any]] = []

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_step_start = time.perf_counter()

    for fr in frames_6:
        f_idx = int(fr["frame_idx"])
        nu_gt = int(fr["ground_truth_nu_t"])
        if nu_gt == 0:
            n_nu0 += 1
        else:
            n_nu1 += 1

        # 1. Wakeup Gate Decision
        if arm_name == "Arm_0":
            woke = True
            dirty_idx = list(range(N_VIS))
            dirty_frac = 1.0
            gate_reason = "uncompressed_dense_stream"
        elif arm_name in ("Arm_1", "Arm_2", "Arm_3"):
            cur_ref_rgb = reg.registered_rgb if (reg is not None and reg.registered_rgb is not None) else ref_rgb
            gp = gate_pixel_diff(cur_ref_rgb, fr["rgb"])
            woke = gp["wake"]
            dirty_idx = gp["dirty_indices"]
            dirty_frac = gp["halo_dirty_frac"]
            gate_reason = gp["reason"]
        elif arm_name in ("Arm_4", "Arm_4_fullframe"):
            cur_ref_rgb = reg.registered_rgb if (reg is not None and reg.registered_rgb is not None) else ref_rgb
            cur_ref_dom = reg.registered_dom_hash if reg is not None else ref_dom_hash
            gi = gate_innovation(
                ref_rgb=cur_ref_rgb,
                curr_rgb=fr["rgb"],
                ref_dom_hash=cur_ref_dom,
                curr_dom_hash=fr["dom_interactive_hash"],
                commanded_cursor_bbox=fr["commanded_cursor_bbox"],
            )
            woke = gi["wake"]
            dirty_idx = gi["dirty_indices"]
            dirty_frac = gi["halo_dirty_frac"]
            gate_reason = gi["reason"]
        else:
            raise ValueError(f"Unknown arm {arm_name}")

        if woke and nu_gt == 0:
            n_false_wakeups += 1
        if (not woke) and nu_gt == 1:
            n_missed_transitions += 1

        if not woke:
            per_frame_trace.append(
                {
                    "frame_idx": f_idx,
                    "role": fr["role"],
                    "nu_t": nu_gt,
                    "woke": False,
                    "reason": gate_reason,
                    "dirty_frac": 0.0,
                    "prefill_tokens": 0,
                    "pred_text": "",
                }
            )
            continue

        # 2. Woken Frame: Run ViT Feature Extraction
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t_v0 = time.perf_counter()
        pv_t, thw_t = patchifier.patchify(fr["rgb"])
        vis_t = extract_image_embeds(model, pv_t, thw_t)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        vit_ms_sum += (time.perf_counter() - t_v0) * 1000.0

        # 3. Arm-Specific LLM Prefill / KV Update + Greedy Action Decoding
        frame_pf_toks = 0
        staleness_reset = False

        if arm_name == "Arm_0":
            assert arm0_cache is not None
            # Append `<|vision_start|> [720 vis_t] <|vision_end|>` permanently into growing O(T) stream cache!
            vs_e = embed_fn(torch.tensor([[vis_start_id]], device=device, dtype=torch.long)).to(dtype)
            ve_e = embed_fn(torch.tensor([[vis_end_id]], device=device, dtype=torch.long)).to(dtype)
            frame_embeds = torch.cat([vs_e, vis_t.unsqueeze(0), ve_e], dim=1)  # 722 tokens

            # Build exact 3D mRoPE IDs starting at `arm0_next_pos` (`1` vs + `20x36` grid + `1` ve)
            pos_vs = torch.full((3, 1, 1), arm0_next_pos, device=device, dtype=torch.long)
            t_vis = arm0_next_pos + 1
            rows_h = torch.arange(GRID_H, device=device, dtype=torch.long).repeat_interleave(GRID_W) + t_vis
            cols_w = torch.arange(GRID_W, device=device, dtype=torch.long).repeat(GRID_H) + t_vis
            t_plane = torch.full((GRID_H * GRID_W,), t_vis, device=device, dtype=torch.long)
            pos_grid = torch.stack([t_plane, rows_h, cols_w], dim=0).unsqueeze(1)  # [3, 1, 720]
            t_ve = t_vis + max(GRID_H, GRID_W)
            pos_ve = torch.full((3, 1, 1), t_ve, device=device, dtype=torch.long)
            frame_pos_3d = torch.cat([pos_vs, pos_grid, pos_ve], dim=2)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_ap0 = time.perf_counter()
            past_before = int(arm0_cache.get_seq_length())
            _ = lm(
                input_ids=None,
                position_ids=frame_pos_3d,
                attention_mask=torch.ones((1, past_before + frame_embeds.shape[1]), device=device, dtype=torch.long),
                past_key_values=arm0_cache,
                inputs_embeds=frame_embeds,
                use_cache=True,
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            llm_prefill_ms_sum += (time.perf_counter() - t_ap0) * 1000.0

            saved_stream_len = int(arm0_cache.get_seq_length())
            arm0_next_pos = t_ve + 1

            # Query current action against full accumulated multi-frame KV cache, then crop back to `saved_stream_len`
            q_embeds = embed_fn(query_only_ids).to(dtype)
            q_len = int(q_embeds.shape[1])
            q_pos_1d = torch.arange(q_len, device=device, dtype=torch.long) + arm0_next_pos
            q_pos_3d = q_pos_1d.view(1, 1, q_len).expand(3, 1, q_len)

            dec = greedy_decode_from_embeds(
                model=model,
                inputs_embeds=q_embeds,
                position_ids_3d=q_pos_3d,
                stop_token_ids=stop_token_ids,
                max_new_tokens=max_new_toks,
                past_key_values=arm0_cache,
            )
            llm_prefill_ms_sum += dec["prefill_ms"]
            llm_decode_ms_sum += dec["decode_ms"]
            frame_pf_toks = int(frame_embeds.shape[1]) + q_len
            peak_kv_tokens = max(peak_kv_tokens, dec["peak_kv_tokens"])
            crop_dynamic_cache(arm0_cache, saved_stream_len)
            gen_ids = dec["gen_token_ids"]

        elif arm_name == "Arm_1":
            pack = build_arm1_collapsed_pack(
                model=model,
                prefix_ids=prefix_ids,
                vis_embeds_t=vis_t,
                dirty_indices=dirty_idx,
                suffix_ids=suffix_ids,
            )
            dec = greedy_decode_from_embeds(
                model=model,
                inputs_embeds=pack["inputs_embeds"],
                position_ids_3d=pack["position_ids"],
                stop_token_ids=stop_token_ids,
                max_new_tokens=max_new_toks,
                past_key_values=None,
            )
            llm_prefill_ms_sum += dec["prefill_ms"]
            llm_decode_ms_sum += dec["decode_ms"]
            frame_pf_toks = pack["n_prefill_tokens"]
            peak_kv_tokens = max(peak_kv_tokens, dec["peak_kv_tokens"])
            gen_ids = dec["gen_token_ids"]
            ref_rgb = fr["rgb"]
            ref_dom_hash = fr["dom_interactive_hash"]

        elif arm_name in ("Arm_2", "Arm_4_fullframe"):
            # Fresh O(1) full-frame prefill (`p_vis + 720 + l_suf`), discarding prior KV cache
            full_embeds = torch.cat(
                [embed_fn(prefix_ids).to(dtype), vis_t.unsqueeze(0), embed_fn(suffix_ids).to(dtype)],
                dim=1,
            )
            dec = greedy_decode_from_embeds(
                model=model,
                inputs_embeds=full_embeds,
                position_ids_3d=single_pos_3d,
                stop_token_ids=stop_token_ids,
                max_new_tokens=max_new_toks,
                past_key_values=None,
            )
            llm_prefill_ms_sum += dec["prefill_ms"]
            llm_decode_ms_sum += dec["decode_ms"]
            frame_pf_toks = int(full_embeds.shape[1])
            peak_kv_tokens = max(peak_kv_tokens, dec["peak_kv_tokens"])
            gen_ids = dec["gen_token_ids"]
            ref_rgb = fr["rgb"]
            ref_dom_hash = fr["dom_interactive_hash"]

        elif arm_name in ("Arm_3", "Arm_4"):
            assert reg is not None
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t_sc0 = time.perf_counter()
            upd = reg.update_dirty_slots(
                model=model,
                vis_embeds_t=vis_t,
                dirty_indices=dirty_idx,
                new_rgb=fr["rgb"],
                new_dom_hash=fr["dom_interactive_hash"],
            )
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            scatter_ms = (time.perf_counter() - t_sc0) * 1000.0
            staleness_reset = bool(upd["staleness_reset"])

            # Suffix prefill + greedy decode against the O(1) `[0 : L_reg]` register
            assert reg.cache is not None
            crop_dynamic_cache(reg.cache, reg.l_reg)
            suf_embeds = embed_fn(suffix_ids).to(dtype)
            suf_pos_1d = torch.arange(l_suf, device=device, dtype=torch.long) + reg.t_after_vis
            suf_pos_3d = suf_pos_1d.view(1, 1, l_suf).expand(3, 1, l_suf)

            dec = greedy_decode_from_embeds(
                model=model,
                inputs_embeds=suf_embeds,
                position_ids_3d=suf_pos_3d,
                stop_token_ids=stop_token_ids,
                max_new_tokens=max_new_toks,
                past_key_values=reg.cache,
            )
            crop_dynamic_cache(reg.cache, reg.l_reg)
            llm_prefill_ms_sum += scatter_ms + dec["prefill_ms"]
            llm_decode_ms_sum += dec["decode_ms"]
            frame_pf_toks = int(upd["llm_tokens_processed"]) + l_suf
            peak_kv_tokens = max(peak_kv_tokens, dec["peak_kv_tokens"])
            gen_ids = dec["gen_token_ids"]
        else:
            raise ValueError(arm_name)

        total_prefill_tokens += frame_pf_toks
        clean_gen = [tid for tid in gen_ids if tid not in stop_token_ids]
        pred_txt = tok.decode(clean_gen, skip_special_tokens=True).strip()

        if f_idx == 5:
            f5_pred_text = pred_txt
        if f_idx >= 5 and pred_txt:
            if not f5_pred_text:
                post_transition_pred_text = pred_txt

        per_frame_trace.append(
            {
                "frame_idx": f_idx,
                "role": fr["role"],
                "nu_t": nu_gt,
                "woke": True,
                "reason": gate_reason,
                "dirty_frac": dirty_frac,
                "staleness_reset": staleness_reset,
                "prefill_tokens": frame_pf_toks,
                "pred_text": pred_txt,
            }
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    total_step_ms = (time.perf_counter() - t_step_start) * 1000.0

    # Evaluate prediction emitted on the causal transition frame F_5 (or F_6 if F_5 missed; automatic miss if neither woke)
    eval_text = f5_pred_text if f5_pred_text else post_transition_pred_text
    parsed = parse_gui_action_output(eval_text) if eval_text else {
        "parsed_ok": False,
        "op": "NONE",
        "x": -1.0,
        "y": -1.0,
        "value": "",
    }
    g_score = score_click_grounding(parsed["x"], parsed["y"], item["gold_bbox_xyxy"])
    op_f1 = (
        score_operation_f1(parsed["op"], parsed["value"], item["gold_op"], item["gold_value"])
        if item["cohort"] == "M"
        else 1.0
    )

    return {
        "item_id": item["item_id"],
        "cohort": item["cohort"],
        "is_localized_update": bool(item["is_localized_update"]),
        "f5_halo_dirty_frac": float(item["f5_halo_dirty_frac"]),
        "gold_bbox_xyxy": item["gold_bbox_xyxy"],
        "gold_op": item["gold_op"],
        "gold_value": item["gold_value"],
        "pred_raw_text": eval_text,
        "pred_op": parsed["op"],
        "pred_x": parsed["x"],
        "pred_y": parsed["y"],
        "pred_value": parsed["value"],
        "hit": g_score["hit"],
        "l2_error_px": g_score["l2_error_px"],
        "op_f1": op_f1,
        "n_nu0_frames": n_nu0,
        "n_nu1_frames": n_nu1,
        "n_false_wakeups": n_false_wakeups,
        "n_missed_transitions": n_missed_transitions,
        "llm_prefill_tokens_step": total_prefill_tokens,
        "peak_kv_tokens": peak_kv_tokens,
        "gpu_latency_ms_step": round(total_step_ms, 3),
        "vit_ms_step": round(vit_ms_sum, 3),
        "llm_prefill_ms_step": round(llm_prefill_ms_sum, 3),
        "llm_decode_ms_step": round(llm_decode_ms_sum, 3),
        "per_frame_trace": per_frame_trace,
    }


def select_4_decoded_stream_traces(
    all_items: list[dict[str, Any]],
    records_by_arm: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used: set[str] = set()

    def _pack(idx: int, category: str) -> dict[str, Any]:
        it = all_items[idx]
        used.add(it["item_id"])
        arms_view: dict[str, Any] = {}
        for a in ARM_ORDER:
            r = records_by_arm[a][idx]
            arms_view[a] = {
                "hit": r["hit"],
                "l2_error_px": r["l2_error_px"],
                "op_f1": r["op_f1"],
                "pred_raw_text": r["pred_raw_text"],
                "pred_xy": [r["pred_x"], r["pred_y"]],
                "pred_op": r["pred_op"],
                "pred_value": r["pred_value"],
                "false_wakeups": r["n_false_wakeups"],
                "missed_transitions": r["n_missed_transitions"],
                "llm_prefill_tokens_step": r["llm_prefill_tokens_step"],
                "peak_kv_tokens": r["peak_kv_tokens"],
                "gpu_latency_ms_step": r["gpu_latency_ms_step"],
                "per_frame_trace": r["per_frame_trace"],
            }
        return {
            "trace_category": category,
            "item_id": it["item_id"],
            "cohort": it["cohort"],
            "benchmark": it["benchmark"],
            "instruction": it["instruction"],
            "compact_history_tape": it["compact_history_tape"],
            "gold_bbox_xyxy": it["gold_bbox_xyxy"],
            "gold_op": it["gold_op"],
            "gold_value": it["gold_value"],
            "f5_halo_dirty_frac": it["f5_halo_dirty_frac"],
            "is_localized_update": it["is_localized_update"],
            "arms": arms_view,
        }

    # 1. Cohort G localized icon/text grounding where Arm 4 hits bbox, Arm 1 fails (1D coordinate collapse), and Arm 4 cuts tokens >5x
    for i, it in enumerate(all_items):
        if it["cohort"] == "G" and it["is_localized_update"]:
            if records_by_arm["Arm_4"][i]["hit"] == 1 and records_by_arm["Arm_1"][i]["hit"] == 0:
                selected.append(_pack(i, "1_CohortG_ScreenSpot_2D_mRoPE_Register_Hit_vs_Arm1_1D_Collapse"))
                break

    # 2. Cohort M Mind2Web multi-step transition where Arm 4 hits bbox + Operation F1 == 1.0 with 0 false wakeups
    for i, it in enumerate(all_items):
        if it["item_id"] in used or it["cohort"] != "M":
            continue
        r4 = records_by_arm["Arm_4"][i]
        if r4["hit"] == 1 and r4["op_f1"] >= 0.99 and r4["n_false_wakeups"] == 0:
            selected.append(_pack(i, "2_CohortM_Mind2Web_Innovation_Gate_Zero_Clutter_Wakeup_Hit"))
            break

    # 3. Diagnostic trace comparing Arm 3 (6/6 pixel-diff wakeups + staleness reset) vs Arm 4 (1/6 innovation wakeup)
    for i, it in enumerate(all_items):
        if it["item_id"] in used:
            continue
        if records_by_arm["Arm_4"][i]["hit"] != records_by_arm["Arm_0"][i]["hit"] or (
            it["is_localized_update"] and records_by_arm["Arm_4"][i]["hit"] == 1
        ):
            selected.append(_pack(i, "3_Arm3_Staleness_Cycle_vs_Arm4_Single_Hop_KV_Scatter"))
            break

    # 4. Cohort M TYPE/SELECT operation or challenging KV-drift / missed-transition boundary case
    for i, it in enumerate(all_items):
        if it["item_id"] in used:
            continue
        if it["cohort"] == "M" and (
            it["gold_op"] in ("TYPE", "SELECT") or records_by_arm["Arm_4"][i]["n_missed_transitions"] > 0
        ):
            selected.append(_pack(i, "4_CohortM_Structured_Action_or_Boundary_Case"))
            break

    for i, it in enumerate(all_items):
        if len(selected) >= 4:
            break
        if it["item_id"] not in used:
            selected.append(_pack(i, f"Additional_Trace_{len(selected)+1}"))

    return selected[:4]


def render_report_md(results: dict[str, Any]) -> str:
    arms = results["arm_summaries"]
    v = results["stage_c_verdict"]

    labels = [
        ("Arm_0", "Arm 0 (Dense Stream Append, O(T))"),
        ("Arm_1", "Arm 1 (1D Collapsed Dirty-Patch Pack)"),
        ("Arm_2", "Arm 2 (PixelDiff + O(1) Full Overwrite)"),
        ("Arm_3", "Arm 3 (PixelDiff + 2D mRoPE KV Scatter)"),
        ("Arm_4", "Arm 4 (Innovation nu_t + 2D mRoPE KV Scatter)"),
        ("Arm_4_fullframe", "Arm 4_fullframe (Innovation nu_t + Full Overwrite)"),
    ]

    lines = [
        "# Exp STREAM-01 — 2D `mRoPE` Spatial KV Register & Innovation-Gated Wakeup (`Qwen2.5-VL-7B-Instruct`)",
        "",
        f"- **Primary Pre-Registered Verdict**: **`{v['primary_verdict']}`**",
        f"- **VLM & Canvas**: `{results['model_id']}` (`bfloat16`, greedy `T=0.0`, `{CANVAS_W}x{CANVAS_H}` -> `{GRID_W}x{GRID_H}={N_VIS}` merged `28x28` visual KV slots)",
        f"- **Workload**: `160` 6-frame `10 FPS` micro-streams = `960` desktop frames (`80` Cohort G `ScreenSpot-v2` + `80` Cohort M `Multimodal-Mind2Web`)",
        "",
        "## 1. Combined + Per-Cohort Grounding Accuracy & Systems Efficiency Table",
        "",
        "| Arm | Combined Click Acc (`N=160`) | Cohort G Acc / Med L2 (`N=80`) | Cohort M Hit / Op-F1 (`N=80`) | False Wakeup (`nu=0`) | Missed (`nu=1`) | Prefill Tok / Step | Peak KV Tok | GPU Latency (`ms/step`) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for key, label in labels:
        s = arms[key]
        c = s["combined_160"]
        g = s["cohort_g_screenspot_80"]
        m = s["cohort_m_mind2web_80"]
        ca = c["click_grounding_acc"]
        ga = g["click_grounding_acc"]
        gl2 = g["pixel_l2_error"]["median"]
        ma = m["click_grounding_acc"]
        mf1 = m["operation_f1"]["mean"]
        lines.append(
            f"| **{label}** | **`{ca['mean']*100:.2f}%`** [`{ca['ci95_low']*100:.1f}%, {ca['ci95_high']*100:.1f}%`] | "
            f"`{ga['mean']*100:.1f}%` / `{gl2:.1f}px` | `{ma['mean']*100:.1f}%` / `{mf1*100:.1f}%` | "
            f"`{c['false_wakeup_rate_nu0']*100:.1f}%` | `{c['missed_transition_rate_nu1']*100:.1f}%` | "
            f"`{c['llm_prefill_tokens_per_step']['mean']:.1f}` | `{c['peak_kv_cache_tokens_max']:,}` | "
            f"`{c['gpu_latency_ms_per_step']['mean']:.1f} ms` |"
        )

    kg1 = v["kill_gate_1_kv_drift_grounding"]
    cp1 = v["coordinate_preservation_vs_arm1"]
    mac = v["macro_efficiency_and_wakeup_gate"]
    kg2 = v["kill_gate_2_inplace_kv_vs_arm4_fullframe_on_localized_updates"]

    lines.extend(
        [
            "",
            "## 2. Localized UI Update Isolation (`|D|/N_vis <= 0.45`, `Arm 4` vs `Arm 4_fullframe`)",
            "",
            f"- **Qualifying Localized Steps**: `{kg2['n_localized_steps']}/160`",
            f"- **`Arm 4` vs `Arm 4_fullframe` Localized Prefill Tokens**: `{kg2['localized_arm4_prefill_tokens']}` vs `{kg2['localized_arm4_fullframe_prefill_tokens']}` (**`{kg2['localized_prefill_token_reduction_vs_4ff']:.2f}x`** reduction; gate `>= 1.40x`)",
            f"- **`Arm 4` vs `Arm 4_fullframe` Localized End-to-End GPU Latency**: `{kg2['localized_arm4_latency_ms']} ms` vs `{kg2['localized_arm4_fullframe_latency_ms']} ms` (**`{kg2['localized_gpu_latency_speedup_vs_4ff']:.2f}x`** speedup; gate `>= 1.25x`)",
            "",
            "## 3. Pre-Registered Stage C Falsification Gate Evaluation",
            "",
            f"- **Kill Gate 1 (2D KV Drift Grounding Drop `<= 2.5%`)**: **`{'PASS' if kg1['passed_accuracy_preservation'] else 'FAIL'}`** — `Arm 4` (`{kg1['arm4_combined_acc']*100:.2f}%`) vs `max(Arm 0={kg1['arm0_combined_acc']*100:.2f}%, Arm 2={kg1['arm2_combined_acc']*100:.2f}%)` drop = **`{kg1['max_drop_vs_arm0_or_arm2']*100:+.2f}%`**.",
            f"- **2D `mRoPE` Preservation (`Arm 4 - Arm 1 >= +15.0%`)**: **`{'PASS' if cp1['passed_15pct_lift'] else 'FAIL'}`** — `Arm 4` minus `Arm 1` (`{cp1['arm1_combined_acc']*100:.2f}%`) = **`{cp1['arm4_minus_arm1']*100:+.2f}%`**.",
            f"- **Macro $S_0 T$ Token & Wakeup Gate (`>=5.0x` vs `Arm 0`, `>=2.0x` vs `Arm 2`, `<=10%` FW)**: **`{'PASS' if mac['passed'] else 'FAIL'}`** — `{mac['prefill_token_reduction_vs_arm0']:.2f}x` vs `Arm 0`, `{mac['prefill_token_reduction_vs_arm2']:.2f}x` vs `Arm 2`, false wakeup = `{mac['arm4_false_wakeup_rate']*100:.2f}%`.",
            f"- **Kill Gate 2 (Occam's Razor In-Place KV vs `Arm 4_fullframe`: `>=1.40x` tok & `>=1.25x` latency)**: **`{'PASS' if kg2['passed_inplace_kv_justification'] else 'FAIL'}`**.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    t_start = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    bundle = torch.load(args.bundle, weights_only=False)
    cohort_g: list[dict[str, Any]] = bundle["cohort_g"]
    cohort_m: list[dict[str, Any]] = bundle["cohort_m"]
    all_items: list[dict[str, Any]] = cohort_g + cohort_m
    assert len(cohort_g) == 80 and len(cohort_m) == 80

    model_id = str(bundle.get("model_id", "Qwen/Qwen2.5-VL-7B-Instruct"))
    print(f"[stream01_gpu] Loading processor & `{model_id}` in bfloat16 (sdpa)...", flush=True)
    processor = AutoProcessor.from_pretrained(model_id)
    tok = processor.tokenizer
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    )
    model.eval()

    device = next(model.parameters()).device
    patchifier = FastQwen25VLPatchifier(processor=processor, device=device, dtype=torch.bfloat16)

    stop_ids: set[int] = {int(tok.eos_token_id)}
    for st_tok in ("<|im_end|>", "<|endoftext|>", "\n"):
        tid = tok.convert_tokens_to_ids(st_tok)
        if isinstance(tid, int) and tid >= 0:
            stop_ids.add(int(tid))
    nl_ids = tok.encode("\n", add_special_tokens=False)
    if len(nl_ids) == 1:
        stop_ids.add(int(nl_ids[0]))

    print(
        f"[stream01_gpu] Model ready in {time.time() - t_start:.1f}s | "
        f"VRAM={torch.cuda.memory_allocated() / (1024**3):.2f} GiB | Running CUDA warmup...",
        flush=True,
    )

    # CUDA kernel warmup across all 6 arms on item 0 before benchmark timing
    warm_prev = decode_png_bytes(all_items[0]["screen_prev_png"])
    warm_curr = decode_png_bytes(all_items[0]["screen_curr_png"])
    warm_comp = compile_six_frame_microstream(
        warm_prev,
        warm_curr,
        tuple(all_items[0]["cursor_start_xy"]),
        tuple(all_items[0]["cursor_cmd_xy"]),
        all_items[0]["dom_hash_prev"],
        all_items[0]["dom_hash_curr"],
        int(all_items[0]["stream_seed"]),
    )
    for w_arm in ARM_ORDER:
        _ = evaluate_single_stream_on_arm(w_arm, all_items[0], warm_comp, model, tok, patchifier, stop_ids)
    torch.cuda.empty_cache()
    print("[stream01_gpu] Warmup complete. Starting 160-stream x 6-arm evaluation...", flush=True)

    records_by_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in ARM_ORDER}

    # Evaluate stream-by-stream across all 6 arms so each stream is compiled once in RAM and GPU thermal state is interleaved evenly across arms!
    t_eval0 = time.perf_counter()
    for idx, it in enumerate(all_items):
        prev_rgb = decode_png_bytes(it["screen_prev_png"])
        curr_rgb = decode_png_bytes(it["screen_curr_png"])
        comp = compile_six_frame_microstream(
            screen_prev_rgb=prev_rgb,
            screen_curr_rgb=curr_rgb,
            cursor_start_xy=tuple(it["cursor_start_xy"]),
            cursor_cmd_xy=tuple(it["cursor_cmd_xy"]),
            dom_hash_prev=it["dom_hash_prev"],
            dom_hash_curr=it["dom_hash_curr"],
            stream_seed=int(it["stream_seed"]),
        )
        for arm_name in ARM_ORDER:
            rec = evaluate_single_stream_on_arm(
                arm_name=arm_name,
                item=it,
                compiled_stream=comp,
                model=model,
                tok=tok,
                patchifier=patchifier,
                stop_token_ids=stop_ids,
            )
            records_by_arm[arm_name].append(rec)

        if (idx + 1) % 20 == 0 or (idx + 1) == len(all_items):
            el = time.perf_counter() - t_eval0
            a0_acc = np.mean([r["hit"] for r in records_by_arm["Arm_0"]]) * 100.0
            a1_acc = np.mean([r["hit"] for r in records_by_arm["Arm_1"]]) * 100.0
            a4_acc = np.mean([r["hit"] for r in records_by_arm["Arm_4"]]) * 100.0
            a4_ms = np.mean([r["gpu_latency_ms_step"] for r in records_by_arm["Arm_4"]])
            a4ff_ms = np.mean([r["gpu_latency_ms_step"] for r in records_by_arm["Arm_4_fullframe"]])
            print(
                f"[stream01_gpu] Progress {idx + 1}/160 ({el:.1f}s) | "
                f"Hit Acc: Arm0={a0_acc:.1f}%, Arm1={a1_acc:.1f}%, Arm4={a4_acc:.1f}% | "
                f"Lat: Arm4={a4_ms:.1f}ms vs Arm4_ff={a4ff_ms:.1f}ms",
                flush=True,
            )

    arm_summaries = {a: summarize_stream_arm(records_by_arm[a], seed=SEED) for a in ARM_ORDER}
    verdict = evaluate_stage_c_stream_verdict(arm_summaries)

    # Export per_step_metrics.csv across all 160 items
    csv_cols = [
        "item_id",
        "cohort",
        "is_localized_update",
        "f5_halo_dirty_frac",
        "gold_op",
    ]
    for a in ARM_ORDER:
        p = a.lower()
        csv_cols.extend(
            [
                f"{p}_hit",
                f"{p}_l2_px",
                f"{p}_op_f1",
                f"{p}_false_wakeups",
                f"{p}_missed_trans",
                f"{p}_prefill_toks",
                f"{p}_peak_kv",
                f"{p}_latency_ms",
            ]
        )

    with (args.out_dir / "per_step_metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols)
        writer.writeheader()
        for i, it in enumerate(all_items):
            row: dict[str, Any] = {
                "item_id": it["item_id"],
                "cohort": it["cohort"],
                "is_localized_update": it["is_localized_update"],
                "f5_halo_dirty_frac": it["f5_halo_dirty_frac"],
                "gold_op": it["gold_op"],
            }
            for a in ARM_ORDER:
                p = a.lower()
                r = records_by_arm[a][i]
                row[f"{p}_hit"] = r["hit"]
                row[f"{p}_l2_px"] = r["l2_error_px"]
                row[f"{p}_op_f1"] = r["op_f1"]
                row[f"{p}_false_wakeups"] = r["n_false_wakeups"]
                row[f"{p}_missed_trans"] = r["n_missed_transitions"]
                row[f"{p}_prefill_toks"] = r["llm_prefill_tokens_step"]
                row[f"{p}_peak_kv"] = r["peak_kv_tokens"]
                row[f"{p}_latency_ms"] = r["gpu_latency_ms_step"]
            writer.writerow(row)

    decoded_4 = select_4_decoded_stream_traces(all_items, records_by_arm)
    (args.out_dir / "decoded_stream_traces.json").write_text(
        json.dumps(decoded_4, indent=2) + "\n", encoding="utf-8"
    )

    results_obj = {
        "experiment": "Exp_STREAM_01",
        "seed": SEED,
        "model_id": model_id,
        "canvas_wh": [CANVAS_W, CANVAS_H],
        "grid_wh": [GRID_W, GRID_H],
        "n_vis_slots": N_VIS,
        "total_streams": len(all_items),
        "total_streamed_frames": len(all_items) * 6,
        "gpu_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "peak_vram_gib": round(float(torch.cuda.max_memory_allocated() / (1024**3)), 3)
        if torch.cuda.is_available()
        else 0.0,
        "gpu_runner_wall_time_sec": round(time.time() - t_start, 2),
        "primary_verdict": verdict["primary_verdict"],
        "stage_c_verdict": verdict,
        "arm_summaries": arm_summaries,
    }
    (args.out_dir / "results.json").write_text(
        json.dumps(results_obj, indent=2) + "\n", encoding="utf-8"
    )
    (args.out_dir / "report.md").write_text(render_report_md(results_obj), encoding="utf-8")
    print(
        f"[stream01_gpu] FINISHED in {results_obj['gpu_runner_wall_time_sec']:.1f}s | "
        f"VERDICT = {verdict['primary_verdict']} | Peak VRAM = {results_obj['peak_vram_gib']:.2f} GiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
