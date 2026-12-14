#!/usr/bin/env python3
"""Zero-Leakage In-Place 2D `mRoPE` Spatial KV Register & Wakeup Gates for Exp STREAM-01.

ARCHITECTURAL AIR-GAP INVARIANT (Verified by Stage A Gate A1 AST & Signature Audit):
This module operates strictly on streamed RGB frames, `$0` runtime OS/DOM metadata
(`commanded_cursor_bbox`, `dom_interactive_hash`), visual embeddings, and token IDs.
It contains zero references to benchmark ground-truth annotations or hidden evaluation labels.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from transformers import DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen2_5_vl.modeling_qwen2_5_vl import (
    apply_rotary_pos_emb,
    eager_attention_forward,
)

DEFAULT_SLOT_PX = 28
DEFAULT_EPS_RMSE = 3.5
DEFAULT_EPS_LINF = 18.0
DEFAULT_TAU_STRUCT = 0.06
DEFAULT_MAX_DIRTY_FRAC = 0.45
DEFAULT_MAX_STALENESS_STEPS = 4


# ---------------------------------------------------------------------------
# 1. Patch-Grid Dirty-Slot Detection & 1-Slot Halo Dilation
# ---------------------------------------------------------------------------


def extract_image_embeds(
    model: Any,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
) -> torch.Tensor:
    """Extract `[N_vis, d_model]` merged visual embeddings across transformers 4.x/5.x."""
    vis_out = model.model.get_image_features(pixel_values, image_grid_thw)
    if hasattr(vis_out, "pooler_output") and vis_out.pooler_output is not None:
        po = vis_out.pooler_output
        if isinstance(po, (list, tuple)):
            return torch.cat(list(po), dim=0)
        return po
    if isinstance(vis_out, (list, tuple)):
        return torch.cat(list(vis_out), dim=0)
    return vis_out


def crop_dynamic_cache(cache: DynamicCache, target_len: int) -> None:
    """Version-proof O(1) KV cache truncation to `target_len` across transformers 4.x/5.x."""
    if int(cache.get_seq_length()) <= int(target_len):
        return
    if hasattr(cache, "layers"):
        for layer in cache.layers:
            if getattr(layer, "keys", None) is not None and layer.keys.shape[-2] > target_len:
                layer.keys = layer.keys[..., :target_len, :]
                layer.values = layer.values[..., :target_len, :]
    elif hasattr(cache, "key_cache"):
        for idx in range(len(cache.key_cache)):
            if cache.key_cache[idx].shape[-2] > target_len:
                cache.key_cache[idx] = cache.key_cache[idx][..., :target_len, :]
                cache.value_cache[idx] = cache.value_cache[idx][..., :target_len, :]


def _dilate_slot_mask_1halo(mask_2d: np.ndarray, halo: int = 1) -> np.ndarray:
    """Dilate boolean `(H_grid, W_grid)` slot mask by a `halo`-slot Chebyshev (`3x3`) neighborhood."""
    if halo <= 0 or not np.any(mask_2d):
        return mask_2d.copy()
    gh, gw = mask_2d.shape
    out = mask_2d.copy()
    for _ in range(halo):
        prev = out.copy()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                ys_src = max(0, -dy)
                ye_src = gh - max(0, dy)
                xs_src = max(0, -dx)
                xe_src = gw - max(0, dx)
                out[ys_src + dy : ye_src + dy, xs_src + dx : xe_src + dx] |= prev[
                    ys_src:ye_src, xs_src:xe_src
                ]
    return out


def detect_dirty_slots(
    prev_rgb: np.ndarray,
    curr_rgb: np.ndarray,
    slot_px: int = DEFAULT_SLOT_PX,
    eps_rmse: float = DEFAULT_EPS_RMSE,
    eps_linf: float = DEFAULT_EPS_LINF,
    halo: int = 1,
    mask_bbox: tuple[int, int, int, int] | list[int] | None = None,
) -> dict[str, Any]:
    """Identify dirty `28x28` merged spatial slots `(h, w)` and their `1`-slot halo indices."""
    assert prev_rgb.shape == curr_rgb.shape and prev_rgb.ndim == 3
    h_px, w_px, _ = prev_rgb.shape
    assert h_px % slot_px == 0 and w_px % slot_px == 0
    gh = h_px // slot_px
    gw = w_px // slot_px
    n_vis = gh * gw

    diff = np.abs(curr_rgb.astype(np.float32) - prev_rgb.astype(np.float32))
    if mask_bbox is not None:
        boxes = (
            [mask_bbox]
            if (len(mask_bbox) == 4 and isinstance(mask_bbox[0], (int, float, np.integer, np.floating)))
            else list(mask_bbox)
        )
        for box in boxes:
            if box is None or len(box) != 4:
                continue
            mx1, my1, mx2, my2 = [int(round(v)) for v in box]
            mx1 = max(0, min(w_px, mx1))
            mx2 = max(0, min(w_px, mx2))
            my1 = max(0, min(h_px, my1))
            my2 = max(0, min(h_px, my2))
            if mx2 > mx1 and my2 > my1:
                diff[my1:my2, mx1:mx2, :] = 0.0

    # Reshape into `(gh, slot_px, gw, slot_px, 3)` -> `(gh, gw, slot_px * slot_px * 3)`
    tiles = diff.reshape(gh, slot_px, gw, slot_px, 3).transpose(0, 2, 1, 3, 4).reshape(gh, gw, -1)
    slot_rmse = np.sqrt(np.mean(tiles * tiles, axis=-1))
    slot_linf = np.max(tiles, axis=-1)

    raw_mask = (slot_rmse > float(eps_rmse)) | (slot_linf > float(eps_linf))
    halo_mask = _dilate_slot_mask_1halo(raw_mask, halo=halo)

    raw_indices = np.flatnonzero(raw_mask.reshape(-1)).astype(int).tolist()
    halo_indices = np.flatnonzero(halo_mask.reshape(-1)).astype(int).tolist()
    return {
        "grid_h": gh,
        "grid_w": gw,
        "n_vis": n_vis,
        "raw_dirty_indices": raw_indices,
        "halo_dirty_indices": halo_indices,
        "n_raw_dirty": len(raw_indices),
        "n_halo_dirty": len(halo_indices),
        "raw_dirty_frac": round(len(raw_indices) / float(n_vis), 6),
        "halo_dirty_frac": round(len(halo_indices) / float(n_vis), 6),
    }


# ---------------------------------------------------------------------------
# 2. Competing Runtime Wakeup Gates (`Gate_PixelDiff` vs. `Gate_Innovation`)
# ---------------------------------------------------------------------------


def gate_pixel_diff(
    ref_rgb: np.ndarray,
    curr_rgb: np.ndarray,
    slot_px: int = DEFAULT_SLOT_PX,
    eps_rmse: float = DEFAULT_EPS_RMSE,
    eps_linf: float = DEFAULT_EPS_LINF,
    halo: int = 1,
) -> dict[str, Any]:
    """`Gate_PixelDiff` (`Arm 2`, `Arm 3`): wakes whenever `|D_raw| >= 1`."""
    d = detect_dirty_slots(
        prev_rgb=ref_rgb,
        curr_rgb=curr_rgb,
        slot_px=slot_px,
        eps_rmse=eps_rmse,
        eps_linf=eps_linf,
        halo=halo,
        mask_bbox=None,
    )
    wake = d["n_raw_dirty"] >= 1
    return {
        "wake": bool(wake),
        "reason": "pixel_diff" if wake else "identical_frame",
        "dirty_indices": d["halo_dirty_indices"] if wake else [],
        "n_raw_dirty": d["n_raw_dirty"],
        "n_halo_dirty": d["n_halo_dirty"],
        "raw_dirty_frac": d["raw_dirty_frac"],
        "halo_dirty_frac": d["halo_dirty_frac"],
    }


def gate_innovation(
    ref_rgb: np.ndarray,
    curr_rgb: np.ndarray,
    ref_dom_hash: str,
    curr_dom_hash: str,
    commanded_cursor_bbox: tuple[int, int, int, int] | list[int] | None,
    tau_struct: float = DEFAULT_TAU_STRUCT,
    slot_px: int = DEFAULT_SLOT_PX,
    eps_rmse: float = DEFAULT_EPS_RMSE,
    eps_linf: float = DEFAULT_EPS_LINF,
    halo: int = 1,
) -> dict[str, Any]:
    """`Gate_Innovation` (`nu_t`, `Arm 4` & `Arm 4_fullframe`):
    1. Subtracts ego-motion dirty pixels inside `commanded_cursor_bbox`.
    2. Suppresses VLM wakeup when `dom_interactive_hash` is unchanged AND
       ego-subtracted dirty fraction `< tau_struct` (filtering clock/caret/spinner clutter at `$0`).
    3. When waking (`nu_t != 0`), returns the unmasked `1`-halo dirty slots between the last
       registered visual frame `ref_rgb` and `curr_rgb` so all changed slots update cleanly.
    """
    masked = detect_dirty_slots(
        prev_rgb=ref_rgb,
        curr_rgb=curr_rgb,
        slot_px=slot_px,
        eps_rmse=eps_rmse,
        eps_linf=eps_linf,
        halo=halo,
        mask_bbox=commanded_cursor_bbox,
    )
    dom_changed = str(curr_dom_hash) != str(ref_dom_hash)
    structural_visual_jump = masked["raw_dirty_frac"] >= float(tau_struct)
    wake = bool(dom_changed or structural_visual_jump)

    if not wake:
        return {
            "wake": False,
            "reason": "suppressed_s0t_clutter",
            "dom_changed": False,
            "masked_raw_dirty_frac": masked["raw_dirty_frac"],
            "dirty_indices": [],
            "n_raw_dirty": 0,
            "n_halo_dirty": 0,
            "raw_dirty_frac": 0.0,
            "halo_dirty_frac": 0.0,
        }

    full_diff = detect_dirty_slots(
        prev_rgb=ref_rgb,
        curr_rgb=curr_rgb,
        slot_px=slot_px,
        eps_rmse=eps_rmse,
        eps_linf=eps_linf,
        halo=halo,
        mask_bbox=None,
    )
    dirty_idx = full_diff["halo_dirty_indices"]
    if not dirty_idx and dom_changed:
        # Pure attribute change without large pixel delta: minimally refresh slot 0
        dirty_idx = [0]
    return {
        "wake": True,
        "reason": "dom_mutation" if dom_changed else "structural_visual_shift",
        "dom_changed": dom_changed,
        "masked_raw_dirty_frac": masked["raw_dirty_frac"],
        "dirty_indices": dirty_idx,
        "n_raw_dirty": full_diff["n_raw_dirty"],
        "n_halo_dirty": len(dirty_idx),
        "raw_dirty_frac": full_diff["raw_dirty_frac"],
        "halo_dirty_frac": round(len(dirty_idx) / float(full_diff["n_vis"]), 6),
    }


# ---------------------------------------------------------------------------
# 3. Fixed `O(1)` 2D `mRoPE` Spatial KV Register & `|D|`-Slot Layer Scatter
# ---------------------------------------------------------------------------


class SpatialKVRegister:
    """Fixed `O(1)` 2D `mRoPE` Spatial KV Register for `Qwen2_5_VLForConditionalGeneration`."""

    def __init__(
        self,
        max_dirty_frac: float = DEFAULT_MAX_DIRTY_FRAC,
        max_staleness_steps: int = DEFAULT_MAX_STALENESS_STEPS,
    ) -> None:
        self.max_dirty_frac = float(max_dirty_frac)
        self.max_staleness_steps = int(max_staleness_steps)
        self.cache: DynamicCache | None = None
        self.p_vis: int = 0
        self.n_vis: int = 0
        self.l_reg: int = 0
        self.grid_h: int = 0
        self.grid_w: int = 0
        self.reg_pos_3d: torch.Tensor | None = None  # [3, 1, L_reg]
        self.t_after_vis: int = 0
        self.unrefreshed_steps: int = 0
        self.registered_rgb: np.ndarray | None = None
        self.registered_dom_hash: str = ""

    @torch.no_grad()
    def init_register(
        self,
        model: Any,
        prefix_ids: torch.Tensor,
        vis_embeds_0: torch.Tensor,
        image_grid_thw: torch.Tensor,
        init_rgb: np.ndarray | None = None,
        init_dom_hash: str = "",
    ) -> dict[str, Any]:
        """Initialize `[0 : p_vis + N_vis]` KV register with locked 3D `mRoPE` `(t_reg, h_i, w_i)` IDs."""
        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype

        if prefix_ids.ndim == 1:
            prefix_ids = prefix_ids.unsqueeze(0)
        prefix_ids = prefix_ids.to(device=device, dtype=torch.long)
        vis_embeds_0 = vis_embeds_0.to(device=device, dtype=dtype)
        image_grid_thw = image_grid_thw.to(device=device, dtype=torch.long)

        self.p_vis = int(prefix_ids.shape[1])
        self.n_vis = int(vis_embeds_0.shape[0])
        self.l_reg = self.p_vis + self.n_vis

        spatial_merge = int(getattr(model.config.vision_config, "spatial_merge_size", 2))
        self.grid_h = int(image_grid_thw[0, 1].item()) // spatial_merge
        self.grid_w = int(image_grid_thw[0, 2].item()) // spatial_merge
        assert self.grid_h * self.grid_w == self.n_vis, (
            f"Grid {self.grid_h}x{self.grid_w} != N_vis={self.n_vis}"
        )

        img_tok_id = int(model.config.image_token_id)
        vis_pad_ids = torch.full((1, self.n_vis), img_tok_id, device=device, dtype=torch.long)
        reg_input_ids = torch.cat([prefix_ids, vis_pad_ids], dim=1)  # [1, L_reg]

        embed_fn = model.model.get_input_embeddings()
        prefix_embeds = embed_fn(prefix_ids).to(dtype=dtype)
        reg_embeds = torch.cat([prefix_embeds, vis_embeds_0.unsqueeze(0)], dim=1)  # [1, L_reg, d]

        attn_mask_1d = torch.ones((1, self.l_reg), device=device, dtype=torch.long)
        mm_token_type_ids = torch.zeros_like(reg_input_ids, dtype=torch.int32)
        mm_token_type_ids[reg_input_ids == img_tok_id] = 1

        pos_3d = model.model.compute_3d_position_ids(
            input_ids=reg_input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=None,
            second_per_grid_ts=None,
            inputs_embeds=reg_embeds,
            attention_mask=attn_mask_1d,
            past_key_values=None,
            mm_token_type_ids=mm_token_type_ids,
        )
        if pos_3d.shape[0] == 4:
            pos_3d = pos_3d[1:]
        self.reg_pos_3d = pos_3d.detach().clone()  # [3, 1, L_reg]
        self.t_after_vis = int(self.reg_pos_3d.max().item()) + 1

        lm = model.model.language_model
        self.cache = DynamicCache(config=lm.config)
        _ = lm(
            input_ids=None,
            position_ids=self.reg_pos_3d,
            attention_mask=attn_mask_1d,
            past_key_values=self.cache,
            inputs_embeds=reg_embeds,
            use_cache=True,
        )
        self.unrefreshed_steps = 0
        self.registered_rgb = init_rgb.copy() if init_rgb is not None else None
        self.registered_dom_hash = str(init_dom_hash)

        return {
            "p_vis": self.p_vis,
            "n_vis": self.n_vis,
            "l_reg": self.l_reg,
            "t_after_vis": self.t_after_vis,
            "kv_seq_len": int(self.cache.get_seq_length()),
        }

    def get_slot_mrope_coords(self, slot_indices: list[int]) -> list[tuple[int, int, int]]:
        """Return locked `(t_reg, h_i, w_i)` `mRoPE` coordinates for given visual slot indices."""
        assert self.reg_pos_3d is not None
        out: list[tuple[int, int, int]] = []
        for s in slot_indices:
            abs_pos = self.p_vis + int(s)
            t_c = int(self.reg_pos_3d[0, 0, abs_pos].item())
            h_c = int(self.reg_pos_3d[1, 0, abs_pos].item())
            w_c = int(self.reg_pos_3d[2, 0, abs_pos].item())
            out.append((t_c, h_c, w_c))
        return out

    @torch.no_grad()
    def update_dirty_slots(
        self,
        model: Any,
        vis_embeds_t: torch.Tensor,
        dirty_indices: list[int],
        new_rgb: np.ndarray | None = None,
        new_dom_hash: str | None = None,
        force_no_staleness_reset: bool = False,
    ) -> dict[str, Any]:
        """In-place scatter-update ONLY `|D|` dirty visual slots across all LLM decoder layers."""
        assert self.cache is not None and self.reg_pos_3d is not None
        crop_dynamic_cache(self.cache, self.l_reg)

        if len(dirty_indices) == 0:
            return {
                "llm_tokens_processed": 0,
                "layers_executed": 0,
                "staleness_reset": False,
                "active_dirty_count": 0,
                "kv_seq_len": int(self.cache.get_seq_length()),
            }

        unique_sorted = sorted({int(i) for i in dirty_indices if 0 <= int(i) < self.n_vis})
        dirty_frac = len(unique_sorted) / float(self.n_vis)

        if (not force_no_staleness_reset) and (
            dirty_frac > self.max_dirty_frac
            or self.unrefreshed_steps >= self.max_staleness_steps
            or len(unique_sorted) == self.n_vis
        ):
            staleness_reset = True
            active_d = list(range(self.n_vis))
            self.unrefreshed_steps = 0
        else:
            staleness_reset = False
            active_d = unique_sorted
            if len(active_d) == self.n_vis:
                self.unrefreshed_steps = 0
            else:
                self.unrefreshed_steps += 1

        device = next(model.parameters()).device
        dtype = next(model.parameters()).dtype
        vis_embeds_t = vis_embeds_t.to(device=device, dtype=dtype)

        d_tensor = torch.tensor(active_d, device=device, dtype=torch.long)
        abs_d = self.p_vis + d_tensor  # [|D|]
        q_len = int(abs_d.shape[0])

        # Slice strictly `[1, |D|, d_model]` and locked 3D mRoPE IDs `(t_reg, h_D, w_D)`
        hidden_states = vis_embeds_t.index_select(0, d_tensor).unsqueeze(0)  # [1, |D|, d_model]
        pos_d = self.reg_pos_3d.index_select(2, abs_d)  # [3, 1, |D|]

        lm = model.model.language_model
        cos_d, sin_d = lm.rotary_emb(hidden_states, pos_d)

        # Build exact causal attention mask `[1, 1, |D|, L_reg]`: query at `abs_d[r]` attends to `col <= abs_d[r]`
        col_idx = torch.arange(self.l_reg, device=device, dtype=torch.long).unsqueeze(0)  # [1, L_reg]
        causal_allow = col_idx <= abs_d.unsqueeze(1)  # [|D|, L_reg]
        min_val = torch.finfo(dtype).min
        attn_mask = torch.zeros((1, 1, q_len, self.l_reg), device=device, dtype=dtype)
        attn_mask.masked_fill_(~causal_allow.unsqueeze(0).unsqueeze(0), min_val)

        attn_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
            lm.config._attn_implementation, eager_attention_forward
        )

        for layer_idx, decoder_layer in enumerate(lm.layers):
            residual = hidden_states
            normed = decoder_layer.input_layernorm(hidden_states)

            attn = decoder_layer.self_attn
            q_proj = attn.q_proj(normed).view(1, q_len, -1, attn.head_dim).transpose(1, 2)
            k_proj = attn.k_proj(normed).view(1, q_len, -1, attn.head_dim).transpose(1, 2)
            v_proj = attn.v_proj(normed).view(1, q_len, -1, attn.head_dim).transpose(1, 2)

            q_rot, k_rot = apply_rotary_pos_emb(q_proj, k_proj, cos_d, sin_d)

            # In-place KV cache scatter into `p_vis + D` leaving clean slots `N_vis \ D` untouched!
            cache_layer = self.cache.layers[layer_idx]
            cache_layer.keys[:, :, abs_d, :] = k_rot
            cache_layer.values[:, :, abs_d, :] = v_proj

            k_full = cache_layer.keys[:, :, : self.l_reg, :]
            v_full = cache_layer.values[:, :, : self.l_reg, :]

            attn_out, _ = attn_interface(
                attn,
                q_rot,
                k_full,
                v_full,
                attn_mask,
                dropout=0.0,
                scaling=attn.scaling,
                sliding_window=getattr(attn, "sliding_window", None),
            )
            attn_out = attn_out.reshape(1, q_len, -1).contiguous()
            hidden_states = residual + attn.o_proj(attn_out)

            residual = hidden_states
            hidden_states = decoder_layer.post_attention_layernorm(hidden_states)
            hidden_states = decoder_layer.mlp(hidden_states)
            hidden_states = residual + hidden_states

        if new_rgb is not None:
            self.registered_rgb = new_rgb.copy()
        if new_dom_hash is not None:
            self.registered_dom_hash = str(new_dom_hash)

        return {
            "llm_tokens_processed": q_len,
            "layers_executed": len(lm.layers),
            "staleness_reset": staleness_reset,
            "active_dirty_count": q_len,
            "kv_seq_len": int(self.cache.get_seq_length()),
        }

    @torch.no_grad()
    def forward_suffix_logits(
        self,
        model: Any,
        suffix_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Run `suffix_ids` against the `[0 : L_reg]` KV register and crop cache back to `L_reg`."""
        assert self.cache is not None
        crop_dynamic_cache(self.cache, self.l_reg)

        device = next(model.parameters()).device
        if suffix_ids.ndim == 1:
            suffix_ids = suffix_ids.unsqueeze(0)
        suffix_ids = suffix_ids.to(device=device, dtype=torch.long)
        l_suf = int(suffix_ids.shape[1])

        suf_pos_1d = torch.arange(l_suf, device=device, dtype=torch.long) + self.t_after_vis
        suf_pos_3d = suf_pos_1d.view(1, 1, l_suf).expand(3, 1, l_suf)
        full_attn_1d = torch.ones((1, self.l_reg + l_suf), device=device, dtype=torch.long)

        lm = model.model.language_model
        out = lm(
            input_ids=suffix_ids,
            position_ids=suf_pos_3d,
            attention_mask=full_attn_1d,
            past_key_values=self.cache,
            use_cache=True,
        )
        logits = model.lm_head(out.last_hidden_state)
        crop_dynamic_cache(self.cache, self.l_reg)
        return logits

    @torch.no_grad()
    def greedy_decode_suffix(
        self,
        model: Any,
        suffix_ids: torch.Tensor,
        stop_token_ids: set[int],
        max_new_tokens: int = 24,
    ) -> dict[str, Any]:
        """Prefill `suffix_ids` against `[0 : L_reg]` KV register, greedily decode, then crop back to `L_reg`."""
        assert self.cache is not None
        crop_dynamic_cache(self.cache, self.l_reg)

        device = next(model.parameters()).device
        if suffix_ids.ndim == 1:
            suffix_ids = suffix_ids.unsqueeze(0)
        suffix_ids = suffix_ids.to(device=device, dtype=torch.long)
        l_suf = int(suffix_ids.shape[1])

        suf_pos_1d = torch.arange(l_suf, device=device, dtype=torch.long) + self.t_after_vis
        suf_pos_3d = suf_pos_1d.view(1, 1, l_suf).expand(3, 1, l_suf)
        full_attn_1d = torch.ones((1, self.l_reg + l_suf), device=device, dtype=torch.long)

        lm = model.model.language_model
        out = lm(
            input_ids=suffix_ids,
            position_ids=suf_pos_3d,
            attention_mask=full_attn_1d,
            past_key_values=self.cache,
            use_cache=True,
        )
        next_pos = self.t_after_vis + l_suf
        next_logits = model.lm_head(out.last_hidden_state[:, -1:, :])
        next_tok = int(torch.argmax(next_logits[0, -1, :]).item())
        generated: list[int] = [next_tok]

        while len(generated) < max_new_tokens and next_tok not in stop_token_ids:
            step_inp = torch.tensor([[next_tok]], device=device, dtype=torch.long)
            step_pos = torch.full((3, 1, 1), next_pos, device=device, dtype=torch.long)
            cur_kv_len = int(self.cache.get_seq_length())
            step_attn = torch.ones((1, cur_kv_len + 1), device=device, dtype=torch.long)
            out_step = lm(
                input_ids=step_inp,
                position_ids=step_pos,
                attention_mask=step_attn,
                past_key_values=self.cache,
                use_cache=True,
            )
            next_pos += 1
            next_logits = model.lm_head(out_step.last_hidden_state[:, -1:, :])
            next_tok = int(torch.argmax(next_logits[0, -1, :]).item())
            generated.append(next_tok)

        peak_kv = int(self.cache.get_seq_length())
        self.cache.crop(self.l_reg)
        return {
            "gen_token_ids": generated,
            "n_suffix_prefill_tokens": l_suf,
            "n_gen_tokens": len(generated),
            "peak_kv_tokens": peak_kv,
            "restored_kv_tokens": int(self.cache.get_seq_length()),
        }


# ---------------------------------------------------------------------------
# 4. `Arm 1`: 1D Coordinate-Collapsed Sequential Dirty-Patch Packer
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_arm1_collapsed_pack(
    model: Any,
    prefix_ids: torch.Tensor,
    vis_embeds_t: torch.Tensor,
    dirty_indices: list[int],
    suffix_ids: torch.Tensor,
) -> dict[str, Any]:
    """Pack ONLY `|D|` dirty visual tokens sequentially with 1D positions `0 .. L-1`,
    dropping stationary background slots `N_vis \\ D` and stripping 2D `(h_D, w_D)` offsets.
    """
    device = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    if prefix_ids.ndim == 1:
        prefix_ids = prefix_ids.unsqueeze(0)
    if suffix_ids.ndim == 1:
        suffix_ids = suffix_ids.unsqueeze(0)
    prefix_ids = prefix_ids.to(device=device, dtype=torch.long)
    suffix_ids = suffix_ids.to(device=device, dtype=torch.long)
    vis_embeds_t = vis_embeds_t.to(device=device, dtype=dtype)

    n_vis = int(vis_embeds_t.shape[0])
    chosen = sorted({int(i) for i in dirty_indices if 0 <= int(i) < n_vis})
    if not chosen:
        chosen = [0]
    d_tensor = torch.tensor(chosen, device=device, dtype=torch.long)
    packed_vis = vis_embeds_t.index_select(0, d_tensor).unsqueeze(0)  # [1, |D|, d_model]

    embed_fn = model.model.get_input_embeddings()
    p_emb = embed_fn(prefix_ids).to(dtype=dtype)
    s_emb = embed_fn(suffix_ids).to(dtype=dtype)
    inputs_embeds = torch.cat([p_emb, packed_vis, s_emb], dim=1)  # [1, p_vis + |D| + L_suf, d]

    total_len = int(inputs_embeds.shape[1])
    pos_1d = torch.arange(total_len, device=device, dtype=torch.long)
    pos_3d = pos_1d.view(1, 1, total_len).expand(3, 1, total_len).clone()

    p_vis = int(prefix_ids.shape[1])
    vis_pos_coords = [
        (
            int(pos_3d[0, 0, p_vis + k].item()),
            int(pos_3d[1, 0, p_vis + k].item()),
            int(pos_3d[2, 0, p_vis + k].item()),
        )
        for k in range(len(chosen))
    ]
    return {
        "inputs_embeds": inputs_embeds,
        "position_ids": pos_3d,
        "packed_dirty_indices": chosen,
        "packed_vis_mrope_coords": vis_pos_coords,
        "n_prefill_tokens": total_len,
        "n_vis_packed": len(chosen),
    }
