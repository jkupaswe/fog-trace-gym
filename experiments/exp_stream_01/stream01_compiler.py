#!/usr/bin/env python3
"""Realistic Continuous 10-FPS Desktop Micro-Stream Compiler & `$0` OS/DOM Metadata Channel.

For each transition `k` (`Screen_prev -> Action -> Screen_curr`) across Cohort G (`ScreenSpot-v2`)
and Cohort M (`Multimodal-Mind2Web`), deterministically compiles:
- `F_{k,0}`: Initial registered reference frame (`Screen_prev`, `t = 0`).
- `[F_{k,1}, ..., F_{k,6}]`: `6`-frame `10 FPS` continuous desktop micro-stream modelling
  Bialek `S_0 * T` extensive background clutter vs. `nu_t != 0` causal UI transitions:
    * `F_{k,1}..F_{k,2}` (`nu_t = 0`): Ego-motion OS cursor transit along `(x_prev, y_prev) -> (x_cmd, y_cmd)`
      + ticking top-bar clock (`0` interactive DOM/AX mutation).
    * `F_{k,3}..F_{k,4}` (`nu_t = 0`): Localized `32x32` spinning progress ring + peripheral animated
      status banner/ticker (`1%–4%` pixel/slot delta, `0` interactive DOM/AX mutation).
    * `F_{k,5}` (`nu_t = 1`): True causal UI state transition (`Screen_curr` with authentic pixels
      and updated `dom_interactive_hash`).
    * `F_{k,6}` (`nu_t = 0`): Post-transition idle `2x16` blinking text cursor / status heartbeat
      (`< 0.2%` slot delta, `0` interactive DOM/AX mutation).
"""

from __future__ import annotations

import hashlib
from html.parser import HTMLParser
import math
import random
import re
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

SEED = 20261214
CANVAS_W = 1008
CANVAS_H = 560
SLOT_PX = 28
GRID_W = CANVAS_W // SLOT_PX  # 36
GRID_H = CANVAS_H // SLOT_PX  # 20
N_VIS = GRID_W * GRID_H       # 720


# ---------------------------------------------------------------------------
# 1. `$0` Deterministic OS / DOM Interactive Metadata Hasher
# ---------------------------------------------------------------------------


_INTERACTIVE_TAGS = frozenset(
    {"button", "a", "input", "select", "textarea", "option", "summary", "details", "dialog"}
)
_STATE_ATTR_KEYS = frozenset(
    {
        "role",
        "type",
        "name",
        "disabled",
        "checked",
        "selected",
        "value",
        "placeholder",
        "open",
        "hidden",
        "href",
    }
)


class _InteractiveDOMExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.records: list[str] = []
        self._active_depth = 0
        self._text_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t_low = tag.lower()
        attr_dict = {k.lower(): (v or "") for k, v in attrs if k}
        has_role = "role" in attr_dict
        has_aria = any(k.startswith("aria-") for k in attr_dict)
        is_interactive = (t_low in _INTERACTIVE_TAGS) or has_role or has_aria
        if not is_interactive:
            return

        kept_pairs: list[str] = []
        for k in sorted(attr_dict.keys()):
            if k in _STATE_ATTR_KEYS or k.startswith("aria-"):
                val = re.sub(r"\s+", " ", attr_dict[k]).strip()[:64]
                kept_pairs.append(f"{k}={val}")
        self.records.append(f"<{t_low} {' '.join(kept_pairs)}>")
        self._active_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if self._active_depth > 0 and tag.lower() in _INTERACTIVE_TAGS:
            if self._text_buf:
                txt = re.sub(r"\s+", " ", "".join(self._text_buf)).strip()[:48]
                if txt:
                    self.records.append(f"TXT:{txt}")
                self._text_buf.clear()
            self._active_depth = max(0, self._active_depth - 1)

    def handle_data(self, data: str) -> None:
        if self._active_depth > 0 and len(self._text_buf) < 4:
            self._text_buf.append(data)


def compute_dom_interactive_hash(html_or_ax_tree: str) -> str:
    """Compute SHA-256 hash of interactive DOM/AX tags and state attributes."""
    ext = _InteractiveDOMExtractor()
    try:
        ext.feed(html_or_ax_tree or "")
        ext.close()
    except Exception:
        pass
    if ext.records:
        canonical = "\n".join(ext.records)
    else:
        canonical = re.sub(r"\s+", " ", (html_or_ax_tree or "").strip())
    return hashlib.sha256(canonical.encode("utf-8", errors="replace")).hexdigest()


# ---------------------------------------------------------------------------
# 2. Deterministic Desktop Sprite & Clutter Renderers
# ---------------------------------------------------------------------------


def _draw_os_cursor(img: Image.Image, xy: tuple[int, int]) -> list[int]:
    """Draw a crisp `14x19` white/black OS pointer cursor at `(x, y)` and return `24x24` mask bbox."""
    x, y = int(round(xy[0])), int(round(xy[1]))
    x = max(2, min(img.width - 18, x))
    y = max(2, min(img.height - 22, y))
    draw = ImageDraw.Draw(img)
    poly = [
        (x, y),
        (x, y + 16),
        (x + 4, y + 12),
        (x + 7, y + 18),
        (x + 10, y + 17),
        (x + 7, y + 11),
        (x + 12, y + 11),
    ]
    draw.polygon(poly, fill=(252, 252, 252), outline=(18, 18, 18))
    return [max(0, x - 3), max(0, y - 3), min(img.width, x + 21), min(img.height, y + 23)]


def _draw_topbar_clock(img: Image.Image, sec_idx: int) -> None:
    """Draw a tiny `46x15` status-bar clock tick in top-right corner (`1` slot `< 0.2%` area)."""
    draw = ImageDraw.Draw(img)
    x1, y1, x2, y2 = img.width - 52, 3, img.width - 6, 18
    draw.rectangle([x1, y1, x2, y2], fill=(28, 32, 38), outline=(70, 76, 86))
    # Deterministic pixel-art digits / second-tick pips so font files are never required
    for p in range(6):
        on = ((sec_idx + p) % 2) == 0
        col = (225, 232, 240) if on else (75, 82, 94)
        px = x1 + 5 + p * 6
        draw.rectangle([px, y1 + 4, px + 3, y2 - 4], fill=col)


def _draw_spinner_and_banner_clutter(
    img: Image.Image,
    phase: int,
    anchor_xy: tuple[int, int],
    banner_xy: tuple[int, int],
) -> None:
    """Render `32x32` spinning progress indicator + peripheral `84x24` animated ticker (`1%–3%` slots)."""
    draw = ImageDraw.Draw(img)
    sx, sy = anchor_xy
    sx = max(8, min(img.width - 44, int(sx)))
    sy = max(24, min(img.height - 44, int(sy)))
    draw.ellipse([sx, sy, sx + 31, sy + 31], fill=(244, 246, 250), outline=(180, 188, 202), width=2)
    start_deg = (phase * 115) % 360
    draw.arc([sx + 3, sy + 3, sx + 28, sy + 28], start=start_deg, end=start_deg + 110, fill=(38, 118, 235), width=4)

    bx, by = banner_xy
    bx = max(8, min(img.width - 96, int(bx)))
    by = max(24, min(img.height - 34, int(by)))
    bg = (236, 242, 252) if (phase % 2 == 0) else (250, 242, 230)
    fg = (52, 108, 210) if (phase % 2 == 0) else (208, 116, 38)
    draw.rectangle([bx, by, bx + 83, by + 23], fill=bg, outline=fg, width=1)
    bar_off = (phase * 19) % 56
    draw.rectangle([bx + 6 + bar_off, by + 7, bx + 24 + bar_off, by + 16], fill=fg)


def _draw_idle_caret_blink(img: Image.Image, caret_xy: tuple[int, int]) -> None:
    """Render a `2x16` blinking text cursor (`< 0.15%` slot delta)."""
    draw = ImageDraw.Draw(img)
    cx = max(6, min(img.width - 10, int(caret_xy[0])))
    cy = max(22, min(img.height - 24, int(caret_xy[1])))
    # Invert local luminance so the 2x16 caret is visible on both light and dark themes
    crop = np.asarray(img.crop((cx, cy, cx + 2, cy + 16)), dtype=np.float32)
    lum = float(crop.mean()) if crop.size > 0 else 200.0
    col = (15, 20, 28) if lum > 128.0 else (240, 245, 255)
    draw.rectangle([cx, cy, cx + 2, cy + 16], fill=col)


# ---------------------------------------------------------------------------
# 3. Cohort G (`ScreenSpot-v2`) & Cohort M (`Multimodal-Mind2Web`) Frame Prep
# ---------------------------------------------------------------------------


def prepare_screenspot_localized_pair(
    raw_img: Image.Image,
    orig_bbox_xywh: list[float],
    item_id: str,
    data_source: str,
    seed_idx: int,
) -> dict[str, Any]:
    """Build `(screen_prev_rgb, screen_curr_rgb)` on `1008x560` where `screen_curr_rgb` is 100%
    authentic `ScreenSpot-v2` pixels and `screen_prev_rgb` is the pre-panel state (`5%–22%` patch delta)
    with randomized asymmetric panel placement so target bbox position inside the panel is uninformative.
    """
    rgb_orig = raw_img.convert("RGB")
    ow, oh = rgb_orig.size
    curr_im = rgb_orig.resize((CANVAS_W, CANVAS_H), Image.Resampling.BICUBIC)
    curr_rgb = np.asarray(curr_im, dtype=np.uint8)

    sx = CANVAS_W / float(ow)
    sy = CANVAS_H / float(oh)
    bx, by, bw, bh = [float(v) for v in orig_bbox_xywh]
    x1 = max(0.0, min(float(CANVAS_W - 2), bx * sx))
    y1 = max(0.0, min(float(CANVAS_H - 2), by * sy))
    x2 = max(x1 + 2.0, min(float(CANVAS_W), (bx + bw) * sx))
    y2 = max(y1 + 2.0, min(float(CANVAS_H), (by + bh) * sy))
    scaled_bbox = [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]

    rng = random.Random(SEED + seed_idx * 7919)
    # Panel area in `[6%, 20%]` of `1008x560` (`564,480` px => `34k..113k` px, e.g. `220..380 x 130..230`)
    pw = max(int(x2 - x1) + 64, rng.randint(210, 360))
    ph = max(int(y2 - y1) + 48, rng.randint(120, 210))
    pw = min(pw, int(CANVAS_W * 0.44))
    ph = min(ph, int(CANVAS_H * 0.42))

    # Randomized asymmetric offset so `(x1, y1, x2, y2)` is NOT centered in `[px1, py1, px2, py2]`
    slack_x = max(16, pw - int(x2 - x1) - 16)
    slack_y = max(14, ph - int(y2 - y1) - 14)
    left_pad = rng.randint(8, slack_x)
    top_pad = rng.randint(8, slack_y)

    px1 = max(0, min(CANVAS_W - pw, int(round(x1)) - left_pad))
    py1 = max(0, min(CANVAS_H - ph, int(round(y1)) - top_pad))
    px2 = min(CANVAS_W, px1 + pw)
    py2 = min(CANVAS_H, py1 + ph)

    # Estimate surrounding window surface color from outer 4-pixel ring around `[px1, py1, px2, py2]`
    ox1, oy1 = max(0, px1 - 5), max(0, py1 - 5)
    ox2, oy2 = min(CANVAS_W, px2 + 5), min(CANVAS_H, py2 + 5)
    ring_mask = np.ones((oy2 - oy1, ox2 - ox1), dtype=bool)
    ring_mask[(py1 - oy1) : (py2 - oy1), (px1 - ox1) : (px2 - ox1)] = False
    outer_crop = curr_rgb[oy1:oy2, ox1:ox2]
    ring_pixels = outer_crop[ring_mask]
    if ring_pixels.size >= 3:
        bg_med = tuple(int(v) for v in np.median(ring_pixels, axis=0))
    else:
        bg_med = (238, 240, 244)
    border_col = tuple(max(0, min(255, c - 18 if sum(bg_med) > 380 else c + 22)) for c in bg_med)

    prev_im = curr_im.copy()
    p_draw = ImageDraw.Draw(prev_im)
    p_draw.rectangle([px1, py1, px2 - 1, py2 - 1], fill=bg_med, outline=border_col, width=1)
    prev_rgb = np.asarray(prev_im, dtype=np.uint8)

    # Commanded trigger point sits near panel edge (outside target bbox), cursor starts 150-240px away
    cmd_x = px1 - 18 if px1 >= 36 else min(CANVAS_W - 24, px2 + 16)
    cmd_y = max(24, min(CANVAS_H - 28, (py1 + py2) // 2))
    ang = rng.uniform(0.0, 2.0 * math.pi)
    dist = rng.uniform(140.0, 230.0)
    start_x = int(max(20, min(CANVAS_W - 28, cmd_x + dist * math.cos(ang))))
    start_y = int(max(24, min(CANVAS_H - 28, cmd_y + dist * math.sin(ang))))

    ax_prev = f'<dialog role="application" name="{data_source}"><button role="button" name="open_panel_{seed_idx}"/></dialog>'
    ax_curr = (
        f'<dialog role="application" name="{data_source}">'
        f'<button role="button" name="open_panel_{seed_idx}" aria-expanded="true"/>'
        f'<div role="region" name="active_panel_{item_id}"><button role="button" name="interactive_ctrl"/></div>'
        f"</dialog>"
    )
    return {
        "screen_prev_rgb": prev_rgb,
        "screen_curr_rgb": curr_rgb,
        "scaled_target_bbox": scaled_bbox,
        "cursor_start_xy": (start_x, start_y),
        "cursor_cmd_xy": (int(cmd_x), int(cmd_y)),
        "dom_hash_prev": compute_dom_interactive_hash(ax_prev),
        "dom_hash_curr": compute_dom_interactive_hash(ax_curr),
    }


def crop_mind2web_viewport(
    raw_img: Image.Image,
    bbox_xywh: list[float] | None,
) -> tuple[np.ndarray, list[float] | None, int]:
    """Crop a natural `16:9` desktop browser viewport on quantized `320px` page-scroll ticks
    (`y_scroll = 0` whenever target is already above the fold) and resize cleanly to `1008x560`.
    """
    rgb = raw_img.convert("RGB")
    ow, oh = rgb.size
    vp_h = max(280, int(round(ow * (float(CANVAS_H) / float(CANVAS_W)))))

    y_scroll = 0
    if bbox_xywh is not None:
        _, by, _, bh = bbox_xywh
        if (by + bh) > (vp_h - 6) and oh > vp_h:
            # Coarse 320px page-down scroll grid (never centers on target bbox)
            y_scroll = max(0, min(oh - vp_h, (max(0, int(by) - 96) // 320) * 320))

    if oh >= y_scroll + vp_h:
        vp_crop = rgb.crop((0, y_scroll, ow, y_scroll + vp_h))
    else:
        vp_crop = Image.new("RGB", (ow, vp_h), (248, 249, 250))
        part = rgb.crop((0, y_scroll, ow, oh))
        vp_crop.paste(part, (0, 0))

    resized = vp_crop.resize((CANVAS_W, CANVAS_H), Image.Resampling.BICUBIC)
    arr = np.asarray(resized, dtype=np.uint8)

    if bbox_xywh is None:
        return arr, None, y_scroll

    bx, by, bw, bh = bbox_xywh
    sx = CANVAS_W / float(ow)
    sy = CANVAS_H / float(vp_h)
    x1 = max(0.0, min(float(CANVAS_W - 2), bx * sx))
    y1 = max(0.0, min(float(CANVAS_H - 2), (by - y_scroll) * sy))
    x2 = max(x1 + 2.0, min(float(CANVAS_W), (bx + bw) * sx))
    y2 = max(y1 + 2.0, min(float(CANVAS_H), (by - y_scroll + bh) * sy))
    return arr, [round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)], y_scroll


# ---------------------------------------------------------------------------
# 4. 6-Frame `10 FPS` Continuous Micro-Stream Compiler
# ---------------------------------------------------------------------------


def compile_six_frame_microstream(
    screen_prev_rgb: np.ndarray,
    screen_curr_rgb: np.ndarray,
    cursor_start_xy: tuple[int, int],
    cursor_cmd_xy: tuple[int, int],
    dom_hash_prev: str,
    dom_hash_curr: str,
    stream_seed: int,
) -> dict[str, Any]:
    """Compile initial reference `F_0` + 6-frame `10 FPS` stream `[F_1 .. F_6]` with `$0` OS/DOM metadata."""
    assert screen_prev_rgb.shape == (CANVAS_H, CANVAS_W, 3)
    assert screen_curr_rgb.shape == (CANVAS_H, CANVAS_W, 3)

    rng = random.Random(SEED + stream_seed * 104729)
    # Choose non-overlapping peripheral coordinates for spinner, banner, and post-transition caret
    spin_xy = (
        rng.choice([20, CANVAS_W - 64]),
        rng.choice([36, CANVAS_H - 64]),
    )
    banner_xy = (
        CANVAS_W - 112 if spin_xy[0] < 100 else 20,
        CANVAS_H - 42 if spin_xy[1] < 100 else 36,
    )
    caret_xy = (rng.randint(80, CANVAS_W - 120), rng.randint(60, CANVAS_H - 80))

    # F_0: Initial registered reference frame (`t = 0`)
    f0_im = Image.fromarray(screen_prev_rgb.copy())
    _draw_topbar_clock(f0_im, sec_idx=0)
    cbox_0 = _draw_os_cursor(f0_im, cursor_start_xy)
    f0_rgb = np.asarray(f0_im, dtype=np.uint8)

    # F_1 (`nu_t = 0`): Ego-motion cursor midway + top-bar clock tick
    mid_xy = (
        int(round(0.5 * (cursor_start_xy[0] + cursor_cmd_xy[0]))),
        int(round(0.5 * (cursor_start_xy[1] + cursor_cmd_xy[1]))),
    )
    f1_im = Image.fromarray(screen_prev_rgb.copy())
    _draw_topbar_clock(f1_im, sec_idx=1)
    cbox_1 = _draw_os_cursor(f1_im, mid_xy)
    f1_rgb = np.asarray(f1_im, dtype=np.uint8)

    # F_2 (`nu_t = 0`): Ego-motion cursor arriving at commanded `(x_cmd, y_cmd)` + clock tick
    f2_im = Image.fromarray(screen_prev_rgb.copy())
    _draw_topbar_clock(f2_im, sec_idx=2)
    cbox_2 = _draw_os_cursor(f2_im, cursor_cmd_xy)
    f2_rgb = np.asarray(f2_im, dtype=np.uint8)

    # F_3 (`nu_t = 0`): Loading spinner phase 0 + animated peripheral banner (1%-3% slot delta)
    f3_im = Image.fromarray(screen_prev_rgb.copy())
    _draw_topbar_clock(f3_im, sec_idx=2)
    cbox_3 = _draw_os_cursor(f3_im, cursor_cmd_xy)
    _draw_spinner_and_banner_clutter(f3_im, phase=0, anchor_xy=spin_xy, banner_xy=banner_xy)
    f3_rgb = np.asarray(f3_im, dtype=np.uint8)

    # F_4 (`nu_t = 0`): Loading spinner phase 1 + animated peripheral banner frame 2
    f4_im = Image.fromarray(screen_prev_rgb.copy())
    _draw_topbar_clock(f4_im, sec_idx=3)
    cbox_4 = _draw_os_cursor(f4_im, cursor_cmd_xy)
    _draw_spinner_and_banner_clutter(f4_im, phase=1, anchor_xy=spin_xy, banner_xy=banner_xy)
    f4_rgb = np.asarray(f4_im, dtype=np.uint8)

    # F_5 (`nu_t = 1`): True causal UI transition (`Screen_curr` 100% authentic benchmark pixels!)
    f5_rgb = screen_curr_rgb.copy()

    # F_6 (`nu_t = 0`): Post-transition idle `2x16` blinking text cursor (`< 0.2%` slot delta, 0 DOM change)
    f6_im = Image.fromarray(screen_curr_rgb.copy())
    _draw_idle_caret_blink(f6_im, caret_xy=caret_xy)
    f6_rgb = np.asarray(f6_im, dtype=np.uint8)

    frames = [
        {
            "frame_idx": 1,
            "role": "ego_cursor_transit_1",
            "ground_truth_nu_t": 0,
            "rgb": f1_rgb,
            "commanded_cursor_bbox": [cbox_0, cbox_1],
            "dom_interactive_hash": dom_hash_prev,
        },
        {
            "frame_idx": 2,
            "role": "ego_cursor_transit_2",
            "ground_truth_nu_t": 0,
            "rgb": f2_rgb,
            "commanded_cursor_bbox": [cbox_0, cbox_1, cbox_2],
            "dom_interactive_hash": dom_hash_prev,
        },
        {
            "frame_idx": 3,
            "role": "spinner_banner_clutter_1",
            "ground_truth_nu_t": 0,
            "rgb": f3_rgb,
            "commanded_cursor_bbox": [cbox_0, cbox_2, cbox_3],
            "dom_interactive_hash": dom_hash_prev,
        },
        {
            "frame_idx": 4,
            "role": "spinner_banner_clutter_2",
            "ground_truth_nu_t": 0,
            "rgb": f4_rgb,
            "commanded_cursor_bbox": [cbox_0, cbox_3, cbox_4],
            "dom_interactive_hash": dom_hash_prev,
        },
        {
            "frame_idx": 5,
            "role": "causal_ui_state_transition",
            "ground_truth_nu_t": 1,
            "rgb": f5_rgb,
            "commanded_cursor_bbox": [cbox_4],
            "dom_interactive_hash": dom_hash_curr,
        },
        {
            "frame_idx": 6,
            "role": "post_transition_idle_caret",
            "ground_truth_nu_t": 0,
            "rgb": f6_rgb,
            "commanded_cursor_bbox": None,
            "dom_interactive_hash": dom_hash_curr,
        },
    ]

    return {
        "init_frame": {
            "frame_idx": 0,
            "role": "initial_registered_screen_prev",
            "rgb": f0_rgb,
            "cursor_bbox": cbox_0,
            "dom_interactive_hash": dom_hash_prev,
        },
        "frames": frames,
    }
