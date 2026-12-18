#!/usr/bin/env python3
"""Zero-VLM Structural World-Delta Sensor, `sqlite3` WAL Ledger, Live PTY/Playwright Sandbox & KV Meter.

STRICT ZERO-LEAKAGE RUNTIME MODULE:
- Operates exclusively on live workspace files, localhost ephemeral daemons, Linux PTYs, and
  headless Chromium `1280x720` DOM/DevTools state.
- Zero access to held-out integration tests or canonical reference patches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import errno
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import pty
import select
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image
import torch


def allocate_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_local_port(port: int, timeout_sec: float = 2.5) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_sec:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.12)
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.02)
    return False


def compute_kv_cache_bytes(past_key_values: Any) -> int:
    """Compute exact byte footprint of `past_key_values` across `transformers` v4/v5 `DynamicCache` & tuples."""
    if past_key_values is None:
        return 0
    total_bytes = 0
    seen_ptrs: set[int] = set()

    def _add_tensor(t: Any) -> None:
        nonlocal total_bytes
        if isinstance(t, torch.Tensor) and t.numel() > 0:
            ptr = int(t.data_ptr())
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                total_bytes += int(t.numel() * t.element_size())

    # transformers >= 5.0 DynamicCache (`layers[i].keys`, `layers[i].values`)
    if hasattr(past_key_values, "layers") and isinstance(past_key_values.layers, (list, tuple)):
        for lyr in past_key_values.layers:
            _add_tensor(getattr(lyr, "keys", None))
            _add_tensor(getattr(lyr, "values", None))
        if total_bytes > 0:
            return total_bytes

    # transformers 4.x DynamicCache (`key_cache`, `value_cache`)
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for kt in getattr(past_key_values, "key_cache", []):
            _add_tensor(kt)
        for vt in getattr(past_key_values, "value_cache", []):
            _add_tensor(vt)
        if total_bytes > 0:
            return total_bytes

    # Legacy nested tuples/lists `((k_0, v_0), ...)`
    def _walk(obj: Any) -> None:
        if isinstance(obj, torch.Tensor):
            _add_tensor(obj)
        elif isinstance(obj, (list, tuple)):
            for item in obj:
                _walk(item)

    _walk(past_key_values)
    return total_bytes


@dataclass
class KVCacheTelemetryRecorder:
    """Per-episode KV-cache, token, wakeup, hang-interrupt, and critical-path latency meter."""

    vlm_visual_tokens: int = 0
    vlm_text_tokens: int = 0
    coder_prefill_tokens: int = 0
    vlm_gen_tokens: int = 0
    coder_gen_tokens: int = 0
    peak_kv_cache_bytes: int = 0
    cumulative_kv_bytes_turns: int = 0
    vlm_calls: int = 0
    coder_calls: int = 0
    sensor_wakeups: int = 0
    ui_world_alert_count: int = 0
    hang_interrupt_samples_ms: list[float] = field(default_factory=list)
    gpu_ms: float = 0.0
    env_wall_ms: float = 0.0
    repair_rounds_used: int = 0

    def record_vlm_call(
        self,
        visual_tokens: int,
        text_tokens: int,
        gen_tokens: int,
        past_key_values: Any,
        gpu_elapsed_ms: float,
    ) -> int:
        kv_b = compute_kv_cache_bytes(past_key_values)
        self.vlm_visual_tokens += int(visual_tokens)
        self.vlm_text_tokens += int(text_tokens)
        self.vlm_gen_tokens += int(gen_tokens)
        self.peak_kv_cache_bytes = max(self.peak_kv_cache_bytes, kv_b)
        self.cumulative_kv_bytes_turns += kv_b
        self.vlm_calls += 1
        self.gpu_ms += float(gpu_elapsed_ms)
        return kv_b

    def record_coder_call(
        self,
        prefill_tokens: int,
        gen_tokens: int,
        past_key_values: Any,
        gpu_elapsed_ms: float,
    ) -> int:
        kv_b = compute_kv_cache_bytes(past_key_values)
        self.coder_prefill_tokens += int(prefill_tokens)
        self.coder_gen_tokens += int(gen_tokens)
        self.peak_kv_cache_bytes = max(self.peak_kv_cache_bytes, kv_b)
        self.cumulative_kv_bytes_turns += kv_b
        self.coder_calls += 1
        self.gpu_ms += float(gpu_elapsed_ms)
        return kv_b

    def to_metrics_dict(self) -> dict[str, Any]:
        cum_prefill = self.vlm_visual_tokens + self.vlm_text_tokens + self.coder_prefill_tokens
        tot_gen = self.vlm_gen_tokens + self.coder_gen_tokens
        peak_mib = self.peak_kv_cache_bytes / float(1024**2)
        cum_mib = self.cumulative_kv_bytes_turns / float(1024**2)
        hang_ms = float(self.hang_interrupt_samples_ms[0]) if self.hang_interrupt_samples_ms else 0.0
        t_crit = self.gpu_ms + self.env_wall_ms
        return {
            "vlm_visual_tokens": self.vlm_visual_tokens,
            "vlm_text_tokens": self.vlm_text_tokens,
            "coder_prefill_tokens": self.coder_prefill_tokens,
            "cumulative_kv_prefill_tokens": cum_prefill,
            "vlm_gen_tokens": self.vlm_gen_tokens,
            "coder_gen_tokens": self.coder_gen_tokens,
            "total_gen_tokens": tot_gen,
            "peak_kv_cache_mib": round(peak_mib, 4),
            "cumulative_kv_mib_turns": round(cum_mib, 4),
            "vlm_calls": self.vlm_calls,
            "coder_calls": self.coder_calls,
            "sensor_wakeups": self.sensor_wakeups,
            "ui_world_alert_count": self.ui_world_alert_count,
            "time_to_hang_interrupt_ms": round(hang_ms, 2),
            "gpu_ms": round(self.gpu_ms, 2),
            "env_wall_ms": round(self.env_wall_ms, 2),
            "t_crit_ms": round(t_crit, 2),
            "repair_rounds_used": self.repair_rounds_used,
        }


class SQLiteWorldDeltaLedger:
    """Transactional `sqlite3` WAL ledger storing deduplicated world deltas and non-regressing snapshots."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.conn = sqlite3.connect(str(db_path))
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS world_deltas (
                seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
                round_idx INTEGER NOT NULL,
                surface TEXT NOT NULL,
                delta_kind TEXT NOT NULL,
                sig_hash TEXT NOT NULL,
                compact_payload TEXT NOT NULL,
                UNIQUE(round_idx, sig_hash)
            );
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS workspace_commits (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                best_round INTEGER NOT NULL,
                best_energy REAL NOT NULL,
                files_json TEXT NOT NULL
            );
            """
        )
        self.conn.commit()
        self._prev_poll_set: set[tuple[str, str, str]] = set()

    def reset_round_baseline(self) -> None:
        """Clear intra-round `2 Hz` poll set before probing a freshly edited workspace."""
        self._prev_poll_set.clear()

    def ingest_snapshot_items(
        self,
        round_idx: int,
        items: list[tuple[str, str, str]],
    ) -> int:
        """Compute structural diff `Delta S_t = S_t \\ S_{t-1}` and insert ONLY new delta rows."""
        curr_set = set(items)
        delta_items = sorted(curr_set - self._prev_poll_set)
        self._prev_poll_set = curr_set
        inserted = 0
        for surface, delta_kind, payload in delta_items:
            sig = hashlib.sha256(f"{surface}::{delta_kind}::{payload}".encode("utf-8")).hexdigest()[:24]
            cur = self.conn.execute(
                """
                INSERT OR IGNORE INTO world_deltas (round_idx, surface, delta_kind, sig_hash, compact_payload)
                VALUES (?, ?, ?, ?, ?)
                """,
                (int(round_idx), surface, delta_kind, sig, payload),
            )
            if cur.rowcount > 0:
                inserted += 1
        if inserted > 0:
            self.conn.commit()
        return inserted

    def query_round_deltas(self, round_idx: int) -> list[dict[str, str]]:
        rows = self.conn.execute(
            """
            SELECT surface, delta_kind, compact_payload
            FROM world_deltas
            WHERE round_idx = ?
            ORDER BY seq_id ASC
            """,
            (int(round_idx),),
        ).fetchall()
        return [{"surface": r[0], "delta_kind": r[1], "compact_payload": r[2]} for r in rows]

    def total_delta_rows(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM world_deltas").fetchone()
        return int(row[0]) if row else 0

    def try_commit_workspace(self, round_idx: int, energy: float, files_map: dict[str, str]) -> bool:
        """Accept snapshot iff initial baseline or strictly/equally lower visible anomaly energy."""
        blob = json.dumps(files_map)
        row = self.conn.execute("SELECT best_energy FROM workspace_commits WHERE id = 1").fetchone()
        if row is None:
            self.conn.execute(
                "INSERT INTO workspace_commits (id, best_round, best_energy, files_json) VALUES (1, ?, ?, ?)",
                (int(round_idx), float(energy), blob),
            )
            self.conn.commit()
            return True
        if float(energy) <= float(row[0]) + 1e-9:
            self.conn.execute(
                "UPDATE workspace_commits SET best_round = ?, best_energy = ?, files_json = ? WHERE id = 1",
                (int(round_idx), float(energy), blob),
            )
            self.conn.commit()
            return True
        return False

    def get_best_files(self) -> dict[str, str] | None:
        row = self.conn.execute("SELECT files_json FROM workspace_commits WHERE id = 1").fetchone()
        return json.loads(row[0]) if row else None

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass


_DOM_DELTA_JS = """() => {
  const anomalies = [];
  const vw = window.innerWidth || 1280;
  const vh = window.innerHeight || 720;

  function relLum(rgbStr) {
    if (!rgbStr) return null;
    const m = rgbStr.match(/\\d+(\\.\\d+)?/g);
    if (!m || m.length < 3) return null;
    const a = m.length >= 4 ? parseFloat(m[3]) : 1.0;
    if (a < 0.05) return null;
    const [r, g, b] = m.slice(0, 3).map(v => {
      let c = parseFloat(v) / 255.0;
      return c <= 0.03928 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
    });
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }

  function effectiveBg(el) {
    let cur = el;
    while (cur && cur !== document.documentElement) {
      const bg = getComputedStyle(cur).backgroundColor;
      if (bg && bg !== 'transparent' && bg !== 'rgba(0, 0, 0, 0)') {
        const m = bg.match(/\\d+(\\.\\d+)?/g);
        const alpha = (m && m.length >= 4) ? parseFloat(m[3]) : 1.0;
        if (alpha >= 0.1) return bg;
      }
      cur = cur.parentElement;
    }
    return 'rgb(255, 255, 255)';
  }

  function descEl(el) {
    if (!el) return 'null';
    let s = el.tagName.toLowerCase();
    if (el.id) s += '#' + el.id;
    if (el.className && typeof el.className === 'string') {
      const cls = el.className.trim().split(/\\s+/).filter(Boolean).join('.');
      if (cls) s += '.' + cls;
    }
    return s;
  }

  const targets = Array.from(
    document.querySelectorAll('button, a, input, select, textarea, [role="button"], [id*="alert"], [id*="banner"]')
  );

  for (const el of targets) {
    // Skip elements inside intentionally hidden modal overlays
    const modalAncestor = el.closest('.is-hidden, [aria-hidden="true"]');
    if (modalAncestor) continue;

    const cs = getComputedStyle(el);
    const rect = el.getBoundingClientRect();
    const label = descEl(el);
    const isControl = el.matches('button, a, input, select, textarea, [role="button"]');

    if (cs.display === 'none' || cs.visibility === 'hidden' || rect.width < 2 || rect.height < 2) {
      let clipInfo = '';
      let p = el.parentElement;
      while (p && p !== document.body) {
        const pcs = getComputedStyle(p);
        if (pcs.overflow === 'hidden' || p.getBoundingClientRect().height < 2) {
          clipInfo = ` clipped_by=${descEl(p)}(height=${pcs.height},overflow=${pcs.overflow})`;
          break;
        }
        p = p.parentElement;
      }
      anomalies.push(['UI_DOM', 'ZERO_SIZE_CLIPPED', `${label} rect=(${Math.round(rect.x)},${Math.round(rect.y)},${Math.round(rect.width)}x${Math.round(rect.height)}) display=${cs.display}${clipInfo}`]);
      continue;
    }

    const op = parseFloat(cs.opacity || '1');
    const lFg = relLum(cs.color);
    const lBg = relLum(effectiveBg(el));
    const contrast = (lFg !== null && lBg !== null) ? ((Math.max(lFg, lBg) + 0.05) / (Math.min(lFg, lBg) + 0.05)) : 21.0;
    if (op < 0.25 || contrast < 1.25) {
      anomalies.push(['UI_DOM', 'LOW_CONTRAST_OR_INVISIBLE', `${label} opacity=${op.toFixed(2)} fg=${cs.color} bg=${effectiveBg(el)} contrast=${contrast.toFixed(2)}`]);
    }

    if (rect.right > vw || rect.bottom > vh || rect.left < 0 || rect.top < 0) {
      anomalies.push(['UI_DOM', 'OFF_VIEWPORT', `${label} rect=(${Math.round(rect.left)},${Math.round(rect.top)},w=${Math.round(rect.width)},h=${Math.round(rect.height)}) outside ${vw}x${vh}`]);
      continue;
    }

    if (isControl) {
      if (el.disabled || cs.pointerEvents === 'none') {
        anomalies.push(['UI_DOM', 'DISABLED_OR_NO_POINTER', `${label} disabled=${Boolean(el.disabled)} pointerEvents=${cs.pointerEvents}`]);
      }
      const cx = rect.left + rect.width / 2;
      const cy = rect.top + rect.height / 2;
      const topEl = document.elementFromPoint(cx, cy);
      if (topEl && topEl !== el && !el.contains(topEl) && !topEl.contains(el)) {
        const tcs = getComputedStyle(topEl);
        anomalies.push(['UI_DOM', 'OCCLUDED_BY', `${label} center=(${Math.round(cx)},${Math.round(cy)}) intercepted_by=${descEl(topEl)}(zIndex=${tcs.zIndex},position=${tcs.position},pointerEvents=${tcs.pointerEvents})`]);
      }
    }
  }
  return anomalies;
}"""


class ZeroVLMStateDeltaSensor:
    """`$0` Deterministic DOM Hit-Test, Contrast, DevTools, Multi-Pane PTY & `1.2s` Stall Sensor (`0` VLM tokens)."""

    def extract_dom_anomalies(self, page: Any) -> list[tuple[str, str, str]]:
        try:
            raw = page.evaluate(_DOM_DELTA_JS)
            return [(str(a[0]), str(a[1]), str(a[2])) for a in (raw or [])]
        except Exception as e:
            return [("UI_DOM", "DOM_EVAL_ERROR", str(e)[:160])]


def compute_frame_diff_and_crop(
    prev_rgb: np.ndarray | None,
    curr_rgb: np.ndarray,
    pad_px: int = 32,
) -> tuple[float, Image.Image]:
    """Compute fraction of changed pixels (`|curr - prev| > 12`) and return padded ROI crop."""
    h, w, _ = curr_rgb.shape
    if prev_rgb is None or prev_rgb.shape != curr_rgb.shape:
        return 1.0, Image.fromarray(curr_rgb)

    diff_mask = np.abs(curr_rgb.astype(np.int16) - prev_rgb.astype(np.int16)).max(axis=2) > 12
    frac = float(diff_mask.mean())
    if frac <= 1e-6:
        return 0.0, Image.fromarray(curr_rgb)

    ys, xs = np.where(diff_mask)
    y0 = max(0, int(ys.min()) - pad_px)
    y1 = min(h, int(ys.max()) + 1 + pad_px)
    x0 = max(0, int(xs.min()) - pad_px)
    x1 = min(w, int(xs.max()) + 1 + pad_px)
    # Enforce minimum 224x224 crop for Qwen2.5-VL `28x28` patch grid stability
    if (y1 - y0) < 224:
        cy = (y0 + y1) // 2
        y0 = max(0, cy - 112)
        y1 = min(h, y0 + 224)
        y0 = max(0, y1 - 224)
    if (x1 - x0) < 224:
        cx = (x0 + x1) // 2
        x0 = max(0, cx - 112)
        x1 = min(w, x0 + 224)
        x0 = max(0, x1 - 224)
    return frac, Image.fromarray(curr_rgb[y0:y1, x0:x1])


def _set_nonblocking(fd: int) -> None:
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)


def _drain_fd(fd: int) -> str:
    chunks: list[bytes] = []
    while True:
        try:
            data = os.read(fd, 8192)
            if not data:
                break
            chunks.append(data)
        except OSError as e:
            if e.errno in (errno.EAGAIN, errno.EWOULDBLOCK, errno.EIO):
                break
            break
    return b"".join(chunks).decode("utf-8", errors="replace")


def _terminate_pgroup(proc: subprocess.Popen[Any] | None) -> None:
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except Exception:
        pass
    try:
        proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=1.0)
    except Exception:
        pass


class LiveEpisodeSandbox:
    """Runs live `Pane A` / `Pane B` daemons, Playwright `1280x720` probes, and PTY foreground commands."""

    def __init__(self, browser: Any | None = None) -> None:
        self.browser = browser
        self.sensor = ZeroVLMStateDeltaSensor()

    def probe_live_round(
        self,
        task_spec: dict[str, Any],
        workspace_dir: Path,
        round_idx: int,
        use_browser: bool,
        capture_screenshots: bool,
        sample_2hz_stream: bool,
        enable_early_stall_interrupt: bool,
        stall_threshold_sec: float = 1.2,
        blocking_timeout_sec: float = 6.0,
        ledger: SQLiteWorldDeltaLedger | None = None,
    ) -> dict[str, Any]:
        """Boot live workspace daemons, run foreground PTY command & `2 Hz` Playwright/delta monitoring."""
        t0_wall = time.monotonic()
        fport = allocate_free_port()
        aport = allocate_free_port()
        env = os.environ.copy()
        py_bin_dir = str(Path(sys.executable).absolute().parent)
        env["PATH"] = f"{py_bin_dir}:{env.get('PATH', '')}"
        env["PYTHONPATH"] = str(workspace_dir)
        env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
        env["FRONTEND_PORT"] = str(fport)
        env["API_PORT"] = str(aport)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"

        if ledger is not None:
            ledger.reset_round_baseline()

        p_a: subprocess.Popen[Any] | None = None
        p_b: subprocess.Popen[Any] | None = None
        pa_err_fd = -1
        pb_err_fd = -1
        ctx = None

        devtools_items: list[tuple[str, str, str]] = []
        frames_rgb: list[np.ndarray] = []
        round_delta_inserts = 0
        pane_a_up = False
        pane_b_up = False
        pane_a_stderr = ""
        pane_b_stderr = ""

        try:
            # 1. Boot Pane B (if multi-pane)
            if task_spec.get("pane_b_script"):
                r_b, w_b = os.pipe()
                _set_nonblocking(r_b)
                pb_err_fd = r_b
                p_b = subprocess.Popen(
                    [sys.executable, "-u", task_spec["pane_b_script"]],
                    cwd=str(workspace_dir),
                    env=env,
                    stdout=w_b,
                    stderr=w_b,
                    preexec_fn=os.setsid,
                )
                os.close(w_b)
                pane_b_up = wait_for_local_port(aport, timeout_sec=1.8)
                pane_b_stderr += _drain_fd(pb_err_fd)

            # 2. Boot Pane A
            if task_spec.get("pane_a_script"):
                r_a, w_a = os.pipe()
                _set_nonblocking(r_a)
                pa_err_fd = r_a
                p_a = subprocess.Popen(
                    [sys.executable, "-u", task_spec["pane_a_script"]],
                    cwd=str(workspace_dir),
                    env=env,
                    stdout=w_a,
                    stderr=w_a,
                    preexec_fn=os.setsid,
                )
                os.close(w_a)
                pane_a_up = wait_for_local_port(fport, timeout_sec=1.8)
                pane_a_stderr += _drain_fd(pa_err_fd)

            # 3. Open Playwright `1280x720` viewport (Arms 1..4)
            page = None
            if use_browser and self.browser is not None and pane_a_up:
                ctx = self.browser.new_context(viewport={"width": 1280, "height": 720})
                page = ctx.new_page()

                def _on_pageerr(err: Any) -> None:
                    devtools_items.append(("DEVTOOLS_CONSOLE", "PAGEERROR", str(err).splitlines()[0][:200]))

                def _on_console(msg: Any) -> None:
                    if getattr(msg, "type", "") == "error":
                        devtools_items.append(("DEVTOOLS_CONSOLE", "CONSOLE_ERROR", str(msg.text)[:200]))

                def _on_reqfail(req: Any) -> None:
                    if "favicon.ico" not in req.url:
                        fail_s = req.failure if isinstance(req.failure, str) else str(req.failure)
                        devtools_items.append(
                            ("DEVTOOLS_NET", "REQUEST_FAILED", f"{req.method} {req.url} -> {fail_s}"[:220])
                        )

                def _on_resp(resp: Any) -> None:
                    if resp.status >= 400 and "favicon.ico" not in resp.url:
                        devtools_items.append(
                            ("DEVTOOLS_NET", "HTTP_ERROR", f"{resp.request.method} {resp.url} -> HTTP {resp.status}"[:220])
                        )

                page.on("pageerror", _on_pageerr)
                page.on("console", _on_console)
                page.on("requestfailed", _on_reqfail)
                page.on("response", _on_resp)

                entry = task_spec.get("ui_entry_path") or "/"
                try:
                    page.goto(f"http://127.0.0.1:{fport}{entry}", wait_until="load", timeout=2500)
                    page.wait_for_timeout(120)
                except Exception as ge:
                    devtools_items.append(("DEVTOOLS_NET", "GOTO_ERROR", str(ge)[:180]))

                if capture_screenshots:
                    png0 = page.screenshot(type="png")
                    frames_rgb.append(np.asarray(Image.open(io.BytesIO(png0)).convert("RGB"), dtype=np.uint8))

                for step in task_spec.get("ui_action_steps", []):
                    if step.get("action") == "click":
                        try:
                            page.locator(step["selector"]).click(timeout=900)
                            page.wait_for_timeout(90)
                        except Exception as ce:
                            devtools_items.append(("UI_DOM", "ACTION_STEP_BLOCKED", f"click {step['selector']}: {str(ce).splitlines()[0][:160]}"))

            # 4. Run `foreground_check_cmd` attached to a real Linux PTY (`pty.openpty()`)
            master_fd, slave_fd = pty.openpty()
            _set_nonblocking(master_fd)
            cmd_t0 = time.monotonic()
            fg_proc = subprocess.Popen(
                task_spec["foreground_check_cmd"],
                shell=True,
                cwd=str(workspace_dir),
                env=env,
                stdin=slave_fd,
                stdout=slave_fd,
                stderr=slave_fd,
                preexec_fn=os.setsid,
                close_fds=True,
            )
            os.close(slave_fd)

            fg_buf = ""
            fg_timed_out = False
            fg_early_interrupted = False
            stall_interrupt_ms: float | None = None
            last_poll_ts = cmd_t0
            last_fg_output_ts = cmd_t0
            harness_poll_overhead_sec = 0.0

            try:
                while True:
                    rlist, _, _ = select.select([master_fd], [], [], 0.06)
                    if rlist:
                        chunk = _drain_fd(master_fd)
                        if chunk:
                            fg_buf += chunk
                            last_fg_output_ts = time.monotonic()

                    if pa_err_fd >= 0:
                        pane_a_stderr += _drain_fd(pa_err_fd)
                    if pb_err_fd >= 0:
                        pane_b_stderr += _drain_fd(pb_err_fd)

                    rc = fg_proc.poll()
                    if rc is not None:
                        fg_buf += _drain_fd(master_fd)
                        break

                    now = time.monotonic()
                    # `2 Hz` live observation poll during execution
                    if sample_2hz_stream and (now - last_poll_ts) >= 0.45:
                        t_p0 = time.monotonic()
                        last_poll_ts = t_p0
                        if page is not None:
                            try:
                                page.wait_for_timeout(15)
                            except Exception:
                                pass
                            if capture_screenshots and len(frames_rgb) < 4:
                                try:
                                    png_i = page.screenshot(type="png")
                                    frames_rgb.append(
                                        np.asarray(Image.open(io.BytesIO(png_i)).convert("RGB"), dtype=np.uint8)
                                    )
                                except Exception:
                                    pass
                            if ledger is not None:
                                snap = self._collect_world_items(
                                    task_spec, page, devtools_items, pane_a_up, pane_b_up,
                                    fport, aport, pane_a_stderr, pane_b_stderr,
                                )
                                round_delta_inserts += ledger.ingest_snapshot_items(round_idx, snap)
                        p_dt = time.monotonic() - t_p0
                        harness_poll_overhead_sec += p_dt
                        last_fg_output_ts += p_dt

                        chunk2 = _drain_fd(master_fd)
                        if chunk2:
                            fg_buf += chunk2
                            last_fg_output_ts = time.monotonic()
                        rc = fg_proc.poll()
                        if rc is not None:
                            fg_buf += _drain_fd(master_fd)
                            break

                    now_after = time.monotonic()
                    child_idle_sec = now_after - last_fg_output_ts
                    child_elapsed_sec = (now_after - cmd_t0) - harness_poll_overhead_sec

                    if enable_early_stall_interrupt and child_idle_sec >= stall_threshold_sec:
                        fg_early_interrupted = True
                        stall_interrupt_ms = (time.monotonic() - cmd_t0) * 1000.0
                        tail_line = fg_buf.splitlines()[-1] if fg_buf.strip() else "(0 bytes emitted — blocked on lock/HTTP/pipe)"
                        try:
                            os.killpg(fg_proc.pid, signal.SIGINT)
                        except Exception:
                            pass
                        time.sleep(0.12)
                        fg_buf += _drain_fd(master_fd)
                        _terminate_pgroup(fg_proc)
                        if ledger is not None:
                            # Extract concise SIGINT stack location
                            tb_lines = [ln.strip() for ln in fg_buf.splitlines() if "File " in ln or "in " in ln or "KeyboardInterrupt" in ln]
                            tb_hint = " | ".join(tb_lines[-4:]) if tb_lines else tail_line[:160]
                            stall_item = (
                                "TEMPORAL_PTY",
                                "STALL_DETECTED",
                                f"cmd='{task_spec['foreground_check_cmd']}' stalled >= {int(stall_threshold_sec*1000)}ms; "
                                f"last_output={tail_line[:120]!r}; sigint_trace={tb_hint[:240]}",
                            )
                            snap = self._collect_world_items(
                                task_spec, page, devtools_items, pane_a_up, pane_b_up,
                                fport, aport, pane_a_stderr, pane_b_stderr,
                            ) + [stall_item]
                            round_delta_inserts += ledger.ingest_snapshot_items(round_idx, snap)
                        break

                    if child_elapsed_sec >= blocking_timeout_sec:
                        fg_timed_out = True
                        stall_interrupt_ms = (time.monotonic() - cmd_t0) * 1000.0
                        _terminate_pgroup(fg_proc)
                        fg_buf += _drain_fd(master_fd)
                        break
            finally:
                try:
                    os.close(master_fd)
                except Exception:
                    pass
                _terminate_pgroup(fg_proc)

            # Post-command `2 Hz` stream padding / final delta poll
            if pa_err_fd >= 0:
                pane_a_stderr += _drain_fd(pa_err_fd)
            if pb_err_fd >= 0:
                pane_b_stderr += _drain_fd(pb_err_fd)

            if page is not None:
                try:
                    page.wait_for_timeout(60)
                except Exception:
                    pass
                if sample_2hz_stream and capture_screenshots:
                    while len(frames_rgb) < 4:
                        try:
                            png_i = page.screenshot(type="png")
                            frames_rgb.append(
                                np.asarray(Image.open(io.BytesIO(png_i)).convert("RGB"), dtype=np.uint8)
                            )
                        except Exception:
                            break
                elif capture_screenshots and len(frames_rgb) == 0:
                    try:
                        png_i = page.screenshot(type="png")
                        frames_rgb.append(
                            np.asarray(Image.open(io.BytesIO(png_i)).convert("RGB"), dtype=np.uint8)
                        )
                    except Exception:
                        pass

                if ledger is not None:
                    snap = self._collect_world_items(
                        task_spec, page, devtools_items, pane_a_up, pane_b_up,
                        fport, aport, pane_a_stderr, pane_b_stderr,
                    )
                    round_delta_inserts += ledger.ingest_snapshot_items(round_idx, snap)
            elif ledger is not None:
                snap = self._collect_world_items(
                    task_spec, None, devtools_items, pane_a_up, pane_b_up,
                    fport, aport, pane_a_stderr, pane_b_stderr,
                )
                round_delta_inserts += ledger.ingest_snapshot_items(round_idx, snap)

            fg_rc = -2 if (fg_timed_out or fg_early_interrupted) else int(fg_proc.returncode or 0)
            elapsed_wall_ms = (time.monotonic() - t0_wall) * 1000.0
            delta_rows = ledger.query_round_deltas(round_idx) if ledger is not None else []

            return {
                "frontend_port": fport,
                "api_port": aport,
                "pane_a_up": pane_a_up,
                "pane_b_up": pane_b_up,
                "fg_returncode": fg_rc,
                "fg_output": fg_buf[-2200:],
                "fg_timed_out": fg_timed_out,
                "fg_early_interrupted": fg_early_interrupted,
                "stall_interrupt_ms": stall_interrupt_ms,
                "pane_a_stderr": pane_a_stderr[-1400:],
                "pane_b_stderr": pane_b_stderr[-1400:],
                "devtools_items": list(dict.fromkeys(devtools_items)),
                "frames_rgb": frames_rgb,
                "delta_rows": delta_rows,
                "delta_inserted_count": round_delta_inserts,
                "env_wall_ms": round(elapsed_wall_ms, 2),
            }
        finally:
            if ctx is not None:
                try:
                    ctx.close()
                except Exception:
                    pass
            if pa_err_fd >= 0:
                try:
                    os.close(pa_err_fd)
                except Exception:
                    pass
            if pb_err_fd >= 0:
                try:
                    os.close(pb_err_fd)
                except Exception:
                    pass
            _terminate_pgroup(p_a)
            _terminate_pgroup(p_b)

    def _collect_world_items(
        self,
        task_spec: dict[str, Any],
        page: Any | None,
        devtools_items: list[tuple[str, str, str]],
        pane_a_up: bool,
        pane_b_up: bool,
        fport: int,
        aport: int,
        pane_a_stderr: str,
        pane_b_stderr: str,
    ) -> list[tuple[str, str, str]]:
        items: list[tuple[str, str, str]] = []
        if task_spec.get("pane_a_script") and not pane_a_up:
            items.append(("DAEMON_PORTS", "PANE_A_DOWN", f"{task_spec['pane_a_script']} failed to bind FRONTEND_PORT={fport}"))
        if task_spec.get("pane_b_script") and not pane_b_up:
            items.append(("DAEMON_PORTS", "PANE_B_DOWN", f"{task_spec['pane_b_script']} failed to bind API_PORT={aport}"))

        if page is not None:
            items.extend(self.sensor.extract_dom_anomalies(page))
        items.extend(devtools_items)

        # Surface Pane B / Pane A daemon stderr error/warning lines (ignoring pure startup "[api_worker] Listening on ...")
        for surf, raw_s in (("PANE_A_PTY", pane_a_stderr), ("PANE_B_PTY", pane_b_stderr)):
            for ln in (raw_s or "").splitlines():
                s = ln.strip()
                if not s or "Listening on 127.0.0.1:" in s:
                    continue
                items.append((surf, "DAEMON_STDERR", s[:220]))
                if task_spec.get("pane_b_script") and pane_b_up:
                    items.append(("DAEMON_PORTS", "LISTENING_PORTS", f"FRONTEND_PORT={fport} (UP), API_PORT={aport} (UP)"))
        if any("ERR_CONNECTION_REFUSED" in x[2] or "Failed to fetch" in x[2] for x in devtools_items) and task_spec.get("pane_b_script"):
            items.append(
                ("DAEMON_PORTS", "LISTENING_PORTS", f"Pane A={fport} (UP={pane_a_up}), Pane B={aport} (UP={pane_b_up})")
            )
        return items
