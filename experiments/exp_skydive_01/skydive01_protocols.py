#!/usr/bin/env python3
"""5 Competing Live-Observability & KV-Cache Agent Protocols for Exp SKYDIVE-01.

STRICT ZERO-LEAKAGE RUNTIME MODULE:
- Contains ZERO references to held-out oracle evaluators or reference patches.
- Implements:
  0. `Arm_0_CLI_Coder_OOB`: Standalone CLI Coding Agent (`6.0s` blocking shell timeout, `0` browser/Pane B/early interrupt).
  1. `Arm_1_Static_Camera_VLM`: Stop-and-Wait `1`-Frame Screenshot -> `Qwen2.5-VL-7B` Prose -> `Qwen2.5-Coder-7B`.
  2. `Arm_2_Continuous_Stream_VLM`: Ungated `2 Hz` `4`-Frame Stream + Multi-Pane PTY + `1.2s` Interrupt -> VLM Prose -> Coder.
  3. `Arm_3_InnovGated_VLM_SQLite`: `nu_t != 0` (`> 1.5%` ROI Diff or DevTools Error) Cropped VLM + `sqlite3` `KEY=VALUE` -> Coder.
  4. `Arm_4_ZeroVLM_Delta_SQLite`: `$0` `ZeroVLMStateDeltaSensor` (`0` VLM tokens) + `sqlite3` WAL Delta Ledger -> Coder.
"""

from __future__ import annotations

from pathlib import Path
import re
import sqlite3
import tempfile
from typing import Any, Callable

from PIL import Image

from skydive01_delta_sensor import (
    KVCacheTelemetryRecorder,
    LiveEpisodeSandbox,
    SQLiteWorldDeltaLedger,
    compute_frame_diff_and_crop,
)

ARM_NAMES = (
    "Arm_0_CLI_Coder_OOB",
    "Arm_1_Static_Camera_VLM",
    "Arm_2_Continuous_Stream_VLM",
    "Arm_3_InnovGated_VLM_SQLite",
    "Arm_4_ZeroVLM_Delta_SQLite",
)

READONLY_REL_PATHS = {"tests/test_smoke.py", "check_cli.py"}
IGNORED_SUFFIXES = {".sqlite3", ".db", ".pyc", ".png"}

CoderCallFn = Callable[[list[dict[str, str]], int, KVCacheTelemetryRecorder], str]
VLMCallFn = Callable[[list[Image.Image], str, int, KVCacheTelemetryRecorder], str]

_FILE_TAG_RE = re.compile(
    r'<FILE\s+path=["\']([^"\']+)["\']\s*>\s*\n?(.*?)\s*</FILE>',
    re.DOTALL | re.IGNORECASE,
)
_MD_FILE_HDR_RE = re.compile(
    r"(?:###\s*FILE:\s*|File:\s*)`?([A-Za-z0-9_./-]+\.[A-Za-z0-9]+)`?\s*\n```[A-Za-z0-9_-]*\n(.*?)```",
    re.DOTALL,
)
_INNER_FENCE_RE = re.compile(r"^```[A-Za-z0-9_-]*\s*\n(.*?)\n?```\s*$", re.DOTALL)


def read_editable_workspace_files(workspace_dir: Path) -> dict[str, str]:
    files: dict[str, str] = {}
    for fp in sorted(workspace_dir.rglob("*")):
        if not fp.is_file():
            continue
        if "__pycache__" in fp.parts:
            continue
        rel = fp.relative_to(workspace_dir).as_posix()
        if rel == "workflow_done.json" or rel.endswith(("-wal", "-shm")):
            continue
        if fp.suffix.lower() in IGNORED_SUFFIXES:
            continue
        try:
            files[rel] = fp.read_text(encoding="utf-8")
        except Exception:
            continue
    return files


def write_workspace_files_map(workspace_dir: Path, files_map: dict[str, str]) -> None:
    for rel, content in files_map.items():
        if rel in READONLY_REL_PATHS:
            continue
        fp = (workspace_dir / rel).resolve()
        if not str(fp).startswith(str(workspace_dir.resolve())):
            continue
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content, encoding="utf-8")


def format_workspace_for_prompt(files_map: dict[str, str]) -> str:
    blocks: list[str] = []
    for rel, content in sorted(files_map.items()):
        ro = " (READ-ONLY CHECK HARNESS)" if rel in READONLY_REL_PATHS else ""
        blocks.append(f"=== FILE: {rel}{ro} ===\n{content.rstrip()}\n")
    return "\n".join(blocks)


def _unwrap_fence(body: str) -> str:
    s = body.strip()
    m = _INNER_FENCE_RE.match(s)
    if m:
        return m.group(1).rstrip() + "\n"
    return s + "\n"


def parse_and_apply_coder_edits(raw_output: str, workspace_dir: Path) -> list[str]:
    """Parse `<FILE path="...">...</FILE>` (or markdown fallback) and apply safe file updates."""
    edited: list[str] = []
    matches = list(_FILE_TAG_RE.findall(raw_output or ""))
    if not matches:
        matches = list(_MD_FILE_HDR_RE.findall(raw_output or ""))

    root_res = workspace_dir.resolve()
    for rel_raw, content_raw in matches:
        rel = rel_raw.strip().lstrip("./")
        if not rel or rel in READONLY_REL_PATHS:
            continue
        fp = (workspace_dir / rel).resolve()
        if not str(fp).startswith(str(root_res)):
            continue
        cleaned = _unwrap_fence(content_raw)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(cleaned, encoding="utf-8")
        edited.append(rel)
    return edited


def _build_coder_messages(
    task_spec: dict[str, Any],
    files_block: str,
    observation_section: str,
    code_only_strict: bool = True,
) -> list[dict[str, str]]:
    sys_msg = (
        "You are an autonomous systems & web engineer fixing a live local service workspace. "
        "Output ONLY the modified file(s) using exact `<FILE path=\"relative/path.ext\">\\n...full updated file content...\\n</FILE>` "
        "blocks. Do NOT modify read-only test harnesses (`tests/test_smoke.py`, `check_cli.py`), and do NOT wrap output in prose."
        if code_only_strict
        else "You are a software engineer fixing a live local service workspace. "
        "Emit updated file(s) inside `<FILE path=\"relative/path.ext\">\\n...full updated file content...\\n</FILE>` blocks."
    )
    user_msg = (
        f"TASK ID: {task_spec['task_id']} — {task_spec['title']}\n"
        f"USER BUG REPORT:\n{task_spec['user_goal_prompt']}\n\n"
        f"LIVE OBSERVATION & TELEMETRY:\n{observation_section.strip()}\n\n"
        f"CURRENT WORKSPACE FILES:\n{files_block}\n"
        "Emit ONLY `<FILE path=\"...\">...</FILE>` block(s) with the complete fixed file content."
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


def run_episode_arm(
    arm_name: str,
    task_spec: dict[str, Any],
    workspace_dir: Path,
    sandbox: LiveEpisodeSandbox,
    coder_fn: CoderCallFn,
    vlm_fn: VLMCallFn,
    max_repair_rounds: int = 3,
) -> dict[str, Any]:
    """Execute one `(task, arm)` live repair episode (`max_repair_rounds = 3`) with full KV telemetry."""
    assert arm_name in ARM_NAMES, f"Unknown arm: {arm_name}"
    telemetry = KVCacheTelemetryRecorder()
    round_traces: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="skydive01_sql_") as sql_tmp:
        sql_path = Path(sql_tmp) / "episode_ledger.sqlite3"
        arm4_ledger = SQLiteWorldDeltaLedger(sql_path) if arm_name == "Arm_4_ZeroVLM_Delta_SQLite" else None

        # Dedicated lightweight sqlite3 table for Arm 3 structured VLM incidents
        arm3_conn = sqlite3.connect(str(Path(sql_tmp) / "arm3_vlm.sqlite3")) if arm_name == "Arm_3_InnovGated_VLM_SQLite" else None
        if arm3_conn is not None:
            arm3_conn.execute("PRAGMA journal_mode=WAL;")
            arm3_conn.execute(
                "CREATE TABLE IF NOT EXISTS vlm_incidents (round_idx INTEGER, roi_diff REAL, kv_row TEXT)"
            )
            arm3_conn.commit()

        try:
            obs = _probe_for_arm(arm_name, task_spec, workspace_dir, sandbox, round_idx=0, ledger=arm4_ledger)
            telemetry.env_wall_ms += float(obs["env_wall_ms"])
            if obs["stall_interrupt_ms"] is not None:
                telemetry.hang_interrupt_samples_ms.append(float(obs["stall_interrupt_ms"]))

            if arm4_ledger is not None:
                init_e = _compute_arm4_energy(obs)
                arm4_ledger.try_commit_workspace(0, init_e, read_editable_workspace_files(workspace_dir))

            prev_round_frame = None
            for r_idx in range(max_repair_rounds):
                telemetry.repair_rounds_used = r_idx + 1
                files_map = read_editable_workspace_files(workspace_dir)
                files_block = format_workspace_for_prompt(files_map)

                obs_text, vlm_report_txt = _build_arm_observation_and_maybe_call_vlm(
                    arm_name=arm_name,
                    task_spec=task_spec,
                    round_idx=r_idx,
                    obs=obs,
                    vlm_fn=vlm_fn,
                    telemetry=telemetry,
                    arm3_conn=arm3_conn,
                    prev_round_frame=prev_round_frame,
                )
                if obs.get("frames_rgb"):
                    prev_round_frame = obs["frames_rgb"][-1]

                msgs = _build_coder_messages(
                    task_spec=task_spec,
                    files_block=files_block,
                    observation_section=obs_text,
                    code_only_strict=(arm_name in ("Arm_0_CLI_Coder_OOB", "Arm_3_InnovGated_VLM_SQLite", "Arm_4_ZeroVLM_Delta_SQLite")),
                )
                coder_out = coder_fn(msgs, 640, telemetry)
                edited_files = parse_and_apply_coder_edits(coder_out, workspace_dir)

                # Probe post-patch workspace state to check visible completion & Arm 4 non-regressing commit
                post_obs = _probe_for_arm(
                    arm_name, task_spec, workspace_dir, sandbox, round_idx=r_idx + 1, ledger=arm4_ledger
                )
                telemetry.env_wall_ms += float(post_obs["env_wall_ms"])

                rolled_back = False
                if arm4_ledger is not None:
                    post_e = _compute_arm4_energy(post_obs)
                    accepted = arm4_ledger.try_commit_workspace(
                        r_idx + 1, post_e, read_editable_workspace_files(workspace_dir)
                    )
                    if not accepted:
                        best_f = arm4_ledger.get_best_files()
                        if best_f is not None:
                            write_workspace_files_map(workspace_dir, best_f)
                            rolled_back = True

                round_traces.append(
                    {
                        "round_idx": r_idx,
                        "fg_returncode_before": obs["fg_returncode"],
                        "fg_timed_out_before": obs["fg_timed_out"],
                        "fg_early_interrupted_before": obs["fg_early_interrupted"],
                        "observation_fed_to_coder": obs_text[:1800],
                        "vlm_output": vlm_report_txt[:900],
                        "edited_files": edited_files,
                        "coder_raw_excerpt": coder_out[:1200],
                        "fg_returncode_after": post_obs["fg_returncode"],
                        "delta_rows_after": post_obs.get("delta_rows", []),
                        "rolled_back": rolled_back,
                    }
                )

                if _arm_visibly_clean(arm_name, post_obs, edited_files, vlm_fn, telemetry, arm3_conn, task_spec, r_idx + 1):
                    break
                obs = post_obs

            return {
                "arm": arm_name,
                "task_id": task_spec["task_id"],
                "telemetry": telemetry.to_metrics_dict(),
                "round_traces": round_traces,
            }
        finally:
            if arm4_ledger is not None:
                arm4_ledger.close()
            if arm3_conn is not None:
                arm3_conn.close()


def _probe_for_arm(
    arm_name: str,
    task_spec: dict[str, Any],
    workspace_dir: Path,
    sandbox: LiveEpisodeSandbox,
    round_idx: int,
    ledger: SQLiteWorldDeltaLedger | None,
) -> dict[str, Any]:
    if arm_name == "Arm_0_CLI_Coder_OOB":
        return sandbox.probe_live_round(
            task_spec=task_spec,
            workspace_dir=workspace_dir,
            round_idx=round_idx,
            use_browser=False,
            capture_screenshots=False,
            sample_2hz_stream=False,
            enable_early_stall_interrupt=False,
            blocking_timeout_sec=6.0,
            ledger=None,
        )
    if arm_name == "Arm_1_Static_Camera_VLM":
        return sandbox.probe_live_round(
            task_spec=task_spec,
            workspace_dir=workspace_dir,
            round_idx=round_idx,
            use_browser=True,
            capture_screenshots=True,
            sample_2hz_stream=False,
            enable_early_stall_interrupt=False,
            blocking_timeout_sec=6.0,
            ledger=None,
        )
    if arm_name in ("Arm_2_Continuous_Stream_VLM", "Arm_3_InnovGated_VLM_SQLite"):
        return sandbox.probe_live_round(
            task_spec=task_spec,
            workspace_dir=workspace_dir,
            round_idx=round_idx,
            use_browser=True,
            capture_screenshots=True,
            sample_2hz_stream=True,
            enable_early_stall_interrupt=True,
            stall_threshold_sec=1.2,
            blocking_timeout_sec=6.0,
            ledger=None,
        )
    # Arm_4_ZeroVLM_Delta_SQLite (`0` screenshots, `0` VLM calls!)
    return sandbox.probe_live_round(
        task_spec=task_spec,
        workspace_dir=workspace_dir,
        round_idx=round_idx,
        use_browser=True,
        capture_screenshots=False,
        sample_2hz_stream=True,
        enable_early_stall_interrupt=True,
        stall_threshold_sec=1.2,
        blocking_timeout_sec=6.0,
        ledger=ledger,
    )


def _compute_arm4_energy(obs: dict[str, Any]) -> float:
    fg_pen = 10.0 if int(obs["fg_returncode"]) != 0 else 0.0
    return fg_pen + float(len(obs.get("delta_rows", [])))


def _format_fg_cli_block(obs: dict[str, Any], include_sigint_detail: bool) -> str:
    if obs["fg_timed_out"]:
        return "FOREGROUND_CMD_STATUS: TIMEOUT after 6000ms (process hung without completing; output truncated).\n"
    if obs["fg_early_interrupted"] and include_sigint_detail:
        return (
            f"FOREGROUND_CMD_STATUS: EARLY_STALL_INTERRUPTED at {obs['stall_interrupt_ms']:.0f}ms (SIGINT sent).\n"
            f"PTY_PARTIAL_OUTPUT_AND_TRACE:\n{obs['fg_output'].strip()}\n"
        )
    return (
        f"FOREGROUND_CMD_STATUS: exit_code={obs['fg_returncode']}\n"
        f"FOREGROUND_STDOUT_STDERR:\n{obs['fg_output'].strip()}\n"
    )


def _vlm_flags_ui_defect(vlm_txt: str) -> bool:
    u = (vlm_txt or "").upper()
    if "UI_STATUS: HEALTHY" in u or "STATUS=HEALTHY" in u or "NO VISUAL DEFECT" in u:
        return False
    for kw in ("DEFECT", "ERROR", "BLOCKED", "INVISIBLE", "OVERLAP", "MISSING", "OFFSCREEN", "BROKEN", "DISABLED"):
        if kw in u:
            return True
    return False


def _build_arm_observation_and_maybe_call_vlm(
    arm_name: str,
    task_spec: dict[str, Any],
    round_idx: int,
    obs: dict[str, Any],
    vlm_fn: VLMCallFn,
    telemetry: KVCacheTelemetryRecorder,
    arm3_conn: sqlite3.Connection | None,
    prev_round_frame: Any = None,
) -> tuple[str, str]:
    is_stratum_a = task_spec["stratum"] == "A_Backend"

    if arm_name == "Arm_0_CLI_Coder_OOB":
        return _format_fg_cli_block(obs, include_sigint_detail=False), ""

    if arm_name == "Arm_1_Static_Camera_VLM":
        fg_txt = _format_fg_cli_block(obs, include_sigint_detail=False)
        vlm_txt = ""
        if obs["frames_rgb"]:
            img = Image.fromarray(obs["frames_rgb"][0])
            vlm_prompt = (
                f"Inspect this static 1280x720 browser screenshot for task '{task_spec['title']}'. "
                "Start with `UI_STATUS: HEALTHY` if all controls look normal and legible, or `UI_STATUS: DEFECT` "
                "if any button/banner/modal is overlapping, clipped, missing, or broken, then describe what you see."
            )
            telemetry.sensor_wakeups += 1
            vlm_txt = vlm_fn([img], vlm_prompt, 192, telemetry)
            if is_stratum_a and _vlm_flags_ui_defect(vlm_txt):
                telemetry.ui_world_alert_count += 1
        combined = f"{fg_txt}\nSTATIC_SCREENSHOT_VLM_REPORT:\n{vlm_txt}"
        return combined, vlm_txt

    if arm_name == "Arm_2_Continuous_Stream_VLM":
        fg_txt = _format_fg_cli_block(obs, include_sigint_detail=True)
        imgs = [Image.fromarray(arr) for arr in obs["frames_rgb"][:4]]
        pane_stream = (
            f"PANE_A_UP={obs['pane_a_up']} (port={obs['frontend_port']}), PANE_B_UP={obs['pane_b_up']} (port={obs['api_port']})\n"
            f"PANE_B_STDERR:\n{obs['pane_b_stderr'].strip() or '(empty)'}\n"
            f"DEVTOOLS_EVENTS:\n" + ("\n".join(f"{a}:{b}:{c}" for a, b, c in obs["devtools_items"]) or "(none)")
        )
        vlm_txt = ""
        if imgs:
            vlm_prompt = (
                f"You are watching a continuous 2 Hz ({len(imgs)}-frame) 1280x720 desktop video stream plus live "
                f"terminal/DevTools logs for '{task_spec['title']}'.\n{pane_stream[:900]}\n"
                "Start with `UI_STATUS: HEALTHY` or `UI_STATUS: DEFECT`, then provide natural-language debugging guidance."
            )
            telemetry.sensor_wakeups += 1
            vlm_txt = vlm_fn(imgs, vlm_prompt, 224, telemetry)
            if is_stratum_a and _vlm_flags_ui_defect(vlm_txt):
                telemetry.ui_world_alert_count += 1
        combined = f"{fg_txt}\n{pane_stream}\nCONTINUOUS_2HZ_VLM_PROSE_GUIDANCE:\n{vlm_txt}"
        return combined, vlm_txt

    if arm_name == "Arm_3_InnovGated_VLM_SQLite":
        fg_txt = _format_fg_cli_block(obs, include_sigint_detail=True)
        frames = obs["frames_rgb"]
        seq_for_diff = ([prev_round_frame] + list(frames)) if prev_round_frame is not None else list(frames)
        max_diff = 0.0
        best_crop: Image.Image | None = None
        for idx in range(1, len(seq_for_diff)):
            frac, crop_im = compute_frame_diff_and_crop(seq_for_diff[idx - 1], seq_for_diff[idx], pad_px=32)
            if frac > max_diff:
                max_diff = frac
                best_crop = crop_im

        has_console_or_net = len(obs["devtools_items"]) > 0
        vlm_txt = ""
        sqlite_rows_txt = "(0 VLM innovation wakeups — static frame diff <= 1.5% and 0 DevTools anomalies)"
        if (max_diff > 0.015 or has_console_or_net) and frames:
            roi_img = best_crop if best_crop is not None else Image.fromarray(frames[-1])
            dt_summary = "; ".join(f"{b}:{c}" for _, b, c in obs["devtools_items"][:3]) or "pixel_roi_change"
            vlm_prompt = (
                f"Innovation gate triggered (roi_diff={max_diff:.3f}, events={dt_summary[:260]}). "
                "Inspect this cropped UI region and output ONLY one compact single-line `KEY=VALUE` record: "
                "`STATUS=DEFECT|HEALTHY; SURFACE=...; SYMPTOM=...; TARGET=...` (zero conversational prose)."
            )
            telemetry.sensor_wakeups += 1
            vlm_txt = vlm_fn([roi_img], vlm_prompt, 96, telemetry).replace("\n", " ").strip()
            if is_stratum_a and _vlm_flags_ui_defect(vlm_txt):
                telemetry.ui_world_alert_count += 1
            if arm3_conn is not None:
                arm3_conn.execute(
                    "INSERT INTO vlm_incidents (round_idx, roi_diff, kv_row) VALUES (?, ?, ?)",
                    (int(round_idx), float(max_diff), vlm_txt[:280]),
                )
                arm3_conn.commit()
                fetched = arm3_conn.execute(
                    "SELECT roi_diff, kv_row FROM vlm_incidents WHERE round_idx = ?", (int(round_idx),)
                ).fetchall()
                sqlite_rows_txt = "\n".join(f"[roi_diff={r[0]:.3f}] {r[1]}" for r in fetched)

        pane_b_block = ""
        if obs["pane_b_stderr"].strip() or obs["devtools_items"]:
            pane_b_block = (
                f"\nLISTENING_PORTS: FRONTEND_PORT={obs['frontend_port']} (UP={obs['pane_a_up']}), "
                f"API_PORT={obs['api_port']} (UP={obs['pane_b_up']})\n"
                f"PANE_B_NEW_STDERR:\n{obs['pane_b_stderr'].strip() or '(none)'}\n"
                f"DEVTOOLS_ANOMALIES:\n" + ("\n".join(f"{b}: {c}" for _, b, c in obs["devtools_items"]) or "(none)")
            )
        combined = f"{fg_txt}\nSQLITE_VLM_INCIDENTS:\n{sqlite_rows_txt}{pane_b_block}"
        return combined, vlm_txt

    # Arm_4_ZeroVLM_Delta_SQLite (`0` VLM tokens!)
    fg_txt = _format_fg_cli_block(obs, include_sigint_detail=True)
    d_rows = obs.get("delta_rows", [])
    if d_rows:
        telemetry.sensor_wakeups += 1
        non_pty_alerts = sum(1 for r in d_rows if r["surface"] in ("UI_DOM", "DEVTOOLS_CONSOLE", "DEVTOOLS_NET"))
        if is_stratum_a:
            telemetry.ui_world_alert_count += non_pty_alerts
        sql_fmt = "\n".join(
            f"  - [{r['surface']} :: {r['delta_kind']}] {r['compact_payload']}"
            for r in d_rows
        )
        sql_section = f"SQLITE_WORLD_DELTAS (`SELECT surface, delta_kind, compact_payload FROM world_deltas` — {len(d_rows)} row(s)):\n{sql_fmt}"
    else:
        sql_section = "SQLITE_WORLD_DELTAS: 0 rows (`Delta S_t == 0` — UI DOM hit-tests, contrast, DevTools, and daemons nominal)."
    return f"{fg_txt}\n{sql_section}", ""


def _arm_visibly_clean(
    arm_name: str,
    post_obs: dict[str, Any],
    edited_files: list[str],
    vlm_fn: VLMCallFn,
    telemetry: KVCacheTelemetryRecorder,
    arm3_conn: sqlite3.Connection | None,
    task_spec: dict[str, Any],
    next_round_idx: int,
) -> bool:
    """Determine whether the episode's visible check surface is now clean so the agent stops."""
    if not edited_files:
        return False
    if int(post_obs["fg_returncode"]) != 0:
        return False
    if not post_obs["pane_a_up"] and task_spec.get("pane_a_script"):
        return False
    if not post_obs["pane_b_up"] and task_spec.get("pane_b_script"):
        return False

    if arm_name == "Arm_0_CLI_Coder_OOB":
        # CLI coder only sees foreground return code & daemon startup
        return True

    if arm_name == "Arm_4_ZeroVLM_Delta_SQLite":
        return len(post_obs.get("delta_rows", [])) == 0

    if arm_name == "Arm_3_InnovGated_VLM_SQLite":
        return len(post_obs["devtools_items"]) == 0 and not _has_pane_b_error(post_obs["pane_b_stderr"])

    # Arm 1 & Arm 2: clean if foreground RC == 0, 0 DevTools errors, and 0 Pane B errors
    if arm_name == "Arm_2_Continuous_Stream_VLM":
        return len(post_obs["devtools_items"]) == 0 and not _has_pane_b_error(post_obs["pane_b_stderr"])

    # Arm 1 static camera only sees foreground RC (no DevTools/Pane B stream)
    return True


def _has_pane_b_error(stderr_txt: str) -> bool:
    for ln in (stderr_txt or "").splitlines():
        s = ln.strip()
        if s and "Listening on 127.0.0.1:" not in s:
            return True
    return False
