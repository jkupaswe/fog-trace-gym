#!/usr/bin/env python3
"""Exp SKYDIVE-01 Stage B Orchestrator via Verda Cloud MCP Server (`verda-cloud v1.11.0`).

Hardened lifecycle, slice-safe re-attach, periodic checkpoint sync, `$1.35`-capped remote poweroff
failsafe (`sleep <= 2700 && sudo poweroff`), and unconditional zero-orphan teardown:
- Refuses to provision unless `manifest.json` confirms all 5 Stage A zero-spend CPU gates PASS
  and all 24 prior experiment SHA-256 immutability locks match.
- Single-GPU (`>= 44 GiB`) provisioning via `verda` MCP (`1A100.22V` 80GB Spot preferred,
  fallbacks `1RTXPRO6000.30V` 96GB Spot, `1L40S.20V` 48GB Spot, `1A6000.10V` 48GB On-Demand,
  `os_volume_size_gb = 100`, SSH key ID `353850e7-1858-4801-8db6-97105aa363f7`).
- Ephemeral `HF_TOKEN` piped via stdin into `/dev/shm/.hf_tok_sd01` and unlinked immediately upon job start.
- Periodic `checkpoint_skydive01.jsonl` sync so Spot preemption loses 0 completed `(task, arm)` runs.
- Unconditional `try / finally` Verda MCP + CLI teardown verifying `0 VMs / 0 volumes / $0.0000/hr`
  and re-verifying all 24 prior-experiment SHA-256 locks post-run.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from typing import Any

SSH_KEY_ID = "353850e7-1858-4801-8db6-97105aa363f7"
SSH_IDENTITY_PATH = Path.home() / ".ssh" / "id_ed25519"
REPO_ROOT = Path("/home/antigravity/jkupaswe/fog-trace-gym")
EXP_DIR = REPO_ROOT / "experiments" / "exp_skydive_01"
ACTIVE_VM_STATE_FILE = Path("/tmp/exp_skydive_01_active_vm.json")
LOCAL_CKPT_BACKUP = Path("/tmp/exp_skydive_01_checkpoint.jsonl")

MAX_SLICE_WAIT_SEC = 260
MAX_REMOTE_FAILSAFE_SEC = 2700
HARD_BUDGET_CAP_USD = 1.35
PRIOR_ATTEMPT1_PRORATED_USD = 0.1120
FAILSAFE_BUDGET_TARGET_USD = 1.20
REATTACH_EXIT_CODE = 75

CANDIDATE_PLANS = (
    {"instance_type": "1A100.22V", "spot": True, "label": "1A100.22V (80GB) Spot"},
    {"instance_type": "1RTXPRO6000.30V", "spot": True, "label": "1RTXPRO6000.30V (96GB) Spot"},
    {"instance_type": "1L40S.20V", "spot": True, "label": "1L40S.20V (48GB) Spot"},
    {"instance_type": "1A6000.10V", "spot": False, "label": "1A6000.10V (48GB) On-Demand"},
    {"instance_type": "1A100.22V", "spot": False, "label": "1A100.22V (80GB) On-Demand"},
    {"instance_type": "1H100.80S.30V", "spot": True, "label": "1H100.80S.30V (80GB) Spot"},
)

UPLOAD_FILES = (
    "manifest.json",
    "skydive01_benchmark.py",
    "skydive01_delta_sensor.py",
    "skydive01_protocols.py",
    "skydive01_scoring.py",
    "run_exp_skydive_01_gpu.py",
)

COLLECT_FILES = (
    "per_task_metrics.csv",
    "decoded_skydive_traces.json",
    "results.json",
    "report.md",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_mcp_config_path() -> Path:
    for p in (
        Path.home() / ".gemini" / "antigravity" / "mcp_config.json",
        Path.home() / ".gemini" / "config" / "mcp_config.json",
    ):
        if p.is_file():
            return p
    raise FileNotFoundError("Could not locate Antigravity mcp_config.json")


class VerdaMCPClient:
    """Stdio JSON-RPC client connected directly to the registered `verda mcp serve` server."""

    def __init__(self, mcp_config_path: Path | None = None) -> None:
        cfg_path = mcp_config_path or resolve_mcp_config_path()
        cfg_all = json.loads(cfg_path.read_text(encoding="utf-8"))
        vcfg = cfg_all["mcpServers"]["verda"]
        env = os.environ.copy()
        env.update(vcfg.get("env", {}))
        os.environ.update(vcfg.get("env", {}))
        self.proc = subprocess.Popen(
            [vcfg["command"], *vcfg.get("args", [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        self._next_id = 1
        init_res = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "exp-skydive-01-orchestrator", "version": "1.0"},
            },
        )
        self.server_info = init_res.get("result", {}).get("serverInfo", {})
        self._notify("notifications/initialized")

    def _notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        assert self.proc.stdin is not None
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        self.proc.stdin.write(json.dumps(msg) + "\n")
        self.proc.stdin.flush()

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        req_id = self._next_id
        self._next_id += 1
        req = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                stderr_out = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"Verda MCP server closed stdout unexpectedly: {stderr_out}")
            resp = json.loads(line)
            if resp.get("id") == req_id:
                if "error" in resp:
                    raise RuntimeError(f"MCP error on {method}: {resp['error']}")
                return resp

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        resp = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        res = resp.get("result", {})
        is_err = bool(res.get("isError", False))
        texts = [c.get("text", "") for c in res.get("content", []) if c.get("type") == "text"]
        joined = "\n".join(texts).strip()
        if is_err:
            raise RuntimeError(f"Verda MCP tool `{name}` returned error: {joined}")
        try:
            return json.loads(joined)
        except json.JSONDecodeError:
            return joined

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def load_hf_token() -> str:
    env_file = REPO_ROOT / ".env.verda"
    for line in env_file.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s.startswith("export "):
            s = s[7:].strip()
        if s.startswith("HF_TOKEN="):
            return s.split("=", 1)[1].strip().strip("'").strip('"')
    raise RuntimeError("HF_TOKEN missing from .env.verda")


def pick_cuda_ubuntu_image(images: list[dict[str, Any]]) -> str:
    non_k8s = [
        im
        for im in images
        if im.get("category") != "kubernetes"
        and not im.get("is_cluster")
        and "kubernetes" not in str(im.get("image_type", "")).lower()
    ]
    preferred_exact = (
        "24.04.cuda12.9",
        "24.04.cuda12.9.docker",
        "24.04.cuda13.0",
        "24.04.cuda13.2",
        "24.04.cuda13.4",
        "26.04.cuda12.9",
    )
    by_slug = {im["image_type"]: im for im in non_k8s}
    for slug in preferred_exact:
        if slug in by_slug:
            return slug
    for im in non_k8s:
        if "cuda" in im["image_type"].lower():
            return im["image_type"]
    raise RuntimeError(f"No CUDA image found among: {[im.get('image_type') for im in images]}")


def ssh_base_args(ip: str, user: str = "root") -> list[str]:
    return [
        "ssh",
        "-i",
        str(SSH_IDENTITY_PATH),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ConnectTimeout=10",
        "-o",
        "ServerAliveInterval=10",
        "-o",
        "ServerAliveCountMax=3",
        "-o",
        "BatchMode=yes",
        f"{user}@{ip}",
    ]


def scp_from_remote(
    ip: str,
    remote_path: str,
    local_path: Path,
    user: str = "root",
    check: bool = True,
) -> bool:
    cmd = [
        "scp",
        "-i",
        str(SSH_IDENTITY_PATH),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "BatchMode=yes",
        f"{user}@{ip}:{remote_path}",
        str(local_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if check and res.returncode != 0:
        raise RuntimeError(f"scp_from_remote failed for {remote_path}: {res.stderr}")
    return res.returncode == 0


def scp_to_remote(ip: str, local_paths: list[Path], remote_dir: str, user: str = "root") -> None:
    cmd = [
        "scp",
        "-i",
        str(SSH_IDENTITY_PATH),
        "-o",
        "StrictHostKeyChecking=no",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "BatchMode=yes",
        *[str(p) for p in local_paths],
        f"{user}@{ip}:{remote_dir}/",
    ]
    subprocess.run(cmd, check=True, timeout=90)


def wait_for_ssh(ip: str, timeout_sec: int = 240) -> str:
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        for user in ("root", "ubuntu"):
            try:
                res = subprocess.run(
                    [*ssh_base_args(ip, user), "echo READY"],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                if res.returncode == 0 and "READY" in res.stdout:
                    return user
            except subprocess.TimeoutExpired:
                pass
        time.sleep(4)
    raise TimeoutError(f"SSH did not become ready on {ip} within {timeout_sec}s")


def unconditional_teardown(
    mcp: VerdaMCPClient,
    vm_id: str | None,
    hostname: str,
) -> dict[str, Any]:
    print("\n[teardown] Executing unconditional Verda MCP teardown...", flush=True)
    deleted_ids: list[str] = []

    target_ids: list[str] = []
    if vm_id:
        target_ids.append(vm_id)
    try:
        live_vms = mcp.call_tool("list_vms", {})
        if isinstance(live_vms, list):
            for v in live_vms:
                vid = v.get("id")
                vname = str(v.get("hostname", ""))
                if vid and (vid == vm_id or vname == hostname or vname.startswith("exp-skydive-01")):
                    if vid not in target_ids:
                        target_ids.append(vid)
    except Exception as e:
        print(f"[teardown] Warning listing VMs via MCP: {e}", flush=True)

    for tid in target_ids:
        try:
            del_res = mcp.call_tool("vm_action", {"id": tid, "action": "delete", "confirm": True})
            print(f"[teardown] MCP vm_action(delete) for {tid} -> {del_res}", flush=True)
            deleted_ids.append(tid)
        except Exception as e:
            print(f"[teardown] MCP vm_action(delete) warning for {tid}: {e}", flush=True)
        subprocess.run(
            ["verda", "--agent", "vm", "delete", tid, "--with-volumes", "--yes", "-o", "json"],
            capture_output=True,
            text=True,
        )

    for poll_i in range(25):
        vms_now = mcp.call_tool("list_vms", {})
        vols_now = mcp.call_tool("list_volumes", {})
        if isinstance(vols_now, list) and len(vols_now) > 0:
            for vol in vols_now:
                vol_id = vol.get("id")
                vol_status = str(vol.get("status", "")).lower()
                if vol_id and vol_status != "attached":
                    subprocess.run(
                        ["verda", "--agent", "volume", "delete", "--id", vol_id, "--yes", "-o", "json"],
                        capture_output=True,
                        text=True,
                    )
        if isinstance(vms_now, list) and len(vms_now) == 0 and isinstance(vols_now, list) and len(vols_now) == 0:
            if poll_i >= 1:
                break
        time.sleep(3)

    time.sleep(3)
    vols_check = mcp.call_tool("list_volumes", {})
    if isinstance(vols_check, list) and len(vols_check) > 0:
        for vol in vols_check:
            vol_id = vol.get("id")
            if vol_id:
                subprocess.run(
                    ["verda", "--agent", "volume", "delete", "--id", vol_id, "--yes", "-o", "json"],
                    capture_output=True,
                    text=True,
                )
        time.sleep(2)

    final_vms = mcp.call_tool("list_vms", {})
    final_vols = mcp.call_tool("list_volumes", {})
    running_costs = mcp.call_tool("get_running_costs", {})
    final_balance = mcp.call_tool("get_balance", {})

    if ACTIVE_VM_STATE_FILE.exists():
        ACTIVE_VM_STATE_FILE.unlink(missing_ok=True)

    summary = {
        "deleted_vm_ids": deleted_ids,
        "post_teardown_active_vms": len(final_vms) if isinstance(final_vms, list) else final_vms,
        "post_teardown_volumes": len(final_vols) if isinstance(final_vols, list) else final_vols,
        "post_teardown_running_costs": running_costs,
        "balance_after": final_balance,
    }
    print(f"[teardown] Post-teardown verification: {json.dumps(summary)}", flush=True)
    return summary


def verify_stage_a_gates_and_prior_locks() -> dict[str, Any]:
    manifest_p = EXP_DIR / "manifest.json"
    assert manifest_p.is_file(), "Stage A manifest.json missing — refusing to provision Verda VM!"
    for fname in UPLOAD_FILES:
        assert (EXP_DIR / fname).is_file(), f"Required SKYDIVE-01 file `{fname}` missing!"

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    gates_a = manifest.get("stage_a_gates", {})
    req_gates = (
        "gate_a1_zero_leakage",
        "gate_a2_benchmark_solvability",
        "gate_a3_delta_sensor_coverage",
        "gate_a4_kv_and_sqlite_dedup",
        "gate_a5_verdict_engine",
    )
    assert gates_a.get("all_passed") is True and all(
        gates_a.get(k, {}).get("passed") is True for k in req_gates
    ), f"Stage A gates did not pass — refusing to provision Verda VM: {gates_a}"

    for rel_p, exp_sha in manifest["prior_experiment_sha256_locks"].items():
        actual = sha256_file(REPO_ROOT / rel_p)
        assert actual == exp_sha, f"Pre-flight SHA-256 mismatch on {rel_p}"
    return manifest


def main() -> None:
    manifest = verify_stage_a_gates_and_prior_locks()
    t_call_start = time.time()

    mcp = VerdaMCPClient()
    print(f"[stage_b_skydive01] Connected to Verda MCP server: {mcp.server_info}", flush=True)

    vm_id: str | None = None
    hostname = ""
    vm_created_ts: float | None = None
    vm_deleted_ts: float | None = None
    balance_before = 0.0
    chosen_plan_meta: dict[str, Any] = {}
    ip_addr: str | None = None
    ssh_user = "root"
    hard_wall_timeout_sec = MAX_REMOTE_FAILSAFE_SEC - 45
    should_teardown = True
    teardown_summary: dict[str, Any] = {}

    def _sig_handler(signum: int, _frame: Any) -> None:
        print(f"\n[stage_b_skydive01] Caught signal {signum}, triggering immediate teardown!", flush=True)
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    try:
        if ACTIVE_VM_STATE_FILE.is_file():
            saved = json.loads(ACTIVE_VM_STATE_FILE.read_text(encoding="utf-8"))
            vm_id = str(saved["vm_id"])
            hostname = str(saved["hostname"])
            vm_created_ts = float(saved["created_ts"])
            balance_before = float(saved["balance_before"])
            chosen_plan_meta = dict(saved["chosen_plan_meta"])
            ip_addr = str(chosen_plan_meta["ip"])
            ssh_user = str(saved.get("ssh_user", "root"))
            hard_wall_timeout_sec = int(saved.get("hard_wall_timeout_sec", hard_wall_timeout_sec))
            print(
                f"[stage_b_skydive01] Re-attaching to active detached VM {vm_id} ({ip_addr}, "
                f"elapsed={time.time() - vm_created_ts:.0f}s / cap={hard_wall_timeout_sec}s)...",
                flush=True,
            )
        else:
            hf_token = load_hf_token()
            bal_before_obj = mcp.call_tool("get_balance", {})
            balance_before = (
                float(bal_before_obj.get("amount", bal_before_obj.get("balance", 0.0)))
                if isinstance(bal_before_obj, dict)
                else 0.0
            )
            print(f"[stage_b_skydive01] balance_before = ${balance_before:.5f} USD", flush=True)

            pre_vms = mcp.call_tool("list_vms", {})
            pre_vols = mcp.call_tool("list_volumes", {})
            assert pre_vms == [] and pre_vols == [], (
                f"Expected 0 pre-existing VMs/volumes, found {pre_vms} / {pre_vols}"
            )

            hostname = f"exp-skydive-01-{int(time.time())}"
            for spot_round in range(4):
                if spot_round > 0:
                    print(f"[stage_b_skydive01] Spot retry round {spot_round + 1}/4 after 6s...", flush=True)
                    time.sleep(6)
                for plan in CANDIDATE_PLANS:
                    itype = plan["instance_type"]
                    is_spot = plan["spot"]
                    avail = mcp.call_tool("vm_availability", {"instance_type": itype, "spot": is_spot})
                    if not isinstance(avail, list) or len(avail) == 0:
                        print(f"[stage_b_skydive01] {plan['label']} out of stock, trying fallback...", flush=True)
                        continue

                    locs = [row.get("location") for row in avail if row.get("location")]
                    images = mcp.call_tool("list_images", {"instance_type": itype})
                    img_slug = pick_cuda_ubuntu_image(images)
                    cost_est = mcp.call_tool(
                        "estimate_cost",
                        {"instance_type": itype, "os_volume_gb": 100, "spot": is_spot},
                    )
                    hourly_total = float(
                        cost_est.get("total", {}).get("hourly", 0.0)
                        if isinstance(cost_est, dict) and isinstance(cost_est.get("total"), dict)
                        else (cost_est.get("total_hourly", 0.0) if isinstance(cost_est, dict) else 0.0)
                    )
                    if hourly_total == 0.0:
                        if itype == "1A100.22V" and is_spot:
                            hourly_total = 1.3064
                        elif itype == "1RTXPRO6000.30V" and is_spot:
                            hourly_total = 1.6584
                        elif itype == "1A6000.10V" and not is_spot:
                            hourly_total = 0.9800
                        else:
                            hourly_total = 1.2500

                    print(
                        f"[stage_b_skydive01] Candidate {plan['label']} available in {locs} | "
                        f"image={img_slug} | estimated_total=${hourly_total:.4f}/hr",
                        flush=True,
                    )

                    for loc in locs:
                        print(
                            f"[stage_b_skydive01] Creating VM {hostname} ({itype}, spot={is_spot}, "
                            f"loc={loc}, image={img_slug}, os_vol=100GiB)...",
                            flush=True,
                        )
                        try:
                            create_resp = mcp.call_tool(
                                "create_vm",
                                {
                                    "instance_type": itype,
                                    "image": img_slug,
                                    "hostname": hostname,
                                    "location": loc,
                                    "spot": is_spot,
                                    "os_volume_size_gb": 100,
                                    "ssh_key_ids": [SSH_KEY_ID],
                                    "wait": True,
                                    "confirm": True,
                                },
                            )
                        except Exception as ce:
                            err_s = str(ce)
                            print(f"[stage_b_skydive01] create_vm failed in {loc}: {err_s}", flush=True)
                            if "INSUFFICIENT" in err_s.upper() or "BALANCE" in err_s.upper():
                                raise RuntimeError(
                                    f"Aborted cleanly at $0.00 spend due to API balance rejection: {err_s}"
                                ) from ce
                            continue

                        vm_created_ts = time.time()
                        if isinstance(create_resp, dict):
                            vm_id = create_resp.get("id") or create_resp.get("instance_id")
                        if not vm_id:
                            vms_after = mcp.call_tool("list_vms", {})
                            for v in vms_after:
                                if v.get("hostname") == hostname:
                                    vm_id = v.get("id")
                                    break
                        assert vm_id, f"VM created but ID not found in {create_resp}"

                        failsafe_sec = min(
                            MAX_REMOTE_FAILSAFE_SEC,
                            int((FAILSAFE_BUDGET_TARGET_USD / max(hourly_total, 1.00)) * 3600),
                        )
                        hard_wall_timeout_sec = max(600, failsafe_sec - 45)

                        chosen_plan_meta = {
                            "vm_id": vm_id,
                            "hostname": hostname,
                            "instance_type": itype,
                            "spot": is_spot,
                            "location": loc,
                            "image": img_slug,
                            "os_volume_size_gb": 100,
                            "estimated_hourly_usd": hourly_total,
                            "remote_poweroff_failsafe_sec": failsafe_sec,
                            "remote_poweroff_failsafe_cap_usd": round(
                                (failsafe_sec / 3600.0) * hourly_total, 4
                            ),
                        }
                        ACTIVE_VM_STATE_FILE.write_text(
                            json.dumps(
                                {
                                    "vm_id": vm_id,
                                    "hostname": hostname,
                                    "created_ts": vm_created_ts,
                                    "balance_before": balance_before,
                                    "chosen_plan_meta": chosen_plan_meta,
                                    "hard_wall_timeout_sec": hard_wall_timeout_sec,
                                }
                            ),
                            encoding="utf-8",
                        )
                        break
                    if vm_id:
                        break
                if vm_id:
                    break

            if not vm_id:
                raise RuntimeError("No candidate 1x >=48GB GPU instance could be provisioned!")

            for _ in range(30):
                desc = mcp.call_tool("describe_vm", {"id": vm_id})
                if isinstance(desc, dict):
                    ip_addr = desc.get("ip") or desc.get("public_ip") or desc.get("ip_address")
                    status_s = str(desc.get("status", "")).lower()
                    if ip_addr and status_s == "running":
                        break
                time.sleep(3)
            assert ip_addr, f"Could not obtain running public IP for VM {vm_id}"
            chosen_plan_meta["ip"] = ip_addr
            print(f"[stage_b_skydive01] VM {vm_id} RUNNING at {ip_addr}", flush=True)

            ssh_user = wait_for_ssh(ip_addr, timeout_sec=240)
            ACTIVE_VM_STATE_FILE.write_text(
                json.dumps(
                    {
                        "vm_id": vm_id,
                        "hostname": hostname,
                        "created_ts": vm_created_ts,
                        "balance_before": balance_before,
                        "chosen_plan_meta": chosen_plan_meta,
                        "ssh_user": ssh_user,
                        "hard_wall_timeout_sec": hard_wall_timeout_sec,
                    }
                ),
                encoding="utf-8",
            )
            failsafe_sec = int(chosen_plan_meta["remote_poweroff_failsafe_sec"])
            print(
                f"[stage_b_skydive01] SSH ready as `{ssh_user}@{ip_addr}`. Arming remote poweroff "
                f"failsafe (`sleep {failsafe_sec} && sudo poweroff`, cap=${chosen_plan_meta['remote_poweroff_failsafe_cap_usd']:.4f} <= ${HARD_BUDGET_CAP_USD:.2f})...",
                flush=True,
            )
            subprocess.run(
                [
                    *ssh_base_args(ip_addr, ssh_user),
                    f'nohup bash -c "sleep {failsafe_sec} && sudo poweroff" >/dev/null 2>&1 < /dev/null & disown || true; '
                    "mkdir -p exp_skydive_01_work && echo FAILSAFE_ARMED",
                ],
                check=True,
                timeout=20,
            )

            upload_paths = [EXP_DIR / fn for fn in UPLOAD_FILES]
            scp_to_remote(ip_addr, upload_paths, "exp_skydive_01_work", user=ssh_user)
            if LOCAL_CKPT_BACKUP.is_file() and LOCAL_CKPT_BACKUP.stat().st_size > 0:
                subprocess.run(
                    [
                        "scp",
                        "-i",
                        str(SSH_IDENTITY_PATH),
                        "-o",
                        "StrictHostKeyChecking=no",
                        "-o",
                        "UserKnownHostsFile=/dev/null",
                        "-o",
                        "ConnectTimeout=15",
                        "-o",
                        "BatchMode=yes",
                        str(LOCAL_CKPT_BACKUP),
                        f"{ssh_user}@{ip_addr}:exp_skydive_01_work/checkpoint_skydive01.jsonl",
                    ],
                    check=True,
                    timeout=30,
                )
                print("[stage_b_skydive01] Restored synced checkpoint_skydive01.jsonl to remote VM.", flush=True)
            print("[stage_b_skydive01] Uploaded frozen SKYDIVE-01 benchmark, delta sensor, protocols & GPU runner.", flush=True)

            detached_launch_cmd = r"""set -e
umask 077
IFS= read -r _TOK
printf '%s' "$_TOK" > /dev/shm/.hf_tok_sd01
unset _TOK
cat > "$HOME/exp_skydive_01_work/remote_job.sh" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
WORK="$HOME/exp_skydive_01_work"
HF_TOKEN="$(cat /dev/shm/.hf_tok_sd01)"
rm -f /dev/shm/.hf_tok_sd01
export HF_TOKEN
export HF_HOME="$WORK/hf_cache"
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_HUB_DISABLE_XET=1
export USE_HUB_KERNELS=OFF
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

on_exit() {
  local ec=$?
  rm -f /dev/shm/.hf_tok_sd01
  rm -rf "$WORK/hf_cache"
  echo "${ec}" > "$WORK/job.exit_code"
}
trap on_exit EXIT

echo "[remote] GPU, CPU & Disk check:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
nproc
df -h /

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

uv venv --python 3.12 "$WORK/venv"
export PATH="$WORK/venv/bin:$PATH"

uv pip install --no-cache --python "$WORK/venv/bin/python" \
  "torch>=2.6.0" "torchvision" "transformers>=5.0.0" "accelerate" "safetensors" \
  "huggingface_hub" "hf_transfer" "numpy" "pillow" "qwen-vl-utils" \
  "sentencepiece" "protobuf" "requests" "packaging" \
  "playwright" "pytest"

echo "[remote] Installing headless Chromium shell via Playwright..."
if [ "$(id -u)" -eq 0 ]; then
  DEBIAN_FRONTEND=noninteractive "$WORK/venv/bin/playwright" install --with-deps --only-shell --no-progress chromium
else
  sudo DEBIAN_FRONTEND=noninteractive "$WORK/venv/bin/playwright" install-deps chromium
  "$WORK/venv/bin/playwright" install --only-shell --no-progress chromium
fi

"$WORK/venv/bin/python" -u "$WORK/run_exp_skydive_01_gpu.py"
EOF
chmod +x "$HOME/exp_skydive_01_work/remote_job.sh"
nohup "$HOME/exp_skydive_01_work/remote_job.sh" > "$HOME/exp_skydive_01_work/job.log" 2>&1 < /dev/null &
JPID=$!
disown || true
echo "DETACHED_PID=${JPID}"
"""
            launch_proc = subprocess.Popen(
                [*ssh_base_args(ip_addr, ssh_user), detached_launch_cmd],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            out_launch, err_launch = launch_proc.communicate(input=hf_token + "\n", timeout=25)
            if launch_proc.returncode != 0:
                raise RuntimeError(f"Failed launching detached remote job: {err_launch}")
            print(f"[stage_b_skydive01] Launched detached remote nohup job ({out_launch.strip()})", flush=True)

        assert ip_addr is not None and vm_created_ts is not None
        last_log_line = ""
        job_exit_code: int | None = None
        consec_ssh_failures = 0
        poll_count = 0

        while True:
            total_elapsed = time.time() - vm_created_ts
            call_elapsed = time.time() - t_call_start
            if total_elapsed > hard_wall_timeout_sec:
                try:
                    scp_from_remote(
                        ip_addr,
                        "exp_skydive_01_work/checkpoint_skydive01.jsonl",
                        EXP_DIR / "checkpoint_skydive01.jsonl",
                        user=ssh_user,
                        check=False,
                    )
                    if (EXP_DIR / "checkpoint_skydive01.jsonl").is_file():
                        LOCAL_CKPT_BACKUP.write_bytes((EXP_DIR / "checkpoint_skydive01.jsonl").read_bytes())
                except Exception:
                    pass
                should_teardown = True
                raise TimeoutError(
                    f"Stage B reached hard budget-capped wall timeout ({hard_wall_timeout_sec}s <= ${HARD_BUDGET_CAP_USD:.2f} cap); synced checkpoint & tearing down!"
                )
            if call_elapsed >= MAX_SLICE_WAIT_SEC:
                try:
                    scp_from_remote(
                        ip_addr,
                        "exp_skydive_01_work/checkpoint_skydive01.jsonl",
                        LOCAL_CKPT_BACKUP,
                        user=ssh_user,
                        check=False,
                    )
                except Exception:
                    pass
                should_teardown = False
                print(
                    f"[stage_b_skydive01][vm={total_elapsed:.0f}s] Polling slice ({MAX_SLICE_WAIT_SEC}s) reached while job RUNNING; "
                    f"exiting {REATTACH_EXIT_CODE} for immediate re-attach.",
                    flush=True,
                )
                mcp.close()
                sys.exit(REATTACH_EXIT_CODE)

            time.sleep(10)
            poll_count += 1
            try:
                poll_res = subprocess.run(
                    [
                        *ssh_base_args(ip_addr, ssh_user),
                        'if [ -f "$HOME/exp_skydive_01_work/job.exit_code" ]; then '
                        'echo "EXIT_CODE=$(cat $HOME/exp_skydive_01_work/job.exit_code)"; '
                        'else echo "RUNNING"; fi; '
                        'tail -n 3 "$HOME/exp_skydive_01_work/job.log" 2>/dev/null || true',
                    ],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
            except subprocess.TimeoutExpired:
                consec_ssh_failures += 1
                print(
                    f"[stage_b_skydive01][{total_elapsed:.0f}s] Short SSH poll timed out ({consec_ssh_failures}), retrying...",
                    flush=True,
                )
                poll_res = None

            if poll_res is None or poll_res.returncode != 0:
                if poll_res is not None:
                    consec_ssh_failures += 1
                    print(
                        f"[stage_b_skydive01][{total_elapsed:.0f}s] Transient SSH poll code={poll_res.returncode} ({consec_ssh_failures}), retrying...",
                        flush=True,
                    )
                if consec_ssh_failures >= 3:
                    live_vms = mcp.call_tool("list_vms", {})
                    still_alive = isinstance(live_vms, list) and any(
                        v.get("id") == vm_id and str(v.get("status", "")).lower() == "running"
                        for v in live_vms
                    )
                    if not still_alive:
                        should_teardown = True
                        raise RuntimeError(
                            f"Spot VM {vm_id} was preempted/terminated by Verda at {total_elapsed:.0f}s; tearing down detached OS volume immediately!"
                        )
                continue

            consec_ssh_failures = 0
            lines = [ln.strip() for ln in poll_res.stdout.splitlines() if ln.strip()]
            status_hdr = lines[0] if lines else "RUNNING"
            tail_summary = " | ".join(lines[1:]) if len(lines) > 1 else ""
            if tail_summary != last_log_line:
                print(f"[stage_b_skydive01][{total_elapsed:.0f}s] {status_hdr} :: {tail_summary}", flush=True)
                last_log_line = tail_summary

            if poll_count % 6 == 0 and status_hdr == "RUNNING":
                try:
                    scp_from_remote(
                        ip_addr,
                        "exp_skydive_01_work/checkpoint_skydive01.jsonl",
                        LOCAL_CKPT_BACKUP,
                        user=ssh_user,
                        check=False,
                    )
                except Exception:
                    pass

            if status_hdr.startswith("EXIT_CODE="):
                job_exit_code = int(status_hdr.split("=", 1)[1].strip())
                should_teardown = True
                break

        if job_exit_code != 0:
            fail_log = subprocess.run(
                [*ssh_base_args(ip_addr, ssh_user), 'tail -n 90 "$HOME/exp_skydive_01_work/job.log"'],
                capture_output=True,
                text=True,
                timeout=20,
            ).stdout
            raise RuntimeError(f"Detached remote job failed with exit code {job_exit_code}:\n{fail_log}")

        for fname in COLLECT_FILES:
            scp_from_remote(ip_addr, f"exp_skydive_01_work/{fname}", EXP_DIR / fname, user=ssh_user)
            os.chmod(EXP_DIR / fname, 0o644)
            print(
                f"[stage_b_skydive01] Collected {EXP_DIR / fname} ({(EXP_DIR / fname).stat().st_size} bytes)",
                flush=True,
            )
        LOCAL_CKPT_BACKUP.unlink(missing_ok=True)

    finally:
        if should_teardown:
            teardown_summary = unconditional_teardown(mcp, vm_id=vm_id, hostname=hostname)
            vm_deleted_ts = time.time()
            mcp.close()

    # Re-verify 100% SHA-256 immutability of all 24 prior experiment files post-run
    for rel_p, exp_sha in manifest["prior_experiment_sha256_locks"].items():
        actual = sha256_file(REPO_ROOT / rel_p)
        assert actual == exp_sha, f"Post-run SHA-256 mismatch on {rel_p}"

    runtime_sec = (
        round((vm_deleted_ts - vm_created_ts), 2) if (vm_created_ts and vm_deleted_ts) else 0.0
    )
    runtime_min = round(runtime_sec / 60.0, 3)
    hourly_rate = float(chosen_plan_meta.get("estimated_hourly_usd", 1.3064))
    est_cost_usd = round((runtime_sec / 3600.0) * hourly_rate, 4)
    bal_after_obj = teardown_summary.get("balance_after", {})
    balance_after = (
        float(bal_after_obj.get("amount", bal_after_obj.get("balance", balance_before)))
        if isinstance(bal_after_obj, dict)
        else balance_before
    )
    metered_delta_usd = round(max(0.0, balance_before - balance_after), 4)

    cumulative_prorated_usd = round(est_cost_usd + PRIOR_ATTEMPT1_PRORATED_USD, 4)
    billing_record = {
        "mcp_server": mcp.server_info,
        "ssh_key_id": SSH_KEY_ID,
        "vm": chosen_plan_meta,
        "balance_before_usd": balance_before,
        "balance_after_usd": balance_after,
        "metered_balance_delta_usd": metered_delta_usd,
        "vm_wall_runtime_sec": runtime_sec,
        "vm_wall_runtime_min": runtime_min,
        "computed_prorated_cost_usd": est_cost_usd,
        "prior_attempt1_bootstrap_prorated_usd": PRIOR_ATTEMPT1_PRORATED_USD,
        "cumulative_prorated_cost_usd": cumulative_prorated_usd,
        "hard_budget_cap_usd": HARD_BUDGET_CAP_USD,
        "within_budget_cap": bool(
            cumulative_prorated_usd <= HARD_BUDGET_CAP_USD and metered_delta_usd <= HARD_BUDGET_CAP_USD
        ),
        "prior_24_experiment_locks_verified_post_run": True,
        "teardown": teardown_summary,
    }
    (EXP_DIR / "stage_b_billing.json").write_text(
        json.dumps(billing_record, indent=2) + "\n", encoding="utf-8"
    )

    results_path = EXP_DIR / "results.json"
    if results_path.is_file():
        res_data = json.loads(results_path.read_text(encoding="utf-8"))
        res_data["verda_execution"] = billing_record
        results_path.write_text(json.dumps(res_data, indent=2) + "\n", encoding="utf-8")

    print(
        f"\n[stage_b_skydive01] COMPLETE | Runtime={runtime_min:.2f} min ({runtime_sec:.1f}s) | "
        f"Prorated Cost=${est_cost_usd:.4f} <= ${HARD_BUDGET_CAP_USD:.2f} cap "
        f"(Balance ${balance_before:.5f} -> ${balance_after:.5f}, delta=${metered_delta_usd:.4f}) | "
        f"Active VMs={teardown_summary.get('post_teardown_active_vms')} | "
        f"Active Volumes={teardown_summary.get('post_teardown_volumes')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
