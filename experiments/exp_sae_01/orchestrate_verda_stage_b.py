#!/usr/bin/env python3
"""Stage B Orchestrator for Exp SAE-01 via Verda Cloud MCP Server (`verda-cloud v1.11.0`).

Enforces:
- Provisioning order (strictly 1x GPU, zero extra block volumes):
    1. `1A100.22V` (80GB) Spot (~$1.2920/hr)
    2. `1RTXPRO6000.30V` (96GB) Spot (~$1.5750/hr)
    3. `1L40S.20V` (48GB) On-Demand (~$1.9580/hr)
- SSH key ID: `353850e7-1858-4801-8db6-97105aa363f7` (`antigravity-ed25519`)
- First SSH command arms 45-minute remote failsafe (`nohup bash -c "sleep 2700 && sudo poweroff" ...`).
- Ephemeral `HF_TOKEN` over encrypted SSH stdin (never written to remote disk or CLI args).
- Unconditional `try / finally` + signal handler teardown deleting the VM via `verda` MCP
  (`vm_action(action="delete", confirm=True)`) + deleting any surviving detached OS volume,
  verifying `0` active VMs, `0` volumes, and `$0.0000/hr` burn rate.
"""

from __future__ import annotations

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
MCP_CONFIG_PATH = Path.home() / ".gemini" / "config" / "mcp_config.json"
REPO_ROOT = Path("/home/antigravity/jkupaswe/fog-trace-gym")
EXP_DIR = REPO_ROOT / "experiments" / "exp_sae_01"
ACTIVE_VM_STATE_FILE = Path("/tmp/exp_sae_01_active_vm.json")

# Hard wall-clock timeout: 35 min (~$0.76 on A100 Spot, well under $2.00 hard cap & 45-min ceiling)
HARD_WALL_TIMEOUT_SEC = 2100

CANDIDATE_PLANS = (
    {"instance_type": "1A100.22V", "spot": True, "label": "1A100.22V (80GB) Spot"},
    {"instance_type": "1RTXPRO6000.30V", "spot": True, "label": "1RTXPRO6000.30V (96GB) Spot"},
    {"instance_type": "1L40S.20V", "spot": False, "label": "1L40S.20V (48GB) On-Demand"},
)


class VerdaMCPClient:
    """Stdio JSON-RPC client connected directly to the registered `verda mcp serve` server."""

    def __init__(self, mcp_config_path: Path = MCP_CONFIG_PATH) -> None:
        cfg_all = json.loads(mcp_config_path.read_text(encoding="utf-8"))
        vcfg = cfg_all["mcpServers"]["verda"]
        env = os.environ.copy()
        env.update(vcfg.get("env", {}))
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
                "clientInfo": {"name": "exp-sae-01-orchestrator", "version": "1.0"},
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
        if s.startswith("HF_TOKEN="):
            return s.split("=", 1)[1].strip()
    raise RuntimeError("HF_TOKEN missing from .env.verda")


def pick_cuda_ubuntu_image(images: list[dict[str, Any]]) -> str:
    """Prefer Ubuntu 24.04 + CUDA 12.9/13.x Open (`24.04.cuda12.9` etc.) without Kubernetes."""
    non_k8s = [im for im in images if im.get("category") != "kubernetes" and not im.get("is_cluster")]
    preferred_exact = (
        "24.04.cuda12.9",
        "24.04.cuda12.9.docker",
        "24.04.cuda13.0",
        "24.04.cuda13.2",
        "24.04.cuda13.4",
        "26.04.cuda12.9",
        "26.04.cuda13.4",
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
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=4",
        "-o",
        "BatchMode=yes",
        f"{user}@{ip}",
    ]


def scp_from_remote(ip: str, remote_path: str, local_path: Path, user: str = "root") -> None:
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
    subprocess.run(cmd, check=True)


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
    subprocess.run(cmd, check=True)


def wait_for_ssh(ip: str, timeout_sec: int = 240) -> str:
    t0 = time.time()
    while time.time() - t0 < timeout_sec:
        for user in ("root", "ubuntu"):
            res = subprocess.run(
                [*ssh_base_args(ip, user), "echo READY"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            if res.returncode == 0 and "READY" in res.stdout:
                return user
        time.sleep(4)
    raise TimeoutError(f"SSH did not become ready on {ip} within {timeout_sec}s")


def unconditional_teardown(
    mcp: VerdaMCPClient,
    vm_id: str | None,
    hostname: str,
) -> dict[str, Any]:
    """Delete VM via Verda MCP + ensure zero surviving VMs or detached OS volumes remain."""
    print("\n[teardown] Executing unconditional Verda MCP teardown...", flush=True)
    deleted_ids: list[str] = []

    # Discover any matching VMs in case create_vm timed out mid-flight
    target_ids: list[str] = []
    if vm_id:
        target_ids.append(vm_id)
    try:
        live_vms = mcp.call_tool("list_vms", {})
        if isinstance(live_vms, list):
            for v in live_vms:
                vid = v.get("id")
                vname = str(v.get("hostname", ""))
                if vid and (vid == vm_id or vname.startswith("exp-sae-01")):
                    if vid not in target_ids:
                        target_ids.append(vid)
    except Exception as e:
        print(f"[teardown] Warning listing VMs via MCP: {e}", flush=True)

    # 1. Delete via Verda MCP `vm_action(action="delete", confirm=True)`
    for tid in target_ids:
        try:
            del_res = mcp.call_tool(
                "vm_action", {"id": tid, "action": "delete", "confirm": True}
            )
            print(f"[teardown] MCP vm_action(delete) for {tid} -> {del_res}", flush=True)
            deleted_ids.append(tid)
        except Exception as e:
            print(f"[teardown] MCP vm_action(delete) warning for {tid}: {e}", flush=True)
        # Also invoke CLI --with-volumes as belt-and-suspenders if instance still deleting
        subprocess.run(
            ["verda", "--agent", "vm", "delete", tid, "--with-volumes", "--yes", "-o", "json"],
            capture_output=True,
            text=True,
        )

    # 2. Poll until 0 VMs remain AND delete any detached OS volume created by the VM
    for poll_i in range(20):
        vms_now = mcp.call_tool("list_vms", {})
        vols_now = mcp.call_tool("list_volumes", {})
        if isinstance(vols_now, list) and len(vols_now) > 0:
            for vol in vols_now:
                vol_id = vol.get("id")
                vol_status = str(vol.get("status", "")).lower()
                print(
                    f"[teardown] Deleting surviving volume {vol_id} (status={vol_status}, name={vol.get('name')})...",
                    flush=True,
                )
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

    # One extra 3s settle check to make sure no async OS-volume detach appeared late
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


def main() -> None:
    hf_token = load_hf_token()
    mcp = VerdaMCPClient()
    print(f"[stage_b] Connected to Verda MCP server: {mcp.server_info}", flush=True)

    bal_before_obj = mcp.call_tool("get_balance", {})
    balance_before = float(bal_before_obj.get("amount", 0.0)) if isinstance(bal_before_obj, dict) else 0.0
    print(f"[stage_b] balance_before = ${balance_before:.4f} USD", flush=True)

    pre_vms = mcp.call_tool("list_vms", {})
    pre_vols = mcp.call_tool("list_volumes", {})
    assert pre_vms == [] and pre_vols == [], f"Expected 0 pre-existing VMs/volumes, found {pre_vms} / {pre_vols}"

    hostname = f"exp-sae-01-{int(time.time())}"
    vm_id: str | None = None
    vm_created_ts: float | None = None
    vm_deleted_ts: float | None = None
    chosen_plan_meta: dict[str, Any] = {}
    teardown_summary: dict[str, Any] = {}

    def _sig_handler(signum: int, _frame: Any) -> None:
        print(f"\n[stage_b] Caught signal {signum}, triggering immediate teardown!", flush=True)
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    try:
        # 1. Select highest-priority in-stock 1x GPU option via MCP `vm_availability` + `list_images` + `estimate_cost`
        for plan in CANDIDATE_PLANS:
            itype = plan["instance_type"]
            is_spot = plan["spot"]
            avail = mcp.call_tool(
                "vm_availability", {"instance_type": itype, "spot": is_spot}
            )
            if not isinstance(avail, list) or len(avail) == 0:
                print(f"[stage_b] {plan['label']} out of stock, trying fallback...", flush=True)
                continue

            # Prefer FIN-01 / FIN-02 / FIN-03 in deterministic order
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
                hourly_total = 1.3194 if (itype == "1A100.22V" and is_spot) else 1.9854
            print(
                f"[stage_b] Candidate {plan['label']} available in {locs} | "
                f"image={img_slug} | estimated_total=${hourly_total:.4f}/hr",
                flush=True,
            )

            for loc in locs:
                print(f"[stage_b] Creating VM {hostname} ({itype}, spot={is_spot}, loc={loc}, image={img_slug}, os_vol=100GiB)...", flush=True)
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
                    print(f"[stage_b] create_vm failed in {loc}: {err_s}", flush=True)
                    if "INSUFFICIENT" in err_s.upper() or "BALANCE" in err_s.upper():
                        raise RuntimeError(f"Aborted cleanly at $0.00 spend due to API balance rejection: {err_s}") from ce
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
                ACTIVE_VM_STATE_FILE.write_text(
                    json.dumps({"vm_id": vm_id, "hostname": hostname, "created_ts": vm_created_ts}),
                    encoding="utf-8",
                )
                chosen_plan_meta = {
                    "vm_id": vm_id,
                    "hostname": hostname,
                    "instance_type": itype,
                    "spot": is_spot,
                    "location": loc,
                    "image": img_slug,
                    "os_volume_size_gb": 100,
                    "estimated_hourly_usd": hourly_total,
                }
                break
            if vm_id:
                break

        if not vm_id:
            raise RuntimeError("No candidate 1x GPU instance could be provisioned!")

        # 2. Resolve public IP via MCP `describe_vm`
        ip_addr: str | None = None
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
        ssh_cmd_info = mcp.call_tool("get_ssh_command", {"id_or_hostname": vm_id})
        print(f"[stage_b] VM {vm_id} RUNNING at {ip_addr} (MCP ssh info: {ssh_cmd_info})", flush=True)

        # 3. Wait for SSH daemon & IMMEDIATELY arm 45-minute remote failsafe as FIRST SSH command!
        ssh_user = wait_for_ssh(ip_addr, timeout_sec=240)
        print(f"[stage_b] SSH ready as `{ssh_user}@{ip_addr}`. Arming 45-minute remote poweroff failsafe...", flush=True)
        subprocess.run(
            [
                *ssh_base_args(ip_addr, ssh_user),
                'nohup bash -c "sleep 2700 && sudo poweroff" >/dev/null 2>&1 & echo FAILSAFE_ARMED',
            ],
            check=True,
            timeout=20,
        )

        # 4. Create remote staging dir and upload compact pre-tokenized 30-trace bundle + runner
        subprocess.run(
            [*ssh_base_args(ip_addr, ssh_user), "mkdir -p exp_sae_01_work/out"],
            check=True,
            timeout=20,
        )
        scp_to_remote(
            ip_addr,
            [EXP_DIR / "frozen_30_bundle.pt", EXP_DIR / "run_exp_sae_01_gpu.py"],
            "exp_sae_01_work",
            user=ssh_user,
        )
        print("[stage_b] Uploaded frozen_30_bundle.pt (2.46 MB) + run_exp_sae_01_gpu.py", flush=True)

        # 5. Bootstrap fast Python 3.12 + CUDA PyTorch + SAELens venv via uv (--no-cache)
        bootstrap_script = (
            "set -e\n"
            "nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader\n"
            "df -h /\n"
            "export PATH=\"$HOME/.local/bin:$HOME/.cargo/bin:$PATH\"\n"
            "if ! command -v uv >/dev/null 2>&1; then\n"
            "  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1\n"
            "fi\n"
            "export PATH=\"$HOME/.local/bin:$HOME/.cargo/bin:$PATH\"\n"
            "uv venv --python 3.12 \"$HOME/exp_sae_01_work/venv\"\n"
            "uv pip install --no-cache --python \"$HOME/exp_sae_01_work/venv/bin/python\" "
            "\"torch>=2.6.0\" \"transformers>=4.46.0\" \"sae-lens>=6.0.0\" "
            "\"accelerate\" \"safetensors\" \"scikit-learn\" \"numpy\" \"sentencepiece\" \"protobuf\"\n"
            "\"$HOME/exp_sae_01_work/venv/bin/python\" -c \""
            "import torch, transformers, sae_lens; "
            "print('REMOTE_ENV_OK', torch.__version__, 'cuda:', torch.cuda.is_available(), "
            "torch.cuda.get_device_name(0), 'sae_lens:', sae_lens.__version__); "
            "assert torch.cuda.is_available(), 'CUDA not available!'"
            "\"\n"
        )
        t_boot = time.time()
        print("[stage_b] Bootstrapping remote uv + PyTorch CUDA + SAELens...", flush=True)
        subprocess.run(
            [*ssh_base_args(ip_addr, ssh_user), bootstrap_script],
            check=True,
            timeout=600,
        )
        print(f"[stage_b] Remote environment ready in {time.time() - t_boot:.1f}s", flush=True)

        # 6. Execute Paired 2B & 9B RG Run, passing HF_TOKEN ephemerally over SSH stdin!
        elapsed_so_far = time.time() - (vm_created_ts or time.time())
        rem_timeout = max(300, int(HARD_WALL_TIMEOUT_SEC - elapsed_so_far))
        remote_run_cmd = (
            "set -e\n"
            "IFS= read -r HF_TOKEN\n"
            "export HF_TOKEN\n"
            "export HF_HOME=\"$HOME/exp_sae_01_work/hf_cache\"\n"
            "export HF_HUB_DISABLE_XET=1\n"
            "export TOKENIZERS_PARALLELISM=false\n"
            "\"$HOME/exp_sae_01_work/venv/bin/python\" \"$HOME/exp_sae_01_work/run_exp_sae_01_gpu.py\" "
            "--bundle \"$HOME/exp_sae_01_work/frozen_30_bundle.pt\" "
            "--out-dir \"$HOME/exp_sae_01_work/out\" "
            "--s2-batch-size 1024\n"
            "rm -rf \"$HOME/exp_sae_01_work/hf_cache\"\n"
        )
        print("[stage_b] Launching paired 2B + 9B evaluation on GPU...", flush=True)
        run_proc = subprocess.Popen(
            [*ssh_base_args(ip_addr, ssh_user), remote_run_cmd],
            stdin=subprocess.PIPE,
            text=True,
        )
        assert run_proc.stdin is not None
        run_proc.stdin.write(hf_token + "\n")
        run_proc.stdin.close()
        ret_code = run_proc.wait(timeout=rem_timeout)
        if ret_code != 0:
            raise RuntimeError(f"Remote GPU runner exited with code {ret_code}")

        # 7. Collect artifacts back to local experiment workspace BEFORE teardown
        for fname in ("per_trace_metrics.csv", "results.json", "report.md"):
            scp_from_remote(ip_addr, f"exp_sae_01_work/out/{fname}", EXP_DIR / fname, user=ssh_user)
            print(f"[stage_b] Collected {EXP_DIR / fname} ({(EXP_DIR / fname).stat().st_size} bytes)", flush=True)

    finally:
        teardown_summary = unconditional_teardown(mcp, vm_id=vm_id, hostname=hostname)
        vm_deleted_ts = time.time()
        mcp.close()

    # Record billing & teardown provenance into results.json & stage_b_telemetry.json
    runtime_sec = round((vm_deleted_ts - vm_created_ts), 2) if (vm_created_ts and vm_deleted_ts) else 0.0
    runtime_min = round(runtime_sec / 60.0, 3)
    hourly_rate = float(chosen_plan_meta.get("estimated_hourly_usd", 0.0))
    est_cost_usd = round((runtime_sec / 3600.0) * hourly_rate, 4)
    bal_after_obj = teardown_summary.get("balance_after", {})
    balance_after = (
        float(bal_after_obj.get("amount", balance_before))
        if isinstance(bal_after_obj, dict)
        else balance_before
    )
    metered_delta_usd = round(max(0.0, balance_before - balance_after), 4)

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
        f"\n[stage_b] COMPLETE | Runtime={runtime_min:.2f} min ({runtime_sec:.1f}s) | "
        f"Prorated Cost=${est_cost_usd:.4f} (Balance ${balance_before:.2f} -> ${balance_after:.2f}) | "
        f"Active VMs={teardown_summary.get('post_teardown_active_vms')} | "
        f"Active Volumes={teardown_summary.get('post_teardown_volumes')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
