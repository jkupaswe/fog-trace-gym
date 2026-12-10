#!/usr/bin/env python3
"""Re-attach collector & unconditional Verda MCP teardown for active detached Exp SAE-04 VM.

Polls the detached remote `nohup` job inside a `<= 480s` window (`<< 595s` tool ceiling):
- As soon as `job.exit_code` appears (success or error), downloads artifacts (on exit 0)
  and IMMEDIATELY executes `unconditional_teardown(...)` (deleting VM + OS volume).
- If `total_vm_elapsed > 1500s` (hard 25-min wall cap), IMMEDIATELY aborts and executes
  `unconditional_teardown(...)`.
- Only if `call_elapsed >= 480s` while `total_vm_elapsed <= 1500s` and the job is still
  actively `RUNNING`, returns status `2` cleanly before the 600s tool ceiling so the caller
  can re-invoke immediately for the final seconds + teardown without losing 98%-done GPU work.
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

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from orchestrate_verda_stage_b_04 import (  # noqa: E402
    ACTIVE_VM_STATE_FILE,
    EXP_DIR,
    SSH_KEY_ID,
    VerdaMCPClient,
    scp_from_remote,
    ssh_base_args,
    unconditional_teardown,
)

MAX_SLICE_WAIT_SEC = 480
HARD_TOTAL_VM_CAP_SEC = 1500


def main() -> None:
    assert ACTIVE_VM_STATE_FILE.is_file(), f"No active VM state file at {ACTIVE_VM_STATE_FILE}"
    state = json.loads(ACTIVE_VM_STATE_FILE.read_text(encoding="utf-8"))
    vm_id = str(state["vm_id"])
    hostname = str(state["hostname"])
    vm_created_ts = float(state["created_ts"])

    mcp = VerdaMCPClient()
    desc = mcp.call_tool("describe_vm", {"id": vm_id})
    ip_addr = str(desc.get("ip") or desc.get("public_ip") or "95.216.229.239")
    ssh_user = "root"

    balance_before = 18.4075
    hourly_rate = 1.3064  # $1.279/hr spot + $0.0274/hr 100GiB NVMe

    should_teardown = True

    def _sig_handler(signum: int, _frame: Any) -> None:
        print(f"\n[collector] Caught signal {signum}, tearing down immediately!", flush=True)
        sys.exit(128 + signum)

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)

    t_call_start = time.time()
    last_log_line = ""
    job_exit_code: int | None = None
    teardown_summary: dict[str, Any] = {}

    try:
        while True:
            call_elapsed = time.time() - t_call_start
            total_elapsed = time.time() - vm_created_ts
            if total_elapsed > HARD_TOTAL_VM_CAP_SEC:
                should_teardown = True
                raise TimeoutError(
                    f"VM exceeded hard cap ({HARD_TOTAL_VM_CAP_SEC}s); aborting & tearing down!"
                )
            if call_elapsed >= MAX_SLICE_WAIT_SEC:
                should_teardown = False
                print(
                    f"[collector][vm={total_elapsed:.0f}s] Slice window ({MAX_SLICE_WAIT_SEC}s) reached while job still RUNNING; returning code 2 for immediate re-attach.",
                    flush=True,
                )
                mcp.close()
                sys.exit(2)

            try:
                poll_res = subprocess.run(
                    [
                        *ssh_base_args(ip_addr, ssh_user),
                        'if [ -f "$HOME/exp_sae_04_work/job.exit_code" ]; then '
                        'echo "EXIT_CODE=$(cat $HOME/exp_sae_04_work/job.exit_code)"; '
                        'else echo "RUNNING"; fi; '
                        'tail -n 3 "$HOME/exp_sae_04_work/job.log" 2>/dev/null || true',
                    ],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
            except subprocess.TimeoutExpired:
                time.sleep(8)
                continue

            if poll_res.returncode == 0:
                lines = [ln.strip() for ln in poll_res.stdout.splitlines() if ln.strip()]
                status_hdr = lines[0] if lines else "RUNNING"
                tail_summary = " | ".join(lines[1:]) if len(lines) > 1 else ""
                if tail_summary != last_log_line:
                    print(
                        f"[collector][vm={total_elapsed:.0f}s] {status_hdr} :: {tail_summary}",
                        flush=True,
                    )
                    last_log_line = tail_summary
                if status_hdr.startswith("EXIT_CODE="):
                    job_exit_code = int(status_hdr.split("=", 1)[1].strip())
                    should_teardown = True
                    break

            time.sleep(10)

        if job_exit_code != 0:
            fail_log = subprocess.run(
                [*ssh_base_args(ip_addr, ssh_user), 'tail -n 80 "$HOME/exp_sae_04_work/job.log"'],
                capture_output=True,
                text=True,
                timeout=20,
            ).stdout
            raise RuntimeError(
                f"Detached remote job failed with exit code {job_exit_code}:\n{fail_log}"
            )

        for fname in (
            "generated_cohorts_preview.json",
            "per_pair_metrics.csv",
            "results.json",
            "report.md",
        ):
            scp_from_remote(
                ip_addr, f"exp_sae_04_work/out/{fname}", EXP_DIR / fname, user=ssh_user
            )
            os.chmod(EXP_DIR / fname, 0o644)
            print(
                f"[collector] Collected {EXP_DIR / fname} ({(EXP_DIR / fname).stat().st_size} bytes)",
                flush=True,
            )

    finally:
        if should_teardown:
            teardown_summary = unconditional_teardown(mcp, vm_id=vm_id, hostname=hostname)
            vm_deleted_ts = time.time()
            mcp.close()

    runtime_sec = round(vm_deleted_ts - vm_created_ts, 2)
    runtime_min = round(runtime_sec / 60.0, 3)
    est_cost_usd = round((runtime_sec / 3600.0) * hourly_rate, 4)
    bal_after_obj = teardown_summary.get("balance_after", {})
    balance_after = (
        float(bal_after_obj.get("amount", balance_before))
        if isinstance(bal_after_obj, dict)
        else balance_before
    )

    attempt1_abort_prorated_usd = 0.1679
    attempt2_oom_prorated_usd = 0.1019
    cumulative_prorated_usd = round(
        attempt1_abort_prorated_usd + attempt2_oom_prorated_usd + est_cost_usd, 4
    )

    billing_record = {
        "mcp_server": mcp.server_info,
        "ssh_key_id": SSH_KEY_ID,
        "vm": {
            "vm_id": vm_id,
            "hostname": hostname,
            "ip": ip_addr,
            "instance_type": "1A100.22V",
            "spot": True,
            "location": "FIN-01",
            "image": "24.04.cuda12.9",
            "os_volume_size_gb": 100,
            "estimated_hourly_usd": hourly_rate,
        },
        "balance_before_this_vm_usd": balance_before,
        "balance_after_usd": balance_after,
        "vm_wall_runtime_sec": runtime_sec,
        "vm_wall_runtime_min": runtime_min,
        "computed_prorated_cost_usd": est_cost_usd,
        "attempt_1_clean_abort_240_pool_prorated_usd": attempt1_abort_prorated_usd,
        "attempt_2_batch24_prefill_oom_prorated_usd": attempt2_oom_prorated_usd,
        "cumulative_exp_sae_04_prorated_cost_usd": cumulative_prorated_usd,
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
        f"\n[collector] COMPLETE | Runtime={runtime_min:.2f} min ({runtime_sec:.1f}s) | "
        f"This VM Prorated=${est_cost_usd:.4f} | Cumulative Exp SAE-04=${cumulative_prorated_usd:.4f} | "
        f"Active VMs={teardown_summary.get('post_teardown_active_vms')} | "
        f"Active Volumes={teardown_summary.get('post_teardown_volumes')}",
        flush=True,
    )


if __name__ == "__main__":
    main()
