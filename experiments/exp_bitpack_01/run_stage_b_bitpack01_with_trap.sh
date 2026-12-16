#!/usr/bin/env bash
# Outer POSIX trap wrapper guaranteeing unconditional VM & volume deletion on completion or error,
# while honoring exit code 75 (480s polling slice boundary while remote nohup job is actively RUNNING).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_FILE="/tmp/exp_bitpack_01_active_vm.json"
ORCH_EXIT=0

cleanup_trap() {
  local exit_code="${ORCH_EXIT:-$?}"
  if [[ "${exit_code}" -eq 75 ]]; then
    echo "[shell_trap] Slice boundary (exit 75): remote detached job still RUNNING inside budget window; preserving VM for immediate re-attach."
    exit 75
  fi

  echo "[shell_trap] Running unconditional post-exit safety sweep (exit_code=${exit_code})..."
  python3 - "${STATE_FILE}" <<'PY' || true
import json, os, subprocess, sys
from pathlib import Path

state_file = Path(sys.argv[1])
cfg_path = None
for p in (
    Path.home() / ".gemini/antigravity/mcp_config.json",
    Path.home() / ".gemini/config/mcp_config.json",
):
    if p.exists():
        cfg_path = p
        break

env = os.environ.copy()
if cfg_path:
    vcfg = json.loads(cfg_path.read_text())["mcpServers"]["verda"]
    env.update(vcfg.get("env", {}))

if state_file.exists():
    vid = json.loads(state_file.read_text()).get("vm_id")
    if vid and cfg_path:
        p = subprocess.Popen(
            [vcfg["command"], *vcfg.get("args", [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=env,
        )
        for m in [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "trap-bp01", "version": "1.0"}}},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "vm_action", "arguments": {"id": vid, "action": "delete", "confirm": True}}},
        ]:
            p.stdin.write(json.dumps(m) + "\n")
            p.stdin.flush()
            if "id" in m:
                print("[shell_trap] MCP:", p.stdout.readline().strip())
        p.stdin.close()
        subprocess.run(["verda", "--agent", "vm", "delete", vid, "--with-volumes", "--yes", "-o", "json"], env=env, capture_output=True)
    state_file.unlink(missing_ok=True)

subprocess.run(["verda", "--agent", "vm", "delete", "--all", "--hostname", "exp-bitpack-01*", "--with-volumes", "--yes", "-o", "json"], env=env, capture_output=True)
vols_raw = subprocess.run(["verda", "--agent", "volume", "list", "-o", "json"], env=env, capture_output=True, text=True)
if vols_raw.returncode == 0 and vols_raw.stdout.strip():
    for vol in json.loads(vols_raw.stdout):
        if vol.get("status") != "attached" and vol.get("id"):
            subprocess.run(["verda", "--agent", "volume", "delete", "--id", vol["id"], "--yes", "-o", "json"], env=env, capture_output=True)

vms_out = subprocess.run(["verda", "--agent", "vm", "list", "-o", "json"], env=env, capture_output=True, text=True).stdout.strip()
vols_out = subprocess.run(["verda", "--agent", "volume", "list", "-o", "json"], env=env, capture_output=True, text=True).stdout.strip()
print(f"[shell_trap] Final VM list: {vms_out}")
print(f"[shell_trap] Final Volume list: {vols_out}")
PY
  exit "${exit_code}"
}

trap 'ORCH_EXIT=130; exit 130' INT TERM HUP
trap cleanup_trap EXIT

chmod +x "${SCRIPT_DIR}/orchestrate_verda_stage_b_bitpack01.py"
/home/antigravity/.venv_sae01/bin/python -u "${SCRIPT_DIR}/orchestrate_verda_stage_b_bitpack01.py"
ORCH_EXIT=$?
exit "${ORCH_EXIT}"
