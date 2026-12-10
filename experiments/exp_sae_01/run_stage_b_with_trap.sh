#!/usr/bin/env bash
# Outer shell trap wrapper guaranteeing unconditional VM & volume deletion even on abnormal exit.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STATE_FILE="/tmp/exp_sae_01_active_vm.json"

cleanup_trap() {
  local exit_code=$?
  echo "[shell_trap] Running unconditional post-exit safety sweep (exit_code=${exit_code})..."
  # 1. If state file still exists, delete VM via Verda MCP + CLI --with-volumes
  if [[ -f "${STATE_FILE}" ]]; then
    local vm_id
    vm_id="$(jq -r '.vm_id // empty' "${STATE_FILE}" 2>/dev/null || true)"
    if [[ -n "${vm_id}" ]]; then
      echo "[shell_trap] Emergency deleting VM ${vm_id}..."
      python3 - "${vm_id}" <<'PY' || true
import json, os, subprocess, sys
vid = sys.argv[1]
cfg = json.load(open(os.path.expanduser("~/.gemini/config/mcp_config.json")))["mcpServers"]["verda"]
env = {**os.environ, **cfg.get("env", {})}
p = subprocess.Popen([cfg["command"], *cfg.get("args", [])], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
for m in [
    {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "trap", "version": "1.0"}}},
    {"jsonrpc": "2.0", "method": "notifications/initialized"},
    {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "vm_action", "arguments": {"id": vid, "action": "delete", "confirm": True}}},
]:
    p.stdin.write(json.dumps(m) + "\n")
    p.stdin.flush()
    if "id" in m:
        print("[shell_trap] MCP:", p.stdout.readline().strip())
p.stdin.close()
PY
      verda --agent vm delete "${vm_id}" --with-volumes --yes -o json >/dev/null 2>&1 || true
    fi
    rm -f "${STATE_FILE}"
  fi

  # 2. Sweep any stray exp-sae-01-* VMs and any detached volumes
  verda --agent vm delete --all --hostname "exp-sae-01*" --with-volumes --yes -o json >/dev/null 2>&1 || true
  local detached_vols
  detached_vols="$(verda --agent volume list -o json 2>/dev/null | jq -r '.[] | select(.status != "attached") | .id' 2>/dev/null || true)"
  for vol_id in ${detached_vols}; do
    echo "[shell_trap] Deleting detached volume ${vol_id}..."
    verda --agent volume delete --id "${vol_id}" --yes -o json >/dev/null 2>&1 || true
  done

  echo "[shell_trap] Final VM list: $(verda --agent vm list -o json 2>/dev/null || echo '[]')"
  echo "[shell_trap] Final Volume list: $(verda --agent volume list -o json 2>/dev/null || echo '[]')"
  exit "${exit_code}"
}

trap cleanup_trap EXIT INT TERM HUP

chmod +x "${SCRIPT_DIR}/orchestrate_verda_stage_b.py"
python3 "${SCRIPT_DIR}/orchestrate_verda_stage_b.py"
