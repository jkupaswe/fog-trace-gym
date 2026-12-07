"""Pure-stdlib atomic provider lockfile arbiter (`O_CREAT | O_EXCL`) for Stage 2B-2.

Prevents Modal and Colab standby runners from ever allocating or billing GPU
training simultaneously on the same Stage 2B-2 run.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROVIDER_LOCK_PATH = REPO_ROOT / "scratch" / "stage2b2_provider.lock"


def read_provider_lock(lock_path: Path | str = DEFAULT_PROVIDER_LOCK_PATH) -> dict[str, Any] | None:
    """Read an existing provider lockfile JSON payload, or return `None` if absent."""
    p = Path(lock_path)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"provider": "unknown", "raw": p.read_text(encoding="utf-8", errors="replace")}


def try_claim_provider_lock(
    lock_path: Path | str,
    provider: str,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Atomically create `lock_path` via POSIX `O_CREAT | O_EXCL`.

    Returns `(True, payload)` if this caller created the lockfile, or
    `(False, existing_holder)` if the lockfile already existed.
    """
    p = Path(lock_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "provider": str(provider),
        "pid": os.getpid(),
        "claimed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if metadata:
        payload.update(dict(metadata))

    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
    try:
        fd = os.open(str(p), flags, 0o644)
    except FileExistsError:
        return False, read_provider_lock(p) or {"provider": "unknown"}

    try:
        os.write(fd, (json.dumps(payload, sort_keys=True, indent=2) + "\n").encode("utf-8"))
        os.fsync(fd)
    finally:
        os.close(fd)
    return True, payload


def ensure_provider_lock(
    lock_path: Path | str,
    provider: str,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[bool, dict[str, Any]]:
    """Claim `lock_path` for `provider` or verify `provider` already holds it.

    Returns `(True, payload)` if newly claimed or already owned by `provider`,
    or `(False, holder)` if a DIFFERENT provider owns the lockfile.
    """
    claimed, payload = try_claim_provider_lock(lock_path, provider, metadata=metadata)
    if claimed:
        return True, payload
    if str(payload.get("provider", "")) == str(provider):
        return True, payload
    return False, payload
