#!/usr/bin/env python3
"""Isolated Subprocess / Fork-Worker Python Execution Sandbox for Exp CL-02.

Provides memory-capped (`RLIMIT_AS = 768 MB`), time-bounded (`SIGKILL` on timeout),
and filesystem-isolated (`TemporaryDirectory` `cwd`) execution of untrusted Python
snippets without importing any benchmark or ground-truth evaluation modules.

Architecture:
- Spawns a single lightweight non-CUDA helper process (`OPENBLAS_NUM_THREADS=1`,
  `numpy` pre-imported before CUDA ever initializes).
- For every execution request, the helper `os.fork()`s a fresh disposable child
  process (`os.setsid()`, `RLIMIT_AS = 768 MB`, isolated temp `cwd`), communicates
  the JSON result over an anonymous pipe, and kills the entire process group
  (`os.killpg(pid, SIGKILL)`) if `timeout_sec` expires.
"""

from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from typing import Any

RLIMIT_AS_BYTES = 768 * 1024 * 1024

_WORKER_CODE = r"""
import copy
import io
import json
import math
import os
import resource
import shutil
import signal
import sys
import tempfile
import time
import traceback

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
import numpy as np  # pre-warmed prior to fork

RLIMIT_BYTES = int(sys.argv[1])


def _normalize_sig_val(val, depth=0):
    if depth >= 4:
        return f"<{type(val).__name__}>"
    if val is None or isinstance(val, (bool, int)):
        return repr(val)
    if isinstance(val, float):
        if math.isnan(val):
            return "nan"
        if math.isinf(val):
            return "inf" if val > 0 else "-inf"
        return f"{round(val, 6):.6f}".rstrip("0").rstrip(".")
    if isinstance(val, str):
        return repr(val[:80])
    if isinstance(val, bytes):
        return repr(val[:80])
    if isinstance(val, tuple):
        return "(" + ",".join(_normalize_sig_val(x, depth + 1) for x in list(val)[:16]) + ")"
    if isinstance(val, list):
        return "[" + ",".join(_normalize_sig_val(x, depth + 1) for x in val[:16]) + "]"
    if isinstance(val, set):
        items = sorted(_normalize_sig_val(x, depth + 1) for x in list(val)[:16])
        return "{" + ",".join(items) + "}"
    if isinstance(val, dict):
        items = sorted((_normalize_sig_val(k, depth + 1), _normalize_sig_val(v, depth + 1)) for k, v in list(val.items())[:16])
        return "{" + ",".join(f"{k}:{v}" for k, v in items) + "}"
    r = repr(val)
    return r[:96]


def _child_execute(req):
    mode = req["mode"]
    code = req["code"]
    ns = {"__builtins__": __builtins__, "__name__": "__sandbox__"}

    # Redirect stdout/stderr so candidate prints never corrupt IPC
    devnull_out = io.StringIO()
    sys.stdout = devnull_out
    sys.stderr = devnull_out

    if mode == "exec_script":
        script = code + "\n\n" + req["test_script"]
        try:
            exec(compile(script, "<sandbox_script>", "exec"), ns, ns)
            return {"ok": True, "error_type": "", "error_msg": ""}
        except BaseException as exc:
            tb_lines = traceback.format_exception_only(type(exc), exc)
            msg = "".join(tb_lines).strip()
            return {"ok": False, "error_type": type(exc).__name__, "error_msg": msg[:260]}

    if mode == "sensor_suite":
        entry_point = req["entry_point"]
        public_assert = req["public_assert"]
        has_public_args = bool(req.get("has_public_args", False))
        public_args_code = req.get("public_args_code", "()")
        probe_args_codes = req.get("probe_args_codes", [])
        spec_asserts = req.get("spec_asserts", [])

        # 1. Execute candidate module definition
        try:
            exec(compile(code, "<candidate>", "exec"), ns, ns)
        except BaseException as exc:
            msg = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            return {
                "module_ok": False,
                "public_fail": True,
                "public_diag": f"Module load {msg[:220]}",
                "fuzz_results": [],
                "spec_results": [],
                "sig": [f"<MOD_ERR:{type(exc).__name__}>"],
            }

        fn = ns.get(entry_point)
        if not callable(fn):
            return {
                "module_ok": False,
                "public_fail": True,
                "public_diag": f"Function `{entry_point}` is not defined or not callable.",
                "fuzz_results": [],
                "spec_results": [],
                "sig": ["<MISSING_ENTRY>"],
            }

        # 2. Run visible public_assert
        public_fail = False
        public_diag = ""
        try:
            ns_pub = dict(ns)
            exec(compile(public_assert, "<public_assert>", "exec"), ns_pub, ns_pub)
        except BaseException as exc:
            public_fail = True
            msg = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            public_diag = f"Public test `{public_assert.splitlines()[-1][:110]}` failed: {msg[:180]}"

        # Evaluate public_args output for behavioral signature & non-None contract baseline
        sig = []
        public_out_not_none = False
        if has_public_args:
            try:
                p_args = eval(public_args_code, {"__builtins__": {"set": set, "tuple": tuple, "list": list, "dict": dict, "frozenset": frozenset}})
                out0 = fn(*copy.deepcopy(p_args))
                public_out_not_none = (out0 is not None)
                sig.append(_normalize_sig_val(out0))
            except BaseException as exc:
                sig.append(f"<EXC:{type(exc).__name__}>")

        # 3. Run deterministic fuzz probes
        fuzz_results = []
        safe_eval_ns = {"__builtins__": {"set": set, "tuple": tuple, "list": list, "dict": dict, "frozenset": frozenset}}
        for p_idx, p_code in enumerate(probe_args_codes):
            try:
                raw_args = eval(p_code, safe_eval_ns)
                before_args = copy.deepcopy(raw_args)
                run_args = copy.deepcopy(raw_args)
            except BaseException as exc:
                continue
            try:
                p_out = fn(*run_args)
                mutated = False
                try:
                    mutated = (run_args != before_args) and (p_out is not None)
                except BaseException:
                    mutated = False
                none_violation = (p_out is None) and public_out_not_none
                if mutated:
                    fuzz_results.append({
                        "ok": False,
                        "reason": f"Probe {entry_point}{p_code[:80]} mutated input container in-place while returning a value.",
                    })
                elif none_violation:
                    fuzz_results.append({
                        "ok": False,
                        "reason": f"Probe {entry_point}{p_code[:80]} returned None (expected non-None return value).",
                    })
                else:
                    fuzz_results.append({"ok": True, "reason": ""})
                sig.append(_normalize_sig_val(p_out))
            except BaseException as exc:
                msg = "".join(traceback.format_exception_only(type(exc), exc)).strip()
                fuzz_results.append({
                    "ok": False,
                    "reason": f"Probe {entry_point}{p_code[:80]} raised {msg[:150]}",
                })
                sig.append(f"<EXC:{type(exc).__name__}>")

        # 4. Run blinded y_spec assertions
        spec_results = []
        for s_line in spec_asserts:
            try:
                ns_sp = dict(ns)
                exec(compile(s_line, "<blind_spec>", "exec"), ns_sp, ns_sp)
                spec_results.append({"ok": True, "assert_stmt": s_line, "reason": ""})
            except BaseException as exc:
                msg = "".join(traceback.format_exception_only(type(exc), exc)).strip()
                spec_results.append({
                    "ok": False,
                    "assert_stmt": s_line,
                    "reason": f"`{s_line[:110]}` failed: {msg[:140]}",
                })

        return {
            "module_ok": True,
            "public_fail": public_fail,
            "public_diag": public_diag,
            "fuzz_results": fuzz_results,
            "spec_results": spec_results,
            "sig": sig,
        }

    return {"ok": False, "error_type": "ValueError", "error_msg": f"Unknown mode {mode}"}


def _run_forked(req):
    timeout_sec = float(req.get("timeout_sec", 1.5))
    tmpdir = tempfile.mkdtemp(prefix="cl02_sbx_")
    r_fd, w_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        try:
            os.close(r_fd)
            os.setsid()
            os.chdir(tmpdir)
            resource.setrlimit(resource.RLIMIT_AS, (RLIMIT_BYTES, RLIMIT_BYTES))
            cpu_lim = max(2, int(math.ceil(timeout_sec)) + 1)
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_lim, cpu_lim))
            res = _child_execute(req)
            payload = json.dumps(res).encode("utf-8")
            os.write(w_fd, payload)
            os.close(w_fd)
        except BaseException as exc:
            try:
                err_payload = json.dumps({
                    "ok": False,
                    "module_ok": False,
                    "public_fail": True,
                    "public_diag": f"Sandbox internal exception: {type(exc).__name__}: {exc}",
                    "error_type": type(exc).__name__,
                    "error_msg": str(exc)[:200],
                    "fuzz_results": [],
                    "spec_results": [],
                    "sig": [f"<SBX_ERR:{type(exc).__name__}>"],
                }).encode("utf-8")
                os.write(w_fd, err_payload)
                os.close(w_fd)
            except BaseException:
                pass
        finally:
            os._exit(0)

    os.close(w_fd)
    deadline = time.monotonic() + timeout_sec
    timed_out = False
    while True:
        wpid, status = os.waitpid(pid, os.WNOHANG)
        if wpid == pid:
            break
        if time.monotonic() >= deadline:
            timed_out = True
            try:
                os.killpg(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            os.waitpid(pid, 0)
            break
        time.sleep(0.003)

    chunks = []
    while True:
        data = os.read(r_fd, 65536)
        if not data:
            break
        chunks.append(data)
    os.close(r_fd)
    shutil.rmtree(tmpdir, ignore_errors=True)

    if timed_out:
        return {
            "ok": False,
            "timed_out": True,
            "module_ok": False,
            "public_fail": True,
            "public_diag": f"TimeoutError: execution exceeded {timeout_sec:.1f}s limit.",
            "error_type": "TimeoutError",
            "error_msg": f"Execution exceeded {timeout_sec:.1f}s limit.",
            "fuzz_results": [],
            "spec_results": [],
            "sig": ["<TIMEOUT>"],
        }

    raw_bytes = b"".join(chunks)
    if not raw_bytes:
        return {
            "ok": False,
            "module_ok": False,
            "public_fail": True,
            "public_diag": "Process crashed or exceeded 768 MB RLIMIT_AS.",
            "error_type": "MemoryOrCrashError",
            "error_msg": "Child exited without response (likely MemoryError / RLIMIT_AS=768MB).",
            "fuzz_results": [],
            "spec_results": [],
            "sig": ["<CRASH>"],
        }
    return json.loads(raw_bytes.decode("utf-8", errors="replace"))


for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    out = _run_forked(req)
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()
"""


class SandboxClient:
    """Thread-safe persistent fork-server sandbox client (`RLIMIT_AS = 768 MB`)."""

    def __init__(self, rlimit_bytes: int = RLIMIT_AS_BYTES) -> None:
        self.rlimit_bytes = rlimit_bytes
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._ensure_proc()

    def _ensure_proc(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["NUMEXPR_NUM_THREADS"] = "1"
        # Strip CUDA visibility from the pure-CPU code sandbox server
        env["CUDA_VISIBLE_DEVICES"] = ""
        self._proc = subprocess.Popen(
            [sys.executable, "-u", "-c", _WORKER_CODE, str(self.rlimit_bytes)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            self._ensure_proc()
            assert self._proc is not None and self._proc.stdin and self._proc.stdout
            self._proc.stdin.write(json.dumps(payload) + "\n")
            self._proc.stdin.flush()
            resp_line = self._proc.stdout.readline()
            if not resp_line:
                self.close()
                self._ensure_proc()
                assert self._proc is not None and self._proc.stdin and self._proc.stdout
                self._proc.stdin.write(json.dumps(payload) + "\n")
                self._proc.stdin.flush()
                resp_line = self._proc.stdout.readline()
            return json.loads(resp_line)

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.wait(timeout=2)
            except Exception:
                self._proc.kill()
            self._proc = None


_DEFAULT_CLIENT: SandboxClient | None = None


def get_sandbox() -> SandboxClient:
    global _DEFAULT_CLIENT
    if _DEFAULT_CLIENT is None:
        _DEFAULT_CLIENT = SandboxClient()
        atexit.register(_DEFAULT_CLIENT.close)
    return _DEFAULT_CLIENT


def run_sandbox_script(code: str, test_script: str, timeout_sec: float = 2.0) -> dict[str, Any]:
    return get_sandbox().request(
        {
            "mode": "exec_script",
            "code": code,
            "test_script": test_script,
            "timeout_sec": timeout_sec,
        }
    )


def run_sandbox_sensor_suite(
    code: str,
    entry_point: str,
    public_assert: str,
    has_public_args: bool,
    public_args_code: str,
    probe_args_codes: list[str],
    spec_asserts: list[str],
    timeout_sec: float = 1.5,
) -> dict[str, Any]:
    return get_sandbox().request(
        {
            "mode": "sensor_suite",
            "code": code,
            "entry_point": entry_point,
            "public_assert": public_assert,
            "has_public_args": has_public_args,
            "public_args_code": public_args_code,
            "probe_args_codes": probe_args_codes,
            "spec_asserts": spec_asserts,
            "timeout_sec": timeout_sec,
        }
    )
