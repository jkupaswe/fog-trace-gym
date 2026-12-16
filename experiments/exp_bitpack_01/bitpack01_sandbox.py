#!/usr/bin/env python3
"""Isolated Fork-Server Python Execution Sandbox for Exp BITPACK-01.

Enforces:
- `RLIMIT_AS = 768 MB` memory ceiling per forked child
- `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`
- `os.setsid()` + process-group `SIGKILL` on `timeout_sec` (`2.0s` default)
- Isolated temporary working directory per execution
- Separate scoring on `humaneval_base` and `humaneval_plus` (`80x` EvalPlus adversarial suite)
- Blinded `16`-input behavioral probe execution for posterior functional entropy `H_func(x)`
"""

from __future__ import annotations

import ast
import atexit
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
from typing import Any

RLIMIT_AS_BYTES = 768 * 1024 * 1024

_WORKER_CODE = r"""
import copy
import hashlib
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
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)
import numpy as np  # pre-warmed prior to fork

RLIMIT_BYTES = int(sys.argv[1])


def _normalize_val(val, depth=0):
    if depth >= 5:
        return f"<{type(val).__name__}>"
    if val is None or isinstance(val, bool):
        return repr(val)
    if isinstance(val, int):
        s = repr(val)
        return s if len(s) <= 64 else (s[:32] + f"..len{len(s)}.." + s[-16:])
    if isinstance(val, float):
        if math.isnan(val):
            return "nan"
        if math.isinf(val):
            return "inf" if val > 0 else "-inf"
        if abs(val) == 0.0:
            return "0"
        return f"{round(val, 6):.6f}".rstrip("0").rstrip(".")
    if isinstance(val, str):
        return repr(val[:120])
    if isinstance(val, bytes):
        return repr(val[:120])
    if isinstance(val, tuple):
        return "(" + ",".join(_normalize_val(x, depth + 1) for x in list(val)[:24]) + ")"
    if isinstance(val, list):
        return "[" + ",".join(_normalize_val(x, depth + 1) for x in val[:24]) + "]"
    if isinstance(val, set):
        items = sorted(_normalize_val(x, depth + 1) for x in list(val)[:24])
        return "{" + ",".join(items) + "}"
    if isinstance(val, dict):
        items = sorted(
            (_normalize_val(k, depth + 1), _normalize_val(v, depth + 1))
            for k, v in list(val.items())[:24]
        )
        return "{" + ",".join(f"{k}:{v}" for k, v in items) + "}"
    return repr(val)[:120]


def _child_execute(req):
    mode = req["mode"]
    code = req["code"]
    preamble = req.get("preamble", "")
    full_module = (preamble + "\n\n" + code).strip() if preamble else code
    ns = {"__builtins__": __builtins__, "__name__": "__sandbox__"}

    devnull_out = io.StringIO()
    sys.stdout = devnull_out
    sys.stderr = devnull_out

    if mode == "exec_script":
        script = full_module + "\n\n" + req["test_script"]
        try:
            exec(compile(script, "<sandbox_script>", "exec"), ns, ns)
            return {"ok": True, "error_type": "", "error_msg": ""}
        except BaseException as exc:
            msg = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            return {"ok": False, "error_type": type(exc).__name__, "error_msg": msg[:260]}

    if mode == "probe_suite":
        entry_point = req["entry_point"]
        probe_args_codes = req.get("probe_args_codes", [])
        code_tag = hashlib.sha256(code.encode("utf-8", errors="replace")).hexdigest()[:10]
        try:
            exec(compile(full_module, "<candidate>", "exec"), ns, ns)
        except BaseException as exc:
            return {
                "module_ok": False,
                "error_type": type(exc).__name__,
                "behavior": [["SYNTAX_OR_LOAD_ERR", f"{type(exc).__name__}:{code_tag}"] for _ in probe_args_codes],
            }

        fn = ns.get(entry_point)
        if not callable(fn):
            return {
                "module_ok": False,
                "error_type": "MissingEntryPoint",
                "behavior": [["MISSING_ENTRY", code_tag] for _ in probe_args_codes],
            }

        safe_eval_ns = {
            "__builtins__": {
                "set": set,
                "tuple": tuple,
                "list": list,
                "dict": dict,
                "frozenset": frozenset,
                "complex": complex,
            }
        }
        behavior = []
        ret_count = 0
        for p_code in probe_args_codes:
            try:
                raw_args = eval(p_code, safe_eval_ns)
                run_args = copy.deepcopy(raw_args)
            except BaseException as exc:
                behavior.append(["PROBE_PARSE_ERR", type(exc).__name__])
                continue
            try:
                out = fn(*run_args)
                behavior.append(["RET", _normalize_val(out)])
                ret_count += 1
            except BaseException as exc:
                behavior.append(["EXC", type(exc).__name__])

        return {
            "module_ok": True,
            "error_type": "",
            "ret_count": ret_count,
            "behavior": behavior,
        }

    return {"ok": False, "error_type": "ValueError", "error_msg": f"Unknown mode {mode}"}


def _run_forked(req):
    timeout_sec = float(req.get("timeout_sec", 2.0))
    n_probes = len(req.get("probe_args_codes", []))
    code_tag = hashlib.sha256(req.get("code", "").encode("utf-8", errors="replace")).hexdigest()[:10]
    tmpdir = tempfile.mkdtemp(prefix="bp01_sbx_")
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
                    "error_type": type(exc).__name__,
                    "error_msg": str(exc)[:200],
                    "behavior": [["SBX_ERR", f"{type(exc).__name__}:{code_tag}"] for _ in range(n_probes)],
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
        wpid, _ = os.waitpid(pid, os.WNOHANG)
        if wpid == pid:
            break
        if time.monotonic() >= deadline:
            timed_out = True
            for kill_fn in (lambda: os.killpg(pid, signal.SIGKILL), lambda: os.kill(pid, signal.SIGKILL)):
                try:
                    kill_fn()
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
            "error_type": "TimeoutError",
            "error_msg": f"Execution exceeded {timeout_sec:.1f}s limit.",
            "behavior": [["TIMEOUT", code_tag] for _ in range(n_probes)],
        }

    raw_bytes = b"".join(chunks)
    if not raw_bytes:
        return {
            "ok": False,
            "module_ok": False,
            "error_type": "MemoryOrCrashError",
            "error_msg": "Child exited without response (RLIMIT_AS=768MB or signal).",
            "behavior": [["CRASH", code_tag] for _ in range(n_probes)],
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

_FENCED_PY_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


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


def run_probe_suite(
    candidate_code: str,
    signature_preamble: str,
    entry_point: str,
    probe_args_codes: list[str],
    timeout_sec: float = 2.0,
) -> dict[str, Any]:
    """Execute `candidate_code` against `16` blinded probe argument tuples (`timeout = 2.0s`)."""
    if not str(candidate_code).strip():
        tag = hashlib.sha256(b"").hexdigest()[:10]
        return {
            "module_ok": False,
            "error_type": "EmptyCode",
            "ret_count": 0,
            "behavior": [["EMPTY_CODE", tag] for _ in probe_args_codes],
        }
    return get_sandbox().request(
        {
            "mode": "probe_suite",
            "code": candidate_code,
            "preamble": signature_preamble,
            "entry_point": entry_point,
            "probe_args_codes": probe_args_codes,
            "timeout_sec": timeout_sec,
        }
    )


def evaluate_humaneval_ground_truth(
    candidate_code: str,
    signature_preamble: str,
    entry_point: str,
    humaneval_base_test: str,
    humaneval_plus_test: str,
    base_timeout_sec: float = 2.0,
    plus_timeout_sec: float = 2.0,
) -> dict[str, Any]:
    """Air-gapped ground-truth scorer on `humaneval_base` and `humaneval_plus` (`80x` EvalPlus)."""
    if not str(candidate_code).strip():
        return {
            "base_pass": False,
            "plus_pass": False,
            "base_error": "EmptyCode",
            "plus_error": "EmptyCode",
        }
    base_script = humaneval_base_test.rstrip() + f"\n\ncheck({entry_point})\n"
    plus_script = humaneval_plus_test.rstrip() + f"\n\ncheck({entry_point})\n"

    base_res = get_sandbox().request(
        {
            "mode": "exec_script",
            "code": candidate_code,
            "preamble": signature_preamble,
            "test_script": base_script,
            "timeout_sec": base_timeout_sec,
        }
    )
    plus_res = get_sandbox().request(
        {
            "mode": "exec_script",
            "code": candidate_code,
            "preamble": signature_preamble,
            "test_script": plus_script,
            "timeout_sec": plus_timeout_sec,
        }
    )
    b_ok = bool(base_res.get("ok", False))
    p_ok = bool(plus_res.get("ok", False))
    return {
        "base_pass": b_ok,
        "plus_pass": p_ok,
        "base_error": "" if b_ok else f"{base_res.get('error_type')}: {base_res.get('error_msg')}",
        "plus_error": "" if p_ok else f"{plus_res.get('error_type')}: {plus_res.get('error_msg')}",
    }


def extract_python_code(
    raw_response: str,
    entry_point: str,
    signature_and_imports: str,
) -> str:
    """Extract executable Python module from an assistant generation."""
    text = (raw_response or "").strip()
    if not text:
        return ""
    blocks = _FENCED_PY_RE.findall(text)
    candidate = ""
    if blocks:
        for b in blocks:
            if f"def {entry_point}" in b:
                candidate = b.strip()
                break
        if not candidate:
            candidate = blocks[0].strip()
    else:
        # Strip unclosed fence if truncated after ```python
        if "```" in text:
            after = text.split("```", 1)[1]
            if after.lower().startswith("python"):
                after = after[6:]
            elif after.lower().startswith("py"):
                after = after[2:]
            candidate = after.split("```", 1)[0].strip()
        else:
            candidate = text

    if not candidate:
        return ""

    if f"def {entry_point}" in candidate:
        return candidate

    # If the model emitted only an indented/unindented body without repeating `def entry_point(...):`
    lines = candidate.splitlines()
    if lines and not lines[0].startswith((" ", "\t")):
        body = "\n".join("    " + ln if ln.strip() else "" for ln in lines)
    else:
        body = candidate
    return signature_and_imports.rstrip() + "\n" + body + "\n"


def extract_pure_code_ast_source(extracted_code: str) -> str:
    """Return docstring/comment-stripped canonical AST unparse of `extracted_code` for `Code_AST_Tokens`."""
    if not extracted_code.strip():
        return ""
    try:
        tree = ast.parse(extracted_code)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    node.body = node.body[1:] or [ast.Pass()]
        return ast.unparse(tree)
    except SyntaxError:
        return extracted_code.strip()
