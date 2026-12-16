#!/usr/bin/env python3
"""Isolated 768 MB Fork-Server `unittest` Sandbox & Code Extractor for Exp SWARM-01.

Executes candidate multi-method Python classes against `y_ci` (visible 1-test-per-method smoke contract)
or `y_eval_hidden` (100% held-out unit + integration `Main` test suite) inside an isolated process group:
- `RLIMIT_AS = 768 MB` virtual address cap (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`)
- Isolated per-invocation `TemporaryDirectory` `cwd` (auto-cleaned so file-I/O classes never collide)
- Hard `timeout = 2.5s` enforced via `os.setsid()` + `os.killpg(..., SIGKILL)`
- Granular per-`(test_class, test_method)` pass/fail attribution and concise traceback extraction.
"""

from __future__ import annotations

import ast
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import re
import resource
import signal
import sys
import tempfile
import textwrap
import time
import traceback
import types
import unittest
from typing import Any

SANDBOX_RLIMIT_BYTES = 768 * 1024 * 1024
DEFAULT_TIMEOUT_SEC = 2.5

_FENCED_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_block(raw_text: str) -> str:
    """Extract Python source from fenced code blocks or raw `Code-Only` response."""
    txt = (raw_text or "").strip()
    if not txt:
        return ""
    blocks = _FENCED_BLOCK_RE.findall(txt)
    if blocks:
        # Prefer the longest syntactically valid Python block, else longest block
        best_valid = ""
        for b in blocks:
            cand = b.strip()
            try:
                ast.parse(cand)
                if len(cand) > len(best_valid):
                    best_valid = cand
            except SyntaxError:
                pass
        if best_valid:
            return best_valid
        return max((b.strip() for b in blocks), key=len)

    # Strip stray leading/trailing fences if truncated
    cleaned = re.sub(r"^```(?:python|py)?\s*", "", txt, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    try:
        ast.parse(cleaned)
        return cleaned
    except SyntaxError:
        pass

    # Fallback: slice from first `import `, `from `, `class `, `@`, or `def ` line
    lines = cleaned.splitlines()
    start_idx = None
    for idx, ln in enumerate(lines):
        s = ln.lstrip()
        if s.startswith(("import ", "from ", "class ", "def ", "@")):
            start_idx = idx
            break
    if start_idx is None:
        return cleaned
    sub_lines = lines[start_idx:]
    # Trim trailing conversational lines if needed
    for end_idx in range(len(sub_lines), 0, -1):
        cand = textwrap.dedent("\n".join(sub_lines[:end_idx])).strip()
        try:
            ast.parse(cand)
            return cand
        except SyntaxError:
            continue
    return textwrap.dedent("\n".join(sub_lines)).strip()


def count_pure_code_ast_and_prose_tokens(raw_response: str, extracted_code: str, tokenizer: Any) -> tuple[int, int, int]:
    """Return `(gen_tokens, code_ast_tokens, non_ast_prose_tokens)` for bureaucracy accounting."""
    def _tok_len(s: str) -> int:
        if not s:
            return 0
        if tokenizer is None:
            return len(s.split())
        return len(tokenizer.encode(s, add_special_tokens=False))

    gen_tok = _tok_len(raw_response)
    ast_src = ""
    if extracted_code.strip():
        try:
            tree = ast.parse(extracted_code)
            ast_src = ast.unparse(strip_all_docstrings_ast(tree))
        except SyntaxError:
            ast_src = extracted_code.strip()
    code_tok = min(gen_tok, _tok_len(ast_src))
    prose_tok = max(0, gen_tok - code_tok)
    return gen_tok, code_tok, prose_tok


def strip_all_docstrings_ast(tree: ast.AST) -> ast.AST:
    """Return a deep-mutated copy of `tree` with 100% of module, class, and function docstrings removed."""
    was_module = isinstance(tree, ast.Module)
    mod_tree = ast.fix_missing_locations(ast.parse(ast.unparse(tree)))
    for node in ast.walk(mod_tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                node.body.pop(0)
                if not node.body and not isinstance(node, ast.Module):
                    node.body.append(ast.Pass())
    fixed = ast.fix_missing_locations(mod_tree)
    if not was_module and len(fixed.body) == 1:
        return fixed.body[0]
    return fixed


def _format_concise_tb(err_text: str, max_chars: int = 360) -> str:
    lines = [ln.strip() for ln in (err_text or "").strip().splitlines() if ln.strip()]
    if not lines:
        return "UnknownError"
    tail = " | ".join(lines[-3:])
    return tail[:max_chars]


def _child_exec_unittest(conn_fd: int, payload: dict[str, Any]) -> None:
    """Child process entrypoint running inside isolated session, temp cwd, and 768 MB RLIMIT_AS."""
    os.setsid()
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    try:
        resource.setrlimit(resource.RLIMIT_AS, (SANDBOX_RLIMIT_BYTES, SANDBOX_RLIMIT_BYTES))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass

    assembled_code = str(payload.get("assembled_code", ""))
    test_suite_code = str(payload.get("test_suite_code", ""))
    class_name = str(payload.get("class_name", ""))

    out: dict[str, Any] = {
        "ok": False,
        "timed_out": False,
        "syntax_ok": False,
        "import_ok": False,
        "syntax_or_import_error": "",
        "total_tests": 0,
        "passed_tests": 0,
        "failed_tests": 0,
        "per_test_results": [],
        "per_class_passed": {},
    }

    orig_cwd = os.getcwd()
    try:
        try:
            ast.parse(assembled_code)
            out["syntax_ok"] = True
        except SyntaxError as se:
            out["syntax_or_import_error"] = f"SyntaxError line {se.lineno}: {se.msg}"
            return

        test_tree = ast.parse(test_suite_code)
        ordered_tc_names = [n.name for n in test_tree.body if isinstance(n, ast.ClassDef)]

        with tempfile.TemporaryDirectory(prefix="swarm01_sbx_") as tmpdir:
            os.chdir(tmpdir)
            # Suppress noisy stdout/stderr from candidate print/logging calls
            devnull_out = io.StringIO()
            old_stdout, old_stderr = sys.stdout, sys.stderr
            sys.stdout, sys.stderr = devnull_out, devnull_out
            try:
                mod = types.ModuleType("candidate_mod")
                mod.__dict__["__file__"] = str(Path(tmpdir) / "candidate_mod.py")
                try:
                    exec(compile(assembled_code, "candidate_code.py", "exec"), mod.__dict__)
                except Exception:
                    out["syntax_or_import_error"] = _format_concise_tb(traceback.format_exc())
                    return

                if class_name and class_name not in mod.__dict__:
                    out["syntax_or_import_error"] = f"Class `{class_name}` missing from assembled module"
                    return
                out["import_ok"] = True

                try:
                    exec(compile(test_suite_code, "test_suite.py", "exec"), mod.__dict__)
                except Exception:
                    out["syntax_or_import_error"] = "TestLoadError: " + _format_concise_tb(traceback.format_exc())
                    return

                loader = unittest.TestLoader()
                per_test: list[dict[str, Any]] = []
                per_cls_ok: dict[str, bool] = {}
                total_t = 0
                passed_t = 0

                for tc_name in ordered_tc_names:
                    tc_obj = mod.__dict__.get(tc_name)
                    if not (isinstance(tc_obj, type) and issubclass(tc_obj, unittest.TestCase)):
                        continue
                    test_names = loader.getTestCaseNames(tc_obj)
                    cls_all_pass = True
                    for t_name in test_names:
                        total_t += 1
                        res = unittest.TestResult()
                        suite = unittest.TestSuite([tc_obj(t_name)])
                        suite.run(res)
                        if res.wasSuccessful():
                            passed_t += 1
                            per_test.append(
                                {"test_class": tc_name, "test_name": t_name, "passed": True, "error": ""}
                            )
                        else:
                            cls_all_pass = False
                            errs = res.errors + res.failures
                            err_msg = _format_concise_tb(errs[0][1]) if errs else "TestFailed"
                            per_test.append(
                                {"test_class": tc_name, "test_name": t_name, "passed": False, "error": err_msg}
                            )
                    per_cls_ok[tc_name] = cls_all_pass and (len(test_names) > 0)

                out["total_tests"] = total_t
                out["passed_tests"] = passed_t
                out["failed_tests"] = total_t - passed_t
                out["per_test_results"] = per_test
                out["per_class_passed"] = per_cls_ok
                out["ok"] = (total_t > 0) and (passed_t == total_t)
            finally:
                sys.stdout, sys.stderr = old_stdout, old_stderr
                os.chdir(orig_cwd)
    except Exception:
        out["syntax_or_import_error"] = _format_concise_tb(traceback.format_exc())
    finally:
        try:
            os.chdir(orig_cwd)
        except Exception:
            pass
        try:
            os.write(conn_fd, (json.dumps(out) + "\n").encode("utf-8"))
        except Exception:
            pass


def _fork_server_loop(req_q: mp.Queue, resp_q: mp.Queue) -> None:
    """Pre-CUDA fork-server loop spawning disposable isolated child workers per unittest evaluation."""
    while True:
        msg = req_q.get()
        if msg is None:
            break
        req_id, payload = msg
        timeout_sec = float(payload.get("timeout_sec", DEFAULT_TIMEOUT_SEC))
        r_fd, w_fd = os.pipe()
        t0 = time.monotonic()
        pid = os.fork()
        if pid == 0:
            try:
                os.close(r_fd)
                _child_exec_unittest(w_fd, payload)
            finally:
                try:
                    os.close(w_fd)
                except Exception:
                    pass
                os._exit(0)

        os.close(w_fd)
        timed_out = False
        while True:
            wpid, _ = os.waitpid(pid, os.WNOHANG)
            if wpid == pid:
                break
            if (time.monotonic() - t0) > timeout_sec:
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
            time.sleep(0.004)

        chunks: list[bytes] = []
        while True:
            part = os.read(r_fd, 65536)
            if not part:
                break
            chunks.append(part)
        os.close(r_fd)
        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)

        if timed_out:
            resp_q.put(
                (
                    req_id,
                    {
                        "ok": False,
                        "timed_out": True,
                        "syntax_ok": True,
                        "import_ok": False,
                        "syntax_or_import_error": f"TimeoutError: Execution exceeded {timeout_sec:.1f}s limit",
                        "total_tests": 0,
                        "passed_tests": 0,
                        "failed_tests": 1,
                        "per_test_results": [],
                        "per_class_passed": {},
                        "exec_ms": elapsed_ms,
                    },
                )
            )
            continue

        raw = b"".join(chunks).decode("utf-8", errors="replace").strip()
        if not raw:
            resp_q.put(
                (
                    req_id,
                    {
                        "ok": False,
                        "timed_out": False,
                        "syntax_ok": False,
                        "import_ok": False,
                        "syntax_or_import_error": "SandboxCrashOrMemoryLimitExceeded",
                        "total_tests": 0,
                        "passed_tests": 0,
                        "failed_tests": 1,
                        "per_test_results": [],
                        "per_class_passed": {},
                        "exec_ms": elapsed_ms,
                    },
                )
            )
            continue
        parsed = json.loads(raw.splitlines()[-1])
        parsed["exec_ms"] = elapsed_ms
        resp_q.put((req_id, parsed))


class SwarmSandboxClient:
    """Clean fork-server client (spawn BEFORE loading CUDA models!)."""

    def __init__(self) -> None:
        ctx = mp.get_context("fork")
        self._req_q: mp.Queue = ctx.Queue()
        self._resp_q: mp.Queue = ctx.Queue()
        self._proc = ctx.Process(target=_fork_server_loop, args=(self._req_q, self._resp_q), daemon=True)
        self._proc.start()
        self._next_id = 1

    def run_unittest(
        self,
        assembled_code: str,
        test_suite_code: str,
        class_name: str,
        timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        self._req_q.put(
            (
                req_id,
                {
                    "assembled_code": assembled_code,
                    "test_suite_code": test_suite_code,
                    "class_name": class_name,
                    "timeout_sec": timeout_sec,
                },
            )
        )
        try:
            got_id, res = self._resp_q.get(timeout=timeout_sec + 5.0)
            assert got_id == req_id
            return res
        except queue.Empty:
            return {
                "ok": False,
                "timed_out": True,
                "syntax_ok": False,
                "import_ok": False,
                "syntax_or_import_error": "ForkServerQueueTimeout",
                "total_tests": 0,
                "passed_tests": 0,
                "failed_tests": 1,
                "per_test_results": [],
                "per_class_passed": {},
                "exec_ms": round((timeout_sec + 5.0) * 1000.0, 3),
            }

    def close(self) -> None:
        try:
            self._req_q.put(None)
            self._proc.join(timeout=2.0)
        except Exception:
            pass
        if self._proc.is_alive():
            self._proc.kill()
