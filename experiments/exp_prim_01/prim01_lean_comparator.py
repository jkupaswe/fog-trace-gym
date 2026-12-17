#!/usr/bin/env python3
"""Sandboxed Lean 4 (`v4.18.0`) `.olean` Compiler & `Comparator`-Grade Kernel Environment Runner.

Wraps:
1. Precompiled `VerinaPrelude.olean` workspace (`< 250 ms` single-file Lean kernel checks).
2. Native compiled `comparator_audit` C++ binary (`ComparatorAudit.lean`) inspecting compiled
   `Challenge.olean` vs. `Solution.olean` inside Lean's kernel `Environment`:
   - Exact `Expr` type & definitional value identity of all outer challenge declarations (`locked` / `locked_no_prim`),
   - Outer type signature identity + kernel transitive self-call ban (`ai_verifier`),
   - Transitive axiom closure (`Lean.CollectAxioms.collect` ⊆ `{propext, Quot.sound, Classical.choice}`),
   - User-space constant safety (`0` `unsafe`, `0` `@[extern]`, `0` `@[implemented_by]`, `0` `partial`/`opaque` in spec/proof),
   - Kernel-level tracking of `imported_lib_consts_used` from `InventedATGLib.olean`.
3. Transactional `InventedATGLib.lean` bank-or-rollback precompiler for cross-wave library building.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import resource
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Any

EXP_DIR = Path(__file__).resolve().parent
COMPARATOR_LEAN_SRC = EXP_DIR / "ComparatorAudit.lean"

SANDBOX_RLIMIT_AS_BYTES = 4 * 1024 * 1024 * 1024  # 4 GiB virtual address ceiling
SANDBOX_RLIMIT_CPU_SEC = 10
DEFAULT_WALL_TIMEOUT_SEC = 10.0

PRELUDE_LEAN_CONTENT = """import Std.Data.HashMap
import Std.Data.HashSet
"""

_FENCED_LEAN_RE = re.compile(r"```(?:lean4?|)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_lean_block(raw_text: str) -> str:
    """Extract Lean 4 code from markdown fenced blocks or raw response."""
    txt = (raw_text or "").strip()
    if not txt:
        return ""
    blocks = _FENCED_LEAN_RE.findall(txt)
    if blocks:
        # Prefer the last non-empty fenced block (provers often reason first, then emit final block)
        non_empty = [b.strip() for b in blocks if b.strip()]
        if non_empty:
            return non_empty[-1]
    cleaned = re.sub(r"^```(?:lean4?)?\s*", "", txt, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    return cleaned


def render_lean_literal(lean_type: str, value: Any) -> str:
    """Render a VERINA JSON test literal into a parenthesized Lean 4 expression."""
    t = lean_type.strip()
    if t == "Bool":
        s = str(value).strip().lower()
        return f"({s})"
    if t == "String":
        raw = str(value)
        esc = raw.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
        return f'("{esc}")'
    if t == "Char":
        raw = str(value)
        if len(raw) >= 2 and raw.startswith("'") and raw.endswith("'"):
            raw = raw[1:-1]
        esc = raw.replace("\\", "\\\\").replace("'", "\\'")
        return f"('{esc}')"
    return f"({value})"


def build_verina_lean_module(
    signature: dict[str, Any],
    precond_body: str,
    code_body: str,
    postcond_body: str,
    proof_body: str,
    extra_imports: list[str] | None = None,
    precond_aux: str = "",
    code_aux: str = "",
    postcond_aux: str = "",
    proof_aux: str = "",
) -> str:
    """Assemble a clean, deterministic Lean 4 module matching VERINA's exact declaration layout."""
    fn_name = str(signature["name"])
    p_names = list(signature["parameters"]["param_name"])
    p_types = list(signature["parameters"]["param_type"])
    ret_type = str(signature["return_type"])

    imports = ["import VerinaPrelude"]
    for imp in extra_imports or []:
        s = imp.strip()
        if s and s not in imports:
            imports.append(s if s.startswith("import ") else f"import {s}")

    param_binders = " ".join(f"({pn} : {pt})" for pn, pt in zip(p_names, p_types))
    param_args = " ".join(f"({pn})" for pn in p_names)
    pre_name = f"{fn_name}_precond"
    post_name = f"{fn_name}_postcond"
    thm_name = f"{fn_name}_spec_satisfied"
    h_pre = f"(h_precond : {pre_name} {param_args})".strip() if p_names else f"(h_precond : {pre_name})"

    def _indent_body(b: str, fallback: str) -> str:
        s = (b or "").strip()
        if not s:
            s = fallback
        return "\n".join("  " + ln if ln.strip() else "" for ln in s.splitlines())

    parts: list[str] = [
        "\n".join(imports),
        "set_option linter.unusedVariables false",
        "set_option maxRecDepth 4096",
        "",
    ]
    if precond_aux.strip():
        parts.extend([precond_aux.strip(), ""])

    parts.extend(
        [
            "@[reducible, simp]",
            f"def {pre_name} {param_binders} : Prop :=",
            _indent_body(precond_body, "True"),
            "",
        ]
    )

    if code_aux.strip():
        parts.extend([code_aux.strip(), ""])

    parts.extend(
        [
            f"def {fn_name} {param_binders} {h_pre} : {ret_type} :=",
            _indent_body(code_body, "sorry"),
            "",
        ]
    )

    if postcond_aux.strip():
        parts.extend([postcond_aux.strip(), ""])

    parts.extend(
        [
            "@[reducible, simp]",
            f"def {post_name} {param_binders} (result : {ret_type}) {h_pre} : Prop :=",
            _indent_body(postcond_body, "True"),
            "",
        ]
    )

    if proof_aux.strip():
        parts.extend([proof_aux.strip(), ""])

    call_fn = f"({fn_name} {param_args} h_precond)" if p_names else f"({fn_name} h_precond)"
    post_app = (
        f"{post_name} {param_args} {call_fn} h_precond"
        if p_names
        else f"{post_name} {call_fn} h_precond"
    )

    # Allow either tactic block (`by ...`) or term proof if user omitted `by`
    p_clean = (proof_body or "sorry").strip()
    if p_clean.startswith("by\n") or p_clean.startswith("by "):
        p_clean = p_clean[2:].strip()
    parts.extend(
        [
            f"theorem {thm_name} {param_binders} {h_pre} :",
            f"    {post_app} := by",
            _indent_body(p_clean, "sorry"),
            "",
        ]
    )
    return "\n".join(parts)


def _sandbox_preexec() -> None:
    os.setsid()
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (SANDBOX_RLIMIT_CPU_SEC, SANDBOX_RLIMIT_CPU_SEC))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_AS, (SANDBOX_RLIMIT_AS_BYTES, SANDBOX_RLIMIT_AS_BYTES))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    except Exception:
        pass


def run_sandboxed_cmd(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout_sec: float = DEFAULT_WALL_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Execute a subprocess inside a dedicated session with RLIMIT_AS, RLIMIT_CPU, and SIGKILL timeout."""
    t0 = time.monotonic()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        preexec_fn=_sandbox_preexec,
    )
    timed_out = False
    try:
        out, err = proc.communicate(timeout=timeout_sec)
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.kill()
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
    return {
        "returncode": -9 if timed_out else proc.returncode,
        "timed_out": timed_out,
        "stdout": out or "",
        "stderr": err or "",
        "elapsed_ms": elapsed_ms,
    }


def format_concise_lean_feedback(raw_output: str, max_chars: int = 900) -> str:
    """Extract actionable Lean 4 error lines and unsolved proof goals (`⊢ ...`) for next round."""
    lines = [
        ln
        for ln in (raw_output or "").splitlines()
        if "warning: declaration uses 'sorry'" not in ln
    ]
    joined = "\n".join(lines).strip()
    if not joined:
        return ""
    if len(joined) <= max_chars:
        return joined
    return joined[:max_chars] + "\n...[truncated]"


class LeanComparatorWorkspace:
    """Manages precompiled `VerinaPrelude.olean`, `comparator_audit` binary, and isolated audits."""

    def __init__(self, ws_dir: str | Path | None = None, elan_bin_dir: str | Path | None = None) -> None:
        self.ws_dir = Path(ws_dir or "/home/antigravity/.cache/exp_prim_01/lean_ws").resolve()
        self.ws_dir.mkdir(parents=True, exist_ok=True)
        self.libs_dir = self.ws_dir / "libs"
        self.libs_dir.mkdir(parents=True, exist_ok=True)

        elan_dir = Path(elan_bin_dir or (Path.home() / ".elan" / "bin")).resolve()
        self.lean_bin = str(elan_dir / "lean")
        self.leanc_bin = str(elan_dir / "leanc")
        if not Path(self.lean_bin).is_file():
            found = shutil.which("lean")
            assert found, f"Lean 4 binary not found in {elan_dir} or PATH"
            self.lean_bin = found
            self.leanc_bin = shutil.which("leanc") or str(Path(found).parent / "leanc")

        self.prelude_olean = self.ws_dir / "VerinaPrelude.olean"
        self.comparator_bin = self.ws_dir / "comparator_audit"
        self.ensure_workspace_compiled()

    def base_env(self, extra_lean_paths: list[Path] | None = None) -> dict[str, str]:
        paths = [str(p.resolve()) for p in (extra_lean_paths or [])]
        paths.extend([str(self.libs_dir), str(self.ws_dir)])
        lean_path = ":".join(dict.fromkeys(paths))
        return {
            "PATH": f"{Path(self.lean_bin).parent}:/usr/local/bin:/usr/bin:/bin",
            "HOME": str(Path.home()),
            "LEAN_PATH": lean_path,
        }

    def ensure_workspace_compiled(self) -> None:
        """Idempotently precompile `VerinaPrelude.olean` and native `comparator_audit` binary."""
        prelude_lean = self.ws_dir / "VerinaPrelude.lean"
        if not self.prelude_olean.is_file() or not prelude_lean.is_file():
            prelude_lean.write_text(PRELUDE_LEAN_CONTENT, encoding="utf-8")
            subprocess.run(
                [self.lean_bin, "-o", "VerinaPrelude.olean", "VerinaPrelude.lean"],
                cwd=str(self.ws_dir),
                env=self.base_env(),
                check=True,
            )

        comp_dst = self.ws_dir / "ComparatorAudit.lean"
        src_bytes = COMPARATOR_LEAN_SRC.read_bytes()
        need_build = (
            not self.comparator_bin.is_file()
            or not comp_dst.is_file()
            or comp_dst.read_bytes() != src_bytes
        )
        if need_build:
            comp_dst.write_bytes(src_bytes)
            c_file = self.ws_dir / "ComparatorAudit.c"
            libdir = subprocess.run(
                [self.lean_bin, "--print-libdir"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
            subprocess.run(
                [self.lean_bin, "-c", str(c_file), str(comp_dst)],
                cwd=str(self.ws_dir),
                env=self.base_env(),
                check=True,
            )
            subprocess.run(
                [
                    self.leanc_bin,
                    "-O2",
                    "-rdynamic",
                    f"-Wl,-rpath,{libdir}",
                    "-o",
                    str(self.comparator_bin),
                    str(c_file),
                    "-lleanshared",
                ],
                cwd=str(self.ws_dir),
                env=self.base_env(),
                check=True,
            )

    def init_empty_invented_lib(self, lib_mod_name: str) -> Path:
        """Initialize an empty precompiled `<lib_mod_name>.lean` + `.olean` in `libs_dir`."""
        lean_p = self.libs_dir / f"{lib_mod_name}.lean"
        olean_p = self.libs_dir / f"{lib_mod_name}.olean"
        header = f"import VerinaPrelude\nset_option linter.unusedVariables false\n\n-- Banked cross-wave primitives for {lib_mod_name}\n"
        lean_p.write_text(header, encoding="utf-8")
        subprocess.run(
            [self.lean_bin, "-o", olean_p.name, lean_p.name],
            cwd=str(self.libs_dir),
            env=self.base_env(),
            check=True,
        )
        return lean_p

    def try_bank_primitive_into_lib(
        self,
        lib_mod_name: str,
        snippet_src: str,
        timeout_sec: float = 10.0,
    ) -> dict[str, Any]:
        """Transactionally append `snippet_src` to `<lib_mod_name>.lean`, kernel-audit, or rollback."""
        snippet = (snippet_src or "").strip()
        if not snippet:
            return {"banked": False, "reason": "empty_snippet"}

        lean_p = self.libs_dir / f"{lib_mod_name}.lean"
        olean_p = self.libs_dir / f"{lib_mod_name}.olean"
        if not lean_p.is_file():
            self.init_empty_invented_lib(lib_mod_name)

        prev_src = lean_p.read_text(encoding="utf-8")
        prev_olean = olean_p.read_bytes() if olean_p.is_file() else b""

        candidate_lib_src = prev_src.rstrip() + "\n\n" + snippet + "\n"
        with tempfile.TemporaryDirectory(prefix="prim01_lib_", dir=str(self.ws_dir)) as tmpd:
            tpath = Path(tmpd)
            tmp_lean = tpath / f"{lib_mod_name}.lean"
            tmp_olean = tpath / f"{lib_mod_name}.olean"
            tmp_lean.write_text(candidate_lib_src, encoding="utf-8")

            env = self.base_env([tpath])
            comp_res = run_sandboxed_cmd(
                [self.lean_bin, "-o", tmp_olean.name, tmp_lean.name],
                cwd=tpath,
                env=env,
                timeout_sec=timeout_sec,
            )
            if comp_res["returncode"] != 0:
                return {
                    "banked": False,
                    "reason": "lib_compile_error",
                    "feedback": format_concise_lean_feedback(comp_res["stdout"] + "\n" + comp_res["stderr"]),
                }

            for olean_f in self.ws_dir.glob("*.olean"):
                dst = tpath / olean_f.name
                if not dst.exists():
                    os.symlink(olean_f, dst)

            aud_res = run_sandboxed_cmd(
                [
                    str(self.comparator_bin),
                    str(tpath),
                    "lib_only",
                    "_",
                    lib_mod_name,
                    "_",
                    "_",
                    "_",
                    "_",
                ],
                cwd=tpath,
                env=env,
                timeout_sec=timeout_sec,
            )
            try:
                aud_json = json.loads(aud_res["stdout"].strip().splitlines()[-1])
            except Exception:
                aud_json = {"ok": False, "reason": "audit_parse_error", "details": [aud_res["stdout"], aud_res["stderr"]]}

            if not aud_json.get("ok", False):
                # Rollback guaranteed (live files were never overwritten)
                if prev_olean:
                    olean_p.write_bytes(prev_olean)
                lean_p.write_text(prev_src, encoding="utf-8")
                return {
                    "banked": False,
                    "reason": str(aud_json.get("reason", "lib_audit_failed")),
                    "details": aud_json.get("details", []),
                }

            # Commit verified `.lean` and `.olean` atomically to `libs_dir`
            lean_p.write_text(candidate_lib_src, encoding="utf-8")
            olean_p.write_bytes(tmp_olean.read_bytes())
            return {
                "banked": True,
                "reason": "clean",
                "lib_consts_audited": int(aud_json.get("lib_consts_audited", 0)),
            }

    def compile_and_audit_solution(
        self,
        challenge_lean_src: str,
        solution_lean_src: str,
        signature: dict[str, Any],
        mode: str,
        timeout_sec: float = DEFAULT_WALL_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        """Compile `Challenge.olean` + `Solution.olean` in isolated temp sandbox & run `comparator_audit`."""
        fn_name = str(signature["name"])
        pre_name = f"{fn_name}_precond"
        post_name = f"{fn_name}_postcond"
        thm_name = f"{fn_name}_spec_satisfied"

        t0 = time.monotonic()
        chal_cache_dir = self.ws_dir / "chal_cache"
        chal_cache_dir.mkdir(parents=True, exist_ok=True)
        import hashlib
        chal_hash = hashlib.sha256(challenge_lean_src.encode("utf-8")).hexdigest()[:16]
        chal_mod_name = f"Chal_{chal_hash}"
        cached_chal_olean = chal_cache_dir / f"{chal_mod_name}.olean"

        with tempfile.TemporaryDirectory(prefix="prim01_aud_") as tmpd:
            tpath = Path(tmpd)
            env = self.base_env([tpath, chal_cache_dir])

            if not cached_chal_olean.is_file():
                tmp_chal_lean = tpath / f"{chal_mod_name}.lean"
                tmp_chal_lean.write_text(challenge_lean_src, encoding="utf-8")
                c_res = run_sandboxed_cmd(
                    [self.lean_bin, "-o", str(cached_chal_olean), str(tmp_chal_lean)],
                    cwd=tpath,
                    env=env,
                    timeout_sec=timeout_sec,
                )
                if c_res["returncode"] != 0:
                    return {
                        "compile_ok": False,
                        "kernel_cert": False,
                        "reason": "challenge_compile_failed",
                        "compiler_feedback": format_concise_lean_feedback(c_res["stdout"] + "\n" + c_res["stderr"]),
                        "imported_lib_consts_used": [],
                        "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                    }

            (tpath / "Solution.lean").write_text(solution_lean_src, encoding="utf-8")
            s_res = run_sandboxed_cmd(
                [self.lean_bin, "-o", "Solution.olean", "Solution.lean"],
                cwd=tpath,
                env=env,
                timeout_sec=timeout_sec,
            )
            raw_s_out = (s_res["stdout"] + "\n" + s_res["stderr"]).strip()
            if s_res["returncode"] != 0:
                return {
                    "compile_ok": False,
                    "kernel_cert": False,
                    "timed_out": s_res["timed_out"],
                    "reason": "timeout" if s_res["timed_out"] else "solution_compile_error",
                    "compiler_feedback": format_concise_lean_feedback(raw_s_out),
                    "imported_lib_consts_used": [],
                    "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
                }

            os.symlink(cached_chal_olean, tpath / f"{chal_mod_name}.olean")
            for olean_f in self.ws_dir.glob("*.olean"):
                dst = tpath / olean_f.name
                if not dst.exists():
                    os.symlink(olean_f, dst)
            for olean_f in self.libs_dir.glob("*.olean"):
                dst = tpath / olean_f.name
                if not dst.exists():
                    os.symlink(olean_f, dst)

            a_res = run_sandboxed_cmd(
                [
                    str(self.comparator_bin),
                    str(tpath),
                    mode,
                    chal_mod_name,
                    "Solution",
                    fn_name,
                    pre_name,
                    post_name,
                    thm_name,
                ],
                cwd=tpath,
                env=env,
                timeout_sec=timeout_sec,
            )
            try:
                last_ln = a_res["stdout"].strip().splitlines()[-1]
                aud = json.loads(last_ln)
            except Exception:
                aud = {
                    "ok": False,
                    "reason": "comparator_crash_or_invalid_json",
                    "details": [a_res["stdout"][:300], a_res["stderr"][:300]],
                }

            ok = bool(aud.get("ok", False))
            feedback = ""
            if not ok:
                feedback = f"ComparatorKernelReject[{aud.get('reason')}]: {aud.get('details', [])}"

            return {
                "compile_ok": True,
                "kernel_cert": ok,
                "timed_out": False,
                "reason": str(aud.get("reason", "clean" if ok else "audit_failed")),
                "details": aud.get("details", []),
                "axioms": aud.get("axioms", []),
                "imported_lib_consts_used": aud.get("imported_lib_consts_used", []),
                "compiler_feedback": feedback,
                "elapsed_ms": round((time.monotonic() - t0) * 1000.0, 2),
            }

    def run_lean_script(
        self,
        lean_src: str,
        timeout_sec: float = DEFAULT_WALL_TIMEOUT_SEC,
    ) -> dict[str, Any]:
        """Run a standalone `.lean` check/eval script in an isolated temporary directory."""
        with tempfile.TemporaryDirectory(prefix="prim01_eval_") as tmpd:
            tpath = Path(tmpd)
            (tpath / "EvalCheck.lean").write_text(lean_src, encoding="utf-8")
            res = run_sandboxed_cmd(
                [self.lean_bin, "EvalCheck.lean"],
                cwd=tpath,
                env=self.base_env([tpath]),
                timeout_sec=timeout_sec,
            )
            return res
