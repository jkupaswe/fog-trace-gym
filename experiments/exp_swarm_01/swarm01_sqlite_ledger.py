#!/usr/bin/env python3
"""Transactional `sqlite3` WAL Source-of-Truth Ledger & `$0` AST Class Grafter for Exp SWARM-01.

Strictly zero-leakage module: receives ONLY public skeleton/task definitions and visible `y_ci`
runtime smoke results (`0` access to held-out tests or reference implementations).

Relational Schema (`PRAGMA journal_mode=WAL`):
1. `state_schema(class_id, attr_name, inferred_type, init_expr)`
2. `method_tasks(class_id, method_idx, method_name, typed_signature, sibling_signatures_json,
                 verbatim_docstring, smoke_test_ast_src, status, current_method_code, last_error_trace)`
3. `class_commits(class_id PRIMARY KEY, round_idx, assembled_code, ci_energy)`
   - Enforces atomic Metropolis non-thrashing gate inside SQLite:
     `UPDATE class_commits SET round_idx=?, assembled_code=?, ci_energy=? WHERE class_id=? AND ? < ci_energy`
     (`rowcount == 0` deterministically rejects regressing or non-improving patches at `R = 0`).
"""

from __future__ import annotations

import ast
import copy
import json
from pathlib import Path
import sqlite3
import textwrap
from typing import Any

from swarm01_sandbox import extract_python_block, strip_all_docstrings_ast


def _infer_expr_type(node: ast.AST | None, param_types: dict[str, str]) -> str:
    if node is None:
        return "Any"
    if isinstance(node, ast.Constant):
        if node.value is None:
            return "Optional[Any]"
        return type(node.value).__name__
    if isinstance(node, ast.List) or isinstance(node, ast.ListComp):
        return "list"
    if isinstance(node, ast.Dict) or isinstance(node, ast.DictComp):
        return "dict"
    if isinstance(node, ast.Set) or isinstance(node, ast.SetComp):
        return "set"
    if isinstance(node, ast.Tuple):
        return "tuple"
    if isinstance(node, ast.Call):
        fn_src = ast.unparse(node.func)
        if fn_src in ("list", "dict", "set", "tuple", "int", "float", "str", "bool", "deque", "defaultdict"):
            return fn_src
        return f"Call[{fn_src}]"
    if isinstance(node, ast.Name) and node.id in param_types:
        return param_types[node.id]
    if isinstance(node, ast.BinOp):
        return _infer_expr_type(node.left, param_types)
    return "Any"


def extract_init_state_schema_ast(class_src: str, class_name: str) -> list[dict[str, str]]:
    """Walk `__init__` (and class body attributes) via Python `ast` at `$0` to extract `self.<attr>` schema."""
    tree = ast.parse(class_src)
    cls_node = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name),
        None,
    )
    if cls_node is None:
        return []

    rows: dict[str, dict[str, str]] = {}

    # Also capture class-level constants/attributes (e.g. `PI = 3.14` or lookup dicts)
    for stmt in cls_node.body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    rows[f"cls.{tgt.id}"] = {
                        "attr_name": f"cls.{tgt.id}",
                        "inferred_type": _infer_expr_type(stmt.value, {}),
                        "init_expr": ast.unparse(stmt.value),
                    }

    init_fn = next(
        (
            n
            for n in cls_node.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__init__"
        ),
        None,
    )
    if init_fn is None:
        return [rows[k] for k in sorted(rows)]

    # Infer parameter types from annotations or default values
    param_types: dict[str, str] = {}
    args = init_fn.args.args
    defaults = init_fn.args.defaults
    n_non_def = len(args) - len(defaults)
    for idx, arg in enumerate(args):
        if arg.arg in ("self", "cls"):
            continue
        if arg.annotation is not None:
            param_types[arg.arg] = ast.unparse(arg.annotation)
        elif idx >= n_non_def:
            def_node = defaults[idx - n_non_def]
            param_types[arg.arg] = _infer_expr_type(def_node, {})
        else:
            param_types[arg.arg] = "param"

    for node in ast.walk(init_fn):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if (
                    isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == "self"
                ):
                    rows[f"self.{tgt.attr}"] = {
                        "attr_name": f"self.{tgt.attr}",
                        "inferred_type": _infer_expr_type(node.value, param_types),
                        "init_expr": ast.unparse(node.value),
                    }
        elif isinstance(node, ast.AnnAssign):
            tgt = node.target
            if (
                isinstance(tgt, ast.Attribute)
                and isinstance(tgt.value, ast.Name)
                and tgt.value.id == "self"
            ):
                rows[f"self.{tgt.attr}"] = {
                    "attr_name": f"self.{tgt.attr}",
                    "inferred_type": ast.unparse(node.annotation),
                    "init_expr": ast.unparse(node.value) if node.value is not None else "None",
                }

    return [rows[k] for k in sorted(rows)]


def is_init_unimplemented_stub(class_src: str, class_name: str) -> bool:
    """Return True iff `__init__` accepts constructor parameters beyond `self` yet its body is `pass`/`...`."""
    tree = strip_all_docstrings_ast(ast.parse(class_src))
    cls_node = next(
        (n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name),
        None,
    )
    if cls_node is None:
        return False
    init_fn = next(
        (
            n
            for n in cls_node.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__init__"
        ),
        None,
    )
    if init_fn is None or len(init_fn.args.args) <= 1:
        return False
    if len(init_fn.body) == 1:
        stmt = init_fn.body[0]
        if isinstance(stmt, ast.Pass):
            return True
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and stmt.value.value is Ellipsis:
            return True
    return False


def parse_worker_emission_ast(
    raw_worker_text: str,
    target_method_name: str,
) -> tuple[
    ast.FunctionDef | ast.AsyncFunctionDef | None,
    list[ast.FunctionDef | ast.AsyncFunctionDef],
    list[ast.Import | ast.ImportFrom],
    str,
]:
    """Parse a worker's method emission into `(target_fn, extra_helper_fns, extra_imports, parse_err)`."""
    extracted = extract_python_block(raw_worker_text)
    if not extracted.strip():
        return None, [], [], "EmptyWorkerOutput"

    s = extracted.strip()
    candidates = [
        textwrap.dedent(s),
        "class _WorkerScope:\n    " + s,
        "class _WorkerScope:\n" + "\n".join("    " + ln for ln in textwrap.dedent(s).splitlines()),
    ]
    last_err = ""
    for cand in candidates:
        try:
            tree = ast.parse(cand)
        except SyntaxError as se:
            last_err = f"SyntaxError line {se.lineno}: {se.msg}"
            continue

        imports: list[ast.Import | ast.ImportFrom] = []
        fns: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                imports.append(node)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                fns.append(node)
            elif isinstance(node, ast.ClassDef):
                for cnode in node.body:
                    if isinstance(cnode, (ast.Import, ast.ImportFrom)):
                        imports.append(cnode)
                    elif isinstance(cnode, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        fns.append(cnode)

        if not fns:
            last_err = "NoFunctionDefFound"
            continue

        target_fn = next((fn for fn in fns if fn.name == target_method_name), None)
        if target_fn is None:
            # If worker emitted a single function with a slightly wrong name, rename it to target_method_name
            target_fn = copy.deepcopy(fns[0])
            orig_first = fns[0]
            target_fn.name = target_method_name
            helpers = [fn for fn in fns if fn is not orig_first and fn.name != "__init__"]
        else:
            helpers = [fn for fn in fns if fn is not target_fn and fn.name != "__init__"]
        return target_fn, helpers, imports, ""

    return None, [], [], last_err or "WorkerASTParseError"


def graft_methods_into_skeleton(
    base_skeleton: str,
    class_name: str,
    method_codes_by_name: dict[str, str],
    strip_docstrings: bool = False,
) -> tuple[str, dict[str, str]]:
    """Deterministically merge worker method ASTs (+ private helpers & imports) into `base_skeleton` at `$0`.

    Returns `(assembled_class_source, per_method_parse_errors)`.
    If a single worker emitted unparseable syntax, inserts a localized `SyntaxError`-raising stub for that
    method so sibling methods can still execute their visible `y_ci` smoke tests independently.
    """
    sk_tree = ast.parse(base_skeleton)
    if strip_docstrings:
        sk_tree = strip_all_docstrings_ast(sk_tree)  # type: ignore[assignment]

    existing_imports = {
        ast.unparse(n) for n in sk_tree.body if isinstance(n, (ast.Import, ast.ImportFrom))
    }
    added_imports: list[ast.stmt] = []

    cls_node = next(
        (n for n in sk_tree.body if isinstance(n, ast.ClassDef) and n.name == class_name),
        None,
    )
    if cls_node is None:
        raise ValueError(f"Class `{class_name}` not found in skeleton")

    skeleton_fn_names = {
        n.name for n in cls_node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    parsed_targets: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    helper_map: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    parse_errors: dict[str, str] = {}

    for m_name, raw_src in method_codes_by_name.items():
        tgt_fn, helpers, imps, perr = parse_worker_emission_ast(raw_src, m_name)
        for imp in imps:
            imp_s = ast.unparse(imp)
            if imp_s not in existing_imports:
                existing_imports.add(imp_s)
                added_imports.append(imp)
        if tgt_fn is not None:
            if strip_docstrings:
                tgt_fn = strip_all_docstrings_ast(tgt_fn)  # type: ignore[assignment]
            parsed_targets[m_name] = tgt_fn
            for hfn in helpers:
                if hfn.name not in skeleton_fn_names and hfn.name not in helper_map:
                    if strip_docstrings:
                        hfn = strip_all_docstrings_ast(hfn)  # type: ignore[assignment]
                    helper_map[hfn.name] = hfn
        else:
            parse_errors[m_name] = perr

    new_cls_body: list[ast.stmt] = []
    for stmt in cls_node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name in method_codes_by_name:
            m_name = stmt.name
            if m_name in parsed_targets:
                repl = copy.deepcopy(parsed_targets[m_name])
                # Preserve `@staticmethod` / `@classmethod` from skeleton if worker omitted decorator
                if stmt.decorator_list and not repl.decorator_list:
                    first_arg = repl.args.args[0].arg if repl.args.args else ""
                    if first_arg not in ("self", "cls"):
                        repl.decorator_list = copy.deepcopy(stmt.decorator_list)
                new_cls_body.append(repl)
            else:
                # Localized failure stub preserving original signature so sibling smoke tests remain runnable
                stub = copy.deepcopy(stmt)
                err_msg = parse_errors.get(m_name, "WorkerASTParseError")
                stub.body = [
                    ast.Raise(
                        exc=ast.Call(
                            func=ast.Name(id="RuntimeError", ctx=ast.Load()),
                            args=[ast.Constant(value=f"WorkerSyntaxError[{m_name}]: {err_msg}")],
                            keywords=[],
                        ),
                        cause=None,
                    )
                ]
                new_cls_body.append(stub)
        else:
            new_cls_body.append(stmt)

    for h_name in sorted(helper_map):
        new_cls_body.append(helper_map[h_name])

    cls_node.body = new_cls_body
    if added_imports:
        sk_tree.body = added_imports + sk_tree.body

    if strip_docstrings:
        sk_tree = strip_all_docstrings_ast(sk_tree)  # type: ignore[assignment]

    assembled = ast.unparse(ast.fix_missing_locations(sk_tree))
    return assembled, parse_errors


def compute_ci_energy(ci_res: dict[str, Any], num_methods: int) -> float:
    """Deterministic `R = 0` scalar energy `E(C) >= 0` (`0.0` iff 100% of visible `y_ci` passes)."""
    if not ci_res.get("syntax_ok", False):
        return float(num_methods + 2)
    if not ci_res.get("import_ok", False):
        return float(num_methods + 1)
    total_t = int(ci_res.get("total_tests", 0))
    if total_t <= 0:
        return float(num_methods + 1)
    failed_t = int(ci_res.get("failed_tests", total_t))
    return float(failed_t)


class SQLiteSwarmLedger:
    """Transactional `sqlite3` WAL Source-of-Truth Coordinator Ledger (`Arm 3` & `Arm 4`)."""

    def __init__(self, db_path: str | Path, zero_prose: bool = False) -> None:
        self.db_path = str(db_path)
        self.zero_prose = bool(zero_prose)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL;")
        self.conn.execute("PRAGMA synchronous=NORMAL;")
        self.metropolis_rejections = 0
        self._init_tables()

    def _init_tables(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS state_schema (
                    class_id TEXT NOT NULL,
                    attr_name TEXT NOT NULL,
                    inferred_type TEXT NOT NULL,
                    init_expr TEXT NOT NULL,
                    PRIMARY KEY (class_id, attr_name)
                );

                CREATE TABLE IF NOT EXISTS method_tasks (
                    class_id TEXT NOT NULL,
                    method_idx INTEGER NOT NULL,
                    method_name TEXT NOT NULL,
                    typed_signature TEXT NOT NULL,
                    sibling_signatures_json TEXT NOT NULL,
                    verbatim_docstring TEXT,
                    smoke_test_ast_src TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_method_code TEXT NOT NULL,
                    last_error_trace TEXT NOT NULL,
                    PRIMARY KEY (class_id, method_name)
                );

                CREATE TABLE IF NOT EXISTS class_commits (
                    class_id TEXT PRIMARY KEY,
                    round_idx INTEGER NOT NULL,
                    assembled_code TEXT NOT NULL,
                    ci_energy REAL NOT NULL
                );
                """
            )

    def register_class_task(self, public_task: dict[str, Any], effective_skeleton: str) -> None:
        """Populate `state_schema`, `method_tasks`, and initial `class_commits` (`ci_energy = 1e9`)."""
        class_id = str(public_task["task_id"])
        class_name = str(public_task["class_name"])

        clean_skel = (
            ast.unparse(strip_all_docstrings_ast(ast.parse(effective_skeleton)))
            if self.zero_prose
            else effective_skeleton
        )
        schema_rows = extract_init_state_schema_ast(clean_skel, class_name)

        all_sigs = [str(m["typed_signature"]) for m in public_task["methods"]]

        # Extract `__init__` AST without docstrings so workers see exact constructor signature & field assignments
        sk_tree = strip_all_docstrings_ast(ast.parse(clean_skel))
        sk_cls = next(
            (n for n in sk_tree.body if isinstance(n, ast.ClassDef) and n.name == class_name),
            None,
        )
        init_ast_src = "NONE"
        if sk_cls is not None:
            init_fn = next(
                (
                    n
                    for n in sk_cls.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "__init__"
                ),
                None,
            )
            if init_fn is not None:
                init_ast_src = ast.unparse(init_fn)

        with self.conn:
            for srow in schema_rows:
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO state_schema (class_id, attr_name, inferred_type, init_expr)
                    VALUES (?, ?, ?, ?)
                    """,
                    (class_id, srow["attr_name"], srow["inferred_type"], srow["init_expr"]),
                )
            if not schema_rows:
                # Record constructor AST row if stateless so `state_schema` query is always explicit
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO state_schema (class_id, attr_name, inferred_type, init_expr)
                    VALUES (?, ?, ?, ?)
                    """,
                    (class_id, "__init__", "constructor_ast", init_ast_src),
                )

            for m in public_task["methods"]:
                m_name = str(m["method_name"])
                sibs = [sig for sig in all_sigs if not sig.endswith(f"def {m_name}") and f"def {m_name}(" not in sig]
                # Pure-AST smoke test (0 docstrings, 0 `#` comments)
                pure_smoke = ast.unparse(strip_all_docstrings_ast(ast.parse(str(m["smoke_test_ast_src"]))))
                v_doc: str | None = None if self.zero_prose else str(m.get("verbatim_docstring") or "")
                self.conn.execute(
                    """
                    INSERT OR REPLACE INTO method_tasks (
                        class_id, method_idx, method_name, typed_signature, sibling_signatures_json,
                        verbatim_docstring, smoke_test_ast_src, status, current_method_code, last_error_trace
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 'PENDING', '', '')
                    """,
                    (
                        class_id,
                        int(m["method_idx"]),
                        m_name,
                        str(m["typed_signature"]),
                        json.dumps(sibs),
                        v_doc,
                        pure_smoke,
                    ),
                )

            self.conn.execute(
                """
                INSERT OR REPLACE INTO class_commits (class_id, round_idx, assembled_code, ci_energy)
                VALUES (?, -1, ?, 1000000000.0)
                """,
                (class_id, clean_skel),
            )

    def render_worker_sql_view(
        self,
        class_id: str,
        class_name: str,
        import_statements: list[str],
        method_name: str,
    ) -> tuple[str, dict[str, Any]]:
        """Execute deterministic `SELECT` queries against `sqlite3` to render compact worker task prompt."""
        schema_cur = self.conn.execute(
            "SELECT attr_name, inferred_type, init_expr FROM state_schema WHERE class_id = ? ORDER BY attr_name",
            (class_id,),
        )
        schema_rows = [dict(r) for r in schema_cur.fetchall()]

        task_cur = self.conn.execute(
            """
            SELECT method_idx, method_name, typed_signature, sibling_signatures_json,
                   verbatim_docstring, smoke_test_ast_src, status, current_method_code, last_error_trace
              FROM method_tasks
             WHERE class_id = ? AND method_name = ?
            """,
            (class_id, method_name),
        )
        trow = task_cur.fetchone()
        if trow is None:
            raise KeyError(f"Missing method_tasks row for ({class_id}, {method_name})")
        td = dict(trow)

        lines: list[str] = [
            f"SQL_TASK_RECORD class={class_name} target_method={td['method_name']} status={td['status']}",
            f"IMPORTS={json.dumps(import_statements)}",
            "STATE_SCHEMA_ROWS:",
        ]
        for sr in schema_rows:
            lines.append(f"  {sr['attr_name']} : {sr['inferred_type']} = {sr['init_expr']}")
        lines.append(f"TARGET_SIGNATURE: {td['typed_signature']}")
        lines.append(f"SIBLING_SIGNATURES: {td['sibling_signatures_json']}")

        # In Arm 4 (`zero_prose=True`), `verbatim_docstring` is SQL NULL -> 0 prose emitted!
        if td["verbatim_docstring"] is not None and str(td["verbatim_docstring"]).strip():
            lines.append("VERBATIM_DOCSTRING:")
            lines.append(str(td["verbatim_docstring"]).strip())

        lines.append("SMOKE_CONTRACT_AST:")
        lines.append(str(td["smoke_test_ast_src"]).strip())

        if str(td["current_method_code"]).strip() and str(td["last_error_trace"]).strip():
            lines.append("PREV_METHOD_AST:")
            lines.append(str(td["current_method_code"]).strip())
            lines.append(f"CI_ERROR_TRACE: {td['last_error_trace']}")

        prompt_body = "\n".join(lines)
        sql_snapshot = {
            "state_schema": schema_rows,
            "method_task": {
                "method_name": td["method_name"],
                "typed_signature": td["typed_signature"],
                "has_verbatim_docstring": td["verbatim_docstring"] is not None,
                "status": td["status"],
                "last_error_trace": td["last_error_trace"],
            },
        }
        return prompt_body, sql_snapshot

    def update_method_outcomes_from_ci(
        self,
        class_id: str,
        method_to_test_class: dict[str, str],
        candidate_codes: dict[str, str],
        parse_errors: dict[str, str],
        ci_res: dict[str, Any],
        accepted_commit: bool,
    ) -> None:
        """Update `method_tasks.status` (`PASS` / `FAIL`) and `last_error_trace` from `y_ci` execution."""
        per_cls_ok = ci_res.get("per_class_passed", {})
        err_by_tc: dict[str, str] = {}
        for tr in ci_res.get("per_test_results", []):
            if not tr.get("passed", False) and tr.get("test_class") not in err_by_tc:
                err_by_tc[str(tr["test_class"])] = str(tr.get("error", "AssertionError"))

        global_err = str(ci_res.get("syntax_or_import_error", "")).strip()

        with self.conn:
            for m_name, tc_name in method_to_test_class.items():
                if m_name in parse_errors:
                    status = "FAIL"
                    err_trace = parse_errors[m_name]
                elif not ci_res.get("syntax_ok", False) or not ci_res.get("import_ok", False):
                    status = "FAIL"
                    err_trace = global_err or "ModuleImportFailure"
                elif bool(per_cls_ok.get(tc_name, False)):
                    status = "PASS"
                    err_trace = ""
                else:
                    status = "FAIL"
                    err_trace = err_by_tc.get(tc_name, global_err or "SmokeTestFailed")

                code_to_store = candidate_codes.get(m_name, "")
                if self.zero_prose and code_to_store.strip():
                    try:
                        fn_node, _, _, _ = parse_worker_emission_ast(code_to_store, m_name)
                        if fn_node is not None:
                            code_to_store = ast.unparse(strip_all_docstrings_ast(fn_node))
                    except Exception:
                        pass

                if accepted_commit:
                    self.conn.execute(
                        """
                        UPDATE method_tasks
                           SET status = ?, current_method_code = ?, last_error_trace = ?
                         WHERE class_id = ? AND method_name = ?
                        """,
                        (status, code_to_store, err_trace, class_id, m_name),
                    )
                else:
                    # Commit was rejected by Metropolis trigger -> keep incumbent `current_method_code`,
                    # but record diagnostic `last_error_trace` if this candidate regressed/failed!
                    if status == "FAIL":
                        self.conn.execute(
                            """
                            UPDATE method_tasks
                               SET status = 'FAIL', last_error_trace = ?
                             WHERE class_id = ? AND method_name = ? AND status != 'PASS'
                            """,
                            (f"RejectedRegressingPatch: {err_trace}", class_id, m_name),
                        )

    def try_metropolis_commit(
        self,
        class_id: str,
        round_idx: int,
        assembled_code: str,
        new_energy: float,
    ) -> bool:
        """Atomic SQLite Metropolis commit: accepts iff `new_energy < ci_energy` (`R = 0`)."""
        with self.conn:
            cur = self.conn.execute(
                """
                UPDATE class_commits
                   SET round_idx = ?, assembled_code = ?, ci_energy = ?
                 WHERE class_id = ? AND ? < ci_energy
                """,
                (int(round_idx), assembled_code, float(new_energy), class_id, float(new_energy)),
            )
            accepted = cur.rowcount == 1
        if not accepted:
            self.metropolis_rejections += 1
        return accepted

    def get_committed_state(self, class_id: str) -> dict[str, Any]:
        cur = self.conn.execute(
            "SELECT round_idx, assembled_code, ci_energy FROM class_commits WHERE class_id = ?",
            (class_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise KeyError(f"No class_commits row for {class_id}")
        return dict(row)

    def query_failing_methods(self, class_id: str) -> list[str]:
        """Innovation-gated (`nu_t != 0`) wakeup query: wake ONLY failing/pending worker methods."""
        cur = self.conn.execute(
            """
            SELECT method_name
              FROM method_tasks
             WHERE class_id = ? AND status != 'PASS'
             ORDER BY method_idx ASC
            """,
            (class_id,),
        )
        return [str(r["method_name"]) for r in cur.fetchall()]

    def query_committed_method_codes(self, class_id: str) -> dict[str, str]:
        cur = self.conn.execute(
            "SELECT method_name, current_method_code FROM method_tasks WHERE class_id = ? ORDER BY method_idx ASC",
            (class_id,),
        )
        return {str(r["method_name"]): str(r["current_method_code"]) for r in cur.fetchall()}

    def close(self) -> None:
        try:
            self.conn.close()
        except Exception:
            pass
