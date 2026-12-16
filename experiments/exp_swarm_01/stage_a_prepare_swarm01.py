#!/usr/bin/env python3
"""Stage A Step 1 — Deterministic `ClassEval` Split & Zero-Overlap `y_ci` / `y_eval_hidden` Partition.

Selects `N = 40` (`20` Stratum M `3-4` methods + `20` Stratum L `5-8` methods) canonically verified,
pure-stdlib+`numpy` stateful Python classes from `FudanSELab/ClassEval` (`SEED = 20261216`).

Strict Partition Rules:
- `y_ci` (Visible Runtime Smoke Contract): `$0` `ast.parse` + class import/instantiation + strictly
  the single FIRST unit-test method (`def test_*`) from each target method's `unittest.TestCase` class
  (stripped of docstrings/comments via `ast.unparse` so zero prose leaks into `Arm 4` smoke tests).
- `y_eval_hidden` (100% Held-Out Stage C Oracle): ALL remaining per-method `def test_*` unit tests
  (`>= 2` held-out unit tests per method) PLUS `100%` of the class-level integration `Main` test class.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
from pathlib import Path
import random
import sys
import textwrap
from typing import Any

import torch

EXP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_DIR))

from swarm01_sandbox import SwarmSandboxClient, strip_all_docstrings_ast

SEED = 20261216
CACHE_JSON = Path("/home/antigravity/.cache/exp_swarm_01/ClassEval_data.json")
DATASET_PT = EXP_DIR / "exp_swarm_01_dataset.pt"
MANIFEST_JSON = EXP_DIR / "manifest.json"

DISALLOWED_EXTERNAL_PKGS = (
    "PIL",
    "bs4",
    "docx",
    "openpyxl",
    "pandas",
    "gensim",
    "nltk",
    "PyPDF2",
    "reportlab",
    "rsa",
)


def _task_num(task_id: str) -> int:
    return int(task_id.split("_")[-1])


def _parse_method_fns(src: str) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
    s = src.strip()
    for cand in (
        textwrap.dedent(s),
        "class _W:\n    " + s,
        "class _W:\n" + "\n".join("    " + ln for ln in textwrap.dedent(s).splitlines()),
    ):
        try:
            tree = ast.parse(cand)
            fns: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
            for n in tree.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    fns.append(n)
                elif isinstance(n, ast.ClassDef):
                    fns.extend(
                        [c for c in n.body if isinstance(c, (ast.FunctionDef, ast.AsyncFunctionDef))]
                    )
            if fns:
                return fns
        except SyntaxError:
            continue
    raise SyntaxError(f"Unable to parse method snippet: {s[:160]}")


def _extract_method_header_and_docstring(
    cls_node: ast.ClassDef,
    method_name: str,
) -> tuple[str, str]:
    """Return `(typed_signature_line, verbatim_docstring)` from `cls_node`."""
    fn = next(
        (
            n
            for n in cls_node.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == method_name
        ),
        None,
    )
    if fn is None:
        raise KeyError(f"Method `{method_name}` missing from skeleton class `{cls_node.name}`")
    doc = ast.get_docstring(fn, clean=True) or ""
    fn_stub = copy.deepcopy(fn)
    fn_stub.body = [ast.Pass()]
    unparsed = ast.unparse(ast.fix_missing_locations(fn_stub)).splitlines()
    # Keep decorator lines (e.g. `@staticmethod`) + `def ...:` line, excluding trailing `pass`
    header_lines = [ln.strip() for ln in unparsed if ln.strip() != "pass"]
    typed_sig = " ".join(header_lines)
    return typed_sig, doc


def partition_test_suite_ast(
    test_src: str,
    methods_info: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Partition `test_src` via Python `ast` into `0%`-overlapping `y_ci` and `y_eval_hidden`."""
    try:
        tree = ast.parse(test_src)
    except SyntaxError:
        return None

    m_tc_to_method = {m["test_class"]: m["method_name"] for m in methods_info}
    if len(m_tc_to_method) != len(methods_info):
        return None

    preamble_nodes: list[ast.stmt] = []
    class_nodes: list[ast.ClassDef] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            class_nodes.append(node)
        else:
            # Skip `if __name__ == '__main__': unittest.main()` blocks
            if isinstance(node, ast.If):
                src_seg = ast.unparse(node)
                if "__main__" in src_seg:
                    continue
            preamble_nodes.append(node)

    found_tcs = {c.name for c in class_nodes}
    if not all(tc in found_tcs for tc in m_tc_to_method):
        return None

    integration_tcs = [c.name for c in class_nodes if c.name not in m_tc_to_method]
    if len(integration_tcs) < 1:
        return None

    ci_classes: list[ast.ClassDef] = []
    hidden_classes: list[ast.ClassDef] = []
    per_method_smoke_src: dict[str, str] = {}
    method_to_tc: dict[str, str] = {}

    ci_pairs: list[tuple[str, str]] = []
    hidden_unit_pairs: list[tuple[str, str]] = []
    hidden_integ_pairs: list[tuple[str, str]] = []

    for cls_node in class_nodes:
        fixtures: list[ast.stmt] = []
        test_fns: list[ast.FunctionDef] = []
        for stmt in cls_node.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name.startswith("test"):
                test_fns.append(stmt)
            else:
                fixtures.append(stmt)

        if cls_node.name in m_tc_to_method:
            # Require >= 3 unit tests per method: 1 for y_ci, >= 2 for y_eval_hidden
            if len(test_fns) < 3:
                return None
            m_name = m_tc_to_method[cls_node.name]
            method_to_tc[m_name] = cls_node.name

            # 1st test -> y_ci (strip docstrings/comments via strip_all_docstrings_ast + ast.unparse)
            ci_cls = copy.deepcopy(cls_node)
            ci_cls.body = copy.deepcopy(fixtures) + [copy.deepcopy(test_fns[0])]
            ci_cls = strip_all_docstrings_ast(ci_cls)  # type: ignore[assignment]
            ci_classes.append(ci_cls)
            ci_pairs.append((cls_node.name, test_fns[0].name))

            # Store pure-AST smoke test source (fixtures + 1st test) for SQLite `smoke_test_ast_src`
            per_method_smoke_src[m_name] = ast.unparse(ast.fix_missing_locations(ci_cls))

            # Remaining >= 2 tests -> y_eval_hidden
            hid_cls = copy.deepcopy(cls_node)
            hid_cls.body = copy.deepcopy(fixtures) + copy.deepcopy(test_fns[1:])
            hidden_classes.append(hid_cls)
            for tfn in test_fns[1:]:
                hidden_unit_pairs.append((cls_node.name, tfn.name))
        else:
            # Class-level Integration `Main` test class -> 100% in y_eval_hidden, 0% in y_ci!
            if len(test_fns) < 1:
                return None
            hid_integ_cls = copy.deepcopy(cls_node)
            hidden_classes.append(hid_integ_cls)
            for tfn in test_fns:
                hidden_integ_pairs.append((cls_node.name, tfn.name))

    # Assert strict 0% overlap
    overlap = set(ci_pairs) & (set(hidden_unit_pairs) | set(hidden_integ_pairs))
    if overlap:
        raise AssertionError(f"Non-zero test overlap detected: {overlap}")

    ci_mod = ast.Module(body=copy.deepcopy(preamble_nodes) + ci_classes, type_ignores=[])
    ci_mod = strip_all_docstrings_ast(ci_mod)  # type: ignore[assignment]
    hid_mod = ast.Module(body=copy.deepcopy(preamble_nodes) + hidden_classes, type_ignores=[])

    return {
        "y_ci_code": ast.unparse(ast.fix_missing_locations(ci_mod)),
        "y_eval_hidden_code": ast.unparse(ast.fix_missing_locations(hid_mod)),
        "per_method_smoke_src": per_method_smoke_src,
        "method_to_test_class": method_to_tc,
        "unit_test_classes": [m["test_class"] for m in methods_info],
        "integration_test_classes": integration_tcs,
        "ci_test_pairs": ci_pairs,
        "hidden_unit_test_pairs": hidden_unit_pairs,
        "hidden_integration_test_pairs": hidden_integ_pairs,
    }


def main() -> None:
    if not CACHE_JSON.exists():
        raise FileNotFoundError(f"Missing cached ClassEval_data.json at {CACHE_JSON}")

    raw_bytes = CACHE_JSON.read_bytes()
    dataset_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    raw_items = json.loads(raw_bytes.decode("utf-8"))
    raw_items.sort(key=lambda d: _task_num(d["task_id"]))

    sbx = SwarmSandboxClient()
    pool_m: list[dict[str, Any]] = []
    pool_l: list[dict[str, Any]] = []

    try:
        for item in raw_items:
            tid = item["task_id"]
            cls_name = item["class_name"]
            m_infos = item["methods_info"]
            k = len(m_infos)
            if not (3 <= k <= 8):
                continue

            # Prepend explicit import_statement lines if absent from skeleton
            imp_lines = [
                imp.strip()
                for imp in item.get("import_statement", [])
                if imp.strip() and imp.strip() not in item["skeleton"]
            ]
            base_skeleton = (
                ("\n".join(imp_lines) + "\n\n" + item["skeleton"]).strip()
                if imp_lines
                else item["skeleton"].strip()
            )
            if any(pkg in base_skeleton for pkg in DISALLOWED_EXTERNAL_PKGS):
                continue

            try:
                sk_tree = ast.parse(base_skeleton)
                ast.parse(item["solution_code"])
            except SyntaxError:
                continue

            sk_cls = next(
                (n for n in sk_tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name),
                None,
            )
            if sk_cls is None:
                continue

            part = partition_test_suite_ast(item["test"], m_infos)
            if part is None:
                continue

            # Verify canonical solution passes 100% of BOTH y_ci and y_eval_hidden AND canonical method grafting passes 100%
            res_ci = sbx.run_unittest(item["solution_code"], part["y_ci_code"], cls_name, timeout_sec=1.5)
            if not res_ci["ok"]:
                continue
            res_hid = sbx.run_unittest(
                item["solution_code"], part["y_eval_hidden_code"], cls_name, timeout_sec=1.5
            )
            if not res_hid["ok"]:
                continue

            # Verify grafting methods_info[j]["solution_code"] into base_skeleton passes 100% of full suite
            sk_copy = copy.deepcopy(sk_tree)
            sk_cls_copy = next(
                n for n in sk_copy.body if isinstance(n, ast.ClassDef) and n.name == cls_name
            )
            sol_map: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
            extra_helpers: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
            known_fn_names = {
                n.name for n in sk_cls_copy.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
            parse_ok = True
            for m in m_infos:
                try:
                    fns = _parse_method_fns(m["solution_code"])
                except SyntaxError:
                    parse_ok = False
                    break
                target_fn = next((fn for fn in fns if fn.name == m["method_name"]), fns[0])
                sol_map[m["method_name"]] = target_fn
                for fn in fns:
                    if fn is not target_fn and fn.name not in known_fn_names:
                        extra_helpers.append(fn)
                        known_fn_names.add(fn.name)
            if not parse_ok:
                continue

            new_body: list[ast.stmt] = []
            for stmt in sk_cls_copy.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name in sol_map:
                    repl = sol_map[stmt.name]
                    if stmt.decorator_list and not repl.decorator_list:
                        first_arg = repl.args.args[0].arg if repl.args.args else ""
                        if first_arg not in ("self", "cls"):
                            repl.decorator_list = list(stmt.decorator_list)
                    new_body.append(repl)
                else:
                    new_body.append(stmt)
            new_body.extend(extra_helpers)
            sk_cls_copy.body = new_body
            grafted_src = ast.unparse(ast.fix_missing_locations(sk_copy))

            if not sbx.run_unittest(grafted_src, part["y_ci_code"], cls_name, timeout_sec=1.5)["ok"]:
                continue
            if not sbx.run_unittest(grafted_src, part["y_eval_hidden_code"], cls_name, timeout_sec=1.5)["ok"]:
                continue

            # Extract method headers & verbatim docstrings from base_skeleton
            method_entries: list[dict[str, Any]] = []
            for idx, m in enumerate(m_infos):
                m_name = m["method_name"]
                typed_sig, verbatim_doc = _extract_method_header_and_docstring(sk_cls, m_name)
                method_entries.append(
                    {
                        "method_idx": idx,
                        "method_name": m_name,
                        "test_class": m["test_class"],
                        "typed_signature": typed_sig,
                        "verbatim_docstring": verbatim_doc,
                        "smoke_test_ast_src": part["per_method_smoke_src"][m_name],
                        "dependencies": m.get("dependencies", {}),
                    }
                )

            stratum = "M" if (3 <= k <= 4) else "L"
            cand_record = {
                "task_id": tid,
                "class_name": cls_name,
                "stratum": stratum,
                "num_methods": k,
                "import_statements": item.get("import_statement", []),
                "base_skeleton": base_skeleton,
                "zero_prose_skeleton": ast.unparse(strip_all_docstrings_ast(ast.parse(base_skeleton))),
                "class_docstring": ast.get_docstring(sk_cls, clean=True) or "",
                "methods": method_entries,
                "y_ci_code": part["y_ci_code"],
                "method_to_test_class": part["method_to_test_class"],
                "unit_test_classes": part["unit_test_classes"],
                "integration_test_classes": part["integration_test_classes"],
                "ci_test_pairs": part["ci_test_pairs"],
                # Strictly separated oracle payload (stripped before saving `public_tasks`)
                "_oracle": {
                    "task_id": tid,
                    "class_name": cls_name,
                    "canonical_solution_code": grafted_src,
                    "y_eval_hidden_code": part["y_eval_hidden_code"],
                    "unit_test_classes": part["unit_test_classes"],
                    "integration_test_classes": part["integration_test_classes"],
                    "hidden_unit_test_pairs": part["hidden_unit_test_pairs"],
                    "hidden_integration_test_pairs": part["hidden_integration_test_pairs"],
                },
            }
            if stratum == "M":
                pool_m.append(cand_record)
            else:
                pool_l.append(cand_record)
    finally:
        sbx.close()

    if len(pool_m) < 20 or len(pool_l) < 20:
        raise RuntimeError(f"Insufficient candidate pool: M={len(pool_m)}, L={len(pool_l)}")

    rng = random.Random(SEED)
    selected_m = sorted(rng.sample(pool_m, 20), key=lambda r: _task_num(r["task_id"]))
    selected_l = sorted(rng.sample(pool_l, 20), key=lambda r: _task_num(r["task_id"]))

    # Interleave Stratum M and Stratum L 1:1 (M_0, L_0, M_1, L_1, ...) so checkpoints stay balanced at every index
    interleaved: list[dict[str, Any]] = []
    for rm, rl in zip(selected_m, selected_l):
        interleaved.append(rm)
        interleaved.append(rl)

    public_tasks: list[dict[str, Any]] = []
    heldout_oracle: dict[str, dict[str, Any]] = {}
    for idx, rec in enumerate(interleaved):
        rec_copy = copy.deepcopy(rec)
        oracle = rec_copy.pop("_oracle")
        rec_copy["eval_order_idx"] = idx
        public_tasks.append(rec_copy)
        heldout_oracle[rec_copy["task_id"]] = oracle

    bundle = {
        "seed": SEED,
        "dataset_sha256": dataset_sha256,
        "n_classes": len(public_tasks),
        "public_tasks": public_tasks,
        "heldout_oracle": heldout_oracle,
    }
    torch.save(bundle, DATASET_PT)
    bundle_sha256 = hashlib.sha256(DATASET_PT.read_bytes()).hexdigest()

    total_methods = sum(t["num_methods"] for t in public_tasks)
    total_ci_tests = sum(len(t["ci_test_pairs"]) for t in public_tasks)
    total_hid_unit = sum(len(heldout_oracle[t["task_id"]]["hidden_unit_test_pairs"]) for t in public_tasks)
    total_hid_integ = sum(
        len(heldout_oracle[t["task_id"]]["hidden_integration_test_pairs"]) for t in public_tasks
    )

    manifest = {
        "experiment": "Exp SWARM-01",
        "title": (
            "Anthropic Team Scaling Factor, Multi-Hop Prose Bureaucracy & Coordinator Paraphrase Tax "
            "vs. Transactional sqlite3 Oracle Ledgers With and Without Human Prose on Coupled Multi-Method Classes"
        ),
        "seed": SEED,
        "coder_model": "Qwen/Qwen2.5-Coder-7B-Instruct",
        "dataset": {
            "source": "FudanSELab/ClassEval (ClassEval_data.json)",
            "cache_path": str(CACHE_JSON),
            "sha256": dataset_sha256,
            "qualifying_pool_counts": {"Stratum_M_3_4": len(pool_m), "Stratum_L_5_8": len(pool_l)},
            "selected_counts": {
                "N_total": len(public_tasks),
                "N_Stratum_M": len(selected_m),
                "N_Stratum_L": len(selected_l),
                "total_target_methods": total_methods,
                "mean_methods_per_class": round(total_methods / len(public_tasks), 3),
                "mean_methods_stratum_M": round(
                    sum(t["num_methods"] for t in selected_m) / len(selected_m), 3
                ),
                "mean_methods_stratum_L": round(
                    sum(t["num_methods"] for t in selected_l) / len(selected_l), 3
                ),
            },
            "test_partition_summary": {
                "overlap_ci_vs_hidden": 0,
                "total_y_ci_smoke_tests": total_ci_tests,
                "total_y_eval_hidden_unit_tests": total_hid_unit,
                "total_y_eval_hidden_integration_tests": total_hid_integ,
                "total_y_eval_hidden_tests": total_hid_unit + total_hid_integ,
                "integration_tests_in_y_ci": 0,
            },
            "bundle_file": DATASET_PT.name,
            "bundle_sha256": bundle_sha256,
            "bundle_size_bytes": DATASET_PT.stat().st_size,
        },
        "selected_classes": [
            {
                "eval_order_idx": t["eval_order_idx"],
                "task_id": t["task_id"],
                "class_name": t["class_name"],
                "stratum": t["stratum"],
                "num_methods": t["num_methods"],
                "method_names": [m["method_name"] for m in t["methods"]],
                "n_ci_tests": len(t["ci_test_pairs"]),
                "n_hidden_unit_tests": len(heldout_oracle[t["task_id"]]["hidden_unit_test_pairs"]),
                "n_hidden_integration_tests": len(
                    heldout_oracle[t["task_id"]]["hidden_integration_test_pairs"]
                ),
            }
            for t in public_tasks
        ],
        "stage_a_gates": {"all_passed": False},
    }
    MANIFEST_JSON.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"[STAGE A PREP] Froze N={len(public_tasks)} ClassEval classes "
        f"(M={len(selected_m)}, L={len(selected_l)}, total_methods={total_methods}, "
        f"y_ci={total_ci_tests}, y_hidden_unit={total_hid_unit}, y_hidden_integ={total_hid_integ}, "
        f"bundle={DATASET_PT.stat().st_size / 1024:.1f} KiB)"
    )


if __name__ == "__main__":
    main()
