#!/usr/bin/env python3
"""Blinded Probe-Input Synthesizer & Posterior Functional Entropy Suite for Exp BITPACK-01.

STRICT ZERO-LEAKAGE INVARIANT (Enforced by Gate A1):
This module operates exclusively on `(signature_and_imports, entry_point)` and generated
candidate code strings. It has zero access to ground-truth reference solutions or hidden suites.
"""

from __future__ import annotations

import ast
import builtins
from collections import Counter
import hashlib
import math
from typing import Any
import zlib

from bitpack01_sandbox import run_probe_suite

_BUILTIN_NAMES = set(dir(builtins)) | {
    "List",
    "Tuple",
    "Dict",
    "Set",
    "Optional",
    "Any",
    "Union",
    "Sequence",
    "Iterable",
    "Callable",
    "math",
    "re",
    "collections",
    "itertools",
    "functools",
    "heapq",
    "bisect",
    "string",
}

_BANK_INT = [0, 1, 2, 3, -1, 4, 5, -3, 7, 10, 12, -10, 15, 16, 25, 100]
_BANK_POS_INT = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15, 16, 20, 30]
_BANK_FLOAT = [
    0.0,
    1.0,
    -1.0,
    0.5,
    2.5,
    -2.5,
    0.05,
    0.3,
    1.5,
    3.14159,
    10.0,
    -0.001,
    100.25,
    2.0,
    4.75,
    0.999,
]
_BANK_BOOL = [
    False,
    True,
    False,
    True,
    True,
    False,
    True,
    False,
    False,
    True,
    True,
    False,
    False,
    True,
    False,
    True,
]
_BANK_STR = [
    "",
    "a",
    "abc",
    "aBcDe",
    "abba",
    "hello world",
    "Hello, World!",
    "12345",
    "() (()) (()())",
    "[[]]",
    "[]][[[",
    "o o| .|",
    "1/5",
    "2.5",
    "   spaces   ",
    "programming",
]
_BANK_LIST_INT = [
    [],
    [0],
    [1],
    [-1],
    [1, 2, 3, 4],
    [4, 3, 2, 1],
    [1, 1, 2, 2],
    [-3, -1, 0, 2, 5],
    [5, 1, 4, 3, 2],
    [2, 4, 6, 8],
    [1, 3, 5, 7],
    [10, -10, 0],
    [1, 2, 2, 3, 3, 3],
    [100, 1, 50, 2],
    [0, 0, 0],
    [7, 3, 7, 1, 9],
]
_BANK_LIST_FLOAT = [
    [],
    [0.0],
    [1.5],
    [-1.5, 1.5],
    [1.0, 2.0, 3.0, 4.0],
    [1.0, 2.0, 3.9, 4.0, 5.0, 2.2],
    [0.5, 0.5, 0.5],
    [-2.5, 0.0, 2.5, 5.0],
    [10.1, 10.2, 20.5],
    [3.3, 1.1, 2.2],
    [0.01, 0.02, 0.05, 1.0],
    [100.0, -50.5, 25.25],
    [1.0, 1.0],
    [-3.2, -1.1, -0.4],
    [2.0, 4.0, 8.0],
    [0.125, 0.375, 0.625, 0.875],
]
_BANK_LIST_STR = [
    [],
    [""],
    ["a"],
    ["abc", "def"],
    ["apple", "banana", "apricot"],
    ["a", "aa", "aaa"],
    ["cat", "dog", "cat"],
    ["123", "4567", "8"],
    ["Abc", "abc", "ABC"],
    ["name", "enam", "game"],
    ["()", "(())"],
    ["x", "y", "z", "w"],
    ["hello", "world"],
    ["1", "22", "333"],
    ["foo_bar", "baz"],
    ["aaaa", "bb", "cc"],
]
_BANK_GRID = [
    [[0]],
    [[1]],
    [[1, 2], [3, 4]],
    [[0, 1, 0], [1, 1, 0], [0, 0, 1]],
    [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    [[9, 8], [7, 6]],
    [[0, 0], [0, 0]],
    [[1, 0, 1], [0, 1, 0]],
    [[2, 1], [1, 2]],
    [[5, 3, 1], [2, 4, 6]],
    [[1, 1], [1, 1]],
    [[3, 1, 4], [1, 5, 9], [2, 6, 5]],
    [[0, 1], [1, 0]],
    [[4, 2, 3], [1, 6, 5], [7, 8, 9]],
    [[1]],
    [[2, 2, 2], [2, 0, 2], [2, 2, 2]],
]
_BANK_DICT = [
    {},
    {"a": 1},
    {"a": 1, "b": 2},
    {"A": 1, "b": 2},
    {"x": 0, "y": -1, "z": 5},
    {"one": "1", "two": "2"},
    {"a": "apple", "b": "banana"},
    {"KEY": 10, "OTHER": 20},
    {1: "a", 2: "b"},
    {"k1": 3, "k2": 3, "k3": 1},
    {"alpha": 100},
    {"a": 0, "b": 0},
    {"first": -5, "second": 5},
    {"m": 7, "n": 2, "p": 9},
    {"single": "val"},
    {"u": 1, "v": 2, "w": 3, "x": 4},
]
_BANK_TUPLE_INT = [
    (0, 0),
    (1, 2),
    (-1, 1),
    (3, 3),
    (5, 2),
    (10, 20),
    (0, 5),
    (-4, -2),
    (1, 100),
    (7, 3),
    (2, 8),
    (12, 4),
    (6, 9),
    (8, 1),
    (4, 7),
    (15, 5),
]


def _annotation_to_domain(ann: ast.AST | None) -> str | None:
    if ann is None:
        return None
    txt = ast.unparse(ann).replace(" ", "")
    low = txt.lower()
    if low.startswith("optional[") and low.endswith("]"):
        inner = txt[9:-1]
        low = inner.lower()
    if low in ("int",):
        return "int"
    if low in ("float", "int|float", "float|int", "union[int,float]", "union[float,int]"):
        return "float"
    if low in ("bool",):
        return "bool"
    if low in ("str",):
        return "str"
    if low.startswith(("list[list[", "sequence[sequence[")):
        return "grid"
    if low.startswith(("list[float", "sequence[float")):
        return "list_float"
    if low.startswith(("list[str", "sequence[str")):
        return "list_str"
    if low.startswith(("list[int", "sequence[int")):
        return "list_int"
    if low.startswith(("list[", "sequence[", "iterable[")):
        return "list_poly"
    if low.startswith(("dict[", "mapping[")):
        return "dict"
    if low.startswith("tuple["):
        return "tuple_int"
    return None


def _heuristic_untyped_domain(param_name: str, entry_point: str, param_idx: int, total_params: int) -> str:
    p = param_name.lower()
    fn = entry_point.lower()

    if p in ("grid", "mat", "matrix", "board") or any(k in fn for k in ("minpath", "max_fill", "get_row")) and p in ("grid", "lst", "arr"):
        return "grid"
    if p in ("d", "dct", "dict", "dictionary", "mapping") or "dict" in fn:
        return "dict"
    if p in ("words", "strings", "names", "phrases") or (
        p in ("lst", "lst1", "lst2", "arr", "l")
        and any(k in fn for k in ("word", "str", "name", "prefix", "suffix", "odd_count", "match", "sort_str"))
    ):
        return "list_str"
    if p in ("lst", "lst1", "lst2", "arr", "nums", "numbers", "l", "elements", "items", "seq", "array", "q"):
        if "float" in fn or "close" in fn or "deviation" in fn or "rescale" in fn:
            return "list_float"
        return "list_poly"
    if p in ("s", "s1", "s2", "string", "str1", "str2", "text", "word", "sentence", "phrase", "code", "parens", "paren_string", "music_string", "file_name", "class_name", "address", "brackets"):
        return "str"
    if any(
        k in fn
        for k in (
            "vowel",
            "str",
            "word",
            "char",
            "case",
            "palindrome",
            "bracket",
            "nested",
            "paren",
            "cyc",
            "encode",
            "decode",
            "encrypt",
            "anti_shuffle",
            "hex",
            "roman",
            "music",
        )
    ) and total_params <= 2 and p in ("a", "b", "x", "s", "txt"):
        return "str"
    if "simplify" in fn and p in ("x", "n"):
        return "fraction_str"
    if "compare_one" in fn:
        return "compare_poly"
    if p in ("threshold", "tol", "eps", "radius") or ("area" in fn or "float" in fn or "truncate" in fn):
        return "float"
    if p in ("flag", "reverse", "ascending"):
        return "bool"
    if p in ("n", "m", "k", "num", "shift", "count", "step", "limit", "base", "w", "p", "idx", "index"):
        return "int"
    return "scalar_poly"


def _domain_values(domain: str, offset: int = 0) -> list[Any]:
    if domain == "int":
        bank = _BANK_INT
    elif domain == "pos_int":
        bank = _BANK_POS_INT
    elif domain == "float":
        bank = _BANK_FLOAT
    elif domain == "bool":
        bank = _BANK_BOOL
    elif domain == "str":
        bank = _BANK_STR
    elif domain == "fraction_str":
        bank = [
            "1/5", "5/1", "1/6", "2/1", "7/10", "10/2", "2/3", "3/2",
            "4/2", "3/4", "8/4", "5/5", "9/3", "7/3", "1/1", "6/3",
        ]
    elif domain == "compare_poly":
        bank = [1, 2.5, "2,3", "5.1", 0, -1, "1", 1, 3.0, "3,0", -2.5, "-1,5", 10, "9.9", 4, 4.0]
    elif domain == "list_int":
        bank = _BANK_LIST_INT
    elif domain == "list_float":
        bank = _BANK_LIST_FLOAT
    elif domain == "list_str":
        bank = _BANK_LIST_STR
    elif domain == "list_poly":
        # 12 list[int] + 4 list[str] covers both integer and string list functions cleanly
        bank = _BANK_LIST_INT[:12] + _BANK_LIST_STR[3:7]
    elif domain == "grid":
        bank = _BANK_GRID
    elif domain == "dict":
        bank = _BANK_DICT
    elif domain == "tuple_int":
        bank = _BANK_TUPLE_INT
    else:
        # scalar_poly: 10 ints + 3 floats + 3 strings
        bank = [0, 1, 2, 3, -1, 4, 5, 10, -4, 12, 0.5, 2.5, -1.5, "", "abc", "123"]

    n = len(bank)
    # Deterministic coprime stride so multi-arg functions don't only test diagonal `(x, x)` pairs
    stride = 1 if offset == 0 else (3 if offset == 1 else (5 if offset == 2 else 7))
    return [bank[(offset * 2 + i * stride) % n] for i in range(16)]


def synthesize_probe_inputs(
    signature_and_imports: str,
    entry_point: str,
    n_probes: int = 16,
) -> list[str]:
    """Deterministically synthesize `16` probe argument tuple literals from `signature_and_imports`."""
    tree = ast.parse(signature_and_imports.rstrip() + "\n    pass\n")
    fn_node: ast.FunctionDef | None = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == entry_point:
            fn_node = node
            break
    if fn_node is None:
        raise ValueError(f"Entry point `{entry_point}` not found in signature_and_imports.")

    args = list(fn_node.args.args)
    defaults = list(fn_node.args.defaults)
    n_args = len(args)
    if n_args == 0:
        return ["()" for _ in range(n_probes)]

    default_start = n_args - len(defaults)
    per_arg_banks: list[list[Any]] = []
    for idx, arg in enumerate(args):
        dom = _annotation_to_domain(arg.annotation)
        if dom is None:
            dom = _heuristic_untyped_domain(arg.arg, entry_point, idx, n_args)
        vals = _domain_values(dom, offset=idx)
        if idx >= default_start:
            def_node = defaults[idx - default_start]
            try:
                def_val = ast.literal_eval(def_node)
                for j in range(0, len(vals), 2):
                    vals[j] = def_val
            except Exception:
                pass
        per_arg_banks.append(vals)

    probe_codes: list[str] = []
    for i in range(n_probes):
        tup = tuple(per_arg_banks[a_idx][i % len(per_arg_banks[a_idx])] for a_idx in range(n_args))
        probe_codes.append(repr(tup))
    return probe_codes


class _AlphaRenamer(ast.NodeTransformer):
    """Canonical alpha-renamer for local & parameter variable names to measure structural `H_ast`."""

    def __init__(self, entry_point: str, preserved_globals: set[str]) -> None:
        super().__init__()
        self.entry_point = entry_point
        self.preserved = preserved_globals | _BUILTIN_NAMES | {entry_point}
        self.mapping: dict[str, str] = {}

    def _canon(self, name: str) -> str:
        if name in self.preserved:
            return name
        if name not in self.mapping:
            self.mapping[name] = f"_v{len(self.mapping)}"
        return self.mapping[name]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        # Strip docstring
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:] or [ast.Pass()]
        if node.name != self.entry_point:
            node.name = self._canon(node.name)
        node.returns = None
        for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
            a.arg = self._canon(a.arg)
            a.annotation = None
        if node.args.vararg:
            node.args.vararg.arg = self._canon(node.args.vararg.arg)
            node.args.vararg.annotation = None
        if node.args.kwarg:
            node.args.kwarg.arg = self._canon(node.args.kwarg.arg)
            node.args.kwarg.annotation = None
        return self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        # Normalize `x: int = 0` -> `x = 0`
        if node.value is not None:
            new_node = ast.Assign(targets=[node.target], value=node.value)
            return self.visit(new_node)
        return self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._canon(node.id)
        return node


def canonicalize_ast_hash(code: str, entry_point: str) -> str:
    """Compute variable-alpha-renamed structural AST SHA-256 hash."""
    raw = (code or "").strip()
    if not raw:
        return "EMPTY_AST"
    try:
        tree = ast.parse(raw)
    except SyntaxError:
        tag = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:12]
        return f"SYNTAX_ERR:{tag}"

    # Strip module docstring and collect imported symbol names so imports stay preserved
    if (
        tree.body
        and isinstance(tree.body[0], ast.Expr)
        and isinstance(tree.body[0].value, ast.Constant)
        and isinstance(tree.body[0].value.value, str)
    ):
        tree.body = tree.body[1:]

    imported: set[str] = set()
    kept_body: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                imported.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                imported.add(alias.asname or alias.name)
        else:
            kept_body.append(stmt)
    tree.body = kept_body

    renamer = _AlphaRenamer(entry_point=entry_point, preserved_globals=imported)
    canon_tree = renamer.visit(tree)
    dumped = ast.dump(canon_tree, include_attributes=False)
    return hashlib.sha256(dumped.encode("utf-8")).hexdigest()[:16]


def shannon_entropy_from_counts(counts: list[int], total: int) -> float:
    if total <= 0:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return 0.0 if abs(h) < 1e-12 else float(h)


def compute_functional_entropy(
    candidate_codes: list[str],
    signature_preamble: str,
    entry_point: str,
    probe_args_codes: list[str],
    timeout_sec: float = 2.0,
) -> dict[str, Any]:
    """Compute posterior functional entropy `H_func(x)` (bits), `func_consistency`, and `H_ast`."""
    m = len(candidate_codes)
    if m == 0:
        raise ValueError("candidate_codes must be non-empty.")

    behavior_sigs: list[tuple[tuple[str, str], ...]] = []
    ast_hashes: list[str] = []
    n_valid_modules = 0
    mean_ret_probes = 0.0

    for code in candidate_codes:
        ast_hashes.append(canonicalize_ast_hash(code, entry_point))
        res = run_probe_suite(
            candidate_code=code,
            signature_preamble=signature_preamble,
            entry_point=entry_point,
            probe_args_codes=probe_args_codes,
            timeout_sec=timeout_sec,
        )
        if res.get("module_ok"):
            n_valid_modules += 1
            mean_ret_probes += float(res.get("ret_count", 0))
        beh = tuple((str(pair[0]), str(pair[1])) for pair in res["behavior"])
        behavior_sigs.append(beh)

    func_counter = Counter(behavior_sigs)
    ast_counter = Counter(ast_hashes)

    sorted_clusters = func_counter.most_common()
    cluster_sizes = [cnt for _, cnt in sorted_clusters]
    h_func = shannon_entropy_from_counts(cluster_sizes, m)
    func_consistency = max(cluster_sizes) / float(m)
    h_ast = shannon_entropy_from_counts(list(ast_counter.values()), m)

    cluster_exemplars = []
    for sig, cnt in sorted_clusters[:4]:
        preview = [f"{k}:{v}" for k, v in sig[:4]]
        cluster_exemplars.append(
            {
                "count": cnt,
                "weight": round(cnt / float(m), 4),
                "probe_preview_0_3": preview,
            }
        )

    return {
        "m_samples": m,
        "H_func_bits": round(h_func, 6),
        "func_consistency": round(func_consistency, 6),
        "H_ast_bits": round(h_ast, 6),
        "n_func_clusters": len(cluster_sizes),
        "cluster_sizes": cluster_sizes,
        "n_ast_clusters": len(ast_counter),
        "n_valid_modules": n_valid_modules,
        "mean_ret_probes_per_valid": round(mean_ret_probes / max(1, n_valid_modules), 3),
        "cluster_exemplars": cluster_exemplars,
    }


def compute_prompt_information_metrics(
    prompt_text: str,
    l_tok: int,
    i_bits: float,
    h_func_bits: float,
    m_samples: int = 8,
) -> dict[str, float]:
    """Compute `L_tok`, `I_bits`, `h_tok`, `zlib_ratio`, and `rho_collapse`."""
    raw_bytes = prompt_text.encode("utf-8")
    n_bytes = max(1, len(raw_bytes))
    n_tok = max(1, int(l_tok))
    zlib_ratio = len(zlib.compress(raw_bytes)) / float(n_bytes)
    h_tok = float(i_bits) / float(n_tok)
    max_entropy = math.log2(max(2, m_samples))
    rho_collapse = (max_entropy - float(h_func_bits)) / float(n_tok)
    return {
        "L_tok": int(l_tok),
        "I_bits": round(float(i_bits), 6),
        "h_tok": round(h_tok, 6),
        "zlib_ratio": round(zlib_ratio, 6),
        "rho_collapse": round(rho_collapse, 6),
    }
