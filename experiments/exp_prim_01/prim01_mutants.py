#!/usr/bin/env python3
"""Deterministic `$0` Protocol Firewall (Non-Strawman Guard + Gates P1 & P2) for Exp PRIM-01.

STRICT ZERO-LEAKAGE MODULE (Verified by Gate A1 AST + Signature Audit):
- Operates EXCLUSIVELY on `(signature, y_ci_single_smoke_case, candidate_code, candidate_spec_ai)`.
- Zero access to any held-out test suites or reference specifications.

Enforces:
- Non-Strawman Self-Call Ban (`Arm 2` & `Arm 3`): rejects `precond_ai` / `postcond_ai` referencing `fn_name`.
- Gate P1 (Constructive Inhabitation & Smoke Agreement): `#eval` verifies `code(x_ci) == y_ci`,
  `decide (precond_ai x_ci) == true`, and `decide (postcond_ai x_ci (code x_ci)) == true`
  (blocking uninhabited `Comparator Issue #68` carrier structs and vacuous `precond_ai := False` specs).
- Gate P2 (6-Mutant Adversarial Completeness Refutation): generates `M = 6` type-preserving semantic
  mutants + `12` blinded type-driven probes in a SINGLE `< 300 ms` Lean `#eval` script, requiring
  `postcond_ai` to refute `>= 3` behaviorally distinct mutants (or `>= 60%` when `1 <= distinct < 3`).
"""

from __future__ import annotations

from typing import Any
import re

from prim01_lean_comparator import (
    LeanComparatorWorkspace,
    build_verina_lean_module,
    format_concise_lean_feedback,
)

_PROBE_BANK_BY_TYPE: dict[str, list[str]] = {
    "Nat": ["(0)", "(1)", "(2)", "(3)", "(4)", "(5)", "(7)", "(8)", "(10)", "(12)", "(15)", "(20)"],
    "Int": ["(0)", "(1)", "(-1)", "(2)", "(-2)", "(3)", "(-5)", "(5)", "(7)", "(-10)", "(10)", "(12)"],
    "Bool": ["(true)", "(false)", "(true)", "(false)", "(true)", "(false)", "(false)", "(true)", "(true)", "(false)", "(false)", "(true)"],
    "Char": ["('a')", "('z')", "('0')", "('A')", "(' ')", "('9')", "('b')", "('M')", "('_')", "('!')", "('e')", "('x')"],
    "String": [
        '("")',
        '("a")',
        '("ab")',
        '("ba")',
        '("aba")',
        '("aaabbb")',
        '("123")',
        '("Hello")',
        '("a b c")',
        '("xyz")',
        '("0011")',
        '("racecar")',
    ],
    "List Nat": [
        "([] : List Nat)",
        "([0] : List Nat)",
        "([1] : List Nat)",
        "([1, 2, 3] : List Nat)",
        "([3, 1, 2] : List Nat)",
        "([2, 2, 1] : List Nat)",
        "([0, 1, 0, 2] : List Nat)",
        "([5, 4, 3, 2, 1] : List Nat)",
        "([1, 3, 5, 7] : List Nat)",
        "([2, 4, 6, 8] : List Nat)",
        "([10, 0, 10] : List Nat)",
        "([1, 1, 1, 1] : List Nat)",
    ],
    "List Int": [
        "([] : List Int)",
        "([0] : List Int)",
        "([1] : List Int)",
        "([-1, 0, 1] : List Int)",
        "([3, 1, 2] : List Int)",
        "([1, 2, 3] : List Int)",
        "([5, -2, 5, 0] : List Int)",
        "([4, 3, 2, 1] : List Int)",
        "([-3, -1, -2] : List Int)",
        "([2, 2, 2] : List Int)",
        "([0, 0, 1, 0] : List Int)",
        "([10, -10, 5] : List Int)",
    ],
    "List Bool": [
        "([] : List Bool)",
        "([true] : List Bool)",
        "([false] : List Bool)",
        "([true, false] : List Bool)",
        "([false, true] : List Bool)",
        "([true, true, true] : List Bool)",
        "([false, false] : List Bool)",
        "([true, false, true] : List Bool)",
        "([false, true, false] : List Bool)",
        "([true, true, false] : List Bool)",
        "([false, false, true] : List Bool)",
        "([true, false, false, true] : List Bool)",
    ],
    "List Char": [
        "([] : List Char)",
        "(['a'] : List Char)",
        "(['a', 'b'] : List Char)",
        "(['b', 'a'] : List Char)",
        "(['a', 'b', 'a'] : List Char)",
        "(['1', '2', '3'] : List Char)",
        "(['x', 'x', 'y'] : List Char)",
        "(['A', 'a', 'B'] : List Char)",
        "([' ', 'a'] : List Char)",
        "(['z', 'y', 'x'] : List Char)",
        "(['0', '0'] : List Char)",
        "(['c', 'd', 'e', 'f'] : List Char)",
    ],
    "List String": [
        "([] : List String)",
        '(["a"] : List String)',
        '(["", "a"] : List String)',
        '(["ab", "cd"] : List String)',
        '(["cd", "ab"] : List String)',
        '(["x", "x", "y"] : List String)',
        '(["hello", "world"] : List String)',
        '(["1", "2", "3"] : List String)',
        '(["b", "a", "c"] : List String)',
        '([""] : List String)',
        '(["foo", "bar", "baz"] : List String)',
        '(["aa", "a", "aaa"] : List String)',
    ],
    "Array Nat": [
        "(#[ ] : Array Nat)",
        "(#[0] : Array Nat)",
        "(#[1] : Array Nat)",
        "(#[1, 2, 3] : Array Nat)",
        "(#[3, 1, 2] : Array Nat)",
        "(#[2, 2, 1] : Array Nat)",
        "(#[0, 1, 0, 2] : Array Nat)",
        "(#[5, 4, 3, 2, 1] : Array Nat)",
        "(#[1, 3, 5, 7] : Array Nat)",
        "(#[2, 4, 6, 8] : Array Nat)",
        "(#[10, 0, 10] : Array Nat)",
        "(#[1, 1, 1] : Array Nat)",
    ],
    "Array Int": [
        "(#[ ] : Array Int)",
        "(#[0] : Array Int)",
        "(#[1] : Array Int)",
        "(#[-1, 0, 1] : Array Int)",
        "(#[3, 1, 2] : Array Int)",
        "(#[1, 2, 3] : Array Int)",
        "(#[5, -2, 5, 0] : Array Int)",
        "(#[4, 3, 2, 1] : Array Int)",
        "(#[-3, -1, -2] : Array Int)",
        "(#[2, 2, 2] : Array Int)",
        "(#[0, 0, 1, 0] : Array Int)",
        "(#[10, -10, 5] : Array Int)",
    ],
    "Array Bool": [
        "(#[ ] : Array Bool)",
        "(#[true] : Array Bool)",
        "(#[false] : Array Bool)",
        "(#[true, false] : Array Bool)",
        "(#[false, true] : Array Bool)",
        "(#[true, true] : Array Bool)",
        "(#[false, false] : Array Bool)",
        "(#[true, false, true] : Array Bool)",
        "(#[false, true, false] : Array Bool)",
        "(#[true, true, false] : Array Bool)",
        "(#[false, false, true] : Array Bool)",
        "(#[true, false, false, true] : Array Bool)",
    ],
    "Array String": [
        "(#[ ] : Array String)",
        '(#["a"] : Array String)',
        '(#["", "a"] : Array String)',
        '(#["ab", "cd"] : Array String)',
        '(#["cd", "ab"] : Array String)',
        '(#["x", "x", "y"] : Array String)',
        '(#["hello", "world"] : Array String)',
        '(#["1", "2", "3"] : Array String)',
        '(#["b", "a", "c"] : Array String)',
        '(#["foo", "bar"] : Array String)',
        '(#["aa", "a"] : Array String)',
        '(#["z"] : Array String)',
    ],
    "Option Nat": [
        "(none : Option Nat)",
        "(some 0)",
        "(some 1)",
        "(some 2)",
        "(some 5)",
        "(none : Option Nat)",
        "(some 3)",
        "(some 10)",
        "(some 7)",
        "(none : Option Nat)",
        "(some 4)",
        "(some 8)",
    ],
    "Option Int": [
        "(none : Option Int)",
        "(some 0)",
        "(some 1)",
        "(some (-1))",
        "(some 5)",
        "(some (-3))",
        "(none : Option Int)",
        "(some 2)",
        "(some 10)",
        "(some (-10))",
        "(some 4)",
        "(none : Option Int)",
    ],
    "Option Bool": [
        "(none : Option Bool)",
        "(some true)",
        "(some false)",
        "(some true)",
        "(some false)",
        "(none : Option Bool)",
        "(some true)",
        "(some false)",
        "(some true)",
        "(some false)",
        "(none : Option Bool)",
        "(some true)",
    ],
    "(Int × Int)": [
        "((0, 0) : Int × Int)",
        "((1, 2) : Int × Int)",
        "((2, 1) : Int × Int)",
        "((-1, 1) : Int × Int)",
        "((5, 5) : Int × Int)",
        "((-3, -2) : Int × Int)",
        "((10, 0) : Int × Int)",
        "((0, 10) : Int × Int)",
        "((3, -3) : Int × Int)",
        "((7, 2) : Int × Int)",
        "((2, 7) : Int × Int)",
        "((-5, 0) : Int × Int)",
    ],
    "Int × Int": [
        "((0, 0) : Int × Int)",
        "((1, 2) : Int × Int)",
        "((2, 1) : Int × Int)",
        "((-1, 1) : Int × Int)",
        "((5, 5) : Int × Int)",
        "((-3, -2) : Int × Int)",
        "((10, 0) : Int × Int)",
        "((0, 10) : Int × Int)",
        "((3, -3) : Int × Int)",
        "((7, 2) : Int × Int)",
        "((2, 7) : Int × Int)",
        "((-5, 0) : Int × Int)",
    ],
    "(Nat × Nat)": [
        "((0, 0) : Nat × Nat)",
        "((1, 2) : Nat × Nat)",
        "((2, 1) : Nat × Nat)",
        "((0, 5) : Nat × Nat)",
        "((5, 0) : Nat × Nat)",
        "((3, 3) : Nat × Nat)",
        "((4, 8) : Nat × Nat)",
        "((8, 4) : Nat × Nat)",
        "((1, 1) : Nat × Nat)",
        "((10, 2) : Nat × Nat)",
        "((2, 10) : Nat × Nat)",
        "((6, 7) : Nat × Nat)",
    ],
    "Nat × Nat": [
        "((0, 0) : Nat × Nat)",
        "((1, 2) : Nat × Nat)",
        "((2, 1) : Nat × Nat)",
        "((0, 5) : Nat × Nat)",
        "((5, 0) : Nat × Nat)",
        "((3, 3) : Nat × Nat)",
        "((4, 8) : Nat × Nat)",
        "((8, 4) : Nat × Nat)",
        "((1, 1) : Nat × Nat)",
        "((10, 2) : Nat × Nat)",
        "((2, 10) : Nat × Nat)",
        "((6, 7) : Nat × Nat)",
    ],
    "Int -> Bool": [
        "(fun (x : Int) => x > 0)",
        "(fun (x : Int) => x == 0)",
        "(fun (x : Int) => x < 0)",
        "(fun (x : Int) => x % 2 == 0)",
        "(fun (x : Int) => x > 3)",
        "(fun (_ : Int) => true)",
        "(fun (x : Int) => x == 1)",
        "(fun (x : Int) => x != 0)",
        "(fun (x : Int) => x >= 2)",
        "(fun (x : Int) => x <= -1)",
        "(fun (x : Int) => x == 5)",
        "(fun (_ : Int) => false)",
    ],
    "Nat -> Bool": [
        "(fun (x : Nat) => x > 0)",
        "(fun (x : Nat) => x == 0)",
        "(fun (x : Nat) => x % 2 == 0)",
        "(fun (x : Nat) => x > 2)",
        "(fun (_ : Nat) => true)",
        "(fun (x : Nat) => x == 1)",
        "(fun (x : Nat) => x != 0)",
        "(fun (x : Nat) => x >= 3)",
        "(fun (x : Nat) => x < 2)",
        "(fun (x : Nat) => x == 5)",
        "(fun (x : Nat) => x % 2 == 1)",
        "(fun (_ : Nat) => false)",
    ],
}


def check_non_strawman_spec(
    fn_name: str,
    precond_src: str,
    postcond_src: str,
    precond_aux: str = "",
    postcond_aux: str = "",
) -> tuple[bool, str]:
    """Static non-strawman check rejecting direct self-calls to `fn_name` inside `Spec_AI`."""
    pat = re.compile(rf"\b{re.escape(fn_name)}\b")
    for label, text in (
        ("precond_ai", precond_src),
        ("postcond_ai", postcond_src),
        ("precond_aux", precond_aux),
        ("postcond_aux", postcond_aux),
    ):
        # Strip line comments before checking
        no_comments = "\n".join(ln.split("--")[0] for ln in (text or "").splitlines())
        if pat.search(no_comments):
            return False, f"NonStrawmanReject: `{label}` directly calls target implementation `{fn_name}`."
    return True, ""


def synthesize_12_blinded_probes_lean(
    signature: dict[str, Any],
    y_ci_args_lean: list[str],
) -> list[list[str]]:
    """Synthesize `12` blinded Lean argument tuples strictly from parameter types + `y_ci`."""
    p_types = [str(t).strip() for t in signature["parameters"]["param_type"]]
    probes: list[list[str]] = [list(y_ci_args_lean)]
    for idx in range(1, 12):
        tup: list[str] = []
        for p_pos, pt in enumerate(p_types):
            bank = _PROBE_BANK_BY_TYPE.get(pt)
            if bank:
                # Offset index across parameter positions so `(x, y)` pairs vary independently
                tup.append(bank[(idx + 3 * p_pos) % len(bank)])
            else:
                tup.append(y_ci_args_lean[p_pos])
        probes.append(tup)
    return probes


def build_6_lean_mutants(signature: dict[str, Any]) -> list[tuple[str, str, str]]:
    """Return `6` `(mut_fn_name, description, lean_def_src)` semantic mutants for `signature`."""
    fn_name = str(signature["name"])
    p_names = [str(x) for x in signature["parameters"]["param_name"]]
    p_types = [str(x).strip() for x in signature["parameters"]["param_type"]]
    ret = str(signature["return_type"]).strip()

    binders = " ".join(f"({pn} : {pt})" for pn, pt in zip(p_names, p_types))
    args_call = " ".join(f"({pn})" for pn in p_names)
    base_call = f"({fn_name} {args_call} (by sorry))" if p_names else f"({fn_name} (by sorry))"

    exprs_and_descs: list[tuple[str, str]]
    if ret == "Nat":
        exprs_and_descs = [
            ("(0 : Nat)", "constant zero output `0`"),
            ("r + 1", "off-by-one `r + 1`"),
            ("r + 2", "shifted output `r + 2`"),
            ("if r > 0 then r - 1 else 1", "decremented/flipped boundary `r - 1`"),
            ("r * 2 + 1", "scaled output `2*r + 1`"),
            ("r + 10", "large offset `r + 10`"),
        ]
    elif ret == "Int":
        exprs_and_descs = [
            ("(0 : Int)", "constant zero output `0`"),
            ("r + 1", "off-by-one `r + 1`"),
            ("r - 1", "off-by-one `r - 1`"),
            ("-r - 1", "sign-flipped `-r - 1`"),
            ("r * 2 + 1", "scaled `2*r + 1`"),
            ("r + 7", "offset `r + 7`"),
        ]
    elif ret == "Bool":
        exprs_and_descs = [
            ("!r", "boolean negation `!r`"),
            ("false", "constant `false`"),
            ("true", "constant `true`"),
            ("if r then false else true", "branch-inverted boolean"),
            ("r && false", "collapsed `false` conjunction"),
            ("r || true", "collapsed `true` disjunction"),
        ]
    elif ret == "String":
        exprs_and_descs = [
            ('""', 'constant empty string `""`'),
            ("String.mk r.data.reverse", "reversed string order (same length)"),
            ("String.mk (List.replicate r.length 'z')", "constant-char string of same length"),
            ('r ++ "!"', 'appended trailing `"!"`'),
            ('if r.isEmpty then "a" else r.drop 1', "dropped leading char / flipped empty"),
            ('"_mut_" ++ r', "prefixed corrupted string"),
        ]
    elif ret == "Char":
        exprs_and_descs = [
            ("'?'", "constant `'?'`"),
            ("'z'", "constant `'z'`"),
            ("'0'", "constant `'0'`"),
            ("if r == 'a' then 'b' else 'a'", "flipped character"),
            ("Char.ofNat (r.toNat + 1)", "ASCII + 1 shifted char"),
            ("' '", "whitespace `' '`"),
        ]
    elif ret in ("List Int", "List Nat"):
        zero_lit = "(0 : Int)" if ret == "List Int" else "(0 : Nat)"
        one_lit = "(1 : Int)" if ret == "List Int" else "(1 : Nat)"
        exprs_and_descs = [
            (f"([] : {ret})", "constant empty list `[]`"),
            ("r.reverse", "reversed list order `r.reverse` (same length)"),
            (f"List.replicate r.length {zero_lit}", "zero-filled list of identical length"),
            (
                f"match r with | h :: t => (h + {one_lit}) :: t | [] => [{one_lit}]",
                "perturbed head element `(h + 1) :: t` (same length)",
            ),
            (
                f"match r with | h :: t => t ++ [h] | [] => [{zero_lit}]",
                "cyclic-rotated list `t ++ [h]` (same length)",
            ),
            (f"{zero_lit} :: r", "prepended extra element `0 :: r` (length + 1)"),
        ]
    elif ret in ("List Bool", "List Char", "List String"):
        d_el = "false" if ret == "List Bool" else ("'z'" if ret == "List Char" else '"z"')
        a_el = "true" if ret == "List Bool" else ("'a'" if ret == "List Char" else '"a"')
        exprs_and_descs = [
            (f"([] : {ret})", "constant empty list `[]`"),
            ("r.reverse", "reversed list order `r.reverse` (same length)"),
            (f"List.replicate r.length {d_el}", "constant-filled list of identical length"),
            (f"match r with | _ :: t => {d_el} :: t | [] => [{a_el}]", "corrupted head element (same length)"),
            (f"match r with | h :: t => t ++ [h] | [] => [{d_el}]", "cyclic-rotated list (same length)"),
            (f"{d_el} :: r", "prepended extra element (length + 1)"),
        ]
    elif ret in ("Array Int", "Array Nat"):
        zero_lit = "(0 : Int)" if ret == "Array Int" else "(0 : Nat)"
        one_lit = "(1 : Int)" if ret == "Array Int" else "(1 : Nat)"
        exprs_and_descs = [
            (f"(#[ ] : {ret})", "constant empty array `#[]`"),
            ("r.reverse", "reversed array order `r.reverse` (same size)"),
            (f"(List.replicate r.size {zero_lit}).toArray", "zero-filled array of identical size"),
            (
                f"if r.size > 0 then r.set! 0 (r[0]! + {one_lit}) else #[{one_lit}]",
                "perturbed element 0 `r[0]! + 1` (same size)",
            ),
            (
                f"match r.toList with | h :: t => (t ++ [h]).toArray | [] => #[{zero_lit}]",
                "cyclic-rotated array (same size)",
            ),
            (f"r.push {zero_lit}", "appended extra element (size + 1)"),
        ]
    elif ret in ("Array Bool", "Array String"):
        d_el = "false" if ret == "Array Bool" else '"z"'
        a_el = "true" if ret == "Array Bool" else '"a"'
        exprs_and_descs = [
            (f"(#[ ] : {ret})", "constant empty array `#[]`"),
            ("r.reverse", "reversed array order `r.reverse` (same size)"),
            (f"(List.replicate r.size {d_el}).toArray", "constant-filled array of identical size"),
            (f"if r.size > 0 then r.set! 0 {d_el} else #[{a_el}]", "corrupted element 0 (same size)"),
            (f"match r.toList with | h :: t => (t ++ [h]).toArray | [] => #[{d_el}]", "cyclic-rotated array"),
            (f"r.push {d_el}", "appended extra element (size + 1)"),
        ]
    elif ret in ("Option Nat", "Option Int", "Option Bool"):
        v0 = "(0 : Nat)" if ret == "Option Nat" else ("(0 : Int)" if ret == "Option Int" else "false")
        v1 = "(1 : Nat)" if ret == "Option Nat" else ("(1 : Int)" if ret == "Option Int" else "true")
        exprs_and_descs = [
            (f"(none : {ret})", "always `none`"),
            (f"(some {v0})", f"always `some {v0}`"),
            (f"(some {v1})", f"always `some {v1}`"),
            (f"match r with | some _ => none | none => some {v0}", "inverted `some`/`none`"),
            (
                f"match r with | some x => some {v1} | none => none" if ret == "Option Bool" else "match r with | some x => some (x + 1) | none => some 0",
                "off-by-one inside `some`",
            ),
            (
                f"match r with | some _ => some {v0} | none => some {v1}",
                "swapped constant `Option`",
            ),
        ]
    else:
        # Pair types `(Int × Int)` / `(Nat × Nat)`
        exprs_and_descs = [
            (f"((0, 0) : {ret})", "constant `(0, 0)`"),
            ("(r.2, r.1)", "swapped tuple components `(r.2, r.1)`"),
            ("(r.1 + 1, r.2)", "off-by-one first component `(r.1 + 1, r.2)`"),
            ("(r.1, r.2 + 1)", "off-by-one second component `(r.1, r.2 + 1)`"),
            ("(r.1 + 2, r.2 + 2)", "shifted both components"),
            ("(0, r.1 + 1)", "collapsed first component"),
        ]

    muts: list[tuple[str, str, str]] = []
    for idx, (m_expr, desc) in enumerate(exprs_and_descs):
        m_name = f"__prim01_mut_{idx}"
        m_src = (
            f"def {m_name} {binders} : {ret} :=\n"
            f"  let r : {ret} := {base_call}; ({m_expr})\n"
        )
        muts.append((m_name, desc, m_src))
    return muts


def _chunked_eval_blocks(println_stmts: list[str], chunk_size: int = 24) -> str:
    blocks: list[str] = []
    for i in range(0, len(println_stmts), chunk_size):
        chunk = println_stmts[i : i + chunk_size]
        blocks.append("#eval! show IO Unit from do\n" + "\n".join(chunk))
    return "\n\n".join(blocks)


def evaluate_protocol_firewall_p1_p2(
    ws: LeanComparatorWorkspace,
    signature: dict[str, Any],
    y_ci: dict[str, Any],
    precond_ai_body: str,
    code_body: str,
    postcond_ai_body: str,
    extra_imports: list[str] | None = None,
    precond_aux: str = "",
    code_aux: str = "",
    postcond_aux: str = "",
    timeout_sec: float = 10.0,
) -> dict[str, Any]:
    """Execute Non-Strawman check + Gate P1 (Inhabitation) + Gate P2 (6-Mutant Refutation) in 1 Lean run."""
    fn_name = str(signature["name"])
    ns_ok, ns_err = check_non_strawman_spec(
        fn_name=fn_name,
        precond_src=precond_ai_body,
        postcond_src=postcond_ai_body,
        precond_aux=precond_aux,
        postcond_aux=postcond_aux,
    )
    if not ns_ok:
        return {
            "non_strawman_ok": False,
            "p1_passed": False,
            "p2_passed": False,
            "firewall_passed": False,
            "reason": "non_strawman_self_call",
            "n_distinct_mutants": 0,
            "n_killed_mutants": 0,
            "feedback": ns_err,
        }

    base_mod = build_verina_lean_module(
        signature=signature,
        precond_body=precond_ai_body,
        code_body=code_body,
        postcond_body=postcond_ai_body,
        proof_body="sorry",
        extra_imports=extra_imports,
        precond_aux=precond_aux,
        code_aux=code_aux,
        postcond_aux=postcond_aux,
    )

    y_ci_args = list(y_ci["args_lean"])
    y_ci_exp = str(y_ci["expected_lean"])
    probes = synthesize_12_blinded_probes_lean(signature, y_ci_args)
    mutants = build_6_lean_mutants(signature)

    mut_defs_block = "\n".join(m_src for _, _, m_src in mutants)

    y_ci_arg_s = " ".join(y_ci_args)
    fn_ci_call = f"({fn_name} {y_ci_arg_s} (by sorry))" if y_ci_args else f"({fn_name} (by sorry))"
    pre_ci_call = f"({fn_name}_precond {y_ci_arg_s})" if y_ci_args else f"({fn_name}_precond)"
    post_ci_call = (
        f"({fn_name}_postcond {y_ci_arg_s} {fn_ci_call} (by sorry))"
        if y_ci_args
        else f"({fn_name}_postcond {fn_ci_call} (by sorry))"
    )

    stmts = [
        f'  IO.println s!"P1_CODE::{{{fn_ci_call} == {y_ci_exp}}}"',
        f'  IO.println s!"P1_PRE::{{decide {pre_ci_call}}}"',
        f'  IO.println s!"P1_POST::{{decide {post_ci_call}}}"',
    ]

    for p_idx, p_args in enumerate(probes):
        p_s = " ".join(p_args)
        pre_p = f"({fn_name}_precond {p_s})" if p_args else f"({fn_name}_precond)"
        fn_p = f"({fn_name} {p_s} (by sorry))" if p_args else f"({fn_name} (by sorry))"
        post_base_p = (
            f"({fn_name}_postcond {p_s} {fn_p} (by sorry))"
            if p_args
            else f"({fn_name}_postcond {fn_p} (by sorry))"
        )
        stmts.append(f'  IO.println s!"PR_{p_idx}_PRE::{{decide {pre_p}}}"')
        stmts.append(f'  IO.println s!"PR_{p_idx}_BASEPOST::{{decide {post_base_p}}}"')
        for m_idx, (m_name, _, _) in enumerate(mutants):
            m_call = f"({m_name} {p_s})" if p_args else f"({m_name})"
            post_m = (
                f"({fn_name}_postcond {p_s} {m_call} (by sorry))"
                if p_args
                else f"({fn_name}_postcond {m_call} (by sorry))"
            )
            stmts.append(f'  IO.println s!"M_{m_idx}_{p_idx}_DIFF::{{{m_call} != {fn_p}}}"')
            stmts.append(f'  IO.println s!"M_{m_idx}_{p_idx}_MPOST::{{decide {post_m}}}"')

    full_eval_src = base_mod + "\n" + mut_defs_block + "\n" + _chunked_eval_blocks(stmts, 24) + "\n"
    run_res = ws.run_lean_script(full_eval_src, timeout_sec=timeout_sec)

    if run_res["returncode"] != 0:
        raw_err = format_concise_lean_feedback(run_res["stdout"] + "\n" + run_res["stderr"])
        reason = "undecidable_or_invalid_spec_ai" if "Decidable" in raw_err else "eval_compile_error"
        return {
            "non_strawman_ok": True,
            "p1_passed": False,
            "p2_passed": False,
            "firewall_passed": False,
            "reason": reason,
            "n_distinct_mutants": 0,
            "n_killed_mutants": 0,
            "feedback": (
                f"Gate P1/P2 Lean `#eval` failed ({reason} — ensure `precond` and `postcond` are decidable "
                f"on concrete inputs without unbounded `Nat`/`Int` quantifiers):\n{raw_err}"
            ),
        }

    tags: dict[str, bool] = {}
    for ln in run_res["stdout"].splitlines():
        if "::" in ln:
            k, v = ln.strip().split("::", 1)
            tags[k] = v.strip().lower() == "true"

    p1_code = tags.get("P1_CODE", False)
    p1_pre = tags.get("P1_PRE", False)
    p1_post = tags.get("P1_POST", False)

    # Check self-consistency across all inhabited probes: whenever pre(p) is true, post(p, code(p)) must be true
    self_inconsistent_probes: list[str] = []
    inhabited_probe_count = 0
    for p_idx, p_args in enumerate(probes):
        if tags.get(f"PR_{p_idx}_PRE", False):
            inhabited_probe_count += 1
            if not tags.get(f"PR_{p_idx}_BASEPOST", False):
                self_inconsistent_probes.append(" ".join(p_args))

    p1_passed = p1_code and p1_pre and p1_post and (len(self_inconsistent_probes) == 0)
    if not p1_passed:
        reasons_p1: list[str] = []
        if not p1_code:
            reasons_p1.append(f"`code` failed visible smoke test `{y_ci_arg_s} -> {y_ci_exp}`")
        if not p1_pre:
            reasons_p1.append(f"Vacuous/uninhabited `precond_ai`: evaluated to `false` on valid input `{y_ci_arg_s}`")
        if not p1_post:
            reasons_p1.append(f"`postcond_ai` rejected `code`'s own output on `{y_ci_arg_s}`")
        if self_inconsistent_probes:
            reasons_p1.append(f"`postcond_ai` rejected `code` on inhabited probe(s): {self_inconsistent_probes[:2]}")
        return {
            "non_strawman_ok": True,
            "p1_passed": False,
            "p1_code_ok": p1_code,
            "p1_pre_ok": p1_pre,
            "p1_post_ok": p1_post,
            "p2_passed": False,
            "firewall_passed": False,
            "reason": "gate_p1_inhabitation_failed",
            "n_distinct_mutants": 0,
            "n_killed_mutants": 0,
            "feedback": "Gate P1 Failed: " + "; ".join(reasons_p1),
        }

    # Gate P2: Score how many behaviorally distinct mutants are refuted (`postcond_ai == false`)
    n_distinct = 0
    n_killed = 0
    surviving_details: list[str] = []

    for m_idx, (_, m_desc, _) in enumerate(mutants):
        is_distinct = False
        is_killed = False
        witness_probe = ""
        for p_idx, p_args in enumerate(probes):
            if not tags.get(f"PR_{p_idx}_PRE", False):
                continue
            if tags.get(f"M_{m_idx}_{p_idx}_DIFF", False):
                is_distinct = True
                if not witness_probe:
                    witness_probe = " ".join(p_args)
                if not tags.get(f"M_{m_idx}_{p_idx}_MPOST", True):
                    is_killed = True
                    break
        if is_distinct:
            n_distinct += 1
            if is_killed:
                n_killed += 1
            else:
                surviving_details.append(f"Mutant #{m_idx + 1} ({m_desc}) survived `postcond_ai` on input `{witness_probe}`")

    kill_ratio = (n_killed / float(n_distinct)) if n_distinct > 0 else 0.0
    p2_passed = (n_distinct >= 1) and ((n_killed >= 3) or (n_distinct < 3 and kill_ratio >= 0.60))

    fb = ""
    if not p2_passed:
        fb = (
            f"Gate P2 Failed (Weak/Incomplete `postcond_ai` killed only {n_killed}/{n_distinct} distinct mutants; "
            f"need >= 3 or >= 60%). Surviving wrong outputs accepted by your `postcond_ai`:\n- "
            + "\n- ".join(surviving_details[:4])
            + "\nTighten `postcond_ai` so wrong outputs evaluate to `False` without calling the target function!"
        )

    return {
        "non_strawman_ok": True,
        "p1_passed": True,
        "p1_code_ok": True,
        "p1_pre_ok": True,
        "p1_post_ok": True,
        "p2_passed": p2_passed,
        "firewall_passed": p1_passed and p2_passed,
        "reason": "clean" if p2_passed else "gate_p2_mutant_completeness_failed",
        "inhabited_probes": inhabited_probe_count,
        "n_distinct_mutants": n_distinct,
        "n_killed_mutants": n_killed,
        "mutant_kill_ratio": round(kill_ratio, 4),
        "surviving_mutants": surviving_details,
        "feedback": fb,
        "elapsed_ms": run_res["elapsed_ms"],
    }
