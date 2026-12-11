#!/usr/bin/env python3
"""Zero-Gold-Leakage Typed State Ledger & External Sensors for Exp CL-01.

ARCHITECTURAL INVARIANT (Enforced by Gate A1 AST & Signature Audit):
Every verifier and helper in this module takes ONLY `(passage, question, raw_model_output)`
(or structures parsed strictly from those three strings). No function in this file accepts
or references ground-truth evaluation references.

Sensors:
1. `y_exec`: Safe AST arithmetic & category-filtered symbolic executor (`R_exec = 0`).
2. `y_ground`: Source-provenance verbatim-quote & numeric-literal passage checker (`R_ground > 0`).
3. `y_cover`: Passage quantifier completeness checker over topic-aligned sentences (`R_cover > R_ground`).
"""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import string
from typing import Any

VALID_OPERATIONS = frozenset(
    {
        "sum",
        "diff",
        "abs_diff",
        "percent_change",
        "count",
        "argmin",
        "argmax",
        "direct_lookup",
    }
)

_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_EXCLUDE_PUNC = set(string.punctuation)

_HOW_MANY_RE = re.compile(
    r"^\s*(?:at\s+(?:least|most)\s+|about\s+|approximately\s+|around\s+)?"
    r"(?:how\s+(?:many|much|long|old|far|often)|what\s+(?:percentage|percent|number|fraction|total|amount|sum|difference))\b",
    re.IGNORECASE,
)
_ENTITY_INTERROGATIVE_RE = re.compile(
    r"^\s*(?:in\s+which|from\s+which|to\s+which|by\s+which|for\s+which|on\s+which|at\s+which|"
    r"who|whom|whose|which|where|"
    r"what\s+(?:team|player|person|country|city|state|county|crime|group|season|month|day|party|company|type|kind|name|event|war|battle|language|religion|ethnicity|nationality))\b",
    re.IGNORECASE,
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "by",
        "with",
        "from",
        "into",
        "onto",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "can",
        "and",
        "or",
        "but",
        "if",
        "than",
        "then",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "their",
        "his",
        "her",
        "they",
        "them",
        "he",
        "she",
        "who",
        "whom",
        "whose",
        "which",
        "what",
        "where",
        "when",
        "why",
        "how",
        "many",
        "much",
        "more",
        "most",
        "less",
        "least",
        "few",
        "fewer",
        "fewest",
        "other",
        "both",
        "each",
        "any",
        "all",
        "some",
        "such",
        "there",
        "here",
        "during",
        "after",
        "before",
        "between",
        "under",
        "over",
        "above",
        "below",
        "up",
        "down",
        "out",
        "off",
        "about",
    }
)

_GENERIC_CATEGORY_FILLERS = frozenset(
    {
        "total",
        "combined",
        "overall",
        "scored",
        "made",
        "recorded",
        "reported",
        "count",
        "number",
        "amount",
        "value",
        "unit",
        "event",
        "item",
        "entry",
        "target",
        "stat",
        "figure",
        "fact",
    }
)

_NEGATION_TOKENS = frozenset({"not", "non", "excluding", "except", "without", "other"})

# Mutually exclusive scoring/domain event groups to prevent noisy partial overlaps
_EXCLUSIVE_EVENT_GROUPS = (
    frozenset({"touchdown"}),
    frozenset({"field", "goal"}),
    frozenset({"safety"}),
    frozenset({"conversion"}),
    frozenset({"interception"}),
    frozenset({"fumble"}),
    frozenset({"punt"}),
)

_ABBREV_MAP = {
    "td": ["touchdown"],
    "tds": ["touchdown"],
    "fg": ["field", "goal"],
    "fgs": ["field", "goal"],
    "pat": ["extra", "point"],
    "pats": ["extra", "point"],
    "pct": ["percent"],
    "percentage": ["percent"],
    "percentages": ["percent"],
    "yr": ["year"],
    "yrs": ["year"],
    "yd": ["yard"],
    "yds": ["yard"],
    "pt": ["point"],
    "pts": ["point"],
}

# Standard English number words -> numeric values (for y_ground and y_cover)
_WORD_TO_VALUE: dict[str, float] = {
    "zero": 0.0,
    "one": 1.0,
    "once": 1.0,
    "single": 1.0,
    "two": 2.0,
    "twice": 2.0,
    "pair": 2.0,
    "both": 2.0,
    "three": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "seven": 7.0,
    "eight": 8.0,
    "nine": 9.0,
    "ten": 10.0,
    "eleven": 11.0,
    "twelve": 12.0,
    "dozen": 12.0,
    "thirteen": 13.0,
    "fourteen": 14.0,
    "fifteen": 15.0,
    "sixteen": 16.0,
    "seventeen": 17.0,
    "eighteen": 18.0,
    "nineteen": 19.0,
    "twenty": 20.0,
    "thirty": 30.0,
    "forty": 40.0,
    "fifty": 50.0,
    "sixty": 60.0,
    "seventy": 70.0,
    "eighty": 80.0,
    "ninety": 90.0,
    "hundred": 100.0,
    "thousand": 1000.0,
    "million": 1000000.0,
    "half": 0.5,
}

_TENS_WORDS = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}
_ONES_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
}

_ORDINAL_WORDS: dict[str, float] = {
    "first": 1.0,
    "second": 2.0,
    "third": 3.0,
    "fourth": 4.0,
    "fifth": 5.0,
    "sixth": 6.0,
    "seventh": 7.0,
    "eighth": 8.0,
    "ninth": 9.0,
    "tenth": 10.0,
}

_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

PROSE_COT_PROMPT_TEMPLATE = (
    "Passage:\n{passage}\n\n"
    "Question: {question}\n\n"
    "In one brief sentence state the relevant figures or facts from the passage, "
    "then conclude on the final line with exact format: Answer: <final_answer>"
)

LEDGER_INITIAL_PROMPT_TEMPLATE = (
    "Passage:\n{passage}\n\n"
    "Question: {question}\n\n"
    "Extract the passage facts needed to answer the question into a single compact JSON object "
    "(output ONLY valid JSON, no extra text) matching this exact schema:\n"
    '{{"target_category": "<unit/event filter demanded by question>", '
    '"operation": "<sum | diff | abs_diff | percent_change | count | argmin | argmax | direct_lookup>", '
    '"entries": [{{"entity": "<actor/item>", "category": "<unit/event>", '
    '"expr": "<numeric literal or + - * / () arithmetic>", '
    '"quote": "<2-8 word verbatim passage substring>"}}], '
    '"claimed_answer": "<final short answer>"}}\n'
    "Rules:\n"
    "- Label each entry with its specific `category` (e.g., `touchdown` vs `field_goal`) so non-matching events are filtered out.\n"
    "- `sum`: sum of `expr`; `diff`: `entry[0] - entry[1]`; `abs_diff`: `|entry[0] - entry[1]|`; "
    "`percent_change`: `% change` across `[start, end]`; `count`: count of matching entries (1 per item); "
    "`argmin`/`argmax`: smallest/largest `expr` (`entity` for Who/Which, number for How many); `direct_lookup`: single fact.\n"
    "- Keep `quote` verbatim (2-8 exact words from the passage)."
)


def build_prose_cot_prompt(passage: str, question: str) -> str:
    return PROSE_COT_PROMPT_TEMPLATE.format(passage=passage, question=question)


def build_ledger_initial_prompt(passage: str, question: str) -> str:
    return LEDGER_INITIAL_PROMPT_TEMPLATE.format(passage=passage, question=question)


def build_ledger_revision_prompt(
    passage: str,
    question: str,
    prev_raw_output: str,
    active_diagnostics: list[str],
    decomposition_reset: bool = False,
    prev_exec_answer: str = "",
) -> str:
    diag_block = "\n".join(f"- {d}" for d in active_diagnostics)
    prev_trimmed = prev_raw_output.strip()
    if len(prev_trimmed) > 900:
        prev_trimmed = prev_trimmed[:900] + "..."
    if decomposition_reset:
        return (
            f"Passage:\n{passage}\n\n"
            f"Question: {question}\n\n"
            f"Your previous ledger produced `{prev_exec_answer}` and stagnated while external verification checks remain unresolved:\n"
            f"{diag_block}\n\n"
            "Re-read the passage from scratch, re-verify every relevant clause, number, and category filter independently, "
            "and output ONLY a fresh complete valid JSON ledger matching the required schema "
            "(`target_category`, `operation`, `entries`, `claimed_answer`)."
        )
    return (
        f"Passage:\n{passage}\n\n"
        f"Question: {question}\n\n"
        f"Previous JSON ledger:\n{prev_trimmed}\n\n"
        f"External verification checks flagged the following issues:\n{diag_block}\n\n"
        "Inspect the passage carefully. Fix any real schema, quote/number grounding, or missing-entry errors "
        "(ignore any candidate numbers that belong to unrelated events, dates, quarters, or yardages), "
        "and output ONLY the complete corrected valid JSON ledger (`target_category`, `operation`, `entries`, `claimed_answer`)."
    )


# ---------------------------------------------------------------------------
# Normalization & Stemming Utilities
# ---------------------------------------------------------------------------


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def _normalize_number_token(text: str) -> str:
    if _is_number(text):
        val = float(text)
        if math.isfinite(val) and val == int(val):
            return str(int(val))
        return str(val)
    return text


def normalize_drop(text: str) -> str:
    """Official DROP (`allennlp_rc.eval.drop_eval`) deterministic string normalization."""
    s = str(text).lower()
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    tokens: list[str] = []
    for tok in s.split():
        cleaned = tok if _is_number(tok) else "".join(ch for ch in tok if ch not in _EXCLUDE_PUNC)
        if not cleaned:
            continue
        cleaned = _normalize_number_token(cleaned)
        cleaned = _ARTICLES_RE.sub(" ", cleaned).strip()
        if cleaned:
            tokens.extend(cleaned.split())
    return " ".join(tokens)


def format_numeric_value(val: float) -> str:
    if not math.isfinite(val):
        return ""
    if abs(val - round(val)) < 1e-9:
        return str(int(round(val)))
    return f"{round(val, 2):.2f}".rstrip("0").rstrip(".")


def stem_word(word: str) -> str:
    w = word.lower().strip()
    if len(w) <= 3:
        return w
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"
    if w.endswith("ves") and len(w) > 4:
        return w[:-3] + "f"
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            if suf == "es" and not w.endswith(("ches", "shes", "xes", "zes", "sses", "oes")):
                continue
            if suf == "s" and w.endswith("ss"):
                continue
            w = w[: -len(suf)]
            break
    return w


def tokenize_stems(text: str, drop_stopwords: bool = True) -> list[str]:
    # Split camelCase before lowercasing
    spaced = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text))
    raw_toks = re.findall(r"[A-Za-z0-9]+", spaced.lower())
    stems: list[str] = []
    for t in raw_toks:
        expanded = _ABBREV_MAP.get(t, [t])
        for et in expanded:
            if drop_stopwords and et in _STOPWORDS:
                continue
            st = stem_word(et)
            if drop_stopwords and st in _STOPWORDS:
                continue
            if st:
                stems.append(st)
    return stems


def category_matches_target(entry_category: str, target_category: str) -> bool:
    """Deterministic stem-overlap filter separating mutually exclusive events & negation."""
    e_raw = re.findall(r"[A-Za-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", str(entry_category)).lower())
    t_raw = re.findall(r"[A-Za-z0-9]+", re.sub(r"([a-z])([A-Z])", r"\1 \2", str(target_category)).lower())
    if not e_raw or not t_raw:
        return False

    e_neg = any(tok in _NEGATION_TOKENS for tok in e_raw)
    t_neg = any(tok in _NEGATION_TOKENS for tok in t_raw)
    if e_neg != t_neg:
        return False

    e_all = [stem_word(x) for tok in e_raw if tok not in _NEGATION_TOKENS for x in _ABBREV_MAP.get(tok, [tok]) if tok not in _STOPWORDS]
    t_all = [stem_word(x) for tok in t_raw if tok not in _NEGATION_TOKENS for x in _ABBREV_MAP.get(tok, [tok]) if tok not in _STOPWORDS]

    e_core = {s for s in e_all if s and s not in _GENERIC_CATEGORY_FILLERS}
    t_core = {s for s in t_all if s and s not in _GENERIC_CATEGORY_FILLERS}
    if not e_core:
        e_core = {s for s in e_all if s}
    if not t_core:
        t_core = {s for s in t_all if s}
    if not e_core or not t_core:
        return False

    # Guard against mutually exclusive scoring event collisions (e.g. touchdown vs field goal)
    for grp in _EXCLUSIVE_EVENT_GROUPS:
        t_has = grp.issubset(t_core)
        e_has = grp.issubset(e_core)
        if t_has and not e_has:
            return False
        if e_has and not t_has:
            # If entry explicitly marks an exclusive event (e.g. field_goal) while target asks for another
            if any(other.issubset(t_core) for other in _EXCLUSIVE_EVENT_GROUPS if other != grp):
                return False

    if t_core.issubset(e_core) or e_core.issubset(t_core):
        return True
    overlap = e_core & t_core
    return len(overlap) > 0 and (len(overlap) / float(min(len(e_core), len(t_core))) >= 0.5)


# ---------------------------------------------------------------------------
# Safe AST Arithmetic Evaluator & JSON Ledger Extractor
# ---------------------------------------------------------------------------


def eval_safe_arith_ast(expr_str: str) -> tuple[bool, float, list[float], str]:
    """Evaluate `expr` strictly via numeric `ast.Constant` and `+ - * / ()` ops (`0` `eval()`)."""
    s = str(expr_str).strip()
    if not s:
        return False, 0.0, [], "empty expr"
    # Strip commas inside numbers (e.g. "4,800" -> "4800") and trailing "%" if written as literal
    s_clean = re.sub(r"(?<=\d),(?=\d)", "", s)
    s_clean = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1", s_clean).strip()
    if len(s_clean) > 160:
        return False, 0.0, [], "expr exceeds 160 chars"

    try:
        tree = ast.parse(s_clean, mode="eval")
    except SyntaxError as exc:
        return False, 0.0, [], f"AST syntax error in expr `{s}`: {exc.msg}"

    literals: list[float] = []

    def _eval_node(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return _eval_node(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError(f"non-numeric constant `{node.value!r}`")
            val = float(node.value)
            if not math.isfinite(val):
                raise ValueError("non-finite constant")
            literals.append(abs(val))
            return val
        if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
            return float(_SAFE_UNARY_OPS[type(node.op)](_eval_node(node.operand)))
        if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
            left = _eval_node(node.left)
            right = _eval_node(node.right)
            if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
                raise ZeroDivisionError("division by zero in expr")
            res = float(_SAFE_BIN_OPS[type(node.op)](left, right))
            if not math.isfinite(res):
                raise ValueError("non-finite arithmetic result")
            return res
        raise ValueError(f"disallowed AST node `{type(node).__name__}`")

    try:
        result = _eval_node(tree)
    except Exception as exc:
        return False, 0.0, [], str(exc)

    return True, result, literals, ""


def extract_ledger_json(raw_model_output: str) -> tuple[dict[str, Any] | None, str]:
    """Extract compact JSON object from model output without ever touching ground truth."""
    text = str(raw_model_output).strip()
    if not text:
        return None, "empty model output"

    # Strip ```json ... ``` markdown fences if present
    fence_m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    candidates: list[str] = []
    if fence_m:
        candidates.append(fence_m.group(1).strip())

    first_brace = text.find("{")
    last_brace = text.rfind("}")
    if first_brace != -1 and last_brace != -1 and last_brace > first_brace:
        candidates.append(text[first_brace : last_brace + 1])

    last_err = "no JSON object `{...}` found"
    for cand in candidates:
        for cleaned in (cand, re.sub(r",\s*([\]}])", r"\1", cand)):
            try:
                obj = json.loads(cleaned)
                if isinstance(obj, dict):
                    return obj, ""
                last_err = f"top-level JSON is `{type(obj).__name__}`, expected object"
            except json.JSONDecodeError as exc:
                last_err = f"JSON parse error: {exc.msg} at pos {exc.pos}"
    return None, last_err


# ---------------------------------------------------------------------------
# Sensor 1: y_exec (Exact Symbolic & Filter Executor, R_exec = 0)
# ---------------------------------------------------------------------------


def y_exec(passage: str, question: str, raw_model_output: str) -> dict[str, Any]:
    """Deterministic safe-AST & category-filter symbolic executor (`R_exec = 0`)."""
    _ = passage  # Signature uniformity: strictly `(passage, question, raw_model_output)`
    ledger, parse_err = extract_ledger_json(raw_model_output)
    if ledger is None:
        return {
            "exec_schema_err": True,
            "exec_mismatch": False,
            "exec_answer": "",
            "claimed_answer": "",
            "final_answer": "",
            "matching_indices": [],
            "entry_values": {},
            "entry_literals": {},
            "diagnostic": f"[EXEC_SCHEMA_ERR] {parse_err}",
            "ledger": None,
        }

    missing_keys = [
        k for k in ("target_category", "operation", "entries", "claimed_answer") if k not in ledger
    ]
    if missing_keys:
        return {
            "exec_schema_err": True,
            "exec_mismatch": False,
            "exec_answer": "",
            "claimed_answer": str(ledger.get("claimed_answer", "")),
            "final_answer": "",
            "matching_indices": [],
            "entry_values": {},
            "entry_literals": {},
            "diagnostic": f"[EXEC_SCHEMA_ERR] Missing required ledger keys: {missing_keys}",
            "ledger": ledger,
        }

    target_cat = str(ledger.get("target_category", "")).strip()
    op = str(ledger.get("operation", "")).strip().lower()
    entries = ledger.get("entries")
    claimed = str(ledger.get("claimed_answer", "")).strip()

    if not target_cat:
        return {
            "exec_schema_err": True,
            "exec_mismatch": False,
            "exec_answer": "",
            "claimed_answer": claimed,
            "final_answer": "",
            "matching_indices": [],
            "entry_values": {},
            "entry_literals": {},
            "diagnostic": "[EXEC_SCHEMA_ERR] `target_category` is empty.",
            "ledger": ledger,
        }
    if op not in VALID_OPERATIONS:
        return {
            "exec_schema_err": True,
            "exec_mismatch": False,
            "exec_answer": "",
            "claimed_answer": claimed,
            "final_answer": "",
            "matching_indices": [],
            "entry_values": {},
            "entry_literals": {},
            "diagnostic": f"[EXEC_SCHEMA_ERR] Invalid `operation` `{op}`; must be one of {sorted(VALID_OPERATIONS)}.",
            "ledger": ledger,
        }
    if not isinstance(entries, list) or len(entries) == 0:
        return {
            "exec_schema_err": True,
            "exec_mismatch": False,
            "exec_answer": "",
            "claimed_answer": claimed,
            "final_answer": "",
            "matching_indices": [],
            "entry_values": {},
            "entry_literals": {},
            "diagnostic": "[EXEC_SCHEMA_ERR] `entries` must be a non-empty JSON list.",
            "ledger": ledger,
        }

    matching_indices: list[int] = []
    entry_values: dict[int, float] = {}
    entry_literals: dict[int, list[float]] = {}

    for idx, ent in enumerate(entries):
        if not isinstance(ent, dict):
            return {
                "exec_schema_err": True,
                "exec_mismatch": False,
                "exec_answer": "",
                "claimed_answer": claimed,
                "final_answer": "",
                "matching_indices": [],
                "entry_values": {},
                "entry_literals": {},
                "diagnostic": f"[EXEC_SCHEMA_ERR] Entry {idx} is not a JSON object.",
                "ledger": ledger,
            }
        e_cat = str(ent.get("category", "")).strip()
        e_expr = str(ent.get("expr", "")).strip()
        ok, val, lits, err_msg = eval_safe_arith_ast(e_expr)
        if not ok:
            return {
                "exec_schema_err": True,
                "exec_mismatch": False,
                "exec_answer": "",
                "claimed_answer": claimed,
                "final_answer": "",
                "matching_indices": [],
                "entry_values": {},
                "entry_literals": {},
                "diagnostic": f"[EXEC_SCHEMA_ERR] Entry {idx} invalid `expr` (`{e_expr}`): {err_msg}",
                "ledger": ledger,
            }
        entry_values[idx] = val
        entry_literals[idx] = lits
        if category_matches_target(e_cat, target_cat):
            matching_indices.append(idx)

    if len(matching_indices) == 0:
        seen_cats = [str(e.get("category", "")) for e in entries if isinstance(e, dict)]
        return {
            "exec_schema_err": True,
            "exec_mismatch": False,
            "exec_answer": "",
            "claimed_answer": claimed,
            "final_answer": "",
            "matching_indices": [],
            "entry_values": entry_values,
            "entry_literals": entry_literals,
            "diagnostic": (
                f"[EXEC_SCHEMA_ERR] 0 entries matched `target_category`=`{target_cat}` "
                f"(entry categories were {seen_cats})."
            ),
            "ledger": ledger,
        }

    m_vals = [entry_values[i] for i in matching_indices]
    m_entries = [entries[i] for i in matching_indices]
    asks_how_many = bool(_HOW_MANY_RE.search(question))
    asks_entity = bool(_ENTITY_INTERROGATIVE_RE.search(question)) and not asks_how_many

    exec_ans = ""
    if op == "sum":
        exec_ans = format_numeric_value(sum(m_vals))
    elif op == "count":
        exec_ans = str(len(matching_indices))
    elif op == "diff":
        if len(m_vals) < 2:
            return {
                "exec_schema_err": True,
                "exec_mismatch": False,
                "exec_answer": "",
                "claimed_answer": claimed,
                "final_answer": "",
                "matching_indices": matching_indices,
                "entry_values": entry_values,
                "entry_literals": entry_literals,
                "diagnostic": f"[EXEC_SCHEMA_ERR] `operation='diff'` requires >=2 matching entries, got {len(m_vals)}.",
                "ledger": ledger,
            }
        exec_ans = format_numeric_value(m_vals[0] - sum(m_vals[1:]))
    elif op == "abs_diff":
        if len(m_vals) != 2:
            return {
                "exec_schema_err": True,
                "exec_mismatch": False,
                "exec_answer": "",
                "claimed_answer": claimed,
                "final_answer": "",
                "matching_indices": matching_indices,
                "entry_values": entry_values,
                "entry_literals": entry_literals,
                "diagnostic": f"[EXEC_SCHEMA_ERR] `operation='abs_diff'` requires exactly 2 matching entries, got {len(m_vals)}.",
                "ledger": ledger,
            }
        exec_ans = format_numeric_value(abs(m_vals[0] - m_vals[1]))
    elif op == "percent_change":
        if len(m_vals) == 2:
            if abs(m_vals[0]) < 1e-12:
                return {
                    "exec_schema_err": True,
                    "exec_mismatch": False,
                    "exec_answer": "",
                    "claimed_answer": claimed,
                    "final_answer": "",
                    "matching_indices": matching_indices,
                    "entry_values": entry_values,
                    "entry_literals": entry_literals,
                    "diagnostic": "[EXEC_SCHEMA_ERR] `percent_change` start value is 0.",
                    "ledger": ledger,
                }
            pct = abs(m_vals[1] - m_vals[0]) / abs(m_vals[0]) * 100.0
            exec_ans = format_numeric_value(pct)
        elif len(m_vals) == 1:
            exec_ans = format_numeric_value(abs(m_vals[0]))
        else:
            return {
                "exec_schema_err": True,
                "exec_mismatch": False,
                "exec_answer": "",
                "claimed_answer": claimed,
                "final_answer": "",
                "matching_indices": matching_indices,
                "entry_values": entry_values,
                "entry_literals": entry_literals,
                "diagnostic": f"[EXEC_SCHEMA_ERR] `percent_change` expects 2 entries `[start, end]` (or 1 formula entry), got {len(m_vals)}.",
                "ledger": ledger,
            }
    elif op in ("argmin", "argmax"):
        if len(m_vals) < 2:
            return {
                "exec_schema_err": True,
                "exec_mismatch": False,
                "exec_answer": "",
                "claimed_answer": claimed,
                "final_answer": "",
                "matching_indices": matching_indices,
                "entry_values": entry_values,
                "entry_literals": entry_literals,
                "diagnostic": f"[EXEC_SCHEMA_ERR] `operation='{op}'` requires >=2 matching entries to compare, got {len(m_vals)}.",
                "ledger": ledger,
            }
        best_pos = (
            min(range(len(m_vals)), key=lambda k: m_vals[k])
            if op == "argmin"
            else max(range(len(m_vals)), key=lambda k: m_vals[k])
        )
        best_ent = str(m_entries[best_pos].get("entity", "")).strip()
        if asks_how_many:
            exec_ans = format_numeric_value(m_vals[best_pos])
        else:
            if not best_ent:
                return {
                    "exec_schema_err": True,
                    "exec_mismatch": False,
                    "exec_answer": "",
                    "claimed_answer": claimed,
                    "final_answer": "",
                    "matching_indices": matching_indices,
                    "entry_values": entry_values,
                    "entry_literals": entry_literals,
                    "diagnostic": f"[EXEC_SCHEMA_ERR] `{op}` winning entry has empty `entity`.",
                    "ledger": ledger,
                }
            exec_ans = best_ent
    elif op == "direct_lookup":
        e0 = m_entries[0]
        ent0 = str(e0.get("entity", "")).strip()
        val0 = format_numeric_value(m_vals[0])
        claimed_norm = normalize_drop(claimed)
        if asks_how_many:
            exec_ans = val0
        elif asks_entity and ent0:
            exec_ans = ent0
        elif _is_number(claimed_norm) or not ent0:
            exec_ans = val0
        else:
            exec_ans = ent0

    if not normalize_drop(exec_ans):
        return {
            "exec_schema_err": True,
            "exec_mismatch": False,
            "exec_answer": "",
            "claimed_answer": claimed,
            "final_answer": "",
            "matching_indices": matching_indices,
            "entry_values": entry_values,
            "entry_literals": entry_literals,
            "diagnostic": "[EXEC_SCHEMA_ERR] Executed symbolic answer evaluated to empty string.",
            "ledger": ledger,
        }

    mismatch = normalize_drop(exec_ans) != normalize_drop(claimed)
    diag = (
        f"[EXEC_OVERRIDE] Symbolic `{op}` over {len(matching_indices)} matching `{target_cat}` entries "
        f"computed `{exec_ans}` (overriding claimed `{claimed}`)."
        if mismatch
        else ""
    )
    return {
        "exec_schema_err": False,
        "exec_mismatch": mismatch,
        "exec_answer": exec_ans,
        "claimed_answer": claimed,
        "final_answer": exec_ans,
        "matching_indices": matching_indices,
        "entry_values": entry_values,
        "entry_literals": entry_literals,
        "diagnostic": diag,
        "ledger": ledger,
    }


# ---------------------------------------------------------------------------
# Passage Number & Quote Grounding Helpers (`y_ground` & `y_cover`)
# ---------------------------------------------------------------------------


def _normalize_whitespace_for_quote(text: str) -> str:
    s = str(text).lower()
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    s = s.replace("\u2018", "'").replace("\u2019", "'")
    s = s.replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_numbers_in_text(text: str, include_ordinals: bool = False) -> set[float]:
    """Extract digit literals (`4,800`, `67.5`) and standard English number words from `text`."""
    s_no_comma = re.sub(r"(?<=\d),(?=\d)", "", str(text).lower())
    nums: set[float] = set()

    for m in re.finditer(r"\b\d+(?:\.\d+)?\b", s_no_comma):
        try:
            nums.add(float(m.group(0)))
        except ValueError:
            pass

    if include_ordinals:
        for m in re.finditer(r"\b(\d+)(?:st|nd|rd|th)\b", s_no_comma):
            try:
                nums.add(float(m.group(1)))
            except ValueError:
                pass

    words = re.findall(r"[a-z]+", s_no_comma)
    for idx, w in enumerate(words):
        if w in _WORD_TO_VALUE:
            nums.add(_WORD_TO_VALUE[w])
            if w == "half":
                nums.add(2.0)
        if include_ordinals and w in _ORDINAL_WORDS:
            nums.add(_ORDINAL_WORDS[w])
        # Compound tens + ones (e.g. "twenty-three" / "twenty three" -> 23)
        if w in _TENS_WORDS and idx + 1 < len(words) and words[idx + 1] in _ONES_WORDS:
            nums.add(float(_TENS_WORDS[w] + _ONES_WORDS[words[idx + 1]]))
        # Multiplier phrases (e.g. "twenty thousand" -> 20000, "three hundred" -> 300)
        if idx + 1 < len(words) and words[idx + 1] in ("hundred", "thousand", "million"):
            base = _WORD_TO_VALUE.get(w)
            mult = _WORD_TO_VALUE[words[idx + 1]]
            if base is not None and base < 1000:
                nums.add(float(base * mult))

    return nums


def _float_in_set(val: float, pool: set[float], tol: float = 1e-6) -> bool:
    return any(abs(val - p) <= tol for p in pool)


# ---------------------------------------------------------------------------
# Sensor 2: y_ground (Source-Provenance Sensor, R_ground > 0)
# ---------------------------------------------------------------------------


def y_ground(passage: str, question: str, raw_model_output: str) -> dict[str, Any]:
    """Verify verbatim `>=2`-word quote substring and passage provenance of `expr` numeric literals."""
    exec_res = y_exec(passage, question, raw_model_output)
    ledger = exec_res.get("ledger")
    if exec_res["exec_schema_err"] or ledger is None:
        return {
            "ground_unverified": False,
            "offending_entries": [],
            "diagnostic": "",
        }

    norm_passage = _normalize_whitespace_for_quote(passage)
    passage_nums = extract_numbers_in_text(passage, include_ordinals=True)
    op = str(ledger.get("operation", "")).strip().lower()
    target_cat = str(ledger.get("target_category", "")).strip().lower()
    is_pct_context = (op == "percent_change") or ("percent" in question.lower()) or ("percent" in target_cat)

    entries = ledger["entries"]
    offending: list[dict[str, Any]] = []

    for idx in exec_res["matching_indices"]:
        ent = entries[idx]
        entity_name = str(ent.get("entity", "")).strip()
        raw_quote = str(ent.get("quote", "")).strip()
        cleaned_quote = _normalize_whitespace_for_quote(raw_quote).strip(" .,:;\"'`…")
        # Strip leading/trailing "..." ellipses if model added them
        cleaned_quote = re.sub(r"^\.{2,}\s*|\s*\.{2,}$", "", cleaned_quote).strip()
        quote_words = [w for w in re.findall(r"[a-z0-9]+", cleaned_quote) if w]

        reasons: list[str] = []
        if len(quote_words) < 2:
            reasons.append(f"quote `{raw_quote}` has <2 words")
        elif cleaned_quote not in norm_passage:
            reasons.append(f"quote `{raw_quote}` is not a verbatim substring of passage")

        for lit in exec_res["entry_literals"].get(idx, []):
            if abs(lit - 100.0) < 1e-9 and is_pct_context:
                continue
            if not _float_in_set(lit, passage_nums):
                reasons.append(
                    f"numeric literal `{format_numeric_value(lit)}` in expr `{ent.get('expr')}` not found in passage"
                )

        if reasons:
            offending.append(
                {
                    "entry_idx": idx,
                    "entity": entity_name,
                    "reasons": reasons,
                }
            )

    if not offending:
        return {
            "ground_unverified": False,
            "offending_entries": [],
            "diagnostic": "",
        }

    summary_parts = [
        f"entry[{o['entry_idx']}] (`{o['entity']}`): {'; '.join(o['reasons'])}"
        for o in offending[:3]
    ]
    return {
        "ground_unverified": True,
        "offending_entries": offending,
        "diagnostic": f"[GROUND_UNVERIFIED] { ' | '.join(summary_parts) }",
    }


# ---------------------------------------------------------------------------
# Sensor 3: y_cover (Passage Quantifier Completeness Sensor, R_cover > R_ground)
# ---------------------------------------------------------------------------


def _split_passage_sentences(passage: str) -> list[str]:
    # Split on sentence boundaries while avoiding common abbreviations like "U.S." or decimals "67.5"
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", str(passage).strip())
    return [p.strip() for p in parts if p.strip()]


def y_cover(passage: str, question: str, raw_model_output: str) -> dict[str, Any]:
    """Flag relevant passage sentences containing numbers absent from all `entries` `expr` and `quote`."""
    exec_res = y_exec(passage, question, raw_model_output)
    ledger = exec_res.get("ledger")
    if exec_res["exec_schema_err"] or ledger is None:
        return {
            "cover_unaccounted": False,
            "candidates": [],
            "diagnostic": "",
        }

    target_cat = str(ledger.get("target_category", ""))
    query_stems = set(tokenize_stems(target_cat, drop_stopwords=True)) | set(
        tokenize_stems(question, drop_stopwords=True)
    )
    query_stems -= _GENERIC_CATEGORY_FILLERS
    if not query_stems:
        query_stems = set(tokenize_stems(question, drop_stopwords=True))

    # Collect all numbers accounted for across ALL entries' `expr` and `quote` fields
    accounted_nums: set[float] = set()
    for idx, ent in enumerate(ledger["entries"]):
        if not isinstance(ent, dict):
            continue
        for lit in exec_res["entry_literals"].get(idx, []):
            accounted_nums.add(lit)
        accounted_nums |= extract_numbers_in_text(str(ent.get("expr", "")), include_ordinals=True)
        accounted_nums |= extract_numbers_in_text(str(ent.get("quote", "")), include_ordinals=True)

    ranked_sentences: list[tuple[int, int, list[str], str]] = []
    for s_idx, sent in enumerate(_split_passage_sentences(passage)):
        sent_stems = set(tokenize_stems(sent, drop_stopwords=True))
        shared = sorted(sent_stems & query_stems)
        if shared:
            ranked_sentences.append((len(shared), -s_idx, shared, sent))

    # Rank sentences by highest stem overlap with question + target_category (preserving order on ties)
    ranked_sentences.sort(reverse=True)

    candidates: list[dict[str, Any]] = []
    seen_num_strs: set[str] = set()

    for _, _, shared, sent in ranked_sentences:
        sent_nums = extract_numbers_in_text(sent, include_ordinals=True)
        unaccounted = sorted(
            (v for v in sent_nums if not _float_in_set(v, accounted_nums)),
            # Surface non-year quantities before bare 4-digit calendar years (1800..2099)
            key=lambda v: (1 if (v == int(v) and 1800 <= int(v) <= 2099) else 0, v),
        )
        added_from_sent = 0
        for val in unaccounted:
            v_str = format_numeric_value(val)
            if not v_str or v_str in seen_num_strs:
                continue
            seen_num_strs.add(v_str)
            snippet = sent if len(sent) <= 120 else sent[:117] + "..."
            candidates.append(
                {
                    "number": v_str,
                    "shared_stems": shared[:4],
                    "sentence_snippet": snippet,
                }
            )
            added_from_sent += 1
            if len(candidates) >= 4 or added_from_sent >= 2:
                break
        if len(candidates) >= 4:
            break

    if not candidates:
        return {
            "cover_unaccounted": False,
            "candidates": [],
            "diagnostic": "",
        }

    cand_desc = "; ".join(
        f"`{c['number']}` in \"{c['sentence_snippet']}\"" for c in candidates[:4]
    )
    return {
        "cover_unaccounted": True,
        "candidates": candidates,
        "diagnostic": f"[COVER_UNACCOUNTED] Unaccounted numbers in topic-matching sentences: {cand_desc}",
    }


def run_all_sensors(passage: str, question: str, raw_model_output: str) -> dict[str, Any]:
    """Run `(y_exec, y_ground, y_cover)` strictly from `(passage, question, raw_model_output)`."""
    ex = y_exec(passage, question, raw_model_output)
    gr = y_ground(passage, question, raw_model_output)
    cv = y_cover(passage, question, raw_model_output)
    return {
        "y_exec": ex,
        "y_ground": gr,
        "y_cover": cv,
        "any_alarm": bool(
            ex["exec_schema_err"] or gr["ground_unverified"] or cv["cover_unaccounted"]
        ),
    }
