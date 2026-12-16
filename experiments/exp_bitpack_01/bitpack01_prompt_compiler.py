#!/usr/bin/env python3
"""Blinded Cross-Model Prompt Compiler & Programmatic Format Validators for Exp BITPACK-01.

STRICT ZERO-LEAKAGE INVARIANT (Enforced by Gate A1):
Compiles `Arm A_WordyAmb` strictly from `(signature_and_imports, assigned_orchid_amb_req)`
and `Arm B_WordyClear` / `Arm C_DenseSpec` strictly from `(signature_and_imports, orchid_clear_req)`.
Never accesses reference implementations or hidden evaluation suites.
"""

from __future__ import annotations

import math
import re
from typing import Any

STANDARD_CODER_SYSTEM_PROMPT = (
    "Implement the Python function below according to the specification. "
    "Return your solution inside a ```python ... ``` block."
)

CODE_ONLY_ISOLATION_SYSTEM_PROMPT = (
    "Output ONLY raw Python code implementing the function below according to the specification, no prose."
)

_CODE_FENCE_RE = re.compile(r"```")
_DOCTEST_RE = re.compile(r">>>")
_ASSERT_STMT_RE = re.compile(r"(?:^|\s)assert\s+", re.MULTILINE)
_DEF_HEADER_RE = re.compile(r"(?:^|\n)\s*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")
_EXAMPLE_MARKER_RE = re.compile(
    r"(?:\bfor\s+example\s*:|\bexamples?\s*:|==>|\s=>\s|➞)",
    re.IGNORECASE,
)
_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_IDENT_DOT_RE = re.compile(r"(?<=[A-Za-z_])\.(?=[A-Za-z_])")
_ABBREV_RE = re.compile(r"\b(?:e\.g|i\.e|vs|etc|cf|approx)\.", re.IGNORECASE)


def count_words(text: str) -> int:
    return len([w for w in (text or "").strip().split() if w])


def count_grammatical_sentences(text: str) -> int:
    """Count grammatical sentences while ignoring numeric decimals (`0.5`) and attribute dots (`s.lower`)."""
    s = (text or "").strip()
    if not s:
        return 0
    # Multi-paragraph or bulleted lists violate single-sentence structure
    if "\n\n" in s or re.search(r"\n\s*[-*•]|\n\s*\d+[.)]\s+", s):
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        return max(2, len(lines))

    cleaned = " ".join(s.split())
    cleaned = cleaned.replace("...", "_")
    cleaned = _ABBREV_RE.sub("abbr", cleaned)
    cleaned = _DECIMAL_DOT_RE.sub("_", cleaned)
    cleaned = _IDENT_DOT_RE.sub("_", cleaned)
    # Strip quoted single-char punctuation literals like `'.'` or `"."`
    cleaned = re.sub(r"""['"][.!?]['"]""", "'punct'", cleaned)

    parts = [p.strip() for p in re.split(r"[.!?]+(?:\s+|$)", cleaned) if p.strip()]
    return max(1, len(parts))


def check_zero_code_and_examples(spec_text: str, entry_point: str = "") -> list[str]:
    """Return a list of violation strings if `spec_text` contains code blocks, doctests, or literal I/O examples."""
    violations: list[str] = []
    txt = (spec_text or "").strip()
    if not txt:
        return ["empty_text"]
    if _CODE_FENCE_RE.search(txt):
        violations.append("contains_code_fence")
    if _DOCTEST_RE.search(txt):
        violations.append("contains_doctest_arrows")
    if _ASSERT_STMT_RE.search(txt):
        violations.append("contains_assert_statement")
    if _DEF_HEADER_RE.search(txt):
        violations.append("contains_python_def_header")
    if _EXAMPLE_MARKER_RE.search(txt):
        violations.append("contains_explicit_example_block")
    if entry_point:
        call_lit_re = re.compile(
            rf"\b{re.escape(entry_point)}\s*\([^)]*['\"\d\[\{{][^)]*\)\s*(?:==|=|->|=>|➞)"
        )
        if call_lit_re.search(txt):
            violations.append("contains_entry_point_io_literal")
    return violations


def validate_wordy_prose(
    spec_text: str,
    entry_point: str = "",
    min_words: int = 130,
    max_words: int = 210,
) -> dict[str, Any]:
    """Programmatic validator for `Arm A_WordyAmb` and `Arm B_WordyClear` (`130-210` words, `0` code/doctests)."""
    txt = (spec_text or "").strip()
    wc = count_words(txt)
    violations = check_zero_code_and_examples(txt, entry_point=entry_point)
    if wc < min_words:
        violations.append(f"too_few_words:{wc}<{min_words}")
    if wc > max_words:
        violations.append(f"too_many_words:{wc}>{max_words}")
    return {
        "valid": len(violations) == 0,
        "word_count": wc,
        "sentence_count": count_grammatical_sentences(txt),
        "violations": violations,
    }


def _count_tokens(text: str, coder_tokenizer: Any) -> int:
    if coder_tokenizer is None:
        return max(1, len((text or "").split()))
    if callable(coder_tokenizer) and not hasattr(coder_tokenizer, "encode"):
        return int(coder_tokenizer(text))
    ids = coder_tokenizer.encode(text, add_special_tokens=False)
    return len(ids)


def validate_dense_spec(
    spec_text: str,
    arm_b_tokens: int,
    coder_tokenizer: Any,
    entry_point: str = "",
    max_words: int = 45,
    max_token_ratio: float = 0.35,
) -> dict[str, Any]:
    """Programmatic validator for `Arm C_DenseSpec` (strictly `1` sentence, `<=45` words, `<=35%` of `Arm B` tokens, `0` code)."""
    txt = (spec_text or "").strip()
    wc = count_words(txt)
    sc = count_grammatical_sentences(txt)
    l_tok = _count_tokens(txt, coder_tokenizer)
    max_allowed_tokens = max(1, int(math.floor(max_token_ratio * float(arm_b_tokens) + 1e-9)))

    violations = check_zero_code_and_examples(txt, entry_point=entry_point)
    if "\n" in txt:
        violations.append("multiline_not_single_sentence")
    if sc != 1:
        violations.append(f"sentence_count:{sc}!=1")
    if wc < 6:
        violations.append(f"too_few_words:{wc}<6")
    if wc > max_words:
        violations.append(f"too_many_words:{wc}>{max_words}")
    if l_tok > max_allowed_tokens:
        violations.append(f"token_budget_exceeded:{l_tok}>{max_allowed_tokens}(0.35*{arm_b_tokens})")

    return {
        "valid": len(violations) == 0,
        "word_count": wc,
        "sentence_count": sc,
        "L_tok": l_tok,
        "max_allowed_tokens": max_allowed_tokens,
        "token_ratio_vs_arm_b": round(l_tok / float(max(1, arm_b_tokens)), 4),
        "violations": violations,
    }


def sanitize_compiled_spec(raw_output: str, force_single_line: bool = False) -> str:
    """Strip conversational wrappers or markdown fences if a compiler model emits meta-prefixes."""
    txt = (raw_output or "").strip()
    # Remove common meta-prefixes if present
    txt = re.sub(
        r"^(?:Here is (?:the|your) [^\n:]+:|Specification:|Rewritten [^\n:]+:|Single-sentence spec(?:ification)?:)\s*",
        "",
        txt,
        flags=re.IGNORECASE,
    ).strip()
    if (txt.startswith('"') and txt.endswith('"')) or (txt.startswith("'") and txt.endswith("'")):
        if txt.count('"') == 2 or txt.count("'") == 2:
            txt = txt[1:-1].strip()
    # Strip backticks around code fences if any leaked so validator can inspect or repair cleanly
    txt = txt.replace("```python", "").replace("```", "").strip()
    if force_single_line:
        txt = " ".join(txt.split())
        if txt and txt[-1] not in ".!?":
            txt += "."
    return txt


def merge_into_single_sentence_fallback(text: str, max_words: int = 42) -> str:
    """Deterministic structural repair if a 3rd LLM retry still left an internal sentence break in `Arm C`."""
    s = " ".join((text or "").strip().split())
    # Temporarily protect decimal dots (`0.5`) and attribute dots (`x.y`)
    s = _DECIMAL_DOT_RE.sub("<DEC_DOT>", s)
    s = _IDENT_DOT_RE.sub("<ID_DOT>", s)
    s = s.rstrip(".!?").strip()
    # Replace internal sentence-ending punctuation with semicolons + lowercase transition
    parts = [p.strip() for p in re.split(r"[.!?]+\s+", s) if p.strip()]
    if len(parts) > 1:
        rejoined = [parts[0]]
        for p in parts[1:]:
            rejoined.append(p[0].lower() + p[1:] if len(p) > 1 and not p[:2].isupper() else p)
        s = "; ".join(rejoined)
    s = s.replace("<DEC_DOT>", ".").replace("<ID_DOT>", ".")
    words = s.split()
    if len(words) > max_words:
        s = " ".join(words[:max_words]).rstrip(",;:")
    if s and s[-1] not in ".":
        s = s.rstrip(".!?,;:") + "."
    return s


def build_arm_a_compiler_prompt(signature_and_imports: str, assigned_orchid_amb_req: str) -> str:
    """Blinded `Arm A_WordyAmb` compiler prompt (receives ONLY `assigned_orchid_amb_req`, NEVER `orchid_clear_req`)."""
    return (
        "You are writing a realistic, verbose product-manager feature request (`155` to `185` words, strictly between `130` and `210` words) "
        "for a software engineer implementing the Python function signature below.\n\n"
        "CRITICAL RULES:\n"
        "1. Base your request ONLY on the Source Requirement below. Preserve its EXACT ambiguity, vagueness, or underspecified wording—"
        "do NOT guess, invent, or resolve missing edge cases, tie-breakers, thresholds, or types.\n"
        "2. Write natural, conversational stakeholder prose (background motivation, workflow context, and polite framing around the requirement) "
        "totalling `155` to `185` words (`130`–`210` words strict bounds).\n"
        "3. Output ZERO code blocks, ZERO `def` headers, ZERO `>>>` doctests, ZERO `assert` statements, and ZERO concrete input-output examples "
        "(do not write `For example:` or `Examples:`).\n"
        "4. Output ONLY the prose paragraphs themselves, with no title or preamble.\n\n"
        f"Function Signature:\n{signature_and_imports}\n\n"
        f"Source Requirement:\n{assigned_orchid_amb_req}\n"
    )


def build_arm_b_compiler_prompt(signature_and_imports: str, orchid_clear_req: str) -> str:
    """Blinded `Arm B_WordyClear` compiler prompt (verbose lossless stakeholder prose, `130-210` words)."""
    return (
        "You are writing a realistic, verbose product-manager feature request (`155` to `185` words, strictly between `130` and `210` words) "
        "for a software engineer implementing the Python function signature below.\n\n"
        "CRITICAL RULES:\n"
        "1. Preserve `100%` of the logical constraints, data types, mathematical formulas/recurrences, ordering/tie-breaking rules, "
        "and empty/boundary return conditions stated in the Clear Requirement below—lose ZERO technical detail.\n"
        "2. Embed those exact rules inside natural, conversational stakeholder prose (team context, service integration motivation, and polite framing) "
        "matching a `155` to `185` word count (`130`–`210` words strict bounds).\n"
        "3. Output ZERO code blocks, ZERO `def` headers, ZERO `>>>` doctests, ZERO `assert` statements, and ZERO concrete input-output examples "
        "(do not write `For example:` or `Examples:`).\n"
        "4. Output ONLY the prose paragraphs themselves, with no title or preamble.\n\n"
        f"Function Signature:\n{signature_and_imports}\n\n"
        f"Clear Requirement:\n{orchid_clear_req}\n"
    )


def build_arm_c_compiler_prompt(
    signature_and_imports: str,
    orchid_clear_req: str,
    max_words: int = 38,
    max_tokens_hint: int = 55,
) -> str:
    """Blinded `Arm C_DenseSpec` compiler prompt (single-sentence high-density engineering-primitive spec)."""
    return (
        "Compress `100%` of the Clear Requirement below for the given Python function signature into "
        f"STRICTLY ONE grammatical sentence of `16` to `{max_words}` words (at most `45` words and `<= {max_tokens_hint}` tokens).\n\n"
        "CRITICAL RULES:\n"
        "1. Losslessly preserve EVERY logical predicate, type/domain rule, mathematical recurrence/base case, ordering/tie-break invariant, "
        "and empty/boundary return contract from the Clear Requirement.\n"
        "2. Use high-density software-engineering and mathematical primitives (exact set/sequence/string operators, quantifiers, "
        "monotonicity/lexicographic keys, and explicit fallback return values), eliminating all conversational filler.\n"
        "3. Write STRICTLY ONE single-line grammatical sentence ending with a single period `.` (NO internal periods, NO bullet points, NO newlines).\n"
        "4. Output ZERO code blocks, ZERO `def` headers, ZERO `>>>` doctests, ZERO `assert` statements, and ZERO concrete input-output examples.\n"
        "5. Output ONLY that single sentence.\n\n"
        f"Function Signature:\n{signature_and_imports}\n\n"
        f"Clear Requirement:\n{orchid_clear_req}\n"
    )


def build_retry_compiler_prompt(base_prompt: str, previous_draft: str, violations: list[str]) -> str:
    return (
        f"{base_prompt}\n"
        f"PREVIOUS DRAFT FAILED VALIDATION WITH ERRORS: {', '.join(violations)}.\n"
        f"Previous draft:\n{previous_draft}\n\n"
        "Rewrite now fixing every validation error above while obeying all rules. Output ONLY the corrected specification text."
    )


def format_coder_prefix_before_spec(signature_and_imports: str) -> str:
    """Invariant signature header preceding `spec_text` so `P_coder(spec_t | signature, spec_<t)` slices cleanly."""
    return f"Function Signature:\n```python\n{signature_and_imports.strip()}\n```\n\nSpecification:\n"


def format_user_coder_prompt(spec_text: str, signature_and_imports: str) -> str:
    """Format the user-turn payload evaluated for conditional `L_tok`, `I_bits`, `h_tok`, and coder generation."""
    return format_coder_prefix_before_spec(signature_and_imports) + spec_text.strip()


def build_coder_chat_messages(
    spec_text: str,
    signature_and_imports: str,
    code_only_isolation: bool = False,
) -> list[dict[str, str]]:
    sys_msg = CODE_ONLY_ISOLATION_SYSTEM_PROMPT if code_only_isolation else STANDARD_CODER_SYSTEM_PROMPT
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": format_user_coder_prompt(spec_text, signature_and_imports)},
    ]
