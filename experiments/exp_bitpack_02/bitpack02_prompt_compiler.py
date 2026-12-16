#!/usr/bin/env python3
"""Blinded Cross-Model Prompt Compiler & Schema Validators for Exp BITPACK-02.

STRICT ZERO-LEAKAGE INVARIANT (Enforced by Gate A1):
Compiles `Arm D_CADSlot` (Orthogonal 5-Slot CAD Flange Specification) and
`Arm C2_Prose50` (Rate-Matched 2-3 Sentence Technical Prose Control) strictly from
`(signature_and_imports, orchid_clear_req)`.
Never accesses reference implementations, doctests, or hidden evaluation suites.
"""

from __future__ import annotations

import re
from typing import Any

STANDARD_CODER_SYSTEM_PROMPT = (
    "Implement the Python function below according to the specification. "
    "Return your solution inside a ```python ... ``` block."
)

CODE_ONLY_ISOLATION_SYSTEM_PROMPT = (
    "Output ONLY raw Python code implementing the function below according to the specification, no prose."
)

CAD_SLOT_KEYS: tuple[str, ...] = ("OP", "FORMAT_DOM", "TIE_ORDER", "EDGE", "BOUND")

_CODE_FENCE_RE = re.compile(r"```")
_DOCTEST_RE = re.compile(r">>>")
_ASSERT_STMT_RE = re.compile(r"(?:^|\s)assert\s+", re.MULTILINE)
_DEF_HEADER_RE = re.compile(r"(?:^|\n)\s*def\s+[A-Za-z_][A-Za-z0-9_]*\s*\(")
_EXAMPLE_MARKER_RE = re.compile(
    r"(?:\bfor\s+example\s*:|\bexamples?\s*:|==>|\s=>\s|➞)",
    re.IGNORECASE,
)
_SLOT_TAG_ANYWHERE_RE = re.compile(
    r"(?:^|\s)(?:OP|FORMAT_DOM|TIE_ORDER|EDGE|BOUND)\s*:",
    re.MULTILINE,
)
_BULLET_LINE_RE = re.compile(r"(?:^|\n)\s*(?:[-*•]|\d+[.)])\s+")
_DECIMAL_DOT_RE = re.compile(r"(?<=\d)\.(?=\d)")
_IDENT_DOT_RE = re.compile(r"(?<=[A-Za-z_])\.(?=[A-Za-z_])")
_ABBREV_RE = re.compile(r"\b(?:e\.g|i\.e|vs|etc|cf|approx)\.", re.IGNORECASE)


def count_words(text: str) -> int:
    return len([w for w in (text or "").strip().split() if w])


def _count_tokens(text: str, coder_tokenizer: Any) -> int:
    if coder_tokenizer is None:
        return max(1, len((text or "").split()))
    if callable(coder_tokenizer) and not hasattr(coder_tokenizer, "encode"):
        return int(coder_tokenizer(text))
    return len(coder_tokenizer.encode(text, add_special_tokens=False))


def count_grammatical_sentences(text: str) -> int:
    """Count grammatical sentences while ignoring numeric decimals (`0.5`), attribute dots (`s.lower`), and quoted punctuation."""
    s = (text or "").strip()
    if not s:
        return 0
    if "\n\n" in s or _BULLET_LINE_RE.search(s):
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        return max(2, len(lines))

    cleaned = " ".join(s.split())
    cleaned = cleaned.replace("...", "_")
    cleaned = _ABBREV_RE.sub("abbr", cleaned)
    cleaned = _DECIMAL_DOT_RE.sub("_", cleaned)
    cleaned = _IDENT_DOT_RE.sub("_", cleaned)
    cleaned = re.sub(r"""['"][.!?]+['"]""", "'punct'", cleaned)

    parts = [p.strip() for p in re.split(r"[.!?]+(?:\s+|$)", cleaned) if p.strip()]
    return max(1, len(parts))


def check_zero_code_and_examples(spec_text: str, entry_point: str = "") -> list[str]:
    """Return violation strings if `spec_text` contains code blocks, doctests, assertions, or concrete I/O examples."""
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


def validate_cad_slot_spec(
    spec_text: str,
    coder_tokenizer: Any,
    entry_point: str = "",
    arm_b_tokens: int | None = None,
    min_tokens: int = 28,
    max_tokens: int = 78,
) -> dict[str, Any]:
    """Programmatic validator for `Arm D_CADSlot` (exact 5 ordered single-line CAD slots, `0` code/examples, `28 <= L_tok <= 78`)."""
    txt = (spec_text or "").strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    l_tok = _count_tokens(txt, coder_tokenizer)
    wc = count_words(txt)

    violations = check_zero_code_and_examples(txt, entry_point=entry_point)

    if len(lines) != 5:
        violations.append(f"line_count:{len(lines)}!=5")

    parsed_slots: dict[str, str] = {}
    observed_keys: list[str] = []
    for ln in lines:
        if ":" not in ln:
            violations.append(f"missing_colon_in_line:{ln[:24]}")
            continue
        k_raw, val_raw = ln.split(":", 1)
        k = k_raw.strip()
        v = val_raw.strip()
        observed_keys.append(k)
        if not v:
            violations.append(f"empty_slot_value:{k}")
        parsed_slots[k] = v

    if tuple(observed_keys) != CAD_SLOT_KEYS:
        violations.append(f"slot_keys_order:{observed_keys}!={list(CAD_SLOT_KEYS)}")
    if parsed_slots.get("OP", "").upper() == "NONE":
        violations.append("op_slot_cannot_be_NONE")

    if l_tok < min_tokens:
        violations.append(f"too_few_tokens:{l_tok}<{min_tokens}")
    if l_tok > max_tokens:
        violations.append(f"too_many_tokens:{l_tok}>{max_tokens}")

    non_none_slots = sum(
        1 for k in CAD_SLOT_KEYS if parsed_slots.get(k, "NONE").upper() != "NONE"
    )
    ratio_vs_b = (
        round(l_tok / float(max(1, arm_b_tokens)), 4) if arm_b_tokens is not None else None
    )

    return {
        "valid": len(violations) == 0,
        "L_tok": l_tok,
        "word_count": wc,
        "line_count": len(lines),
        "observed_keys": observed_keys,
        "non_none_slot_count": non_none_slots,
        "parsed_slots": parsed_slots,
        "token_ratio_vs_arm_b": ratio_vs_b,
        "violations": violations,
    }


def validate_prose50_spec(
    spec_text: str,
    coder_tokenizer: Any,
    entry_point: str = "",
    arm_b_tokens: int | None = None,
    min_tokens: int = 28,
    max_tokens: int = 78,
) -> dict[str, Any]:
    """Programmatic validator for `Arm C2_Prose50` (`2-3` technical prose sentences, `0` slot headers/bullets/code, `28 <= L_tok <= 78`)."""
    txt = (spec_text or "").strip()
    l_tok = _count_tokens(txt, coder_tokenizer)
    wc = count_words(txt)
    sc = count_grammatical_sentences(txt)

    violations = check_zero_code_and_examples(txt, entry_point=entry_point)

    if "\n" in txt:
        violations.append("multiline_not_single_paragraph_prose")
    if _SLOT_TAG_ANYWHERE_RE.search(txt):
        violations.append("contains_cad_slot_header")
    if _BULLET_LINE_RE.search(txt) or re.match(r"^\s*(?:[-*•]|\d+[.)])\s+", txt):
        violations.append("contains_bullet_or_numbered_list")
    if sc not in (2, 3):
        violations.append(f"sentence_count:{sc}_not_in_2_3")
    if l_tok < min_tokens:
        violations.append(f"too_few_tokens:{l_tok}<{min_tokens}")
    if l_tok > max_tokens:
        violations.append(f"too_many_tokens:{l_tok}>{max_tokens}")

    ratio_vs_b = (
        round(l_tok / float(max(1, arm_b_tokens)), 4) if arm_b_tokens is not None else None
    )

    return {
        "valid": len(violations) == 0,
        "L_tok": l_tok,
        "word_count": wc,
        "sentence_count": sc,
        "token_ratio_vs_arm_b": ratio_vs_b,
        "violations": violations,
    }


def sanitize_cad_slot_output(raw_output: str) -> str:
    """Clean LLM conversational preambles or markdown wrappers around the 5-slot CAD block."""
    txt = (raw_output or "").strip()
    txt = txt.replace("```text", "").replace("```yaml", "").replace("```", "").strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]

    # Extract starting at `OP:` if model emitted a 1-line preamble
    extracted: list[str] = []
    started = False
    for ln in lines:
        cleaned_ln = re.sub(r"^[-*•]\s*", "", ln)
        cleaned_ln = re.sub(r"^\*\*(OP|FORMAT_DOM|TIE_ORDER|EDGE|BOUND)\*\*\s*:", r"\1:", cleaned_ln)
        cleaned_ln = re.sub(r"^\*\*(OP|FORMAT_DOM|TIE_ORDER|EDGE|BOUND):\*\*", r"\1:", cleaned_ln)
        if cleaned_ln.startswith("OP:"):
            started = True
        if started:
            # Remove concrete example clauses if model appended `; e.g., ...` or `For example...`
            cleaned_ln = re.split(r"\b(?:for\s+example\s*:|examples?\s*:)", cleaned_ln, flags=re.IGNORECASE)[0].strip()
            extracted.append(cleaned_ln)
            if cleaned_ln.startswith("BOUND:"):
                break
    if extracted:
        return "\n".join(extracted)
    return "\n".join(lines)


def sanitize_prose50_output(raw_output: str) -> str:
    """Clean LLM wrappers and collapse internal whitespace into a single 2-3 sentence prose paragraph."""
    txt = (raw_output or "").strip()
    txt = re.sub(
        r"^(?:Here is (?:the|your) [^\n:]+:|Specification:|Technical specification:|Concise specification:)\s*",
        "",
        txt,
        flags=re.IGNORECASE,
    ).strip()
    txt = txt.replace("```python", "").replace("```text", "").replace("```", "").strip()
    if (txt.startswith('"') and txt.endswith('"')) or (txt.startswith("'") and txt.endswith("'")):
        if txt.count('"') == 2 or txt.count("'") == 2:
            txt = txt[1:-1].strip()
    # Strip leading bullet markers if model emitted 2-3 bulleted sentences
    lines = [re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", ln.strip()) for ln in txt.splitlines() if ln.strip()]
    joined = " ".join(lines)
    joined = re.split(r"\b(?:for\s+example\s*:|examples?\s*:)", joined, flags=re.IGNORECASE)[0].strip()
    joined = " ".join(joined.split())
    if joined and joined[-1] not in ".!?":
        joined += "."
    return joined


def repair_cad_slot_fallback(
    draft_text: str,
    orchid_clear_req: str,
    coder_tokenizer: Any,
    entry_point: str = "",
    min_tokens: int = 28,
    max_tokens: int = 78,
) -> str:
    """Deterministic structural normalizer used ONLY if 2 LLM retries still leave minor formatting or token-bound drift."""
    cleaned = sanitize_cad_slot_output(draft_text)
    slot_map: dict[str, str] = {k: "NONE" for k in CAD_SLOT_KEYS}
    current_key: str | None = None
    for ln in cleaned.splitlines():
        matched_key = None
        for k in CAD_SLOT_KEYS:
            if re.match(rf"^{k}\s*:", ln, flags=re.IGNORECASE):
                matched_key = k
                val = ln.split(":", 1)[1].strip()
                slot_map[k] = val if val else "NONE"
                current_key = k
                break
        if matched_key is None and current_key is not None and ln.strip():
            slot_map[current_key] = (slot_map[current_key] + " " + ln.strip()).strip()

    if slot_map["OP"].upper() == "NONE" or not slot_map["OP"].strip():
        fallback_op = " ".join(orchid_clear_req.strip().split())
        fallback_op = re.split(r"\b(?:for\s+example\s*:|examples?\s*:)", fallback_op, flags=re.IGNORECASE)[0].strip()
        slot_map["OP"] = fallback_op or f"Compute the required output for {entry_point or 'the input arguments'}."

    # Strip any accidental doctests/assertions/entry_point literal I/O from values
    for k in CAD_SLOT_KEYS:
        v = slot_map[k].replace("```", "").replace(">>>", "")
        v = re.sub(r"\bassert\s+", "", v)
        if entry_point:
            v = re.sub(
                rf"\b{re.escape(entry_point)}\s*\([^)]*['\"\d\[\{{][^)]*\)\s*(?:==|=|->|=>|➞)[^.;,]*",
                "",
                v,
            ).strip()
        slot_map[k] = v if v else ("Compute required result." if k == "OP" else "NONE")

    def _assemble() -> str:
        return "\n".join(f"{k}: {slot_map[k]}" for k in CAD_SLOT_KEYS)

    # If under min_tokens (e.g., ultra-short tasks like `strlen` or `add`), expand `FORMAT_DOM` faithfully
    if _count_tokens(_assemble(), coder_tokenizer) < min_tokens:
        if slot_map["FORMAT_DOM"].upper() == "NONE":
            slot_map["FORMAT_DOM"] = "Accept valid input arguments matching the declared Python function signature."
    if _count_tokens(_assemble(), coder_tokenizer) < min_tokens:
        if slot_map["EDGE"].upper() == "NONE":
            slot_map["EDGE"] = "Handle boundary and base-case inputs strictly per OP definition."

    # If over max_tokens, trim longest non-NONE slots word-by-word starting from non-OP slots, then OP if needed
    trim_order = ("BOUND", "FORMAT_DOM", "EDGE", "TIE_ORDER", "OP")
    guard = 0
    while _count_tokens(_assemble(), coder_tokenizer) > max_tokens and guard < 120:
        guard += 1
        # Pick longest slot in trim_order that still has > 5 words (or > 8 words for OP)
        picked = None
        best_len = 0
        for k in trim_order:
            words = slot_map[k].split()
            floor_w = 10 if k == "OP" else 4
            if slot_map[k].upper() != "NONE" and len(words) > floor_w and len(words) > best_len:
                picked = k
                best_len = len(words)
        if picked is None:
            words_op = slot_map["OP"].split()
            if len(words_op) > 5:
                slot_map["OP"] = " ".join(words_op[:-1]).rstrip(",;:") + "."
            else:
                break
        else:
            w = slot_map[picked].split()[:-1]
            slot_map[picked] = " ".join(w).rstrip(",;:") + "."

    return _assemble()


def repair_prose50_fallback(
    draft_text: str,
    orchid_clear_req: str,
    coder_tokenizer: Any,
    entry_point: str = "",
    min_tokens: int = 28,
    max_tokens: int = 78,
) -> str:
    """Deterministic structural normalizer ensuring `2-3` clean prose sentences within `[28, 78]` tokens."""
    txt = sanitize_prose50_output(draft_text)
    if not txt:
        txt = sanitize_prose50_output(orchid_clear_req)
    # Remove any leaked CAD slot headers
    txt = re.sub(r"\b(?:OP|FORMAT_DOM|TIE_ORDER|EDGE|BOUND)\s*:\s*", "", txt)
    txt = txt.replace(">>>", "").replace("```", "")
    txt = re.sub(r"\bassert\s+", "", txt)
    if entry_point:
        txt = re.sub(
            rf"\b{re.escape(entry_point)}\s*\([^)]*['\"\d\[\{{][^)]*\)\s*(?:==|=|->|=>|➞)[^.;]*",
            "",
            txt,
        ).strip()
    txt = " ".join(txt.split())

    # Split into sentences safely
    prot = txt.replace("...", "<ELL>")
    prot = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), prot)
    prot = _DECIMAL_DOT_RE.sub("<DEC>", prot)
    prot = _IDENT_DOT_RE.sub("<ID>", prot)
    prot = re.sub(r"""(['"])([.!?]+)(['"])""", r"\1<QP>\3", prot)
    raw_sents = [s.strip() for s in re.split(r"[.!?]+(?:\s+|$)", prot) if s.strip()]

    def _restore(s: str) -> str:
        out = (
            s.replace("<ELL>", "...")
            .replace("<DOT>", ".")
            .replace("<DEC>", ".")
            .replace("<ID>", ".")
            .replace("<QP>", ".")
        )
        out = out.strip().rstrip(".!?,;:")
        return out + "." if out else ""

    sents = [_restore(s) for s in raw_sents if _restore(s)]
    if not sents:
        sents = [f"Compute and return the required result for `{entry_point or 'the function'}` per the specification."]

    # Ensure 2 or 3 sentences
    if len(sents) == 1:
        # Split on `; ` if present, otherwise add faithful contract sentence
        if "; " in sents[0]:
            parts = [p.strip().rstrip(".") + "." for p in sents[0].split("; ", 1) if p.strip()]
            if len(parts) == 2:
                sents = parts
        if len(sents) == 1:
            sents.append("Preserve all input domain types and boundary return conditions required by the signature.")
    elif len(sents) > 3:
        merged_tail = "; ".join(s.rstrip(".") for s in sents[2:]) + "."
        sents = [sents[0], sents[1], merged_tail]

    def _join() -> str:
        return " ".join(sents)

    if _count_tokens(_join(), coder_tokenizer) < min_tokens:
        if len(sents) == 2:
            sents.append(
                "Ensure deterministic handling of boundary inputs and return the exact output type declared in the function signature."
            )
        else:
            sents[-1] = (
                sents[-1].rstrip(".")
                + " while strictly respecting all boundary cases and declared signature types."
            )

    guard = 0
    while _count_tokens(_join(), coder_tokenizer) > max_tokens and guard < 120:
        guard += 1
        # Trim word from longest sentence keeping >= 4 words per sentence
        longest_i = max(range(len(sents)), key=lambda idx: len(sents[idx].split()))
        words = sents[longest_i].rstrip(".").split()
        if len(words) <= 4:
            if len(sents) == 3:
                # Merge last two short sentences into one
                sents = [sents[0], sents[1].rstrip(".") + "; " + sents[2]]
                continue
            break
        sents[longest_i] = " ".join(words[:-1]).rstrip(",;:") + "."

    return _join()


def build_arm_d_cadslot_compiler_prompt(
    signature_and_imports: str,
    orchid_clear_req: str,
    target_min_tok: int = 36,
    target_max_tok: int = 66,
) -> str:
    """Blinded `Arm D_CADSlot` compiler prompt (5 orthogonal single-line CAD flange slots, `0` code/examples)."""
    return (
        "Compile `100%` of the Clear Requirement below for the Python function signature into STRICTLY "
        f"5 single-line orthogonal engineering-primitive slots totalling `{target_min_tok}` to `{target_max_tok}` tokens "
        "(strictly between `28` and `78` tokens total).\n\n"
        "EXACT 5-LINE OUTPUT SCHEMA (output these exact 5 keys in this exact order, one single line per key):\n"
        "OP: <exact mathematical/algorithmic input-to-output mapping & core predicate>\n"
        "FORMAT_DOM: <input domain, string/delimiter format, case/sign/type invariants | NONE>\n"
        "TIE_ORDER: <output ordering, arrival-index stability vs. lexicographical/numeric order, or equality tie-break rule | NONE>\n"
        "EDGE: <empty, zero, negative, singleton, or no-match boundary return contract | NONE>\n"
        "BOUND: <asymptotic time/space efficiency constraint if required | NONE>\n\n"
        "CRITICAL FIDELITY & ANTI-HALLUCINATION RULES:\n"
        "1. Losslessly preserve EVERY logical predicate, mapping threshold, string/delimiter format, tie-break rule "
        "(carefully distinguish arrival-order 'first in input' vs. lexicographical order, and `<=` vs. `<`), "
        "empty/boundary return value, and efficiency requirement ('efficiently' -> iterative/O(n) in BOUND).\n"
        "2. Write `NONE` whenever a slot has no explicit or logically entailed constraint in the Clear Requirement—NEVER invent unstated rules (`OP` must never be `NONE`).\n"
        "3. Output ZERO code blocks, ZERO `def` headers, ZERO `>>>` doctests, ZERO `assert` statements, and ZERO concrete input-output examples (no `For example:` or `Examples:`).\n"
        "4. Output ONLY the 5 lines starting with `OP:` and ending with `BOUND:`, with no preamble or extra lines.\n\n"
        f"Function Signature:\n{signature_and_imports}\n\n"
        f"Clear Requirement:\n{orchid_clear_req}\n"
    )


def build_arm_c2_prose50_compiler_prompt(
    signature_and_imports: str,
    orchid_clear_req: str,
    target_tokens: int = 50,
) -> str:
    """Blinded `Arm C2_Prose50` compiler prompt (rate-matched 2-3 technical prose sentences, `0` slot tags/bullets/code)."""
    low_t = max(30, target_tokens - 7)
    high_t = min(74, target_tokens + 7)
    return (
        "Compile `100%` of the Clear Requirement below for the Python function signature into "
        f"STRICTLY `2` or `3` concise technical prose sentences on a single paragraph totalling `{low_t}` to `{high_t}` tokens "
        "(strictly between `28` and `78` tokens).\n\n"
        "CRITICAL FIDELITY & FORMAT RULES:\n"
        "1. Losslessly preserve EVERY logical predicate, mapping threshold, string/delimiter format, ordering/tie-break rule "
        "(carefully preserve arrival-order 'first in input' vs. lexicographical order, and `<=` vs. `<`), "
        "empty/boundary return contract, and efficiency requirement ('efficiently') stated in the Clear Requirement.\n"
        "2. Write natural, dense technical prose in STRICTLY `2` or `3` grammatical sentences on one single line "
        "(NO slot headers like `OP:` or `EDGE:`, NO bullet points, NO numbered lists, NO line breaks).\n"
        "3. Output ZERO code blocks, ZERO `def` headers, ZERO `>>>` doctests, ZERO `assert` statements, and ZERO concrete input-output examples (no `For example:` or `Examples:`).\n"
        "4. Output ONLY the `2` or `3` prose sentences, with no title or preamble.\n\n"
        f"Function Signature:\n{signature_and_imports}\n\n"
        f"Clear Requirement:\n{orchid_clear_req}\n"
    )


def build_retry_compiler_prompt(base_prompt: str, previous_draft: str, violations: list[str]) -> str:
    return (
        f"{base_prompt}\n"
        f"PREVIOUS DRAFT FAILED VALIDATION WITH ERRORS: {', '.join(violations)}.\n"
        f"Previous draft:\n{previous_draft}\n\n"
        "Rewrite now fixing every validation error above while preserving 100% of the Clear Requirement constraints. "
        "Output ONLY the corrected specification."
    )


def format_coder_prefix_before_spec(signature_and_imports: str) -> str:
    """Invariant signature header preceding `spec_text` (100% identical to Exp BITPACK-01)."""
    return f"Function Signature:\n```python\n{signature_and_imports.strip()}\n```\n\nSpecification:\n"


def format_user_coder_prompt(spec_text: str, signature_and_imports: str) -> str:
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
