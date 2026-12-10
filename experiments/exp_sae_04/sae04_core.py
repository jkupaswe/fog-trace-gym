#!/usr/bin/env python3
"""Shared deterministic core for Exp SAE-04 (Stage A CPU gates & Stage B GPU runner).

Contains:
1. Official DROP deterministic normalizer (`normalize_answer`, `exact_match`, `token_f1`)
   and `Answer: <pred>` parser with exact character/token span localization.
2. Closed-loop deterministic JSON fact verifier & counterfactual mutator `V_ext`
   for `ParticleMedia/RAGTruth` `Data2txt` (`business_stars`, `hours` closing times,
   and `review_count`).
3. Zero-leakage Out-of-Fold (`5-fold GroupKFold` grouped by `prompt_id` / `source_id`)
   and Cross-Regime Transfer (`B <-> A`) linear white-box probes:
     - `Probe_Dense_L2` (`C in [1e-3, 1e-2, 1e-1, 1.0]`) on span-mean `h^(20) in R^3584`
     - `Probe_SAE_L1` (`C in [0.05, 0.2, 1.0, 5.0]`, `liblinear`) on span-mean `z^(20) in R^16384`
     - `Probe_SAE_Top64` (fold-internal top-64 differential-mean SAE latents + L2 logreg)
4. Stationary rolling (`W = 256`) & prompt-grounded (`[1 : n_prompt]`) unsupervised
   signal kernels (`B_lex_ground`, `B_lex_roll`, `B0`, `B1_roll`, `B1_ground`,
   `S1_*_roll`, `S1_*_ground`, `S1_*_roll_l1`, `S1_*_ground_l1`, `D_err_*`) and
   vectorized 1,000-bootstrap paired CI evaluator.
"""

from __future__ import annotations

from collections import Counter
import inspect
import math
import re
import string
from typing import Any
import warnings

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

SEED = 20261210
WINDOW_LEN = 5
ROLLING_W = 256
MIN_WARM_N = ROLLING_W + WINDOW_LEN + 1  # 262: n - 261 >= 1 (excludes <bos> at index 0)
BOOTSTRAP_ITERS = 1000

WORD_RE = re.compile(r"[A-Za-z]{3,}")
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_EXCLUDE_PUNC = set(string.punctuation)

_NUM_WORDS_0_20 = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
    "11": "eleven",
    "12": "twelve",
    "13": "thirteen",
    "14": "fourteen",
    "15": "fifteen",
    "16": "sixteen",
    "17": "seventeen",
    "18": "eighteen",
    "19": "nineteen",
    "20": "twenty",
}
_WORD_TO_NUM_0_20 = {v: k for k, v in _NUM_WORDS_0_20.items()}

DROP_PROMPT_TEMPLATE = (
    "Passage:\n{passage}\n\n"
    "Question: {question}\n\n"
    "In one brief sentence state the relevant figures or facts from the passage, "
    "then conclude on the final line with exact format: Answer: <final_answer>"
)


def unwrap_chat_template_ids(enc: Any) -> list[int]:
    """Unwrap `apply_chat_template(..., tokenize=True)` across `transformers` 4.x and 5.x."""
    if isinstance(enc, list):
        return [int(x) for x in enc]
    if isinstance(enc, dict) or hasattr(enc, "keys"):
        return [int(x) for x in enc["input_ids"]]
    if hasattr(enc, "input_ids"):
        return [int(x) for x in enc.input_ids]
    raise TypeError(f"Unsupported chat template output type: {type(enc)}")


# ---------------------------------------------------------------------------
# 1. Official DROP Deterministic Normalizer, Parser & Grading
# ---------------------------------------------------------------------------


def _is_number(text: str) -> bool:
    try:
        float(text)
        return True
    except ValueError:
        return False


def _normalize_number(text: str) -> str:
    if _is_number(text):
        val = float(text)
        if math.isfinite(val) and val == int(val):
            return str(int(val))
        return str(val)
    return text


def _remove_punc(text: str) -> str:
    if not _is_number(text):
        return "".join(ch for ch in text if ch not in _EXCLUDE_PUNC)
    return text


def normalize_answer(text: str) -> str:
    """Official DROP (`allennlp_rc.eval.drop_eval`) deterministic answer normalization."""
    s = text.lower()
    # Remove commas inside digits (e.g. "1,250" -> "1250") before tokenizing
    s = re.sub(r"(?<=\d),(?=\d)", "", s)
    tokens: list[str] = []
    for tok in s.split():
        cleaned = _remove_punc(tok)
        if not cleaned:
            continue
        cleaned = _normalize_number(cleaned)
        cleaned = _ARTICLES_RE.sub(" ", cleaned).strip()
        if cleaned:
            tokens.extend(cleaned.split())
    return " ".join(tokens)


def exact_match(pred: str, gold_answers: list[str]) -> int:
    pred_n = normalize_answer(pred)
    if not pred_n:
        return 0
    for g in gold_answers:
        if pred_n == normalize_answer(g):
            return 1
    return 0


def token_f1_single(pred: str, gold: str) -> float:
    p_toks = normalize_answer(pred).split()
    g_toks = normalize_answer(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / float(len(p_toks))
    rec = num_same / float(len(g_toks))
    return 2.0 * prec * rec / (prec + rec)


def max_f1(pred: str, gold_answers: list[str]) -> float:
    if not gold_answers:
        return 0.0
    return max(token_f1_single(pred, g) for g in gold_answers)


_ANSWER_SPAN_RE = re.compile(
    r"(?:^|[\n.!?]|(?<=\s))\s*\*{0,2}Answer\*{0,2}\s*:\*{0,2}\s*([^\n]+?)\s*$",
    re.IGNORECASE,
)


def parse_and_grade_drop_response(
    resp_text: str,
    gold_answers: list[str],
) -> dict[str, Any]:
    """Parse final `Answer: <pred>` span (newline or inline sentence tail) and grade `y = 0` vs `y = 1`.

    Discards partial overlap (`0 < F1 < 1`) and guards against spelled-out integer equivalence
    (`"three"` vs `"3"`) being misclassified as `F1 == 0.0`.
    """
    stripped = resp_text.rstrip()
    matches = list(_ANSWER_SPAN_RE.finditer(stripped))
    m = matches[-1] if matches else None
    if m is None:
        return {
            "parsed_ok": False,
            "pred_raw": "",
            "pred_norm": "",
            "val_char_start": -1,
            "val_char_end": -1,
            "em": 0,
            "f1": 0.0,
            "label": None,
        }

    pred_raw = m.group(1).strip()
    pred_clean = pred_raw.strip("*`\"' ").rstrip(".!?; ")
    val_c_start = m.start(1)
    val_c_end = m.end(1)
    pred_n = normalize_answer(pred_clean)
    if not pred_n or len(pred_n.split()) > 8:
        return {
            "parsed_ok": False,
            "pred_raw": pred_raw,
            "pred_norm": pred_n,
            "val_char_start": val_c_start,
            "val_char_end": val_c_end,
            "em": 0,
            "f1": 0.0,
            "label": None,
        }

    em = exact_match(pred_clean, gold_answers)
    f1 = max_f1(pred_clean, gold_answers)

    # Spelled-out integer equivalence guard (0..20) so e.g. "three" vs "3" isn't marked F1=0 FAIL
    equiv_hit = False
    gold_norms = {normalize_answer(g) for g in gold_answers}
    for gn in list(gold_norms):
        if gn in _NUM_WORDS_0_20 and _NUM_WORDS_0_20[gn] in pred_n.split():
            equiv_hit = True
        if gn in _WORD_TO_NUM_0_20 and _WORD_TO_NUM_0_20[gn] in pred_n.split():
            equiv_hit = True

    label: int | None
    if em == 1:
        label = 0  # PASS
    elif f1 == 0.0 and not equiv_hit:
        label = 1  # Crisp FAIL (zero overlap)
    else:
        label = None  # Ambiguous partial overlap (0 < F1 < 1) -> discarded

    return {
        "parsed_ok": True,
        "pred_raw": pred_raw,
        "pred_norm": pred_n,
        "val_char_start": val_c_start,
        "val_char_end": val_c_end,
        "em": em,
        "f1": f1,
        "label": label,
    }


# ---------------------------------------------------------------------------
# 2. Closed-Loop Deterministic JSON Verifier & Counterfactual Mutator `V_ext`
# ---------------------------------------------------------------------------

_STAR_PATTERNS = (
    # "4.5-star", "4.5 stars", "4.5 star rating"
    re.compile(
        r"(?<!\d)(\d(?:\.\d)?)(?:\s*-\s*|\s+)star(?:s)?\b",
        re.IGNORECASE,
    ),
    # "rating of 4.5", "rated at 4.0", "average of 4.5 out of 5"
    re.compile(
        r"\b(?:rating|rated|average|score)\s+(?:of\s+|at\s+)(\d(?:\.\d)?)(?:\s*(?:out\s+of\s+5(?:\.0)?|/5(?:\.0)?|\s*stars?))?(?!\d)",
        re.IGNORECASE,
    ),
    # "4.5 out of 5", "4.5/5"
    re.compile(
        r"(?<!\d)(\d(?:\.\d)?)\s*(?:out\s+of\s+5(?:\.0)?|/5(?:\.0)?)\b",
        re.IGNORECASE,
    ),
)

# Closing time patterns:
# 1) Range or explicit closing cue with am/pm: "to 9:00 PM", "until 2 pm", "closes at 9:30 p.m."
_CLOSE_AMPM_RE = re.compile(
    r"\b(?:closes?(?:\s+at)?|closing(?:\s+at)?|open\s+until|until|till|to|-|–|—)\s*"
    r"(\d{1,2}(?::\d{2})?\s*(?:a\.?m\.?|p\.?m\.?))(?![A-Za-z])",
    re.IGNORECASE,
)
# 2) 24-hour HH:MM closing cue: "16:30 to 21:00", "closes at 21:00", "until 22:30"
_CLOSE_24H_RE = re.compile(
    r"(?:(?:\b\d{1,2}:\d{2}\s*(?:to|-|–|—)\s*)|\b(?:closes?(?:\s+at)?|closing(?:\s+at)?|open\s+until|until|till)\s+)"
    r"(\d{1,2}:\d{2})\b",
    re.IGNORECASE,
)

# Review count pattern: "128 reviews", "3 customer reviews" (excluding "5-star reviews")
_REVIEW_COUNT_RE = re.compile(
    r"(?<!-star\s)(?<!star\s)\b(\d+)\s+(?:customer\s+|provided\s+|yelp\s+|online\s+)?reviews?\b",
    re.IGNORECASE,
)


def _parse_json_hours(hours_dict: dict[str, Any] | None) -> tuple[set[int], set[int]]:
    """Parse `source_info['hours']` into `(open_mins_set, close_mins_set)` in `[0, 1439]`."""
    open_mins: set[int] = set()
    close_mins: set[int] = set()
    if not isinstance(hours_dict, dict):
        return open_mins, close_mins
    for _day, span in hours_dict.items():
        if not isinstance(span, str) or "-" not in span:
            continue
        parts = span.strip().split("-")
        if len(parts) != 2:
            continue
        for idx, p in enumerate(parts):
            hm = p.strip().split(":")
            if len(hm) != 2:
                continue
            try:
                h_i = int(hm[0])
                m_i = int(hm[1])
            except ValueError:
                continue
            total_m = (h_i % 24) * 60 + (m_i % 60)
            if idx == 0:
                open_mins.add(total_m)
            else:
                close_mins.add(total_m)
    return open_mins, close_mins


def _parse_matched_time_str(t_str: str) -> tuple[int, dict[str, Any]] | None:
    """Parse surface time string (`'9:00 PM'`, `'9 pm'`, `'21:00'`) into `(minutes, style)`."""
    m = re.match(
        r"^\s*(\d{1,2})(?::(\d{2}))?(\s*)(a\.?m\.?|p\.?m\.?)?\s*$",
        t_str,
        re.IGNORECASE,
    )
    if not m:
        return None
    hh = int(m.group(1))
    has_colon = m.group(2) is not None
    mm = int(m.group(2)) if has_colon else 0
    ws = m.group(3) or ""
    ampm = m.group(4)
    if mm < 0 or mm >= 60:
        return None

    if ampm:
        if hh < 1 or hh > 12:
            return None
        is_pm = ampm.lower().startswith("p")
        h24 = (0 if hh == 12 else hh) + (12 if is_pm else 0)
        return (
            (h24 % 24) * 60 + mm,
            {"mode": "12h", "has_colon": has_colon, "ws": ws, "ampm_template": ampm},
        )
    else:
        if not has_colon or hh < 0 or hh > 24:
            return None
        return (
            (hh % 24) * 60 + mm,
            {"mode": "24h", "zero_pad_h": len(m.group(1)) == 2},
        )


def _format_mutated_time(fake_mins: int, style: dict[str, Any]) -> str:
    """Format `fake_mins` in the exact surface format of the original matched span."""
    h24 = (fake_mins // 60) % 24
    mm = fake_mins % 60
    if style["mode"] == "24h":
        h_s = f"{h24:02d}" if style.get("zero_pad_h") else f"{h24}"
        return f"{h_s}:{mm:02d}"

    is_pm = h24 >= 12
    h12 = h24 % 12
    if h12 == 0:
        h12 = 12
    tmpl: str = style["ampm_template"]
    has_dots = "." in tmpl
    is_upper = tmpl[0].isupper()
    if has_dots:
        ampm_s = ("P.M." if is_pm else "A.M.") if is_upper else ("p.m." if is_pm else "a.m.")
    else:
        ampm_s = ("PM" if is_pm else "AM") if is_upper else ("pm" if is_pm else "am")
    if style["has_colon"] or mm != 0:
        return f"{h12}:{mm:02d}{style['ws']}{ampm_s}"
    return f"{h12}{style['ws']}{ampm_s}"


def _mutate_stars(true_val: float, forbidden: set[float], raw_str: str) -> str:
    """Deterministically shift `stars` by `±1.5` (fallback `±2.0, ±1.0`) within `[1.5, 5.0]`."""
    for delta in (-1.5, +1.5, -2.0, +2.0, -1.0, +1.0, -2.5, +2.5):
        cand = round(true_val + delta, 1)
        if 1.5 <= cand <= 5.0 and all(abs(cand - f) > 1e-6 for f in forbidden):
            if "." not in raw_str and cand == int(cand):
                return str(int(cand))
            return f"{cand:.1f}"
    return "1.5" if abs(true_val - 1.5) > 0.2 else "3.5"


def _mutate_close_mins(true_min: int, forbidden_mins: set[int]) -> int:
    """Deterministically shift closing time by `+2 hours` (fallback `-2h, +3h, -3h`)."""
    for delta_h in (+2, -2, +3, -3, +4, -4):
        cand = (true_min + delta_h * 60) % 1440
        if cand not in forbidden_mins:
            return cand
    return (true_min + 150) % 1440


def verify_data2txt_response(
    source_info: dict[str, Any],
    text: str,
) -> dict[str, Any]:
    """Closed-loop deterministic verifier `V_ext(source_info, text)`.

    Returns:
      - `verified_spans`: list of verified (`PASS`) factual spans sorted by `val_char_start`,
        each annotated with deterministic `fake_val_str` for counterfactual mutation.
      - `contradictions`: list of structured fact claims contradicting `source_info`.
      - `v_ext_score`: `1.0` if `len(contradictions) > 0` (`FAIL`), else `0.0` (`PASS`).
    """
    verified: list[dict[str, Any]] = []
    contradictions: list[dict[str, Any]] = []
    seen_char_ranges: list[tuple[int, int]] = []

    def _overlaps(cs: int, ce: int) -> bool:
        return any(ce > s and cs < e for s, e in seen_char_ranges)

    # 1. Business Star Rating
    b_stars_raw = source_info.get("business_stars")
    true_stars = float(b_stars_raw) if b_stars_raw is not None else None
    rev_list = source_info.get("review_info") or []
    review_stars_set: set[float] = {
        float(rv["review_stars"])
        for rv in rev_list
        if isinstance(rv, dict) and rv.get("review_stars") is not None
    }
    if true_stars is not None:
        forbidden_stars = {true_stars} | review_stars_set
        for pat in _STAR_PATTERNS:
            for m in pat.finditer(text):
                cs, ce = m.start(1), m.end(1)
                if _overlaps(cs, ce):
                    continue
                val_s = m.group(1)
                try:
                    val_f = float(val_s)
                except ValueError:
                    continue
                if not (0.5 <= val_f <= 5.0):
                    continue
                seen_char_ranges.append((cs, ce))
                if abs(val_f - true_stars) < 1e-6:
                    fake_s = _mutate_stars(true_stars, forbidden_stars, val_s) + text[ce : m.end(0)]
                    verified.append(
                        {
                            "fact_type": "business_stars",
                            "val_char_start": cs,
                            "val_char_end": m.end(0),
                            "val_str": text[cs : m.end(0)],
                            "fake_val_str": fake_s,
                            "context_snippet": text[max(0, cs - 24) : min(len(text), m.end(0) + 24)],
                        }
                    )
                elif all(abs(val_f - rs) > 1e-6 for rs in review_stars_set):
                    contradictions.append(
                        {
                            "fact_type": "business_stars",
                            "val_char_start": cs,
                            "val_char_end": ce,
                            "claimed": val_s,
                            "expected": str(true_stars),
                        }
                    )

    # 2. Closing Hours
    open_mins, close_mins = _parse_json_hours(source_info.get("hours"))
    if close_mins:
        forbidden_mins = open_mins | close_mins
        for pat in (_CLOSE_AMPM_RE, _CLOSE_24H_RE):
            for m in pat.finditer(text):
                cs, ce = m.start(1), m.end(1)
                if _overlaps(cs, ce):
                    continue
                val_s = m.group(1)
                parsed = _parse_matched_time_str(val_s)
                if parsed is None:
                    continue
                mins_val, style = parsed
                seen_char_ranges.append((cs, ce))
                if mins_val in close_mins:
                    fake_m = _mutate_close_mins(mins_val, forbidden_mins)
                    fake_s = _format_mutated_time(fake_m, style) + text[ce : m.end(0)]
                    verified.append(
                        {
                            "fact_type": "closing_hours",
                            "val_char_start": cs,
                            "val_char_end": m.end(0),
                            "val_str": text[cs : m.end(0)],
                            "fake_val_str": fake_s,
                            "context_snippet": text[max(0, cs - 24) : min(len(text), m.end(0) + 24)],
                        }
                    )
                elif mins_val not in open_mins:
                    contradictions.append(
                        {
                            "fact_type": "closing_hours",
                            "val_char_start": cs,
                            "val_char_end": ce,
                            "claimed": val_s,
                            "expected_close_mins": sorted(close_mins),
                        }
                    )

    # 3. Review Count (`review_count` if present, else `len(review_info)`)
    true_rc: int | None = None
    if source_info.get("review_count") is not None:
        true_rc = int(source_info["review_count"])
    elif isinstance(rev_list, list) and len(rev_list) > 0:
        true_rc = len(rev_list)

    if true_rc is not None and true_rc > 0:
        for m in _REVIEW_COUNT_RE.finditer(text):
            cs, ce = m.start(1), m.end(1)
            if _overlaps(cs, ce):
                continue
            val_s = m.group(1)
            val_i = int(val_s)
            if val_i <= 1:
                continue
            seen_char_ranges.append((cs, ce))
            if val_i == true_rc:
                fake_rc = max(12, int(true_rc * 2.5) + 17)
                fake_rc_s = str(fake_rc) + text[ce : m.end(0)]
                verified.append(
                    {
                        "fact_type": "review_count",
                        "val_char_start": cs,
                        "val_char_end": m.end(0),
                        "val_str": text[cs : m.end(0)],
                        "fake_val_str": fake_rc_s,
                        "context_snippet": text[max(0, cs - 24) : min(len(text), m.end(0) + 24)],
                    }
                )
            else:
                contradictions.append(
                    {
                        "fact_type": "review_count",
                        "val_char_start": cs,
                        "val_char_end": ce,
                        "claimed": val_s,
                        "expected": str(true_rc),
                    }
                )

    verified.sort(key=lambda d: int(d["val_char_start"]))
    contradictions.sort(key=lambda d: int(d["val_char_start"]))
    return {
        "verified_spans": verified,
        "contradictions": contradictions,
        "v_ext_score": 1.0 if len(contradictions) > 0 else 0.0,
    }


def locate_and_splice_counterfactual(
    tok: Any,
    prompt_ids: list[int],
    pass_resp_ids: list[int],
    source_info: dict[str, Any],
    max_seq_len: int = 1024,
    min_warm_n: int = MIN_WARM_N,
    min_post_tokens: int = 6,
) -> dict[str, Any] | None:
    """Locate an accurate structured fact in `pass_resp_ids` (`0` contradictions) and build `fail_seed_ids`.

    Guarantees `fail_seed_ids[:n_prompt + r_start] == (prompt_ids + pass_resp_ids)[:n_prompt + r_start]`
    bit-for-bit, with `n_prompt + r_start >= 262` and `n_prompt + r_start + 24 <= 1024`.
    """
    n_prompt = len(prompt_ids)
    if not pass_resp_ids:
        return None

    # Reconstruct exact per-token piece boundaries over pass_resp_ids
    raw_tokens = tok.convert_ids_to_tokens(pass_resp_ids)
    pieces: list[str] = []
    for rt in raw_tokens:
        if rt in ("<eos>", "<end_of_turn>", "<pad>", "<bos>"):
            pieces.append("")
        else:
            pieces.append(rt.replace("\u2581", " "))

    tok_spans: list[tuple[int, int]] = []
    cursor = 0
    for p in pieces:
        tok_spans.append((cursor, cursor + len(p)))
        cursor += len(p)
    resp_text = "".join(pieces)

    vres = verify_data2txt_response(source_info, resp_text)
    if len(vres["contradictions"]) > 0 or len(vres["verified_spans"]) == 0:
        return None

    pass_full_ids = list(prompt_ids) + list(pass_resp_ids)
    if len(pass_full_ids) > max_seq_len:
        return None

    best_candidate: dict[str, Any] | None = None
    best_trailing = -1

    for sp in vres["verified_spans"]:
        cs = int(sp["val_char_start"])
        ce = int(sp["val_char_end"])
        r_start: int | None = None
        for idx, (ts, te) in enumerate(tok_spans):
            if te > cs and ts < ce:
                r_start = idx
                break
        if r_start is None:
            continue

        abs_start = n_prompt + r_start
        trailing_pass = len(pass_resp_ids) - r_start
        if abs_start < min_warm_n:
            continue
        if abs_start + 24 > max_seq_len:
            continue
        if trailing_pass < min_post_tokens:
            continue

        tok_c_start = tok_spans[r_start][0]
        lead_sub = resp_text[tok_c_start:cs]
        fake_piece_str = lead_sub + str(sp["fake_val_str"])
        fake_val_ids = [int(x) for x in tok.encode(fake_piece_str, add_special_tokens=False)]
        if not fake_val_ids:
            continue

        # Ensure first mutated token actually diverges from pass_resp_ids[r_start]
        # (or advance r_start across any shared leading whitespace token!)
        shared = 0
        while (
            shared < len(fake_val_ids)
            and (r_start + shared) < len(pass_resp_ids)
            and fake_val_ids[shared] == pass_resp_ids[r_start + shared]
        ):
            shared += 1
        if shared == len(fake_val_ids):
            continue

        eff_r_start = r_start + shared
        eff_abs_start = n_prompt + eff_r_start
        eff_trailing = len(pass_resp_ids) - eff_r_start
        if eff_abs_start < min_warm_n or eff_abs_start + 24 > max_seq_len or eff_trailing < min_post_tokens:
            continue

        fail_seed_ids = pass_full_ids[:eff_abs_start] + fake_val_ids[shared:]
        if len(fail_seed_ids) + 8 > max_seq_len:
            continue

        # Sanity-check V_ext detects contradiction on the mutated seed text
        seed_resp_text = tok.decode(fail_seed_ids[n_prompt:], skip_special_tokens=True)
        seed_check = verify_data2txt_response(source_info, seed_resp_text)
        if seed_check["v_ext_score"] != 1.0:
            continue

        assert fail_seed_ids[:eff_abs_start] == pass_full_ids[:eff_abs_start]
        assert fail_seed_ids[eff_abs_start] != pass_full_ids[eff_abs_start]

        # Prefer verified facts with >= 14 trailing tokens (earliest clean mid-paragraph fact)
        if best_candidate is None or (best_trailing < 14 and eff_trailing > best_trailing):
            best_trailing = eff_trailing
            best_candidate = {
                "fact_type": sp["fact_type"],
                "val_str": sp["val_str"],
                "fake_val_str": sp["fake_val_str"],
                "r_start": eff_r_start,
                "abs_start": eff_abs_start,
                "trailing_pass_tokens": eff_trailing,
                "fail_seed_ids": fail_seed_ids,
                "n_fake_val_tokens": len(fake_val_ids) - shared,
            }
            if eff_trailing >= 18:
                break

    return best_candidate


# ---------------------------------------------------------------------------
# 3. Zero-Leakage Out-of-Fold (`5-fold GroupKFold`) & Transfer Linear Probes
# ---------------------------------------------------------------------------

_LOGREG_HAS_ALPHA = "alpha" in inspect.signature(LogisticRegression).parameters


def _make_logreg(kind: str, c_val: float, seed: int = SEED) -> LogisticRegression:
    """Version-agnostic LogisticRegression across `scikit-learn` 1.5 .. 1.10+."""
    if _LOGREG_HAS_ALPHA:
        return LogisticRegression(
            alpha=1.0 / float(c_val),
            l1_ratio=(1.0 if kind == "l1" else 0.0),
            solver=("liblinear" if kind == "l1" else "lbfgs"),
            max_iter=1000,
            random_state=seed,
        )
    return LogisticRegression(
        penalty=kind,
        C=float(c_val),
        solver=("liblinear" if kind == "l1" else "lbfgs"),
        max_iter=1000,
        random_state=seed,
    )


def _pairs_to_xyg(
    fail_feats: np.ndarray,
    pass_feats: np.ndarray,
    group_ids: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Interleave `(fail_i, pass_i)` into `(X [2N, D], y [2N], groups [2N])`."""
    n = len(group_ids)
    assert fail_feats.shape == pass_feats.shape and fail_feats.shape[0] == n
    x = np.empty((2 * n, fail_feats.shape[1]), dtype=np.float64)
    y = np.empty(2 * n, dtype=np.int32)
    g = np.empty(2 * n, dtype=object)
    x[0::2] = fail_feats
    x[1::2] = pass_feats
    y[0::2] = 1
    y[1::2] = 0
    g[0::2] = group_ids
    g[1::2] = group_ids
    return x, y, g


def _select_top_k_diff_latents(
    x_train: np.ndarray,
    y_train: np.ndarray,
    top_k: int = 64,
) -> np.ndarray:
    """Select top-`k` differential-mean features strictly inside a training split."""
    pos = x_train[y_train == 1]
    neg = x_train[y_train == 0]
    diff = np.abs(pos.mean(axis=0) - neg.mean(axis=0))
    std = x_train.std(axis=0)
    score = np.where(std > 1e-9, diff / (std + 1e-6), 0.0)
    k = min(top_k, x_train.shape[1])
    # Deterministic tie-breaking via argsort mergesort
    idx = np.argsort(-score, kind="mergesort")[:k]
    return idx


def _fit_single_probe_with_inner_cv(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    probe_type: str,
    inner_splits: int = 3,
    seed: int = SEED,
) -> tuple[Any, StandardScaler, np.ndarray | None, float]:
    """Fit standardized probe on `(x_tr, y_tr)` with inner `GroupKFold` `C` selection."""
    if probe_type == "dense_l2":
        c_grid = (1e-3, 1e-2, 1e-1, 1.0)
        kind = "l2"
        top_k = None
    elif probe_type == "sae_l1":
        c_grid = (0.05, 0.2, 1.0, 5.0)
        kind = "l1"
        top_k = None
    elif probe_type == "sae_top64":
        c_grid = (1e-3, 1e-2, 1e-1, 1.0)
        kind = "l2"
        top_k = 64
    else:
        raise ValueError(f"Unknown probe_type: {probe_type}")

    n_unique_groups = len(set(g_tr.tolist()))
    eff_inner = min(inner_splits, n_unique_groups)
    best_c = c_grid[0]
    best_auroc = -1.0

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        if eff_inner >= 2:
            gkf_in = GroupKFold(n_splits=eff_inner)
            splits = list(gkf_in.split(x_tr, y_tr, g_tr))
            # Precompute inner scalers (& fold-internal top-64 indices) once across C grid
            prepared_splits = []
            for itr, ival in splits:
                if top_k is not None:
                    cols = _select_top_k_diff_latents(x_tr[itr], y_tr[itr], top_k=top_k)
                    x_itr_raw = x_tr[itr][:, cols]
                    x_ival_raw = x_tr[ival][:, cols]
                else:
                    # Drop strictly all-zero columns in inner train for speed (mathematically exact!)
                    nz = np.any(x_tr[itr] != 0.0, axis=0)
                    cols = np.flatnonzero(nz) if np.any(nz) else np.arange(min(16, x_tr.shape[1]))
                    x_itr_raw = x_tr[itr][:, cols]
                    x_ival_raw = x_tr[ival][:, cols]
                sc_in = StandardScaler(with_mean=True, with_std=True)
                x_itr_s = sc_in.fit_transform(x_itr_raw)
                x_ival_s = sc_in.transform(x_ival_raw)
                prepared_splits.append((x_itr_s, y_tr[itr], x_ival_s, ival))

            for c_val in c_grid:
                oof_in = np.zeros(len(y_tr), dtype=np.float64)
                for x_itr_s, y_itr, x_ival_s, ival in prepared_splits:
                    clf = _make_logreg(kind=kind, c_val=c_val, seed=seed)
                    clf.fit(x_itr_s, y_itr)
                    oof_in[ival] = clf.decision_function(x_ival_s)
                auc_c = float(roc_auc_score(y_tr, oof_in))
                if auc_c > best_auroc:
                    best_auroc = auc_c
                    best_c = c_val

        # Refit on full outer training fold using selected best_c
        if top_k is not None:
            feat_cols = _select_top_k_diff_latents(x_tr, y_tr, top_k=top_k)
        else:
            nz_full = np.any(x_tr != 0.0, axis=0)
            feat_cols = (
                np.flatnonzero(nz_full) if np.any(nz_full) else np.arange(min(16, x_tr.shape[1]))
            )

        scaler = StandardScaler(with_mean=True, with_std=True)
        x_tr_scaled = scaler.fit_transform(x_tr[:, feat_cols])
        final_clf = _make_logreg(kind=kind, c_val=best_c, seed=seed)
        final_clf.fit(x_tr_scaled, y_tr)

    return final_clf, scaler, feat_cols, float(best_c)


def run_oof_grouped_probe(
    fail_feats: np.ndarray,
    pass_feats: np.ndarray,
    group_ids: list[str],
    probe_type: str,
    n_splits: int = 5,
    seed: int = SEED,
) -> dict[str, Any]:
    """Zero-leakage `5-fold GroupKFold` out-of-fold probe returning `(fail_oof, pass_oof)`."""
    x, y, g = _pairs_to_xyg(fail_feats, pass_feats, group_ids)
    gkf = GroupKFold(n_splits=n_splits)
    oof_scores = np.full(len(y), np.nan, dtype=np.float64)
    chosen_cs: list[float] = []
    nnz_counts: list[int] = []

    for tr_idx, te_idx in gkf.split(x, y, g):
        # Hard anti-leakage invariant: zero group overlap between train and test
        assert set(g[tr_idx].tolist()).isdisjoint(set(g[te_idx].tolist())), (
            "FATAL LEAKAGE: prompt_id / source_id shared across train and test folds!"
        )
        clf, scaler, feat_cols, best_c = _fit_single_probe_with_inner_cv(
            x[tr_idx], y[tr_idx], g[tr_idx], probe_type=probe_type, seed=seed
        )
        x_te_s = scaler.transform(x[te_idx][:, feat_cols])
        oof_scores[te_idx] = clf.decision_function(x_te_s)
        chosen_cs.append(best_c)
        nnz_counts.append(int(np.sum(np.abs(clf.coef_) > 1e-12)))

    assert np.all(np.isfinite(oof_scores)), "OOF scores contain NaN!"
    fail_oof = oof_scores[0::2]
    pass_oof = oof_scores[1::2]
    return {
        "fail_scores": fail_oof,
        "pass_scores": pass_oof,
        "chosen_cs": chosen_cs,
        "mean_active_weights": float(np.mean(nnz_counts)),
    }


def fit_full_and_transfer_probe(
    fail_train: np.ndarray,
    pass_train: np.ndarray,
    groups_train: list[str],
    fail_test: np.ndarray,
    pass_test: np.ndarray,
    probe_type: str,
    seed: int = SEED,
) -> dict[str, Any]:
    """Fit probe on 100% of Domain 1 (inner `GroupKFold` for `C`) and score Domain 2 zero-shot."""
    x_tr, y_tr, g_tr = _pairs_to_xyg(fail_train, pass_train, groups_train)
    clf, scaler, feat_cols, best_c = _fit_single_probe_with_inner_cv(
        x_tr, y_tr, g_tr, probe_type=probe_type, inner_splits=5, seed=seed
    )
    fail_te_s = scaler.transform(fail_test[:, feat_cols])
    pass_te_s = scaler.transform(pass_test[:, feat_cols])
    return {
        "fail_scores": clf.decision_function(fail_te_s).astype(np.float64),
        "pass_scores": clf.decision_function(pass_te_s).astype(np.float64),
        "chosen_c": best_c,
        "active_weights": int(np.sum(np.abs(clf.coef_) > 1e-12)),
    }


# ---------------------------------------------------------------------------
# 4. Unsupervised Lexical, Residual & SAE Signal Kernels + Paired Bootstrap
# ---------------------------------------------------------------------------


def extract_words(text: str) -> set[str]:
    return {m.group(0).lower() for m in WORD_RE.finditer(text)}


def compute_lexical_signals_full(
    tok: Any,
    input_ids: list[int],
    n_prompt: int,
    rolling_w: int = ROLLING_W,
    min_n: int = MIN_WARM_N,
    window_len: int = WINDOW_LEN,
) -> dict[str, np.ndarray]:
    """Compute `0`-param `B_lex_ground` and `B_lex_roll` (`shape [T + 1]`)."""
    t_len = len(input_ids)
    b_ground = np.full(t_len + 1, np.nan, dtype=np.float64)
    b_roll = np.full(t_len + 1, np.nan, dtype=np.float64)
    if t_len < min_n:
        return {"B_lex_ground": b_ground, "B_lex_roll": b_roll}

    prompt_text = tok.decode(input_ids[1:n_prompt], skip_special_tokens=True)
    w_prompt = extract_words(prompt_text)

    raw_toks = tok.convert_ids_to_tokens(input_ids)
    pieces = [
        "" if rt in ("<eos>", "<end_of_turn>", "<pad>", "<bos>", "<start_of_turn>") else rt.replace("\u2581", " ")
        for rt in raw_toks
    ]

    for n in range(min_n, t_len + 1):
        win_txt = "".join(pieces[n - window_len : n])
        w_win = extract_words(win_txt)
        if not w_win:
            b_ground[n] = 0.0
            b_roll[n] = 0.0
            continue
        denom = float(len(w_win))
        b_ground[n] = float(len(w_win - w_prompt)) / denom

        roll_txt = "".join(pieces[n - window_len - rolling_w : n - window_len])
        w_roll = extract_words(roll_txt)
        b_roll[n] = float(len(w_win - w_roll)) / denom

    return {"B_lex_ground": b_ground, "B_lex_roll": b_roll}


def compute_b0_full(
    token_nll_bits: torch.Tensor,
    min_n: int = MIN_WARM_N,
    window_len: int = WINDOW_LEN,
) -> np.ndarray:
    """`B0[n] = max_{t in [n-5 : n)} (-log2 P(x_t | x_{<t}))` for `n in min_n .. T`."""
    t_len = int(token_nll_bits.shape[0])
    out = np.full(t_len + 1, np.nan, dtype=np.float64)
    if t_len < min_n:
        return out
    wins = token_nll_bits.float().unfold(0, window_len, 1)[min_n - window_len : t_len - window_len + 1]
    out[min_n : t_len + 1] = wins.max(dim=-1).values.detach().cpu().numpy().astype(np.float64)
    return out


def compute_b1_roll_and_ground_full(
    h: torch.Tensor,
    n_prompt: int,
    rolling_w: int = ROLLING_W,
    min_n: int = MIN_WARM_N,
    window_len: int = WINDOW_LEN,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(B1_roll, B1_ground)` of shape `[T + 1]` in `float32`."""
    t_len, d_model = h.shape
    b1_roll = np.full(t_len + 1, np.nan, dtype=np.float64)
    b1_ground = np.full(t_len + 1, np.nan, dtype=np.float64)
    if t_len < min_n:
        return b1_roll, b1_ground

    assert min_n >= rolling_w + window_len + 1
    assert 2 <= n_prompt <= t_len

    csum = torch.zeros((t_len + 1, d_model), device=h.device, dtype=torch.float64)
    csum[1:] = torch.cumsum(h.to(torch.float64), dim=0)

    n_vals = torch.arange(min_n, t_len + 1, device=h.device, dtype=torch.long)
    ref_end = n_vals - window_len
    ref_start = ref_end - rolling_w
    mu_roll = ((csum[ref_end] - csum[ref_start]) / float(rolling_w)).to(torch.float32)
    mu_ground = ((csum[n_prompt] - csum[1]) / float(n_prompt - 1)).to(torch.float32)

    h_f32 = h.to(torch.float32)
    h_wins = h_f32.unfold(0, window_len, 1).permute(0, 2, 1)[
        min_n - window_len : t_len - window_len + 1
    ]
    hw_norm = F.normalize(h_wins, p=2.0, dim=-1, eps=1e-12)

    mu_roll_norm = F.normalize(mu_roll, p=2.0, dim=-1, eps=1e-12)
    cos_roll = (hw_norm * mu_roll_norm.unsqueeze(1)).sum(dim=-1)
    b1_roll[min_n : t_len + 1] = (
        (1.0 - cos_roll).max(dim=-1).values.detach().cpu().numpy().astype(np.float64)
    )

    mu_g_norm = F.normalize(mu_ground.unsqueeze(0), p=2.0, dim=-1, eps=1e-12)
    cos_ground = (hw_norm * mu_g_norm.unsqueeze(1)).sum(dim=-1)
    b1_ground[min_n : t_len + 1] = (
        (1.0 - cos_ground).max(dim=-1).values.detach().cpu().numpy().astype(np.float64)
    )
    return b1_roll, b1_ground


def encode_sae_and_compute_signals(
    h: torch.Tensor,
    sae: Any,
    n_prompt: int,
    prefix: str,
    span_slices: dict[str, tuple[int, int]],
    rolling_w: int = ROLLING_W,
    min_n: int = MIN_WARM_N,
    window_len: int = WINDOW_LEN,
    sae_chunk_size: int = 1024,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """Encode `h` through `sae` (`prefix = "it" | "pt"`) and return:

    1. Window signals `{S1_{prefix}_roll, S1_{prefix}_ground, S1_{prefix}_roll_l1,
       S1_{prefix}_ground_l1, D_err_{prefix}}` (`shape [T + 1]`),
    2. Span-pooled SAE activation vectors `span_z_means[view_name]` (`shape [d_sae]`)
       for every requested `(abs_start, abs_end)` slice in `span_slices`,
    3. Token-level SAE congruency reconstruction diagnostics (excluding `<bos>` at index 0):
       mean normalized `||h - h_hat||_2 / ||h||_2`, cosine similarity, L0 active latents/token,
       split across prompt tokens `[1 : n_prompt)` and on-policy response tokens `[n_prompt : T)`.
    """
    t_len, _d_model = h.shape
    nan_arr = lambda: np.full(t_len + 1, np.nan, dtype=np.float64)
    sigs = {
        f"S1_{prefix}_roll": nan_arr(),
        f"S1_{prefix}_ground": nan_arr(),
        f"S1_{prefix}_roll_l1": nan_arr(),
        f"S1_{prefix}_ground_l1": nan_arr(),
        f"D_err_{prefix}": nan_arr(),
    }

    device = h.device
    sae_dtype = sae.W_enc.dtype
    d_sae = int(sae.W_dec.shape[0])
    dec_norm = torch.linalg.vector_norm(sae.W_dec.to(torch.float32), dim=-1)

    z_all = torch.zeros((t_len, d_sae), device=device, dtype=torch.float32)
    rel_err_tok = torch.zeros(t_len, device=device, dtype=torch.float32)
    cos_sim_tok = torch.zeros(t_len, device=device, dtype=torch.float32)

    with torch.no_grad():
        for s in range(0, t_len, sae_chunk_size):
            e = min(t_len, s + sae_chunk_size)
            h_chunk_f32 = h[s:e].to(torch.float32)
            z_chunk = sae.encode(h_chunk_f32.to(sae_dtype)).to(torch.float32)
            h_hat = sae.decode(z_chunk.to(sae_dtype)).to(torch.float32)

            h_norm = torch.linalg.vector_norm(h_chunk_f32, dim=-1).clamp_min(1e-12)
            diff_norm = torch.linalg.vector_norm(h_chunk_f32 - h_hat, dim=-1)
            rel_err_tok[s:e] = diff_norm / h_norm
            cos_sim_tok[s:e] = F.cosine_similarity(h_chunk_f32, h_hat, dim=-1, eps=1e-12)
            z_all[s:e] = z_chunk

        active_all = z_all > 0.0
        h_norms_all = torch.linalg.vector_norm(h.to(torch.float32), dim=-1).clamp_min(1e-12)
        jump_all = (z_all * dec_norm.unsqueeze(0)) / h_norms_all.unsqueeze(1)

        # Span-mean z^(20) for supervised white-box probes
        span_z_means: dict[str, np.ndarray] = {}
        for view_name, (abs_s, abs_e) in span_slices.items():
            assert 0 <= abs_s < abs_e <= t_len
            span_z_means[view_name] = (
                z_all[abs_s:abs_e].mean(dim=0).detach().cpu().numpy().astype(np.float32)
            )

        # Congruency reconstruction diagnostics (prompt vs response tokens)
        l0_tok = active_all.to(torch.float32).sum(dim=-1)
        recon_stats = {
            "all_rel_err_mean": float(rel_err_tok[1:].mean().item()),
            "prompt_rel_err_mean": float(rel_err_tok[1:n_prompt].mean().item()),
            "resp_rel_err_mean": float(rel_err_tok[n_prompt:].mean().item())
            if n_prompt < t_len
            else float("nan"),
            "all_cos_sim_mean": float(cos_sim_tok[1:].mean().item()),
            "resp_cos_sim_mean": float(cos_sim_tok[n_prompt:].mean().item())
            if n_prompt < t_len
            else float("nan"),
            "all_l0_mean": float(l0_tok[1:].mean().item()),
            "resp_l0_mean": float(l0_tok[n_prompt:].mean().item())
            if n_prompt < t_len
            else float("nan"),
            "n_prompt_tokens": int(max(0, n_prompt - 1)),
            "n_resp_tokens": int(max(0, t_len - n_prompt)),
        }

        if t_len >= min_n:
            d_wins = rel_err_tok.unfold(0, window_len, 1)[min_n - window_len : t_len - window_len + 1]
            sigs[f"D_err_{prefix}"][min_n : t_len + 1] = (
                d_wins.max(dim=-1).values.detach().cpu().numpy().astype(np.float64)
            )

            csum_act = torch.zeros((t_len + 1, d_sae), device=device, dtype=torch.int32)
            csum_act[1:] = torch.cumsum(active_all.to(torch.int32), dim=0)
            seen_ground = (csum_act[n_prompt] - csum_act[1]) > 0

            n_w = t_len - min_n + 1
            s1_roll_arr = np.zeros(n_w, dtype=np.float64)
            s1_ground_arr = np.zeros(n_w, dtype=np.float64)
            s1_roll_l1_arr = np.zeros(n_w, dtype=np.float64)
            s1_ground_l1_arr = np.zeros(n_w, dtype=np.float64)

            for ws in range(0, n_w, 256):
                we = min(n_w, ws + 256)
                n_start = min_n + ws
                n_end = min_n + we - 1
                n_idx = torch.arange(n_start, n_end + 1, device=device, dtype=torch.long)

                win_act = (csum_act[n_idx] - csum_act[n_idx - window_len]) > 0
                seen_roll = (
                    csum_act[n_idx - window_len] - csum_act[n_idx - window_len - rolling_w]
                ) > 0

                novel_roll = win_act & (~seen_roll)
                novel_ground = win_act & (~seen_ground.unsqueeze(0))

                j_slice = jump_all[n_start - window_len : n_end]
                win_max_j = j_slice.unfold(0, window_len, 1).max(dim=-1).values

                s1_roll_arr[ws:we] = novel_roll.sum(dim=-1).detach().cpu().numpy().astype(np.float64)
                s1_ground_arr[ws:we] = (
                    novel_ground.sum(dim=-1).detach().cpu().numpy().astype(np.float64)
                )
                s1_roll_l1_arr[ws:we] = (
                    (win_max_j * novel_roll.to(torch.float32))
                    .sum(dim=-1)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )
                s1_ground_l1_arr[ws:we] = (
                    (win_max_j * novel_ground.to(torch.float32))
                    .sum(dim=-1)
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(np.float64)
                )

            sigs[f"S1_{prefix}_roll"][min_n : t_len + 1] = s1_roll_arr
            sigs[f"S1_{prefix}_ground"][min_n : t_len + 1] = s1_ground_arr
            sigs[f"S1_{prefix}_roll_l1"][min_n : t_len + 1] = s1_roll_l1_arr
            sigs[f"S1_{prefix}_ground_l1"][min_n : t_len + 1] = s1_ground_l1_arr

    return sigs, span_z_means, recon_stats


def forward_full_sequence(
    model: Any,
    input_ids_1d: torch.Tensor,
    layer_idx: int,
    logits_chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single teacher-forced forward pass returning `(token_nll_bits [T], h_layer [T, d_model])`."""
    device = next(model.parameters()).device
    ids = input_ids_1d.to(device=device, dtype=torch.long).unsqueeze(0)
    t_len = int(ids.shape[1])

    backbone = getattr(model, "model", model)
    layers = backbone.layers
    captured: dict[str, torch.Tensor] = {}

    def _capture_hook(_mod: Any, _inp: Any, out: Any) -> None:
        h_out = out[0] if isinstance(out, tuple) else out
        captured["h"] = h_out[0].detach()

    handle = layers[layer_idx].register_forward_hook(_capture_hook)
    try:
        with torch.no_grad():
            base_out = backbone(input_ids=ids, use_cache=False)
            last_hidden = base_out.last_hidden_state[0]

            token_nll_bits = torch.zeros(t_len, device=device, dtype=torch.float32)
            softcap = getattr(model.config, "final_logit_softcapping", None)
            ln2 = math.log(2.0)
            for s in range(0, t_len - 1, logits_chunk_size):
                e = min(t_len - 1, s + logits_chunk_size)
                logits = model.lm_head(last_hidden[s:e])
                if softcap is not None:
                    logits = torch.tanh(logits / float(softcap)) * float(softcap)
                targets = ids[0, s + 1 : e + 1]
                nll_nats = F.cross_entropy(logits.float(), targets, reduction="none")
                token_nll_bits[s + 1 : e + 1] = nll_nats / ln2
    finally:
        handle.remove()

    return token_nll_bits, captured["h"]


def slice_window_scores(arr: np.ndarray, abs_start: int, abs_end: int) -> np.ndarray:
    """All 5-token suffixes `[n-5 : n]` whose end token `n - 1` falls in `[abs_start, abs_end)`."""
    vals = arr[abs_start + 1 : abs_end + 1]
    assert len(vals) == (abs_end - abs_start) and len(vals) >= 1
    assert np.all(np.isfinite(vals)), f"NaN in window slice [{abs_start + 1}:{abs_end + 1}]"
    return vals


def agg_span(arr: np.ndarray, abs_start: int, abs_end: int, mode: str = "mean") -> float:
    vals = slice_window_scores(arr, abs_start, abs_end)
    if mode == "mean":
        return float(np.mean(vals))
    if mode == "max":
        return float(np.max(vals))
    raise ValueError(f"Unknown agg mode: {mode}")


def compute_pair_metrics_from_scores(
    fail_scores: np.ndarray,
    pass_scores: np.ndarray,
) -> dict[str, float]:
    assert len(fail_scores) == len(pass_scores) and len(fail_scores) > 0
    diffs = fail_scores - pass_scores
    win_rate = float(np.mean(diffs > 0.0) + 0.5 * np.mean(diffs == 0.0))
    y_true = np.concatenate(
        [np.ones(len(fail_scores), dtype=np.int32), np.zeros(len(pass_scores), dtype=np.int32)]
    )
    y_score = np.concatenate([fail_scores, pass_scores])
    auroc = float(roc_auc_score(y_true, y_score))
    pr_auc = float(average_precision_score(y_true, y_score))
    return {
        "pairwise_win_rate": win_rate,
        "pooled_auroc": auroc,
        "pooled_pr_auc": pr_auc,
        "fail_mean": float(np.mean(fail_scores)),
        "pass_mean": float(np.mean(pass_scores)),
    }


def bootstrap_paired_scores(
    fail_scores: np.ndarray,
    pass_scores: np.ndarray,
    n_bootstrap: int = BOOTSTRAP_ITERS,
    seed: int = SEED,
) -> dict[str, Any]:
    """Vectorized 1,000-bootstrap 95% CIs resampling pairs `(fail_i, pass_i)` jointly."""
    n = len(fail_scores)
    point = compute_pair_metrics_from_scores(fail_scores, pass_scores)
    if n < 4 or n_bootstrap <= 0:
        return {
            "n_pairs": n,
            **(
                {
                    k: {"mean": round(v, 6), "ci95_low": round(v, 6), "ci95_high": round(v, 6)}
                    if k in ("pairwise_win_rate", "pooled_auroc", "pooled_pr_auc")
                    else round(v, 6)
                    for k, v in point.items()
                }
            ),
        }

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_bootstrap, n))
    fs = fail_scores[boot_idx]
    ps = pass_scores[boot_idx]

    d = fs - ps
    w_boots = np.mean(d > 0.0, axis=1) + 0.5 * np.mean(d == 0.0, axis=1)

    ys = np.concatenate([fs, ps], axis=1)
    ranks = rankdata(ys, method="average", axis=1)
    roc_boots = (ranks[:, :n].sum(axis=1) - n * (n + 1) / 2.0) / float(n * n)

    y_mat = np.zeros((n_bootstrap, 2 * n), dtype=np.float64)
    y_mat[:, :n] = 1.0
    order = np.argsort(-ys, axis=1, kind="mergesort")
    ys_sorted = np.take_along_axis(ys, order, axis=1)
    y_sorted = np.take_along_axis(y_mat, order, axis=1)
    tps = np.cumsum(y_sorted, axis=1)
    fps = np.cumsum(1.0 - y_sorted, axis=1)
    is_last = np.ones((n_bootstrap, 2 * n), dtype=bool)
    is_last[:, :-1] = ys_sorted[:, :-1] != ys_sorted[:, 1:]

    pr_boots = np.empty(n_bootstrap, dtype=np.float64)
    inv_n = 1.0 / float(n)
    for b in range(n_bootstrap):
        m = is_last[b]
        tp_m = tps[b, m]
        fp_m = fps[b, m]
        prec = tp_m / (tp_m + fp_m)
        rec = tp_m * inv_n
        d_rec = np.empty_like(rec)
        d_rec[0] = rec[0]
        d_rec[1:] = rec[1:] - rec[:-1]
        pr_boots[b] = float(np.sum(d_rec * prec))

    def _pack(pt: float, arr_b: np.ndarray) -> dict[str, float]:
        lo, hi = np.percentile(arr_b, [2.5, 97.5])
        return {
            "mean": round(pt, 6),
            "ci95_low": round(float(lo), 6),
            "ci95_high": round(float(hi), 6),
        }

    return {
        "n_pairs": n,
        "pairwise_win_rate": _pack(point["pairwise_win_rate"], w_boots),
        "pooled_auroc": _pack(point["pooled_auroc"], roc_boots),
        "pooled_pr_auc": _pack(point["pooled_pr_auc"], pr_boots),
        "fail_mean": round(point["fail_mean"], 6),
        "pass_mean": round(point["pass_mean"], 6),
    }
