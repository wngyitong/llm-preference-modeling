import math
import re
from typing import Dict, List

import numpy as np
import pandas as pd

from .text_utils import clean_text

REFUSAL_PATTERNS = [
    r"\bi can(?:not|'t)\b",
    r"\bi'm sorry\b",
    r"\bas an ai\b",
    r"\bi do not have\b",
    r"\bi don't have\b",
    r"\bunable to\b",
    r"\bnot able to\b",
    r"\bi cannot assist\b",
]


def _safe_len(text: str) -> int:
    return len(text) if text else 0


def _word_count(text: str) -> int:
    return len(re.findall(r"\w+", text or ""))


def _line_count(text: str) -> int:
    if not text:
        return 0
    return text.count("\n") + 1


def _count_pattern(text: str, pattern: str) -> int:
    return len(re.findall(pattern, text or "", flags=re.IGNORECASE))


def _jaccard_words(a: str, b: str) -> float:
    set_a = set(re.findall(r"\w+", (a or "").lower()))
    set_b = set(re.findall(r"\w+", (b or "").lower()))
    if not set_a and not set_b:
        return 0.0
    return len(set_a & set_b) / max(1, len(set_a | set_b))


def _ratio(x: float, y: float) -> float:
    return float(x) / float(y + 1e-6)


def _log1p(x: float) -> float:
    return math.log1p(max(float(x), 0.0))


def extract_row_features(prompt: str, response_a: str, response_b: str) -> Dict[str, float]:
    p = clean_text(prompt)
    a = clean_text(response_a)
    b = clean_text(response_b)

    p_chars, a_chars, b_chars = _safe_len(p), _safe_len(a), _safe_len(b)
    p_words, a_words, b_words = _word_count(p), _word_count(a), _word_count(b)
    a_lines, b_lines = _line_count(a), _line_count(b)

    a_code = _count_pattern(a, r"```|\bdef\b|\bclass\b|\bimport\b|\breturn\b|;")
    b_code = _count_pattern(b, r"```|\bdef\b|\bclass\b|\bimport\b|\breturn\b|;")
    a_md = _count_pattern(a, r"(^|\n)\s*[-*]\s+|(^|\n)\s*\d+\.\s+|#{1,6}\s")
    b_md = _count_pattern(b, r"(^|\n)\s*[-*]\s+|(^|\n)\s*\d+\.\s+|#{1,6}\s")
    a_refusal = sum(_count_pattern(a, pat) for pat in REFUSAL_PATTERNS)
    b_refusal = sum(_count_pattern(b, pat) for pat in REFUSAL_PATTERNS)

    feats = {
        "prompt_log_chars": _log1p(p_chars),
        "prompt_log_words": _log1p(p_words),
        "a_log_chars": _log1p(a_chars),
        "b_log_chars": _log1p(b_chars),
        "a_log_words": _log1p(a_words),
        "b_log_words": _log1p(b_words),
        "a_log_lines": _log1p(a_lines),
        "b_log_lines": _log1p(b_lines),
        "char_diff_a_minus_b": _log1p(abs(a_chars - b_chars)) * (1.0 if a_chars >= b_chars else -1.0),
        "word_diff_a_minus_b": _log1p(abs(a_words - b_words)) * (1.0 if a_words >= b_words else -1.0),
        "char_ratio_a_over_b": _ratio(a_chars + 1, b_chars + 1),
        "word_ratio_a_over_b": _ratio(a_words + 1, b_words + 1),
        "a_code_count": _log1p(a_code),
        "b_code_count": _log1p(b_code),
        "code_diff_a_minus_b": float(a_code - b_code),
        "a_markdown_count": _log1p(a_md),
        "b_markdown_count": _log1p(b_md),
        "markdown_diff_a_minus_b": float(a_md - b_md),
        "a_refusal_count": float(a_refusal),
        "b_refusal_count": float(b_refusal),
        "refusal_diff_a_minus_b": float(a_refusal - b_refusal),
        "prompt_a_jaccard": _jaccard_words(p, a),
        "prompt_b_jaccard": _jaccard_words(p, b),
        "ab_jaccard": _jaccard_words(a, b),
        "same_response_flag": float(a.strip() == b.strip()),
        "a_empty_flag": float(a_chars == 0),
        "b_empty_flag": float(b_chars == 0),
    }
    return feats


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict[str, float]] = []
    for _, row in df.iterrows():
        rows.append(
            extract_row_features(
                row.get("prompt", ""),
                row.get("response_a", ""),
                row.get("response_b", ""),
            )
        )
    return pd.DataFrame(rows).astype("float32")


def swap_feature_columns(feature_df: pd.DataFrame) -> pd.DataFrame:
    """A/B swap for already extracted feature columns.

    Usually easier: swap response columns in dataframe first and re-extract. This
    helper exists for downstream experiments.
    """
    out = feature_df.copy()
    for a_col in list(out.columns):
        if a_col.startswith("a_"):
            b_col = "b_" + a_col[2:]
            if b_col in out.columns:
                out[a_col], out[b_col] = out[b_col].copy(), out[a_col].copy()
    for col in list(out.columns):
        if col.endswith("_a_minus_b"):
            out[col] = -out[col]
        if col.endswith("_a_over_b"):
            out[col] = 1.0 / (out[col].astype(float) + 1e-6)
    return out


def standardize_features(train_features: np.ndarray, valid_or_test_features: np.ndarray):
    mean = train_features.mean(axis=0, keepdims=True)
    std = train_features.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    return (train_features - mean) / std, (valid_or_test_features - mean) / std, mean, std
