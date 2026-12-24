"""Deterministic Character Error Rate (CER), Exact Match, and Normalized Text Match.

Normalization rules (strictly math-safe):
1. Apply Unicode NFKC normalization.
2. Collapse consecutive whitespace to a single space and strip leading/trailing spaces.
3. Lowercase alphabetic characters ONLY.
4. Preserve ALL mathematical operators (+, -, *, /, =, <, >, ^, _, \\, {, }, (, ), [, ], √, ±, ≤, ≥, ≠, etc.)
   and numeric characters verbatim.
"""

import re
import unicodedata

from pydantic import BaseModel, Field

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text_preserving_math(text: str) -> str:
    """Normalize whitespace and casing while preserving mathematical operators and symbols."""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip()
    return normalized.lower()


def levenshtein_distance(reference: list[str] | str, hypothesis: list[str] | str) -> int:
    """Compute exact Levenshtein edit distance between two sequences."""
    n, m = len(reference), len(hypothesis)
    if n == 0:
        return m
    if m == 0:
        return n

    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        ref_item = reference[i - 1]
        for j in range(1, m + 1):
            cost = 0 if ref_item == hypothesis[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[m]


def compute_cer(reference: str, hypothesis: str, *, normalize: bool = False) -> float:
    """Compute Character Error Rate (edit_distance / len(reference)).

    Returns 0.0 when both strings are empty, and 1.0 when reference is empty
    but hypothesis is non-empty. Values may exceed 1.0 if hypothesis is much longer.
    """
    ref = normalize_text_preserving_math(reference) if normalize else reference
    hyp = normalize_text_preserving_math(hypothesis) if normalize else hypothesis
    if not ref:
        return 0.0 if not hyp else 1.0
    return round(levenshtein_distance(ref, hyp) / len(ref), 6)


def compute_exact_match(reference: str, hypothesis: str) -> bool:
    """Return True when reference and hypothesis match character-for-character."""
    return reference == hypothesis


def compute_normalized_match(reference: str, hypothesis: str) -> bool:
    """Return True when math-preserving normalized forms match identically."""
    return normalize_text_preserving_math(reference) == normalize_text_preserving_math(hypothesis)


class TextEvaluationResult(BaseModel):
    """Combined deterministic text accuracy metrics for a single sample."""

    cer: float = Field(..., ge=0.0)
    cer_normalized: float = Field(..., ge=0.0)
    exact_match: bool
    normalized_match: bool
