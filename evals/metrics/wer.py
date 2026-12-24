"""Deterministic Word Error Rate (WER) metric preserving mathematical tokens."""

from evals.metrics.cer import levenshtein_distance, normalize_text_preserving_math


def tokenize_preserving_math(text: str) -> list[str]:
    """Split text on whitespace after math-preserving normalization."""
    normalized = normalize_text_preserving_math(text)
    if not normalized:
        return []
    return normalized.split(" ")


def compute_wer(reference: str, hypothesis: str) -> float:
    """Compute Word Error Rate (token edit distance / len(reference_tokens)).

    Returns 0.0 when both are empty, and 1.0 when reference is empty but
    hypothesis contains tokens. Values may exceed 1.0 for long insertions.
    """
    ref_tokens = tokenize_preserving_math(reference)
    hyp_tokens = tokenize_preserving_math(hypothesis)
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    return round(levenshtein_distance(ref_tokens, hyp_tokens) / len(ref_tokens), 6)
