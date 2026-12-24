"""Deterministic evaluation metrics for Cognisolve extraction (Phase 3)."""

from evals.metrics.cer import (
    TextEvaluationResult,
    compute_cer,
    compute_exact_match,
    compute_normalized_match,
    levenshtein_distance,
    normalize_text_preserving_math,
)
from evals.metrics.math_accuracy import (
    ExpressionMatchResult,
    MathAccuracyResult,
    evaluate_math_accuracy,
)
from evals.metrics.mcq_accuracy import MCQAccuracyResult, evaluate_mcq_accuracy
from evals.metrics.operational_metrics import (
    AggregateOperationalMetrics,
    SampleOperationalMetrics,
    aggregate_operational_metrics,
)
from evals.metrics.streaming_metrics import (
    EXPECTED_SUCCESS_SEQUENCE,
    StreamingEvaluationResult,
    evaluate_sse_stream,
)
from evals.metrics.structural_accuracy import (
    StructuralAccuracyResult,
    evaluate_structural_accuracy,
)
from evals.metrics.wer import compute_wer, tokenize_preserving_math

__all__ = [
    "AggregateOperationalMetrics",
    "EXPECTED_SUCCESS_SEQUENCE",
    "ExpressionMatchResult",
    "MCQAccuracyResult",
    "MathAccuracyResult",
    "SampleOperationalMetrics",
    "StreamingEvaluationResult",
    "StructuralAccuracyResult",
    "TextEvaluationResult",
    "aggregate_operational_metrics",
    "compute_cer",
    "compute_exact_match",
    "compute_normalized_match",
    "compute_wer",
    "evaluate_math_accuracy",
    "evaluate_mcq_accuracy",
    "evaluate_sse_stream",
    "evaluate_structural_accuracy",
    "levenshtein_distance",
    "normalize_text_preserving_math",
    "tokenize_preserving_math",
]
