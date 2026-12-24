"""Evaluation foundation package (Phase 1)."""

from app.evaluation.config import EvaluationConfig
from app.evaluation.deepeval_hook import DeepEvalAdapterHook
from app.evaluation.interfaces import (
    DatasetLoader,
    Evaluator,
    Metric,
    RegressionEvaluator,
)
from app.evaluation.schemas import (
    DatasetSample,
    EvaluationMode,
    EvaluationResult,
    MetricKind,
    MetricResult,
    RegressionSummary,
)

__all__ = [
    "DatasetLoader",
    "DatasetSample",
    "DeepEvalAdapterHook",
    "EvaluationConfig",
    "EvaluationMode",
    "EvaluationResult",
    "Evaluator",
    "Metric",
    "MetricKind",
    "MetricResult",
    "RegressionEvaluator",
    "RegressionSummary",
]
