"""Evaluation dataset and benchmark regression runners (Phase 3)."""

from evals.runners.benchmark_runner import (
    MetricComparison,
    RegressionComparisonReport,
    compare_reports,
    load_report,
)
from evals.runners.dataset_runner import (
    AggregateQualityMetrics,
    EvaluationDatasetRecord,
    EvaluationReport,
    ImmutableGroundTruth,
    SampleEvaluationResult,
    build_evaluation_report,
    compute_file_sha256,
    evaluate_record,
    load_jsonl_dataset,
    load_predictions_jsonl,
    save_report,
)

__all__ = [
    "AggregateQualityMetrics",
    "EvaluationDatasetRecord",
    "EvaluationReport",
    "ImmutableGroundTruth",
    "MetricComparison",
    "RegressionComparisonReport",
    "SampleEvaluationResult",
    "build_evaluation_report",
    "compare_reports",
    "compute_file_sha256",
    "evaluate_record",
    "load_jsonl_dataset",
    "load_predictions_jsonl",
    "load_report",
    "save_report",
]
