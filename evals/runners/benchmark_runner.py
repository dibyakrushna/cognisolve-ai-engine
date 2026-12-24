"""Regression baseline comparison across models, prompts, and pipeline versions.

Never auto-approves a change based solely on aggregate scores: reports
regressions and improvements explicitly by metric and by category.
"""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from evals.runners.dataset_runner import AggregateQualityMetrics, EvaluationReport

# Metrics where LOWER values are better.
_LOWER_IS_BETTER = frozenset({"mean_cer", "mean_cer_normalized", "mean_wer"})


class MetricComparison(BaseModel):
    """Delta comparison for a single aggregate or per-category metric."""

    metric: str
    category: str = "aggregate"
    baseline: float
    candidate: float
    delta: float
    direction: Literal["improved", "regressed", "unchanged"]


class RegressionComparisonReport(BaseModel):
    """Detailed regression and improvement summary between two evaluation reports."""

    baseline_evaluation_id: str
    candidate_evaluation_id: str
    baseline_model_id: str | None = None
    candidate_model_id: str | None = None
    baseline_prompt_version: str | None = None
    candidate_prompt_version: str | None = None
    baseline_pipeline_version: str | None = None
    candidate_pipeline_version: str | None = None
    tolerance: float = Field(..., ge=0.0, le=1.0)
    has_regressions: bool
    auto_approved: bool = False
    regressions: list[MetricComparison] = Field(default_factory=list)
    improvements: list[MetricComparison] = Field(default_factory=list)
    unchanged_count: int = 0


def _compare_metric_dicts(
    baseline: AggregateQualityMetrics,
    candidate: AggregateQualityMetrics,
    *,
    category: str,
    tolerance: float,
) -> tuple[list[MetricComparison], list[MetricComparison], int]:
    b_map = baseline.model_dump()
    c_map = candidate.model_dump()
    regressions: list[MetricComparison] = []
    improvements: list[MetricComparison] = []
    unchanged = 0

    for metric_name, b_val in b_map.items():
        c_val = c_map.get(metric_name)
        if b_val is None or c_val is None:
            continue
        delta = round(c_val - b_val, 6)
        lower_better = metric_name in _LOWER_IS_BETTER

        if lower_better:
            is_regressed = delta > tolerance
            is_improved = delta < -tolerance
        else:
            is_regressed = delta < -tolerance
            is_improved = delta > tolerance

        if is_regressed:
            regressions.append(
                MetricComparison(
                    metric=metric_name,
                    category=category,
                    baseline=b_val,
                    candidate=c_val,
                    delta=delta,
                    direction="regressed",
                )
            )
        elif is_improved:
            improvements.append(
                MetricComparison(
                    metric=metric_name,
                    category=category,
                    baseline=b_val,
                    candidate=c_val,
                    delta=delta,
                    direction="improved",
                )
            )
        else:
            unchanged += 1

    return regressions, improvements, unchanged


def compare_reports(
    baseline: EvaluationReport,
    candidate: EvaluationReport,
    *,
    tolerance: float = 0.02,
) -> RegressionComparisonReport:
    """Compare candidate against baseline by both aggregate metric and category."""
    regressions: list[MetricComparison] = []
    improvements: list[MetricComparison] = []
    unchanged = 0

    agg_r, agg_i, agg_u = _compare_metric_dicts(
        baseline.aggregate_metrics,
        candidate.aggregate_metrics,
        category="aggregate",
        tolerance=tolerance,
    )
    regressions.extend(agg_r)
    improvements.extend(agg_i)
    unchanged += agg_u

    shared_categories = sorted(
        set(baseline.per_category_metrics) & set(candidate.per_category_metrics)
    )
    for cat in shared_categories:
        cat_r, cat_i, cat_u = _compare_metric_dicts(
            baseline.per_category_metrics[cat],
            candidate.per_category_metrics[cat],
            category=cat,
            tolerance=tolerance,
        )
        regressions.extend(cat_r)
        improvements.extend(cat_i)
        unchanged += cat_u

    return RegressionComparisonReport(
        baseline_evaluation_id=baseline.evaluation_id,
        candidate_evaluation_id=candidate.evaluation_id,
        baseline_model_id=baseline.model_id,
        candidate_model_id=candidate.model_id,
        baseline_prompt_version=baseline.prompt_version,
        candidate_prompt_version=candidate.prompt_version,
        baseline_pipeline_version=baseline.pipeline_version,
        candidate_pipeline_version=candidate.pipeline_version,
        tolerance=tolerance,
        has_regressions=bool(regressions),
        auto_approved=False,
        regressions=regressions,
        improvements=improvements,
        unchanged_count=unchanged,
    )


def load_report(path: Path) -> EvaluationReport:
    """Load an existing EvaluationReport JSON file for baseline comparison."""
    if not path.exists():
        raise FileNotFoundError(f"Baseline report not found: {path}")
    return EvaluationReport.model_validate_json(path.read_text(encoding="utf-8"))
