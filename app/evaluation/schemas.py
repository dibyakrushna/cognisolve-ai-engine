"""Pydantic schemas for evaluation datasets, metrics, results, and regressions."""

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class EvaluationMode(str, Enum):
    """Execution mode for an evaluation run."""

    OFFLINE = "offline"
    RUNTIME = "runtime"


class MetricKind(str, Enum):
    """Distinguishes deterministic checks from LLM-as-a-judge metrics."""

    DETERMINISTIC = "deterministic"
    LLM_BASED = "llm_based"


class DatasetSample(BaseModel):
    """Single dataset item used in offline or regression evaluation."""

    sample_id: str = Field(..., min_length=1)
    input_ref: str = Field(..., description="Reference to input prompt or image fixture.")
    expected_output: str | None = None
    expected_answer: str | None = None
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MetricResult(BaseModel):
    """Outcome produced by a single evaluation metric."""

    metric_name: str = Field(..., min_length=1)
    kind: MetricKind
    score: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    reason: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvaluationResult(BaseModel):
    """Aggregated evaluation result for one sample or pipeline execution."""

    evaluation_id: str = Field(..., min_length=1)
    sample_id: str | None = None
    mode: EvaluationMode = EvaluationMode.OFFLINE
    metrics: list[MetricResult] = Field(default_factory=list)
    overall_score: float = Field(..., ge=0.0, le=1.0)
    passed: bool
    evaluated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    correlation_id: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_overall_consistency(self) -> "EvaluationResult":
        if self.passed and any(not m.passed for m in self.metrics):
            raise ValueError("EvaluationResult cannot pass when any metric failed.")
        return self


class RegressionSummary(BaseModel):
    """Comparison summary between a baseline and candidate evaluation run."""

    baseline_run_id: str = Field(..., min_length=1)
    candidate_run_id: str = Field(..., min_length=1)
    baseline_score: float = Field(..., ge=0.0, le=1.0)
    candidate_score: float = Field(..., ge=0.0, le=1.0)
    score_delta: float
    tolerance: float = Field(..., ge=0.0, le=1.0)
    regressed: bool
    metric_deltas: dict[str, float] = Field(default_factory=dict)
