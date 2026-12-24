"""Abstract interfaces for metrics, evaluators, dataset loaders, and regression checks."""

from abc import ABC, abstractmethod
from typing import Any

from app.evaluation.schemas import (
    DatasetSample,
    EvaluationMode,
    EvaluationResult,
    MetricKind,
    MetricResult,
    RegressionSummary,
)


class Metric(ABC):
    """Provider-independent contract for deterministic or LLM-based evaluation metrics."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique identifier for this metric."""

    @property
    @abstractmethod
    def kind(self) -> MetricKind:
        """Whether the metric is deterministic or LLM-based."""

    @abstractmethod
    async def compute(
        self,
        *,
        actual_output: str,
        expected_output: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> MetricResult:
        """Compute a normalized [0.0, 1.0] metric result."""


class Evaluator(ABC):
    """Contract for orchestrating one or more metrics over a pipeline output."""

    @abstractmethod
    async def evaluate(
        self,
        *,
        sample: DatasetSample,
        actual_output: str,
        mode: EvaluationMode = EvaluationMode.OFFLINE,
        context: dict[str, Any] | None = None,
    ) -> EvaluationResult:
        """Evaluate an output against configured metrics and return an EvaluationResult."""


class DatasetLoader(ABC):
    """Stateless interface for loading evaluation datasets without a database."""

    @abstractmethod
    async def load(self, source: str) -> list[DatasetSample]:
        """Load dataset samples from a file path, URI, or fixture identifier."""


class RegressionEvaluator(ABC):
    """Contract for comparing candidate evaluation results against a baseline."""

    @abstractmethod
    async def compare(
        self,
        *,
        baseline_run_id: str,
        candidate_run_id: str,
        baseline_results: list[EvaluationResult],
        candidate_results: list[EvaluationResult],
    ) -> RegressionSummary:
        """Compare baseline and candidate results and detect regressions."""
