"""Integration placeholder for DeepEval (not implemented in Phase 1).

No DeepEval dependency is installed or imported here.
"""

from abc import ABC, abstractmethod
from typing import Any

from app.evaluation.schemas import MetricResult


class DeepEvalAdapterHook(ABC):
    """Adapter boundary for future DeepEval metric integrations."""

    @abstractmethod
    async def run_metric(
        self,
        *,
        metric_name: str,
        actual_output: str,
        expected_output: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> MetricResult:
        """Execute a DeepEval metric and map it to a provider-agnostic MetricResult."""
