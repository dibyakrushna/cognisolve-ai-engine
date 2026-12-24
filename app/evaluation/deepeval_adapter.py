"""Optional lazy-imported DeepEval adapter.

Never mandatory and never invoked for deterministic OCR, math, MCQ, or SymPy metrics.
"""

from typing import Any

from app.evaluation.deepeval_hook import DeepEvalAdapterHook
from app.evaluation.schemas import MetricKind, MetricResult


class DeepEvalAdapter(DeepEvalAdapterHook):
    """Lazy wrapper around optional DeepEval package (not installed by default)."""

    def __init__(self, *, enabled: bool = False, threshold: float = 0.8) -> None:
        self._enabled = enabled
        self._threshold = threshold

    async def run_metric(
        self,
        *,
        metric_name: str,
        actual_output: str,
        expected_output: str | None = None,
        context: dict[str, Any] | None = None,
    ) -> MetricResult:
        if not self._enabled:
            raise RuntimeError("DeepEval adapter is disabled by configuration.")
        try:
            import deepeval  # type: ignore[import-not-found]  # noqa: F401
        except ImportError as exc:
            raise RuntimeError(
                "Optional dependency 'deepeval' is not installed."
            ) from exc
        raise NotImplementedError(
            f"DeepEval metric '{metric_name}' execution requires explicit metric configuration."
        )

    def unavailable_result(self, metric_name: str, reason: str) -> MetricResult:
        """Helper returning an explicit non-passing MetricResult when unavailable."""
        return MetricResult(
            metric_name=metric_name,
            kind=MetricKind.LLM_BASED,
            score=0.0,
            threshold=self._threshold,
            passed=False,
            reason=reason,
        )
