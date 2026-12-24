"""Tests for evaluation schemas and metric interface contracts."""

from pydantic import ValidationError
import pytest

from app.evaluation import (
    EvaluationConfig,
    EvaluationMode,
    EvaluationResult,
    Metric,
    MetricKind,
    MetricResult,
)


def test_evaluation_result_schema_validation_pass() -> None:
    metric = MetricResult(
        metric_name="exact_answer_match",
        kind=MetricKind.DETERMINISTIC,
        score=1.0,
        threshold=0.8,
        passed=True,
    )
    result = EvaluationResult(
        evaluation_id="eval_001",
        sample_id="sample_001",
        mode=EvaluationMode.OFFLINE,
        metrics=[metric],
        overall_score=1.0,
        passed=True,
    )
    assert result.passed is True
    assert result.metrics[0].kind == MetricKind.DETERMINISTIC


def test_evaluation_result_rejects_pass_with_failed_metric() -> None:
    failed_metric = MetricResult(
        metric_name="reasoning_clarity",
        kind=MetricKind.LLM_BASED,
        score=0.4,
        threshold=0.8,
        passed=False,
    )
    with pytest.raises(ValidationError):
        EvaluationResult(
            evaluation_id="eval_002",
            metrics=[failed_metric],
            overall_score=0.4,
            passed=True,
        )


def test_evaluation_result_rejects_out_of_range_score() -> None:
    with pytest.raises(ValidationError):
        EvaluationResult(
            evaluation_id="eval_003",
            overall_score=1.2,
            passed=True,
        )


def test_evaluation_config_defaults() -> None:
    cfg = EvaluationConfig()
    assert cfg.enabled is False
    assert cfg.mode == "offline"
    assert cfg.deepeval_enabled is False


def test_metric_interface_is_abstract() -> None:
    with pytest.raises(TypeError):
        Metric()  # type: ignore[abstract]


async def test_metric_interface_contract() -> None:
    class ExactMatchMetric(Metric):
        @property
        def name(self) -> str:
            return "exact_match"

        @property
        def kind(self) -> MetricKind:
            return MetricKind.DETERMINISTIC

        async def compute(self, *, actual_output: str, expected_output=None, context=None) -> MetricResult:
            matched = actual_output.strip() == (expected_output or "").strip()
            score = 1.0 if matched else 0.0
            return MetricResult(
                metric_name=self.name,
                kind=self.kind,
                score=score,
                threshold=1.0,
                passed=matched,
            )

    metric = ExactMatchMetric()
    res = await metric.compute(actual_output="B", expected_output="B")
    assert res.passed is True
    assert res.score == 1.0
