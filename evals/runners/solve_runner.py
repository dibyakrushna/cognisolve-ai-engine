"""End-to-end solve evaluation record and report builder (Phase 5)."""

from pydantic import BaseModel, ConfigDict, Field

from app.orchestration.schemas import SolveResponse
from evals.metrics.answer_accuracy import AnswerAccuracyResult, evaluate_answer_accuracy
from evals.metrics.verification_metrics import (
    VerificationRateMetrics,
    compute_verification_metrics,
)
from evals.runners.dataset_runner import EvaluationDatasetRecord


class SolveDatasetRecord(EvaluationDatasetRecord):
    """Backward-compatible extension adding optional ground-truth answer fields."""

    model_config = ConfigDict(frozen=True)

    expected_answer: str | None = None
    expected_mcq_option: str | None = None


class SolveSampleEvalResult(BaseModel):
    """Evaluation summary for one SolveResponse against ground truth."""

    test_id: str
    answer_metrics: AnswerAccuracyResult | None = None
    verification_status: str | None = None
    governance_decision: str | None = None
    stopped_early: bool = False


class SolveEvaluationSummary(BaseModel):
    """Aggregated answer accuracy, verification, and governance decision summary."""

    sample_count: int = Field(..., ge=0)
    answer_accuracy_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    early_stop_count: int = Field(default=0, ge=0)
    verification_metrics: VerificationRateMetrics
    governance_decision_counts: dict[str, int] = Field(default_factory=dict)
    samples: list[SolveSampleEvalResult] = Field(default_factory=list)


def evaluate_solve_responses(
    records: list[SolveDatasetRecord],
    responses: dict[str, SolveResponse],
) -> SolveEvaluationSummary:
    """Evaluate a batch of SolveResponse objects deterministically."""
    samples: list[SolveSampleEvalResult] = []
    answer_hits: list[float] = []
    verifications = []
    gov_counts: dict[str, int] = {}
    early_stops = 0

    for record in records:
        resp = responses.get(record.test_id)
        if resp is None:
            continue
        if resp.stopped_early:
            early_stops += 1

        ans_metrics: AnswerAccuracyResult | None = None
        if record.expected_answer is not None or record.expected_mcq_option is not None:
            ans_metrics = evaluate_answer_accuracy(
                expected_answer=record.expected_answer,
                actual_answer=(
                    resp.reasoning.reasoning.proposed_final_answer if resp.reasoning else None
                ),
                expected_mcq_option=record.expected_mcq_option,
                actual_mcq_option=(
                    resp.reasoning.reasoning.selected_mcq_option if resp.reasoning else None
                ),
            )
            answer_hits.append(1.0 if ans_metrics.correct else 0.0)

        ver_status = None
        if resp.verification is not None:
            verifications.append(resp.verification)
            ver_status = resp.verification.status.value

        gov_dec = None
        if resp.governance is not None:
            gov_dec = resp.governance.decision.value
            gov_counts[gov_dec] = gov_counts.get(gov_dec, 0) + 1

        samples.append(
            SolveSampleEvalResult(
                test_id=record.test_id,
                answer_metrics=ans_metrics,
                verification_status=ver_status,
                governance_decision=gov_dec,
                stopped_early=resp.stopped_early,
            )
        )

    rate = round(sum(answer_hits) / len(answer_hits), 6) if answer_hits else None
    return SolveEvaluationSummary(
        sample_count=len(samples),
        answer_accuracy_rate=rate,
        early_stop_count=early_stops,
        verification_metrics=compute_verification_metrics(verifications),
        governance_decision_counts=gov_counts,
        samples=samples,
    )
