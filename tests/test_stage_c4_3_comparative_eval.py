"""Stage C4.3 offline tests for paired v1.0.0 vs v3.0.0 comparative evaluation."""

import pytest

from app.reasoning.prompts import REASONING_PROMPT_VERSION, REASONING_PROMPT_VERSION_V3
from app.reasoning.schemas import (
    ReasoningResponse,
    ReasoningResult,
    ReasoningUsageMetadata,
    SolutionStatus,
)
from evals.runners.comparative_eval_runner import (
    build_paired_inputs,
    evaluate_paired_responses,
    load_comparative_cases,
)


def _make_resp(
    req_id: str,
    ver: str,
    answer: str | None,
    *,
    status: SolutionStatus = SolutionStatus.SOLVED,
    evidence_ids: list[str] | None = None,
    sub_answers: list[dict] | None = None,
    in_tok: int | None = None,
    out_tok: int | None = None,
    lat_ms: float | None = None,
) -> ReasoningResponse:
    return ReasoningResponse(
        request_id=req_id,
        solution_status=status,
        reasoning=ReasoningResult(
            interpreted_question="Test",
            proposed_final_answer=answer,
            solution_status=status,
            evidence_used_ids=evidence_ids or [],
            sub_answers=sub_answers or [],
        ),
        usage=ReasoningUsageMetadata(
            provider="mock",
            model="mock",
            prompt_version=ver,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=lat_ms,
        ),
    )


def test_c4_3_dataset_splits_and_holdout_protection() -> None:
    dev = load_comparative_cases("dev")
    val = load_comparative_cases("validation")
    assert len(dev) == 14
    assert len(val) == 14
    assert {c.case_id for c in dev}.isdisjoint({c.case_id for c in val})
    assert {c.question_text for c in dev}.isdisjoint({c.question_text for c in val})

    with pytest.raises(PermissionError):
        load_comparative_cases("holdout", allow_holdout=False)

    hold = load_comparative_cases("holdout", allow_holdout=True)
    assert len(hold) == 14
    assert {c.case_id for c in hold}.isdisjoint({c.case_id for c in dev})
    assert {c.case_id for c in hold}.isdisjoint({c.case_id for c in val})


def test_c4_3_paired_inputs_identical_and_no_leakage() -> None:
    dev = load_comparative_cases("dev")
    passage_case = next(c for c in dev if c.category == "language_shared_passage")
    ext, ctx, (v1_sys, v1_user), (v3_sys, v3_user) = build_paired_inputs(passage_case)
    assert ext.question_id == passage_case.case_id
    assert len(ctx.shared_contexts) == 1
    assert "Unrelated text" not in v1_user
    assert "Unrelated text" not in v3_user
    assert "2015" in v3_user
    assert "2015" not in v1_user
    assert "domain-neutral" in v3_sys
    assert v1_sys != v3_sys


def test_c4_3_offline_comparison_no_fabricated_metrics_or_leakage() -> None:
    dev = load_comparative_cases("dev")
    report = evaluate_paired_responses(dev, execution_label="offline_mock_or_fixture")
    assert report.execution_label == "offline_mock_or_fixture"
    assert report.baseline_v1.automated_answer_accuracy is None
    assert report.candidate_v3.automated_answer_accuracy is None
    assert report.baseline_v1.total_input_tokens is None
    assert report.candidate_v3.p50_latency_ms is None
    assert report.baseline_v1.unreferenced_leakage_count == 0
    assert report.candidate_v3.unreferenced_leakage_count == 0
    assert report.baseline_v1.explanation_quality == "human_review_required"
    assert report.candidate_v3.explanation_quality == "human_review_required"
    assert report.baseline_v1.missing_or_error_count == 14
    assert report.candidate_v3.missing_or_error_count == 14


def test_c4_3_false_verified_abstention_and_hallucinated_ids_tracked() -> None:
    dev = load_comparative_cases("dev")
    math_c = next(c for c in dev if c.category == "math_quantitative")
    unc_c = next(c for c in dev if c.category == "uncertain_extraction")

    r1 = {
        math_c.case_id: _make_resp(math_c.case_id, REASONING_PROMPT_VERSION, "999"),
        unc_c.case_id: _make_resp(unc_c.case_id, REASONING_PROMPT_VERSION, "5", status=SolutionStatus.SOLVED),
    }
    r3 = {
        math_c.case_id: _make_resp(
            math_c.case_id, REASONING_PROMPT_VERSION_V3, math_c.expected_answer, evidence_ids=["ev_fake"]
        ),
        unc_c.case_id: _make_resp(unc_c.case_id, REASONING_PROMPT_VERSION_V3, None, status=SolutionStatus.AMBIGUOUS),
    }
    v1_ver = {math_c.case_id: "verified"}
    v3_ver = {math_c.case_id: "verified"}

    report = evaluate_paired_responses(
        [math_c, unc_c],
        responses_v1=r1,
        responses_v3=r3,
        verifications_v1=v1_ver,
        verifications_v3=v3_ver,
    )
    assert report.baseline_v1.false_verified_count == 1
    assert report.candidate_v3.false_verified_count == 0
    assert report.baseline_v1.false_confident_count == 1
    assert report.candidate_v3.appropriate_abstention_count == 1
    assert report.candidate_v3.hallucinated_id_total == 1
    assert report.paired_deltas["false_verified_delta"] == -1
    assert report.paired_deltas["answer_accuracy_delta"] == 1.0


def test_c4_3_reproducible_aggregates_and_missing_ops() -> None:
    dev = load_comparative_cases("dev")
    r1 = evaluate_paired_responses(dev)
    r2 = evaluate_paired_responses(dev)
    assert r1.baseline_v1.avg_estimated_input_bytes == r2.baseline_v1.avg_estimated_input_bytes
    assert r1.candidate_v3.avg_estimated_input_bytes == r2.candidate_v3.avg_estimated_input_bytes
    assert r1.paired_deltas == r2.paired_deltas
