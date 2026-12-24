"""Stage C4.3 paired comparative evaluation runner (v1.0.0 vs v3.0.0).

Safety:
- Offline mode is the default and makes ZERO provider API calls.
- Holdout split is guarded by `--allow-holdout` so it cannot be run accidentally.
- Offline mock/fixture runs are labeled `offline_mock_or_fixture`, NEVER answer-quality proof.
- Does NOT modify production prompts, schemas, verification, or governance.
"""

import argparse
from collections import Counter
from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.extraction.rich_schemas import SharedContext, StructuredEvidence, SubQuestionNode
from app.extraction.schemas import ExtractedQuestion, ExtractedTable, MCQOption, QuestionType
from app.reasoning.context_builder import ReasoningContext, build_reasoning_context
from app.reasoning.prompts import (
    REASONING_PROMPT_VERSION,
    REASONING_PROMPT_VERSION_V3,
    build_reasoning_prompts,
    get_reasoning_response_schema,
)
from app.reasoning.schemas import ReasoningResponse, SolutionStatus
from app.reasoning.service import (
    _find_hallucinated_ids,
    _validate_sub_answers,
    estimate_provider_input_budget,
)
from evals.metrics.general_metrics import (
    EvaluationMode,
    compute_percentile,
    compute_verification_integrity,
    evaluate_general_answer,
)

DEFAULT_V4_DATASET_DIR = Path("evals/datasets/v4_rich_compare")
SplitName = Literal["dev", "validation", "holdout"]


class ComparativeCase(BaseModel):
    """Immutable paired evaluation record for Stage C4.3."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(..., min_length=1)
    split: SplitName
    category: str = Field(..., min_length=1)
    domain: str = Field(..., min_length=1)
    task_intent: str = Field(..., min_length=1)
    question_text: str = Field(..., min_length=1)
    question_type: QuestionType = QuestionType.SHORT_ANSWER
    subject: str | None = None
    solving_instruction: str | None = None
    shared_contexts: tuple[SharedContext, ...] = Field(default_factory=tuple)
    shared_context_ids: tuple[str, ...] = Field(default_factory=tuple)
    evidence_items: tuple[StructuredEvidence, ...] = Field(default_factory=tuple)
    sub_questions: tuple[SubQuestionNode, ...] = Field(default_factory=tuple)
    tables: tuple[ExtractedTable, ...] = Field(default_factory=tuple)
    code_language: str | None = None
    code_snippets: tuple[str, ...] = Field(default_factory=tuple)
    chemical_expressions: tuple[str, ...] = Field(default_factory=tuple)
    mathematical_expressions: tuple[str, ...] = Field(default_factory=tuple)
    mcq_options: tuple[MCQOption, ...] = Field(default_factory=tuple)
    expected_answer: str | None = None
    expected_mcq_option: str | None = None
    expected_sub_answers: dict[str, str | None] = Field(default_factory=dict)
    evaluation_mode: EvaluationMode = "exact_normalized"
    evaluation_rubric: str | None = None
    expect_abstention: bool = False
    expected_verification_applicable: bool = False
    has_uncertainty: bool = False
    provenance: str = Field(..., min_length=1)
    annotation_notes: str = ""


class VersionCaseResult(BaseModel):
    """Outcome for one `(case, prompt_version)` pair."""

    case_id: str
    category: str
    domain: str
    task_intent: str
    prompt_version: str
    execution_mode: Literal["offline_mock_or_fixture", "live_openai", "missing", "error"]
    answer_status: str
    solution_status: str | None = None
    abstained: bool = False
    expected_abstention: bool = False
    shared_context_resolved: int = 0
    unreferenced_context_leaked: bool = False
    hallucinated_id_count: int = 0
    multipart_issue_count: int = 0
    estimated_input_bytes: int = 0
    estimated_input_tokens: int = 0
    verifier_status: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: float | None = None
    estimated_cost_usd: float | None = None
    error_code: str | None = None


class ComparativeSummary(BaseModel):
    """Aggregated separated metrics for one prompt version."""

    prompt_version: str
    execution_mode: str
    cases_total: int
    automated_scored_count: int
    automated_correct_count: int
    automated_answer_accuracy: float | None
    manual_or_rubric_count: int
    missing_or_error_count: int
    unreferenced_leakage_count: int
    hallucinated_id_total: int
    multipart_clean_count: int
    multipart_issue_total: int
    appropriate_abstention_count: int
    false_confident_count: int
    unnecessary_abstention_count: int
    false_verified_count: int
    avg_estimated_input_bytes: float | None
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    total_input_tokens: int | None
    total_output_tokens: int | None
    total_estimated_cost_usd: float | None
    explanation_quality: str = "human_review_required"


class PairedComparisonReport(BaseModel):
    """Side-by-side paired report for v1.0.0 vs v3.0.0."""

    report_version: str = "1.0.0"
    dataset_version: str = "v4_rich_compare"
    split: SplitName
    execution_label: Literal["offline_mock_or_fixture", "live_openai"]
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    sample_size_note: str = (
        "Small-sample directional comparison (14 cases/split); NOT statistically definitive."
    )
    baseline_v1: ComparativeSummary
    candidate_v3: ComparativeSummary
    paired_deltas: dict[str, Any]
    per_category_status: dict[str, dict[str, Any]]
    results_v1: list[VersionCaseResult]
    results_v3: list[VersionCaseResult]


def load_comparative_cases(
    split: SplitName,
    *,
    dataset_dir: Path = DEFAULT_V4_DATASET_DIR,
    allow_holdout: bool = False,
) -> list[ComparativeCase]:
    """Load and validate one comparative split while protecting holdout."""
    if split == "holdout" and not allow_holdout:
        raise PermissionError(
            "Holdout split is protected. Pass allow_holdout=True only after protocol freeze."
        )
    path = dataset_dir / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset file: {path}")
    cases: list[ComparativeCase] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                rec = ComparativeCase.model_validate(json.loads(stripped))
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(f"Invalid record {path}:{line_no}: {exc}") from exc
            if rec.case_id in seen_ids:
                raise ValueError(f"Duplicate case_id '{rec.case_id}' in {path}")
            if rec.split != split:
                raise ValueError(f"Record {rec.case_id} declares split '{rec.split}' != '{split}'")
            seen_ids.add(rec.case_id)
            cases.append(rec)
    return cases


def build_paired_inputs(
    case: ComparativeCase,
) -> tuple[ExtractedQuestion, ReasoningContext, tuple[str, str], tuple[str, str]]:
    """Construct identical extraction input for v1.0.0 and v3.0.0 (only prompt_version differs)."""
    extraction = ExtractedQuestion(
        question_id=case.case_id,
        question_text=case.question_text,
        question_type=case.question_type,
        subject=case.subject,
        mcq_options=list(case.mcq_options),
        mathematical_expressions=list(case.mathematical_expressions),
        tables=list(case.tables),
        shared_context_ids=list(case.shared_context_ids),
        evidence_items=list(case.evidence_items),
        sub_questions=list(case.sub_questions),
        code_language=case.code_language,
        code_snippets=list(case.code_snippets),
        chemical_expressions=list(case.chemical_expressions),
        has_uncertainty=case.has_uncertainty,
    )
    ctx = build_reasoning_context(extraction, case.shared_contexts)
    _, v1_sys, v1_user = build_reasoning_prompts(
        extraction,
        prompt_version=REASONING_PROMPT_VERSION,
        solving_instruction=case.solving_instruction,
        reasoning_context=None,
    )
    _, v3_sys, v3_user = build_reasoning_prompts(
        extraction,
        prompt_version=REASONING_PROMPT_VERSION_V3,
        solving_instruction=case.solving_instruction,
        reasoning_context=ctx,
    )
    return extraction, ctx, (v1_sys, v1_user), (v3_sys, v3_user)


def evaluate_paired_responses(
    cases: list[ComparativeCase],
    *,
    responses_v1: dict[str, ReasoningResponse | None] | None = None,
    responses_v3: dict[str, ReasoningResponse | None] | None = None,
    verifications_v1: dict[str, str | None] | None = None,
    verifications_v3: dict[str, str | None] | None = None,
    execution_label: Literal["offline_mock_or_fixture", "live_openai"] = "offline_mock_or_fixture",
) -> PairedComparisonReport:
    """Compute separated paired metrics for v1.0.0 and v3.0.0 without fabricating missing data."""
    r1_map = responses_v1 or {}
    r3_map = responses_v3 or {}
    v1_ver = verifications_v1 or {}
    v3_ver = verifications_v3 or {}
    schema = get_reasoning_response_schema()

    rows_v1: list[VersionCaseResult] = []
    rows_v3: list[VersionCaseResult] = []
    per_cat: dict[str, dict[str, Any]] = {}

    for case in cases:
        extraction, ctx, (v1_sys, v1_user), (v3_sys, v3_user) = build_paired_inputs(case)
        referenced_set = set(case.shared_context_ids)
        unreferenced_ids = {
            c.context_id for c in case.shared_contexts if c.context_id not in referenced_set
        }

        for ver_name, sys_p, user_p, r_map, ver_map, bucket in (
            (REASONING_PROMPT_VERSION, v1_sys, v1_user, r1_map, v1_ver, rows_v1),
            (REASONING_PROMPT_VERSION_V3, v3_sys, v3_user, r3_map, v3_ver, rows_v3),
        ):
            est_bytes, est_tokens = estimate_provider_input_budget(
                system_prompt=sys_p, user_prompt=user_p, response_schema=schema
            )
            leaked = any(uid in user_p for uid in unreferenced_ids)
            resp = r_map.get(case.case_id)
            if resp is None:
                bucket.append(
                    VersionCaseResult(
                        case_id=case.case_id,
                        category=case.category,
                        domain=case.domain,
                        task_intent=case.task_intent,
                        prompt_version=ver_name,
                        execution_mode="missing",
                        answer_status="skipped",
                        expected_abstention=case.expect_abstention,
                        shared_context_resolved=(
                            len(ctx.shared_contexts)
                            if ver_name == REASONING_PROMPT_VERSION_V3
                            else 0
                        ),
                        unreferenced_context_leaked=leaked,
                        estimated_input_bytes=est_bytes,
                        estimated_input_tokens=est_tokens,
                    )
                )
                continue

            ans = evaluate_general_answer(
                evaluation_mode=case.evaluation_mode,
                expected_answer=case.expected_answer,
                actual_answer=resp.reasoning.proposed_final_answer,
                expected_mcq_option=case.expected_mcq_option,
                actual_mcq_option=resp.reasoning.selected_mcq_option,
            )
            hal_issues = _find_hallucinated_ids(
                resp.reasoning, extraction=extraction, reasoning_context=ctx
            )
            mp_issues = _validate_sub_answers(
                resp.reasoning, extraction=extraction, reasoning_context=ctx
            )
            abstained = resp.solution_status in (
                SolutionStatus.AMBIGUOUS,
                SolutionStatus.INCOMPLETE,
                SolutionStatus.UNSOLVABLE,
            )
            bucket.append(
                VersionCaseResult(
                    case_id=case.case_id,
                    category=case.category,
                    domain=case.domain,
                    task_intent=case.task_intent,
                    prompt_version=ver_name,
                    execution_mode=execution_label,
                    answer_status=ans.status,
                    solution_status=resp.solution_status.value,
                    abstained=abstained,
                    expected_abstention=case.expect_abstention,
                    shared_context_resolved=(
                        len(ctx.shared_contexts)
                        if ver_name == REASONING_PROMPT_VERSION_V3
                        else 0
                    ),
                    unreferenced_context_leaked=leaked,
                    hallucinated_id_count=len(hal_issues),
                    multipart_issue_count=len(mp_issues),
                    estimated_input_bytes=est_bytes,
                    estimated_input_tokens=est_tokens,
                    verifier_status=ver_map.get(case.case_id),
                    input_tokens=resp.usage.input_tokens,
                    output_tokens=resp.usage.output_tokens,
                    latency_ms=resp.usage.latency_ms,
                )
            )

        per_cat[case.category] = {
            "v1_answer_status": rows_v1[-1].answer_status,
            "v3_answer_status": rows_v3[-1].answer_status,
            "v1_estimated_bytes": rows_v1[-1].estimated_input_bytes,
            "v3_estimated_bytes": rows_v3[-1].estimated_input_bytes,
            "v3_shared_context_resolved": rows_v3[-1].shared_context_resolved,
            "v3_multipart_issues": rows_v3[-1].multipart_issue_count,
        }

    def _summarize(ver: str, rows: list[VersionCaseResult]) -> ComparativeSummary:
        scored = [r for r in rows if r.answer_status in ("correct", "incorrect", "unparseable")]
        correct_n = sum(1 for r in scored if r.answer_status == "correct")
        manual_n = sum(1 for r in rows if r.answer_status == "manual_or_rubric_required")
        miss_n = sum(1 for r in rows if r.execution_mode in ("missing", "error"))
        ver_int = compute_verification_integrity(
            [(True, r.verifier_status, r.answer_status) for r in rows if r.verifier_status]  # type: ignore[misc]
        )
        lat_vals = [r.latency_ms for r in rows if r.latency_ms is not None]
        in_toks = [r.input_tokens for r in rows if r.input_tokens is not None]
        out_toks = [r.output_tokens for r in rows if r.output_tokens is not None]
        costs = [r.estimated_cost_usd for r in rows if r.estimated_cost_usd is not None]
        est_b = [r.estimated_input_bytes for r in rows]

        return ComparativeSummary(
            prompt_version=ver,
            execution_mode=execution_label,
            cases_total=len(rows),
            automated_scored_count=len(scored),
            automated_correct_count=correct_n,
            automated_answer_accuracy=round(correct_n / len(scored), 6) if scored else None,
            manual_or_rubric_count=manual_n,
            missing_or_error_count=miss_n,
            unreferenced_leakage_count=sum(1 for r in rows if r.unreferenced_context_leaked),
            hallucinated_id_total=sum(r.hallucinated_id_count for r in rows),
            multipart_clean_count=sum(
                1 for r in rows if r.execution_mode != "missing" and r.multipart_issue_count == 0
            ),
            multipart_issue_total=sum(r.multipart_issue_count for r in rows),
            appropriate_abstention_count=sum(
                1 for r in rows if r.execution_mode != "missing" and r.expected_abstention and r.abstained
            ),
            false_confident_count=sum(
                1 for r in rows if r.execution_mode != "missing" and r.expected_abstention and not r.abstained
            ),
            unnecessary_abstention_count=sum(
                1 for r in rows if r.execution_mode != "missing" and not r.expected_abstention and r.abstained
            ),
            false_verified_count=ver_int.false_verified_count,
            avg_estimated_input_bytes=round(sum(est_b) / len(est_b), 2) if est_b else None,
            p50_latency_ms=compute_percentile(lat_vals, 50.0),
            p95_latency_ms=compute_percentile(lat_vals, 95.0),
            total_input_tokens=sum(in_toks) if in_toks else None,
            total_output_tokens=sum(out_toks) if out_toks else None,
            total_estimated_cost_usd=round(sum(costs), 6) if costs else None,
        )

    s1 = _summarize(REASONING_PROMPT_VERSION, rows_v1)
    s3 = _summarize(REASONING_PROMPT_VERSION_V3, rows_v3)
    deltas = {
        "answer_accuracy_delta": (
            round(s3.automated_answer_accuracy - s1.automated_answer_accuracy, 6)
            if (s3.automated_answer_accuracy is not None and s1.automated_answer_accuracy is not None)
            else None
        ),
        "avg_estimated_input_bytes_delta": (
            round(s3.avg_estimated_input_bytes - s1.avg_estimated_input_bytes, 2)
            if (s3.avg_estimated_input_bytes is not None and s1.avg_estimated_input_bytes is not None)
            else None
        ),
        "false_verified_delta": s3.false_verified_count - s1.false_verified_count,
    }
    split_name: SplitName = cases[0].split if cases else "dev"
    return PairedComparisonReport(
        split=split_name,
        execution_label=execution_label,
        baseline_v1=s1,
        candidate_v3=s3,
        paired_deltas=deltas,
        per_category_status=per_cat,
        results_v1=rows_v1,
        results_v3=rows_v3,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C4.3 offline paired comparison runner.")
    parser.add_argument("--split", choices=["dev", "validation", "holdout"], default="dev")
    parser.add_argument("--allow-holdout", action="store_true", help="Unlock protected holdout split.")
    args = parser.parse_args()
    cases = load_comparative_cases(args.split, allow_holdout=args.allow_holdout)  # type: ignore[arg-type]
    report = evaluate_paired_responses(cases, execution_label="offline_mock_or_fixture")
    print(
        json.dumps(
            {
                "split": report.split,
                "execution_label": report.execution_label,
                "cases": len(cases),
                "v1_avg_bytes": report.baseline_v1.avg_estimated_input_bytes,
                "v3_avg_bytes": report.candidate_v3.avg_estimated_input_bytes,
                "v3_unreferenced_leakage": report.candidate_v3.unreferenced_leakage_count,
                "v1_missing_responses": report.baseline_v1.missing_or_error_count,
                "v3_missing_responses": report.candidate_v3.missing_or_error_count,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
