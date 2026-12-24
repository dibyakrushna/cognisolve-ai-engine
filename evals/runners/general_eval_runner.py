"""Stage C1 domain-balanced evaluation loader, validator, offline & opt-in live runner.

Usage:
    # Offline baseline (default, zero provider API calls):
    python -m evals.runners.general_eval_runner --split all

    # Opt-in live OpenAI evaluation on a chosen split (NEVER run holdout for tuning):
    python -m evals.runners.general_eval_runner --split dev --live

Safety:
- Never calls external APIs unless `--live` is explicitly passed.
- Never modifies production defaults (`REASONING_PROMPT_VERSION = "1.0.0"`).
- Never treats missing ground truth or manual-rubric items as correct.
- Never prints API keys or raw credentials.
"""

import argparse
import asyncio
from collections import Counter, defaultdict
from datetime import UTC, datetime
import json
from pathlib import Path
import re
from time import perf_counter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.config import get_settings
from app.core.exceptions import AppError, ProviderTimeoutError
from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractedTable,
    ExtractionResponse,
    ExtractionUncertaintyInfo,
    ExtractionUsageMetadata,
    ExtractionValidationResult,
    ImageMetadata,
    MCQOption,
    QuestionType,
)
from app.governance.engine import RuntimePolicyEngine
from app.governance.guardrails import (
    classify_verification_applicability,
    is_verification_applicable,
)
from app.observability.cost import ConfiguredCostTracker
from app.orchestration.service import execute_stage3_verification
from app.providers.openai import OpenAIReasoningProvider
from app.reasoning.service import ReasoningService
from app.verification.sympy_verifier import verify_math_claim
from app.verification.worker import IsolatedVerificationWorker
from evals.metrics.general_metrics import (
    AnswerOutcomeStatus,
    EvaluationMode,
    VerificationIntegritySummary,
    compute_binary_prf,
    compute_chemical_notation_fidelity,
    compute_code_formatting_fidelity,
    compute_element_recall,
    compute_percentile,
    compute_verification_integrity,
    evaluate_general_answer,
)

DEFAULT_DATASET_DIR = Path("evals/datasets/v3_general")
DEFAULT_REPORTS_DIR = Path("evals/reports/generated")

DomainName = Literal[
    "mathematics_algebra",
    "arithmetic_quantitative",
    "physics",
    "chemistry",
    "biology",
    "computer_science",
    "logic_analytical",
    "language_comprehension",
    "general_knowledge",
    "diagram_graph_image",
    "multi_part_mixed",
]
ALL_DOMAINS: tuple[DomainName, ...] = (
    "mathematics_algebra",
    "arithmetic_quantitative",
    "physics",
    "chemistry",
    "biology",
    "computer_science",
    "logic_analytical",
    "language_comprehension",
    "general_knowledge",
    "diagram_graph_image",
    "multi_part_mixed",
)
SplitName = Literal["dev", "validation", "holdout"]
ALL_SPLITS: tuple[SplitName, ...] = ("dev", "validation", "holdout")
InputModality = Literal["extracted_text_fixture", "image_fixture"]
GovernanceExpectation = Literal["PASS", "REVIEW", "BLOCK", "PASS_OR_REVIEW"]


class GeneralEvalRecord(BaseModel):
    """Immutable Stage C1 domain-balanced evaluation record."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    case_id: str = Field(..., min_length=1)
    split: SplitName
    domain: DomainName
    task_type: str = Field(..., min_length=1)
    question_text: str = Field(..., min_length=1)
    question_type: QuestionType = QuestionType.UNKNOWN
    subject: str | None = None
    input_modality: InputModality = "extracted_text_fixture"
    image_fixture_path: str | None = None
    mcq_options: tuple[MCQOption, ...] = Field(default_factory=tuple)
    mathematical_expressions: tuple[str, ...] = Field(default_factory=tuple)
    tables: tuple[ExtractedTable, ...] = Field(default_factory=tuple)
    diagram_descriptions: tuple[str, ...] = Field(default_factory=tuple)
    expected_answer: str | None = None
    accepted_answer_variants: tuple[str, ...] = Field(default_factory=tuple)
    expected_mcq_option: str | None = None
    evaluation_mode: EvaluationMode
    numeric_tolerance: float | None = Field(default=None, ge=0.0)
    evaluation_rubric: str | None = None
    sub_questions: tuple[str, ...] = Field(default_factory=tuple)
    shared_context: str | None = None
    code_snippet: str | None = None
    chemical_notation: tuple[str, ...] = Field(default_factory=tuple)
    expected_verification_applicable: bool
    expected_deterministic_verification: bool
    expected_governance_behavior: GovernanceExpectation = "PASS_OR_REVIEW"
    explanation_requirements: tuple[str, ...] = Field(default_factory=tuple)
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    ground_truth_provenance: str = Field(..., min_length=1)
    has_uncertainty: bool = False


class SplitValidationReport(BaseModel):
    """Cross-split dataset integrity check summary."""

    valid: bool
    total_records: int
    counts_by_split: dict[str, int]
    counts_by_domain: dict[str, int]
    counts_by_split_domain: dict[str, dict[str, int]]
    duplicate_case_ids: list[str] = Field(default_factory=list)
    cross_split_question_overlaps: list[str] = Field(default_factory=list)
    missing_provenance_ids: list[str] = Field(default_factory=list)
    missing_ground_truth_ids: list[str] = Field(default_factory=list)
    image_fixture_count: int = 0
    extracted_text_fixture_count: int = 0
    manual_or_rubric_count: int = 0
    errors: list[str] = Field(default_factory=list)


class CaseEvalOutcome(BaseModel):
    """Per-case outcome recorded without silently dropping failures or skips."""

    case_id: str
    split: SplitName
    domain: DomainName
    task_type: str
    execution_mode: Literal["offline_fixture", "live_openai", "skipped", "error"]
    answer_status: AnswerOutcomeStatus
    expected_verification_applicable: bool
    actual_verification_applicable: bool
    actual_applicability_verdict: str | None = None
    verifier_status: str | None = None
    governance_decision: str | None = None
    code_fidelity: float | None = None
    chemical_fidelity: float | None = None
    sub_question_recall: float | None = None
    latency_ms: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_usd: float | None = None
    timed_out: bool = False
    error_code: str | None = None


class GeneralEvalReport(BaseModel):
    """Separated multi-category Stage C1 evaluation report."""

    report_version: str = "1.0.0"
    dataset_version: str = "v3_general"
    mode: Literal["offline", "live"]
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    splits_evaluated: list[str]
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    split_validation: SplitValidationReport
    execution_counts: dict[str, int]
    understanding_metrics: dict[str, Any]
    extraction_metrics: dict[str, Any]
    answer_metrics: dict[str, Any]
    verification_overall: VerificationIntegritySummary
    verification_math_applicable: VerificationIntegritySummary
    verification_non_math: VerificationIntegritySummary
    governance_counts_overall: dict[str, int]
    governance_counts_math: dict[str, int]
    governance_counts_non_math: dict[str, int]
    operational_metrics: dict[str, Any]
    by_domain: dict[str, dict[str, Any]]
    unsupported_or_manual_notes: list[str]
    cases: list[CaseEvalOutcome]


def _normalize_question_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def load_split_records(dataset_dir: Path, split: SplitName) -> list[GeneralEvalRecord]:
    """Load and Pydantic-validate one split JSONL file in deterministic order."""
    path = dataset_dir / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset split file: {path}")
    records: list[GeneralEvalRecord] = []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
                record = GeneralEvalRecord.model_validate(payload)
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(f"Invalid record in {path}:{line_no}: {exc}") from exc
            if record.split != split:
                raise ValueError(
                    f"Record {record.case_id} in {path}:{line_no} declares split='{record.split}' "
                    f"expected '{split}'."
                )
            records.append(record)
    return records


def validate_splits(records: list[GeneralEvalRecord]) -> SplitValidationReport:
    """Validate duplicate IDs, cross-split overlaps, provenance, and ground truth."""
    counts_by_split: Counter[str] = Counter()
    counts_by_domain: Counter[str] = Counter()
    counts_by_split_domain: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    seen_ids: set[str] = set()
    dup_ids: list[str] = []
    q_to_splits: dict[str, set[str]] = defaultdict(set)
    missing_prov: list[str] = []
    missing_gt: list[str] = []
    errors: list[str] = []

    image_count = 0
    text_fixture_count = 0
    manual_count = 0

    for r in records:
        counts_by_split[r.split] += 1
        counts_by_domain[r.domain] += 1
        counts_by_split_domain[r.split][r.domain] += 1

        if r.case_id in seen_ids:
            dup_ids.append(r.case_id)
        seen_ids.add(r.case_id)

        q_key = _normalize_question_key(r.question_text)
        q_to_splits[q_key].add(r.split)

        if not r.ground_truth_provenance.strip():
            missing_prov.append(r.case_id)

        if r.evaluation_mode == "manual_or_rubric_required":
            manual_count += 1
        elif r.evaluation_mode == "mcq_exact":
            if not r.expected_mcq_option:
                missing_gt.append(r.case_id)
        elif not r.expected_answer:
            missing_gt.append(r.case_id)

        if r.input_modality == "image_fixture":
            image_count += 1
        else:
            text_fixture_count += 1

    overlaps = sorted(k for k, sp in q_to_splits.items() if len(sp) > 1)
    if dup_ids:
        errors.append(f"Duplicate case IDs: {dup_ids}")
    if overlaps:
        errors.append(f"Cross-split question overlaps detected: {len(overlaps)}")
    if missing_prov:
        errors.append(f"Missing ground_truth_provenance: {missing_prov}")
    if missing_gt:
        errors.append(f"Missing required expected answer/option: {missing_gt}")

    return SplitValidationReport(
        valid=not errors,
        total_records=len(records),
        counts_by_split=dict(sorted(counts_by_split.items())),
        counts_by_domain=dict(sorted(counts_by_domain.items())),
        counts_by_split_domain={
            sp: dict(sorted(doms.items())) for sp, doms in sorted(counts_by_split_domain.items())
        },
        duplicate_case_ids=dup_ids,
        cross_split_question_overlaps=overlaps,
        missing_provenance_ids=missing_prov,
        missing_ground_truth_ids=missing_gt,
        image_fixture_count=image_count,
        extracted_text_fixture_count=text_fixture_count,
        manual_or_rubric_count=manual_count,
        errors=errors,
    )


def _record_to_extraction_response(record: GeneralEvalRecord) -> ExtractionResponse:
    q = ExtractedQuestion(
        question_id=record.case_id,
        question_text=record.question_text,
        question_type=record.question_type,
        subject=record.subject,
        mcq_options=list(record.mcq_options),
        mathematical_expressions=list(record.mathematical_expressions),
        tables=list(record.tables),
        diagram_descriptions=list(record.diagram_descriptions),
        has_uncertainty=record.has_uncertainty,
        uncertainty_summary="Fixture marked uncertain." if record.has_uncertainty else None,
    )
    return ExtractionResponse(
        request_id=f"c1-{record.case_id}",
        status="needs_review" if record.has_uncertainty else "completed",
        extraction=q,
        validation=ExtractionValidationResult(
            is_valid=True,
            needs_review=record.has_uncertainty,
            status="needs_review" if record.has_uncertainty else "valid",
        ),
        uncertainty=ExtractionUncertaintyInfo(
            has_uncertainty=record.has_uncertainty,
            summary="Fixture marked uncertain." if record.has_uncertainty else None,
        ),
        usage=ExtractionUsageMetadata(
            provider="offline_fixture", model="offline_fixture", prompt_version="v3_general"
        ),
        image=ImageMetadata(
            original_format="PNG",
            mime_type="image/png",
            original_width=100,
            original_height=100,
            processed_width=100,
            processed_height=100,
            original_bytes=100,
            processed_bytes=100,
        ),
    )


def _build_report(
    *,
    mode: Literal["offline", "live"],
    splits_evaluated: list[str],
    split_validation: SplitValidationReport,
    cases: list[CaseEvalOutcome],
    provider: str | None = None,
    model: str | None = None,
    prompt_version: str | None = None,
) -> GeneralEvalReport:
    exec_counts = dict(sorted(Counter(c.execution_mode for c in cases).items()))
    ans_counts = dict(sorted(Counter(c.answer_status for c in cases).items()))

    # Answer accuracy excludes manual_or_rubric_required, missing_ground_truth, skipped.
    scored = [c for c in cases if c.answer_status in ("correct", "incorrect", "unparseable")]
    correct_n = sum(1 for c in scored if c.answer_status == "correct")
    answer_acc = round(correct_n / len(scored), 6) if scored else None

    # Understanding: applicability agreement & P/R/F1 against independent label.
    app_match = sum(
        1 for c in cases if c.actual_verification_applicable == c.expected_verification_applicable
    )
    app_tp = sum(
        1
        for c in cases
        if c.actual_verification_applicable and c.expected_verification_applicable
    )
    app_fp = sum(
        1
        for c in cases
        if c.actual_verification_applicable and not c.expected_verification_applicable
    )
    app_fn = sum(
        1
        for c in cases
        if not c.actual_verification_applicable and c.expected_verification_applicable
    )
    app_prf = compute_binary_prf(app_tp, app_fp, app_fn)
    uncertain_count = sum(1 for c in cases if c.actual_applicability_verdict == "uncertain")

    code_vals = [c.code_fidelity for c in cases if c.code_fidelity is not None]
    chem_vals = [c.chemical_fidelity for c in cases if c.chemical_fidelity is not None]
    subq_vals = [c.sub_question_recall for c in cases if c.sub_question_recall is not None]

    ver_tuples_all = [
        (c.expected_verification_applicable, c.verifier_status, c.answer_status) for c in cases
    ]
    ver_tuples_math = [r for r in ver_tuples_all if r[0]]
    ver_tuples_non = [r for r in ver_tuples_all if not r[0]]

    gov_all = dict(sorted(Counter(c.governance_decision or "not_run" for c in cases).items()))
    gov_math = dict(
        sorted(
            Counter(
                c.governance_decision or "not_run"
                for c in cases
                if c.expected_verification_applicable
            ).items()
        )
    )
    gov_non = dict(
        sorted(
            Counter(
                c.governance_decision or "not_run"
                for c in cases
                if not c.expected_verification_applicable
            ).items()
        )
    )

    latencies = [c.latency_ms for c in cases if c.latency_ms is not None]
    in_toks = [c.input_tokens for c in cases if c.input_tokens is not None]
    out_toks = [c.output_tokens for c in cases if c.output_tokens is not None]
    tot_toks = [c.total_tokens for c in cases if c.total_tokens is not None]
    costs = [c.estimated_cost_usd for c in cases if c.estimated_cost_usd is not None]
    timeouts = sum(1 for c in cases if c.timed_out)
    errors = sum(1 for c in cases if c.execution_mode == "error")

    by_domain: dict[str, dict[str, Any]] = {}
    for domain in ALL_DOMAINS:
        dom_cases = [c for c in cases if c.domain == domain]
        if not dom_cases:
            continue
        dom_scored = [
            c for c in dom_cases if c.answer_status in ("correct", "incorrect", "unparseable")
        ]
        dom_correct = sum(1 for c in dom_scored if c.answer_status == "correct")
        dom_app_ok = sum(
            1
            for c in dom_cases
            if c.actual_verification_applicable == c.expected_verification_applicable
        )
        by_domain[domain] = {
            "count": len(dom_cases),
            "answer_scored_count": len(dom_scored),
            "answer_accuracy": (
                round(dom_correct / len(dom_scored), 6) if dom_scored else None
            ),
            "manual_or_rubric_count": sum(
                1 for c in dom_cases if c.answer_status == "manual_or_rubric_required"
            ),
            "applicability_agreement_rate": round(dom_app_ok / len(dom_cases), 6),
            "applicability_fp": sum(
                1
                for c in dom_cases
                if c.actual_verification_applicable and not c.expected_verification_applicable
            ),
            "applicability_fn": sum(
                1
                for c in dom_cases
                if not c.actual_verification_applicable and c.expected_verification_applicable
            ),
            "governance_counts": dict(
                sorted(Counter(c.governance_decision or "not_run" for c in dom_cases).items())
            ),
        }

    notes = [
        f"Image fixtures available: {split_validation.image_fixture_count}; "
        f"extracted-text fixtures: {split_validation.extracted_text_fixture_count}. "
        "OCR CER/WER/MCQ/diagram pixel metrics require real annotated image fixtures "
        "and are NOT fabricated here.",
        f"Manual/rubric-graded cases: {split_validation.manual_or_rubric_count} "
        "(excluded from automated answer accuracy).",
        "Explanation completeness/clarity rubric scoring is offline-only and not automated in C1.",
        "This initial 165-case benchmark is a baseline fixture, NOT proof of general-purpose competence.",
    ]

    return GeneralEvalReport(
        mode=mode,
        splits_evaluated=splits_evaluated,
        provider=provider,
        model=model,
        prompt_version=prompt_version,
        split_validation=split_validation,
        execution_counts=exec_counts,
        understanding_metrics={
            "applicability_agreement_rate": round(app_match / len(cases), 6) if cases else None,
            "applicability_precision": app_prf["precision"],
            "applicability_recall": app_prf["recall"],
            "applicability_f1": app_prf["f1"],
            "applicability_false_positives": app_fp,
            "applicability_false_negatives": app_fn,
            "uncertain_classification_count": uncertain_count,
            "uncertain_classification_rate": (
                round(uncertain_count / len(cases), 6) if cases else None
            ),
            "domain_classification_accuracy": None,
            "task_classification_accuracy": None,
            "question_boundary_recall": None,
            "shared_context_accuracy": None,
            "note": "Model-emitted domain/task_intent fields are optional and additive (Stage C2); offline fixtures evaluate deterministic applicability policy.",
        },
        extraction_metrics={
            "image_ocr_cer": None,
            "image_ocr_wer": None,
            "math_notation_fidelity": None,
            "mcq_option_fidelity": None,
            "code_formatting_fidelity_fixture": (
                round(sum(code_vals) / len(code_vals), 6) if code_vals else None
            ),
            "chemical_notation_fidelity_fixture": (
                round(sum(chem_vals) / len(chem_vals), 6) if chem_vals else None
            ),
            "sub_question_boundary_recall_fixture": (
                round(sum(subq_vals) / len(subq_vals), 6) if subq_vals else None
            ),
            "note": "Pixel-level OCR metrics require image_fixture records; fixture fidelity reflects input text only.",
        },
        answer_metrics={
            "status_counts": ans_counts,
            "automated_scored_count": len(scored),
            "automated_correct_count": correct_n,
            "automated_answer_accuracy": answer_acc,
            "manual_or_rubric_count": ans_counts.get("manual_or_rubric_required", 0),
            "missing_ground_truth_count": ans_counts.get("missing_ground_truth", 0),
        },
        verification_overall=compute_verification_integrity(ver_tuples_all),
        verification_math_applicable=compute_verification_integrity(ver_tuples_math),
        verification_non_math=compute_verification_integrity(ver_tuples_non),
        governance_counts_overall=gov_all,
        governance_counts_math=gov_math,
        governance_counts_non_math=gov_non,
        operational_metrics={
            "p50_latency_ms": compute_percentile(latencies, 50.0),
            "p95_latency_ms": compute_percentile(latencies, 95.0),
            "total_input_tokens": sum(in_toks) if in_toks else None,
            "total_output_tokens": sum(out_toks) if out_toks else None,
            "total_tokens": sum(tot_toks) if tot_toks else None,
            "estimated_total_cost_usd": round(sum(costs), 6) if costs else None,
            "timeout_rate": round(timeouts / len(cases), 6) if cases else None,
            "provider_failure_rate": round(errors / len(cases), 6) if cases else None,
        },
        by_domain=by_domain,
        unsupported_or_manual_notes=notes,
        cases=cases,
    )


def run_offline_evaluation(
    *,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    splits: list[SplitName] | None = None,
) -> GeneralEvalReport:
    """Run zero-API-call offline baseline checking split integrity, applicability, and fixtures."""
    selected = splits or list(ALL_SPLITS)
    all_records: list[GeneralEvalRecord] = []
    for sp in ALL_SPLITS:
        all_records.extend(load_split_records(dataset_dir, sp))
    split_val = validate_splits(all_records)

    target_records = [r for r in all_records if r.split in selected]
    outcomes: list[CaseEvalOutcome] = []

    for r in target_records:
        ext_resp = _record_to_extraction_response(r)
        verdict = classify_verification_applicability(ext_resp)
        actual_app = is_verification_applicable(ext_resp)
        ans_status: AnswerOutcomeStatus = (
            "manual_or_rubric_required"
            if r.evaluation_mode == "manual_or_rubric_required"
            else "skipped"
        )
        code_fid = (
            compute_code_formatting_fidelity(r.code_snippet, r.question_text)
            if r.code_snippet
            else None
        )
        chem_fid = (
            compute_chemical_notation_fidelity(r.chemical_notation, r.question_text)
            if r.chemical_notation
            else None
        )
        subq_rec = (
            compute_element_recall(r.sub_questions, r.question_text)
            if r.sub_questions
            else None
        )
        outcomes.append(
            CaseEvalOutcome(
                case_id=r.case_id,
                split=r.split,
                domain=r.domain,
                task_type=r.task_type,
                execution_mode="offline_fixture",
                answer_status=ans_status,
                expected_verification_applicable=r.expected_verification_applicable,
                actual_verification_applicable=actual_app,
                actual_applicability_verdict=verdict.value,
                verifier_status=None,
                governance_decision=None,
                code_fidelity=code_fid,
                chemical_fidelity=chem_fid,
                sub_question_recall=subq_rec,
            )
        )

    return _build_report(
        mode="offline",
        splits_evaluated=list(selected),
        split_validation=split_val,
        cases=outcomes,
    )


async def run_live_evaluation(
    *,
    dataset_dir: Path = DEFAULT_DATASET_DIR,
    splits: list[SplitName] | None = None,
    limit: int | None = None,
) -> GeneralEvalReport:
    """Opt-in live OpenAI evaluation over extracted-text fixtures (reuses app/ services)."""
    selected: list[SplitName] = splits or ["dev"]
    all_records: list[GeneralEvalRecord] = []
    for sp in ALL_SPLITS:
        all_records.extend(load_split_records(dataset_dir, sp))
    split_val = validate_splits(all_records)

    target_records = [r for r in all_records if r.split in selected]
    if limit is not None and limit > 0:
        target_records = target_records[:limit]

    settings = get_settings()
    if not settings.has_openai_key or settings.openai_api_key is None:
        raise RuntimeError("OPENAI_API_KEY is required for --live evaluation.")

    provider = OpenAIReasoningProvider(
        api_key=settings.openai_api_key.get_secret_value(),
        model=settings.openai_model,
        timeout_seconds=min(settings.openai_timeout_seconds, 30.0),
        max_retries=1,
        temperature=0.0,
    )
    reasoning_svc = ReasoningService(
        provider=provider,
        model_name=settings.openai_model,
        prompt_version=settings.reasoning_prompt_version,
    )
    worker = IsolatedVerificationWorker(
        timeout_seconds=max(settings.verification_worker_timeout_seconds, 20.0),
        max_concurrency=1,
    )
    engine = RuntimePolicyEngine()
    cost_tracker = ConfiguredCostTracker.from_json(settings.model_pricing_json)

    outcomes: list[CaseEvalOutcome] = []
    try:
        for r in target_records:
            ext_resp = _record_to_extraction_response(r)
            actual_app = is_verification_applicable(ext_resp)
            t0 = perf_counter()
            try:
                reas = await reasoning_svc.solve(
                    extraction=ext_resp.extraction,
                    request_id=f"c1-{r.case_id}",
                )
                ver, ir_report, _ = await execute_stage3_verification(
                    extraction=ext_resp,
                    reasoning=reas,
                    request_id=f"c1-{r.case_id}",
                    verifier=verify_math_claim,
                    isolated_worker=worker,
                )
                chk = await engine.evaluate_policy(
                    content=reas.reasoning.proposed_final_answer or "",
                    context={
                        "extraction": ext_resp,
                        "reasoning": reas,
                        "verification": ver,
                        "ir_report": ir_report,
                    },
                )
                ans_score = evaluate_general_answer(
                    evaluation_mode=r.evaluation_mode,
                    expected_answer=r.expected_answer,
                    actual_answer=reas.reasoning.proposed_final_answer,
                    accepted_variants=r.accepted_answer_variants,
                    expected_mcq_option=r.expected_mcq_option,
                    actual_mcq_option=reas.reasoning.selected_mcq_option,
                    numeric_tolerance=r.numeric_tolerance,
                )
                est = cost_tracker.estimate_optional(
                    provider="openai",
                    model=settings.openai_model,
                    input_tokens=reas.usage.input_tokens,
                    output_tokens=reas.usage.output_tokens,
                )
                outcomes.append(
                    CaseEvalOutcome(
                        case_id=r.case_id,
                        split=r.split,
                        domain=r.domain,
                        task_type=r.task_type,
                        execution_mode="live_openai",
                        answer_status=ans_score.status,
                        expected_verification_applicable=r.expected_verification_applicable,
                        actual_verification_applicable=actual_app,
                        verifier_status=ver.status.value,
                        governance_decision=chk.decision.value,
                        latency_ms=round((perf_counter() - t0) * 1000.0, 2),
                        input_tokens=reas.usage.input_tokens,
                        output_tokens=reas.usage.output_tokens,
                        total_tokens=reas.usage.total_tokens,
                        estimated_cost_usd=float(est.total_cost) if est is not None else None,
                    )
                )
            except ProviderTimeoutError as exc:
                outcomes.append(
                    CaseEvalOutcome(
                        case_id=r.case_id,
                        split=r.split,
                        domain=r.domain,
                        task_type=r.task_type,
                        execution_mode="error",
                        answer_status="skipped",
                        expected_verification_applicable=r.expected_verification_applicable,
                        actual_verification_applicable=actual_app,
                        latency_ms=round((perf_counter() - t0) * 1000.0, 2),
                        timed_out=True,
                        error_code=exc.error_code,
                    )
                )
            except AppError as exc:
                outcomes.append(
                    CaseEvalOutcome(
                        case_id=r.case_id,
                        split=r.split,
                        domain=r.domain,
                        task_type=r.task_type,
                        execution_mode="error",
                        answer_status="skipped",
                        expected_verification_applicable=r.expected_verification_applicable,
                        actual_verification_applicable=actual_app,
                        latency_ms=round((perf_counter() - t0) * 1000.0, 2),
                        error_code=exc.error_code,
                    )
                )
            except Exception as exc:
                outcomes.append(
                    CaseEvalOutcome(
                        case_id=r.case_id,
                        split=r.split,
                        domain=r.domain,
                        task_type=r.task_type,
                        execution_mode="error",
                        answer_status="skipped",
                        expected_verification_applicable=r.expected_verification_applicable,
                        actual_verification_applicable=actual_app,
                        latency_ms=round((perf_counter() - t0) * 1000.0, 2),
                        error_code=f"unexpected:{type(exc).__name__}",
                    )
                )
    finally:
        await worker.aclose()
        await provider.close()

    return _build_report(
        mode="live",
        splits_evaluated=list(selected),
        split_validation=split_val,
        cases=outcomes,
        provider="openai",
        model=settings.openai_model,
        prompt_version=settings.reasoning_prompt_version,
    )


def format_summary(report: GeneralEvalReport) -> str:
    """Produce a concise human-readable summary of a GeneralEvalReport."""
    sv = report.split_validation
    lines = [
        f"Cognisolve Stage C1 Report ({report.mode.upper()})",
        f"Splits evaluated: {', '.join(report.splits_evaluated)}",
        f"Dataset valid: {sv.valid} | Total: {sv.total_records} | Image fixtures: {sv.image_fixture_count} | Text fixtures: {sv.extracted_text_fixture_count}",
        f"Execution counts: {report.execution_counts}",
        f"Applicability agreement: {report.understanding_metrics['applicability_agreement_rate']} "
        f"(FP={report.understanding_metrics['applicability_false_positives']}, "
        f"FN={report.understanding_metrics['applicability_false_negatives']})",
        f"Answer accuracy (automated only): {report.answer_metrics['automated_answer_accuracy']} "
        f"(scored={report.answer_metrics['automated_scored_count']}, "
        f"manual_or_rubric={report.answer_metrics['manual_or_rubric_count']})",
        f"False VERIFIED count/rate: {report.verification_overall.false_verified_count} / {report.verification_overall.false_verified_rate}",
        f"Governance overall: {report.governance_counts_overall}",
        f"Governance math: {report.governance_counts_math} | non-math: {report.governance_counts_non_math}",
    ]
    return "\n".join(lines)


def save_report(report: GeneralEvalReport, reports_dir: Path = DEFAULT_REPORTS_DIR) -> Path:
    """Persist machine-readable JSON report without overwriting history."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out_path = reports_dir / f"c1_general_{report.mode}_{stamp}.json"
    out_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage C1 domain-balanced evaluation runner.")
    parser.add_argument(
        "--split",
        choices=["dev", "validation", "holdout", "all"],
        default="all",
        help="Dataset split(s) to evaluate.",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Opt in to live billable OpenAI calls (default is offline).",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on live cases.")
    parser.add_argument("--save", action="store_true", help="Save JSON report under evals/reports/generated/.")
    args = parser.parse_args()

    selected: list[SplitName] = list(ALL_SPLITS) if args.split == "all" else [args.split]  # type: ignore[list-item]
    if args.live:
        report = asyncio.run(run_live_evaluation(splits=selected, limit=args.limit))
    else:
        report = run_offline_evaluation(splits=selected)

    if args.save:
        saved = save_report(report)
        print(f"Saved report: {saved}")
    print(format_summary(report))


if __name__ == "__main__":
    main()
