"""Versioned JSONL dataset loading, immutable validation, and evaluation execution."""

from collections import defaultdict
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.extraction.schemas import ExtractedQuestion, ExtractionResponse
from evals.metrics.cer import (
    TextEvaluationResult,
    compute_cer,
    compute_exact_match,
    compute_normalized_match,
)
from evals.metrics.math_accuracy import MathAccuracyResult, evaluate_math_accuracy
from evals.metrics.mcq_accuracy import MCQAccuracyResult, evaluate_mcq_accuracy
from evals.metrics.operational_metrics import (
    AggregateOperationalMetrics,
    SampleOperationalMetrics,
    aggregate_operational_metrics,
)
from evals.metrics.structural_accuracy import (
    StructuralAccuracyResult,
    evaluate_structural_accuracy,
)
from evals.metrics.wer import compute_wer

DatasetCategory = Literal[
    "mathematics",
    "mcq",
    "science",
    "reasoning",
    "general_knowledge",
    "difficult_images",
]
DatasetDifficulty = Literal["easy", "medium", "hard"]
DatasetSplit = Literal["train", "dev", "test"]


class ImmutableGroundTruth(ExtractedQuestion):
    """Frozen ground-truth extraction schema preventing mutation during evaluation."""

    model_config = ConfigDict(frozen=True)


class EvaluationDatasetRecord(BaseModel):
    """Single validated, immutable JSONL dataset record."""

    model_config = ConfigDict(frozen=True)

    test_id: str = Field(..., min_length=1)
    image_path: str = Field(..., min_length=1)
    image_checksum: str = Field(..., min_length=8)
    category: DatasetCategory
    difficulty: DatasetDifficulty = "medium"
    split: DatasetSplit = "test"
    ground_truth: ImmutableGroundTruth
    tags: tuple[str, ...] = Field(default_factory=tuple)


class SampleEvaluationResult(BaseModel):
    """Complete deterministic evaluation outcome for a single dataset record."""

    test_id: str
    category: str
    difficulty: str
    split: str
    success: bool
    text_metrics: TextEvaluationResult | None = None
    wer: float | None = None
    math_metrics: MathAccuracyResult | None = None
    mcq_metrics: MCQAccuracyResult | None = None
    structural_metrics: StructuralAccuracyResult
    operational: SampleOperationalMetrics
    failure_reasons: list[str] = Field(default_factory=list)


class AggregateQualityMetrics(BaseModel):
    """Mean deterministic extraction metrics computed over evaluated samples."""

    mean_cer: float | None = None
    mean_cer_normalized: float | None = None
    mean_wer: float | None = None
    exact_match_rate: float | None = None
    normalized_match_rate: float | None = None
    mean_operator_accuracy: float | None = None
    mean_sign_accuracy: float | None = None
    mean_superscript_preservation: float | None = None
    mean_subscript_preservation: float | None = None
    mean_fraction_preservation: float | None = None
    mean_root_preservation: float | None = None
    mean_bracket_accuracy: float | None = None
    mean_expression_match_rate: float | None = None
    mcq_option_label_accuracy: float | None = None
    mcq_option_text_accuracy: float | None = None
    mcq_option_mapping_accuracy: float | None = None
    schema_validity_rate: float | None = None
    question_type_accuracy: float | None = None
    subject_accuracy: float | None = None
    uncertainty_reporting_accuracy: float | None = None
    mean_completeness_score: float | None = None


class EvaluationReport(BaseModel):
    """Machine-readable JSON evaluation report persisted without overwriting history."""

    evaluation_id: str
    dataset_path: str
    dataset_version: str = "v1"
    model_id: str | None = None
    prompt_version: str | None = None
    pipeline_version: str = "0.2.0"
    generated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    sample_count: int = Field(..., ge=0)
    success_count: int = Field(..., ge=0)
    failure_count: int = Field(..., ge=0)
    aggregate_metrics: AggregateQualityMetrics
    per_category_metrics: dict[str, AggregateQualityMetrics] = Field(default_factory=dict)
    operational_stats: AggregateOperationalMetrics
    failures: list[SampleEvaluationResult] = Field(default_factory=list)
    samples: list[SampleEvaluationResult] = Field(default_factory=list)
    regression_comparison: dict | None = None


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of an image file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_jsonl_dataset(
    dataset_path: Path,
    *,
    category: str | None = None,
    split: str | None = None,
    limit: int | None = None,
    verify_checksums: bool = False,
) -> list[EvaluationDatasetRecord]:
    """Load and Pydantic-validate immutable evaluation records from a JSONL file."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")

    records: list[EvaluationDatasetRecord] = []
    seen_ids: set[str] = set()

    with dataset_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
                record = EvaluationDatasetRecord.model_validate(data)
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(
                    f"Invalid dataset record at {dataset_path}:{line_no}: {exc}"
                ) from exc

            if record.test_id in seen_ids:
                raise ValueError(f"Duplicate test_id '{record.test_id}' in {dataset_path}.")
            seen_ids.add(record.test_id)

            if category and record.category != category:
                continue
            if split and record.split != split:
                continue

            if verify_checksums:
                img_path = Path(record.image_path)
                if not img_path.exists():
                    raise FileNotFoundError(
                        f"Dataset image missing for '{record.test_id}': {img_path}"
                    )
                actual_sum = compute_file_sha256(img_path)
                if actual_sum != record.image_checksum:
                    raise ValueError(
                        f"Checksum mismatch for '{record.test_id}': "
                        f"expected {record.image_checksum}, got {actual_sum}."
                    )

            records.append(record)
            if limit is not None and len(records) >= limit:
                break

    return records


def load_predictions_jsonl(path: Path) -> dict[str, ExtractionResponse]:
    """Load precomputed ExtractionResponse predictions keyed by test_id/request_id."""
    if not path.exists():
        raise FileNotFoundError(f"Predictions file not found: {path}")

    predictions: dict[str, ExtractionResponse] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                data = json.loads(stripped)
                test_id = data.get("test_id")
                response_data = data.get("response", data)
                resp = ExtractionResponse.model_validate(response_data)
            except (json.JSONDecodeError, ValidationError) as exc:
                raise ValueError(f"Invalid prediction at {path}:{line_no}: {exc}") from exc
            key = str(test_id or resp.request_id)
            predictions[key] = resp
    return predictions


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 6) if values else None


def _aggregate_quality(samples: list[SampleEvaluationResult]) -> AggregateQualityMetrics:
    if not samples:
        return AggregateQualityMetrics()

    cer_vals = [s.text_metrics.cer for s in samples if s.text_metrics]
    cer_norm_vals = [s.text_metrics.cer_normalized for s in samples if s.text_metrics]
    wer_vals = [s.wer for s in samples if s.wer is not None]
    em_vals = [1.0 if s.text_metrics.exact_match else 0.0 for s in samples if s.text_metrics]
    nm_vals = [
        1.0 if s.text_metrics.normalized_match else 0.0 for s in samples if s.text_metrics
    ]

    op_vals = [
        s.math_metrics.operator_accuracy
        for s in samples
        if s.math_metrics and s.math_metrics.operator_accuracy is not None
    ]
    sign_vals = [
        s.math_metrics.sign_accuracy
        for s in samples
        if s.math_metrics and s.math_metrics.sign_accuracy is not None
    ]
    sup_vals = [
        s.math_metrics.superscript_preservation
        for s in samples
        if s.math_metrics and s.math_metrics.superscript_preservation is not None
    ]
    sub_vals = [
        s.math_metrics.subscript_preservation
        for s in samples
        if s.math_metrics and s.math_metrics.subscript_preservation is not None
    ]
    frac_vals = [
        s.math_metrics.fraction_preservation
        for s in samples
        if s.math_metrics and s.math_metrics.fraction_preservation is not None
    ]
    root_vals = [
        s.math_metrics.root_preservation
        for s in samples
        if s.math_metrics and s.math_metrics.root_preservation is not None
    ]
    brk_vals = [
        s.math_metrics.bracket_accuracy
        for s in samples
        if s.math_metrics and s.math_metrics.bracket_accuracy is not None
    ]
    expr_vals = [
        s.math_metrics.expression_match_rate
        for s in samples
        if s.math_metrics and s.math_metrics.expression_match_rate is not None
    ]

    mcq_label = [
        s.mcq_metrics.option_label_accuracy
        for s in samples
        if s.mcq_metrics and s.mcq_metrics.option_label_accuracy is not None
    ]
    mcq_text = [
        s.mcq_metrics.option_text_accuracy
        for s in samples
        if s.mcq_metrics and s.mcq_metrics.option_text_accuracy is not None
    ]
    mcq_map = [
        s.mcq_metrics.option_mapping_accuracy
        for s in samples
        if s.mcq_metrics and s.mcq_metrics.option_mapping_accuracy is not None
    ]

    schema_vals = [1.0 if s.structural_metrics.schema_valid else 0.0 for s in samples]
    qtype_vals = [1.0 if s.structural_metrics.question_type_correct else 0.0 for s in samples]
    subj_vals = [
        1.0 if s.structural_metrics.subject_correct else 0.0
        for s in samples
        if s.structural_metrics.subject_correct is not None
    ]
    unc_vals = [
        1.0 if s.structural_metrics.uncertainty_reporting_correct else 0.0 for s in samples
    ]
    comp_vals = [s.structural_metrics.completeness_score for s in samples]

    return AggregateQualityMetrics(
        mean_cer=_mean(cer_vals),
        mean_cer_normalized=_mean(cer_norm_vals),
        mean_wer=_mean(wer_vals),
        exact_match_rate=_mean(em_vals),
        normalized_match_rate=_mean(nm_vals),
        mean_operator_accuracy=_mean(op_vals),
        mean_sign_accuracy=_mean(sign_vals),
        mean_superscript_preservation=_mean(sup_vals),
        mean_subscript_preservation=_mean(sub_vals),
        mean_fraction_preservation=_mean(frac_vals),
        mean_root_preservation=_mean(root_vals),
        mean_bracket_accuracy=_mean(brk_vals),
        mean_expression_match_rate=_mean(expr_vals),
        mcq_option_label_accuracy=_mean(mcq_label),
        mcq_option_text_accuracy=_mean(mcq_text),
        mcq_option_mapping_accuracy=_mean(mcq_map),
        schema_validity_rate=_mean(schema_vals),
        question_type_accuracy=_mean(qtype_vals),
        subject_accuracy=_mean(subj_vals),
        uncertainty_reporting_accuracy=_mean(unc_vals),
        mean_completeness_score=_mean(comp_vals),
    )


def evaluate_record(
    record: EvaluationDatasetRecord,
    prediction: ExtractionResponse | None,
    *,
    error_message: str | None = None,
) -> SampleEvaluationResult:
    """Evaluate a single immutable dataset record against an ExtractionResponse."""
    gt = record.ground_truth
    if prediction is None:
        structural = evaluate_structural_accuracy(expected=gt, actual=None, schema_valid=False)
        return SampleEvaluationResult(
            test_id=record.test_id,
            category=record.category,
            difficulty=record.difficulty,
            split=record.split,
            success=False,
            structural_metrics=structural,
            operational=SampleOperationalMetrics(
                test_id=record.test_id,
                success=False,
                error_message=error_message or "Missing prediction or provider failure.",
            ),
            failure_reasons=[error_message or "Missing prediction or provider failure."],
        )

    actual = prediction.extraction
    text_metrics = TextEvaluationResult(
        cer=compute_cer(gt.question_text, actual.question_text, normalize=False),
        cer_normalized=compute_cer(gt.question_text, actual.question_text, normalize=True),
        exact_match=compute_exact_match(gt.question_text, actual.question_text),
        normalized_match=compute_normalized_match(gt.question_text, actual.question_text),
    )
    wer_val = compute_wer(gt.question_text, actual.question_text)
    math_metrics = evaluate_math_accuracy(
        expected_text=gt.question_text,
        actual_text=actual.question_text,
        expected_expressions=gt.mathematical_expressions,
        actual_expressions=actual.mathematical_expressions,
    )
    mcq_metrics = evaluate_mcq_accuracy(
        expected_question=gt.question_text,
        actual_question=actual.question_text,
        expected_options=gt.mcq_options,
        actual_options=actual.mcq_options,
    )
    structural = evaluate_structural_accuracy(expected=gt, actual=actual, schema_valid=True)

    usage = prediction.usage
    usage_available = any(
        v is not None for v in (usage.input_tokens, usage.output_tokens, usage.total_tokens)
    )
    operational = SampleOperationalMetrics(
        test_id=record.test_id,
        success=True,
        model=usage.model,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        latency_ms=usage.latency_ms,
        retry_count=usage.retry_count,
        usage_available=usage_available,
    )

    failure_reasons: list[str] = []
    if not text_metrics.normalized_match:
        failure_reasons.append(f"normalized_mismatch (cer={text_metrics.cer_normalized})")
    if math_metrics.symbol_errors:
        failure_reasons.append(f"math_symbol_errors ({len(math_metrics.symbol_errors)})")
    if mcq_metrics.is_applicable and not mcq_metrics.missing_options_detected_correctly:
        failure_reasons.append("mcq_option_mismatch")
    if not structural.uncertainty_reporting_correct:
        failure_reasons.append("uncertainty_reporting_mismatch")

    return SampleEvaluationResult(
        test_id=record.test_id,
        category=record.category,
        difficulty=record.difficulty,
        split=record.split,
        success=True,
        text_metrics=text_metrics,
        wer=wer_val,
        math_metrics=math_metrics,
        mcq_metrics=mcq_metrics,
        structural_metrics=structural,
        operational=operational,
        failure_reasons=failure_reasons,
    )


def build_evaluation_report(
    *,
    records: list[EvaluationDatasetRecord],
    predictions: dict[str, ExtractionResponse],
    dataset_path: str,
    evaluation_id: str | None = None,
    dataset_version: str = "v1",
    model_id: str | None = None,
    prompt_version: str | None = None,
    pipeline_version: str = "0.2.0",
    errors: dict[str, str] | None = None,
) -> EvaluationReport:
    """Evaluate all records and assemble a structured EvaluationReport."""
    err_map = errors or {}
    sample_results: list[SampleEvaluationResult] = []
    for record in records:
        pred = predictions.get(record.test_id)
        err = err_map.get(record.test_id)
        sample_results.append(evaluate_record(record, pred, error_message=err))

    by_category: dict[str, list[SampleEvaluationResult]] = defaultdict(list)
    for res in sample_results:
        by_category[res.category].append(res)

    per_category_metrics = {
        cat: _aggregate_quality(items) for cat, items in sorted(by_category.items())
    }
    op_stats = aggregate_operational_metrics([s.operational for s in sample_results])
    failures = [s for s in sample_results if not s.success or s.failure_reasons]

    inferred_model = model_id or next(
        (s.operational.model for s in sample_results if s.operational.model), None
    )

    return EvaluationReport(
        evaluation_id=evaluation_id or f"eval_{uuid4().hex[:12]}",
        dataset_path=dataset_path,
        dataset_version=dataset_version,
        model_id=inferred_model,
        prompt_version=prompt_version,
        pipeline_version=pipeline_version,
        sample_count=len(sample_results),
        success_count=op_stats.success_count,
        failure_count=op_stats.failure_count,
        aggregate_metrics=_aggregate_quality(sample_results),
        per_category_metrics=per_category_metrics,
        operational_stats=op_stats,
        failures=failures,
        samples=sample_results,
    )


def save_report(report: EvaluationReport, output_dir: Path) -> Path:
    """Write report to a unique timestamped JSON file without overwriting history."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    candidate = output_dir / f"{report.evaluation_id}_{ts}.json"
    counter = 1
    while candidate.exists():
        candidate = output_dir / f"{report.evaluation_id}_{ts}_{counter}.json"
        counter += 1
    candidate.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return candidate
