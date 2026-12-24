"""Tests for dataset validation, immutability, runners, reports, regressions, and CLI."""

from pathlib import Path

from pydantic import ValidationError
import pytest

from app.evaluation.runner import main as runner_main
from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractionResponse,
    ExtractionUncertaintyInfo,
    ExtractionUsageMetadata,
    ExtractionValidationResult,
    ImageMetadata,
    QuestionType,
)
from evals.metrics import SampleOperationalMetrics, aggregate_operational_metrics
from evals.runners import (
    EvaluationDatasetRecord,
    build_evaluation_report,
    compare_reports,
    load_jsonl_dataset,
    save_report,
)


def _sample_response(
    test_id: str,
    text: str,
    *,
    input_tokens: int | None = 100,
    output_tokens: int | None = 50,
    total_tokens: int | None = 150,
    model: str = "gemini-2.5-pro",
    exprs: list[str] | None = None,
) -> ExtractionResponse:
    extraction = ExtractedQuestion(
        question_text=text,
        question_type=QuestionType.NUMERICAL,
        subject="Mathematics",
        mathematical_expressions=exprs or [],
    )
    return ExtractionResponse(
        request_id=test_id,
        status="completed",
        extraction=extraction,
        validation=ExtractionValidationResult(
            is_valid=True, needs_review=False, status="valid", issues=[]
        ),
        uncertainty=ExtractionUncertaintyInfo(has_uncertainty=False),
        usage=ExtractionUsageMetadata(
            provider="gemini",
            model=model,
            prompt_version="1.0.0",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            latency_ms=100.0,
            retry_count=0,
        ),
        image=ImageMetadata(
            original_format="png",
            mime_type="image/png",
            original_width=100,
            original_height=100,
            processed_width=100,
            processed_height=100,
            original_bytes=500,
            processed_bytes=500,
        ),
    )


def test_load_v1_datasets_and_ground_truth_immutability() -> None:
    records = load_jsonl_dataset(Path("evals/datasets/v1/mathematics.jsonl"))
    assert len(records) >= 2
    rec = records[0]
    assert isinstance(rec, EvaluationDatasetRecord)
    with pytest.raises(ValidationError):
        rec.ground_truth.question_text = "mutated!"  # type: ignore[misc]


def test_missing_and_empty_datasets(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_jsonl_dataset(tmp_path / "does_not_exist.jsonl")

    empty_file = tmp_path / "empty.jsonl"
    empty_file.write_text("\n\n", encoding="utf-8")
    assert load_jsonl_dataset(empty_file) == []

    report = build_evaluation_report(records=[], predictions={}, dataset_path=str(empty_file))
    assert report.sample_count == 0
    assert report.operational_stats.success_rate == 0.0


def test_operational_metrics_missing_usage_stays_none() -> None:
    stats = aggregate_operational_metrics(
        [
            SampleOperationalMetrics(
                test_id="t1", success=True, usage_available=False, input_tokens=None
            ),
            SampleOperationalMetrics(
                test_id="t2", success=False, error_message="timeout", retry_count=2
            ),
        ]
    )
    assert stats.sample_count == 2
    assert stats.success_count == 1
    assert stats.failure_count == 1
    assert stats.total_input_tokens is None
    assert stats.total_output_tokens is None
    assert stats.total_tokens is None
    assert stats.total_retries == 2


def test_report_persistence_does_not_overwrite_history(tmp_path: Path) -> None:
    records = load_jsonl_dataset(Path("evals/datasets/v1/mathematics.jsonl"), limit=1)
    r = records[0]
    pred = _sample_response(r.test_id, r.ground_truth.question_text, exprs=["2x - 5 = 11"])
    report = build_evaluation_report(
        records=records,
        predictions={r.test_id: pred},
        dataset_path="evals/datasets/v1/mathematics.jsonl",
        evaluation_id="hist_test",
        prompt_version="1.0.0",
    )
    p1 = save_report(report, tmp_path)
    p2 = save_report(report, tmp_path)
    assert p1 != p2
    assert p1.exists() and p2.exists()


def test_regression_detection_by_metric_and_category() -> None:
    records = load_jsonl_dataset(Path("evals/datasets/v1/mathematics.jsonl"), limit=1)
    r = records[0]
    good = _sample_response(r.test_id, r.ground_truth.question_text, exprs=["2x - 5 = 11"])
    bad = _sample_response(r.test_id, "completely wrong text", exprs=[])

    baseline = build_evaluation_report(
        records=records,
        predictions={r.test_id: good},
        dataset_path="evals/datasets/v1/mathematics.jsonl",
        evaluation_id="base",
        model_id="gemini-2.5-pro",
        prompt_version="1.0.0",
    )
    candidate = build_evaluation_report(
        records=records,
        predictions={r.test_id: bad},
        dataset_path="evals/datasets/v1/mathematics.jsonl",
        evaluation_id="cand",
        model_id="gemini-2.5-flash",
        prompt_version="1.0.1",
    )
    diff = compare_reports(baseline, candidate, tolerance=0.02)
    assert diff.has_regressions is True
    assert diff.auto_approved is False
    assert any(item.category == "mathematics" for item in diff.regressions)


def test_cli_runner_with_precomputed_predictions(tmp_path: Path) -> None:
    records = load_jsonl_dataset(Path("evals/datasets/v1/mathematics.jsonl"), limit=1)
    r = records[0]
    pred = _sample_response(r.test_id, r.ground_truth.question_text, exprs=["2x - 5 = 11"])
    preds_file = tmp_path / "preds.jsonl"
    preds_file.write_text(
        f'{{"test_id": "{r.test_id}", "response": {pred.model_dump_json()}}}\n',
        encoding="utf-8",
    )
    out_dir = tmp_path / "reports"
    exit_code = runner_main(
        [
            "--dataset",
            "evals/datasets/v1/mathematics.jsonl",
            "--limit",
            "1",
            "--predictions",
            str(preds_file),
            "--output-dir",
            str(out_dir),
            "--eval-id",
            "cli_smoke",
        ]
    )
    assert exit_code == 0
    saved = list(out_dir.glob("cli_smoke_*.json"))
    assert len(saved) == 1
