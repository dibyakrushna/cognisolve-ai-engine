"""Tests for Phase 5 answer accuracy, verification metrics, regression exit code, and DeepEval."""

from pathlib import Path

import pytest

from app.evaluation.deepeval_adapter import DeepEvalAdapter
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
from app.verification.schemas import VerificationMethod, VerificationResult, VerificationStatus
from evals.metrics import compute_verification_metrics, evaluate_answer_accuracy
from evals.runners import load_jsonl_dataset


def test_answer_accuracy_exact_symbolic_and_mcq() -> None:
    sym = evaluate_answer_accuracy(expected_answer="(x + 1)^2", actual_answer="x^2 + 2*x + 1")
    assert sym.symbolic_match is True
    assert sym.correct is True

    wrong = evaluate_answer_accuracy(expected_answer="8", actual_answer="7")
    assert wrong.correct is False

    mcq = evaluate_answer_accuracy(
        expected_answer="Newton",
        actual_answer="Newton",
        expected_mcq_option="B",
        actual_mcq_option="b)",
    )
    assert mcq.mcq_option_correct is True
    assert mcq.correct is True


def test_verification_rate_metrics() -> None:
    metrics = compute_verification_metrics(
        [
            VerificationResult(status=VerificationStatus.VERIFIED, method=VerificationMethod.SYMPY_NUMERIC, reason="ok"),
            VerificationResult(status=VerificationStatus.INCORRECT, method=VerificationMethod.SYMPY_NUMERIC, reason="bad"),
            VerificationResult(status=VerificationStatus.UNVERIFIABLE, method=VerificationMethod.NONE, reason="n/a"),
        ]
    )
    assert metrics.total_checked == 3
    assert metrics.verified_count == 1
    assert metrics.incorrect_count == 1
    assert metrics.unverifiable_count == 1


def test_cli_fail_on_regression_returns_nonzero_exit_code(tmp_path: Path) -> None:
    records = load_jsonl_dataset(Path("evals/datasets/v1/mathematics.jsonl"), limit=1)
    r = records[0]

    def _pred(text: str) -> ExtractionResponse:
        return ExtractionResponse(
            request_id=r.test_id,
            status="completed",
            extraction=ExtractedQuestion(
                question_text=text, question_type=QuestionType.NUMERICAL, mathematical_expressions=["2x - 5 = 11"]
            ),
            validation=ExtractionValidationResult(is_valid=True, needs_review=False, status="valid"),
            uncertainty=ExtractionUncertaintyInfo(has_uncertainty=False),
            usage=ExtractionUsageMetadata(provider="gemini", model="gemini-2.5-pro", prompt_version="1.0.0"),
            image=ImageMetadata(
                original_format="png", mime_type="image/png", original_width=100, original_height=100,
                processed_width=100, processed_height=100, original_bytes=100, processed_bytes=100,
            ),
        )

    good_file = tmp_path / "good.jsonl"
    good_file.write_text(
        f'{{"test_id": "{r.test_id}", "response": {_pred(r.ground_truth.question_text).model_dump_json()}}}\n',
        encoding="utf-8",
    )
    bad_file = tmp_path / "bad.jsonl"
    bad_file.write_text(
        f'{{"test_id": "{r.test_id}", "response": {_pred("wrong text").model_dump_json()}}}\n',
        encoding="utf-8",
    )
    out_dir = tmp_path / "reports"
    assert (
        runner_main(
            [
                "--dataset", "evals/datasets/v1/mathematics.jsonl",
                "--limit", "1",
                "--predictions", str(good_file),
                "--output-dir", str(out_dir),
                "--eval-id", "base_reg",
            ]
        )
        == 0
    )
    baseline_json = next(out_dir.glob("base_reg_*.json"))
    exit_code = runner_main(
        [
            "--dataset", "evals/datasets/v1/mathematics.jsonl",
            "--limit", "1",
            "--predictions", str(bad_file),
            "--baseline", str(baseline_json),
            "--tolerance", "0.02",
            "--fail-on-regression",
            "--output-dir", str(out_dir),
            "--eval-id", "cand_reg",
        ]
    )
    assert exit_code == 1


async def test_deepeval_adapter_disabled_by_default() -> None:
    adapter = DeepEvalAdapter(enabled=False)
    with pytest.raises(RuntimeError, match="disabled"):
        await adapter.run_metric(metric_name="faithfulness", actual_output="x")
