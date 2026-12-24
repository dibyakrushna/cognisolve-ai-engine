"""Tests for MCQ extraction accuracy and structural/uncertainty metrics."""

from app.extraction.schemas import ExtractedQuestion, MCQOption, QuestionType, UncertainRegion
from evals.metrics import evaluate_mcq_accuracy, evaluate_structural_accuracy


def test_mcq_perfect_match() -> None:
    opts = [MCQOption(label="A", text="1"), MCQOption(label="B", text="-1")]
    res = evaluate_mcq_accuracy(
        expected_question="What is -1?",
        actual_question="What is -1?",
        expected_options=opts,
        actual_options=opts,
    )
    assert res.is_applicable is True
    assert res.option_label_accuracy == 1.0
    assert res.option_text_accuracy == 1.0
    assert res.option_mapping_accuracy == 1.0
    assert res.missing_options_detected_correctly is True


def test_mcq_missing_and_swapped_options_detected() -> None:
    exp = [
        MCQOption(label="A", text="Newton"),
        MCQOption(label="B", text="Joule"),
        MCQOption(label="C", text="Watt"),
    ]
    act = [
        MCQOption(label="A", text="Joule"),
        MCQOption(label="B", text="Newton"),
    ]
    res = evaluate_mcq_accuracy(
        expected_question="Unit of force?",
        actual_question="Unit of force?",
        expected_options=exp,
        actual_options=act,
    )
    assert res.missing_option_labels == ["C"]
    assert res.option_mapping_accuracy == 0.0
    assert res.missing_options_detected_correctly is False


def test_mcq_absent_options_handled_as_not_applicable() -> None:
    res = evaluate_mcq_accuracy(
        expected_question="Prove sqrt(2) is irrational.",
        actual_question="Prove sqrt(2) is irrational.",
        expected_options=[],
        actual_options=[],
    )
    assert res.is_applicable is False
    assert res.option_label_accuracy is None


def test_structural_distinguishes_invalid_vs_incomplete_but_valid() -> None:
    expected = ExtractedQuestion(
        question_text="Solve x^2 = 4",
        question_type=QuestionType.NUMERICAL,
        subject="Mathematics",
        mathematical_expressions=["x^2 = 4"],
    )
    incomplete = ExtractedQuestion(
        question_text="Solve x^2 = 4",
        question_type=QuestionType.NUMERICAL,
        subject="Mathematics",
        mathematical_expressions=[],
    )
    res_inc = evaluate_structural_accuracy(expected=expected, actual=incomplete, schema_valid=True)
    assert res_inc.schema_valid is True
    assert res_inc.required_fields_complete is False
    assert res_inc.is_incomplete_but_valid is True

    res_inv = evaluate_structural_accuracy(expected=expected, actual=None, schema_valid=False)
    assert res_inv.schema_valid is False
    assert res_inv.is_incomplete_but_valid is False


def test_structural_uncertainty_reporting_accuracy() -> None:
    expected = ExtractedQuestion(
        question_text="Find x",
        question_type=QuestionType.NUMERICAL,
        uncertain_regions=[UncertainRegion(region="top", reason="blurry")],
        has_uncertainty=True,
    )
    actual_missed = ExtractedQuestion(
        question_text="Find x",
        question_type=QuestionType.NUMERICAL,
        has_uncertainty=False,
    )
    res = evaluate_structural_accuracy(expected=expected, actual=actual_missed, schema_valid=True)
    assert res.uncertainty_reporting_correct is False
