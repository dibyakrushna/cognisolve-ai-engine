"""Unit tests for extraction schema parsing and deterministic validation."""

import json

import pytest

from app.core.exceptions import ProviderResponseError
from app.extraction.prompts import EXTRACTION_PROMPT_VERSION, build_extraction_prompt
from app.extraction.schemas import ExtractedQuestion, MCQOption, QuestionType, UncertainRegion
from app.extraction.validator import parse_extracted_question, validate_extraction


def test_prompt_contains_safety_and_math_preservation_rules() -> None:
    version, prompt = build_extraction_prompt()
    assert version == EXTRACTION_PROMPT_VERSION
    assert "untrusted content" in prompt.lower()
    assert "negative signs" in prompt.lower()
    assert "superscripts" in prompt.lower()
    assert "do not solve" in prompt.lower()


def test_math_notation_preserved_in_schema() -> None:
    expr = r"\frac{-b \pm \sqrt{b^2 - 4ac}}{2a}"
    payload = {
        "question_text": f"Solve for x: {expr}",
        "question_type": "numerical",
        "subject": "Mathematics",
        "mathematical_expressions": [expr],
    }
    parsed = parse_extracted_question(json.dumps(payload))
    assert parsed.mathematical_expressions == [expr]
    result = validate_extraction(parsed)
    assert result.is_valid is True
    assert result.needs_review is False
    assert result.status == "valid"


def test_empty_question_text_is_invalid_and_needs_review() -> None:
    extracted = ExtractedQuestion(question_text="   ", question_type=QuestionType.UNKNOWN)
    result = validate_extraction(extracted)
    assert result.is_valid is False
    assert result.needs_review is True
    assert result.status == "invalid"
    assert any(i.code == "EMPTY_QUESTION_TEXT" for i in result.issues)


def test_missing_mcq_options_flags_needs_review() -> None:
    extracted = ExtractedQuestion(
        question_text="Which element has atomic number 6?",
        question_type=QuestionType.MCQ,
        mcq_options=[],
    )
    result = validate_extraction(extracted)
    assert result.needs_review is True
    assert any(i.code == "MISSING_MCQ_OPTIONS" for i in result.issues)


def test_incomplete_and_duplicate_mcq_options_flagged() -> None:
    extracted = ExtractedQuestion(
        question_text="Pick the right value.",
        question_type=QuestionType.MCQ,
        mcq_options=[
            MCQOption(label="A", text="1"),
            MCQOption(label="a", text="", is_uncertain=True),
        ],
    )
    result = validate_extraction(extracted)
    codes = {i.code for i in result.issues}
    assert "DUPLICATE_MCQ_LABEL" in codes
    assert "EMPTY_MCQ_OPTION_TEXT" in codes
    assert "UNCERTAIN_MCQ_OPTION" in codes
    assert result.needs_review is True


def test_uncertainty_regions_flag_needs_review() -> None:
    extracted = ExtractedQuestion(
        question_text="Find x if 2x + ? = 10",
        question_type=QuestionType.NUMERICAL,
        mathematical_expressions=["2x + ? = 10"],
        uncertain_regions=[
            UncertainRegion(region="middle term", reason="Blurry digit", raw_hint="?")
        ],
        has_uncertainty=True,
        uncertainty_summary="Blurry constant term.",
    )
    result = validate_extraction(extracted)
    assert result.needs_review is True
    assert any(i.code == "UNCERTAIN_EXTRACTION" for i in result.issues)


def test_invalid_json_raises_provider_response_error() -> None:
    with pytest.raises(ProviderResponseError):
        parse_extracted_question("{not valid json")
