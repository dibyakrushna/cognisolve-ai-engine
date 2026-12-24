"""Deterministic structural, schema, completeness, and uncertainty evaluation."""

from pydantic import BaseModel, Field

from app.extraction.schemas import ExtractedQuestion, QuestionType


class StructuralAccuracyResult(BaseModel):
    """Structural correctness breakdown distinguishing invalid vs incomplete output."""

    schema_valid: bool
    question_type_correct: bool
    subject_correct: bool | None = None
    required_fields_complete: bool
    is_incomplete_but_valid: bool
    uncertainty_reporting_correct: bool
    completeness_score: float = Field(..., ge=0.0, le=1.0)


def evaluate_structural_accuracy(
    *,
    expected: ExtractedQuestion,
    actual: ExtractedQuestion | None,
    schema_valid: bool = True,
) -> StructuralAccuracyResult:
    """Compare structural attributes and uncertainty reporting of an extraction."""
    if actual is None or not schema_valid:
        return StructuralAccuracyResult(
            schema_valid=False,
            question_type_correct=False,
            subject_correct=False if expected.subject is not None else None,
            required_fields_complete=False,
            is_incomplete_but_valid=False,
            uncertainty_reporting_correct=False,
            completeness_score=0.0,
        )

    q_type_ok = expected.question_type == actual.question_type
    if expected.subject is None and actual.subject is None:
        subject_ok: bool | None = True
    elif expected.subject is None:
        subject_ok = None
    else:
        subject_ok = (actual.subject or "").strip().lower() == expected.subject.strip().lower()

    checks = [bool(actual.question_text.strip())]
    if expected.question_type == QuestionType.MCQ and expected.mcq_options:
        checks.append(len(actual.mcq_options) >= len(expected.mcq_options))
    if expected.mathematical_expressions:
        checks.append(bool(actual.mathematical_expressions))
    if expected.tables:
        checks.append(bool(actual.tables))
    if expected.diagram_descriptions:
        checks.append(bool(actual.diagram_descriptions))

    completeness_score = round(sum(1 for c in checks if c) / len(checks), 6) if checks else 1.0
    required_complete = all(checks)
    incomplete_but_valid = schema_valid and not required_complete and bool(actual.question_text.strip())

    exp_uncertain = expected.has_uncertainty or bool(expected.uncertain_regions) or bool(
        expected.missing_or_unreadable_regions
    )
    act_uncertain = actual.has_uncertainty or bool(actual.uncertain_regions) or bool(
        actual.missing_or_unreadable_regions
    )
    uncertainty_ok = exp_uncertain == act_uncertain

    return StructuralAccuracyResult(
        schema_valid=True,
        question_type_correct=q_type_ok,
        subject_correct=subject_ok,
        required_fields_complete=required_complete,
        is_incomplete_but_valid=incomplete_but_valid,
        uncertainty_reporting_correct=uncertainty_ok,
        completeness_score=completeness_score,
    )
