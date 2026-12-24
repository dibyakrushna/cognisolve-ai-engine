"""Deterministic validation for structured Gemini extraction results."""

import json
import re

from pydantic import ValidationError

from app.core.exceptions import ProviderResponseError
from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractionValidationIssue,
    ExtractionValidationResult,
    QuestionType,
)

# Conservative indicators that a question contains mathematical notation.
_MATH_INDICATOR_PATTERN = re.compile(
    r"([=+\-*/^√∫∑πθ]|\\frac|\\sqrt|\\int|\\sum|\b(solve|evaluate|simplify|integrate|"
    r"differentiate|derivative|equation|polynomial|quadratic|matrix|vector)\b)",
    re.IGNORECASE,
)


def parse_extracted_question(raw_content: str) -> ExtractedQuestion:
    """Parse and validate raw JSON string from provider into ExtractedQuestion."""
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise ProviderResponseError(
            "gemini",
            "Gemini extraction output is not valid JSON.",
        ) from exc

    if not isinstance(payload, dict):
        raise ProviderResponseError(
            "gemini",
            "Gemini extraction output must be a JSON object.",
        )

    try:
        return ExtractedQuestion.model_validate(payload)
    except ValidationError as exc:
        raise ProviderResponseError(
            "gemini",
            "Gemini extraction output failed schema validation.",
        ) from exc


def validate_extraction(extraction: ExtractedQuestion) -> ExtractionValidationResult:
    """Run deterministic completeness and uncertainty checks on an ExtractedQuestion."""
    issues: list[ExtractionValidationIssue] = []

    question_text = extraction.question_text.strip()
    if not question_text:
        issues.append(
            ExtractionValidationIssue(
                code="EMPTY_QUESTION_TEXT",
                severity="error",
                field="question_text",
                message="Extracted question text is empty.",
            )
        )

    # MCQ completeness checks
    options = extraction.mcq_options
    if extraction.question_type == QuestionType.MCQ and not options:
        issues.append(
            ExtractionValidationIssue(
                code="MISSING_MCQ_OPTIONS",
                severity="warning",
                field="mcq_options",
                message="Question is classified as MCQ but no options were extracted.",
            )
        )
    elif options:
        if len(options) < 2:
            issues.append(
                ExtractionValidationIssue(
                    code="INCOMPLETE_MCQ_OPTIONS",
                    severity="warning",
                    field="mcq_options",
                    message=f"Only {len(options)} MCQ option extracted; expected at least 2.",
                )
            )
        seen_labels: set[str] = set()
        seen_texts: dict[str, str] = {}
        for idx, opt in enumerate(options):
            normalized_label = opt.label.strip().upper()
            if normalized_label in seen_labels:
                issues.append(
                    ExtractionValidationIssue(
                        code="DUPLICATE_MCQ_LABEL",
                        severity="warning",
                        field=f"mcq_options[{idx}].label",
                        message=f"Duplicate MCQ option label '{opt.label}'.",
                    )
                )
            seen_labels.add(normalized_label)

            if not opt.text.strip():
                issues.append(
                    ExtractionValidationIssue(
                        code="EMPTY_MCQ_OPTION_TEXT",
                        severity="warning",
                        field=f"mcq_options[{idx}].text",
                        message=f"MCQ option '{opt.label}' has empty text.",
                    )
                )
            else:
                norm_text = re.sub(r"[\s,]+", "", opt.text.strip().lower())
                if norm_text in seen_texts:
                    issues.append(
                        ExtractionValidationIssue(
                            code="DUPLICATE_MCQ_OPTION_TEXT",
                            severity="warning",
                            field=f"mcq_options[{idx}].text",
                            message=(
                                f"MCQ option '{opt.label}' has the same normalized text as "
                                f"option '{seen_texts[norm_text]}'; possible OCR digit duplication."
                            ),
                        )
                    )
                else:
                    seen_texts[norm_text] = opt.label
            if opt.is_uncertain:
                issues.append(
                    ExtractionValidationIssue(
                        code="UNCERTAIN_MCQ_OPTION",
                        severity="warning",
                        field=f"mcq_options[{idx}]",
                        message=f"MCQ option '{opt.label}' was flagged as uncertain.",
                    )
                )

    # Mathematical expression presence check
    if (
        question_text
        and not extraction.mathematical_expressions
        and _MATH_INDICATOR_PATTERN.search(question_text)
    ):
        issues.append(
            ExtractionValidationIssue(
                code="MISSING_MATH_EXPRESSIONS",
                severity="info",
                field="mathematical_expressions",
                message=(
                    "Question text appears to contain mathematical content, "
                    "but no entries were listed in mathematical_expressions."
                ),
            )
        )

    # Explicit uncertainty and unreadable region checks
    if extraction.missing_or_unreadable_regions:
        issues.append(
            ExtractionValidationIssue(
                code="UNREADABLE_REGIONS",
                severity="warning",
                field="missing_or_unreadable_regions",
                message="One or more regions were reported as missing or unreadable.",
            )
        )

    if extraction.uncertain_regions or extraction.has_uncertainty:
        issues.append(
            ExtractionValidationIssue(
                code="UNCERTAIN_EXTRACTION",
                severity="warning",
                field="uncertain_regions",
                message=(
                    extraction.uncertainty_summary
                    or "Extractor reported uncertainty in transcribed content."
                ),
            )
        )

    has_error = any(issue.severity == "error" for issue in issues)
    has_warning = any(issue.severity == "warning" for issue in issues)

    if has_error:
        status_value = "invalid"
        is_valid = False
        needs_review = True
    elif has_warning:
        status_value = "needs_review"
        is_valid = True
        needs_review = True
    else:
        status_value = "valid"
        is_valid = True
        needs_review = False

    return ExtractionValidationResult(
        is_valid=is_valid,
        needs_review=needs_review,
        status=status_value,
        issues=issues,
    )
