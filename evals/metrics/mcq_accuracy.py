"""Deterministic MCQ extraction accuracy metrics."""

from pydantic import BaseModel, Field

from app.extraction.schemas import MCQOption
from evals.metrics.cer import compute_normalized_match, normalize_text_preserving_math


class MCQAccuracyResult(BaseModel):
    """Accuracy breakdown for multiple-choice option extraction."""

    is_applicable: bool
    question_text_exact: bool
    question_text_normalized: bool
    option_label_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    option_text_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    option_mapping_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    missing_option_labels: list[str] = Field(default_factory=list)
    unexpected_option_labels: list[str] = Field(default_factory=list)
    missing_options_detected_correctly: bool = True


def _norm_label(label: str) -> str:
    return label.strip().upper().rstrip(".)")


def evaluate_mcq_accuracy(
    *,
    expected_question: str,
    actual_question: str,
    expected_options: list[MCQOption],
    actual_options: list[MCQOption],
) -> MCQAccuracyResult:
    """Measure label, text, mapping, and missing-option accuracy for MCQs."""
    q_exact = expected_question == actual_question
    q_norm = compute_normalized_match(expected_question, actual_question)

    if not expected_options and not actual_options:
        return MCQAccuracyResult(
            is_applicable=False,
            question_text_exact=q_exact,
            question_text_normalized=q_norm,
            missing_options_detected_correctly=True,
        )

    exp_map = {_norm_label(opt.label): opt.text for opt in expected_options}
    act_map = {_norm_label(opt.label): opt.text for opt in actual_options}

    exp_labels = set(exp_map)
    act_labels = set(act_map)
    missing = sorted(exp_labels - act_labels)
    unexpected = sorted(act_labels - exp_labels)

    if not exp_labels:
        return MCQAccuracyResult(
            is_applicable=True,
            question_text_exact=q_exact,
            question_text_normalized=q_norm,
            option_label_accuracy=0.0,
            option_text_accuracy=0.0,
            option_mapping_accuracy=0.0,
            missing_option_labels=missing,
            unexpected_option_labels=unexpected,
            missing_options_detected_correctly=False,
        )

    label_hits = len(exp_labels & act_labels)
    label_acc = round(label_hits / max(len(exp_labels), len(act_labels)), 6)

    mapping_hits = 0
    for label, exp_text in exp_map.items():
        if label in act_map and normalize_text_preserving_math(exp_text) == normalize_text_preserving_math(
            act_map[label]
        ):
            mapping_hits += 1
    mapping_acc = round(mapping_hits / len(exp_labels), 6)

    exp_texts = sorted(normalize_text_preserving_math(t) for t in exp_map.values())
    act_texts = sorted(normalize_text_preserving_math(t) for t in act_map.values())
    text_hits = sum(1 for t in exp_texts if t in act_texts)
    text_acc = round(text_hits / len(exp_texts), 6) if exp_texts else 1.0

    return MCQAccuracyResult(
        is_applicable=True,
        question_text_exact=q_exact,
        question_text_normalized=q_norm,
        option_label_accuracy=label_acc,
        option_text_accuracy=text_acc,
        option_mapping_accuracy=mapping_acc,
        missing_option_labels=missing,
        unexpected_option_labels=unexpected,
        missing_options_detected_correctly=(not missing and not unexpected),
    )
