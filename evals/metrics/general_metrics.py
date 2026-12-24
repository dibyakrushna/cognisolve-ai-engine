"""Stage C1 general-purpose evaluation metrics.

Reuses existing deterministic metrics (`cer`, `wer`, `math_accuracy`, `mcq_accuracy`,
`answer_accuracy`, `verification_metrics`, `operational_metrics`) and adds only the
missing C1 helpers: code formatting fidelity, chemical notation fidelity, element
recall, numeric tolerance matching, false-VERIFIED rate, verification precision, and
latency percentiles.

Safety:
- Missing ground truth NEVER counts as a correct answer.
- Open-ended prose without automated ground truth is marked `manual_or_rubric_required`.
- No LLM judge calls are performed.
"""

from collections.abc import Sequence
import math
import re
from typing import Literal

from pydantic import BaseModel, Field

from app.verification.schemas import VerificationRequest, VerificationStatus
from app.verification.sympy_verifier import verify_math_claim
from evals.metrics.cer import compute_exact_match, compute_normalized_match

EvaluationMode = Literal[
    "exact_normalized",
    "numeric_tolerance",
    "symbolic_equivalence",
    "mcq_exact",
    "manual_or_rubric_required",
]

AnswerOutcomeStatus = Literal[
    "correct",
    "incorrect",
    "manual_or_rubric_required",
    "missing_ground_truth",
    "unparseable",
    "skipped",
]

_NUM_RE = re.compile(r"[-+]?\d+(?:\.\d+)?")
_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
_CHEM_TOKEN_RE = re.compile(r"[A-Za-z0-9()+\-→⇌<>]+")


class GeneralAnswerScore(BaseModel):
    """Separated answer evaluation result for a single general-domain case."""

    status: AnswerOutcomeStatus
    evaluation_mode: EvaluationMode
    exact_match: bool | None = None
    normalized_match: bool | None = None
    numeric_match: bool | None = None
    symbolic_match: bool | None = None
    mcq_match: bool | None = None
    matched_variant: str | None = None


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower()).rstrip(".")


def _extract_leading_number(text: str) -> float | None:
    cleaned = _THOUSANDS_RE.sub("", text.strip())
    match = _NUM_RE.search(cleaned)
    if not match:
        return None
    try:
        value = float(match.group(0))
        return value if math.isfinite(value) else None
    except ValueError:
        return None


def _normalize_mcq_label(label: str | None) -> str:
    if not label:
        return ""
    return label.strip().upper().strip("()[].,: ")


def evaluate_general_answer(
    *,
    evaluation_mode: EvaluationMode,
    expected_answer: str | None,
    actual_answer: str | None,
    accepted_variants: Sequence[str] = (),
    expected_mcq_option: str | None = None,
    actual_mcq_option: str | None = None,
    numeric_tolerance: float | None = None,
) -> GeneralAnswerScore:
    """Deterministically evaluate an answer without fabricating missing scores."""
    if evaluation_mode == "manual_or_rubric_required":
        return GeneralAnswerScore(
            status="manual_or_rubric_required",
            evaluation_mode=evaluation_mode,
        )

    if evaluation_mode == "mcq_exact":
        if not expected_mcq_option or not expected_mcq_option.strip():
            return GeneralAnswerScore(
                status="missing_ground_truth",
                evaluation_mode=evaluation_mode,
            )
        exp_opt = _normalize_mcq_label(expected_mcq_option)
        act_opt = _normalize_mcq_label(actual_mcq_option)
        matched = bool(exp_opt) and exp_opt == act_opt
        return GeneralAnswerScore(
            status="correct" if matched else "incorrect",
            evaluation_mode=evaluation_mode,
            mcq_match=matched,
            exact_match=compute_exact_match(expected_answer, actual_answer or "")
            if expected_answer
            else None,
        )

    if not expected_answer or not expected_answer.strip():
        return GeneralAnswerScore(
            status="missing_ground_truth",
            evaluation_mode=evaluation_mode,
        )

    if actual_answer is None or not actual_answer.strip():
        return GeneralAnswerScore(
            status="incorrect",
            evaluation_mode=evaluation_mode,
            exact_match=False,
            normalized_match=False,
        )

    candidates = [expected_answer, *accepted_variants]
    exact = compute_exact_match(expected_answer, actual_answer)
    normalized = any(compute_normalized_match(c, actual_answer) for c in candidates)
    matched_var = next((c for c in candidates if compute_normalized_match(c, actual_answer)), None)

    if evaluation_mode == "exact_normalized":
        return GeneralAnswerScore(
            status="correct" if normalized else "incorrect",
            evaluation_mode=evaluation_mode,
            exact_match=exact,
            normalized_match=normalized,
            matched_variant=matched_var,
        )

    if evaluation_mode == "numeric_tolerance":
        tol = 1e-6 if numeric_tolerance is None else max(0.0, numeric_tolerance)
        exp_num = _extract_leading_number(expected_answer)
        act_num = _extract_leading_number(actual_answer)
        if exp_num is None or act_num is None:
            return GeneralAnswerScore(
                status="correct" if normalized else "unparseable",
                evaluation_mode=evaluation_mode,
                exact_match=exact,
                normalized_match=normalized,
                numeric_match=None,
                matched_variant=matched_var,
            )
        num_ok = abs(exp_num - act_num) <= tol
        return GeneralAnswerScore(
            status="correct" if (num_ok or normalized) else "incorrect",
            evaluation_mode=evaluation_mode,
            exact_match=exact,
            normalized_match=normalized,
            numeric_match=num_ok,
            matched_variant=matched_var,
        )

    # symbolic_equivalence
    if normalized:
        return GeneralAnswerScore(
            status="correct",
            evaluation_mode=evaluation_mode,
            exact_match=exact,
            normalized_match=True,
            symbolic_match=True,
            matched_variant=matched_var,
        )

    sym_ok: bool | None = None
    for cand in candidates:
        sym_res = verify_math_claim(
            VerificationRequest(
                check_type="equivalence",
                expression=cand,
                proposed_answer=actual_answer,
            )
        )
        if sym_res.status == VerificationStatus.VERIFIED:
            sym_ok = True
            matched_var = cand
            break
        if sym_res.status == VerificationStatus.INCORRECT:
            sym_ok = False

    if sym_ok is True:
        status_val: AnswerOutcomeStatus = "correct"
    elif sym_ok is False:
        status_val = "incorrect"
    else:
        status_val = "unparseable"

    return GeneralAnswerScore(
        status=status_val,
        evaluation_mode=evaluation_mode,
        exact_match=exact,
        normalized_match=False,
        symbolic_match=sym_ok,
        matched_variant=matched_var,
    )


def compute_code_formatting_fidelity(expected_code: str, actual_text: str) -> float:
    """Measure line-level indentation and content preservation for code snippets."""
    exp_lines = [line.rstrip() for line in expected_code.splitlines() if line.strip()]
    if not exp_lines:
        return 1.0
    act_lines = {line.rstrip() for line in actual_text.splitlines() if line.strip()}
    hits = sum(1 for line in exp_lines if line in act_lines)
    return round(hits / len(exp_lines), 6)


def compute_chemical_notation_fidelity(expected_tokens: Sequence[str], actual_text: str) -> float:
    """Measure exact preservation of chemical formulas, charges, and reaction arrows."""
    tokens = [t.strip() for t in expected_tokens if t.strip()]
    if not tokens:
        return 1.0
    present = {t for t in _CHEM_TOKEN_RE.findall(actual_text)}
    hits = sum(1 for tok in tokens if tok in present or tok in actual_text)
    return round(hits / len(tokens), 6)


def compute_element_recall(expected_elements: Sequence[str], actual_text: str) -> float:
    """Measure recall of expected diagram/table/sub-question elements."""
    elems = [e.strip() for e in expected_elements if e.strip()]
    if not elems:
        return 1.0
    norm_actual = _normalize_text(actual_text)
    hits = sum(1 for elem in elems if _normalize_text(elem) in norm_actual)
    return round(hits / len(elems), 6)


def compute_percentile(values: Sequence[float], percentile: float) -> float | None:
    """Compute linear-interpolated percentile (0-100); returns None if empty."""
    if not values:
        return None
    if percentile <= 0.0:
        return round(min(values), 2)
    if percentile >= 100.0:
        return round(max(values), 2)
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (percentile / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    frac = rank - low
    interpolated = ordered[low] + frac * (ordered[high] - ordered[low])
    return round(interpolated, 2)


class VerificationIntegritySummary(BaseModel):
    """Separated verification precision and false-VERIFIED accounting."""

    applicable_count: int = Field(default=0, ge=0)
    verified_count: int = Field(default=0, ge=0)
    incorrect_count: int = Field(default=0, ge=0)
    unverifiable_count: int = Field(default=0, ge=0)
    coverage_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    verified_evaluated_count: int = Field(default=0, ge=0)
    false_verified_count: int = Field(default=0, ge=0)
    false_verified_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    verification_precision: float | None = Field(default=None, ge=0.0, le=1.0)


def compute_verification_integrity(
    rows: Sequence[tuple[bool, str | None, AnswerOutcomeStatus | None]],
) -> VerificationIntegritySummary:
    """Compute coverage, precision, and false-VERIFIED rate.

    Each tuple is `(verification_applicable, verifier_status, answer_status)`.
    Only cases where `verifier_status == "verified"` AND `answer_status` is known
    (`"correct"` or `"incorrect"`) enter the precision / false-VERIFIED denominator.
    """
    applicable = [r for r in rows if r[0]]
    app_count = len(applicable)
    verified_count = sum(1 for r in applicable if r[1] == "verified")
    incorrect_count = sum(1 for r in applicable if r[1] == "incorrect")
    unverifiable_count = sum(1 for r in applicable if r[1] == "unverifiable")
    decided = verified_count + incorrect_count

    coverage = round(decided / app_count, 6) if app_count > 0 else None

    verified_evaluable = [
        r for r in rows if r[1] == "verified" and r[2] in ("correct", "incorrect")
    ]
    ver_eval_count = len(verified_evaluable)
    false_verified = sum(1 for r in verified_evaluable if r[2] == "incorrect")
    false_rate = round(false_verified / ver_eval_count, 6) if ver_eval_count > 0 else None
    precision = (
        round((ver_eval_count - false_verified) / ver_eval_count, 6)
        if ver_eval_count > 0
        else None
    )

    return VerificationIntegritySummary(
        applicable_count=app_count,
        verified_count=verified_count,
        incorrect_count=incorrect_count,
        unverifiable_count=unverifiable_count,
        coverage_rate=coverage,
        verified_evaluated_count=ver_eval_count,
        false_verified_count=false_verified,
        false_verified_rate=false_rate,
        verification_precision=precision,
    )


def compute_binary_prf(tp: int, fp: int, fn: int) -> dict[str, float | None]:
    """Compute precision, recall, and F1 without dividing by zero."""
    precision = round(tp / (tp + fp), 6) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 6) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = round(2 * precision * recall / (precision + recall), 6)
    else:
        f1 = None
    return {"precision": precision, "recall": recall, "f1": f1}
