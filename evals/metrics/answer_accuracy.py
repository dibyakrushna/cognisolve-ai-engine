"""Deterministic reasoning final-answer and MCQ correctness metrics."""

from pydantic import BaseModel

from app.verification.schemas import VerificationRequest, VerificationStatus
from app.verification.sympy_verifier import verify_math_claim
from evals.metrics.cer import compute_exact_match, compute_normalized_match


class AnswerAccuracyResult(BaseModel):
    """Deterministic correctness comparison for a proposed final answer."""

    exact_match: bool
    normalized_match: bool
    symbolic_match: bool | None = None
    mcq_option_correct: bool | None = None
    correct: bool


def evaluate_answer_accuracy(
    *,
    expected_answer: str | None,
    actual_answer: str | None,
    expected_mcq_option: str | None = None,
    actual_mcq_option: str | None = None,
    allow_symbolic_equivalence: bool = True,
) -> AnswerAccuracyResult:
    """Evaluate final answer and MCQ selection deterministically (no LLM judge)."""
    exp = expected_answer or ""
    act = actual_answer or ""

    exact = bool(exp) and compute_exact_match(exp, act)
    normalized = bool(exp) and compute_normalized_match(exp, act)

    symbolic: bool | None = None
    if allow_symbolic_equivalence and exp and act and not normalized:
        sym_res = verify_math_claim(
            VerificationRequest(
                check_type="equivalence",
                expression=exp,
                proposed_answer=act,
            )
        )
        if sym_res.status == VerificationStatus.VERIFIED:
            symbolic = True
        elif sym_res.status == VerificationStatus.INCORRECT:
            symbolic = False

    mcq_ok: bool | None = None
    if expected_mcq_option is not None:
        exp_opt = expected_mcq_option.strip().upper().rstrip(".)")
        act_opt = (actual_mcq_option or "").strip().upper().rstrip(".)")
        mcq_ok = bool(exp_opt) and exp_opt == act_opt

    if mcq_ok is not None:
        correct = mcq_ok
    else:
        correct = bool(normalized or symbolic is True)

    return AnswerAccuracyResult(
        exact_match=exact,
        normalized_match=normalized,
        symbolic_match=symbolic,
        mcq_option_correct=mcq_ok,
        correct=correct,
    )
