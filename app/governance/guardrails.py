"""Domain guardrails for extraction validity, reasoning status, and SymPy verification."""

from typing import Any

from app.extraction.schemas import ExtractionResponse
from app.governance.schemas import GovernanceDecision, GuardrailFinding
from app.reasoning.schemas import ReasoningResponse, SolutionStatus
from app.verification.schemas import VerificationResult, VerificationStatus


def evaluate_extraction_guardrail(
    extraction: ExtractionResponse | None,
    *,
    invalid_decision: GovernanceDecision = GovernanceDecision.BLOCK,
    uncertain_decision: GovernanceDecision = GovernanceDecision.REVIEW,
) -> GuardrailFinding:
    """Evaluate extraction validity and OCR uncertainty without trusting model confidence."""
    if extraction is None:
        return GuardrailFinding(
            guardrail_name="extraction_validity",
            passed=False,
            recommended_decision=invalid_decision,
            reason="Extraction result is missing.",
        )

    if not extraction.extraction.question_text.strip() or not extraction.validation.is_valid:
        return GuardrailFinding(
            guardrail_name="extraction_validity",
            passed=False,
            recommended_decision=invalid_decision,
            reason="Extracted question is empty or failed deterministic validation.",
        )

    if (
        extraction.validation.needs_review
        or extraction.status == "needs_review"
        or extraction.uncertainty.has_uncertainty
    ):
        return GuardrailFinding(
            guardrail_name="extraction_validity",
            passed=False,
            recommended_decision=uncertain_decision,
            reason=(
                extraction.uncertainty.summary
                or "Extraction reported OCR uncertainty or incomplete fields."
            ),
        )

    return GuardrailFinding(
        guardrail_name="extraction_validity",
        passed=True,
        recommended_decision=GovernanceDecision.PASS,
        reason="Extraction is valid with no reported uncertainty.",
    )


def evaluate_reasoning_guardrail(
    reasoning: ReasoningResponse | None,
    *,
    non_solved_decision: GovernanceDecision = GovernanceDecision.REVIEW,
    missing_decision: GovernanceDecision = GovernanceDecision.BLOCK,
) -> GuardrailFinding:
    """Evaluate reasoning completeness and ambiguity independently of LLM self-confidence."""
    if reasoning is None:
        return GuardrailFinding(
            guardrail_name="reasoning_status",
            passed=False,
            recommended_decision=missing_decision,
            reason="Reasoning result is missing.",
        )

    if reasoning.solution_status != SolutionStatus.SOLVED:
        return GuardrailFinding(
            guardrail_name="reasoning_status",
            passed=False,
            recommended_decision=non_solved_decision,
            reason=f"Reasoning status is '{reasoning.solution_status.value}'.",
        )

    if reasoning.uncertainty_inherited:
        return GuardrailFinding(
            guardrail_name="reasoning_status",
            passed=False,
            recommended_decision=non_solved_decision,
            reason="Reasoning inherited OCR uncertainty from extraction.",
        )

    return GuardrailFinding(
        guardrail_name="reasoning_status",
        passed=True,
        recommended_decision=GovernanceDecision.PASS,
        reason="Reasoning completed cleanly with no inherited uncertainty.",
    )


def evaluate_verification_guardrail(
    verification: VerificationResult | None,
    *,
    incorrect_decision: GovernanceDecision = GovernanceDecision.BLOCK,
    unverifiable_applicable_decision: GovernanceDecision = GovernanceDecision.REVIEW,
) -> GuardrailFinding:
    """Evaluate SymPy deterministic verification status.

    Rules:
    - INCORRECT -> BLOCK (configurable)
    - UNVERIFIABLE when verification is applicable -> REVIEW (configurable)
    - UNVERIFIABLE when verification is NOT applicable -> PASS (must not trigger REVIEW)
    - VERIFIED -> PASS
    """
    if verification is None:
        return GuardrailFinding(
            guardrail_name="deterministic_verification",
            passed=False,
            recommended_decision=unverifiable_applicable_decision,
            reason="Verification result is missing.",
        )

    if verification.status == VerificationStatus.VERIFIED:
        return GuardrailFinding(
            guardrail_name="deterministic_verification",
            passed=True,
            recommended_decision=GovernanceDecision.PASS,
            reason="Answer passed deterministic SymPy verification.",
        )

    if verification.status == VerificationStatus.INCORRECT:
        return GuardrailFinding(
            guardrail_name="deterministic_verification",
            passed=False,
            recommended_decision=incorrect_decision,
            reason=f"Deterministic SymPy verification returned INCORRECT: {verification.reason}",
        )

    # UNVERIFIABLE: distinguish applicable vs not applicable.
    applicable = verification.details.get("applicable", True)
    if applicable is False:
        return GuardrailFinding(
            guardrail_name="deterministic_verification",
            passed=True,
            recommended_decision=GovernanceDecision.PASS,
            reason="Deterministic verification not applicable for this question type.",
            metadata={"applicable": False},
        )

    return GuardrailFinding(
        guardrail_name="deterministic_verification",
        passed=False,
        recommended_decision=unverifiable_applicable_decision,
        reason=(
            f"Verification was applicable but returned UNVERIFIABLE: {verification.reason}"
        ),
        metadata={"applicable": True},
    )


def evaluate_all_solve_guardrails(
    *,
    extraction: ExtractionResponse | None,
    reasoning: ReasoningResponse | None,
    verification: VerificationResult | None,
    stopped_early: bool = False,
    incorrect_decision: GovernanceDecision = GovernanceDecision.BLOCK,
    unverifiable_applicable_decision: GovernanceDecision = GovernanceDecision.REVIEW,
    context: dict[str, Any] | None = None,
) -> list[GuardrailFinding]:
    """Run all domain guardrails applicable to the current solve outcome."""
    findings = [evaluate_extraction_guardrail(extraction)]
    if stopped_early:
        return findings
    findings.append(evaluate_reasoning_guardrail(reasoning))
    findings.append(
        evaluate_verification_guardrail(
            verification,
            incorrect_decision=incorrect_decision,
            unverifiable_applicable_decision=unverifiable_applicable_decision,
        )
    )
    return findings
