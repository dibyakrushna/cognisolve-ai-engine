"""Tests for RuntimePolicyEngine, domain guardrails, precedence, and audit export."""

from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractionResponse,
    ExtractionUncertaintyInfo,
    ExtractionUsageMetadata,
    ExtractionValidationResult,
    ImageMetadata,
    QuestionType,
)
from app.governance import (
    GovernanceDecision,
    RuntimePolicyEngine,
    StructuredLogAuditExporter,
    default_runtime_policy_config,
    evaluate_verification_guardrail,
)
from app.reasoning.schemas import (
    ReasoningResponse,
    ReasoningResult,
    ReasoningUsageMetadata,
    SolutionStatus,
)
from app.verification.schemas import VerificationMethod, VerificationResult, VerificationStatus


def _ext(
    *,
    valid: bool = True,
    needs_review: bool = False,
    text: str = "Solve 2x=4",
    question_type: QuestionType = QuestionType.NUMERICAL,
) -> ExtractionResponse:
    return ExtractionResponse(
        request_id="r1",
        status="needs_review" if needs_review else "completed",
        extraction=ExtractedQuestion(question_text=text, question_type=question_type),
        validation=ExtractionValidationResult(
            is_valid=valid,
            needs_review=needs_review,
            status="invalid" if not valid else ("needs_review" if needs_review else "valid"),
        ),
        uncertainty=ExtractionUncertaintyInfo(has_uncertainty=needs_review),
        usage=ExtractionUsageMetadata(
            provider="gemini", model="gemini-2.5-pro", prompt_version="1.0.0"
        ),
        image=ImageMetadata(
            original_format="png",
            mime_type="image/png",
            original_width=100,
            original_height=100,
            processed_width=100,
            processed_height=100,
            original_bytes=100,
            processed_bytes=100,
        ),
    )


def _reas(*, status: SolutionStatus = SolutionStatus.SOLVED, inherited: bool = False) -> ReasoningResponse:
    return ReasoningResponse(
        request_id="r1",
        solution_status=status,
        uncertainty_inherited=inherited,
        reasoning=ReasoningResult(
            interpreted_question="Solve 2x=4",
            proposed_final_answer="2",
            explanation="Divide by 2.",
            solution_status=status,
        ),
        usage=ReasoningUsageMetadata(
            provider="openai", model="gpt-4.1", prompt_version="1.0.0"
        ),
    )


def _ver(
    status: VerificationStatus,
    *,
    applicable: bool = True,
    proposed_answer: str | None = "2",
) -> VerificationResult:
    details = (
        {
            "applicable": applicable,
            "comparison": "symbolic_zero",
            "variable": "x",
            "applied_substitutions": {},
        }
        if (applicable and status == VerificationStatus.VERIFIED)
        else {"applicable": applicable}
    )
    return VerificationResult(
        request_id="r1",
        status=status,
        method=VerificationMethod.SYMPY_SUBSTITUTION if applicable else VerificationMethod.NONE,
        reason="checked",
        expression="2*x = 4" if applicable else None,
        proposed_answer=proposed_answer,
        details=details,
    )


async def test_governance_pass_on_verified_clean_pipeline() -> None:
    engine = RuntimePolicyEngine(default_runtime_policy_config())
    check = await engine.evaluate_policy(
        content="2",
        context={
            "extraction": _ext(),
            "reasoning": _reas(),
            "verification": _ver(VerificationStatus.VERIFIED),
        },
    )
    assert check.decision == GovernanceDecision.PASS
    audit = await engine.execute_policy(check_result=check, correlation_id="r1")
    assert audit.decision == GovernanceDecision.PASS
    assert audit.correlation_id == "r1"


async def test_governance_block_on_sympy_incorrect() -> None:
    engine = RuntimePolicyEngine(default_runtime_policy_config())
    check = await engine.evaluate_policy(
        content="99",
        context={
            "extraction": _ext(),
            "reasoning": _reas(),
            "verification": _ver(VerificationStatus.INCORRECT),
        },
    )
    assert check.decision == GovernanceDecision.BLOCK
    assert any("INCORRECT" in r for r in check.reasons)


async def test_governance_review_on_unverifiable_when_applicable() -> None:
    finding = evaluate_verification_guardrail(
        _ver(VerificationStatus.UNVERIFIABLE, applicable=True)
    )
    assert finding.passed is False
    assert finding.recommended_decision == GovernanceDecision.REVIEW


async def test_governance_does_not_review_when_verification_not_applicable() -> None:
    engine = RuntimePolicyEngine(default_runtime_policy_config())
    check = await engine.evaluate_policy(
        content="Photosynthesis explanation",
        context={
            "extraction": _ext(
                text="Explain photosynthesis.",
                question_type=QuestionType.SHORT_ANSWER,
            ),
            "reasoning": _reas(),
            "verification": _ver(VerificationStatus.UNVERIFIABLE, applicable=False),
        },
    )
    assert check.decision == GovernanceDecision.PASS


async def test_governance_precedence_block_overrides_review() -> None:
    engine = RuntimePolicyEngine(default_runtime_policy_config())
    check = await engine.evaluate_policy(
        content="99",
        context={
            "extraction": _ext(needs_review=True),
            "reasoning": _reas(status=SolutionStatus.AMBIGUOUS, inherited=True),
            "verification": _ver(VerificationStatus.INCORRECT),
        },
    )
    assert check.decision == GovernanceDecision.BLOCK


async def test_governance_blocks_missing_or_invalid_extraction() -> None:
    engine = RuntimePolicyEngine(default_runtime_policy_config())
    check = await engine.evaluate_policy(
        content="",
        context={"extraction": _ext(valid=False, text=""), "stopped_early": True},
    )
    assert check.decision == GovernanceDecision.BLOCK


async def test_audit_exporter_logs_without_error() -> None:
    engine = RuntimePolicyEngine(default_runtime_policy_config())
    check = await engine.evaluate_policy(
        content="2",
        context={"extraction": _ext(), "reasoning": _reas(), "verification": _ver(VerificationStatus.VERIFIED)},
    )
    audit = await engine.execute_policy(check_result=check, correlation_id="aud-log-1")
    exporter = StructuredLogAuditExporter()
    await exporter.export(audit)
