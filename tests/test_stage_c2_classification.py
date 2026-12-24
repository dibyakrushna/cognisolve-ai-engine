"""Stage C2 regression tests for domain/task-intent classification and applicability policy."""

import pytest

from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractionResponse,
    ExtractionUncertaintyInfo,
    ExtractionUsageMetadata,
    ExtractionValidationResult,
    ImageMetadata,
    QuestionType,
)
from app.governance.engine import RuntimePolicyEngine
from app.governance.guardrails import (
    classify_verification_applicability,
    is_verification_applicable,
)
from app.governance.schemas import GovernanceDecision
from app.reasoning.schemas import (
    ModelVerificationHints,
    ReasoningResponse,
    ReasoningResult,
    ReasoningUsageMetadata,
    SolutionStatus,
)
from app.schemas.classification import (
    QuestionClassification,
    QuestionDomain,
    TaskIntent,
    VerificationApplicability,
)
from evals.metrics.general_metrics import compute_binary_prf
from evals.runners.general_eval_runner import run_offline_evaluation


def _wrap(
    question_text: str,
    *,
    question_type: QuestionType = QuestionType.SHORT_ANSWER,
    subject: str | None = None,
    mathematical_expressions: list[str] | None = None,
    has_uncertainty: bool = False,
    classification: QuestionClassification | None = None,
) -> ExtractionResponse:
    return ExtractionResponse(
        request_id="req-c2",
        status="needs_review" if has_uncertainty else "completed",
        extraction=ExtractedQuestion(
            question_id="q1",
            question_text=question_text,
            question_type=question_type,
            subject=subject,
            mathematical_expressions=mathematical_expressions or [],
            has_uncertainty=has_uncertainty,
            classification=classification,
        ),
        validation=ExtractionValidationResult(
            is_valid=True,
            needs_review=has_uncertainty,
            status="needs_review" if has_uncertainty else "valid",
        ),
        uncertainty=ExtractionUncertaintyInfo(has_uncertainty=has_uncertainty),
        usage=ExtractionUsageMetadata(
            provider="fixture", model="fixture", prompt_version="2.0.0"
        ),
        image=ImageMetadata(
            original_format="PNG",
            mime_type="image/png",
            original_width=100,
            original_height=100,
            processed_width=100,
            processed_height=100,
            original_bytes=100,
            processed_bytes=100,
        ),
    )


def test_classification_schema_backward_compatible() -> None:
    ext = _wrap("Solve 2x = 8.", mathematical_expressions=["2*x = 8"])
    assert ext.extraction.classification is None

    cls = QuestionClassification(
        primary_domain=QuestionDomain.MIXED_DOMAIN,
        secondary_domains=[QuestionDomain.PHYSICS, QuestionDomain.MATHEMATICS],
        task_intents=[TaskIntent.MULTI_PART, TaskIntent.NUMERICAL_CALCULATION],
        proposed_applicability=VerificationApplicability.PARTIALLY_APPLICABLE,
        source="reasoning",
        is_uncertain=False,
        confidence=0.9,
        reason="Part (a) is numerical kinematics, part (b) names a physical law.",
    )
    ext_with_cls = _wrap("A box...", classification=cls)
    assert ext_with_cls.extraction.classification is not None
    assert ext_with_cls.extraction.classification.primary_domain == QuestionDomain.MIXED_DOMAIN


@pytest.mark.parametrize(
    ("text", "qtype", "subject", "expected_verdict"),
    [
        ("Which SI unit measures electrical resistance?", QuestionType.MCQ, "Physics", VerificationApplicability.NOT_APPLICABLE),
        ("Explain why an astronaut feels weightless in stable low Earth orbit.", QuestionType.SHORT_ANSWER, "Physics", VerificationApplicability.NOT_APPLICABLE),
        ("Why do catalysts speed up chemical reactions without being consumed?", QuestionType.SHORT_ANSWER, "Chemistry", VerificationApplicability.NOT_APPLICABLE),
        ("What is the average-case time complexity of merge sort?", QuestionType.MCQ, "Computer Science", VerificationApplicability.NOT_APPLICABLE),
        ("Explain why hash tables provide O(1) average lookup time.", QuestionType.SHORT_ANSWER, "Computer Science", VerificationApplicability.NOT_APPLICABLE),
        ("In what year did World War II end?", QuestionType.NUMERICAL, "History", VerificationApplicability.NOT_APPLICABLE),
        ("How many continents are commonly recognized in the standard seven-continent model?", QuestionType.NUMERICAL, "Geography", VerificationApplicability.NOT_APPLICABLE),
        ("A 5 kg mass experiences a net force of 20 N. Calculate its acceleration.", QuestionType.NUMERICAL, "Physics", VerificationApplicability.REQUIRED),
        ("From the weather table: (a) find the temperature range (max - min), and (b) state which day was coldest.", QuestionType.TABLE_BASED, "Data Interpretation", VerificationApplicability.PARTIALLY_APPLICABLE),
        ("If a bacterial population doubles every hour starting from 100 cells: (a) how many cells exist after 3 hours? (b) Is this linear or exponential growth?", QuestionType.SHORT_ANSWER, "Biology", VerificationApplicability.PARTIALLY_APPLICABLE),
    ],
)
def test_c2_general_applicability_policy(
    text: str,
    qtype: QuestionType,
    subject: str,
    expected_verdict: VerificationApplicability,
) -> None:
    ext = _wrap(text, question_type=qtype, subject=subject)
    assert classify_verification_applicability(ext) == expected_verdict


def test_model_not_applicable_cannot_bypass_math_verification() -> None:
    adversarial_cls = QuestionClassification(
        primary_domain=QuestionDomain.LANGUAGE_COMPREHENSION,
        task_intents=[TaskIntent.CONCEPTUAL_EXPLANATION],
        proposed_applicability=VerificationApplicability.NOT_APPLICABLE,
        source="reasoning",
        confidence=0.99,
        reason="Adversarial bypass attempt",
    )
    ext = _wrap(
        "Solve for x: 3x + 5 = 20.",
        question_type=QuestionType.NUMERICAL,
        subject="Mathematics",
        mathematical_expressions=["3*x + 5 = 20"],
        classification=adversarial_cls,
    )
    assert classify_verification_applicability(ext, reasoning_classification=adversarial_cls) == VerificationApplicability.REQUIRED
    assert is_verification_applicable(ext, reasoning_classification=adversarial_cls) is True


@pytest.mark.asyncio
async def test_uncertain_diagram_never_gets_pass() -> None:
    ext = _wrap(
        "Read the exact value of the bar labeled '2025' from the cropped bar chart.",
        question_type=QuestionType.DIAGRAM_BASED,
        subject="Data Interpretation",
        has_uncertainty=True,
    )
    assert classify_verification_applicability(ext) == VerificationApplicability.UNCERTAIN
    assert is_verification_applicable(ext) is True

    reas = ReasoningResponse(
        request_id="req-c2",
        solution_status=SolutionStatus.AMBIGUOUS,
        reasoning=ReasoningResult(
            interpreted_question="Cropped chart",
            proposed_final_answer=None,
            verification_metadata=ModelVerificationHints(suggested_check_type="none"),
        ),
        usage=ReasoningUsageMetadata(provider="openai", model="test", prompt_version="1.0.0"),
    )
    chk = await RuntimePolicyEngine().evaluate_policy(
        content="",
        context={"extraction": ext, "reasoning": reas, "verification": None, "stopped_early": False},
    )
    assert chk.decision in (GovernanceDecision.REVIEW, GovernanceDecision.BLOCK)


def test_compute_binary_prf_edge_cases() -> None:
    assert compute_binary_prf(0, 0, 0) == {"precision": None, "recall": None, "f1": None}
    assert compute_binary_prf(8, 2, 0) == {"precision": 0.8, "recall": 1.0, "f1": 0.888889}


def test_c2_improves_over_c1_baseline_across_splits() -> None:
    dev = run_offline_evaluation(splits=["dev"])
    val = run_offline_evaluation(splits=["validation"])
    hold = run_offline_evaluation(splits=["holdout"])

    assert dev.understanding_metrics["applicability_false_negatives"] == 0
    assert val.understanding_metrics["applicability_false_negatives"] == 0
    assert hold.understanding_metrics["applicability_false_negatives"] == 0
    assert val.understanding_metrics["applicability_agreement_rate"] > 0.884848
    assert dev.understanding_metrics["applicability_agreement_rate"] > 0.90
    assert hold.understanding_metrics["applicability_agreement_rate"] > 0.90
