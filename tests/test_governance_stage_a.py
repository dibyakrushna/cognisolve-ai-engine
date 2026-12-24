"""Stage A global governance hardening & parity tests (Corrections 1-5)."""

import pytest

from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractionResponse,
    ExtractionUncertaintyInfo,
    ExtractionUsageMetadata,
    ExtractionValidationResult,
    ImageMetadata,
    MCQOption,
    QuestionType,
)
from app.governance.engine import RuntimePolicyEngine
from app.governance.guardrails import (
    evaluate_final_answer_coverage_guardrail,
    is_verification_applicable,
)
from app.governance.schemas import GovernanceDecision
from app.extraction.service import MultiQuestionExtractionResult
from app.orchestration.multi_service import MultiQuestionSolveService
from app.orchestration.service import SolveOrchestrationService
from app.reasoning.schemas import (
    ModelVerificationHints,
    ReasoningResponse,
    ReasoningResult,
    ReasoningUsageMetadata,
    SolutionStatus,
)
from app.verification.schemas import (
    VerificationMethod,
    VerificationResult,
    VerificationStatus,
)


def _img() -> ImageMetadata:
    return ImageMetadata(
        original_format="PNG",
        mime_type="image/png",
        original_width=100,
        original_height=100,
        processed_width=100,
        processed_height=100,
        original_bytes=1000,
        processed_bytes=1000,
    )


def _ext_usage() -> ExtractionUsageMetadata:
    return ExtractionUsageMetadata(
        provider="gemini", model="test-model", prompt_version="2.0.0"
    )


def _make_extraction(
    *,
    question_text: str,
    question_type: QuestionType = QuestionType.MCQ,
    subject: str | None = "Mathematics",
    mathematical_expressions: list[str] | None = None,
    mcq_options: list[MCQOption] | None = None,
) -> ExtractionResponse:
    return ExtractionResponse(
        request_id="req-stage-a",
        status="completed",
        extraction=ExtractedQuestion(
            question_id="q1",
            question_number="1",
            question_text=question_text,
            question_type=question_type,
            subject=subject,
            mathematical_expressions=mathematical_expressions or [],
            mcq_options=mcq_options or [],
        ),
        validation=ExtractionValidationResult(
            is_valid=True, needs_review=False, status="valid"
        ),
        uncertainty=ExtractionUncertaintyInfo(has_uncertainty=False),
        usage=_ext_usage(),
        image=_img(),
    )


def _make_reasoning(
    *,
    proposed_final_answer: str | None,
    selected_mcq_option: str | None = None,
    suggested_check_type: str = "numeric",
    candidate_expression: str | None = None,
) -> ReasoningResponse:
    return ReasoningResponse(
        request_id="req-stage-a",
        solution_status=SolutionStatus.SOLVED,
        reasoning=ReasoningResult(
            interpreted_question="Test question",
            proposed_final_answer=proposed_final_answer,
            selected_mcq_option=selected_mcq_option,
            verification_metadata=ModelVerificationHints(
                suggested_check_type=suggested_check_type,  # type: ignore[arg-type]
                candidate_expression=candidate_expression,
                proposed_value=proposed_final_answer,
            ),
        ),
        usage=ReasoningUsageMetadata(
            provider="openai", model="test-model", prompt_version="1.0.0"
        ),
    )


async def _evaluate(
    extraction: ExtractionResponse,
    reasoning: ReasoningResponse,
    verification: VerificationResult | None,
):
    engine = RuntimePolicyEngine()
    return await engine.evaluate_policy(
        content=reasoning.reasoning.proposed_final_answer or "",
        context={
            "extraction": extraction,
            "reasoning": reasoning,
            "verification": verification,
            "stopped_early": False,
        },
    )


# ---------------------------------------------------------------------------
# Correction 1: Quantitative question applicability (no metadata required)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "question_text",
    [
        "How many ways can 5 people sit in a row?",
        "What is the probability of getting two heads?",
        "If a train travels 60 km in 2 hours, what is its speed?",
        "What is the ratio of boys to girls if there are 12 boys and 18 girls?",
        "A shirt costs 400 and is sold at a 20% discount. What is the profit or loss?",
        "Find the simple interest on 1000 for 2 years at 5% interest rate.",
        "What is the average of 10, 20, and 30?",
        "Convert 5 km to meters.",
    ],
)
def test_quantitative_word_problems_require_verification_without_metadata(
    question_text: str,
) -> None:
    ext = _make_extraction(
        question_text=question_text,
        question_type=QuestionType.MCQ,
        subject=None,
        mathematical_expressions=[],
    )
    assert is_verification_applicable(ext) is True


@pytest.mark.parametrize(
    "question_text",
    [
        "Who wrote the play Hamlet?",
        "In 1945, which treaty ended the conflict?",
        "Explain photosynthesis.",
    ],
)
def test_conceptual_non_math_questions_do_not_require_sympy(
    question_text: str,
) -> None:
    ext = _make_extraction(
        question_text=question_text,
        question_type=QuestionType.SHORT_ANSWER,
        subject="General",
        mathematical_expressions=[],
    )
    assert is_verification_applicable(ext) is False


@pytest.mark.asyncio
async def test_math_question_with_llm_none_bypass_returns_review() -> None:
    ext = _make_extraction(
        question_text="What is the probability of getting two heads?",
        subject=None,
        mathematical_expressions=[],
    )
    reas = _make_reasoning(proposed_final_answer="1/4", suggested_check_type="none")
    ver = VerificationResult(
        request_id="req-stage-a",
        status=VerificationStatus.UNVERIFIABLE,
        method=VerificationMethod.NONE,
        reason="Skipped.",
        proposed_answer="1/4",
        details={"applicable": False},
    )
    res = await _evaluate(ext, reas, ver)
    assert res.decision == GovernanceDecision.REVIEW


# ---------------------------------------------------------------------------
# Correction 2 & 4: Final-answer coverage across ALL 5 SymPy methods
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("method", "expr", "proposed", "valid_details", "intermediate_details", "malformed_details"),
    [
        (
            VerificationMethod.SYMPY_EQUIVALENCE,
            "(x+1)**2",
            "x**2+2*x+1",
            {"comparison": "symbolic_zero"},
            {"foo": "bar"},
            {"comparison": "unknown"},
        ),
        (
            VerificationMethod.SYMPY_SUBSTITUTION,
            "a+(n-1)*d=124",
            "25",
            {"comparison": "symbolic_zero", "variable": "n", "applied_substitutions": {"a": "4", "d": "5"}},
            {"variable": "n"},
            {"comparison": "symbolic_zero", "variable": "n", "applied_substitutions": "bad"},
        ),
        (
            VerificationMethod.SYMPY_NUMERIC,
            "17/2*(3+99)",
            "867",
            {"expected": 867.0, "proposed": 867.0, "tolerance": 1e-6},
            {"expected": 867.0},
            {"expected": True, "proposed": True, "tolerance": 1e-6},
        ),
        (
            VerificationMethod.SYMPY_PROGRESSION,
            "1/(a*b*c), 1/(a*b*d), 1/(a*c*d)",
            "A.P.",
            {
                "terms": ["t1", "t2", "t3"],
                "differences": ["d", "d"],
                "is_ap": True,
                "claimed_classification": "ap",
            },
            {"terms": ["t1", "t2", "t3"], "is_ap": False, "claimed_classification": "ap"},
            {"terms": "not-a-list", "is_ap": True, "claimed_classification": "ap"},
        ),
        (
            VerificationMethod.SYMPY_MULTI_EQUATION,
            "6*a+69*d=225",
            "900",
            {"target": "12*(2*a+23*d)", "evaluated": "900", "comparison": "symbolic_zero"},
            {"checks": [{"equation": "6*a+69*d=225", "satisfied": True}]},
            {"target": "", "comparison": "symbolic_zero"},
        ),
    ],
)
def test_final_answer_coverage_all_five_methods(
    method: VerificationMethod,
    expr: str,
    proposed: str,
    valid_details: dict,
    intermediate_details: dict,
    malformed_details: dict,
) -> None:
    reas = _make_reasoning(proposed_final_answer=proposed)

    # 1. Valid evidence + matching final answer -> PASS
    ok = VerificationResult(
        request_id="r",
        status=VerificationStatus.VERIFIED,
        method=method,
        reason="ok",
        expression=expr,
        proposed_answer=proposed,
        details=valid_details,
    )
    assert evaluate_final_answer_coverage_guardrail(reas, ok).passed is True

    # 2. Empty details -> REVIEW
    empty = ok.model_copy(update={"details": {}})
    f_empty = evaluate_final_answer_coverage_guardrail(reas, empty)
    assert f_empty.passed is False and f_empty.recommended_decision == GovernanceDecision.REVIEW

    # 3. Intermediate/incomplete evidence -> REVIEW
    inter = ok.model_copy(update={"details": intermediate_details})
    f_inter = evaluate_final_answer_coverage_guardrail(reas, inter)
    assert f_inter.passed is False and f_inter.recommended_decision == GovernanceDecision.REVIEW

    # 4. Mismatched proposed answer -> REVIEW
    mismatch = ok.model_copy(update={"proposed_answer": "999999"})
    f_mis = evaluate_final_answer_coverage_guardrail(reas, mismatch)
    assert f_mis.passed is False and f_mis.recommended_decision == GovernanceDecision.REVIEW

    # 5. Malformed evidence -> REVIEW
    mal = ok.model_copy(update={"details": malformed_details})
    f_mal = evaluate_final_answer_coverage_guardrail(reas, mal)
    assert f_mal.passed is False and f_mal.recommended_decision == GovernanceDecision.REVIEW


# ---------------------------------------------------------------------------
# Correction 3: Automated MCQ normalization tests (no fuzzy matching)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("option_text", "proposed_answer", "expected"),
    [
        ("1/2", "1/3", GovernanceDecision.BLOCK),
        ("2,8,14", "2,14,8", GovernanceDecision.BLOCK),
        ("1,000", "1,000,000", GovernanceDecision.BLOCK),
        ("7,900,000", "790,000", GovernanceDecision.BLOCK),
        ("50%", "50", GovernanceDecision.BLOCK),
        ("50%", "0.5", GovernanceDecision.PASS),
        ("1/2", "0.5", GovernanceDecision.PASS),
        ("₹ 7,900,000", "7900000", GovernanceDecision.PASS),
        ("25th", "25", GovernanceDecision.PASS),
        ("2, 8, 14", "2,8,14", GovernanceDecision.PASS),
        ("A.P.", "AP", GovernanceDecision.PASS),
        ("approximately forty two", "42", GovernanceDecision.REVIEW),
        ("", "42", GovernanceDecision.REVIEW),
    ],
)
async def test_mcq_normalization_and_mismatch_decisions(
    option_text: str, proposed_answer: str, expected: GovernanceDecision
) -> None:
    ext = _make_extraction(
        question_text="Evaluate expression.",
        mathematical_expressions=["x"],
        mcq_options=[MCQOption(label="(a)", text=option_text)],
    )
    reas = _make_reasoning(proposed_final_answer=proposed_answer, selected_mcq_option="a")
    ver = VerificationResult(
        request_id="req-stage-a",
        status=VerificationStatus.VERIFIED,
        method=VerificationMethod.SYMPY_NUMERIC,
        reason="ok",
        expression="x",
        proposed_answer=proposed_answer,
        details={"expected": 1.0, "proposed": 1.0, "tolerance": 1e-6},
    )
    res = await _evaluate(ext, reas, ver)
    assert res.decision == expected


# ---------------------------------------------------------------------------
# Correction 5: Single-question vs multi-question governance parity
# ---------------------------------------------------------------------------


class _FakeExtractionService:
    def __init__(self, ext: ExtractionResponse) -> None:
        self._ext = ext

    async def extract(self, *, image_bytes: bytes, request_id: str | None = None):
        return self._ext

    async def extract_questions(
        self, *, image_bytes: bytes, request_id: str | None = None, extraction_instruction=None
    ) -> MultiQuestionExtractionResult:
        return MultiQuestionExtractionResult(
            request_id=request_id or "req-parity",
            status="completed",
            questions=[self._ext.extraction],
            validations={
                self._ext.extraction.question_id or "q1": self._ext.validation
            },
            uncertainty=self._ext.uncertainty,
            usage=self._ext.usage,
            image=self._ext.image,
        )


class _FakeReasoningService:
    def __init__(self, reas: ReasoningResponse) -> None:
        self._reas = reas

    def _ensure_provider(self):
        return None

    async def solve(
        self,
        *,
        extraction,
        request_id: str | None = None,
        solving_instruction=None,
        explanation_level="standard",
    ) -> ReasoningResponse:
        return self._reas


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("check_type", "cand_expr", "proposed", "mcq_sel", "ver_result", "expected_decision"),
    [
        # suggested_check_type="none" on math question -> REVIEW
        ("none", None, "4", "a", None, GovernanceDecision.REVIEW),
        # missing verification metadata (numeric with no candidate_expression) -> REVIEW
        ("numeric", None, "4", "a", None, GovernanceDecision.REVIEW),
        # successful verification with full evidence & matching option -> PASS
        (
            "numeric",
            "2 + 2",
            "4",
            "a",
            VerificationResult(
                status=VerificationStatus.VERIFIED,
                method=VerificationMethod.SYMPY_NUMERIC,
                reason="ok",
                expression="2 + 2",
                proposed_answer="4",
                details={"expected": 4.0, "proposed": 4.0, "tolerance": 1e-6},
            ),
            GovernanceDecision.PASS,
        ),
        # incorrect verification -> BLOCK
        (
            "numeric",
            "2 + 2",
            "5",
            "b",
            VerificationResult(
                status=VerificationStatus.INCORRECT,
                method=VerificationMethod.SYMPY_NUMERIC,
                reason="wrong",
                expression="2 + 2",
                proposed_answer="5",
                details={"expected": 4.0, "proposed": 5.0, "tolerance": 1e-6},
            ),
            GovernanceDecision.BLOCK,
        ),
        # MCQ option mismatch (verified 4, selected option (b)="5") -> BLOCK
        (
            "numeric",
            "2 + 2",
            "4",
            "b",
            VerificationResult(
                status=VerificationStatus.VERIFIED,
                method=VerificationMethod.SYMPY_NUMERIC,
                reason="ok",
                expression="2 + 2",
                proposed_answer="4",
                details={"expected": 4.0, "proposed": 4.0, "tolerance": 1e-6},
            ),
            GovernanceDecision.BLOCK,
        ),
        # incomplete final-answer evidence (details={}) -> REVIEW
        (
            "numeric",
            "2 + 2",
            "4",
            "a",
            VerificationResult(
                status=VerificationStatus.VERIFIED,
                method=VerificationMethod.SYMPY_NUMERIC,
                reason="ok",
                expression="2 + 2",
                proposed_answer="4",
                details={},
            ),
            GovernanceDecision.REVIEW,
        ),
    ],
)
async def test_single_and_multi_question_governance_parity(
    check_type: str,
    cand_expr: str | None,
    proposed: str,
    mcq_sel: str,
    ver_result: VerificationResult | None,
    expected_decision: GovernanceDecision,
) -> None:
    ext = _make_extraction(
        question_text="Evaluate 2 + 2.",
        mathematical_expressions=["2 + 2"],
        mcq_options=[MCQOption(label="(a)", text="4"), MCQOption(label="(b)", text="5")],
    )
    reas = _make_reasoning(
        proposed_final_answer=proposed,
        selected_mcq_option=mcq_sel,
        suggested_check_type=check_type,
        candidate_expression=cand_expr,
    )

    def _verifier(_req):
        assert ver_result is not None
        return ver_result

    engine = RuntimePolicyEngine()
    single_svc = SolveOrchestrationService(
        extraction_service=_FakeExtractionService(ext),  # type: ignore[arg-type]
        reasoning_service=_FakeReasoningService(reas),  # type: ignore[arg-type]
        verifier=_verifier,
        policy_engine=engine,
    )
    multi_svc = MultiQuestionSolveService(
        extraction_service=_FakeExtractionService(ext),  # type: ignore[arg-type]
        reasoning_service=_FakeReasoningService(reas),  # type: ignore[arg-type]
        verifier=_verifier,
        policy_engine=engine,
    )

    single_res = await single_svc.solve(image_bytes=b"img", request_id="req-parity")
    multi_res = await multi_svc.solve(image_bytes=b"img", request_id="req-parity")

    assert single_res.governance is not None
    assert multi_res.questions[0].governance is not None
    assert single_res.governance.decision == expected_decision
    assert multi_res.questions[0].governance.decision == expected_decision
