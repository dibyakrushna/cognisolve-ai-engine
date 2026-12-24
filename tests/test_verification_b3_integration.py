"""Stage B3 tests: process-isolated worker, B2 runtime integration, and provenance guardrail."""

import asyncio
import os
import time
from typing import Any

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
from app.extraction.service import MultiQuestionExtractionResult
from app.governance.engine import RuntimePolicyEngine
from app.governance.guardrails import evaluate_premise_provenance_guardrail
from app.governance.schemas import GovernanceDecision
from app.orchestration.multi_service import MultiQuestionSolveService
from app.orchestration.service import SolveOrchestrationService, execute_stage3_verification
from app.reasoning.schemas import (
    ModelVerificationHints,
    ReasoningResponse,
    ReasoningResult,
    ReasoningUsageMetadata,
    SolutionStatus,
)
from app.verification.ir import (
    EvaluateExpressionClaim,
    MathRelation,
    PremiseNode,
    QuestionVerificationStatus,
    RelationOp,
    VerificationIR,
)
from app.verification.provenance import verify_ir
from app.verification.schemas import (
    VerificationMethod,
    VerificationRequest,
    VerificationResult,
    VerificationStatus,
)
from app.verification.source_catalog import build_source_catalog
from app.verification.worker import IsolatedVerificationWorker, MAX_WORKER_PAYLOAD_BYTES


# Module-level picklable worker targets for Windows spawn context.
def _hanging_worker(payload_json: str, send_conn: Any) -> None:
    try:
        time.sleep(30.0)
    finally:
        send_conn.close()


def _crashing_worker(payload_json: str, send_conn: Any) -> None:
    os._exit(3)


def _malformed_worker(payload_json: str, send_conn: Any) -> None:
    try:
        send_conn.send("{not-valid-json")
    finally:
        send_conn.close()


def _make_ext(
    *,
    text: str = "Find 12*(2a + 23d) given 6a + 69d = 225.",
    exprs: list[str] | None = None,
    mcq_options: list[MCQOption] | None = None,
) -> ExtractionResponse:
    return ExtractionResponse(
        request_id="req-b3",
        status="completed",
        extraction=ExtractedQuestion(
            question_id="q1",
            question_number="1",
            question_text=text,
            question_type=QuestionType.MCQ,
            subject="Mathematics",
            mathematical_expressions=exprs if exprs is not None else ["6*a + 69*d = 225"],
            mcq_options=mcq_options or [MCQOption(label="(a)", text="900")],
        ),
        validation=ExtractionValidationResult(
            is_valid=True, needs_review=False, status="valid"
        ),
        uncertainty=ExtractionUncertaintyInfo(has_uncertainty=False),
        usage=ExtractionUsageMetadata(
            provider="gemini", model="test-model", prompt_version="2.0.0"
        ),
        image=ImageMetadata(
            original_format="PNG",
            mime_type="image/png",
            original_width=100,
            original_height=100,
            processed_width=100,
            processed_height=100,
            original_bytes=1000,
            processed_bytes=1000,
        ),
    )


def _make_reas(
    *,
    proposed: str = "900",
    selected_opt: str | None = "(a)",
    check_type: str = "none",
) -> ReasoningResponse:
    return ReasoningResponse(
        request_id="req-b3",
        solution_status=SolutionStatus.SOLVED,
        reasoning=ReasoningResult(
            interpreted_question="Find 12*(2a + 23d).",
            proposed_final_answer=proposed,
            selected_mcq_option=selected_opt,
            verification_metadata=ModelVerificationHints(
                suggested_check_type=check_type,  # type: ignore[arg-type]
                proposed_value=proposed,
            ),
        ),
        usage=ReasoningUsageMetadata(
            provider="openai", model="test-model", prompt_version="1.0.0"
        ),
    )


def _valid_q11_ir() -> VerificationIR:
    return VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="6*a + 69*d", op=RelationOp.EQ, rhs="225"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                target_expression="12*(2*a + 23*d)",
                proposed_value="900",
            )
        ],
        final_claim_id="c_1",
    )


# ---------------------------------------------------------------------------
# Worker isolation tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_worker_normal_ir_and_legacy_execution() -> None:
    ext = _make_ext()
    cat = build_source_catalog(ext.extraction)
    worker = IsolatedVerificationWorker(timeout_seconds=25.0, max_concurrency=2)

    ir_res = await worker.verify_ir_isolated(_valid_q11_ir(), cat, run_id="w-ir")
    assert ir_res.report.question_status == QuestionVerificationStatus.VERIFIED
    assert ir_res.meta.timed_out is False
    assert ir_res.meta.worker_pid is not None
    assert ir_res.meta.exit_code == 0

    leg_res = await worker.verify_legacy_isolated(
        VerificationRequest(
            check_type="numeric",
            expression="17/2*(3 + 99)",
            proposed_answer="867",
            request_id="w-leg",
        )
    )
    assert leg_res.result.status == VerificationStatus.VERIFIED
    assert leg_res.meta.exit_code == 0


@pytest.mark.asyncio
async def test_worker_timeout_actually_terminates_process() -> None:
    ext = _make_ext()
    cat = build_source_catalog(ext.extraction)
    worker = IsolatedVerificationWorker(
        timeout_seconds=0.3,
        max_concurrency=1,
        target_fn=_hanging_worker,
    )
    res = await worker.verify_ir_isolated(_valid_q11_ir(), cat, run_id="w-to")
    assert res.report.question_status == QuestionVerificationStatus.UNVERIFIABLE
    assert res.meta.timed_out is True
    assert res.meta.terminated is True
    assert res.meta.error_code == "verification_timeout"
    assert res.meta.worker_pid is not None
    # Non-zero exit code proves the OS actually terminated the runaway child process.
    assert res.meta.exit_code is not None and res.meta.exit_code != 0


@pytest.mark.asyncio
async def test_worker_crash_and_malformed_response_handled_safely() -> None:
    ext = _make_ext()
    cat = build_source_catalog(ext.extraction)

    crash_worker = IsolatedVerificationWorker(
        timeout_seconds=15.0, target_fn=_crashing_worker
    )
    r_crash = await crash_worker.verify_ir_isolated(_valid_q11_ir(), cat, run_id="w-crash")
    assert r_crash.report.question_status == QuestionVerificationStatus.UNVERIFIABLE
    assert r_crash.meta.error_code == "worker_crashed"

    bad_worker = IsolatedVerificationWorker(
        timeout_seconds=15.0, target_fn=_malformed_worker
    )
    r_bad = await bad_worker.verify_ir_isolated(_valid_q11_ir(), cat, run_id="w-bad")
    assert r_bad.report.question_status == QuestionVerificationStatus.UNVERIFIABLE
    assert r_bad.meta.error_code == "malformed_worker_response"


@pytest.mark.asyncio
async def test_worker_concurrent_requests_and_payload_bound() -> None:
    ext = _make_ext()
    cat = build_source_catalog(ext.extraction)
    worker = IsolatedVerificationWorker(timeout_seconds=10.0, max_concurrency=2)

    results = await asyncio.gather(
        worker.verify_ir_isolated(_valid_q11_ir(), cat, run_id="c1"),
        worker.verify_ir_isolated(_valid_q11_ir(), cat, run_id="c2"),
        worker.verify_ir_isolated(_valid_q11_ir(), cat, run_id="c3"),
    )
    assert all(r.report.question_status == QuestionVerificationStatus.VERIFIED for r in results)

    # Oversized payload rejected before spawning a child process
    big_ext = _make_ext(text="x" * 1000, exprs=[f"y = {i}" for i in range(400)])
    # Ensure serialized catalog exceeds MAX_WORKER_PAYLOAD_BYTES
    big_cat = build_source_catalog(big_ext.extraction)
    assert len(big_cat.model_dump_json().encode("utf-8")) > MAX_WORKER_PAYLOAD_BYTES
    r_big = await worker.verify_ir_isolated(_valid_q11_ir(), big_cat, run_id="w-big")
    assert r_big.report.question_status == QuestionVerificationStatus.UNVERIFIABLE
    assert r_big.meta.error_code == "payload_too_large"
    assert r_big.meta.worker_pid is None


@pytest.mark.asyncio
async def test_worker_rejects_unsupported_symbolic_input() -> None:
    ext = _make_ext()
    cat = build_source_catalog(ext.extraction)
    worker = IsolatedVerificationWorker(timeout_seconds=10.0)
    bad_ir = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="6*a + 69*d", op=RelationOp.EQ, rhs="225"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                target_expression="eval('1+1')",
                proposed_value="2",
            )
        ],
        final_claim_id="c_1",
    )
    res = await worker.verify_ir_isolated(bad_ir, cat, run_id="w-unsafe")
    assert res.report.question_status == QuestionVerificationStatus.UNVERIFIABLE


# ---------------------------------------------------------------------------
# Premise provenance governance guardrail tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_premise_provenance_guardrail_all_outcomes() -> None:
    ext = _make_ext()
    cat = build_source_catalog(ext.extraction)
    engine = RuntimePolicyEngine()
    reas = _make_reas(proposed="900", selected_opt="(a)")

    # 1. Grounded and verified IR -> PASS
    good_report = verify_ir(_valid_q11_ir(), cat, run_id="g-ok")
    good_ver = VerificationResult(
        request_id="g-ok",
        status=VerificationStatus.VERIFIED,
        method=VerificationMethod.SYMPY_MULTI_EQUATION,
        reason="ok",
        proposed_answer="900",
        details={"applicable": True, "target": "12*(2*a+23*d)", "comparison": "symbolic_zero"},
    )
    chk_ok = await engine.evaluate_policy(
        content="900",
        context={"extraction": ext, "reasoning": reas, "verification": good_ver, "ir_report": good_report},
    )
    assert chk_ok.decision == GovernanceDecision.PASS

    # 2. Contradicted / fabricated premise -> REVIEW (never PASS)
    bad_ir = VerificationIR(
        premises=[
            PremiseNode(
                premise_id="p_1",
                relation=MathRelation(lhs="6*a + 69*d", op=RelationOp.EQ, rhs="999"),
                source_id="src_expr_0",
            )
        ],
        claims=[
            EvaluateExpressionClaim(
                claim_id="c_1",
                depends_on=["p_1"],
                target_expression="12*(2*a + 23*d)",
                proposed_value="900",
            )
        ],
        final_claim_id="c_1",
    )
    bad_report = verify_ir(bad_ir, cat, run_id="g-bad")
    f_bad = evaluate_premise_provenance_guardrail(ext, good_ver, ir_report=bad_report)
    assert f_bad.passed is False
    assert f_bad.recommended_decision == GovernanceDecision.REVIEW

    # 3. Missing provenance evidence on applicable math question -> REVIEW
    f_miss = evaluate_premise_provenance_guardrail(ext, None, ir_report=None)
    assert f_miss.passed is False
    assert f_miss.recommended_decision == GovernanceDecision.REVIEW

    # 4. Explicit legacy premise_verified=False -> REVIEW
    leg_ver = good_ver.model_copy(update={"details": {"applicable": True, "premise_verified": False}})
    f_leg = evaluate_premise_provenance_guardrail(ext, leg_ver, ir_report=None)
    assert f_leg.passed is False
    assert f_leg.recommended_decision == GovernanceDecision.REVIEW

    # 5. BLOCK > REVIEW > PASS precedence preserved (wrong MCQ option overrides REVIEW)
    wrong_mcq_reas = _make_reas(proposed="900", selected_opt="(b)")
    ext_two = _make_ext(mcq_options=[MCQOption(label="(a)", text="900"), MCQOption(label="(b)", text="950")])
    chk_block = await engine.evaluate_policy(
        content="900",
        context={
            "extraction": ext_two,
            "reasoning": wrong_mcq_reas,
            "verification": good_ver,
            "ir_report": bad_report,
        },
    )
    assert chk_block.decision == GovernanceDecision.BLOCK


# ---------------------------------------------------------------------------
# Single/multi orchestration integration & parity tests
# ---------------------------------------------------------------------------


class _StubExtSvc:
    def __init__(self, ext: ExtractionResponse) -> None:
        self._ext = ext

    async def extract(self, *, image_bytes: bytes, request_id: str | None = None):
        return self._ext

    async def extract_questions(
        self, *, image_bytes: bytes, request_id: str | None = None, extraction_instruction=None
    ) -> MultiQuestionExtractionResult:
        return MultiQuestionExtractionResult(
            request_id=request_id or "req-b3",
            status="completed",
            questions=[self._ext.extraction],
            validations={self._ext.extraction.question_id or "q1": self._ext.validation},
            uncertainty=self._ext.uncertainty,
            usage=self._ext.usage,
            image=self._ext.image,
        )


class _StubReasSvc:
    def __init__(self, reas: ReasoningResponse) -> None:
        self._reas = reas

    def _ensure_provider(self):
        return None

    async def solve(
        self, *, extraction, request_id: str | None = None, solving_instruction=None, explanation_level="standard"
    ):
        return self._reas


@pytest.mark.asyncio
async def test_single_and_multi_execute_shared_b3_verification_path() -> None:
    ext = _make_ext()
    reas = _make_reas(proposed="900", selected_opt="(a)", check_type="none")
    engine = RuntimePolicyEngine()

    # Missing IR on math question -> REVIEW in BOTH single and multi services
    single_svc = SolveOrchestrationService(
        extraction_service=_StubExtSvc(ext),  # type: ignore[arg-type]
        reasoning_service=_StubReasSvc(reas),  # type: ignore[arg-type]
        policy_engine=engine,
    )
    multi_svc = MultiQuestionSolveService(
        extraction_service=_StubExtSvc(ext),  # type: ignore[arg-type]
        reasoning_service=_StubReasSvc(reas),  # type: ignore[arg-type]
        policy_engine=engine,
    )
    s_res = await single_svc.solve(image_bytes=b"img", request_id="p-miss")
    m_res = await multi_svc.solve(image_bytes=b"img", request_id="p-miss")
    assert s_res.governance is not None and m_res.questions[0].governance is not None
    assert s_res.governance.decision == GovernanceDecision.REVIEW
    assert m_res.questions[0].governance.decision == GovernanceDecision.REVIEW

    # Direct shared helper: invalid IR -> UNVERIFIABLE (never crashes, never PASS)
    bad_ver, bad_rep, bad_meta = await execute_stage3_verification(
        extraction=ext,
        reasoning=reas,
        request_id="p-inv",
        verifier=lambda _r: s_res.verification,  # type: ignore[arg-type]
        verification_ir={"not": "a valid ir"},
    )
    assert bad_ver.status == VerificationStatus.UNVERIFIABLE
    assert bad_rep is None
    assert bad_meta["error_code"] == "invalid_verification_ir"

    # Direct shared helper: valid IR through isolated worker timeout -> UNVERIFIABLE + timed_out=True
    hang_worker = IsolatedVerificationWorker(timeout_seconds=0.3, target_fn=_hanging_worker)
    to_ver, to_rep, to_meta = await execute_stage3_verification(
        extraction=ext,
        reasoning=reas,
        request_id="p-to",
        verifier=lambda _r: s_res.verification,  # type: ignore[arg-type]
        isolated_worker=hang_worker,
        verification_ir=_valid_q11_ir(),
    )
    assert to_ver.status == VerificationStatus.UNVERIFIABLE
    assert to_rep is not None
    assert to_meta["timed_out"] is True
    assert to_meta["error_code"] == "verification_timeout"
