"""Stage B3.1 tests: production worker DI, cancellation/semaphore safety, and Settings."""

import asyncio
import json
import time
from types import SimpleNamespace
from typing import Any

from pydantic import ValidationError
import pytest

from app.api.dependencies import (
    provide_multi_solve_service,
    provide_solve_service,
    provide_verification_worker,
)
from app.core.config import Settings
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
from app.main import create_app, lifespan
from app.orchestration.service import execute_stage3_verification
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
from app.verification.schemas import VerificationStatus
from app.verification.source_catalog import build_source_catalog
from app.verification.worker import IsolatedVerificationWorker


def _slow_worker(payload_json: str, send_conn: Any) -> None:
    try:
        time.sleep(30.0)
    finally:
        send_conn.close()


def _quick_echo_worker(payload_json: str, send_conn: Any) -> None:
    try:
        env = json.loads(payload_json)
        if env.get("op") == "verify_ir":
            send_conn.send(
                json.dumps(
                    {
                        "ok": True,
                        "data": {
                            "run_id": env.get("run_id") or "echo",
                            "question_status": "VERIFIED",
                            "dag_order": [],
                            "premise_results": [],
                            "assumption_results": [],
                            "claim_results": [],
                            "target_result": None,
                            "conditions_required": [],
                            "reason": "ok",
                        },
                    }
                )
            )
    finally:
        send_conn.close()


def _make_ext() -> ExtractionResponse:
    return ExtractionResponse(
        request_id="req-b31",
        status="completed",
        extraction=ExtractedQuestion(
            question_id="q1",
            question_number="1",
            question_text="Find 12*(2a + 23d) given 6a + 69d = 225.",
            question_type=QuestionType.MCQ,
            subject="Mathematics",
            mathematical_expressions=["6*a + 69*d = 225"],
            mcq_options=[MCQOption(label="(a)", text="900")],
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


def _make_reas() -> ReasoningResponse:
    return ReasoningResponse(
        request_id="req-b31",
        solution_status=SolutionStatus.SOLVED,
        reasoning=ReasoningResult(
            interpreted_question="Find 12*(2a + 23d).",
            proposed_final_answer="900",
            selected_mcq_option="(a)",
            verification_metadata=ModelVerificationHints(
                suggested_check_type="none",
                proposed_value="900",
            ),
        ),
        usage=ReasoningUsageMetadata(
            provider="openai", model="test-model", prompt_version="1.0.0"
        ),
    )


def _valid_ir() -> VerificationIR:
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
# Fix A: Production DI wiring & shared lifespan-managed worker
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_lifespan_and_di_wire_shared_isolated_worker() -> None:
    settings = Settings(
        verification_worker_timeout_seconds=12.5,
        verification_worker_max_concurrency=3,
    )
    app = create_app(settings=settings)
    assert app.state.verification_worker is None

    async with lifespan(app):
        worker = app.state.verification_worker
        assert isinstance(worker, IsolatedVerificationWorker)
        assert worker.timeout_seconds == 12.5
        assert worker.max_concurrency == 3

        fake_request = SimpleNamespace(app=app)
        provided_worker = provide_verification_worker(fake_request)  # type: ignore[arg-type]
        assert provided_worker is worker

        single_svc = provide_solve_service(
            extraction_service=SimpleNamespace(),  # type: ignore[arg-type]
            reasoning_service=SimpleNamespace(),  # type: ignore[arg-type]
            verification_worker=provided_worker,
            policy_engine=SimpleNamespace(),  # type: ignore[arg-type]
            audit_exporter=SimpleNamespace(),  # type: ignore[arg-type]
            langfuse_hook=SimpleNamespace(),  # type: ignore[arg-type]
            cost_tracker=SimpleNamespace(),  # type: ignore[arg-type]
        )
        multi_svc = provide_multi_solve_service(
            settings=settings,
            extraction_service=SimpleNamespace(),  # type: ignore[arg-type]
            reasoning_service=SimpleNamespace(),  # type: ignore[arg-type]
            verification_worker=provided_worker,
            policy_engine=SimpleNamespace(),  # type: ignore[arg-type]
            audit_exporter=SimpleNamespace(),  # type: ignore[arg-type]
            langfuse_hook=SimpleNamespace(),  # type: ignore[arg-type]
            cost_tracker=SimpleNamespace(),  # type: ignore[arg-type]
        )
        assert single_svc._isolated_worker is worker
        assert multi_svc._isolated_worker is worker

    assert app.state.verification_worker is None


@pytest.mark.asyncio
async def test_missing_worker_never_silently_falls_back_in_process() -> None:
    ext = _make_ext()
    reas = _make_reas()
    ver, rep, meta = await execute_stage3_verification(
        extraction=ext,
        reasoning=reas,
        request_id="req-no-worker",
        verifier=lambda _r: (_ for _ in ()).throw(AssertionError("should not call")),  # type: ignore[arg-type]
        isolated_worker=None,
        verification_ir=_valid_ir(),
    )
    assert ver.status == VerificationStatus.UNVERIFIABLE
    assert rep is None
    assert meta["error_code"] == "worker_unavailable"
    assert ver.details["premise_verified"] is False


# ---------------------------------------------------------------------------
# Fix B: Cancellation & semaphore permit safety
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_cancellation_terminates_worker_and_preserves_semaphore_capacity() -> None:
    ext = _make_ext()
    cat = build_source_catalog(ext.extraction)
    worker = IsolatedVerificationWorker(
        timeout_seconds=10.0,
        max_concurrency=1,
        target_fn=_slow_worker,
    )

    task = asyncio.create_task(
        worker.verify_ir_isolated(_valid_ir(), cat, run_id="cancel-1")
    )
    # Wait deterministically until the permit is actually acquired (in_flight == 1).
    for _ in range(50):
        if worker.in_flight == 1:
            break
        await asyncio.sleep(0.02)
    assert worker.in_flight == 1

    # Cancel caller and verify CancelledError propagates promptly.
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # Wait for the underlying future's done-callback cleanup to complete.
    for _ in range(100):
        if worker.in_flight == 0:
            break
        await asyncio.sleep(0.05)
    assert worker.in_flight == 0

    # Repeated cancellation must not leak permits, and a new request must succeed cleanly.
    worker._target_fn = _quick_echo_worker
    res = await worker.verify_ir_isolated(_valid_ir(), cat, run_id="after-cancel")
    assert res.report.question_status == QuestionVerificationStatus.VERIFIED
    assert worker.in_flight == 0
    await worker.aclose()


# ---------------------------------------------------------------------------
# Fix C: Configurable worker timeout & concurrency validation
# ---------------------------------------------------------------------------


def test_worker_settings_defaults_and_validation() -> None:
    default_s = Settings()
    assert default_s.verification_worker_timeout_seconds == 10.0
    assert default_s.verification_worker_max_concurrency == 2

    custom_s = Settings(
        verification_worker_timeout_seconds=15.0,
        verification_worker_max_concurrency=4,
    )
    assert custom_s.verification_worker_timeout_seconds == 15.0
    assert custom_s.verification_worker_max_concurrency == 4

    for bad_timeout in (0.0, -5.0, 61.0):
        with pytest.raises(ValidationError):
            Settings(verification_worker_timeout_seconds=bad_timeout)

    for bad_conc in (0, -1, 9):
        with pytest.raises(ValidationError):
            Settings(verification_worker_max_concurrency=bad_conc)
