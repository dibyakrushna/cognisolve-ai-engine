"""Stateless async orchestration coordinating extraction, reasoning, and verification."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from uuid import uuid4

from app.core.exceptions import AppError
from app.core.logging import get_logger
from app.extraction.schemas import ExtractionResponse
from app.extraction.service import ExtractionService
from app.observability.context import TraceContext, get_correlation_id, trace_scope
from app.orchestration.schemas import SolveResponse, SolveUsageSummary
from app.reasoning.schemas import ReasoningResponse, SolutionStatus
from app.reasoning.service import ReasoningService
from app.schemas.streaming import SolveEventName, SolveStreamEvent
from app.verification.schemas import (
    VerificationMethod,
    VerificationRequest,
    VerificationResult,
    VerificationStatus,
)
from app.verification.sympy_verifier import verify_math_claim

logger = get_logger(__name__)

DisconnectCheck = Callable[[], Awaitable[bool]]
VerifierFn = Callable[[VerificationRequest], VerificationResult]


def _sum_optional(*values: int | None) -> int | None:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def _build_usage_summary(
    extraction: ExtractionResponse | None,
    reasoning: ReasoningResponse | None,
) -> SolveUsageSummary:
    ext_usage = extraction.usage if extraction else None
    reas_usage = reasoning.usage if reasoning else None
    return SolveUsageSummary(
        extraction=ext_usage,
        reasoning=reas_usage,
        total_input_tokens=_sum_optional(
            ext_usage.input_tokens if ext_usage else None,
            reas_usage.input_tokens if reas_usage else None,
        ),
        total_output_tokens=_sum_optional(
            ext_usage.output_tokens if ext_usage else None,
            reas_usage.output_tokens if reas_usage else None,
        ),
        total_tokens=_sum_optional(
            ext_usage.total_tokens if ext_usage else None,
            reas_usage.total_tokens if reas_usage else None,
        ),
    )


def _extraction_review_reasons(extraction: ExtractionResponse) -> list[str]:
    reasons: list[str] = []
    if not extraction.extraction.question_text.strip():
        reasons.append("Extracted question text is empty.")
    if not extraction.validation.is_valid:
        reasons.append("Extraction failed deterministic validation.")
    for issue in extraction.validation.issues:
        if issue.severity in ("error", "warning"):
            reasons.append(issue.message)
    if extraction.uncertainty.has_uncertainty and extraction.uncertainty.summary:
        if extraction.uncertainty.summary not in reasons:
            reasons.append(extraction.uncertainty.summary)
    if not reasons:
        reasons.append("Extraction flagged as needs_review.")
    return reasons


def _build_verification_request(
    reasoning: ReasoningResponse,
    request_id: str,
) -> VerificationRequest | None:
    """Construct a VerificationRequest strictly from explicit model hints (no inference)."""
    hints = reasoning.reasoning.verification_metadata
    check_type = hints.suggested_check_type
    if check_type == "none":
        return None

    proposed = hints.proposed_value or reasoning.reasoning.proposed_final_answer
    if not proposed or not proposed.strip():
        return None

    if check_type == "substitution":
        if not hints.candidate_equation or not hints.variable:
            return None
        return VerificationRequest(
            check_type="substitution",
            equation=hints.candidate_equation,
            variable=hints.variable,
            proposed_answer=proposed.strip(),
            request_id=request_id,
        )

    if not hints.candidate_expression:
        return None
    return VerificationRequest(
        check_type=check_type,
        expression=hints.candidate_expression,
        proposed_answer=proposed.strip(),
        request_id=request_id,
    )


class SolveOrchestrationService:
    """Coordinates Phase 2 extraction, Phase 3 reasoning, and Phase 3 SymPy verification.

    Never imports or invokes provider SDKs directly and never duplicates
    retry/timeout logic handled inside existing services and adapters.
    """

    def __init__(
        self,
        *,
        extraction_service: ExtractionService,
        reasoning_service: ReasoningService,
        verifier: VerifierFn = verify_math_claim,
    ) -> None:
        self._extraction_service = extraction_service
        self._reasoning_service = reasoning_service
        self._verifier = verifier

    async def solve(
        self,
        *,
        image_bytes: bytes,
        request_id: str | None = None,
    ) -> SolveResponse:
        """Execute orchestrated solve pipeline and return final SolveResponse."""
        req_id = request_id or get_correlation_id() or uuid4().hex
        final_response: SolveResponse | None = None

        async for event in self.stream_solve(
            image_bytes=image_bytes,
            request_id=req_id,
            raise_on_error=True,
        ):
            if event.event in (SolveEventName.COMPLETED, SolveEventName.NEEDS_REVIEW):
                final_response = SolveResponse.model_validate(event.data)

        if final_response is None:
            raise RuntimeError("Solve stream terminated without a final response.")
        return final_response

    async def stream_solve(
        self,
        *,
        image_bytes: bytes,
        request_id: str | None = None,
        is_disconnected: DisconnectCheck | None = None,
        raise_on_error: bool = False,
    ) -> AsyncIterator[SolveStreamEvent]:
        """Yield monotonically sequenced SolveStreamEvent frames across pipeline stages."""
        req_id = request_id or get_correlation_id() or uuid4().hex
        trace_ctx = TraceContext(correlation_id=req_id, operation_name="solve")
        seq = 0
        current_stage = "started"

        def _next_event(name: SolveEventName, data: dict[str, Any]) -> SolveStreamEvent:
            nonlocal seq
            seq += 1
            return SolveStreamEvent(
                event=name,
                sequence=seq,
                request_id=req_id,
                data=data,
            )

        async def _client_gone() -> bool:
            if is_disconnected is None:
                return False
            return await is_disconnected()

        with trace_scope(trace_ctx):
            yield _next_event(SolveEventName.STARTED, {"stage": "started"})

            try:
                # Stage 1: Extraction (Gemini)
                if await _client_gone():
                    return
                current_stage = "extraction"
                yield _next_event(SolveEventName.EXTRACTION_STARTED, {"stage": "extraction"})
                extraction = await self._extraction_service.extract(
                    image_bytes=image_bytes,
                    request_id=req_id,
                )
                if await _client_gone():
                    return
                yield _next_event(
                    SolveEventName.EXTRACTION_COMPLETED,
                    extraction.model_dump(mode="json"),
                )

                # Early stop on invalid or uncertain extraction (token conservation default)
                should_stop_early = (
                    not extraction.extraction.question_text.strip()
                    or not extraction.validation.is_valid
                    or extraction.validation.needs_review
                    or extraction.status == "needs_review"
                )
                if should_stop_early:
                    reasons = _extraction_review_reasons(extraction)
                    response = SolveResponse(
                        request_id=req_id,
                        status="needs_review",
                        stopped_early=True,
                        extraction=extraction,
                        reasoning=None,
                        verification=None,
                        review_reasons=reasons,
                        usage=_build_usage_summary(extraction, None),
                    )
                    yield _next_event(
                        SolveEventName.NEEDS_REVIEW,
                        response.model_dump(mode="json"),
                    )
                    return

                # Stage 2: Reasoning (OpenAI)
                if await _client_gone():
                    return
                current_stage = "reasoning"
                yield _next_event(SolveEventName.REASONING_STARTED, {"stage": "reasoning"})
                reasoning = await self._reasoning_service.solve(
                    extraction=extraction.extraction,
                    request_id=req_id,
                )
                if await _client_gone():
                    return
                yield _next_event(
                    SolveEventName.REASONING_COMPLETED,
                    reasoning.model_dump(mode="json"),
                )

                # Stage 3: Deterministic Verification (SymPy)
                if await _client_gone():
                    return
                current_stage = "verification"
                yield _next_event(SolveEventName.VERIFICATION_STARTED, {"stage": "verification"})

                verify_req = _build_verification_request(reasoning, req_id)
                if verify_req is None:
                    verification = VerificationResult(
                        request_id=req_id,
                        status=VerificationStatus.UNVERIFIABLE,
                        method=VerificationMethod.NONE,
                        reason=(
                            "Insufficient supported verification metadata; "
                            "deterministic check skipped."
                        ),
                        proposed_answer=reasoning.reasoning.proposed_final_answer,
                    )
                else:
                    try:
                        verification = await asyncio.to_thread(self._verifier, verify_req)
                    except Exception as exc:
                        logger.warning(
                            "Unexpected SymPy verification error treated as UNVERIFIABLE",
                            extra={"request_id": req_id, "error_type": type(exc).__name__},
                        )
                        verification = VerificationResult(
                            request_id=req_id,
                            status=VerificationStatus.UNVERIFIABLE,
                            method=VerificationMethod.NONE,
                            reason=f"Verification failed unexpectedly ({type(exc).__name__}).",
                            proposed_answer=reasoning.reasoning.proposed_final_answer,
                        )

                if await _client_gone():
                    return
                yield _next_event(
                    SolveEventName.VERIFICATION_COMPLETED,
                    verification.model_dump(mode="json"),
                )

                review_reasons: list[str] = []
                if reasoning.solution_status != SolutionStatus.SOLVED:
                    review_reasons.append(
                        f"Reasoning status is '{reasoning.solution_status.value}'."
                    )
                if verification.status == VerificationStatus.INCORRECT:
                    review_reasons.append(
                        "Deterministic SymPy verification returned INCORRECT."
                    )

                final_status = "needs_review" if review_reasons else "completed"
                response = SolveResponse(
                    request_id=req_id,
                    status=final_status,
                    stopped_early=False,
                    extraction=extraction,
                    reasoning=reasoning,
                    verification=verification,
                    review_reasons=review_reasons,
                    usage=_build_usage_summary(extraction, reasoning),
                )
                terminal_event = (
                    SolveEventName.NEEDS_REVIEW
                    if final_status == "needs_review"
                    else SolveEventName.COMPLETED
                )
                yield _next_event(terminal_event, response.model_dump(mode="json"))

            except asyncio.CancelledError:
                if not await _client_gone():
                    yield _next_event(
                        SolveEventName.CANCELLED,
                        {"stage": current_stage, "reason": "Solve task was cancelled."},
                    )
                if raise_on_error:
                    raise
            except AppError as exc:
                logger.warning(
                    "Solve pipeline failed with application error",
                    extra={
                        "request_id": req_id,
                        "stage": current_stage,
                        "error_code": exc.error_code,
                        "status_code": exc.status_code,
                    },
                )
                if raise_on_error:
                    raise
                if not await _client_gone():
                    yield _next_event(
                        SolveEventName.ERROR,
                        {
                            "stage": current_stage,
                            "error_code": exc.error_code,
                            "message": exc.message,
                            "status_code": exc.status_code,
                        },
                    )
            except Exception:
                logger.exception(
                    "Unexpected solve pipeline error",
                    extra={"request_id": req_id, "stage": current_stage},
                )
                if raise_on_error:
                    raise
                if not await _client_gone():
                    yield _next_event(
                        SolveEventName.ERROR,
                        {
                            "stage": current_stage,
                            "error_code": "INTERNAL_ERROR",
                            "message": "An unexpected error occurred during solving.",
                            "status_code": 500,
                        },
                    )
