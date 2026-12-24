"""Independent Phase 3 REST endpoints for OpenAI reasoning and SymPy verification."""

import asyncio
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, Request

from app.api.dependencies import provide_reasoning_service
from app.observability.context import get_correlation_id
from app.reasoning.schemas import ReasoningRequest, ReasoningResponse
from app.reasoning.service import ReasoningService
from app.schemas.errors import ErrorResponse
from app.verification.schemas import VerificationRequest, VerificationResult
from app.verification.sympy_verifier import verify_math_claim

router = APIRouter(prefix="/api/v1", tags=["reasoning", "verification"])

ReasoningServiceDep = Annotated[ReasoningService, Depends(provide_reasoning_service)]


def _request_id_from(request: Request, explicit_id: str | None) -> str:
    return (
        explicit_id
        or getattr(request.state, "correlation_id", None)
        or get_correlation_id()
        or uuid4().hex
    )


@router.post(
    "/reasoning",
    response_model=ReasoningResponse,
    responses={
        502: {"model": ErrorResponse, "description": "Provider or malformed response error."},
        503: {"model": ErrorResponse, "description": "OpenAI provider not configured."},
        504: {"model": ErrorResponse, "description": "Provider request timed out."},
    },
    summary="Generate structured reasoning for an extracted question",
    description=(
        "Uses a single structured OpenAI call to interpret and propose a solution for a "
        "validated Phase 2 ExtractedQuestion. Does NOT claim deterministic verification."
    ),
)
async def reason_question(
    request: Request,
    payload: ReasoningRequest,
    service: ReasoningServiceDep,
) -> ReasoningResponse:
    """Independent reasoning endpoint (no orchestration or SSE)."""
    req_id = _request_id_from(request, payload.request_id)
    return await service.solve(extraction=payload.extraction, request_id=req_id)


@router.post(
    "/verify",
    response_model=VerificationResult,
    summary="Deterministically verify a supported mathematical claim with SymPy",
    description=(
        "Independent of OpenAI and Gemini. Uses an AST-allowlisted, resource-bounded "
        "SymPy verifier to return VERIFIED, INCORRECT, or UNVERIFIABLE."
    ),
)
async def verify_claim(
    request: Request,
    payload: VerificationRequest,
) -> VerificationResult:
    """Independent deterministic SymPy verification endpoint."""
    req_id = _request_id_from(request, payload.request_id)
    bound_payload = payload.model_copy(update={"request_id": req_id})
    return await asyncio.to_thread(verify_math_claim, bound_payload)
