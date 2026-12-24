"""Orchestrated end-to-end REST (multi-question + dual instructions) and SSE solve endpoints."""

from collections.abc import AsyncIterator
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Form, Request, UploadFile
from fastapi.responses import StreamingResponse

from app.api.dependencies import (
    SettingsDep,
    provide_multi_solve_service,
    provide_solve_service,
)
from app.api.routes.extraction import _read_upload_bounded
from app.observability.context import get_correlation_id
from app.orchestration.multi_schemas import MultiSolveResponse
from app.orchestration.multi_service import MultiQuestionSolveService
from app.orchestration.service import SolveOrchestrationService
from app.schemas.errors import ErrorResponse

router = APIRouter(prefix="/api/v1", tags=["solve"])

SolveServiceDep = Annotated[SolveOrchestrationService, Depends(provide_solve_service)]
MultiSolveServiceDep = Annotated[MultiQuestionSolveService, Depends(provide_multi_solve_service)]


def _request_id_from(request: Request) -> str:
    return getattr(request.state, "correlation_id", None) or get_correlation_id() or uuid4().hex


@router.post(
    "/solve",
    response_model=MultiSolveResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid image, question_numbers, or explanation_level."},
        413: {"model": ErrorResponse, "description": "Image exceeds upload size limit."},
        415: {"model": ErrorResponse, "description": "Unsupported image format."},
        502: {"model": ErrorResponse, "description": "Provider or malformed response error."},
        503: {"model": ErrorResponse, "description": "Gemini or OpenAI provider not configured."},
        504: {"model": ErrorResponse, "description": "Provider request timed out."},
    },
    summary="Extract, reason, verify, and govern one or more questions from an image",
    description=(
        "Supports multi-question extraction with two independent instruction channels: "
        "`extraction_instruction` (Gemini only) and `solving_instruction` + "
        "`explanation_level` (OpenAI only). Solves all detected questions by default or "
        "only those selected via `question_numbers` (e.g., `10,12,13` or `10-12`). "
        "Also exposes backward-compatible top-level single-question fields when one question is returned."
    ),
)
async def solve_question(
    request: Request,
    settings: SettingsDep,
    service: MultiSolveServiceDep,
    file: UploadFile = File(..., description="Screenshot image (PNG, JPEG, or WebP)."),
    extraction_instruction: str | None = Form(
        default=None,
        description="Optional guidance for Gemini image extraction ONLY (never sent to OpenAI).",
    ),
    solving_instruction: str | None = Form(
        default=None,
        description="Optional guidance for OpenAI reasoning & explanation ONLY (never sent to Gemini).",
    ),
    question_numbers: str | None = Form(
        default=None,
        description="Optional comma-separated or range filter (e.g., '10,12,13' or '10-12').",
    ),
    explanation_level: str = Form(
        default="standard",
        description="Explanation depth: concise, standard, detailed, or beginner.",
    ),
) -> MultiSolveResponse:
    """Multi-question, instruction-aware orchestrated solve endpoint."""
    image_bytes = await _read_upload_bounded(file, settings.extraction_max_upload_bytes)
    request_id = _request_id_from(request)
    return await service.solve(
        image_bytes=image_bytes,
        request_id=request_id,
        extraction_instruction=extraction_instruction,
        solving_instruction=solving_instruction,
        question_numbers=question_numbers,
        explanation_level=explanation_level,
    )


@router.post(
    "/solve/stream",
    responses={
        200: {
            "content": {"text/event-stream": {}},
            "description": "Server-Sent Events stream of sequenced SolveStreamEvent frames.",
        },
        413: {"model": ErrorResponse, "description": "Image exceeds upload size limit."},
    },
    summary="Extract, reason, and verify with SSE streaming",
    description=(
        "Streams monotonically sequenced SolveStreamEvent frames across extraction, "
        "reasoning, and verification, terminating with exactly one terminal event "
        "(completed, needs_review, error, or cancelled) while connected."
    ),
)
async def solve_question_stream(
    request: Request,
    settings: SettingsDep,
    service: SolveServiceDep,
    file: UploadFile = File(..., description="Screenshot image (PNG, JPEG, or WebP)."),
) -> StreamingResponse:
    """SSE streaming orchestrated solve endpoint (Phase 4 contract preserved)."""
    image_bytes = await _read_upload_bounded(file, settings.extraction_max_upload_bytes)
    request_id = _request_id_from(request)

    async def event_generator() -> AsyncIterator[str]:
        async for event in service.stream_solve(
            image_bytes=image_bytes,
            request_id=request_id,
            is_disconnected=request.is_disconnected,
            raise_on_error=False,
        ):
            yield event.to_sse()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
