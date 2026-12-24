"""REST and SSE streaming endpoints for multimodal question extraction (Phase 2)."""

from collections.abc import AsyncIterator
from typing import Annotated
from uuid import uuid4

from fastapi import APIRouter, Depends, File, Request, UploadFile, status
from fastapi.responses import StreamingResponse

from app.api.dependencies import SettingsDep, provide_extraction_service
from app.core.exceptions import ImageValidationError
from app.extraction.schemas import ExtractionResponse
from app.extraction.service import ExtractionService
from app.observability.context import get_correlation_id
from app.schemas.errors import ErrorResponse

router = APIRouter(prefix="/api/v1", tags=["extraction"])

ExtractionServiceDep = Annotated[ExtractionService, Depends(provide_extraction_service)]


async def _read_upload_bounded(upload: UploadFile, max_bytes: int) -> bytes:
    """Read uploaded file with a hard upper bound to prevent unbounded buffering."""
    chunks: list[bytes] = []
    total = 0
    chunk_size = 64 * 1024
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ImageValidationError(
                f"Image exceeds maximum allowed size of {max_bytes} bytes.",
                error_code="IMAGE_TOO_LARGE",
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _request_id_from(request: Request) -> str:
    return getattr(request.state, "correlation_id", None) or get_correlation_id() or uuid4().hex


@router.post(
    "/extraction",
    response_model=ExtractionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid or unreadable image."},
        413: {"model": ErrorResponse, "description": "Image exceeds upload size limit."},
        415: {"model": ErrorResponse, "description": "Unsupported image format."},
        502: {"model": ErrorResponse, "description": "Provider or model response error."},
        503: {"model": ErrorResponse, "description": "Gemini provider not configured."},
        504: {"model": ErrorResponse, "description": "Provider request timed out."},
    },
    summary="Extract question from screenshot",
    description=(
        "Validates an uploaded PNG/JPEG/WebP screenshot, extracts structured question data "
        "via Google Gemini, validates completeness and uncertainty, and returns the final "
        "ExtractionResponse without SSE streaming."
    ),
)
async def extract_question(
    request: Request,
    settings: SettingsDep,
    service: ExtractionServiceDep,
    file: UploadFile = File(..., description="Screenshot image (PNG, JPEG, or WebP)."),
) -> ExtractionResponse:
    """Non-streaming multimodal question extraction endpoint."""
    image_bytes = await _read_upload_bounded(file, settings.extraction_max_upload_bytes)
    request_id = _request_id_from(request)
    return await service.extract(image_bytes=image_bytes, request_id=request_id)


@router.post(
    "/extraction/stream",
    responses={
        200: {
            "content": {"text/event-stream": {}},
            "description": "Server-Sent Events stream of ExtractionStreamEvent payloads.",
        },
        413: {"model": ErrorResponse, "description": "Image exceeds upload size limit."},
    },
    summary="Extract question with SSE streaming",
    description=(
        "Streams deterministic pipeline lifecycle events (started, processing, "
        "extraction_started, extraction_completed, validation_completed) followed by "
        "exactly one terminal event (completed, needs_review, error, or cancelled)."
    ),
)
async def extract_question_stream(
    request: Request,
    settings: SettingsDep,
    service: ExtractionServiceDep,
    file: UploadFile = File(..., description="Screenshot image (PNG, JPEG, or WebP)."),
) -> StreamingResponse:
    """SSE streaming multimodal question extraction endpoint."""
    image_bytes = await _read_upload_bounded(file, settings.extraction_max_upload_bytes)
    request_id = _request_id_from(request)

    async def event_generator() -> AsyncIterator[str]:
        async for event in service.stream_extract(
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
