"""Standard error response schemas."""

from typing import Any

from pydantic import BaseModel, Field


class ErrorDetail(BaseModel):
    """Structured detail item for validation or domain errors."""

    field: str | None = None
    reason: str
    code: str | None = None


class ErrorResponse(BaseModel):
    """Canonical error response envelope returned by all error handlers."""

    error_code: str = Field(..., description="Stable machine-readable error identifier.")
    message: str = Field(..., description="Human-readable summary of the error.")
    correlation_id: str | None = Field(
        default=None, description="Request correlation ID for log tracing."
    )
    details: list[ErrorDetail] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
