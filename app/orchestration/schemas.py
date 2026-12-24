"""Pydantic v2 contracts for Phase 4 end-to-end solve orchestration."""

from typing import Literal

from pydantic import BaseModel, Field

from app.extraction.schemas import ExtractionResponse, ExtractionUsageMetadata
from app.governance.schemas import AuditDecision
from app.observability.telemetry import PipelineTelemetry
from app.reasoning.schemas import ReasoningResponse, ReasoningUsageMetadata
from app.verification.schemas import VerificationResult


class SolveUsageSummary(BaseModel):
    """Per-stage and known-total usage metadata (never fabricates missing counts)."""

    extraction: ExtractionUsageMetadata | None = None
    reasoning: ReasoningUsageMetadata | None = None
    total_input_tokens: int | None = Field(default=None, ge=0)
    total_output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class SolveResponse(BaseModel):
    """Unified response for POST /api/v1/solve and SSE terminal event payload."""

    request_id: str
    status: Literal["completed", "needs_review"]
    stopped_early: bool = False
    extraction: ExtractionResponse
    reasoning: ReasoningResponse | None = None
    verification: VerificationResult | None = None
    governance: AuditDecision | None = None
    telemetry: PipelineTelemetry | None = None
    review_reasons: list[str] = Field(default_factory=list)
    usage: SolveUsageSummary
