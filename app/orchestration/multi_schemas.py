"""Pydantic v2 contracts for multi-question, instruction-aware solving."""

from typing import Literal

from pydantic import BaseModel, Field

from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractionValidationResult,
    MultiQuestionExtractionResult,
)
from app.governance.schemas import AuditDecision, GovernanceDecision
from app.observability.metrics import CostEstimate
from app.observability.telemetry import PipelineTelemetry
from app.reasoning.schemas import ReasoningResponse
from app.verification.schemas import VerificationResult

OverallSolveStatus = Literal["completed", "needs_review", "partial_success", "failed"]
QuestionSolveStatus = Literal["completed", "needs_review", "failed"]


class QuestionUsageSummary(BaseModel):
    """Per-question token usage and optional estimated cost (never fabricated)."""

    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    estimated_cost: CostEstimate | None = None


class QuestionSolveResult(BaseModel):
    """Independent reasoning, verification, governance, and telemetry for one question."""

    question_id: str
    question_number: str | None = None
    status: QuestionSolveStatus
    stopped_early: bool = False
    extraction: ExtractedQuestion
    validation: ExtractionValidationResult
    reasoning: ReasoningResponse | None = None
    verification: VerificationResult | None = None
    governance: AuditDecision | None = None
    usage: QuestionUsageSummary = Field(default_factory=QuestionUsageSummary)
    review_reasons: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None
    timeout_occurred: bool = False


class GovernanceSummary(BaseModel):
    """Request-level aggregate governance overview (does not replace per-question decisions)."""

    overall_decision: GovernanceDecision
    total_questions: int = Field(default=0, ge=0)
    pass_count: int = Field(default=0, ge=0)
    review_count: int = Field(default=0, ge=0)
    block_count: int = Field(default=0, ge=0)
    failed_count: int = Field(default=0, ge=0)


class MultiUsageSummary(BaseModel):
    """Aggregate request-level token usage (extraction + all solved questions, no double count)."""

    extraction_input_tokens: int | None = Field(default=None, ge=0)
    extraction_output_tokens: int | None = Field(default=None, ge=0)
    extraction_total_tokens: int | None = Field(default=None, ge=0)
    reasoning_input_tokens: int | None = Field(default=None, ge=0)
    reasoning_output_tokens: int | None = Field(default=None, ge=0)
    reasoning_total_tokens: int | None = Field(default=None, ge=0)
    total_input_tokens: int | None = Field(default=None, ge=0)
    total_output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class MultiSolveResponse(BaseModel):
    """Multi-question response with backward-compatible single-question projection fields."""

    request_id: str
    status: OverallSolveStatus
    stopped_early: bool = False
    explanation_level: str = "standard"
    extraction_instruction: str | None = None
    solving_instruction: str | None = None
    extraction: MultiQuestionExtractionResult
    questions: list[QuestionSolveResult] = Field(default_factory=list)
    not_found_question_numbers: list[str] = Field(default_factory=list)
    governance_summary: GovernanceSummary
    telemetry: PipelineTelemetry
    usage: MultiUsageSummary
    total_estimated_cost: float | None = Field(default=None, ge=0.0)
    review_reasons: list[str] = Field(default_factory=list)
    # Backward-compatible single-question top-level mirrors (populated when len(questions) == 1).
    reasoning: ReasoningResponse | None = None
    verification: VerificationResult | None = None
    governance: AuditDecision | None = None
