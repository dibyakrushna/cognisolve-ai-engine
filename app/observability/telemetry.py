"""Per-request stateless pipeline telemetry model (no raw secrets or image contents)."""

from pydantic import BaseModel, Field

from app.observability.metrics import CostEstimate


class StageTelemetry(BaseModel):
    """Sanitized observability metadata captured for a single pipeline stage."""

    stage: str
    provider: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    latency_ms: float | None = Field(default=None, ge=0.0)
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    retry_count: int = Field(default=0, ge=0)
    estimated_cost: CostEstimate | None = None
    error_code: str | None = None
    timeout_occurred: bool = False


class PipelineTelemetry(BaseModel):
    """Aggregated stateless telemetry snapshot for one orchestrated solve request."""

    request_id: str
    correlation_id: str | None = None
    trace_id: str | None = None
    total_latency_ms: float | None = Field(default=None, ge=0.0)
    stages: list[StageTelemetry] = Field(default_factory=list)
    governance_decision: str | None = None
    policy_version: str | None = None
    error_code: str | None = None
    timeout_occurred: bool = False
