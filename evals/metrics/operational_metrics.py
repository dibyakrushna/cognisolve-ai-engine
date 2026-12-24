"""Operational telemetry metrics (tokens, latency, retries, success rate).

Missing provider usage metadata is always reported as None/unavailable — never fabricated.
"""

from pydantic import BaseModel, Field


class SampleOperationalMetrics(BaseModel):
    """Per-sample operational metrics captured from provider usage metadata."""

    test_id: str
    success: bool
    model: str | None = None
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    latency_ms: float | None = Field(default=None, ge=0.0)
    retry_count: int = Field(default=0, ge=0)
    usage_available: bool = False
    error_message: str | None = None


class AggregateOperationalMetrics(BaseModel):
    """Aggregated operational statistics across evaluated samples."""

    sample_count: int = Field(..., ge=0)
    success_count: int = Field(..., ge=0)
    failure_count: int = Field(..., ge=0)
    success_rate: float = Field(..., ge=0.0, le=1.0)
    usage_reporting_count: int = Field(default=0, ge=0)
    total_input_tokens: int | None = Field(default=None, ge=0)
    total_output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    avg_latency_ms: float | None = Field(default=None, ge=0.0)
    max_latency_ms: float | None = Field(default=None, ge=0.0)
    total_retries: int = Field(default=0, ge=0)


def aggregate_operational_metrics(
    samples: list[SampleOperationalMetrics],
) -> AggregateOperationalMetrics:
    """Aggregate per-sample operational metrics without fabricating missing usage."""
    count = len(samples)
    if count == 0:
        return AggregateOperationalMetrics(
            sample_count=0,
            success_count=0,
            failure_count=0,
            success_rate=0.0,
        )

    successes = sum(1 for s in samples if s.success)
    failures = count - successes

    in_vals = [s.input_tokens for s in samples if s.input_tokens is not None]
    out_vals = [s.output_tokens for s in samples if s.output_tokens is not None]
    tot_vals = [s.total_tokens for s in samples if s.total_tokens is not None]
    lat_vals = [s.latency_ms for s in samples if s.latency_ms is not None]
    usage_count = sum(1 for s in samples if s.usage_available)

    return AggregateOperationalMetrics(
        sample_count=count,
        success_count=successes,
        failure_count=failures,
        success_rate=round(successes / count, 6),
        usage_reporting_count=usage_count,
        total_input_tokens=sum(in_vals) if in_vals else None,
        total_output_tokens=sum(out_vals) if out_vals else None,
        total_tokens=sum(tot_vals) if tot_vals else None,
        avg_latency_ms=round(sum(lat_vals) / len(lat_vals), 2) if lat_vals else None,
        max_latency_ms=round(max(lat_vals), 2) if lat_vals else None,
        total_retries=sum(s.retry_count for s in samples),
    )
