"""Latency measurement, token usage schemas, and cost tracking interfaces."""

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter

from pydantic import BaseModel, Field, computed_field


class LatencyRecord(BaseModel):
    """Measured duration for a single named operation or pipeline stage."""

    operation: str = Field(..., min_length=1)
    duration_ms: float = Field(..., ge=0.0)
    trace_id: str | None = None
    correlation_id: str | None = None


class TokenUsage(BaseModel):
    """Provider-agnostic token usage metrics for a model call."""

    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)

    @computed_field
    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class CostEstimate(BaseModel):
    """Monetary cost breakdown computed from TokenUsage."""

    provider: str = Field(..., min_length=1)
    model: str = Field(..., min_length=1)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    input_cost: float = Field(default=0.0, ge=0.0)
    output_cost: float = Field(default=0.0, ge=0.0)

    @computed_field
    @property
    def total_cost(self) -> float:
        return round(self.input_cost + self.output_cost, 8)


class LatencyMeasurer(ABC):
    """Abstract interface for recording operation latencies."""

    @abstractmethod
    async def record_latency(self, record: LatencyRecord) -> None:
        """Persist or export a measured latency record."""


class CostTracker(ABC):
    """Abstract interface for estimating and recording AI usage cost."""

    @abstractmethod
    def estimate_cost(self, usage: TokenUsage) -> CostEstimate:
        """Estimate monetary cost for a given TokenUsage payload."""

    @abstractmethod
    async def record_usage(self, usage: TokenUsage, estimate: CostEstimate) -> None:
        """Emit usage and cost telemetry to an observability backend."""


@asynccontextmanager
async def measure_latency(
    operation: str,
    *,
    measurer: LatencyMeasurer | None = None,
    trace_id: str | None = None,
    correlation_id: str | None = None,
) -> AsyncIterator[list[LatencyRecord]]:
    """Async context manager that measures wall-clock latency in milliseconds."""
    start = perf_counter()
    bucket: list[LatencyRecord] = []
    try:
        yield bucket
    finally:
        elapsed_ms = (perf_counter() - start) * 1000.0
        record = LatencyRecord(
            operation=operation,
            duration_ms=elapsed_ms,
            trace_id=trace_id,
            correlation_id=correlation_id,
        )
        bucket.append(record)
        if measurer is not None:
            await measurer.record_latency(record)
