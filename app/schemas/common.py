"""Standard application schemas for health and readiness endpoints."""

from typing import Literal

from pydantic import BaseModel, Field


class DependencyStatus(BaseModel):
    """Status report for an individual optional or required dependency."""

    name: str
    status: Literal["ready", "not_configured", "disabled", "degraded"]
    detail: str | None = None


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: Literal["ok"] = "ok"
    service: str
    version: str
    environment: str


class ReadinessResponse(BaseModel):
    """Response payload for GET /ready."""

    status: Literal["ready", "not_ready"]
    service: str
    version: str
    checks: list[DependencyStatus] = Field(default_factory=list)
