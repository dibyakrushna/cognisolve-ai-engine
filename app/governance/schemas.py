"""Governance decision, guardrail finding, and audit schemas."""

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class GovernanceDecision(str, Enum):
    """Canonical governance release decisions."""

    PASS = "PASS"
    REVIEW = "REVIEW"
    BLOCK = "BLOCK"


class GuardrailFinding(BaseModel):
    """Result emitted by a single guardrail check."""

    guardrail_name: str = Field(..., min_length=1)
    passed: bool
    recommended_decision: GovernanceDecision
    reason: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class PolicyCheckResult(BaseModel):
    """Outcome of evaluating policies without executing enforcement actions."""

    decision: GovernanceDecision
    reasons: list[str] = Field(default_factory=list)
    findings: list[GuardrailFinding] = Field(default_factory=list)
    evaluated_score: float | None = Field(default=None, ge=0.0, le=1.0)
    evaluation_id: str | None = None
    policy_version: str = "1.0.0"


class AuditDecision(BaseModel):
    """Immutable-style audit record capturing a governance decision."""

    audit_id: str = Field(..., min_length=1)
    policy_version: str = Field(..., min_length=1)
    decision: GovernanceDecision
    reasons: list[str] = Field(default_factory=list)
    findings: list[GuardrailFinding] = Field(default_factory=list)
    evaluation_id: str | None = None
    correlation_id: str | None = None
    decided_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)
