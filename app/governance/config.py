"""Configurable governance policy and quality gate models."""

from pydantic import BaseModel, Field, model_validator

from app.governance.schemas import GovernanceDecision


class PolicyRuleConfig(BaseModel):
    """Declarative configuration for a single named governance rule."""

    rule_id: str = Field(..., min_length=1)
    enabled: bool = True
    on_failure: GovernanceDecision = GovernanceDecision.REVIEW
    description: str | None = None
    parameters: dict[str, float | int | str | bool] = Field(default_factory=dict)


class QualityGateConfig(BaseModel):
    """Explicit score thresholds required for quality gate decisions.

    Thresholds must be configured explicitly rather than relying on arbitrary
    hardcoded confidence heuristics inside execution logic.
    """

    enabled: bool = True
    min_pass_score: float = Field(..., ge=0.0, le=1.0)
    min_review_score: float = Field(..., ge=0.0, le=1.0)
    block_on_failed_guardrail: bool = True

    @model_validator(mode="after")
    def _validate_thresholds(self) -> "QualityGateConfig":
        if self.min_review_score > self.min_pass_score:
            raise ValueError("min_review_score cannot exceed min_pass_score.")
        return self


class PolicyConfig(BaseModel):
    """Top-level governance policy configuration."""

    policy_version: str = Field(default="1.0.0", min_length=1)
    enabled: bool = True
    default_decision_on_error: GovernanceDecision = GovernanceDecision.REVIEW
    quality_gate: QualityGateConfig
    rules: list[PolicyRuleConfig] = Field(default_factory=list)
