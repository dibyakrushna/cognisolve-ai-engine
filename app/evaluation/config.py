"""Evaluation configuration models (Phase 1 foundation)."""

from typing import Literal

from pydantic import BaseModel, Field


class EvaluationConfig(BaseModel):
    """Configuration controlling offline and runtime evaluation runs."""

    enabled: bool = False
    mode: Literal["offline", "runtime"] = "offline"
    default_threshold: float = Field(default=0.8, ge=0.0, le=1.0)
    regression_tolerance: float = Field(default=0.05, ge=0.0, le=1.0)
    enabled_metrics: list[str] = Field(default_factory=list)
    fail_on_regression: bool = True
    deepeval_enabled: bool = False
