"""FastAPI dependency injection providers."""

from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings, get_settings
from app.evaluation.config import EvaluationConfig
from app.governance.config import PolicyConfig, QualityGateConfig
from app.governance.interfaces import ConfiguredQualityGate, QualityGate
from app.observability.langfuse_hook import LangfuseTracingHook, NoOpLangfuseHook
from app.providers.gemini import GeminiProvider
from app.providers.openai import OpenAIProvider


def provide_settings(request: Request) -> Settings:
    """Return application Settings attached to app state for dependency injection."""
    return getattr(request.app.state, "settings", None) or get_settings()


SettingsDep = Annotated[Settings, Depends(provide_settings)]


def provide_evaluation_config(settings: SettingsDep) -> EvaluationConfig:
    """Build EvaluationConfig from application Settings."""
    return EvaluationConfig(
        enabled=settings.evaluation_enabled,
        mode=settings.evaluation_mode,
        default_threshold=settings.evaluation_default_threshold,
    )


def provide_policy_config(settings: SettingsDep) -> PolicyConfig:
    """Build PolicyConfig from application Settings."""
    return PolicyConfig(
        enabled=settings.governance_enabled,
        default_decision_on_error=settings.governance_default_decision_on_error,
        quality_gate=QualityGateConfig(
            enabled=settings.governance_enabled,
            min_pass_score=settings.governance_min_pass_score,
            min_review_score=settings.governance_min_review_score,
        ),
    )


def provide_quality_gate(
    policy_config: Annotated[PolicyConfig, Depends(provide_policy_config)],
) -> QualityGate:
    """Provide the configured stateless QualityGate."""
    return ConfiguredQualityGate(policy_config)


def provide_langfuse_hook() -> LangfuseTracingHook:
    """Provide the default no-op Langfuse hook (Phase 1)."""
    return NoOpLangfuseHook()


def provide_gemini_provider() -> GeminiProvider | None:
    """DI slot for future concrete GeminiProvider adapter (Phase 2+)."""
    return None


def provide_openai_provider() -> OpenAIProvider | None:
    """DI slot for future concrete OpenAIProvider adapter (Phase 2+)."""
    return None
