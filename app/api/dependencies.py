"""FastAPI dependency injection providers."""

from typing import Annotated

from fastapi import Depends, Request

from app.core.config import Settings, get_settings
from app.evaluation.config import EvaluationConfig
from app.extraction.image_processor import ImageProcessingConfig
from app.extraction.service import ExtractionService
from app.governance.audit import AuditExporter, StructuredLogAuditExporter
from app.governance.config import PolicyConfig, QualityGateConfig
from app.governance.engine import RuntimePolicyEngine
from app.governance.interfaces import ConfiguredQualityGate, PolicyEngine, QualityGate
from app.observability.langfuse_adapter import LangfuseAdapter
from app.observability.langfuse_hook import LangfuseTracingHook, NoOpLangfuseHook
from app.orchestration.service import SolveOrchestrationService
from app.providers.gemini import GeminiProvider
from app.providers.openai import OpenAIProvider
from app.reasoning.service import ReasoningService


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


def provide_policy_engine(
    policy_config: Annotated[PolicyConfig, Depends(provide_policy_config)],
) -> PolicyEngine:
    """Provide default runtime PolicyEngine (enabled by default in Phase 5)."""
    return RuntimePolicyEngine(policy_config)


def provide_audit_exporter() -> AuditExporter:
    """Provide stateless redacted structured-log audit exporter."""
    return StructuredLogAuditExporter()


def provide_langfuse_hook(settings: SettingsDep) -> LangfuseTracingHook:
    """Provide optional Langfuse adapter when enabled, else NoOpLangfuseHook."""
    if settings.langfuse_enabled and settings.has_langfuse_credentials:
        assert settings.langfuse_public_key is not None
        assert settings.langfuse_secret_key is not None
        return LangfuseAdapter(
            enabled=True,
            public_key=settings.langfuse_public_key.get_secret_value(),
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            host=settings.langfuse_host,
        )
    return NoOpLangfuseHook()


def provide_gemini_provider(request: Request) -> GeminiProvider | None:
    """Return the lifespan-managed GeminiProvider instance from app state."""
    return getattr(request.app.state, "gemini_provider", None)


def provide_image_processing_config(settings: SettingsDep) -> ImageProcessingConfig:
    """Build ImageProcessingConfig from application Settings."""
    return ImageProcessingConfig(
        max_upload_bytes=settings.extraction_max_upload_bytes,
        max_width=settings.extraction_max_image_width,
        max_height=settings.extraction_max_image_height,
        min_dimension=settings.extraction_min_image_dimension,
        resize_max_dimension=settings.extraction_resize_max_dimension,
        enable_auto_resize=settings.extraction_enable_auto_resize,
    )


def provide_extraction_service(
    settings: SettingsDep,
    gemini_provider: Annotated[GeminiProvider | None, Depends(provide_gemini_provider)],
    image_config: Annotated[ImageProcessingConfig, Depends(provide_image_processing_config)],
) -> ExtractionService:
    """Provide the shared ExtractionService for REST and SSE extraction routes."""
    return ExtractionService(
        provider=gemini_provider,
        model_name=settings.gemini_model,
        image_config=image_config,
        prompt_version=settings.extraction_prompt_version,
        enable_conditional_reextraction=settings.extraction_enable_conditional_reextraction,
    )


def provide_openai_provider(request: Request) -> OpenAIProvider | None:
    """Return the lifespan-managed OpenAIProvider instance from app state."""
    return getattr(request.app.state, "openai_provider", None)


def provide_reasoning_service(
    settings: SettingsDep,
    openai_provider: Annotated[OpenAIProvider | None, Depends(provide_openai_provider)],
) -> ReasoningService:
    """Provide the ReasoningService backed by the lifespan-managed OpenAI provider."""
    return ReasoningService(
        provider=openai_provider,
        model_name=settings.openai_model,
        prompt_version=settings.reasoning_prompt_version,
    )


def provide_solve_service(
    extraction_service: Annotated[ExtractionService, Depends(provide_extraction_service)],
    reasoning_service: Annotated[ReasoningService, Depends(provide_reasoning_service)],
    policy_engine: Annotated[PolicyEngine, Depends(provide_policy_engine)],
    audit_exporter: Annotated[AuditExporter, Depends(provide_audit_exporter)],
    langfuse_hook: Annotated[LangfuseTracingHook, Depends(provide_langfuse_hook)],
) -> SolveOrchestrationService:
    """Provide stateless SolveOrchestrationService with default runtime governance enabled."""
    return SolveOrchestrationService(
        extraction_service=extraction_service,
        reasoning_service=reasoning_service,
        policy_engine=policy_engine,
        audit_exporter=audit_exporter,
        langfuse_hook=langfuse_hook,
    )
