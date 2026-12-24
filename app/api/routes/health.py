"""Health and readiness API endpoints."""

from fastapi import APIRouter

from app.api.dependencies import SettingsDep
from app.schemas.common import DependencyStatus, HealthResponse, ReadinessResponse

router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Liveness probe",
    description="Returns basic service liveness status without checking external providers.",
)
async def health_check(settings: SettingsDep) -> HealthResponse:
    """Return service liveness payload."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        version=settings.app_version,
        environment=settings.environment,
    )


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Readiness probe",
    description=(
        "Reports whether the service foundation is ready to accept traffic. "
        "External AI provider and Langfuse credentials are optional in Phase 1."
    ),
)
async def readiness_check(settings: SettingsDep) -> ReadinessResponse:
    """Return service readiness payload with optional integration statuses."""
    checks = [
        DependencyStatus(
            name="configuration",
            status="ready",
            detail="Settings loaded and validated.",
        ),
        DependencyStatus(
            name="gemini_provider",
            status="ready" if settings.has_gemini_key else "not_configured",
            detail=(
                f"Key configured for model '{settings.gemini_model}'."
                if settings.has_gemini_key
                else "Optional in Phase 1; GEMINI_API_KEY not set."
            ),
        ),
        DependencyStatus(
            name="openai_provider",
            status="ready" if settings.has_openai_key else "not_configured",
            detail=(
                f"Key configured for model '{settings.openai_model}'."
                if settings.has_openai_key
                else "Optional in Phase 1; OPENAI_API_KEY not set."
            ),
        ),
        DependencyStatus(
            name="langfuse",
            status=(
                "ready"
                if settings.langfuse_enabled and settings.has_langfuse_credentials
                else "disabled"
            ),
            detail=(
                "Langfuse enabled with credentials."
                if settings.langfuse_enabled and settings.has_langfuse_credentials
                else "Optional in Phase 1; not required for startup."
            ),
        ),
    ]
    return ReadinessResponse(
        status="ready",
        service=settings.app_name,
        version=settings.app_version,
        checks=checks,
    )
