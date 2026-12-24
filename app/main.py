"""FastAPI application entrypoint with lifespan, logging, and correlation ID middleware."""

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import FastAPI, Request, Response

from app.api.routes import extraction_router, health_router, reasoning_router, solve_router
from app.core.config import Settings, get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging, get_logger
from app.observability.context import TraceContext, trace_scope
from app.observability.cost import ConfiguredCostTracker, parse_pricing_config
from app.observability.langfuse_adapter import LangfuseAdapter
from app.observability.langfuse_hook import NoOpLangfuseHook
from app.providers.gemini import GoogleGenAIGeminiProvider
from app.providers.openai import OpenAIReasoningProvider
from app.verification.worker import IsolatedVerificationWorker

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Manage application startup and shutdown lifecycle cleanly."""
    settings: Settings = app.state.settings
    if settings.has_gemini_key and app.state.gemini_provider is None:
        assert settings.gemini_api_key is not None
        app.state.gemini_provider = GoogleGenAIGeminiProvider(
            api_key=settings.gemini_api_key.get_secret_value(),
            model=settings.gemini_model,
            timeout_seconds=settings.gemini_timeout_seconds,
            max_retries=settings.gemini_max_retries,
            retry_base_delay_seconds=settings.gemini_retry_base_delay_seconds,
            temperature=settings.gemini_temperature,
        )
    if settings.has_openai_key and app.state.openai_provider is None:
        assert settings.openai_api_key is not None
        app.state.openai_provider = OpenAIReasoningProvider(
            api_key=settings.openai_api_key.get_secret_value(),
            model=settings.openai_model,
            timeout_seconds=settings.openai_timeout_seconds,
            max_retries=settings.openai_max_retries,
            retry_base_delay_seconds=settings.openai_retry_base_delay_seconds,
            temperature=settings.openai_temperature,
        )
    if (
        settings.langfuse_enabled
        and settings.has_langfuse_credentials
        and isinstance(getattr(app.state, "langfuse_hook", None), NoOpLangfuseHook)
    ):
        assert settings.langfuse_public_key is not None
        assert settings.langfuse_secret_key is not None
        adapter = LangfuseAdapter(
            enabled=True,
            public_key=settings.langfuse_public_key.get_secret_value(),
            secret_key=settings.langfuse_secret_key.get_secret_value(),
            host=settings.langfuse_host,
        )
        await adapter.initialize()
        app.state.langfuse_hook = adapter
    if getattr(app.state, "verification_worker", None) is None:
        app.state.verification_worker = IsolatedVerificationWorker(
            timeout_seconds=settings.verification_worker_timeout_seconds,
            max_concurrency=settings.verification_worker_max_concurrency,
        )
    logger.info(
        "Starting service",
        extra={
            "service": settings.app_name,
            "version": settings.app_version,
            "environment": settings.environment,
        },
    )
    try:
        yield
    finally:
        gemini_provider = getattr(app.state, "gemini_provider", None)
        if gemini_provider is not None:
            await gemini_provider.close()
            app.state.gemini_provider = None
        openai_provider = getattr(app.state, "openai_provider", None)
        if openai_provider is not None:
            await openai_provider.close()
            app.state.openai_provider = None
        langfuse_hook = getattr(app.state, "langfuse_hook", None)
        if langfuse_hook is not None:
            try:
                await langfuse_hook.aclose()
            except Exception as exc:
                logger.warning(
                    "Error while closing Langfuse hook",
                    extra={"error_type": type(exc).__name__},
                )
            app.state.langfuse_hook = NoOpLangfuseHook()
        verification_worker = getattr(app.state, "verification_worker", None)
        if verification_worker is not None:
            try:
                await verification_worker.aclose()
            except Exception as exc:
                logger.warning(
                    "Error while closing verification worker",
                    extra={"error_type": type(exc).__name__},
                )
            app.state.verification_worker = None
        logger.info("Shutting down service", extra={"service": settings.app_name})


def create_app(settings: Settings | None = None) -> FastAPI:
    """Application factory creating a configured stateless FastAPI instance."""
    resolved_settings = settings or get_settings()
    configure_logging(
        log_level=resolved_settings.log_level,
        log_format=resolved_settings.log_format,
    )

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Cognisolve AI Question Solver Engine microservice "
            "(Phases 1–5 complete: foundation, Gemini extraction, OpenAI reasoning & "
            "SymPy verification, orchestration with sequenced SSE streaming, and "
            "runtime governance/observability/evaluation rollout)."
        ),
        lifespan=lifespan,
    )
    app.state.settings = resolved_settings
    app.state.gemini_provider = None
    app.state.openai_provider = None
    app.state.langfuse_hook = NoOpLangfuseHook()
    app.state.cost_tracker = ConfiguredCostTracker(
        parse_pricing_config(resolved_settings.model_pricing_json)
    )
    app.state.verification_worker = None

    header_name = resolved_settings.correlation_id_header

    @app.middleware("http")
    async def correlation_id_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        incoming_id = request.headers.get(header_name)
        correlation_id = incoming_id.strip() if incoming_id and incoming_id.strip() else uuid4().hex
        trace_ctx = TraceContext(
            correlation_id=correlation_id,
            operation_name=f"{request.method} {request.url.path}",
        )
        request.state.correlation_id = correlation_id
        request.state.trace_context = trace_ctx

        with trace_scope(trace_ctx):
            response = await call_next(request)
            response.headers[header_name] = correlation_id
            return response

    register_exception_handlers(app)
    app.include_router(health_router)
    app.include_router(extraction_router)
    app.include_router(reasoning_router)
    app.include_router(solve_router)

    return app


app = create_app()
