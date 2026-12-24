"""Application exception hierarchy and FastAPI exception handlers."""

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.logging import correlation_id_var, get_logger
from app.schemas.errors import ErrorDetail, ErrorResponse

logger = get_logger(__name__)


class AppError(Exception):
    """Base domain exception mapped to a canonical ErrorResponse."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "INTERNAL_ERROR",
        status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR,
        details: list[ErrorDetail] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.error_code = error_code
        self.status_code = status_code
        self.details = details or []


class ConfigurationError(AppError):
    """Raised when required service configuration is invalid or missing."""

    def __init__(self, message: str, details: list[ErrorDetail] | None = None) -> None:
        super().__init__(
            message,
            error_code="CONFIGURATION_ERROR",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            details=details,
        )


class ProviderNotConfiguredError(AppError):
    """Raised when an AI provider is invoked without required configuration."""

    def __init__(self, provider_name: str) -> None:
        super().__init__(
            f"Provider '{provider_name}' is not configured.",
            error_code="PROVIDER_NOT_CONFIGURED",
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        )


class GovernanceError(AppError):
    """Raised when a governance policy check encounters an unrecoverable error."""

    def __init__(self, message: str, details: list[ErrorDetail] | None = None) -> None:
        super().__init__(
            message,
            error_code="GOVERNANCE_ERROR",
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            details=details,
        )


class ValidationAppError(AppError):
    """Raised for domain-level input validation failures."""

    def __init__(self, message: str, details: list[ErrorDetail] | None = None) -> None:
        super().__init__(
            message,
            error_code="VALIDATION_ERROR",
            status_code=status.HTTP_400_BAD_REQUEST,
            details=details,
        )


class ImageValidationError(AppError):
    """Raised when an uploaded image fails signature, size, format, or decoding checks."""

    def __init__(
        self,
        message: str,
        *,
        error_code: str = "INVALID_IMAGE",
        status_code: int = status.HTTP_400_BAD_REQUEST,
        details: list[ErrorDetail] | None = None,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            status_code=status_code,
            details=details,
        )


class ProviderTimeoutError(AppError):
    """Raised when an external AI provider call exceeds its configured timeout."""

    def __init__(self, provider_name: str, timeout_seconds: float) -> None:
        super().__init__(
            f"Provider '{provider_name}' timed out after {timeout_seconds:.1f}s.",
            error_code="PROVIDER_TIMEOUT",
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
        )


class ProviderAuthError(AppError):
    """Raised when provider authentication/authorization fails (never retried)."""

    def __init__(self, provider_name: str, message: str | None = None) -> None:
        super().__init__(
            message or f"Authentication failed for provider '{provider_name}'.",
            error_code="PROVIDER_AUTH_ERROR",
            status_code=status.HTTP_502_BAD_GATEWAY,
        )


class ProviderResponseError(AppError):
    """Raised when a provider returns malformed, empty, or schema-invalid output."""

    def __init__(self, provider_name: str, message: str) -> None:
        super().__init__(
            message,
            error_code="PROVIDER_INVALID_RESPONSE",
            status_code=status.HTTP_502_BAD_GATEWAY,
        )


class ProviderExecutionError(AppError):
    """Raised when a provider call fails after bounded retries or on permanent error."""

    def __init__(
        self,
        provider_name: str,
        message: str,
        *,
        error_code: str = "PROVIDER_ERROR",
        status_code: int = status.HTTP_502_BAD_GATEWAY,
    ) -> None:
        super().__init__(
            message,
            error_code=error_code,
            status_code=status_code,
        )


def _current_correlation_id(request: Request) -> str | None:
    return getattr(request.state, "correlation_id", None) or correlation_id_var.get()


def register_exception_handlers(app: FastAPI) -> None:
    """Attach canonical JSON error handlers to the FastAPI application."""

    @app.exception_handler(AppError)
    async def handle_app_error(request: Request, exc: AppError) -> JSONResponse:
        corr_id = _current_correlation_id(request)
        logger.warning(
            "Application error handled",
            extra={"error_code": exc.error_code, "status_code": exc.status_code},
        )
        payload = ErrorResponse(
            error_code=exc.error_code,
            message=exc.message,
            correlation_id=corr_id,
            details=exc.details,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(RequestValidationError)
    async def handle_validation_error(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        corr_id = _current_correlation_id(request)
        details = [
            ErrorDetail(
                field=".".join(str(part) for part in err.get("loc", ())),
                reason=str(err.get("msg", "Invalid value")),
                code=err.get("type"),
            )
            for err in exc.errors()
        ]
        payload = ErrorResponse(
            error_code="REQUEST_VALIDATION_ERROR",
            message="Request validation failed.",
            correlation_id=corr_id,
            details=details,
        )
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content=payload.model_dump(),
        )

    @app.exception_handler(HTTPException)
    async def handle_http_exception(request: Request, exc: HTTPException) -> JSONResponse:
        corr_id = _current_correlation_id(request)
        payload = ErrorResponse(
            error_code=f"HTTP_{exc.status_code}",
            message=str(exc.detail),
            correlation_id=corr_id,
        )
        return JSONResponse(status_code=exc.status_code, content=payload.model_dump())

    @app.exception_handler(Exception)
    async def handle_unexpected_exception(request: Request, exc: Exception) -> JSONResponse:
        corr_id = _current_correlation_id(request)
        logger.exception("Unhandled exception")
        payload = ErrorResponse(
            error_code="INTERNAL_ERROR",
            message="An unexpected internal error occurred.",
            correlation_id=corr_id,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=payload.model_dump(),
        )
