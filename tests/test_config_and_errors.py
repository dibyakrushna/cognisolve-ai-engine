"""Tests for Settings validation and canonical error responses."""

from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError
import pytest

from app.core.config import Settings
from app.core.exceptions import ProviderNotConfiguredError
from app.main import create_app


def test_settings_rejects_invalid_governance_thresholds() -> None:
    with pytest.raises(ValidationError):
        Settings(
            governance_min_pass_score=0.5,
            governance_min_review_score=0.8,
        )


def test_settings_secret_detection() -> None:
    s = Settings(gemini_api_key="AIzaTestKeyValue00000000000000", openai_api_key=None)
    assert s.has_gemini_key is True
    assert s.has_openai_key is False
    assert s.has_langfuse_credentials is False


async def test_app_error_handler_returns_canonical_error_response() -> None:
    app = create_app(Settings(environment="test"))

    @app.get("/_test-error")
    async def trigger_error() -> None:
        raise ProviderNotConfiguredError("gemini")

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/_test-error", headers={"X-Correlation-ID": "err-1"})

    assert response.status_code == 503
    body = response.json()
    assert body["error_code"] == "PROVIDER_NOT_CONFIGURED"
    assert body["correlation_id"] == "err-1"
    assert "gemini" in body["message"]
