"""Shared pytest fixtures."""

from collections.abc import AsyncIterator

from httpx import ASGITransport, AsyncClient
import pytest

from app.core.config import Settings
from app.main import create_app


@pytest.fixture
def test_settings() -> Settings:
    """Isolated settings without requiring external credentials or .env files."""
    return Settings(
        environment="test",
        log_level="INFO",
        log_format="json",
        gemini_api_key=None,
        openai_api_key=None,
        langfuse_enabled=False,
        langfuse_public_key=None,
        langfuse_secret_key=None,
    )


@pytest.fixture
def test_app(test_settings: Settings):
    """FastAPI app instance configured for tests."""
    return create_app(test_settings)


@pytest.fixture
async def async_client(test_app) -> AsyncIterator[AsyncClient]:
    """Async HTTPX client mounted directly against the ASGI app."""
    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client
