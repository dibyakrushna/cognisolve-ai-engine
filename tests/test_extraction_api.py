"""API tests for POST /api/v1/extraction."""

from io import BytesIO
import json

from httpx import ASGITransport, AsyncClient
from PIL import Image

from app.api.dependencies import provide_gemini_provider
from app.core.config import Settings
from app.core.exceptions import ProviderTimeoutError
from app.main import create_app
from app.providers.base import ProviderHealth, ProviderResponse
from app.providers.gemini import GeminiProvider


def _png_bytes(size: tuple[int, int] = (128, 128)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color="white").save(buf, format="PNG")
    return buf.getvalue()


class StubGeminiProvider(GeminiProvider):
    def __init__(self, response: ProviderResponse | None = None, exc: Exception | None = None):
        self._response = response
        self._exc = exc

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="gemini", configured=True, model="gemini-2.5-pro")

    async def extract_question(self, *, image_bytes, mime_type, prompt=None, metadata=None):
        if self._exc is not None:
            raise self._exc
        assert self._response is not None
        return self._response

    async def close(self) -> None:
        return None


async def test_extraction_api_success() -> None:
    payload = {
        "question_text": "Evaluate x^2 - 4 when x = -3.",
        "question_type": "numerical",
        "subject": "Mathematics",
        "mathematical_expressions": ["x^2 - 4"],
    }
    stub = StubGeminiProvider(
        ProviderResponse(
            provider_name="gemini",
            model="gemini-2.5-pro",
            content=json.dumps(payload),
            input_tokens=200,
            output_tokens=60,
            total_tokens=260,
            retry_count=0,
            latency_ms=123.4,
        )
    )
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: stub

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/extraction",
            files={"file": ("question.png", _png_bytes(), "image/png")},
            headers={"X-Correlation-ID": "req-ext-1"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"] == "req-ext-1"
    assert body["status"] == "completed"
    assert body["extraction"]["mathematical_expressions"] == ["x^2 - 4"]
    assert body["validation"]["status"] == "valid"
    assert body["usage"]["input_tokens"] == 200
    assert body["usage"]["output_tokens"] == 60
    assert body["usage"]["total_tokens"] == 260
    assert body["reextraction_attempted"] is False


async def test_extraction_api_rejects_unsupported_file() -> None:
    app = create_app(Settings(environment="test"))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/extraction",
            files={"file": ("bad.txt", b"hello world", "text/plain")},
        )
    assert resp.status_code == 415
    assert resp.json()["error_code"] == "UNSUPPORTED_IMAGE_FORMAT"


async def test_extraction_api_rejects_oversized_file() -> None:
    raw = _png_bytes((200, 200))
    app = create_app(Settings(environment="test", extraction_max_upload_bytes=len(raw) - 10))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/extraction",
            files={"file": ("big.png", raw, "image/png")},
        )
    assert resp.status_code == 413
    assert resp.json()["error_code"] == "IMAGE_TOO_LARGE"


async def test_extraction_api_handles_provider_timeout() -> None:
    stub = StubGeminiProvider(exc=ProviderTimeoutError("gemini", 5.0))
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: stub

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/extraction",
            files={"file": ("q.png", _png_bytes(), "image/png")},
        )
    assert resp.status_code == 504
    assert resp.json()["error_code"] == "PROVIDER_TIMEOUT"
