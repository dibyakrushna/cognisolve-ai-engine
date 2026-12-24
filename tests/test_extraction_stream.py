"""Tests for SSE streaming lifecycle, ordering, error/cancel paths, and REST parity."""

import asyncio
from io import BytesIO
import json

from httpx import ASGITransport, AsyncClient
from PIL import Image

from app.api.dependencies import provide_gemini_provider
from app.core.config import Settings
from app.core.exceptions import ProviderExecutionError
from app.extraction.service import ExtractionService
from app.main import create_app
from app.providers.base import ProviderHealth, ProviderResponse
from app.providers.gemini import GeminiProvider
from app.schemas.streaming import ExtractionStreamEvent, StreamEventName


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (128, 128), color="white").save(buf, format="PNG")
    return buf.getvalue()


def _parse_sse(raw_body: str) -> list[ExtractionStreamEvent]:
    events: list[ExtractionStreamEvent] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = None
        data_line = None
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :]
            elif line.startswith("data: "):
                data_line = line[len("data: ") :]
        assert event_name is not None
        assert data_line is not None
        parsed = json.loads(data_line)
        evt = ExtractionStreamEvent.model_validate(parsed)
        assert evt.event.value == event_name
        events.append(evt)
    return events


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


def _ok_provider(payload: dict) -> StubGeminiProvider:
    return StubGeminiProvider(
        ProviderResponse(
            provider_name="gemini",
            model="gemini-2.5-pro",
            content=json.dumps(payload),
            input_tokens=100,
            output_tokens=40,
            total_tokens=140,
            latency_ms=50.0,
        )
    )


async def test_sse_stream_success_ordering_and_rest_parity() -> None:
    payload = {
        "question_text": "Simplify \\sqrt{16} + 3^2.",
        "question_type": "numerical",
        "subject": "Mathematics",
        "mathematical_expressions": [r"\sqrt{16} + 3^2"],
    }
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: _ok_provider(payload)

    img = _png_bytes()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        stream_resp = await client.post(
            "/api/v1/extraction/stream",
            files={"file": ("q.png", img, "image/png")},
            headers={"X-Correlation-ID": "req-parity-1"},
        )
        rest_resp = await client.post(
            "/api/v1/extraction",
            files={"file": ("q.png", img, "image/png")},
            headers={"X-Correlation-ID": "req-parity-1"},
        )

    assert stream_resp.status_code == 200
    assert stream_resp.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(stream_resp.text)
    assert [e.event for e in events] == [
        StreamEventName.STARTED,
        StreamEventName.PROCESSING,
        StreamEventName.EXTRACTION_STARTED,
        StreamEventName.EXTRACTION_COMPLETED,
        StreamEventName.VALIDATION_COMPLETED,
        StreamEventName.COMPLETED,
    ]
    assert all(e.request_id == "req-parity-1" for e in events)
    assert events[-1].data == rest_resp.json()


async def test_sse_stream_needs_review_terminal_event() -> None:
    payload = {
        "question_text": "Choose the correct option.",
        "question_type": "mcq",
        "mcq_options": [],
        "has_uncertainty": True,
        "uncertainty_summary": "Options cropped out of image.",
    }
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: _ok_provider(payload)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/extraction/stream",
            files={"file": ("q.png", _png_bytes(), "image/png")},
        )

    events = _parse_sse(resp.text)
    assert events[-1].event == StreamEventName.NEEDS_REVIEW
    assert events[-1].data["status"] == "needs_review"


async def test_sse_stream_provider_error_terminal_event() -> None:
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: StubGeminiProvider(
        exc=ProviderExecutionError("gemini", "Upstream failure.")
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/extraction/stream",
            files={"file": ("q.png", _png_bytes(), "image/png")},
        )

    events = _parse_sse(resp.text)
    assert events[-1].event == StreamEventName.ERROR
    assert events[-1].data["error_code"] == "PROVIDER_ERROR"


async def test_sse_stream_client_disconnect_emits_cancelled() -> None:
    service = ExtractionService(
        provider=_ok_provider({"question_text": "Q?"}),
        model_name="gemini-2.5-pro",
    )

    async def disconnected_immediately() -> bool:
        return True

    events = [
        evt
        async for evt in service.stream_extract(
            image_bytes=_png_bytes(),
            request_id="req-disc-1",
            is_disconnected=disconnected_immediately,
            raise_on_error=False,
        )
    ]
    assert [e.event for e in events] == [StreamEventName.STARTED, StreamEventName.CANCELLED]


async def test_sse_stream_cancelled_error_emits_cancelled() -> None:
    service = ExtractionService(
        provider=StubGeminiProvider(exc=asyncio.CancelledError()),
        model_name="gemini-2.5-pro",
    )
    events = [
        evt
        async for evt in service.stream_extract(
            image_bytes=_png_bytes(),
            request_id="req-cancel-1",
            raise_on_error=False,
        )
    ]
    assert events[-1].event == StreamEventName.CANCELLED
