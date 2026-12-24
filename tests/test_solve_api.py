"""API tests for POST /api/v1/solve and POST /api/v1/solve/stream."""

from io import BytesIO
import json

from httpx import ASGITransport, AsyncClient
from PIL import Image

from app.api.dependencies import provide_gemini_provider, provide_openai_provider
from app.core.config import Settings
from app.core.exceptions import ProviderTimeoutError
from app.main import create_app
from app.providers.base import ProviderHealth, ProviderRequest, ProviderResponse
from app.providers.gemini import GeminiProvider
from app.providers.openai import OpenAIProvider
from app.schemas.streaming import SolveEventName, SolveStreamEvent


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (128, 128), color="white").save(buf, format="PNG")
    return buf.getvalue()


def _parse_solve_sse(raw_body: str) -> list[SolveStreamEvent]:
    events: list[SolveStreamEvent] = []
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
        evt = SolveStreamEvent.model_validate(json.loads(data_line))
        assert evt.event.value == event_name
        events.append(evt)
    return events


class StubGemini(GeminiProvider):
    def __init__(self, payload: dict | None = None, exc: Exception | None = None):
        self._payload = payload
        self._exc = exc

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="gemini", configured=True, model="gemini-2.5-pro")

    async def extract_question(self, *, image_bytes, mime_type, prompt=None, metadata=None):
        if self._exc is not None:
            raise self._exc
        return ProviderResponse(
            provider_name="gemini",
            model="gemini-2.5-pro",
            content=json.dumps(self._payload),
            input_tokens=100,
            output_tokens=30,
            total_tokens=130,
            latency_ms=40.0,
        )

    async def close(self) -> None:
        return None


class StubOpenAI(OpenAIProvider):
    def __init__(self, payload: dict | None = None, exc: Exception | None = None):
        self._payload = payload
        self._exc = exc

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="openai", configured=True, model="gpt-4.1")

    async def reason(self, request: ProviderRequest) -> ProviderResponse:
        if self._exc is not None:
            raise self._exc
        return ProviderResponse(
            provider_name="openai",
            model="gpt-4.1",
            content=json.dumps(self._payload),
            input_tokens=150,
            output_tokens=60,
            total_tokens=210,
            latency_ms=80.0,
        )

    async def close(self) -> None:
        return None


async def test_solve_rest_and_sse_parity() -> None:
    ext = {
        "question_text": "Solve 2x + 3 = 11",
        "question_type": "numerical",
        "mathematical_expressions": ["2x + 3 = 11"],
    }
    reas = {
        "interpreted_question": "Solve 2x + 3 = 11",
        "reasoning_steps": [{"step_number": 1, "title": "Isolate x", "detail": "x = 4"}],
        "proposed_final_answer": "4",
        "explanation": "Subtract 3 and divide by 2.",
        "solution_status": "solved",
        "verification_metadata": {
            "candidate_equation": "2*x + 3 = 11",
            "variable": "x",
            "proposed_value": "4",
            "suggested_check_type": "substitution",
        },
    }
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: StubGemini(ext)
    app.dependency_overrides[provide_openai_provider] = lambda: StubOpenAI(reas)

    img = _png_bytes()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        rest_resp = await client.post(
            "/api/v1/solve",
            files={"file": ("q.png", img, "image/png")},
            headers={"X-Correlation-ID": "req-solve-parity"},
        )
        stream_resp = await client.post(
            "/api/v1/solve/stream",
            files={"file": ("q.png", img, "image/png")},
            headers={"X-Correlation-ID": "req-solve-parity"},
        )

    assert rest_resp.status_code == 200
    assert stream_resp.status_code == 200
    assert stream_resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_solve_sse(stream_resp.text)
    assert [e.sequence for e in events] == list(range(1, 9))
    assert events[-1].event == SolveEventName.COMPLETED
    assert events[-1].data["verification"]["status"] == "VERIFIED"
    assert events[-1].data["usage"]["total_tokens"] == 340
    # Multi-question REST response exposes backward-compatible single-question mirrors
    # matching the SSE terminal event's core reasoning/verification/governance outcomes.
    sse_data = events[-1].data
    rest_data = rest_resp.json()
    assert rest_data["request_id"] == sse_data["request_id"]
    assert rest_data["status"] == sse_data["status"] == "completed"
    assert len(rest_data["questions"]) == 1
    assert rest_data["reasoning"]["reasoning"] == sse_data["reasoning"]["reasoning"]
    assert rest_data["verification"]["status"] == sse_data["verification"]["status"] == "VERIFIED"
    assert rest_data["governance"]["decision"] == sse_data["governance"]["decision"] == "PASS"
    assert rest_data["governance"]["policy_version"] == sse_data["governance"]["policy_version"]
    assert rest_data["usage"]["total_tokens"] == sse_data["usage"]["total_tokens"] == 340
    assert rest_data["telemetry"]["governance_decision"] == sse_data["telemetry"]["governance_decision"] == "PASS"


async def test_solve_api_missing_openai_key_returns_503() -> None:
    ext = {"question_text": "Solve 1+1", "question_type": "numerical"}
    app = create_app(Settings(environment="test", openai_api_key=None))
    app.dependency_overrides[provide_gemini_provider] = lambda: StubGemini(ext)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/solve",
            files={"file": ("q.png", _png_bytes(), "image/png")},
        )
    assert resp.status_code == 503
    assert resp.json()["error_code"] == "PROVIDER_NOT_CONFIGURED"


async def test_solve_api_timeout_returns_504() -> None:
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: StubGemini(
        exc=ProviderTimeoutError("gemini", 5.0)
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/solve",
            files={"file": ("q.png", _png_bytes(), "image/png")},
        )
    assert resp.status_code == 504
    assert resp.json()["error_code"] == "PROVIDER_TIMEOUT"
