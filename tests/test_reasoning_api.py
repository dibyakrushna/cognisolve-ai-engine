"""API tests for POST /api/v1/reasoning, POST /api/v1/verify, and OpenAI lifespan."""

import json

from httpx import ASGITransport, AsyncClient

from app.api.dependencies import provide_openai_provider
from app.core.config import Settings
from app.core.exceptions import ProviderTimeoutError
from app.main import create_app, lifespan
from app.providers.base import ProviderHealth, ProviderRequest, ProviderResponse
from app.providers.openai import OpenAIProvider


class StubOpenAIProvider(OpenAIProvider):
    def __init__(self, response: ProviderResponse | None = None, exc: Exception | None = None):
        self._response = response
        self._exc = exc

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="openai", configured=True, model="gpt-4.1")

    async def reason(self, request: ProviderRequest) -> ProviderResponse:
        if self._exc is not None:
            raise self._exc
        assert self._response is not None
        return self._response

    async def close(self) -> None:
        return None


async def test_reasoning_api_success() -> None:
    llm_json = {
        "interpreted_question": "Solve 2x + 3 = 11",
        "reasoning_steps": [{"step_number": 1, "title": "Isolate x", "detail": "2x = 8"}],
        "proposed_final_answer": "4",
        "explanation": "Subtract 3 and divide by 2.",
        "solution_status": "solved",
    }
    stub = StubOpenAIProvider(
        ProviderResponse(
            provider_name="openai",
            model="gpt-4.1",
            content=json.dumps(llm_json),
            input_tokens=150,
            output_tokens=50,
            total_tokens=200,
            latency_ms=80.0,
        )
    )
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_openai_provider] = lambda: stub

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/reasoning",
            json={"extraction": {"question_text": "Solve 2x + 3 = 11", "question_type": "numerical"}},
            headers={"X-Correlation-ID": "req-reas-api-1"},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"] == "req-reas-api-1"
    assert body["deterministic_verified"] is False
    assert body["verification_status"] == "not_verified"
    assert body["reasoning"]["proposed_final_answer"] == "4"
    assert body["usage"]["total_tokens"] == 200


async def test_reasoning_api_missing_api_key_returns_503() -> None:
    app = create_app(Settings(environment="test", openai_api_key=None))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/reasoning",
            json={"extraction": {"question_text": "2+2?"}},
        )
    assert resp.status_code == 503
    assert resp.json()["error_code"] == "PROVIDER_NOT_CONFIGURED"


async def test_reasoning_api_timeout_returns_504() -> None:
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_openai_provider] = lambda: StubOpenAIProvider(
        exc=ProviderTimeoutError("openai", 5.0)
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/reasoning",
            json={"extraction": {"question_text": "2+2?"}},
        )
    assert resp.status_code == 504
    assert resp.json()["error_code"] == "PROVIDER_TIMEOUT"


async def test_verify_api_works_without_any_provider_keys() -> None:
    app = create_app(Settings(environment="test", gemini_api_key=None, openai_api_key=None))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/verify",
            json={
                "check_type": "substitution",
                "equation": "2*x + 3 = 11",
                "variable": "x",
                "proposed_answer": "4",
            },
            headers={"X-Correlation-ID": "req-ver-1"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["request_id"] == "req-ver-1"
    assert body["status"] == "VERIFIED"


async def test_lifespan_initializes_and_closes_openai_provider() -> None:
    app = create_app(Settings(environment="test", openai_api_key="sk-test-value"))
    closed = False

    class TrackedOpenAI(StubOpenAIProvider):
        async def close(self) -> None:
            nonlocal closed
            closed = True

    async with lifespan(app):
        assert app.state.openai_provider is not None
        app.state.openai_provider = TrackedOpenAI()

    assert closed is True
    assert app.state.openai_provider is None
