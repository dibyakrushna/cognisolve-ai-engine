"""End-to-end integration tests for default runtime governance inside orchestration."""

from io import BytesIO
import json

from httpx import ASGITransport, AsyncClient
from PIL import Image

from app.api.dependencies import provide_gemini_provider, provide_openai_provider
from app.core.config import Settings
from app.governance import GovernanceDecision
from app.main import create_app
from app.providers.base import ProviderHealth, ProviderRequest, ProviderResponse
from app.providers.gemini import GeminiProvider
from app.providers.openai import OpenAIProvider
from app.schemas.streaming import SolveEventName


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (128, 128), color="white").save(buf, format="PNG")
    return buf.getvalue()


class _StubGemini(GeminiProvider):
    def __init__(self, payload: dict):
        self._payload = payload

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="gemini", configured=True, model="gemini-2.5-pro")

    async def extract_question(self, *, image_bytes, mime_type, prompt=None, metadata=None):
        return ProviderResponse(
            provider_name="gemini",
            model="gemini-2.5-pro",
            content=json.dumps(self._payload),
            input_tokens=100,
            output_tokens=20,
            total_tokens=120,
        )

    async def close(self) -> None:
        return None


class _StubOpenAI(OpenAIProvider):
    def __init__(self, payload: dict):
        self._payload = payload

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="openai", configured=True, model="gpt-4.1")

    async def reason(self, request: ProviderRequest) -> ProviderResponse:
        return ProviderResponse(
            provider_name="openai",
            model="gpt-4.1",
            content=json.dumps(self._payload),
            input_tokens=150,
            output_tokens=50,
            total_tokens=200,
        )

    async def close(self) -> None:
        return None


async def test_default_governance_enabled_pass_on_non_applicable_verification() -> None:
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: _StubGemini(
        {"question_text": "Explain photosynthesis.", "question_type": "short_answer"}
    )
    app.dependency_overrides[provide_openai_provider] = lambda: _StubOpenAI(
        {
            "interpreted_question": "Explain photosynthesis.",
            "proposed_final_answer": "Light to chemical energy.",
            "explanation": "Occurs in chloroplasts.",
            "solution_status": "solved",
            "verification_metadata": {"suggested_check_type": "none"},
        }
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/solve",
            files={"file": ("q.png", _png_bytes(), "image/png")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["governance"]["decision"] == GovernanceDecision.PASS.value
    assert body["governance_summary"]["overall_decision"] == GovernanceDecision.PASS.value
    assert body["telemetry"]["governance_decision"] == "PASS"
    assert len(body["telemetry"]["stages"]) == 2
    assert {s["stage"] for s in body["telemetry"]["stages"]} == {"extraction", "question:q1"}


async def test_default_governance_blocks_incorrect_sympy_and_preserves_sse_events() -> None:
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: _StubGemini(
        {"question_text": "Solve 2x + 3 = 11", "question_type": "numerical"}
    )
    app.dependency_overrides[provide_openai_provider] = lambda: _StubOpenAI(
        {
            "interpreted_question": "Solve 2x + 3 = 11",
            "proposed_final_answer": "99",
            "explanation": "Wrong calculation.",
            "solution_status": "solved",
            "verification_metadata": {
                "candidate_equation": "2*x + 3 = 11",
                "variable": "x",
                "proposed_value": "99",
                "suggested_check_type": "substitution",
            },
        }
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/solve",
            files={"file": ("q.png", _png_bytes(), "image/png")},
        )
    body = resp.json()
    assert body["status"] == "needs_review"
    assert body["governance"]["decision"] == GovernanceDecision.BLOCK.value
    # Phase 4 SSE event enum must remain unchanged (no governance_completed event).
    assert "governance_completed" not in {e.value for e in SolveEventName}
