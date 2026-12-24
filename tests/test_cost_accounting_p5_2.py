"""P5-2 tests: Decimal cost accounting, DI reuse, per-stage telemetry, and memory safety."""

from io import BytesIO
import json

from fastapi import Request
from httpx import ASGITransport, AsyncClient
from PIL import Image
import pytest

from app.api.dependencies import (
    provide_cost_tracker,
    provide_gemini_provider,
    provide_openai_provider,
)
from app.core.config import Settings
from app.extraction.service import ExtractionService
from app.main import create_app
from app.observability import (
    ConfiguredCostTracker,
    ModelPricing,
    PricingConfig,
    TokenUsage,
    parse_pricing_config,
)
from app.orchestration import SolveOrchestrationService
from app.providers.base import ProviderHealth, ProviderRequest, ProviderResponse
from app.providers.gemini import GeminiProvider
from app.providers.openai import OpenAIProvider
from app.reasoning.service import ReasoningService


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (128, 128), color="white").save(buf, format="PNG")
    return buf.getvalue()


class _StubGemini(GeminiProvider):
    def __init__(self, payload: dict, inp: int | None = 1000, out: int | None = 500):
        self._payload = payload
        self._inp, self._out = inp, out

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="gemini", configured=True, model="gemini-2.5-pro")

    async def extract_question(self, *, image_bytes, mime_type, prompt=None, metadata=None):
        tot = (self._inp + self._out) if (self._inp is not None and self._out is not None) else None
        return ProviderResponse(
            provider_name="gemini",
            model="gemini-2.5-pro",
            content=json.dumps(self._payload),
            input_tokens=self._inp,
            output_tokens=self._out,
            total_tokens=tot,
        )

    async def close(self) -> None:
        return None


class _StubOpenAI(OpenAIProvider):
    def __init__(self, payload: dict, inp: int | None = 2000, out: int | None = 1000):
        self._payload = payload
        self._inp, self._out = inp, out

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="openai", configured=True, model="gpt-4.1")

    async def reason(self, request: ProviderRequest) -> ProviderResponse:
        tot = (self._inp + self._out) if (self._inp is not None and self._out is not None) else None
        return ProviderResponse(
            provider_name="openai",
            model="gpt-4.1",
            content=json.dumps(self._payload),
            input_tokens=self._inp,
            output_tokens=self._out,
            total_tokens=tot,
        )

    async def close(self) -> None:
        return None


def test_decimal_precision_and_model_precedence() -> None:
    cfg = PricingConfig(
        models={
            "openai:*": ModelPricing(input_per_1m_usd=10.0, output_per_1m_usd=20.0),
            "openai:gpt-4.1": ModelPricing(input_per_1m_usd=2.0, output_per_1m_usd=8.0),
        }
    )
    tracker = ConfiguredCostTracker(cfg)

    # Model-specific rate overrides provider default.
    est = tracker.estimate_optional(
        provider="openai", model="gpt-4.1", input_tokens=1500, output_tokens=250
    )
    assert est is not None
    assert est.input_cost == 0.003
    assert est.output_cost == 0.002
    assert est.total_cost == 0.005

    # Provider default applies to unmapped model for same provider.
    fallback = tracker.estimate_optional(
        provider="openai", model="gpt-4.1-mini", input_tokens=1000, output_tokens=1000
    )
    assert fallback is not None
    assert fallback.input_cost == 0.01
    assert fallback.output_cost == 0.02

    # Unknown provider returns None (unknown cost).
    assert (
        tracker.estimate_optional(
            provider="unknown", model="m1", input_tokens=100, output_tokens=100
        )
        is None
    )


def test_zero_tokens_distinct_from_unknown_and_negative_rejected() -> None:
    tracker = ConfiguredCostTracker(
        PricingConfig(
            models={"openai:gpt-4.1": ModelPricing(input_per_1m_usd=2.0, output_per_1m_usd=8.0)}
        )
    )
    zero_est = tracker.estimate_optional(
        provider="openai", model="gpt-4.1", input_tokens=0, output_tokens=0
    )
    assert zero_est is not None
    assert zero_est.total_cost == 0.0

    assert (
        tracker.estimate_optional(
            provider="openai", model="gpt-4.1", input_tokens=None, output_tokens=10
        )
        is None
    )
    assert (
        tracker.estimate_optional(
            provider="openai", model="gpt-4.1", input_tokens=10, output_tokens=None
        )
        is None
    )
    assert (
        tracker.estimate_optional(
            provider="openai", model="gpt-4.1", input_tokens=-5, output_tokens=10
        )
        is None
    )
    with pytest.raises(ValueError):
        tracker.estimate_cost(
            TokenUsage(provider="unknown", model="none", input_tokens=10, output_tokens=10)
        )


def test_parse_pricing_config_handles_invalid_json_safely() -> None:
    assert parse_pricing_config(None).models == {}
    assert parse_pricing_config("{bad json").models == {}
    assert parse_pricing_config('{"openai:gpt-4.1": {"input_per_1m_usd": -1}}').models == {}
    valid = parse_pricing_config(
        '{"openai:gpt-4.1": {"input_per_1m_usd": 2.0, "output_per_1m_usd": 8.0}}'
    )
    assert "openai:gpt-4.1" in valid.models


async def test_no_unbounded_in_memory_recorded_list() -> None:
    tracker = ConfiguredCostTracker(
        PricingConfig(
            models={"openai:gpt-4.1": ModelPricing(input_per_1m_usd=2.0, output_per_1m_usd=8.0)}
        )
    )
    assert not hasattr(tracker, "recorded")
    usage = TokenUsage(provider="openai", model="gpt-4.1", input_tokens=100, output_tokens=50)
    est = tracker.estimate_cost(usage)
    for _ in range(50):
        await tracker.record_usage(usage, est)
    assert not hasattr(tracker, "recorded")


async def test_api_di_reuses_tracker_and_populates_per_stage_cost_telemetry() -> None:
    pricing_json = json.dumps(
        {
            "gemini:gemini-2.5-pro": {"input_per_1m_usd": 1.25, "output_per_1m_usd": 10.0},
            "openai:gpt-4.1": {"input_per_1m_usd": 2.0, "output_per_1m_usd": 8.0},
        }
    )
    app = create_app(Settings(environment="test", model_pricing_json=pricing_json))
    fake_req = Request({"type": "http", "app": app, "headers": []})
    assert provide_cost_tracker(fake_req) is provide_cost_tracker(fake_req)

    app.dependency_overrides[provide_gemini_provider] = lambda: _StubGemini(
        {"question_text": "Solve 2x=4", "question_type": "numerical"}, inp=1000, out=500
    )
    app.dependency_overrides[provide_openai_provider] = lambda: _StubOpenAI(
        {
            "interpreted_question": "Solve 2x=4",
            "proposed_final_answer": "2",
            "explanation": "Divide by 2.",
            "solution_status": "solved",
            "verification_metadata": {"suggested_check_type": "none"},
        },
        inp=2000,
        out=1000,
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/solve",
            files={"file": ("q.png", _png_bytes(), "image/png")},
        )
    assert resp.status_code == 200
    stages = {s["stage"]: s for s in resp.json()["telemetry"]["stages"]}
    assert stages["extraction"]["estimated_cost"]["input_cost"] == 0.00125
    assert stages["extraction"]["estimated_cost"]["output_cost"] == 0.005
    assert stages["question:q1"]["estimated_cost"]["input_cost"] == 0.004
    assert stages["question:q1"]["estimated_cost"]["output_cost"] == 0.008


async def test_cost_estimation_failure_never_breaks_solving() -> None:
    class ExplodingTracker(ConfiguredCostTracker):
        def estimate_optional(self, **kwargs):
            raise RuntimeError("boom")

    svc = SolveOrchestrationService(
        extraction_service=ExtractionService(
            provider=_StubGemini({"question_text": "Solve 2x=4", "question_type": "numerical"}),
            model_name="gemini-2.5-pro",
        ),
        reasoning_service=ReasoningService(
            provider=_StubOpenAI(
                {
                    "interpreted_question": "Solve 2x=4",
                    "proposed_final_answer": "2",
                    "explanation": "Divide by 2.",
                    "solution_status": "solved",
                    "verification_metadata": {"suggested_check_type": "none"},
                }
            ),
            model_name="gpt-4.1",
        ),
        cost_tracker=ExplodingTracker(),
    )
    resp = await svc.solve(image_bytes=_png_bytes(), request_id="cost-err")
    assert resp.status == "completed"
    assert resp.telemetry is not None
    assert all(s.estimated_cost is None for s in resp.telemetry.stages)
