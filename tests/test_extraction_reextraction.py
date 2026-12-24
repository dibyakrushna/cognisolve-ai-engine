"""Tests for conditional re-extraction behavior, retry/token accumulation, and single-retry cap."""

from io import BytesIO
import json

from PIL import Image

from app.extraction.service import ExtractionService
from app.providers.base import ProviderHealth, ProviderResponse
from app.providers.gemini import GeminiProvider


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (128, 128), color="white").save(buf, format="PNG")
    return buf.getvalue()


class SequenceGeminiProvider(GeminiProvider):
    def __init__(self, responses: list[ProviderResponse]) -> None:
        self._responses = responses
        self.calls = 0

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="gemini", configured=True, model="gemini-2.5-pro")

    async def extract_question(self, *, image_bytes, mime_type, prompt=None, metadata=None):
        resp = self._responses[min(self.calls, len(self._responses) - 1)]
        self.calls += 1
        return resp

    async def close(self) -> None:
        return None


def _resp(text: str, *, inp: int | None, out: int | None, tot: int | None, retries: int = 0):
    return ProviderResponse(
        provider_name="gemini",
        model="gemini-2.5-pro",
        content=json.dumps({"question_text": text, "question_type": "numerical"}),
        input_tokens=inp,
        output_tokens=out,
        total_tokens=tot,
        retry_count=retries,
        latency_ms=25.0,
    )


async def test_conditional_reextraction_disabled_makes_single_call() -> None:
    provider = SequenceGeminiProvider(
        [_resp("   ", inp=100, out=20, tot=120), _resp("Solve x = 1", inp=90, out=30, tot=120)]
    )
    service = ExtractionService(
        provider=provider,
        model_name="gemini-2.5-pro",
        enable_conditional_reextraction=False,
    )
    result = await service.extract(image_bytes=_png_bytes(), request_id="re-off-1")
    assert provider.calls == 1
    assert result.reextraction_attempted is False
    assert result.status == "needs_review"


async def test_conditional_reextraction_accumulates_tokens_and_retries_once() -> None:
    provider = SequenceGeminiProvider(
        [
            _resp("   ", inp=100, out=20, tot=120, retries=1),
            _resp("Solve x + 2 = 5", inp=110, out=35, tot=145, retries=0),
        ]
    )
    service = ExtractionService(
        provider=provider,
        model_name="gemini-2.5-pro",
        enable_conditional_reextraction=True,
    )
    result = await service.extract(image_bytes=_png_bytes(), request_id="re-on-1")
    assert provider.calls == 2
    assert result.reextraction_attempted is True
    assert result.status == "completed"
    assert result.usage.input_tokens == 210
    assert result.usage.output_tokens == 55
    assert result.usage.total_tokens == 265
    assert result.usage.retry_count == 2
    assert result.usage.latency_ms == 50.0


async def test_conditional_reextraction_caps_at_single_retry_when_still_invalid() -> None:
    provider = SequenceGeminiProvider(
        [
            _resp("", inp=100, out=10, tot=110),
            _resp("   ", inp=105, out=12, tot=117),
            _resp("Never reached", inp=999, out=999, tot=1998),
        ]
    )
    service = ExtractionService(
        provider=provider,
        model_name="gemini-2.5-pro",
        enable_conditional_reextraction=True,
    )
    result = await service.extract(image_bytes=_png_bytes(), request_id="re-cap-1")
    assert provider.calls == 2
    assert result.reextraction_attempted is True
    assert result.status == "needs_review"
    assert result.usage.total_tokens == 227
    assert result.usage.retry_count == 1
