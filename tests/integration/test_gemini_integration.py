"""Optional live integration test for Google Gemini extraction.

Disabled by default in CI. To run manually:
    $env:GEMINI_API_KEY="your-key"
    $env:RUN_GEMINI_INTEGRATION="true"
    pytest -m integration -v
"""

from io import BytesIO
import os

from PIL import Image, ImageDraw
import pytest

from app.core.config import Settings
from app.extraction.service import ExtractionService
from app.providers.gemini import GoogleGenAIGeminiProvider


def _sample_math_png() -> bytes:
    img = Image.new("RGB", (600, 180), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((24, 60), "Solve for x: 2x + 3 = 11", fill="black")
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_GEMINI_INTEGRATION", "").lower() not in {"1", "true", "yes"}
    or not os.getenv("GEMINI_API_KEY"),
    reason="Set RUN_GEMINI_INTEGRATION=true and GEMINI_API_KEY to run live Gemini test.",
)
async def test_live_gemini_extraction() -> None:
    settings = Settings()
    assert settings.gemini_api_key is not None
    provider = GoogleGenAIGeminiProvider(
        api_key=settings.gemini_api_key.get_secret_value(),
        model=settings.gemini_model,
        timeout_seconds=settings.gemini_timeout_seconds,
        max_retries=settings.gemini_max_retries,
    )
    service = ExtractionService(provider=provider, model_name=settings.gemini_model)
    try:
        result = await service.extract(image_bytes=_sample_math_png(), request_id="int-test-1")
        assert "2x" in result.extraction.question_text
        assert result.usage.model == settings.gemini_model
    finally:
        await provider.close()
