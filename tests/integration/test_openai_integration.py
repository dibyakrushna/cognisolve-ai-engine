"""Optional live integration test for OpenAI reasoning.

Disabled by default in CI. To run manually:
    $env:OPENAI_API_KEY="your-key"
    $env:RUN_OPENAI_INTEGRATION="true"
    pytest -m integration -v
"""

import os

import pytest

from app.core.config import Settings
from app.extraction.schemas import ExtractedQuestion, QuestionType
from app.providers.openai import OpenAIReasoningProvider
from app.reasoning.service import ReasoningService


@pytest.mark.integration
@pytest.mark.skipif(
    os.getenv("RUN_OPENAI_INTEGRATION", "").lower() not in {"1", "true", "yes"}
    or not os.getenv("OPENAI_API_KEY"),
    reason="Set RUN_OPENAI_INTEGRATION=true and OPENAI_API_KEY to run live OpenAI test.",
)
async def test_live_openai_reasoning() -> None:
    settings = Settings()
    assert settings.openai_api_key is not None
    provider = OpenAIReasoningProvider(
        api_key=settings.openai_api_key.get_secret_value(),
        model=settings.openai_model,
        timeout_seconds=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,
    )
    service = ReasoningService(provider=provider, model_name=settings.openai_model)
    try:
        resp = await service.solve(
            extraction=ExtractedQuestion(
                question_text="Solve for x: 2x + 3 = 11",
                question_type=QuestionType.NUMERICAL,
                mathematical_expressions=["2x + 3 = 11"],
            ),
            request_id="int-openai-1",
        )
        assert resp.deterministic_verified is False
        assert resp.reasoning.proposed_final_answer is not None
    finally:
        await provider.close()
