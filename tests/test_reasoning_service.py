"""Unit tests for ReasoningService, prompts, validation, and uncertainty preservation."""

import json

import pytest

from app.core.exceptions import ProviderNotConfiguredError, ProviderResponseError
from app.extraction.schemas import ExtractedQuestion, QuestionType, UncertainRegion
from app.providers.base import ProviderHealth, ProviderRequest, ProviderResponse
from app.providers.openai import OpenAIProvider
from app.reasoning import (
    REASONING_PROMPT_VERSION,
    ReasoningService,
    SolutionStatus,
    build_reasoning_prompts,
    parse_reasoning_result,
)


class StubOpenAIProvider(OpenAIProvider):
    def __init__(self, response: ProviderResponse) -> None:
        self._response = response
        self.calls = 0

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="openai", configured=True, model="gpt-4.1")

    async def reason(self, request: ProviderRequest) -> ProviderResponse:
        self.calls += 1
        return self._response

    async def close(self) -> None:
        return None


def test_reasoning_prompt_rules_and_version() -> None:
    extraction = ExtractedQuestion(
        question_text="Solve 2x - 5 = 11", question_type=QuestionType.NUMERICAL
    )
    version, sys_prompt, user_prompt = build_reasoning_prompts(extraction)
    assert version == REASONING_PROMPT_VERSION
    assert "untrusted data" in sys_prompt.lower()
    assert "never claim" in sys_prompt.lower()
    assert "2x - 5 = 11" in user_prompt


async def test_reasoning_service_success_marks_not_deterministically_verified() -> None:
    llm_json = {
        "interpreted_question": "Solve for x: 2x - 5 = 11",
        "reasoning_steps": [
            {"step_number": 1, "title": "Add 5", "detail": "2x = 16", "expression": "2*x = 16"},
            {"step_number": 2, "title": "Divide by 2", "detail": "x = 8", "expression": "x = 8"},
        ],
        "proposed_final_answer": "8",
        "explanation": "Add 5 to both sides and divide by 2.",
        "assumptions": [],
        "ambiguities": [],
        "solution_status": "solved",
        "verification_metadata": {
            "candidate_equation": "2*x - 5 = 11",
            "variable": "x",
            "proposed_value": "8",
            "suggested_check_type": "substitution",
        },
    }
    provider = StubOpenAIProvider(
        ProviderResponse(
            provider_name="openai",
            model="gpt-4.1",
            content=json.dumps(llm_json),
            input_tokens=210,
            output_tokens=95,
            total_tokens=305,
            latency_ms=412.5,
        )
    )
    service = ReasoningService(provider=provider, model_name="gpt-4.1")
    resp = await service.solve(
        extraction=ExtractedQuestion(
            question_text="Solve 2x - 5 = 11", question_type=QuestionType.NUMERICAL
        ),
        request_id="reas-1",
    )
    assert provider.calls == 1
    assert resp.request_id == "reas-1"
    assert resp.deterministic_verified is False
    assert resp.verification_status == "not_verified"
    assert resp.solution_status == SolutionStatus.SOLVED
    assert resp.reasoning.proposed_final_answer == "8"
    assert resp.reasoning.explanation != resp.reasoning.proposed_final_answer
    assert resp.usage.total_tokens == 305
    assert resp.usage.latency_ms == 412.5


async def test_reasoning_service_inherits_extraction_uncertainty() -> None:
    llm_json = {
        "interpreted_question": "Find x if 2x + ? = 10",
        "reasoning_steps": [],
        "proposed_final_answer": "4",
        "explanation": "Assuming ? is 2.",
        "assumptions": ["Assumed unreadable constant is 2"],
        "ambiguities": [],
        "solution_status": "solved",
    }
    provider = StubOpenAIProvider(
        ProviderResponse(provider_name="openai", model="gpt-4.1", content=json.dumps(llm_json))
    )
    service = ReasoningService(provider=provider, model_name="gpt-4.1")
    extraction = ExtractedQuestion(
        question_text="Find x if 2x + ? = 10",
        question_type=QuestionType.NUMERICAL,
        uncertain_regions=[UncertainRegion(region="constant", reason="blurry")],
        has_uncertainty=True,
        uncertainty_summary="Constant term is blurry.",
    )
    resp = await service.solve(extraction=extraction, request_id="reas-unc-1")
    assert resp.uncertainty_inherited is True
    assert resp.solution_status == SolutionStatus.AMBIGUOUS
    assert "Constant term is blurry." in resp.reasoning.ambiguities


async def test_reasoning_service_missing_provider_raises_503() -> None:
    service = ReasoningService(provider=None, model_name="gpt-4.1")
    with pytest.raises(ProviderNotConfiguredError):
        await service.solve(
            extraction=ExtractedQuestion(question_text="What is 2+2?"),
            request_id="reas-no-key",
        )


def test_parse_reasoning_result_rejects_malformed_json() -> None:
    with pytest.raises(ProviderResponseError):
        parse_reasoning_result("{bad json")
