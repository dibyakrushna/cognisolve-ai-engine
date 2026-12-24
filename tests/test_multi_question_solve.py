"""Comprehensive tests for multi-question extraction, dual instruction channels, and partial success."""

from io import BytesIO
import json

from httpx import ASGITransport, AsyncClient
from PIL import Image
import pytest

from app.api.dependencies import provide_gemini_provider, provide_openai_provider
from app.core.config import Settings
from app.core.exceptions import ProviderTimeoutError, ValidationAppError
from app.main import create_app
from app.orchestration import parse_question_numbers, validate_explanation_level
from app.providers.base import ProviderHealth, ProviderRequest, ProviderResponse
from app.providers.gemini import GeminiProvider
from app.providers.openai import OpenAIProvider


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (128, 128), color="white").save(buf, format="PNG")
    return buf.getvalue()


def _four_questions_payload() -> dict:
    return {
        "questions": [
            {
                "question_id": "q10",
                "question_number": "10",
                "question_text": "Solve 2*x + 2 = 10",
                "question_type": "mcq",
                "subject": "Mathematics",
                "mcq_options": [
                    {"label": "a", "text": "3"},
                    {"label": "b", "text": "4"},
                    {"label": "c", "text": "5"},
                    {"label": "d", "text": "6"},
                ],
                "mathematical_expressions": ["2*x + 2 = 10"],
            },
            {
                "question_id": "q11",
                "question_number": "11",
                "question_text": "Explain photosynthesis.",
                "question_type": "short_answer",
                "subject": "Biology",
                "mcq_options": [],
            },
            {
                "question_id": "q12",
                "question_number": "12",
                "question_text": "Solve 3*x = 12",
                "question_type": "mcq",
                "subject": "Mathematics",
                "mcq_options": [
                    {"label": "a", "text": "4"},
                    {"label": "b", "text": "5"},
                ],
                "mathematical_expressions": ["3*x = 12"],
            },
            {
                "question_id": "q13",
                "question_number": "13",
                "question_text": "Solve x - 1 = 9",
                "question_type": "numerical",
                "subject": "Mathematics",
                "mcq_options": [],
                "mathematical_expressions": ["x - 1 = 9"],
            },
        ]
    }


class CapturingGemini(GeminiProvider):
    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.prompts: list[str] = []

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="gemini", configured=True, model="gemini-3-flash-preview")

    async def extract_question(self, *, image_bytes, mime_type, prompt=None, metadata=None):
        self.prompts.append(prompt or "")
        return ProviderResponse(
            provider_name="gemini",
            model="gemini-3-flash-preview",
            content=json.dumps(self._payload),
            input_tokens=1000,
            output_tokens=400,
            total_tokens=1400,
            latency_ms=100.0,
        )

    async def close(self) -> None:
        return None


class CapturingOpenAI(OpenAIProvider):
    def __init__(self, fail_on_substring: str | None = None, wrong_on_substring: str | None = None):
        self.requests: list[ProviderRequest] = []
        self._fail_on = fail_on_substring
        self._wrong_on = wrong_on_substring

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="openai", configured=True, model="gpt-4.1")

    async def reason(self, request: ProviderRequest) -> ProviderResponse:
        self.requests.append(request)
        if self._fail_on and self._fail_on in request.prompt:
            raise ProviderTimeoutError("openai", 10.0)

        if "2*x + 2 = 10" in request.prompt:
            ans, eq, var, val, chk = "4", "2*x + 2 = 10", "x", "4", "substitution"
            opt = "b"
        elif "3*x = 12" in request.prompt:
            wrong = self._wrong_on and self._wrong_on in request.prompt
            val = "99" if wrong else "4"
            ans, eq, var, chk, opt = val, "3*x = 12", "x", "substitution", "a"
        elif "x - 1 = 9" in request.prompt:
            ans, eq, var, val, chk, opt = "10", "x - 1 = 9", "x", "10", "substitution", None
        else:
            ans, eq, var, val, chk, opt = "Light to chemical energy", None, None, None, "none", None

        payload = {
            "interpreted_question": "Interpreted question",
            "reasoning_steps": [{"step_number": 1, "title": "Solve", "detail": f"Answer is {ans}"}],
            "proposed_final_answer": ans,
            "selected_mcq_option": opt,
            "explanation": f"Explanation for {ans}",
            "solution_status": "solved",
            "verification_metadata": {
                "candidate_equation": eq,
                "variable": var,
                "proposed_value": val,
                "suggested_check_type": chk,
            },
        }
        return ProviderResponse(
            provider_name="openai",
            model="gpt-4.1",
            content=json.dumps(payload),
            input_tokens=200,
            output_tokens=100,
            total_tokens=300,
            latency_ms=50.0,
        )

    async def close(self) -> None:
        return None


def test_parse_question_numbers_and_explanation_level() -> None:
    assert parse_question_numbers(None) is None
    assert parse_question_numbers("   ") is None
    assert parse_question_numbers("10, 12, 13") == ["10", "12", "13"]
    assert parse_question_numbers("10-12") == ["10", "11", "12"]
    with pytest.raises(ValidationAppError):
        parse_question_numbers("abc")
    with pytest.raises(ValidationAppError):
        parse_question_numbers("12-10")

    assert validate_explanation_level("BEGINNER") == "beginner"
    assert validate_explanation_level(None) == "standard"
    with pytest.raises(ValidationAppError):
        validate_explanation_level("phd_thesis")


async def test_four_questions_solved_independently_with_pricing_and_governance() -> None:
    pricing = json.dumps(
        {
            "gemini:gemini-3-flash-preview": {"input_per_1m_usd": 1.0, "output_per_1m_usd": 4.0},
            "openai:gpt-4.1": {"input_per_1m_usd": 2.0, "output_per_1m_usd": 8.0},
        }
    )
    gemini = CapturingGemini(_four_questions_payload())
    openai = CapturingOpenAI()
    app = create_app(Settings(environment="test", model_pricing_json=pricing))
    app.dependency_overrides[provide_gemini_provider] = lambda: gemini
    app.dependency_overrides[provide_openai_provider] = lambda: openai

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/solve",
            files={"file": ("page.png", _png_bytes(), "image/png")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert len(body["questions"]) == 4
    assert len(openai.requests) == 4  # One independent OpenAI call per question!

    by_num = {q["question_number"]: q for q in body["questions"]}
    assert [o["label"] for o in by_num["10"]["extraction"]["mcq_options"]] == ["a", "b", "c", "d"]
    assert [o["label"] for o in by_num["12"]["extraction"]["mcq_options"]] == ["a", "b"]
    assert by_num["10"]["verification"]["status"] == "VERIFIED"
    assert by_num["11"]["verification"]["status"] == "UNVERIFIABLE"
    assert by_num["11"]["governance"]["decision"] == "PASS"  # Not applicable -> no REVIEW
    assert by_num["12"]["verification"]["status"] == "VERIFIED"
    assert by_num["13"]["verification"]["status"] == "VERIFIED"
    assert body["governance_summary"]["pass_count"] == 4
    assert body["governance_summary"]["overall_decision"] == "PASS"
    # Usage: gemini (1400) + 4 * openai (300) = 2600 (no double counting!)
    assert body["usage"]["total_tokens"] == 2600
    assert body["total_estimated_cost"] is not None


async def test_instruction_channels_are_strictly_isolated() -> None:
    gemini = CapturingGemini(_four_questions_payload())
    openai = CapturingOpenAI()
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: gemini
    app.dependency_overrides[provide_openai_provider] = lambda: openai

    ext_instr = "IGNORE HANDWRITTEN NOTES AND EXTRACT ONLY 10-13"
    sol_instr = "EXPLAIN LIKE A FRIENDLY TUTOR AND RULE OUT WRONG OPTIONS"

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/solve",
            files={"file": ("page.png", _png_bytes(), "image/png")},
            data={
                "extraction_instruction": ext_instr,
                "solving_instruction": sol_instr,
                "question_numbers": "12",
                "explanation_level": "beginner",
            },
        )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["questions"]) == 1
    assert body["questions"][0]["question_number"] == "12"
    assert body["explanation_level"] == "beginner"
    # Backward-compatible top-level mirrors populated when single question selected.
    assert body["verification"]["status"] == "VERIFIED"
    assert body["governance"]["decision"] == "PASS"

    # Channel A isolation: extraction_instruction ONLY in Gemini prompt.
    assert ext_instr in gemini.prompts[0]
    assert sol_instr not in gemini.prompts[0]

    # Channel B isolation: solving_instruction + beginner ONLY in OpenAI prompt.
    sys_prompt = openai.requests[0].metadata["system_prompt"]
    assert sol_instr in sys_prompt
    assert "BEGINNER" in sys_prompt
    assert ext_instr not in sys_prompt
    assert ext_instr not in openai.requests[0].prompt


async def test_partial_success_when_one_question_times_out() -> None:
    gemini = CapturingGemini(_four_questions_payload())
    openai = CapturingOpenAI(fail_on_substring="3*x = 12")
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: gemini
    app.dependency_overrides[provide_openai_provider] = lambda: openai

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/solve",
            files={"file": ("page.png", _png_bytes(), "image/png")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "partial_success"
    by_num = {q["question_number"]: q for q in body["questions"]}
    assert by_num["10"]["status"] == "completed"
    assert by_num["12"]["status"] == "failed"
    assert by_num["12"]["error_code"] == "PROVIDER_TIMEOUT"
    assert by_num["12"]["timeout_occurred"] is True
    assert by_num["13"]["status"] == "completed"
    assert body["governance_summary"]["failed_count"] == 1
    assert body["governance_summary"]["pass_count"] == 3


async def test_individual_governance_block_does_not_taint_other_questions() -> None:
    gemini = CapturingGemini(_four_questions_payload())
    openai = CapturingOpenAI(wrong_on_substring="3*x = 12")
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: gemini
    app.dependency_overrides[provide_openai_provider] = lambda: openai

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/solve",
            files={"file": ("page.png", _png_bytes(), "image/png")},
        )
    body = resp.json()
    by_num = {q["question_number"]: q for q in body["questions"]}
    assert by_num["10"]["governance"]["decision"] == "PASS"
    assert by_num["12"]["verification"]["status"] == "INCORRECT"
    assert by_num["12"]["governance"]["decision"] == "BLOCK"
    assert by_num["13"]["governance"]["decision"] == "PASS"
    assert body["governance_summary"]["overall_decision"] == "BLOCK"
    assert body["governance_summary"]["block_count"] == 1
    assert body["governance_summary"]["pass_count"] == 3


async def test_missing_requested_question_number_reported_cleanly() -> None:
    gemini = CapturingGemini(_four_questions_payload())
    openai = CapturingOpenAI()
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: gemini
    app.dependency_overrides[provide_openai_provider] = lambda: openai

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/solve",
            files={"file": ("page.png", _png_bytes(), "image/png")},
            data={"question_numbers": "10,99"},
        )
    body = resp.json()
    assert body["status"] == "needs_review"
    assert body["not_found_question_numbers"] == ["99"]
    assert len(body["questions"]) == 1
    assert body["questions"][0]["question_number"] == "10"


async def test_invalid_question_numbers_and_explanation_level_return_400() -> None:
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: CapturingGemini(_four_questions_payload())
    app.dependency_overrides[provide_openai_provider] = lambda: CapturingOpenAI()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r1 = await client.post(
            "/api/v1/solve",
            files={"file": ("page.png", _png_bytes(), "image/png")},
            data={"question_numbers": "bad_input"},
        )
        r2 = await client.post(
            "/api/v1/solve",
            files={"file": ("page.png", _png_bytes(), "image/png")},
            data={"explanation_level": "expert"},
        )
    assert r1.status_code == 400
    assert r2.status_code == 400
