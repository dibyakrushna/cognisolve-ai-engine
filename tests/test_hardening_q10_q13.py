"""Regression tests for Q10-Q13 OCR validation, multi-equation SymPy, and Gemini token breakdown."""

from io import BytesIO
import json
import sys
from types import SimpleNamespace
import types as pytypes
from unittest.mock import AsyncMock

from httpx import ASGITransport, AsyncClient
from PIL import Image
import pytest

from app.api.dependencies import provide_gemini_provider, provide_openai_provider
from app.core.config import Settings
from app.extraction.schemas import ExtractedQuestion, MCQOption, QuestionType
from app.extraction.validator import validate_extraction
from app.main import create_app
from app.providers.base import ProviderHealth, ProviderRequest, ProviderResponse
from app.providers.gemini import GeminiProvider, GoogleGenAIGeminiProvider
from app.providers.openai import OpenAIProvider
from app.verification import (
    UnsafeExpressionError,
    VerificationRequest,
    VerificationStatus,
    safe_parse_expression,
    verify_math_claim,
)


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (128, 128), color="white").save(buf, format="PNG")
    return buf.getvalue()


def test_q10_duplicate_mcq_option_text_flagged_as_needs_review() -> None:
    q10_dup = ExtractedQuestion(
        question_number="10",
        question_text="Find total income in 20 years.",
        question_type=QuestionType.MCQ,
        mcq_options=[
            MCQOption(label="10(a)", text="₹7,800,000"),
            MCQOption(label="10(b)", text="₹7,900,000"),
            MCQOption(label="10(c)", text="₹7,700,000"),
            MCQOption(label="10(d)", text="₹7,900,000"),  # OCR duplicated 10(b) instead of 790,000
        ],
    )
    val_dup = validate_extraction(q10_dup)
    assert val_dup.needs_review is True
    assert any(i.code == "DUPLICATE_MCQ_OPTION_TEXT" for i in val_dup.issues)

    q10_clean = ExtractedQuestion(
        question_number="10",
        question_text="Find total income in 20 years.",
        question_type=QuestionType.MCQ,
        mcq_options=[
            MCQOption(label="10(a)", text="₹7,800,000"),
            MCQOption(label="10(b)", text="₹7,900,000"),
            MCQOption(label="10(c)", text="₹7,700,000"),
            MCQOption(label="10(d)", text="₹790,000"),
        ],
    )
    val_clean = validate_extraction(q10_clean)
    assert val_clean.needs_review is False
    assert not any(i.code == "DUPLICATE_MCQ_OPTION_TEXT" for i in val_clean.issues)


def test_q11_multi_equation_sympy_verification() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["6a + 69d = 225"],
            target_expression="12(2a + 23d)",
            proposed_answer="900",
        )
    )
    assert res.status == VerificationStatus.VERIFIED


def test_q12_product_ratio_and_ap_verification() -> None:
    ok = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["a*b*c = 224", "c = 7a", "b - a = c - b"],
            substitutions={"a": "2", "b": "8", "c": "14"},
            proposed_answer="2, 8, 14",
        )
    )
    assert ok.status == VerificationStatus.VERIFIED

    bad = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["a*b*c = 224", "c = 7a", "b - a = c - b"],
            substitutions={"a": "2", "b": "6", "c": "8"},
            proposed_answer="2, 6, 8",
        )
    )
    assert bad.status == VerificationStatus.INCORRECT


def test_q13_symbolic_ap_verification() -> None:
    res = verify_math_claim(
        VerificationRequest(
            check_type="multi_equation",
            equations=["a + (p - 1)d = q", "a + (p + q - 1)d = 0"],
            target_expression="a + (q - 1)d",
            proposed_answer="p",
        )
    )
    assert res.status == VerificationStatus.VERIFIED


def test_implicit_multiplication_safe_and_disallowed_calls_still_blocked() -> None:
    expr, syms = safe_parse_expression("(q-1)(-1)")
    assert str(expr) == "1 - q"
    assert "q" in syms

    for bad in ("__import__('os').system('x')", "eval('1+1')", "open('/etc/passwd')", "a.b", "x[0]"):
        with pytest.raises(UnsafeExpressionError):
            safe_parse_expression(bad)


async def test_q10_review_does_not_block_q11_to_q13() -> None:
    ext_payload = {
        "questions": [
            {
                "question_id": "q10",
                "question_number": "10",
                "question_text": "Income problem",
                "question_type": "mcq",
                "mcq_options": [
                    {"label": "a", "text": "₹7,800,000"},
                    {"label": "b", "text": "₹7,900,000"},
                    {"label": "c", "text": "₹7,700,000"},
                    {"label": "d", "text": "₹7,900,000"},  # duplicate -> needs_review for q10 only
                ],
            },
            {
                "question_id": "q11",
                "question_number": "11",
                "question_text": "Sum of first 24 terms given 6a + 69d = 225",
                "question_type": "numerical",
            },
        ]
    }

    class StubG(GeminiProvider):
        async def health_check(self):
            return ProviderHealth(provider_name="gemini", configured=True, model="gemini-3-flash-preview")

        async def extract_question(self, **kw):
            return ProviderResponse(
                provider_name="gemini",
                model="gemini-3-flash-preview",
                content=json.dumps(ext_payload),
                input_tokens=1514,
                output_tokens=951,
                total_tokens=9515,
                metadata={"thought_tokens": 7050, "cached_tokens": 0},
            )

        async def close(self):
            return None

    class StubO(OpenAIProvider):
        def __init__(self):
            self.calls = 0

        async def health_check(self):
            return ProviderHealth(provider_name="openai", configured=True, model="gpt-4.1")

        async def reason(self, req: ProviderRequest):
            self.calls += 1
            return ProviderResponse(
                provider_name="openai",
                model="gpt-4.1",
                content=json.dumps(
                    {
                        "interpreted_question": "Find S_24 given 6a + 69d = 225",
                        "proposed_final_answer": "900",
                        "explanation": "2a + 23d = 75 so S_24 = 12 * 75 = 900.",
                        "solution_status": "solved",
                        "verification_metadata": {
                            "suggested_check_type": "multi_equation",
                            "equations": ["6a + 69d = 225"],
                            "target_expression": "12(2a + 23d)",
                            "proposed_value": "900",
                        },
                    }
                ),
                input_tokens=300,
                output_tokens=120,
                total_tokens=420,
            )

        async def close(self):
            return None

    openai = StubO()
    app = create_app(Settings(environment="test"))
    app.dependency_overrides[provide_gemini_provider] = lambda: StubG()
    app.dependency_overrides[provide_openai_provider] = lambda: openai

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/api/v1/solve",
            files={"file": ("page.png", _png_bytes(), "image/png")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert openai.calls == 1  # q10 stopped early; q11 still solved!
    by_num = {q["question_number"]: q for q in body["questions"]}
    assert by_num["10"]["status"] == "needs_review"
    assert by_num["10"]["stopped_early"] is True
    assert by_num["11"]["status"] == "completed"
    assert by_num["11"]["verification"]["status"] == "VERIFIED"
    assert by_num["11"]["governance"]["decision"] == "PASS"
    assert body["extraction"]["usage"]["thought_tokens"] == 7050
    assert body["extraction"]["usage"]["total_tokens"] == 9515
    assert body["usage"]["total_tokens"] == 9935  # 9515 + 420 (no double counting)


async def test_gemini_provider_captures_thought_and_cached_tokens(monkeypatch) -> None:
    class FakePart:
        @staticmethod
        def from_bytes(*, data: bytes, mime_type: str):
            return {"data_len": len(data), "mime_type": mime_type}

    class FakeConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    fake_types = pytypes.ModuleType("google.genai.types")
    fake_types.Part = FakePart
    fake_types.GenerateContentConfig = FakeConfig
    fake_genai = pytypes.ModuleType("google.genai")
    fake_genai.types = fake_types
    fake_google = pytypes.ModuleType("google")
    fake_google.genai = fake_genai
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", fake_types)

    raw = SimpleNamespace(
        text='{"question_text": "2+2?"}',
        usage_metadata=SimpleNamespace(
            prompt_token_count=1514,
            candidates_token_count=951,
            thoughts_token_count=7050,
            cached_content_token_count=0,
            total_token_count=9515,
        ),
    )
    client = SimpleNamespace(
        aio=SimpleNamespace(models=SimpleNamespace(generate_content=AsyncMock(return_value=raw)))
    )
    provider = GoogleGenAIGeminiProvider(api_key="test-key", client=client)
    resp = await provider.extract_question(image_bytes=b"img", mime_type="image/png")
    assert resp.input_tokens == 1514
    assert resp.output_tokens == 951
    assert resp.total_tokens == 9515
    assert resp.metadata["thought_tokens"] == 7050
    assert resp.metadata["cached_tokens"] == 0
