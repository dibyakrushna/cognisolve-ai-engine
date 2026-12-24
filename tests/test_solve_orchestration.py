"""Comprehensive unit tests for SolveOrchestrationService."""

import asyncio
from io import BytesIO
import json

from PIL import Image

from app.core.exceptions import ProviderExecutionError, ProviderTimeoutError
from app.extraction.service import ExtractionService
from app.orchestration import SolveOrchestrationService
from app.providers.base import ProviderHealth, ProviderRequest, ProviderResponse
from app.providers.gemini import GeminiProvider
from app.providers.openai import OpenAIProvider
from app.reasoning.service import ReasoningService
from app.schemas.streaming import TERMINAL_SOLVE_EVENTS, SolveEventName
from app.verification.schemas import VerificationStatus


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (128, 128), color="white").save(buf, format="PNG")
    return buf.getvalue()


class StubGemini(GeminiProvider):
    def __init__(self, response: ProviderResponse | None = None, exc: Exception | None = None):
        self._response = response
        self._exc = exc
        self.calls = 0

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="gemini", configured=True, model="gemini-2.5-pro")

    async def extract_question(self, *, image_bytes, mime_type, prompt=None, metadata=None):
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        assert self._response is not None
        return self._response

    async def close(self) -> None:
        return None


class StubOpenAI(OpenAIProvider):
    def __init__(self, response: ProviderResponse | None = None, exc: Exception | None = None):
        self._response = response
        self._exc = exc
        self.calls = 0

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="openai", configured=True, model="gpt-4.1")

    async def reason(self, request: ProviderRequest) -> ProviderResponse:
        self.calls += 1
        if self._exc is not None:
            raise self._exc
        assert self._response is not None
        return self._response

    async def close(self) -> None:
        return None


def _ext_resp(payload: dict, inp: int | None = 120, out: int | None = 40, tot: int | None = 160):
    return ProviderResponse(
        provider_name="gemini",
        model="gemini-2.5-pro",
        content=json.dumps(payload),
        input_tokens=inp,
        output_tokens=out,
        total_tokens=tot,
        latency_ms=50.0,
    )


def _reas_resp(payload: dict, inp: int | None = 200, out: int | None = 80, tot: int | None = 280):
    return ProviderResponse(
        provider_name="openai",
        model="gpt-4.1",
        content=json.dumps(payload),
        input_tokens=inp,
        output_tokens=out,
        total_tokens=tot,
        latency_ms=100.0,
    )


def _make_service(gemini: StubGemini, openai: StubOpenAI) -> SolveOrchestrationService:
    return SolveOrchestrationService(
        extraction_service=ExtractionService(provider=gemini, model_name="gemini-2.5-pro"),
        reasoning_service=ReasoningService(provider=openai, model_name="gpt-4.1"),
    )


def _assert_sequence_and_single_terminal(events) -> None:
    assert [e.sequence for e in events] == list(range(1, len(events) + 1))
    terminals = [e for e in events if e.event in TERMINAL_SOLVE_EVENTS]
    assert len(terminals) == 1
    assert events[-1].event in TERMINAL_SOLVE_EVENTS


async def test_full_pipeline_verified_and_completed() -> None:
    gemini = StubGemini(
        _ext_resp(
            {
                "question_text": "Solve for x: 2x - 5 = 11",
                "question_type": "numerical",
                "mathematical_expressions": ["2x - 5 = 11"],
            }
        )
    )
    openai = StubOpenAI(
        _reas_resp(
            {
                "interpreted_question": "Solve 2x - 5 = 11",
                "reasoning_steps": [{"step_number": 1, "title": "Solve", "detail": "x = 8"}],
                "proposed_final_answer": "8",
                "explanation": "Add 5 and divide by 2.",
                "solution_status": "solved",
                "verification_metadata": {
                    "candidate_equation": "2*x - 5 = 11",
                    "variable": "x",
                    "proposed_value": "8",
                    "suggested_check_type": "substitution",
                },
            }
        )
    )
    service = _make_service(gemini, openai)
    events = [
        e async for e in service.stream_solve(image_bytes=_png_bytes(), request_id="solve-ok-1")
    ]
    assert [e.event for e in events] == [
        SolveEventName.STARTED,
        SolveEventName.EXTRACTION_STARTED,
        SolveEventName.EXTRACTION_COMPLETED,
        SolveEventName.REASONING_STARTED,
        SolveEventName.REASONING_COMPLETED,
        SolveEventName.VERIFICATION_STARTED,
        SolveEventName.VERIFICATION_COMPLETED,
        SolveEventName.COMPLETED,
    ]
    _assert_sequence_and_single_terminal(events)
    final = events[-1].data
    assert final["status"] == "completed"
    assert final["stopped_early"] is False
    assert final["verification"]["status"] == VerificationStatus.VERIFIED.value
    assert final["usage"]["total_input_tokens"] == 320
    assert final["usage"]["total_output_tokens"] == 120
    assert final["usage"]["total_tokens"] == 440


async def test_early_stop_on_uncertain_extraction_skips_openai() -> None:
    gemini = StubGemini(
        _ext_resp(
            {
                "question_text": "Pick the correct option.",
                "question_type": "mcq",
                "mcq_options": [],
                "has_uncertainty": True,
                "uncertainty_summary": "Options cropped out.",
            }
        )
    )
    openai = StubOpenAI(_reas_resp({"interpreted_question": "unused"}))
    service = _make_service(gemini, openai)

    events = [
        e async for e in service.stream_solve(image_bytes=_png_bytes(), request_id="solve-early-1")
    ]
    assert gemini.calls == 1
    assert openai.calls == 0
    _assert_sequence_and_single_terminal(events)
    assert events[-1].event == SolveEventName.NEEDS_REVIEW
    final = events[-1].data
    assert final["stopped_early"] is True
    assert final["reasoning"] is None
    assert final["verification"] is None
    assert final["usage"]["reasoning"] is None
    assert final["usage"]["total_tokens"] == 160


async def test_early_stop_on_empty_question_skips_openai() -> None:
    gemini = StubGemini(_ext_resp({"question_text": "   ", "question_type": "unknown"}))
    openai = StubOpenAI(_reas_resp({"interpreted_question": "unused"}))
    service = _make_service(gemini, openai)

    resp = await service.solve(image_bytes=_png_bytes(), request_id="solve-empty-1")
    assert openai.calls == 0
    assert resp.stopped_early is True
    assert resp.status == "needs_review"
    assert resp.reasoning is None
    assert resp.verification is None


async def test_incorrect_verification_routes_to_needs_review() -> None:
    gemini = StubGemini(
        _ext_resp({"question_text": "Solve 2x - 5 = 11", "question_type": "numerical"})
    )
    openai = StubOpenAI(
        _reas_resp(
            {
                "interpreted_question": "Solve 2x - 5 = 11",
                "proposed_final_answer": "99",
                "explanation": "Wrong answer.",
                "solution_status": "solved",
                "verification_metadata": {
                    "candidate_equation": "2*x - 5 = 11",
                    "variable": "x",
                    "proposed_value": "99",
                    "suggested_check_type": "substitution",
                },
            }
        )
    )
    service = _make_service(gemini, openai)
    resp = await service.solve(image_bytes=_png_bytes(), request_id="solve-bad-1")
    assert resp.status == "needs_review"
    assert resp.verification is not None
    assert resp.verification.status == VerificationStatus.INCORRECT
    assert any("INCORRECT" in r for r in resp.review_reasons)


async def test_unverifiable_solution_preserves_answer_and_completes() -> None:
    gemini = StubGemini(
        _ext_resp({"question_text": "Explain photosynthesis.", "question_type": "short_answer"})
    )
    openai = StubOpenAI(
        _reas_resp(
            {
                "interpreted_question": "Explain photosynthesis.",
                "proposed_final_answer": "Plants convert light energy into chemical energy.",
                "explanation": "Chlorophyll absorbs light.",
                "solution_status": "solved",
                "verification_metadata": {"suggested_check_type": "none"},
            }
        )
    )
    service = _make_service(gemini, openai)
    resp = await service.solve(image_bytes=_png_bytes(), request_id="solve-unv-1")
    assert resp.status == "completed"
    assert resp.verification is not None
    assert resp.verification.status == VerificationStatus.UNVERIFIABLE
    assert resp.reasoning is not None
    assert "chemical energy" in (resp.reasoning.reasoning.proposed_final_answer or "")


async def test_extraction_failure_stops_before_openai() -> None:
    gemini = StubGemini(exc=ProviderTimeoutError("gemini", 10.0))
    openai = StubOpenAI(_reas_resp({"interpreted_question": "unused"}))
    service = _make_service(gemini, openai)

    events = [e async for e in service.stream_solve(image_bytes=_png_bytes(), request_id="err-ext")]
    assert openai.calls == 0
    _assert_sequence_and_single_terminal(events)
    assert events[-1].event == SolveEventName.ERROR
    assert events[-1].data["stage"] == "extraction"
    assert events[-1].data["error_code"] == "PROVIDER_TIMEOUT"


async def test_reasoning_failure_emits_error_terminal_event() -> None:
    gemini = StubGemini(_ext_resp({"question_text": "Solve 1+1", "question_type": "numerical"}))
    openai = StubOpenAI(exc=ProviderExecutionError("openai", "Upstream 502."))
    service = _make_service(gemini, openai)

    events = [e async for e in service.stream_solve(image_bytes=_png_bytes(), request_id="err-reas")]
    _assert_sequence_and_single_terminal(events)
    assert events[-1].event == SolveEventName.ERROR
    assert events[-1].data["stage"] == "reasoning"


async def test_client_disconnect_stops_work_without_emitting_after_disconnect() -> None:
    gemini = StubGemini(_ext_resp({"question_text": "Solve 1+1", "question_type": "numerical"}))
    openai = StubOpenAI(_reas_resp({"interpreted_question": "unused"}))
    service = _make_service(gemini, openai)

    checks = 0

    async def disconnected_after_extraction() -> bool:
        nonlocal checks
        checks += 1
        return checks >= 2

    events = [
        e
        async for e in service.stream_solve(
            image_bytes=_png_bytes(),
            request_id="disc-1",
            is_disconnected=disconnected_after_extraction,
        )
    ]
    assert openai.calls == 0
    assert events[-1].event != SolveEventName.COMPLETED


async def test_cancelled_error_emits_cancelled_while_connected() -> None:
    gemini = StubGemini(exc=asyncio.CancelledError())
    openai = StubOpenAI(_reas_resp({"interpreted_question": "unused"}))
    service = _make_service(gemini, openai)

    events = [
        e async for e in service.stream_solve(image_bytes=_png_bytes(), request_id="cancel-1")
    ]
    _assert_sequence_and_single_terminal(events)
    assert events[-1].event == SolveEventName.CANCELLED
