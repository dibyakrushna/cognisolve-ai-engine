"""P5-3 tests: failure-path telemetry, timeout detection, stage attribution, and isolation."""

import asyncio
from io import BytesIO
import json

from PIL import Image
import pytest

from app.core.exceptions import (
    ProviderExecutionError,
    ProviderNotConfiguredError,
    ProviderTimeoutError,
)
from app.extraction.service import ExtractionService
from app.observability import LangfuseAdapter
from app.orchestration import SolveOrchestrationService
from app.providers.base import ProviderHealth, ProviderRequest, ProviderResponse
from app.providers.gemini import GeminiProvider
from app.providers.openai import OpenAIProvider
from app.reasoning.service import ReasoningService
from app.schemas.streaming import TERMINAL_SOLVE_EVENTS, SolveEventName


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (128, 128), color="white").save(buf, format="PNG")
    return buf.getvalue()


class _StubGemini(GeminiProvider):
    def __init__(self, payload: dict | None = None, exc: Exception | None = None):
        self._payload = payload
        self._exc = exc

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="gemini", configured=True, model="gemini-2.5-pro")

    async def extract_question(self, *, image_bytes, mime_type, prompt=None, metadata=None):
        if self._exc is not None:
            raise self._exc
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
    def __init__(self, payload: dict | None = None, exc: Exception | None = None):
        self._payload = payload
        self._exc = exc

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="openai", configured=True, model="gpt-4.1")

    async def reason(self, request: ProviderRequest) -> ProviderResponse:
        if self._exc is not None:
            raise self._exc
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


class _RecordingHook(LangfuseAdapter):
    def __init__(self, *, fail: bool = False):
        super().__init__(enabled=True, client=object())
        self.calls: list[dict] = []
        self._fail = fail

    async def record_span(self, *, context, name, usage=None, metadata=None):
        if self._fail:
            raise RuntimeError("langfuse error during failure reporting")
        self.calls.append(
            {
                "name": name,
                "correlation_id": context.correlation_id,
                "metadata": metadata or {},
            }
        )


def _ok_ext() -> dict:
    return {"question_text": "Solve 2x=4", "question_type": "numerical"}


def _ok_reas() -> dict:
    return {
        "interpreted_question": "Solve 2x=4",
        "proposed_final_answer": "2",
        "explanation": "Divide by 2.",
        "solution_status": "solved",
        "verification_metadata": {"suggested_check_type": "none"},
    }


async def test_gemini_timeout_populates_failure_telemetry_and_stage() -> None:
    hook = _RecordingHook()
    svc = SolveOrchestrationService(
        extraction_service=ExtractionService(
            provider=_StubGemini(exc=ProviderTimeoutError("gemini", 10.0)),
            model_name="gemini-2.5-pro",
        ),
        reasoning_service=ReasoningService(provider=_StubOpenAI(_ok_reas()), model_name="gpt-4.1"),
        langfuse_hook=hook,
    )
    events = [e async for e in svc.stream_solve(image_bytes=_png_bytes(), request_id="t-gem")]
    assert events[-1].event == SolveEventName.ERROR
    assert events[-1].data["stage"] == "extraction"
    assert events[-1].data["error_code"] == "PROVIDER_TIMEOUT"
    assert len([e for e in events if e.event in TERMINAL_SOLVE_EVENTS]) == 1

    assert len(hook.calls) == 1
    assert hook.calls[0]["name"] == "solve_failed"
    assert hook.calls[0]["correlation_id"] == "t-gem"
    assert hook.calls[0]["metadata"]["error_code"] == "PROVIDER_TIMEOUT"
    assert hook.calls[0]["metadata"]["timeout_occurred"] is True


async def test_openai_timeout_populates_failure_telemetry_and_stage() -> None:
    hook = _RecordingHook()
    svc = SolveOrchestrationService(
        extraction_service=ExtractionService(provider=_StubGemini(_ok_ext()), model_name="gemini-2.5-pro"),
        reasoning_service=ReasoningService(
            provider=_StubOpenAI(exc=ProviderTimeoutError("openai", 15.0)), model_name="gpt-4.1"
        ),
        langfuse_hook=hook,
    )
    events = [e async for e in svc.stream_solve(image_bytes=_png_bytes(), request_id="t-oai")]
    assert events[-1].event == SolveEventName.ERROR
    assert events[-1].data["stage"] == "reasoning"
    assert events[-1].data["error_code"] == "PROVIDER_TIMEOUT"
    assert len(hook.calls) == 1
    assert hook.calls[0]["metadata"]["timeout_occurred"] is True


async def test_non_timeout_app_error_sets_timeout_occurred_false() -> None:
    hook = _RecordingHook()
    svc = SolveOrchestrationService(
        extraction_service=ExtractionService(
            provider=_StubGemini(exc=ProviderExecutionError("gemini", "upstream 502")),
            model_name="gemini-2.5-pro",
        ),
        reasoning_service=ReasoningService(provider=_StubOpenAI(_ok_reas()), model_name="gpt-4.1"),
        langfuse_hook=hook,
    )
    events = [e async for e in svc.stream_solve(image_bytes=_png_bytes(), request_id="e-502")]
    assert events[-1].data["error_code"] == "PROVIDER_ERROR"
    assert hook.calls[0]["metadata"]["error_code"] == "PROVIDER_ERROR"
    assert "timeout_occurred" not in hook.calls[0]["metadata"]


async def test_unexpected_exception_classified_safely_without_leaking_secret() -> None:
    hook = _RecordingHook()
    svc = SolveOrchestrationService(
        extraction_service=ExtractionService(
            provider=_StubGemini(exc=RuntimeError("boom sk-supersecretkey123456789")),
            model_name="gemini-2.5-pro",
        ),
        reasoning_service=ReasoningService(provider=_StubOpenAI(_ok_reas()), model_name="gpt-4.1"),
        langfuse_hook=hook,
    )
    events = [e async for e in svc.stream_solve(image_bytes=_png_bytes(), request_id="e-unexp")]
    assert events[-1].event == SolveEventName.ERROR
    assert events[-1].data["error_code"] == "INTERNAL_ERROR"
    assert "sk-supersecretkey123456789" not in json.dumps(events[-1].data)
    assert hook.calls[0]["metadata"]["error_code"] == "INTERNAL_ERROR"


async def test_langfuse_failure_does_not_mask_original_pipeline_exception() -> None:
    svc = SolveOrchestrationService(
        extraction_service=ExtractionService(
            provider=_StubGemini(exc=ProviderNotConfiguredError("gemini")),
            model_name="gemini-2.5-pro",
        ),
        reasoning_service=ReasoningService(provider=_StubOpenAI(_ok_reas()), model_name="gpt-4.1"),
        langfuse_hook=_RecordingHook(fail=True),
    )
    with pytest.raises(ProviderNotConfiguredError):
        await svc.solve(image_bytes=_png_bytes(), request_id="mask-check")


async def test_concurrent_failures_retain_separate_correlation_ids() -> None:
    hook = _RecordingHook()
    svc = SolveOrchestrationService(
        extraction_service=ExtractionService(
            provider=_StubGemini(exc=ProviderTimeoutError("gemini", 1.0)),
            model_name="gemini-2.5-pro",
        ),
        reasoning_service=ReasoningService(provider=_StubOpenAI(_ok_reas()), model_name="gpt-4.1"),
        langfuse_hook=hook,
    )
    await asyncio.gather(
        svc.solve(image_bytes=_png_bytes(), request_id="c-1"),
        svc.solve(image_bytes=_png_bytes(), request_id="c-2"),
        return_exceptions=True,
    )
    corr_ids = {c["correlation_id"] for c in hook.calls}
    assert corr_ids == {"c-1", "c-2"}
    assert len(hook.calls) == 2
