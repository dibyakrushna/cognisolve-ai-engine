"""P5-1 tests: Langfuse lifecycle, DI reuse, async safety, error isolation, and token usage."""

from io import BytesIO
import json
import sys
import threading
import types as pytypes

from fastapi import Request
from PIL import Image

from app.api.dependencies import provide_langfuse_hook
from app.core.config import Settings
from app.extraction.service import ExtractionService
from app.main import create_app, lifespan
from app.observability import LangfuseAdapter, NoOpLangfuseHook, TokenUsage, TraceContext
from app.orchestration import SolveOrchestrationService
from app.providers.base import ProviderHealth, ProviderRequest, ProviderResponse
from app.providers.gemini import GeminiProvider
from app.providers.openai import OpenAIProvider
from app.reasoning.service import ReasoningService


def _png_bytes() -> bytes:
    buf = BytesIO()
    Image.new("RGB", (128, 128), color="white").save(buf, format="PNG")
    return buf.getvalue()


class _FakeLangfuseClient:
    def __init__(self) -> None:
        self.trace_calls: list[dict] = []
        self.trace_thread_ids: list[int] = []
        self.flush_calls = 0
        self.flush_thread_ids: list[int] = []
        self.shutdown_calls = 0
        self.shutdown_thread_ids: list[int] = []

    def trace(self, **kwargs) -> None:
        self.trace_thread_ids.append(threading.get_ident())
        self.trace_calls.append(kwargs)

    def flush(self) -> None:
        self.flush_thread_ids.append(threading.get_ident())
        self.flush_calls += 1

    def shutdown(self) -> None:
        self.shutdown_thread_ids.append(threading.get_ident())
        self.shutdown_calls += 1


class _StubGemini(GeminiProvider):
    def __init__(self, payload: dict, inp: int | None = 120, out: int | None = 40, tot: int | None = 160):
        self._payload = payload
        self._inp, self._out, self._tot = inp, out, tot

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="gemini", configured=True, model="gemini-2.5-pro")

    async def extract_question(self, *, image_bytes, mime_type, prompt=None, metadata=None):
        return ProviderResponse(
            provider_name="gemini",
            model="gemini-2.5-pro",
            content=json.dumps(self._payload),
            input_tokens=self._inp,
            output_tokens=self._out,
            total_tokens=self._tot,
        )

    async def close(self) -> None:
        return None


class _StubOpenAI(OpenAIProvider):
    def __init__(self, payload: dict, inp: int | None = 200, out: int | None = 80, tot: int | None = 280):
        self._payload = payload
        self._inp, self._out, self._tot = inp, out, tot

    async def health_check(self) -> ProviderHealth:
        return ProviderHealth(provider_name="openai", configured=True, model="gpt-4.1")

    async def reason(self, request: ProviderRequest) -> ProviderResponse:
        return ProviderResponse(
            provider_name="openai",
            model="gpt-4.1",
            content=json.dumps(self._payload),
            input_tokens=self._inp,
            output_tokens=self._out,
            total_tokens=self._tot,
        )

    async def close(self) -> None:
        return None


class _RecordingHook(LangfuseAdapter):
    def __init__(self, client=None, *, fail: bool = False):
        super().__init__(enabled=True, client=client or _FakeLangfuseClient())
        self.calls: list[dict] = []
        self._fail = fail

    async def record_span(self, *, context, name, usage=None, metadata=None):
        if self._fail:
            raise RuntimeError("langfuse down")
        self.calls.append({"name": name, "usage": usage, "metadata": metadata})


async def test_lifespan_initializes_once_reuses_and_flushes_idempotently(monkeypatch) -> None:
    created: list[_FakeLangfuseClient] = []

    class FakeLangfuseCtor:
        def __new__(cls, **kwargs):
            inst = _FakeLangfuseClient()
            created.append(inst)
            return inst

    fake_mod = pytypes.ModuleType("langfuse")
    fake_mod.Langfuse = FakeLangfuseCtor
    monkeypatch.setitem(sys.modules, "langfuse", fake_mod)

    settings = Settings(
        environment="test",
        langfuse_enabled=True,
        langfuse_public_key="pk-test",
        langfuse_secret_key="sk-test",
    )
    app = create_app(settings)
    fake_req = Request({"type": "http", "app": app, "headers": []})

    async with lifespan(app):
        assert len(created) == 1
        h1 = provide_langfuse_hook(fake_req)
        h2 = provide_langfuse_hook(fake_req)
        assert isinstance(h1, LangfuseAdapter)
        assert h1 is h2
        assert len(created) == 1
        adapter = h1

    assert created[0].flush_calls == 1
    assert created[0].shutdown_calls == 1
    # Idempotent repeated close must not flush/shutdown twice.
    await adapter.aclose()
    assert created[0].flush_calls == 1
    assert created[0].shutdown_calls == 1
    assert isinstance(app.state.langfuse_hook, NoOpLangfuseHook)


async def test_disabled_langfuse_uses_noop_and_does_not_init_client(monkeypatch) -> None:
    calls = 0

    class BoomLangfuse:
        def __init__(self, **kwargs):
            nonlocal calls
            calls += 1
            raise AssertionError("Should never be instantiated when disabled.")

    fake_mod = pytypes.ModuleType("langfuse")
    fake_mod.Langfuse = BoomLangfuse
    monkeypatch.setitem(sys.modules, "langfuse", fake_mod)

    app = create_app(Settings(environment="test", langfuse_enabled=False))
    fake_req = Request({"type": "http", "app": app, "headers": []})
    async with lifespan(app):
        hook = provide_langfuse_hook(fake_req)
        assert isinstance(hook, NoOpLangfuseHook)
    assert calls == 0


async def test_langfuse_init_failure_does_not_block_startup(monkeypatch) -> None:
    class FailingLangfuse:
        def __init__(self, **kwargs):
            raise RuntimeError("network error")

    fake_mod = pytypes.ModuleType("langfuse")
    fake_mod.Langfuse = FailingLangfuse
    monkeypatch.setitem(sys.modules, "langfuse", fake_mod)

    app = create_app(
        Settings(
            environment="test",
            langfuse_enabled=True,
            langfuse_public_key="pk-test",
            langfuse_secret_key="sk-test",
        )
    )
    async with lifespan(app):
        assert app.state.langfuse_hook.is_enabled() is False


async def test_sync_sdk_operations_execute_off_event_loop() -> None:
    loop_thread = threading.get_ident()
    fake_client = _FakeLangfuseClient()
    adapter = LangfuseAdapter(enabled=True, client=fake_client)

    await adapter.record_span(
        context=TraceContext(correlation_id="c-thread"),
        name="solve_completed",
        usage=TokenUsage(provider="openai", model="gpt-4.1", input_tokens=50, output_tokens=20),
        metadata={"api_key": "sk-should-redact"},
    )
    await adapter.aclose()

    assert fake_client.trace_thread_ids and fake_client.trace_thread_ids[0] != loop_thread
    assert fake_client.flush_thread_ids and fake_client.flush_thread_ids[0] != loop_thread
    assert fake_client.shutdown_thread_ids and fake_client.shutdown_thread_ids[0] != loop_thread
    assert fake_client.trace_calls[0]["metadata"]["api_key"] == "[REDACTED]"


async def test_orchestration_forwards_actual_usage_and_preserves_none() -> None:
    ext = {"question_text": "Solve 2x=4", "question_type": "numerical"}
    reas = {
        "interpreted_question": "Solve 2x=4",
        "proposed_final_answer": "2",
        "explanation": "Divide by 2.",
        "solution_status": "solved",
        "verification_metadata": {"suggested_check_type": "none"},
    }

    # Case 1: Both stages report tokens -> actual TokenUsage forwarded.
    hook_ok = _RecordingHook()
    svc_ok = SolveOrchestrationService(
        extraction_service=ExtractionService(provider=_StubGemini(ext), model_name="gemini-2.5-pro"),
        reasoning_service=ReasoningService(provider=_StubOpenAI(reas), model_name="gpt-4.1"),
        langfuse_hook=hook_ok,
    )
    await svc_ok.solve(image_bytes=_png_bytes(), request_id="lf-1")
    assert len(hook_ok.calls) == 1
    assert hook_ok.calls[0]["usage"] is not None
    assert hook_ok.calls[0]["usage"].input_tokens == 320
    assert hook_ok.calls[0]["usage"].output_tokens == 120

    # Case 2: Missing token counts -> usage stays None, never coerced to 0.
    hook_none = _RecordingHook()
    svc_none = SolveOrchestrationService(
        extraction_service=ExtractionService(
            provider=_StubGemini(ext, inp=None, out=None, tot=None), model_name="gemini-2.5-pro"
        ),
        reasoning_service=ReasoningService(
            provider=_StubOpenAI(reas, inp=200, out=None, tot=None), model_name="gpt-4.1"
        ),
        langfuse_hook=hook_none,
    )
    await svc_none.solve(image_bytes=_png_bytes(), request_id="lf-2")
    assert hook_none.calls[0]["usage"] is None
    stage_meta = hook_none.calls[0]["metadata"]["usage_by_stage"]
    assert stage_meta[0]["input_tokens"] is None
    assert stage_meta[1]["input_tokens"] == 200
    assert stage_meta[1]["output_tokens"] is None


async def test_langfuse_exception_never_breaks_solve_pipeline() -> None:
    ext = {"question_text": "Solve 2x=4", "question_type": "numerical"}
    reas = {
        "interpreted_question": "Solve 2x=4",
        "proposed_final_answer": "2",
        "explanation": "Divide by 2.",
        "solution_status": "solved",
        "verification_metadata": {"suggested_check_type": "none"},
    }
    svc = SolveOrchestrationService(
        extraction_service=ExtractionService(provider=_StubGemini(ext), model_name="gemini-2.5-pro"),
        reasoning_service=ReasoningService(provider=_StubOpenAI(reas), model_name="gpt-4.1"),
        langfuse_hook=_RecordingHook(fail=True),
    )
    resp = await svc.solve(image_bytes=_png_bytes(), request_id="lf-err")
    assert resp.status == "completed"
