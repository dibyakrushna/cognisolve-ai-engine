"""Stage B3: Process-isolated symbolic verification worker with hard kill timeouts.

Platform & lifecycle notes:
- Uses `multiprocessing.get_context("spawn")` for cross-platform safety (Windows & POSIX).
- Each verification call runs inside an isolated child process with a closed,
  JSON-only IPC channel (`Pipe(duplex=False)`). No arbitrary SymPy objects, pickles,
  or callables are sent across the process boundary.
- On wall-clock timeout, the parent calls `process.terminate()`, waits briefly, and
  escalates to `process.kill()` so runaway SymPy work is actually terminated rather
  than lingering in a background thread.
- Concurrency is bounded via an `asyncio.Semaphore(max_concurrency)`.
- Never logs source text, question contents, image bytes, or API credentials.
"""

import asyncio
import functools
import json
import multiprocessing
from multiprocessing.connection import Connection
import threading
from time import perf_counter
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.logging import get_logger
from app.verification.ir import (
    ExtractedTargetSpec,
    QuestionVerificationStatus,
    VerificationIR,
)
from app.verification.provenance import IRVerificationReport, verify_ir
from app.verification.schemas import (
    VerificationMethod,
    VerificationRequest,
    VerificationResult,
    VerificationStatus,
)
from app.verification.source_catalog import SourceCatalog
from app.verification.sympy_verifier import verify_math_claim

logger = get_logger(__name__)

DEFAULT_WORKER_TIMEOUT_SECONDS = 3.0
DEFAULT_MAX_CONCURRENCY = 2
MAX_WORKER_PAYLOAD_BYTES = 32_768
TERMINATE_GRACE_SECONDS = 0.5


class WorkerExecutionMeta(BaseModel):
    """Non-sensitive execution metadata for telemetry and testing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    execution_ms: float = Field(..., ge=0.0)
    timed_out: bool = False
    terminated: bool = False
    worker_pid: int | None = None
    exit_code: int | None = None
    error_code: str | None = None


class WorkerIRResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    report: IRVerificationReport
    meta: WorkerExecutionMeta


class WorkerLegacyResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    result: VerificationResult
    meta: WorkerExecutionMeta


def _worker_entry(
    payload_json: str,
    send_conn: Connection,
) -> None:
    """Isolated child-process entry point executing only whitelisted JSON operations."""
    try:
        envelope = json.loads(payload_json)
        if not isinstance(envelope, dict):
            raise ValueError("Worker envelope must be a JSON object.")
        op: str = envelope["op"]

        if op == "verify_ir":
            ir = VerificationIR.model_validate(envelope["ir"])
            catalog = SourceCatalog.model_validate(envelope["catalog"])
            target_raw = envelope.get("target_spec")
            target_spec = (
                ExtractedTargetSpec.model_validate(target_raw)
                if target_raw is not None
                else None
            )
            run_id = envelope.get("run_id")
            report = verify_ir(ir, catalog, target_spec=target_spec, run_id=run_id)
            out_json = json.dumps({"ok": True, "data": report.model_dump(mode="json")})
        elif op == "verify_legacy":
            req = VerificationRequest.model_validate(envelope["request"])
            res = verify_math_claim(req)
            out_json = json.dumps({"ok": True, "data": res.model_dump(mode="json")})
        else:
            out_json = json.dumps({"ok": False, "error_code": "unsupported_op"})

        send_conn.send(out_json)
    except Exception as exc:
        try:
            send_conn.send(
                json.dumps(
                    {
                        "ok": False,
                        "error_code": f"worker_exception:{type(exc).__name__}",
                    }
                )
            )
        except Exception:
            pass
    finally:
        send_conn.close()


def _execute_in_spawned_process(
    payload: dict[str, Any],
    *,
    timeout_seconds: float,
    target_fn: Any = _worker_entry,
    cancel_event: threading.Event | None = None,
) -> tuple[dict[str, Any] | None, WorkerExecutionMeta]:
    """Run JSON payload in a fresh spawned process with hard terminate/kill timeout."""
    t0 = perf_counter()
    try:
        payload_json = json.dumps(payload, separators=(",", ":"))
    except Exception:
        return None, WorkerExecutionMeta(
            execution_ms=round((perf_counter() - t0) * 1000.0, 2),
            error_code="payload_serialization_failed",
        )

    if len(payload_json.encode("utf-8")) > MAX_WORKER_PAYLOAD_BYTES:
        return None, WorkerExecutionMeta(
            execution_ms=round((perf_counter() - t0) * 1000.0, 2),
            error_code="payload_too_large",
        )

    ctx = multiprocessing.get_context("spawn")
    recv_conn, send_conn = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=target_fn, args=(payload_json, send_conn), daemon=True)
    terminated = False
    timed_out = False
    error_code: str | None = None
    response: dict[str, Any] | None = None
    pid: int | None = None
    exit_code: int | None = None

    try:
        proc.start()
        pid = proc.pid
        send_conn.close()

        deadline = perf_counter() + timeout_seconds
        got_data = False
        cancelled = False
        while True:
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            remaining = deadline - perf_counter()
            if remaining <= 0:
                break
            if recv_conn.poll(min(0.05, remaining)):
                got_data = True
                break
            if not proc.is_alive():
                # One final non-blocking poll in case data arrived right before exit.
                got_data = recv_conn.poll(0)
                break

        if cancelled:
            error_code = "verification_cancelled"
            if proc.is_alive():
                proc.terminate()
                terminated = True
                proc.join(timeout=TERMINATE_GRACE_SECONDS)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=TERMINATE_GRACE_SECONDS)
        elif got_data:
            try:
                raw_msg = recv_conn.recv()
            except EOFError:
                raw_msg = None
                error_code = "worker_crashed"
            if raw_msg is not None:
                if not isinstance(raw_msg, str):
                    error_code = "malformed_worker_response"
                else:
                    try:
                        parsed = json.loads(raw_msg)
                        if not isinstance(parsed, dict) or "ok" not in parsed:
                            error_code = "malformed_worker_response"
                        elif not parsed.get("ok"):
                            error_code = str(parsed.get("error_code") or "worker_error")
                        else:
                            response = parsed
                    except json.JSONDecodeError:
                        error_code = "malformed_worker_response"
            # Allow the child process to finish interpreter shutdown cleanly.
            proc.join(timeout=1.5)
        elif not proc.is_alive():
            error_code = "worker_crashed"
        else:
            timed_out = True
            error_code = "verification_timeout"
            if proc.is_alive():
                proc.terminate()
                terminated = True
                proc.join(timeout=TERMINATE_GRACE_SECONDS)
            if proc.is_alive():
                proc.kill()
                proc.join(timeout=TERMINATE_GRACE_SECONDS)
    finally:
        try:
            recv_conn.close()
        except Exception:
            pass
        try:
            send_conn.close()
        except Exception:
            pass
        if proc.is_alive():
            proc.terminate()
            terminated = True
            proc.join(timeout=TERMINATE_GRACE_SECONDS)
        if proc.is_alive():
            proc.kill()
            proc.join(timeout=TERMINATE_GRACE_SECONDS)
        if proc.pid is not None:
            exit_code = proc.exitcode
            proc.close()

    if response is None and error_code is None:
        error_code = "worker_crashed"

    elapsed = round((perf_counter() - t0) * 1000.0, 2)
    return response, WorkerExecutionMeta(
        execution_ms=elapsed,
        timed_out=timed_out,
        terminated=terminated,
        worker_pid=pid,
        exit_code=exit_code,
        error_code=error_code,
    )


class IsolatedVerificationWorker:
    """Bounded async facade over process-isolated symbolic verification.

    Cancellation & semaphore invariant:
    - Each acquired semaphore permit is released ONLY inside the executor future's
      done-callback after `_execute_in_spawned_process()` has fully terminated,
      joined, and closed the child process and pipe endpoints.
    - Cancelling an awaiting coroutine immediately signals `cancel_event` so the
      execution loop terminates the child process promptly without releasing the
      permit early.
    """

    def __init__(
        self,
        *,
        timeout_seconds: float = DEFAULT_WORKER_TIMEOUT_SECONDS,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        target_fn: Any = _worker_entry,
    ) -> None:
        self._timeout_seconds = max(0.05, timeout_seconds)
        self._max_concurrency = max(1, max_concurrency)
        self._semaphore = asyncio.Semaphore(self._max_concurrency)
        self._target_fn = target_fn
        self._active_futures: set[asyncio.Future[Any]] = set()
        self._active_cancel_events: set[threading.Event] = set()
        self._in_flight: int = 0
        self._closed: bool = False

    @property
    def timeout_seconds(self) -> float:
        return self._timeout_seconds

    @property
    def max_concurrency(self) -> int:
        return self._max_concurrency

    @property
    def in_flight(self) -> int:
        return self._in_flight

    async def aclose(self) -> None:
        """Signal any in-flight workers to cancel and wait for clean process shutdown."""
        self._closed = True
        for ev in list(self._active_cancel_events):
            ev.set()
        pending = list(self._active_futures)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def _run_isolated(
        self,
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, WorkerExecutionMeta]:
        if self._closed:
            return None, WorkerExecutionMeta(
                execution_ms=0.0,
                error_code="worker_closed",
            )
        await self._semaphore.acquire()
        loop = asyncio.get_running_loop()
        cancel_event = threading.Event()
        self._in_flight += 1
        self._active_cancel_events.add(cancel_event)

        fn = functools.partial(
            _execute_in_spawned_process,
            payload,
            timeout_seconds=self._timeout_seconds,
            target_fn=self._target_fn,
            cancel_event=cancel_event,
        )
        try:
            future = loop.run_in_executor(None, fn)
        except Exception:
            self._active_cancel_events.discard(cancel_event)
            self._in_flight = max(0, self._in_flight - 1)
            self._semaphore.release()
            raise

        self._active_futures.add(future)
        released = False

        def _release_once(_fut: asyncio.Future[Any]) -> None:
            nonlocal released
            if released:
                return
            released = True
            self._active_futures.discard(_fut)
            self._active_cancel_events.discard(cancel_event)
            self._in_flight = max(0, self._in_flight - 1)
            self._semaphore.release()

        future.add_done_callback(_release_once)
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            cancel_event.set()
            raise

    async def verify_ir_isolated(
        self,
        ir: VerificationIR,
        catalog: SourceCatalog,
        *,
        target_spec: ExtractedTargetSpec | None = None,
        run_id: str | None = None,
        request_id: str | None = None,
    ) -> WorkerIRResult:
        """Execute Stage B2 verify_ir() inside a terminated-on-timeout child process."""
        payload: dict[str, Any] = {
            "op": "verify_ir",
            "ir": ir.model_dump(mode="json"),
            "catalog": catalog.model_dump(mode="json"),
            "target_spec": target_spec.model_dump(mode="json") if target_spec else None,
            "run_id": run_id or request_id,
        }
        response, meta = await self._run_isolated(payload)

        if response is not None:
            try:
                report = IRVerificationReport.model_validate(response["data"])
                logger.info(
                    "Isolated IR verification completed",
                    extra={
                        "request_id": request_id or report.run_id,
                        "verification_method": "ir_provenance",
                        "verification_outcome": report.question_status.value,
                        "claim_count": len(report.claim_results),
                        "worker_duration_ms": meta.execution_ms,
                        "timed_out": meta.timed_out,
                    },
                )
                return WorkerIRResult(report=report, meta=meta)
            except Exception:
                meta = meta.model_copy(update={"error_code": "malformed_worker_response"})

        logger.warning(
            "Isolated IR verification did not complete cleanly",
            extra={
                "request_id": request_id,
                "error_code": meta.error_code,
                "timed_out": meta.timed_out,
                "terminated": meta.terminated,
                "worker_duration_ms": meta.execution_ms,
            },
        )
        fallback = IRVerificationReport(
            run_id=run_id or request_id or "worker-error",
            question_status=QuestionVerificationStatus.UNVERIFIABLE,
            reason=f"Isolated verification failed safely ({meta.error_code or 'unknown'}).",
        )
        return WorkerIRResult(report=fallback, meta=meta)

    async def verify_legacy_isolated(
        self,
        request: VerificationRequest,
    ) -> WorkerLegacyResult:
        """Execute legacy verify_math_claim() inside a terminated-on-timeout child process."""
        payload: dict[str, Any] = {
            "op": "verify_legacy",
            "request": request.model_dump(mode="json"),
        }
        response, meta = await self._run_isolated(payload)

        if response is not None:
            try:
                result = VerificationResult.model_validate(response["data"])
                return WorkerLegacyResult(result=result, meta=meta)
            except Exception:
                meta = meta.model_copy(update={"error_code": "malformed_worker_response"})

        fallback = VerificationResult(
            request_id=request.request_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.NONE,
            reason=f"Isolated verification failed safely ({meta.error_code or 'unknown'}).",
            proposed_answer=request.proposed_answer,
            details={"applicable": True, "error_code": meta.error_code or "worker_error"},
        )
        return WorkerLegacyResult(result=fallback, meta=meta)
