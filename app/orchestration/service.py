"""Stateless async orchestration coordinating extraction, reasoning, and verification."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from time import perf_counter
from typing import Any
from uuid import uuid4

from app.core.exceptions import AppError, ProviderTimeoutError
from app.core.logging import get_logger, sanitize_mapping
from app.extraction.schemas import ExtractionResponse
from app.extraction.service import ExtractionService
from app.governance.audit import AuditExporter
from app.governance.guardrails import is_verification_applicable
from app.governance.interfaces import PolicyEngine
from app.governance.schemas import AuditDecision, GovernanceDecision
from app.observability.context import TraceContext, get_correlation_id, trace_scope
from app.observability.cost import ConfiguredCostTracker
from app.observability.langfuse_hook import LangfuseTracingHook
from app.observability.metrics import CostEstimate, TokenUsage
from app.observability.telemetry import PipelineTelemetry, StageTelemetry
from app.orchestration.schemas import SolveResponse, SolveUsageSummary
from app.reasoning.schemas import ReasoningResponse, SolutionStatus
from app.reasoning.service import ReasoningService
from app.schemas.streaming import SolveEventName, SolveStreamEvent
from app.verification.ir import (
    FiniteCompleteSolution,
    QuestionVerificationStatus,
    VerificationIR,
)
from app.verification.provenance import (
    IRVerificationReport,
    verify_ir,
)
from app.verification.schemas import (
    VerificationMethod,
    VerificationRequest,
    VerificationResult,
    VerificationStatus,
)
from app.verification.source_catalog import build_source_catalog
from app.verification.sympy_verifier import verify_math_claim
from app.verification.worker import IsolatedVerificationWorker

logger = get_logger(__name__)

DisconnectCheck = Callable[[], Awaitable[bool]]
VerifierFn = Callable[[VerificationRequest], VerificationResult]


def _sum_optional(*values: int | None) -> int | None:
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def _build_usage_summary(
    extraction: ExtractionResponse | None,
    reasoning: ReasoningResponse | None,
) -> SolveUsageSummary:
    ext_usage = extraction.usage if extraction else None
    reas_usage = reasoning.usage if reasoning else None
    return SolveUsageSummary(
        extraction=ext_usage,
        reasoning=reas_usage,
        total_input_tokens=_sum_optional(
            ext_usage.input_tokens if ext_usage else None,
            reas_usage.input_tokens if reas_usage else None,
        ),
        total_output_tokens=_sum_optional(
            ext_usage.output_tokens if ext_usage else None,
            reas_usage.output_tokens if reas_usage else None,
        ),
        total_tokens=_sum_optional(
            ext_usage.total_tokens if ext_usage else None,
            reas_usage.total_tokens if reas_usage else None,
        ),
    )


def _extraction_review_reasons(extraction: ExtractionResponse) -> list[str]:
    reasons: list[str] = []
    if not extraction.extraction.question_text.strip():
        reasons.append("Extracted question text is empty.")
    if not extraction.validation.is_valid:
        reasons.append("Extraction failed deterministic validation.")
    for issue in extraction.validation.issues:
        if issue.severity in ("error", "warning"):
            reasons.append(issue.message)
    if extraction.uncertainty.has_uncertainty and extraction.uncertainty.summary:
        if extraction.uncertainty.summary not in reasons:
            reasons.append(extraction.uncertainty.summary)
    if not reasons:
        reasons.append("Extraction flagged as needs_review.")
    return reasons


def _build_verification_request(
    reasoning: ReasoningResponse,
    request_id: str,
) -> VerificationRequest | None:
    """Construct a VerificationRequest strictly from explicit model hints (no inference)."""
    hints = reasoning.reasoning.verification_metadata
    check_type = hints.suggested_check_type
    if check_type == "none":
        return None

    proposed = hints.proposed_value or reasoning.reasoning.proposed_final_answer
    if not proposed or not proposed.strip():
        return None

    if check_type == "progression":
        terms = list(hints.sequence_terms)
        if len(terms) < 3 and hints.candidate_expression and "," in hints.candidate_expression:
            terms = [t.strip() for t in hints.candidate_expression.split(",") if t.strip()]
        if len(terms) < 3:
            return None
        return VerificationRequest(
            check_type="progression",
            sequence_terms=terms,
            equations=list(hints.equations),
            substitutions=dict(hints.substitutions),
            positive_symbols=list(hints.positive_symbols),
            proposed_answer=proposed.strip(),
            request_id=request_id,
        )

    # Drop trivial identity mappings (e.g., {"p": "p", "q": "q"}) that add no information.
    clean_subs = {
        k.strip(): v.strip()
        for k, v in hints.substitutions.items()
        if k.strip() and v.strip() and k.strip() != v.strip()
    }

    if check_type == "multi_equation":
        eq_list = list(hints.equations)
        if not eq_list and hints.candidate_equation:
            eq_list = [p.strip() for p in hints.candidate_equation.split(";") if p.strip()]
        if not eq_list:
            return None
        target = hints.target_expression or (
            hints.candidate_expression
            if hints.candidate_expression and "=" not in hints.candidate_expression
            else None
        )
        return VerificationRequest(
            check_type="multi_equation",
            equations=eq_list,
            substitutions=clean_subs,
            target_expression=target,
            positive_symbols=list(hints.positive_symbols),
            proposed_answer=proposed.strip(),
            request_id=request_id,
        )

    if check_type == "substitution":
        # Q13 repair: if equations are present and the model placed a bare expression
        # (no '=') into candidate_equation / candidate_expression / target_expression,
        # route to constrained multi_equation evaluation instead of equation-only substitution.
        if hints.equations:
            expr_target = (
                hints.target_expression
                or (
                    hints.candidate_expression
                    if hints.candidate_expression and "=" not in hints.candidate_expression
                    else None
                )
                or (
                    hints.candidate_equation
                    if hints.candidate_equation and "=" not in hints.candidate_equation
                    else None
                )
            )
            if expr_target:
                return VerificationRequest(
                    check_type="multi_equation",
                    equations=list(hints.equations),
                    substitutions=clean_subs,
                    target_expression=expr_target.strip(),
                    positive_symbols=list(hints.positive_symbols),
                    proposed_answer=proposed.strip(),
                    request_id=request_id,
                )

            # Q11 repair: if variable is a LaTeX subscript label (e.g. "S_{24}") defined by
            # candidate_equation = "S_{24} = <expr>", evaluate <expr> under the original equations
            # without adding S_{24} to the allowed symbol set.
            if (
                hints.variable
                and ("{" in hints.variable or "}" in hints.variable)
                and hints.candidate_equation
                and "=" in hints.candidate_equation
            ):
                parts = hints.candidate_equation.split("=")
                if len(parts) == 2 and parts[0].strip() == hints.variable.strip():
                    return VerificationRequest(
                        check_type="multi_equation",
                        equations=list(hints.equations),
                        substitutions=clean_subs,
                        target_expression=parts[1].strip(),
                        positive_symbols=list(hints.positive_symbols),
                        proposed_answer=proposed.strip(),
                        request_id=request_id,
                    )

        if not hints.candidate_equation or not hints.variable:
            return None
        if "=" not in hints.candidate_equation:
            return None
        return VerificationRequest(
            check_type="substitution",
            equation=hints.candidate_equation,
            variable=hints.variable,
            substitutions=clean_subs,
            positive_symbols=list(hints.positive_symbols),
            proposed_answer=proposed.strip(),
            request_id=request_id,
        )

    if not hints.candidate_expression:
        return None
    return VerificationRequest(
        check_type=check_type,
        expression=hints.candidate_expression,
        equations=list(hints.equations),
        positive_symbols=list(hints.positive_symbols),
        proposed_answer=proposed.strip(),
        request_id=request_id,
    )


def _ir_report_to_verification_result(
    *,
    report: IRVerificationReport,
    request_id: str,
    proposed_answer: str | None,
    applicable: bool,
    worker_duration_ms: float | None = None,
    timed_out: bool = False,
    error_code: str | None = None,
) -> VerificationResult:
    """Convert Stage B2 IRVerificationReport into backward-compatible VerificationResult."""
    status_map = {
        QuestionVerificationStatus.VERIFIED: VerificationStatus.VERIFIED,
        QuestionVerificationStatus.INCORRECT: VerificationStatus.INCORRECT,
        QuestionVerificationStatus.UNVERIFIABLE: VerificationStatus.UNVERIFIABLE,
    }
    branch_count = 0
    for cr in report.claim_results:
        for fact in cr.emitted_facts:
            sol = getattr(fact, "solution", None)
            if isinstance(sol, FiniteCompleteSolution):
                branch_count = max(branch_count, len(sol.branches))

    details: dict[str, Any] = {
        "applicable": applicable,
        "provenance_mode": "ir",
        "claim_count": len(report.claim_results),
        "branch_count": branch_count,
        "timed_out": timed_out,
    }
    if worker_duration_ms is not None:
        details["worker_duration_ms"] = worker_duration_ms
    if error_code is not None:
        details["error_code"] = error_code

    # Expose Stage A coverage evidence when target was deterministically verified.
    method = VerificationMethod.SYMPY_MULTI_EQUATION
    if report.target_result is not None and report.question_status == QuestionVerificationStatus.VERIFIED:
        details["target"] = report.target_result.target_expression or "requested_target"
        details["evaluated"] = report.target_result.computed_value or proposed_answer
        details["comparison"] = "symbolic_zero"
    elif report.question_status == QuestionVerificationStatus.VERIFIED:
        details["target"] = "final_claim"
        details["evaluated"] = proposed_answer
        details["comparison"] = "symbolic_zero"

    return VerificationResult(
        request_id=request_id,
        status=status_map[report.question_status],
        method=method,
        reason=report.reason,
        proposed_answer=proposed_answer,
        details=details,
    )


async def execute_stage3_verification(
    *,
    extraction: ExtractionResponse,
    reasoning: ReasoningResponse,
    request_id: str,
    verifier: VerifierFn,
    isolated_worker: IsolatedVerificationWorker | None = None,
    verification_ir: Any | None = None,
    allow_inprocess_ir_fallback: bool = False,
) -> tuple[VerificationResult, IRVerificationReport | None, dict[str, Any]]:
    """Shared B3 verification execution path for single- and multi-question services."""
    verify_applicable = is_verification_applicable(extraction)
    raw_ir = (
        verification_ir
        if verification_ir is not None
        else getattr(reasoning.reasoning, "verification_ir", None)
    )
    meta: dict[str, Any] = {
        "applicable": verify_applicable,
        "timed_out": False,
        "error_code": None,
        "verification_method": "none",
    }

    # Never fall back to legacy PASS when the provider emitted an invalid VerificationIR.
    if raw_ir is None and getattr(reasoning, "ir_parse_status", None) == "invalid":
        meta["error_code"] = "invalid_verification_ir"
        meta["verification_method"] = "ir_invalid"
        return (
            VerificationResult(
                request_id=request_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.NONE,
                reason="Provider emitted malformed or oversized VerificationIR.",
                proposed_answer=reasoning.reasoning.proposed_final_answer,
                details={
                    "applicable": verify_applicable,
                    "error_code": "invalid_verification_ir",
                    "premise_verified": False,
                    "provenance_mode": "ir_invalid",
                },
            ),
            None,
            meta,
        )

    # Path A: Typed Stage B2 Verification IR
    if raw_ir is not None:
        try:
            ir = (
                raw_ir
                if isinstance(raw_ir, VerificationIR)
                else VerificationIR.model_validate(raw_ir)
            )
        except Exception as exc:
            meta["error_code"] = "invalid_verification_ir"
            meta["verification_method"] = "ir_invalid"
            return (
                VerificationResult(
                    request_id=request_id,
                    status=VerificationStatus.UNVERIFIABLE,
                    method=VerificationMethod.NONE,
                    reason=f"Invalid VerificationIR payload ({type(exc).__name__}).",
                    proposed_answer=reasoning.reasoning.proposed_final_answer,
                    details={
                        "applicable": verify_applicable,
                        "error_code": "invalid_verification_ir",
                        "premise_verified": False,
                        "provenance_mode": "ir_invalid",
                    },
                ),
                None,
                meta,
            )

        catalog = build_source_catalog(extraction.extraction)
        worker_ms: float | None = None
        timed_out = False
        err_code: str | None = None
        if isolated_worker is not None:
            worker_res = await isolated_worker.verify_ir_isolated(
                ir, catalog, run_id=request_id, request_id=request_id
            )
            ir_report = worker_res.report
            worker_ms = worker_res.meta.execution_ms
            timed_out = worker_res.meta.timed_out
            err_code = worker_res.meta.error_code
        elif allow_inprocess_ir_fallback:
            ir_report = await asyncio.to_thread(verify_ir, ir, catalog, run_id=request_id)
        else:
            meta["verification_method"] = "ir_provenance"
            meta["error_code"] = "worker_unavailable"
            return (
                VerificationResult(
                    request_id=request_id,
                    status=VerificationStatus.UNVERIFIABLE,
                    method=VerificationMethod.NONE,
                    reason="Isolated verification worker is unavailable.",
                    proposed_answer=reasoning.reasoning.proposed_final_answer,
                    details={
                        "applicable": verify_applicable,
                        "error_code": "worker_unavailable",
                        "premise_verified": False,
                        "provenance_mode": "ir_worker_unavailable",
                    },
                ),
                None,
                meta,
            )

        meta["verification_method"] = "ir_provenance"
        meta["timed_out"] = timed_out
        meta["error_code"] = err_code
        ver = _ir_report_to_verification_result(
            report=ir_report,
            request_id=request_id,
            proposed_answer=reasoning.reasoning.proposed_final_answer,
            applicable=verify_applicable,
            worker_duration_ms=worker_ms,
            timed_out=timed_out,
            error_code=err_code,
        )
        return ver, ir_report, meta

    # Path B: Conservative legacy compatibility path (before B4 prompts emit IR)
    verify_req = _build_verification_request(reasoning, request_id)
    if verify_req is None:
        meta["verification_method"] = "none"
        return (
            VerificationResult(
                request_id=request_id,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.NONE,
                reason=(
                    "Deterministic verification is not applicable for this question."
                    if not verify_applicable
                    else "Insufficient supported verification metadata; "
                    "deterministic check skipped."
                ),
                proposed_answer=reasoning.reasoning.proposed_final_answer,
                details={"applicable": verify_applicable, "provenance_mode": "legacy_no_ir"},
            ),
            None,
            meta,
        )

    meta["verification_method"] = verify_req.check_type
    try:
        if isolated_worker is not None and verifier is verify_math_claim:
            w_res = await isolated_worker.verify_legacy_isolated(verify_req)
            verification = w_res.result
            meta["timed_out"] = w_res.meta.timed_out
            meta["error_code"] = w_res.meta.error_code
        else:
            verification = await asyncio.to_thread(verifier, verify_req)
        updated_details = dict(verification.details)
        updated_details.setdefault("applicable", True)
        updated_details.setdefault("provenance_mode", "legacy_compatibility")
        verification = verification.model_copy(update={"details": updated_details})
    except Exception as exc:
        logger.warning(
            "Unexpected SymPy verification error treated as UNVERIFIABLE",
            extra={"request_id": request_id, "error_type": type(exc).__name__},
        )
        meta["error_code"] = f"verification_error:{type(exc).__name__}"
        verification = VerificationResult(
            request_id=request_id,
            status=VerificationStatus.UNVERIFIABLE,
            method=VerificationMethod.NONE,
            reason=f"Verification failed unexpectedly ({type(exc).__name__}).",
            proposed_answer=reasoning.reasoning.proposed_final_answer,
            details={"applicable": True, "error_code": meta["error_code"]},
        )
    return verification, None, meta


class SolveOrchestrationService:
    """Coordinates Phase 2 extraction, Phase 3 reasoning, and Phase 3 SymPy verification.

    Never imports or invokes provider SDKs directly and never duplicates
    retry/timeout logic handled inside existing services and adapters.
    """

    def __init__(
        self,
        *,
        extraction_service: ExtractionService,
        reasoning_service: ReasoningService,
        verifier: VerifierFn = verify_math_claim,
        isolated_worker: IsolatedVerificationWorker | None = None,
        policy_engine: PolicyEngine | None = None,
        audit_exporter: AuditExporter | None = None,
        langfuse_hook: LangfuseTracingHook | None = None,
        cost_tracker: ConfiguredCostTracker | None = None,
    ) -> None:
        self._extraction_service = extraction_service
        self._reasoning_service = reasoning_service
        self._verifier = verifier
        self._isolated_worker = isolated_worker
        self._policy_engine = policy_engine
        self._audit_exporter = audit_exporter
        self._langfuse_hook = langfuse_hook
        self._cost_tracker = cost_tracker

    def _estimate_stage_cost(
        self,
        *,
        provider: str,
        model: str,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> CostEstimate | None:
        if self._cost_tracker is None:
            return None
        try:
            return self._cost_tracker.estimate_optional(
                provider=provider,
                model=model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
        except Exception as exc:
            logger.warning(
                "Cost estimation failed; continuing with estimated_cost=None",
                extra={"provider": provider, "model": model, "error_type": type(exc).__name__},
            )
            return None

    async def _emit_langfuse_span(
        self,
        *,
        context: TraceContext,
        name: str,
        stages: list[StageTelemetry],
        governance_decision: str | None,
        error_code: str | None = None,
        timeout_occurred: bool = False,
    ) -> None:
        if self._langfuse_hook is None or not self._langfuse_hook.is_enabled():
            return
        usage_by_stage = [
            {
                "stage": s.stage,
                "provider": s.provider,
                "model": s.model,
                "input_tokens": s.input_tokens,
                "output_tokens": s.output_tokens,
                "total_tokens": s.total_tokens,
            }
            for s in stages
            if s.provider is not None or s.model is not None
        ]
        # Construct aggregate TokenUsage only when all AI stages reported exact ints.
        ai_stages = [s for s in stages if s.provider is not None and s.model is not None]
        token_usage: TokenUsage | None = None
        if len(ai_stages) == 1:
            st = ai_stages[0]
            if st.input_tokens is not None and st.output_tokens is not None:
                token_usage = TokenUsage(
                    provider=st.provider or "unknown",
                    model=st.model or "unknown",
                    input_tokens=st.input_tokens,
                    output_tokens=st.output_tokens,
                )
        elif ai_stages and all(
            s.input_tokens is not None and s.output_tokens is not None for s in ai_stages
        ):
            # Forward aggregate counts without coercing missing values to 0.
            token_usage = TokenUsage(
                provider="multi",
                model=",".join(f"{s.provider}:{s.model}" for s in ai_stages),
                input_tokens=sum(s.input_tokens for s in ai_stages if s.input_tokens is not None),
                output_tokens=sum(
                    s.output_tokens for s in ai_stages if s.output_tokens is not None
                ),
            )

        meta: dict[str, Any] = {
            "governance_decision": governance_decision,
            "usage_by_stage": usage_by_stage,
        }
        if error_code is not None:
            meta["error_code"] = error_code
        if timeout_occurred:
            meta["timeout_occurred"] = True

        try:
            await self._langfuse_hook.record_span(
                context=context,
                name=name,
                usage=token_usage,
                metadata=meta,
            )
        except Exception as exc:
            logger.warning(
                "Langfuse span hook failed; continuing request",
                extra={"span_name": name, "error_type": type(exc).__name__},
            )

    @staticmethod
    def _classify_failure(exc: BaseException) -> tuple[str, bool]:
        """Classify an exception using existing error codes and exact timeout checks."""
        if isinstance(exc, ProviderTimeoutError):
            return exc.error_code, True
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
            return "PROVIDER_TIMEOUT", True
        if isinstance(exc, AppError):
            return exc.error_code, exc.error_code == "PROVIDER_TIMEOUT"
        return "INTERNAL_ERROR", False

    async def _record_failure_telemetry(
        self,
        *,
        trace_ctx: TraceContext,
        pipeline_start: float,
        stages: list[StageTelemetry],
        failed_stage: str,
        stage_start: float | None,
        error_code: str,
        timeout_occurred: bool,
    ) -> PipelineTelemetry:
        """Record sanitized failure telemetry once without masking the original error."""
        stage_provider = (
            "gemini"
            if failed_stage == "extraction"
            else ("openai" if failed_stage == "reasoning" else None)
        )
        failed_latency = (
            round((perf_counter() - stage_start) * 1000.0, 2) if stage_start is not None else None
        )
        if not any(s.stage == failed_stage and s.error_code is not None for s in stages):
            stages.append(
                StageTelemetry(
                    stage=failed_stage,
                    provider=stage_provider,
                    latency_ms=failed_latency,
                    error_code=error_code,
                    timeout_occurred=timeout_occurred,
                )
            )
        telemetry = PipelineTelemetry(
            request_id=trace_ctx.correlation_id,
            correlation_id=trace_ctx.correlation_id,
            trace_id=trace_ctx.trace_id,
            total_latency_ms=round((perf_counter() - pipeline_start) * 1000.0, 2),
            stages=stages,
            error_code=error_code,
            timeout_occurred=timeout_occurred,
        )
        try:
            logger.warning(
                "Solve pipeline failure telemetry recorded",
                extra={"telemetry": sanitize_mapping(telemetry.model_dump(mode="json"))},
            )
        except Exception:
            pass
        await self._emit_langfuse_span(
            context=trace_ctx,
            name="solve_failed",
            stages=stages,
            governance_decision=None,
            error_code=error_code,
            timeout_occurred=timeout_occurred,
        )
        return telemetry

    async def _run_governance(
        self,
        *,
        request_id: str,
        extraction: ExtractionResponse | None,
        reasoning: ReasoningResponse | None,
        verification: VerificationResult | None,
        stopped_early: bool,
        ir_report: IRVerificationReport | None = None,
    ) -> AuditDecision | None:
        if self._policy_engine is None:
            return None
        check = await self._policy_engine.evaluate_policy(
            content=(reasoning.reasoning.proposed_final_answer or "") if reasoning else "",
            context={
                "extraction": extraction,
                "reasoning": reasoning,
                "verification": verification,
                "ir_report": ir_report,
                "stopped_early": stopped_early,
            },
        )
        audit = await self._policy_engine.execute_policy(
            check_result=check,
            correlation_id=request_id,
        )
        if self._audit_exporter is not None:
            await self._audit_exporter.export(audit)
        return audit

    async def solve(
        self,
        *,
        image_bytes: bytes,
        request_id: str | None = None,
    ) -> SolveResponse:
        """Execute orchestrated solve pipeline and return final SolveResponse."""
        req_id = request_id or get_correlation_id() or uuid4().hex
        final_response: SolveResponse | None = None

        async for event in self.stream_solve(
            image_bytes=image_bytes,
            request_id=req_id,
            raise_on_error=True,
        ):
            if event.event in (SolveEventName.COMPLETED, SolveEventName.NEEDS_REVIEW):
                final_response = SolveResponse.model_validate(event.data)

        if final_response is None:
            raise RuntimeError("Solve stream terminated without a final response.")
        return final_response

    async def stream_solve(
        self,
        *,
        image_bytes: bytes,
        request_id: str | None = None,
        is_disconnected: DisconnectCheck | None = None,
        raise_on_error: bool = False,
    ) -> AsyncIterator[SolveStreamEvent]:
        """Yield monotonically sequenced SolveStreamEvent frames across pipeline stages."""
        req_id = request_id or get_correlation_id() or uuid4().hex
        trace_ctx = TraceContext(correlation_id=req_id, operation_name="solve")
        seq = 0
        current_stage = "started"

        def _next_event(name: SolveEventName, data: dict[str, Any]) -> SolveStreamEvent:
            nonlocal seq
            seq += 1
            return SolveStreamEvent(
                event=name,
                sequence=seq,
                request_id=req_id,
                data=data,
            )

        async def _client_gone() -> bool:
            if is_disconnected is None:
                return False
            return await is_disconnected()

        with trace_scope(trace_ctx):
            pipeline_start = perf_counter()
            stage_start: float | None = None
            stages: list[StageTelemetry] = []
            yield _next_event(SolveEventName.STARTED, {"stage": "started"})

            try:
                # Stage 1: Extraction (Gemini)
                if await _client_gone():
                    return
                current_stage = "extraction"
                yield _next_event(SolveEventName.EXTRACTION_STARTED, {"stage": "extraction"})
                ext_t0 = perf_counter()
                stage_start = ext_t0
                extraction = await self._extraction_service.extract(
                    image_bytes=image_bytes,
                    request_id=req_id,
                )
                ext_ms = round((perf_counter() - ext_t0) * 1000.0, 2)
                stages.append(
                    StageTelemetry(
                        stage="extraction",
                        provider=extraction.usage.provider,
                        model=extraction.usage.model,
                        prompt_version=extraction.usage.prompt_version,
                        latency_ms=extraction.usage.latency_ms or ext_ms,
                        input_tokens=extraction.usage.input_tokens,
                        output_tokens=extraction.usage.output_tokens,
                        total_tokens=extraction.usage.total_tokens,
                        retry_count=extraction.usage.retry_count,
                        estimated_cost=self._estimate_stage_cost(
                            provider=extraction.usage.provider,
                            model=extraction.usage.model,
                            input_tokens=extraction.usage.input_tokens,
                            output_tokens=extraction.usage.output_tokens,
                        ),
                    )
                )
                if await _client_gone():
                    return
                yield _next_event(
                    SolveEventName.EXTRACTION_COMPLETED,
                    extraction.model_dump(mode="json"),
                )

                # Early stop on invalid or uncertain extraction (token conservation default)
                should_stop_early = (
                    not extraction.extraction.question_text.strip()
                    or not extraction.validation.is_valid
                    or extraction.validation.needs_review
                    or extraction.status == "needs_review"
                )
                if should_stop_early:
                    reasons = _extraction_review_reasons(extraction)
                    gov_t0 = perf_counter()
                    audit = await self._run_governance(
                        request_id=req_id,
                        extraction=extraction,
                        reasoning=None,
                        verification=None,
                        stopped_early=True,
                    )
                    if audit is not None:
                        stages.append(
                            StageTelemetry(
                                stage="governance",
                                latency_ms=round((perf_counter() - gov_t0) * 1000.0, 2),
                            )
                        )
                    telemetry = PipelineTelemetry(
                        request_id=req_id,
                        correlation_id=req_id,
                        trace_id=trace_ctx.trace_id,
                        total_latency_ms=round((perf_counter() - pipeline_start) * 1000.0, 2),
                        stages=stages,
                        governance_decision=audit.decision.value if audit else None,
                        policy_version=audit.policy_version if audit else None,
                    )
                    await self._emit_langfuse_span(
                        context=trace_ctx,
                        name="solve_early_stop",
                        stages=stages,
                        governance_decision=telemetry.governance_decision,
                    )
                    response = SolveResponse(
                        request_id=req_id,
                        status="needs_review",
                        stopped_early=True,
                        extraction=extraction,
                        reasoning=None,
                        verification=None,
                        governance=audit,
                        telemetry=telemetry,
                        review_reasons=reasons,
                        usage=_build_usage_summary(extraction, None),
                    )
                    yield _next_event(
                        SolveEventName.NEEDS_REVIEW,
                        response.model_dump(mode="json"),
                    )
                    return

                # Stage 2: Reasoning (OpenAI)
                if await _client_gone():
                    return
                current_stage = "reasoning"
                yield _next_event(SolveEventName.REASONING_STARTED, {"stage": "reasoning"})
                reas_t0 = perf_counter()
                stage_start = reas_t0
                reasoning = await self._reasoning_service.solve(
                    extraction=extraction.extraction,
                    request_id=req_id,
                )
                reas_ms = round((perf_counter() - reas_t0) * 1000.0, 2)
                stages.append(
                    StageTelemetry(
                        stage="reasoning",
                        provider=reasoning.usage.provider,
                        model=reasoning.usage.model,
                        prompt_version=reasoning.usage.prompt_version,
                        latency_ms=reasoning.usage.latency_ms or reas_ms,
                        input_tokens=reasoning.usage.input_tokens,
                        output_tokens=reasoning.usage.output_tokens,
                        total_tokens=reasoning.usage.total_tokens,
                        retry_count=reasoning.usage.retry_count,
                        estimated_cost=self._estimate_stage_cost(
                            provider=reasoning.usage.provider,
                            model=reasoning.usage.model,
                            input_tokens=reasoning.usage.input_tokens,
                            output_tokens=reasoning.usage.output_tokens,
                        ),
                    )
                )
                if await _client_gone():
                    return
                yield _next_event(
                    SolveEventName.REASONING_COMPLETED,
                    reasoning.model_dump(mode="json"),
                )

                # Stage 3: Deterministic Verification (SymPy)
                if await _client_gone():
                    return
                current_stage = "verification"
                yield _next_event(SolveEventName.VERIFICATION_STARTED, {"stage": "verification"})

                ver_t0 = perf_counter()
                stage_start = ver_t0
                verification, ir_report, ver_meta = await execute_stage3_verification(
                    extraction=extraction,
                    reasoning=reasoning,
                    request_id=req_id,
                    verifier=self._verifier,
                    isolated_worker=self._isolated_worker,
                )
                stages.append(
                    StageTelemetry(
                        stage="verification",
                        latency_ms=round((perf_counter() - ver_t0) * 1000.0, 2),
                        error_code=ver_meta.get("error_code"),
                        timeout_occurred=bool(ver_meta.get("timed_out", False)),
                    )
                )

                if await _client_gone():
                    return
                yield _next_event(
                    SolveEventName.VERIFICATION_COMPLETED,
                    verification.model_dump(mode="json"),
                )

                # Stage 4: Runtime Governance (no SSE event added; Phase 4 contract preserved)
                gov_t0 = perf_counter()
                audit = await self._run_governance(
                    request_id=req_id,
                    extraction=extraction,
                    reasoning=reasoning,
                    verification=verification,
                    stopped_early=False,
                    ir_report=ir_report,
                )
                if audit is not None:
                    stages.append(
                        StageTelemetry(
                            stage="governance",
                            latency_ms=round((perf_counter() - gov_t0) * 1000.0, 2),
                        )
                    )

                review_reasons: list[str] = []
                if reasoning.solution_status != SolutionStatus.SOLVED:
                    review_reasons.append(
                        f"Reasoning status is '{reasoning.solution_status.value}'."
                    )
                if verification.status == VerificationStatus.INCORRECT:
                    review_reasons.append(
                        "Deterministic SymPy verification returned INCORRECT."
                    )
                if audit is not None and audit.decision != GovernanceDecision.PASS:
                    for reason in audit.reasons:
                        if reason not in review_reasons:
                            review_reasons.append(reason)

                if audit is not None:
                    final_status = (
                        "completed" if audit.decision == GovernanceDecision.PASS else "needs_review"
                    )
                else:
                    final_status = "needs_review" if review_reasons else "completed"

                telemetry = PipelineTelemetry(
                    request_id=req_id,
                    correlation_id=req_id,
                    trace_id=trace_ctx.trace_id,
                    total_latency_ms=round((perf_counter() - pipeline_start) * 1000.0, 2),
                    stages=stages,
                    governance_decision=audit.decision.value if audit else None,
                    policy_version=audit.policy_version if audit else None,
                )
                await self._emit_langfuse_span(
                    context=trace_ctx,
                    name="solve_completed",
                    stages=stages,
                    governance_decision=telemetry.governance_decision,
                )

                response = SolveResponse(
                    request_id=req_id,
                    status=final_status,
                    stopped_early=False,
                    extraction=extraction,
                    reasoning=reasoning,
                    verification=verification,
                    governance=audit,
                    telemetry=telemetry,
                    review_reasons=review_reasons,
                    usage=_build_usage_summary(extraction, reasoning),
                )
                terminal_event = (
                    SolveEventName.NEEDS_REVIEW
                    if final_status == "needs_review"
                    else SolveEventName.COMPLETED
                )
                yield _next_event(terminal_event, response.model_dump(mode="json"))

            except asyncio.CancelledError:
                if not await _client_gone():
                    yield _next_event(
                        SolveEventName.CANCELLED,
                        {"stage": current_stage, "reason": "Solve task was cancelled."},
                    )
                if raise_on_error:
                    raise
            except AppError as exc:
                error_code, timeout_occurred = self._classify_failure(exc)
                await self._record_failure_telemetry(
                    trace_ctx=trace_ctx,
                    pipeline_start=pipeline_start,
                    stages=stages,
                    failed_stage=current_stage,
                    stage_start=stage_start,
                    error_code=error_code,
                    timeout_occurred=timeout_occurred,
                )
                if raise_on_error:
                    raise
                if not await _client_gone():
                    yield _next_event(
                        SolveEventName.ERROR,
                        {
                            "stage": current_stage,
                            "error_code": error_code,
                            "message": exc.message,
                            "status_code": exc.status_code,
                        },
                    )
            except Exception as exc:
                error_code, timeout_occurred = self._classify_failure(exc)
                await self._record_failure_telemetry(
                    trace_ctx=trace_ctx,
                    pipeline_start=pipeline_start,
                    stages=stages,
                    failed_stage=current_stage,
                    stage_start=stage_start,
                    error_code=error_code,
                    timeout_occurred=timeout_occurred,
                )
                logger.exception(
                    "Unexpected solve pipeline error",
                    extra={"request_id": req_id, "stage": current_stage},
                )
                if raise_on_error:
                    raise
                if not await _client_gone():
                    yield _next_event(
                        SolveEventName.ERROR,
                        {
                            "stage": current_stage,
                            "error_code": error_code,
                            "message": "An unexpected error occurred during solving.",
                            "status_code": 500,
                        },
                    )
