"""Multi-question, instruction-aware solve orchestration service."""

import asyncio
from decimal import ROUND_HALF_UP, Decimal
import re
from time import perf_counter
from uuid import uuid4

from app.core.exceptions import AppError, ProviderTimeoutError, ValidationAppError
from app.core.logging import get_logger, sanitize_mapping
from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractionResponse,
    ExtractionUncertaintyInfo,
    ExtractionValidationResult,
)
from app.extraction.service import ExtractionService
from app.governance.audit import AuditExporter
from app.governance.guardrails import is_verification_applicable
from app.governance.interfaces import PolicyEngine
from app.governance.schemas import AuditDecision, GovernanceDecision
from app.observability.context import TraceContext, get_correlation_id, trace_scope
from app.observability.cost import ConfiguredCostTracker
from app.observability.langfuse_hook import LangfuseTracingHook
from app.observability.metrics import CostEstimate
from app.observability.telemetry import PipelineTelemetry, StageTelemetry
from app.orchestration.multi_schemas import (
    GovernanceSummary,
    MultiSolveResponse,
    MultiUsageSummary,
    OverallSolveStatus,
    QuestionSolveResult,
    QuestionSolveStatus,
    QuestionUsageSummary,
)
from app.orchestration.service import (
    VerifierFn,
    _build_verification_request,
    _sum_optional,
)
from app.reasoning.prompts import EXPLANATION_LEVEL_GUIDANCE, ExplanationLevel
from app.reasoning.schemas import SolutionStatus
from app.reasoning.service import ReasoningService
from app.verification.schemas import (
    VerificationMethod,
    VerificationResult,
    VerificationStatus,
)
from app.verification.sympy_verifier import verify_math_claim

logger = get_logger(__name__)

_TOKEN_RE = re.compile(r"^\d+$")
_RANGE_RE = re.compile(r"^(\d+)\s*-\s*(\d+)$")
_COST_QUANTUM = Decimal("0.00000001")


def validate_explanation_level(raw: str | None) -> ExplanationLevel:
    """Validate optional explanation_level against supported values."""
    if raw is None or not raw.strip():
        return "standard"
    level = raw.strip().lower()
    if level not in EXPLANATION_LEVEL_GUIDANCE:
        allowed = ", ".join(sorted(EXPLANATION_LEVEL_GUIDANCE))
        raise ValidationAppError(
            f"Unsupported explanation_level '{raw}'. Allowed values: {allowed}."
        )
    return level  # type: ignore[return-value]


def parse_question_numbers(raw: str | None) -> list[str] | None:
    """Parse question selector like '10,12,13' or '10-12' into ordered unique labels."""
    if raw is None or not raw.strip():
        return None
    selected: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        token = part.strip()
        if not token:
            raise ValidationAppError(
                f"Malformed question_numbers '{raw}'. Use comma-separated numbers like '10,12,13'."
            )
        range_match = _RANGE_RE.match(token)
        if range_match:
            start, end = int(range_match.group(1)), int(range_match.group(2))
            if start > end or (end - start) > 100:
                raise ValidationAppError(
                    f"Invalid question_numbers range '{token}'."
                )
            for num in range(start, end + 1):
                s_num = str(num)
                if s_num not in seen:
                    seen.add(s_num)
                    selected.append(s_num)
            continue
        if not _TOKEN_RE.match(token):
            raise ValidationAppError(
                f"Malformed question_numbers token '{token}'. Use values like '10,12,13' or '10-12'."
            )
        if token not in seen:
            seen.add(token)
            selected.append(token)
    return selected


def _normalize_qnum(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().rstrip(".)").lstrip("#")
    return cleaned or None


def _classify_error(exc: BaseException) -> tuple[str, bool, str]:
    if isinstance(exc, ProviderTimeoutError):
        return exc.error_code, True, exc.message
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return "PROVIDER_TIMEOUT", True, "Provider request timed out."
    if isinstance(exc, AppError):
        return exc.error_code, exc.error_code == "PROVIDER_TIMEOUT", exc.message
    return "INTERNAL_ERROR", False, "An unexpected error occurred while solving this question."


def _sum_costs(costs: list[CostEstimate | None]) -> float | None:
    known = [c.total_cost for c in costs if c is not None]
    if not known:
        return None
    total = sum((Decimal(str(v)) for v in known), Decimal("0"))
    return float(total.quantize(_COST_QUANTUM, rounding=ROUND_HALF_UP))


def _single_ext_view(
    *,
    request_id: str,
    question: ExtractedQuestion,
    validation: ExtractionValidationResult,
    usage,
    image,
) -> ExtractionResponse:
    has_unc = (
        question.has_uncertainty
        or bool(question.uncertain_regions)
        or bool(question.missing_or_unreadable_regions)
    )
    status_val = "needs_review" if (validation.needs_review or not validation.is_valid) else "completed"
    return ExtractionResponse(
        request_id=request_id,
        status=status_val,
        extraction=question,
        validation=validation,
        uncertainty=ExtractionUncertaintyInfo(
            has_uncertainty=has_unc,
            summary=question.uncertainty_summary,
            missing_or_unreadable_regions=question.missing_or_unreadable_regions,
            uncertain_regions=question.uncertain_regions,
        ),
        usage=usage,
        image=image,
        reextraction_attempted=False,
    )


class MultiQuestionSolveService:
    """Orchestrates multi-question extraction, independent reasoning, verification, and governance.

    Strict instruction channel isolation:
    - `extraction_instruction` is sent ONLY to Gemini extraction.
    - `solving_instruction` and `explanation_level` are sent ONLY to OpenAI reasoning.
    """

    def __init__(
        self,
        *,
        extraction_service: ExtractionService,
        reasoning_service: ReasoningService,
        verifier: VerifierFn = verify_math_claim,
        policy_engine: PolicyEngine | None = None,
        audit_exporter: AuditExporter | None = None,
        langfuse_hook: LangfuseTracingHook | None = None,
        cost_tracker: ConfiguredCostTracker | None = None,
        max_concurrency: int = 3,
    ) -> None:
        self._extraction_service = extraction_service
        self._reasoning_service = reasoning_service
        self._verifier = verifier
        self._policy_engine = policy_engine
        self._audit_exporter = audit_exporter
        self._langfuse_hook = langfuse_hook
        self._cost_tracker = cost_tracker
        self._max_concurrency = max(1, max_concurrency)

    def _estimate_cost(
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
                "Cost estimation failed; continuing with None",
                extra={"provider": provider, "model": model, "error_type": type(exc).__name__},
            )
            return None

    async def _run_governance(
        self,
        *,
        request_id: str,
        question_id: str,
        ext_view: ExtractionResponse,
        reasoning,
        verification: VerificationResult | None,
        stopped_early: bool,
    ) -> AuditDecision | None:
        if self._policy_engine is None:
            return None
        check = await self._policy_engine.evaluate_policy(
            content=(reasoning.reasoning.proposed_final_answer or "") if reasoning else "",
            context={
                "extraction": ext_view,
                "reasoning": reasoning,
                "verification": verification,
                "stopped_early": stopped_early,
            },
        )
        audit = await self._policy_engine.execute_policy(
            check_result=check,
            correlation_id=f"{request_id}:{question_id}",
        )
        if self._audit_exporter is not None:
            await self._audit_exporter.export(audit)
        return audit

    async def _solve_one_question(
        self,
        *,
        semaphore: asyncio.Semaphore,
        request_id: str,
        question: ExtractedQuestion,
        validation: ExtractionValidationResult,
        extraction_usage,
        image_meta,
        solving_instruction: str | None,
        explanation_level: ExplanationLevel,
    ) -> tuple[QuestionSolveResult, StageTelemetry]:
        qid = question.question_id or "q1"
        q_corr = f"{request_id}:{qid}"
        q_start = perf_counter()

        ext_view = _single_ext_view(
            request_id=q_corr,
            question=question,
            validation=validation,
            usage=extraction_usage,
            image=image_meta,
        )

        # Early stop before OpenAI when this specific question is invalid or uncertain.
        if (
            not question.question_text.strip()
            or not validation.is_valid
            or validation.needs_review
        ):
            reasons = [i.message for i in validation.issues if i.severity in ("error", "warning")]
            if not reasons:
                reasons.append("Extracted question requires review.")
            audit = await self._run_governance(
                request_id=request_id,
                question_id=qid,
                ext_view=ext_view,
                reasoning=None,
                verification=None,
                stopped_early=True,
            )
            elapsed = round((perf_counter() - q_start) * 1000.0, 2)
            return (
                QuestionSolveResult(
                    question_id=qid,
                    question_number=question.question_number,
                    status="needs_review",
                    stopped_early=True,
                    extraction=question,
                    validation=validation,
                    governance=audit,
                    usage=QuestionUsageSummary(latency_ms=elapsed),
                    review_reasons=reasons,
                ),
                StageTelemetry(stage=f"question:{qid}", latency_ms=elapsed),
            )

        async with semaphore:
            try:
                reasoning = await self._reasoning_service.solve(
                    extraction=question,
                    request_id=q_corr,
                    solving_instruction=solving_instruction,
                    explanation_level=explanation_level,
                )
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                error_code, timeout_occurred, safe_msg = _classify_error(exc)
                elapsed = round((perf_counter() - q_start) * 1000.0, 2)
                logger.warning(
                    "Per-question reasoning failed",
                    extra=sanitize_mapping(
                        {
                            "request_id": request_id,
                            "question_id": qid,
                            "question_number": question.question_number,
                            "error_code": error_code,
                            "timeout_occurred": timeout_occurred,
                        }
                    ),
                )
                return (
                    QuestionSolveResult(
                        question_id=qid,
                        question_number=question.question_number,
                        status="failed",
                        extraction=question,
                        validation=validation,
                        usage=QuestionUsageSummary(latency_ms=elapsed),
                        review_reasons=[safe_msg],
                        error_code=error_code,
                        error_message=safe_msg,
                        timeout_occurred=timeout_occurred,
                    ),
                    StageTelemetry(
                        stage=f"question:{qid}",
                        provider="openai",
                        latency_ms=elapsed,
                        error_code=error_code,
                        timeout_occurred=timeout_occurred,
                    ),
                )

        # Stage A: determine applicability independently from extraction (never trust LLM "none").
        verify_applicable = is_verification_applicable(ext_view)
        verify_req = _build_verification_request(reasoning, q_corr)
        if verify_req is None:
            verification = VerificationResult(
                request_id=q_corr,
                status=VerificationStatus.UNVERIFIABLE,
                method=VerificationMethod.NONE,
                reason=(
                    "Deterministic verification is not applicable for this question."
                    if not verify_applicable
                    else "Insufficient supported verification metadata; check skipped."
                ),
                proposed_answer=reasoning.reasoning.proposed_final_answer,
                details={"applicable": verify_applicable},
            )
        else:
            try:
                verification = await asyncio.to_thread(self._verifier, verify_req)
                if "applicable" not in verification.details:
                    verification = verification.model_copy(
                        update={"details": {**verification.details, "applicable": True}}
                    )
            except Exception as exc:
                verification = VerificationResult(
                    request_id=q_corr,
                    status=VerificationStatus.UNVERIFIABLE,
                    method=VerificationMethod.NONE,
                    reason=f"Verification failed unexpectedly ({type(exc).__name__}).",
                    proposed_answer=reasoning.reasoning.proposed_final_answer,
                    details={"applicable": True},
                )

        audit = await self._run_governance(
            request_id=request_id,
            question_id=qid,
            ext_view=ext_view,
            reasoning=reasoning,
            verification=verification,
            stopped_early=False,
        )

        est_cost = self._estimate_cost(
            provider=reasoning.usage.provider,
            model=reasoning.usage.model,
            input_tokens=reasoning.usage.input_tokens,
            output_tokens=reasoning.usage.output_tokens,
        )
        review_reasons: list[str] = []
        if reasoning.solution_status != SolutionStatus.SOLVED:
            review_reasons.append(f"Reasoning status is '{reasoning.solution_status.value}'.")
        if verification.status == VerificationStatus.INCORRECT:
            review_reasons.append("Deterministic SymPy verification returned INCORRECT.")
        if audit is not None and audit.decision != GovernanceDecision.PASS:
            for r in audit.reasons:
                if r not in review_reasons:
                    review_reasons.append(r)

        q_status: QuestionSolveStatus = (
            "completed"
            if (audit.decision == GovernanceDecision.PASS if audit else not review_reasons)
            else "needs_review"
        )
        elapsed = round((perf_counter() - q_start) * 1000.0, 2)
        q_usage = QuestionUsageSummary(
            provider=reasoning.usage.provider,
            model=reasoning.usage.model,
            prompt_version=reasoning.usage.prompt_version,
            input_tokens=reasoning.usage.input_tokens,
            output_tokens=reasoning.usage.output_tokens,
            total_tokens=reasoning.usage.total_tokens,
            latency_ms=reasoning.usage.latency_ms or elapsed,
            retry_count=reasoning.usage.retry_count,
            estimated_cost=est_cost,
        )
        stage_tel = StageTelemetry(
            stage=f"question:{qid}",
            provider=reasoning.usage.provider,
            model=reasoning.usage.model,
            prompt_version=reasoning.usage.prompt_version,
            latency_ms=q_usage.latency_ms,
            input_tokens=q_usage.input_tokens,
            output_tokens=q_usage.output_tokens,
            total_tokens=q_usage.total_tokens,
            retry_count=q_usage.retry_count,
            estimated_cost=est_cost,
        )
        return (
            QuestionSolveResult(
                question_id=qid,
                question_number=question.question_number,
                status=q_status,
                stopped_early=False,
                extraction=question,
                validation=validation,
                reasoning=reasoning,
                verification=verification,
                governance=audit,
                usage=q_usage,
                review_reasons=review_reasons,
            ),
            stage_tel,
        )

    async def solve(
        self,
        *,
        image_bytes: bytes,
        request_id: str | None = None,
        extraction_instruction: str | None = None,
        solving_instruction: str | None = None,
        question_numbers: str | None = None,
        explanation_level: str | None = "standard",
    ) -> MultiSolveResponse:
        """Extract multiple questions, select targets, and solve/verify/govern each."""
        req_id = request_id or get_correlation_id() or uuid4().hex
        level = validate_explanation_level(explanation_level)
        requested_numbers = parse_question_numbers(question_numbers)
        clean_solving = (
            solving_instruction.strip() if solving_instruction and solving_instruction.strip() else None
        )

        trace_ctx = TraceContext(correlation_id=req_id, operation_name="multi_solve")
        pipeline_start = perf_counter()

        with trace_scope(trace_ctx):
            # Channel A: ONLY extraction_instruction reaches Gemini.
            ext_result = await self._extraction_service.extract_questions(
                image_bytes=image_bytes,
                extraction_instruction=extraction_instruction,
                request_id=req_id,
            )
            ext_cost = self._estimate_cost(
                provider=ext_result.usage.provider,
                model=ext_result.usage.model,
                input_tokens=ext_result.usage.input_tokens,
                output_tokens=ext_result.usage.output_tokens,
            )
            stages: list[StageTelemetry] = [
                StageTelemetry(
                    stage="extraction",
                    provider=ext_result.usage.provider,
                    model=ext_result.usage.model,
                    prompt_version=ext_result.usage.prompt_version,
                    latency_ms=ext_result.usage.latency_ms,
                    input_tokens=ext_result.usage.input_tokens,
                    output_tokens=ext_result.usage.output_tokens,
                    total_tokens=ext_result.usage.total_tokens,
                    retry_count=ext_result.usage.retry_count,
                    estimated_cost=ext_cost,
                )
            ]

            # Filter selected question numbers while preserving visual order.
            not_found: list[str] = []
            if requested_numbers is not None:
                by_num = {
                    _normalize_qnum(q.question_number): q
                    for q in ext_result.questions
                    if _normalize_qnum(q.question_number) is not None
                }
                selected: list[ExtractedQuestion] = []
                for req_num in requested_numbers:
                    match = by_num.get(req_num)
                    if match is not None:
                        selected.append(match)
                    else:
                        not_found.append(req_num)
            else:
                selected = list(ext_result.questions)

            # Fail fast with 503 when OpenAI is unconfigured and at least one valid question needs solving.
            needs_reasoning = any(
                q.question_text.strip()
                and ext_result.validations[q.question_id or f"q{idx}"].is_valid
                and not ext_result.validations[q.question_id or f"q{idx}"].needs_review
                for idx, q in enumerate(selected, start=1)
            )
            if needs_reasoning:
                self._reasoning_service._ensure_provider()

            # Channel B: ONLY solving_instruction + explanation_level reach OpenAI.
            semaphore = asyncio.Semaphore(self._max_concurrency)
            tasks = [
                self._solve_one_question(
                    semaphore=semaphore,
                    request_id=req_id,
                    question=q,
                    validation=ext_result.validations[q.question_id or f"q{idx}"],
                    extraction_usage=ext_result.usage,
                    image_meta=ext_result.image,
                    solving_instruction=clean_solving,
                    explanation_level=level,
                )
                for idx, q in enumerate(selected, start=1)
            ]
            paired = await asyncio.gather(*tasks) if tasks else []
            q_results = [p[0] for p in paired]
            stages.extend(p[1] for p in paired)

            # Aggregate governance summary (BLOCK > REVIEW > PASS).
            pass_c = sum(1 for r in q_results if r.governance and r.governance.decision == GovernanceDecision.PASS)
            rev_c = sum(1 for r in q_results if r.governance and r.governance.decision == GovernanceDecision.REVIEW)
            blk_c = sum(1 for r in q_results if r.governance and r.governance.decision == GovernanceDecision.BLOCK)
            fail_c = sum(1 for r in q_results if r.status == "failed")

            if blk_c > 0:
                overall_gov = GovernanceDecision.BLOCK
            elif rev_c > 0 or fail_c > 0 or not_found or not q_results:
                overall_gov = GovernanceDecision.REVIEW
            else:
                overall_gov = GovernanceDecision.PASS

            gov_summary = GovernanceSummary(
                overall_decision=overall_gov,
                total_questions=len(q_results),
                pass_count=pass_c,
                review_count=rev_c,
                block_count=blk_c,
                failed_count=fail_c,
            )

            # Overall status semantics.
            completed_c = sum(1 for r in q_results if r.status == "completed")
            if not q_results:
                overall_status: OverallSolveStatus = "needs_review"
            elif fail_c == len(q_results):
                overall_status = "failed"
            elif fail_c > 0 and (completed_c > 0 or rev_c > 0):
                overall_status = "partial_success"
            elif not_found or rev_c > 0 or blk_c > 0:
                overall_status = "needs_review"
            else:
                overall_status = "completed"

            # Aggregate usage (no double counting).
            reas_in = _sum_optional(*(r.usage.input_tokens for r in q_results))
            reas_out = _sum_optional(*(r.usage.output_tokens for r in q_results))
            reas_tot = _sum_optional(*(r.usage.total_tokens for r in q_results))
            usage = MultiUsageSummary(
                extraction_input_tokens=ext_result.usage.input_tokens,
                extraction_output_tokens=ext_result.usage.output_tokens,
                extraction_total_tokens=ext_result.usage.total_tokens,
                reasoning_input_tokens=reas_in,
                reasoning_output_tokens=reas_out,
                reasoning_total_tokens=reas_tot,
                total_input_tokens=_sum_optional(ext_result.usage.input_tokens, reas_in),
                total_output_tokens=_sum_optional(ext_result.usage.output_tokens, reas_out),
                total_tokens=_sum_optional(ext_result.usage.total_tokens, reas_tot),
            )
            total_cost = _sum_costs([ext_cost, *(r.usage.estimated_cost for r in q_results)])

            review_reasons: list[str] = []
            if not_found:
                review_reasons.append(
                    f"Requested question number(s) not found in image: {', '.join(not_found)}."
                )
            for r in q_results:
                if r.status != "completed":
                    prefix = f"[{r.question_number or r.question_id}]"
                    for msg in r.review_reasons:
                        review_reasons.append(f"{prefix} {msg}")

            telemetry = PipelineTelemetry(
                request_id=req_id,
                correlation_id=req_id,
                trace_id=trace_ctx.trace_id,
                total_latency_ms=round((perf_counter() - pipeline_start) * 1000.0, 2),
                stages=stages,
                governance_decision=overall_gov.value,
                policy_version=self._policy_engine._config.policy_version
                if hasattr(self._policy_engine, "_config")
                else None,
            )

            single = q_results[0] if len(q_results) == 1 else None
            return MultiSolveResponse(
                request_id=req_id,
                status=overall_status,
                stopped_early=all(r.stopped_early for r in q_results) if q_results else True,
                explanation_level=level,
                extraction_instruction=ext_result.extraction_instruction,
                solving_instruction=clean_solving,
                extraction=ext_result,
                questions=q_results,
                not_found_question_numbers=not_found,
                governance_summary=gov_summary,
                telemetry=telemetry,
                usage=usage,
                total_estimated_cost=total_cost,
                review_reasons=review_reasons,
                reasoning=single.reasoning if single else None,
                verification=single.verification if single else None,
                governance=single.governance if single else None,
            )
