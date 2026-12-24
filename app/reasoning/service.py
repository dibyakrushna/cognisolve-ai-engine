"""Async reasoning service wrapping OpenAIProvider with strict schema validation."""

import json
from typing import Literal
from uuid import uuid4

from pydantic import ValidationError

from app.core.exceptions import ProviderNotConfiguredError, ProviderResponseError
from app.core.logging import get_logger
from app.extraction.schemas import ExtractedQuestion
from app.observability.context import TraceContext, get_correlation_id, trace_scope
from app.observability.metrics import measure_latency
from app.providers.base import ProviderRequest, ReasoningProvider
from app.reasoning.context_builder import ReasoningContext
from app.reasoning.prompts import (
    REASONING_PROMPT_VERSION,
    REASONING_PROMPT_VERSION_V2,
    ExplanationLevel,
    build_reasoning_prompts,
    get_reasoning_response_schema,
)
from app.reasoning.schemas import (
    ReasoningResponse,
    ReasoningResult,
    ReasoningUsageMetadata,
    SolutionStatus,
)
from app.verification.ir import VerificationIR
from app.verification.source_catalog import build_source_catalog

logger = get_logger(__name__)
MAX_IR_JSON_BYTES = 16_384


def parse_reasoning_result_with_ir_status(
    raw_content: str,
) -> tuple[ReasoningResult, Literal["valid", "missing", "invalid"]]:
    """Strictly parse provider JSON while isolating malformed/oversized VerificationIR.

    If `verification_ir` is invalid or exceeds payload bounds, it is NOT silently
    repaired or trusted — it is cleared to `None` with `ir_parse_status='invalid'`
    so downstream verification/governance safely returns UNVERIFIABLE / REVIEW.
    """
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise ProviderResponseError("openai", "OpenAI reasoning output is not valid JSON.") from exc

    if not isinstance(payload, dict):
        raise ProviderResponseError("openai", "OpenAI reasoning output must be a JSON object.")

    ir_status: Literal["valid", "missing", "invalid"] = "missing"
    raw_ir = payload.get("verification_ir")
    if raw_ir is not None:
        try:
            ir_bytes = len(json.dumps(raw_ir, separators=(",", ":")).encode("utf-8"))
            if ir_bytes > MAX_IR_JSON_BYTES:
                raise ValueError("VerificationIR exceeds maximum allowed payload size.")
            VerificationIR.model_validate(raw_ir)
            ir_status = "valid"
        except Exception:
            ir_status = "invalid"
            payload = {**payload, "verification_ir": None}

    try:
        return ReasoningResult.model_validate(payload), ir_status
    except ValidationError as exc:
        raise ProviderResponseError(
            "openai", "OpenAI reasoning output failed schema validation."
        ) from exc


def parse_reasoning_result(raw_content: str) -> ReasoningResult:
    """Strictly parse and validate raw JSON string from provider into ReasoningResult."""
    result, _ = parse_reasoning_result_with_ir_status(raw_content)
    return result


class ReasoningService:
    """Performs single-call structured reasoning on validated Phase 2 extractions."""

    def __init__(
        self,
        *,
        provider: ReasoningProvider | None,
        model_name: str,
        prompt_version: str = REASONING_PROMPT_VERSION,
    ) -> None:
        self._provider = provider
        self._model_name = model_name
        self._prompt_version = prompt_version

    def _ensure_provider(self) -> ReasoningProvider:
        if self._provider is None:
            raise ProviderNotConfiguredError("openai")
        return self._provider

    async def solve(
        self,
        *,
        extraction: ExtractedQuestion,
        request_id: str | None = None,
        solving_instruction: str | None = None,
        explanation_level: ExplanationLevel = "standard",
        reasoning_context: ReasoningContext | None = None,
    ) -> ReasoningResponse:
        """Generate structured reasoning output without claiming deterministic verification."""
        req_id = request_id or get_correlation_id() or uuid4().hex
        provider = self._ensure_provider()
        source_catalog = (
            build_source_catalog(extraction)
            if self._prompt_version == REASONING_PROMPT_VERSION_V2
            else None
        )
        prompt_version, system_prompt, user_prompt = build_reasoning_prompts(
            extraction,
            prompt_version=self._prompt_version,
            solving_instruction=solving_instruction,
            explanation_level=explanation_level,
            source_catalog=source_catalog,
        )
        schema = get_reasoning_response_schema()

        trace_ctx = TraceContext(correlation_id=req_id, operation_name="reasoning")
        with trace_scope(trace_ctx):
            async with measure_latency("openai_reasoning", correlation_id=req_id) as bucket:
                provider_resp = await provider.reason(
                    ProviderRequest(
                        model=self._model_name,
                        prompt=user_prompt,
                        metadata={
                            "system_prompt": system_prompt,
                            "prompt_version": prompt_version,
                            "response_schema": schema,
                            "schema_name": "reasoning_result",
                        },
                    )
                )

        result, ir_parse_status = parse_reasoning_result_with_ir_status(provider_resp.content)
        logger.info(
            "Reasoning result parsed",
            extra={
                "request_id": req_id,
                "model": provider_resp.model,
                "prompt_version": prompt_version,
                "ir_parse_status": ir_parse_status,
                "proposed_premise_count": (
                    len(result.verification_ir.premises) if result.verification_ir else 0
                ),
                "proposed_claim_count": (
                    len(result.verification_ir.claims) if result.verification_ir else 0
                ),
            },
        )
        base_uncertainty = (
            extraction.has_uncertainty
            or bool(extraction.uncertain_regions)
            or bool(extraction.missing_or_unreadable_regions)
        )
        ctx_conservative = bool(
            reasoning_context is not None and reasoning_context.requires_conservative_status
        )
        uncertainty_inherited = base_uncertainty or ctx_conservative
        if uncertainty_inherited and result.solution_status == SolutionStatus.SOLVED:
            notes: list[str] = []
            if base_uncertainty:
                notes.append(
                    extraction.uncertainty_summary
                    or "Input extraction reported OCR uncertainty."
                )
            if reasoning_context is not None:
                notes.extend(reasoning_context.uncertainty_reasons)
                notes.extend(reasoning_context.validation_issues)
            if not notes:
                notes.append("Input extraction reported OCR uncertainty.")
            result = result.model_copy(
                update={
                    "solution_status": SolutionStatus.AMBIGUOUS,
                    "ambiguities": list(dict.fromkeys([*result.ambiguities, *notes])),
                }
            )

        latency_ms = provider_resp.latency_ms
        if latency_ms is None and bucket:
            latency_ms = round(bucket[0].duration_ms, 2)

        usage = ReasoningUsageMetadata(
            provider=provider_resp.provider_name,
            model=provider_resp.model,
            prompt_version=prompt_version,
            input_tokens=provider_resp.input_tokens,
            output_tokens=provider_resp.output_tokens,
            total_tokens=provider_resp.total_tokens,
            latency_ms=latency_ms,
            retry_count=provider_resp.retry_count,
        )

        return ReasoningResponse(
            request_id=req_id,
            solution_status=result.solution_status,
            deterministic_verified=False,
            verification_status="not_verified",
            ir_parse_status=ir_parse_status,
            reasoning=result,
            uncertainty_inherited=uncertainty_inherited,
            usage=usage,
        )
