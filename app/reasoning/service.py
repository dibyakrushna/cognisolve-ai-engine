"""Async reasoning service wrapping OpenAIProvider with strict schema validation."""

import json
from uuid import uuid4

from pydantic import ValidationError

from app.core.exceptions import ProviderNotConfiguredError, ProviderResponseError
from app.extraction.schemas import ExtractedQuestion
from app.observability.context import TraceContext, get_correlation_id, trace_scope
from app.observability.metrics import measure_latency
from app.providers.base import ProviderRequest, ReasoningProvider
from app.reasoning.prompts import (
    REASONING_PROMPT_VERSION,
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


def parse_reasoning_result(raw_content: str) -> ReasoningResult:
    """Strictly parse and validate raw JSON string from provider into ReasoningResult."""
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise ProviderResponseError("openai", "OpenAI reasoning output is not valid JSON.") from exc

    if not isinstance(payload, dict):
        raise ProviderResponseError("openai", "OpenAI reasoning output must be a JSON object.")

    try:
        return ReasoningResult.model_validate(payload)
    except ValidationError as exc:
        raise ProviderResponseError(
            "openai", "OpenAI reasoning output failed schema validation."
        ) from exc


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
    ) -> ReasoningResponse:
        """Generate structured reasoning output without claiming deterministic verification."""
        req_id = request_id or get_correlation_id() or uuid4().hex
        provider = self._ensure_provider()
        prompt_version, system_prompt, user_prompt = build_reasoning_prompts(
            extraction,
            prompt_version=self._prompt_version,
            solving_instruction=solving_instruction,
            explanation_level=explanation_level,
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

        result = parse_reasoning_result(provider_resp.content)
        uncertainty_inherited = (
            extraction.has_uncertainty
            or bool(extraction.uncertain_regions)
            or bool(extraction.missing_or_unreadable_regions)
        )
        if uncertainty_inherited and result.solution_status == SolutionStatus.SOLVED:
            result = result.model_copy(
                update={
                    "solution_status": SolutionStatus.AMBIGUOUS,
                    "ambiguities": list(
                        dict.fromkeys(
                            [
                                *result.ambiguities,
                                extraction.uncertainty_summary
                                or "Input extraction reported OCR uncertainty.",
                            ]
                        )
                    ),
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
            reasoning=result,
            uncertainty_inherited=uncertainty_inherited,
            usage=usage,
        )
