"""Async reasoning service wrapping OpenAIProvider with strict schema validation."""

import json
import math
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
    REASONING_PROMPT_VERSION_V3,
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
DEFAULT_MAX_PROVIDER_INPUT_BYTES = 98_304


def estimate_provider_input_budget(
    *,
    system_prompt: str,
    user_prompt: str,
    response_schema: dict[str, object],
) -> tuple[int, int]:
    """Return `(utf8_bytes, conservative_estimated_tokens)` for the full provider input.

    No heavyweight tokenizer dependency is installed; uses a conservative
    3-bytes-per-token upper-bound estimate over UTF-8 bytes of system prompt,
    user prompt, and serialized response schema.
    """
    schema_json = json.dumps(response_schema, ensure_ascii=False, separators=(",", ":"))
    total_bytes = (
        len(system_prompt.encode("utf-8"))
        + len(user_prompt.encode("utf-8"))
        + len(schema_json.encode("utf-8"))
    )
    estimated_tokens = math.ceil(total_bytes / 3.0)
    return total_bytes, estimated_tokens


def _find_hallucinated_ids(
    result: ReasoningResult,
    *,
    extraction: ExtractedQuestion,
    reasoning_context: ReasoningContext | None,
) -> list[str]:
    """Deterministically detect model-reported evidence/context IDs not supplied."""
    allowed_evidence = {e.evidence_id for e in extraction.evidence_items}
    allowed_contexts = set(extraction.shared_context_ids)
    if reasoning_context is not None:
        allowed_evidence.update(e.evidence_id for e in reasoning_context.evidence_items)
        allowed_contexts.update(c.context_id for c in reasoning_context.shared_contexts)

    bad: list[str] = []
    for ev_id in result.evidence_used_ids:
        if ev_id not in allowed_evidence:
            bad.append(f"Hallucinated evidence_used_id '{ev_id}'.")
    for ctx_id in result.shared_context_used_ids:
        if ctx_id not in allowed_contexts:
            bad.append(f"Hallucinated shared_context_used_id '{ctx_id}'.")
    for sub in result.sub_answers:
        for ev_id in sub.evidence_ids_used:
            if ev_id not in allowed_evidence:
                bad.append(
                    f"Hallucinated evidence_id '{ev_id}' in sub_answer '{sub.sub_question_id}'."
                )
    return bad


def _get_authoritative_sub_questions(
    extraction: ExtractedQuestion,
    reasoning_context: ReasoningContext | None,
):
    if reasoning_context is not None and reasoning_context.sub_questions:
        return tuple(reasoning_context.sub_questions)
    return tuple(extraction.sub_questions)


def _validate_sub_answers(
    result: ReasoningResult,
    *,
    extraction: ExtractedQuestion,
    reasoning_context: ReasoningContext | None = None,
) -> list[str]:
    """Deterministically validate model sub_answers against extracted SubQuestionNodes."""
    expected_nodes = _get_authoritative_sub_questions(extraction, reasoning_context)
    issues: list[str] = []

    if not expected_nodes:
        for sub in result.sub_answers:
            issues.append(
                f"Unexpected sub_answer '{sub.sub_question_id}' for non-multipart question."
            )
        return issues

    expected_sorted = sorted(expected_nodes, key=lambda s: s.order)
    expected_by_id = {sq.sub_question_id: sq for sq in expected_sorted}
    expected_order = [sq.sub_question_id for sq in expected_sorted]

    if not result.sub_answers:
        issues.append(
            "Missing sub_answers for multipart question "
            f"(expected: {', '.join(expected_order)})."
        )
        return issues

    seen_ids: set[str] = set()
    first_answer_by_id: dict[str, object] = {}
    returned_known_order: list[str] = []

    for sub in result.sub_answers:
        sid = sub.sub_question_id
        if sid not in expected_by_id:
            issues.append(f"Unknown sub_question_id '{sid}' in sub_answers.")
            continue
        if sid in seen_ids:
            issues.append(f"Duplicate sub_question_id '{sid}' in sub_answers.")
            continue
        seen_ids.add(sid)
        first_answer_by_id[sid] = sub
        returned_known_order.append(sid)

        exp = expected_by_id[sid]
        if sub.label.strip() != exp.label.strip():
            issues.append(
                f"Label mismatch for sub_question_id '{sid}': "
                f"got '{sub.label}', expected '{exp.label}'."
            )
        for dep_id in sub.depends_on:
            if dep_id not in expected_by_id:
                issues.append(
                    f"Unknown dependency ID '{dep_id}' in sub_answer '{sid}'."
                )
        if set(sub.depends_on) != set(exp.depends_on):
            issues.append(
                f"Dependency mismatch for sub_answer '{sid}': "
                f"got {sorted(sub.depends_on)}, expected {sorted(exp.depends_on)}."
            )

    missing_ids = [sid for sid in expected_order if sid not in seen_ids]
    if missing_ids:
        issues.append(
            f"Missing expected sub_answer(s): {', '.join(missing_ids)}."
        )

    expected_present_order = [sid for sid in expected_order if sid in seen_ids]
    if returned_known_order != expected_present_order:
        issues.append(
            f"Sub_answer ordering mismatch: got {returned_known_order}, "
            f"expected {expected_present_order}."
        )

    # Check authoritative prerequisite status for every SOLVED dependent subanswer.
    for sid in returned_known_order:
        exp = expected_by_id[sid]
        ans = first_answer_by_id[sid]
        if getattr(ans, "status", None) != SolutionStatus.SOLVED:
            continue
        for prereq_id in exp.depends_on:
            prereq_ans = first_answer_by_id.get(prereq_id)
            if prereq_ans is None:
                issues.append(
                    f"Dependent sub_answer '{sid}' is SOLVED while prerequisite "
                    f"'{prereq_id}' is missing."
                )
            elif getattr(prereq_ans, "status", None) != SolutionStatus.SOLVED:
                prereq_status = getattr(prereq_ans, "status").value
                issues.append(
                    f"Dependent sub_answer '{sid}' is SOLVED while prerequisite "
                    f"'{prereq_id}' is '{prereq_status}'."
                )

    return issues


def _downgrade_unresolved_dependents(
    result: ReasoningResult,
    *,
    extraction: ExtractedQuestion,
    reasoning_context: ReasoningContext | None = None,
) -> ReasoningResult:
    """Downgrade ONLY dependent subanswers marked SOLVED with missing/unresolved prereqs."""
    expected_nodes = _get_authoritative_sub_questions(extraction, reasoning_context)
    if not expected_nodes or not result.sub_answers:
        return result
    expected_by_id = {sq.sub_question_id: sq for sq in expected_nodes}
    first_by_id: dict[str, object] = {}
    for sub in result.sub_answers:
        if sub.sub_question_id not in first_by_id:
            first_by_id[sub.sub_question_id] = sub

    updated = []
    changed = False
    for sub in result.sub_answers:
        exp = expected_by_id.get(sub.sub_question_id)
        if exp is None or sub.status != SolutionStatus.SOLVED or not exp.depends_on:
            updated.append(sub)
            continue
        bad_prereqs = []
        for pid in exp.depends_on:
            pans = first_by_id.get(pid)
            if pans is None or getattr(pans, "status", None) != SolutionStatus.SOLVED:
                bad_prereqs.append(pid)
        if bad_prereqs:
            changed = True
            note = (
                f"Downgraded to ambiguous because prerequisite(s) "
                f"{', '.join(bad_prereqs)} are missing or unresolved."
            )
            updated.append(
                sub.model_copy(
                    update={
                        "status": SolutionStatus.AMBIGUOUS,
                        "ambiguities": list(dict.fromkeys([*sub.ambiguities, note])),
                    }
                )
            )
        else:
            updated.append(sub)
    return result.model_copy(update={"sub_answers": updated}) if changed else result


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
        max_provider_input_bytes: int = DEFAULT_MAX_PROVIDER_INPUT_BYTES,
    ) -> None:
        self._provider = provider
        self._model_name = model_name
        self._prompt_version = prompt_version
        self._max_provider_input_bytes = max(1, max_provider_input_bytes)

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
            reasoning_context=(
                reasoning_context
                if self._prompt_version == REASONING_PROMPT_VERSION_V3
                else None
            ),
        )
        schema = get_reasoning_response_schema()

        # Stage C4.2 aggregate provider-input budget check BEFORE provider submission.
        input_bytes, estimated_tokens = estimate_provider_input_budget(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_schema=schema,
        )
        if input_bytes > self._max_provider_input_bytes:
            reason = (
                f"Aggregate provider input ({input_bytes} UTF-8 bytes, "
                f"~{estimated_tokens} tokens) exceeds configured budget "
                f"({self._max_provider_input_bytes} bytes); request withheld without "
                "silent truncation."
            )
            logger.warning(
                "Reasoning request blocked by aggregate input budget",
                extra={
                    "request_id": req_id,
                    "input_bytes": input_bytes,
                    "estimated_tokens": estimated_tokens,
                    "max_provider_input_bytes": self._max_provider_input_bytes,
                    "prompt_version": prompt_version,
                },
            )
            insufficient = ReasoningResult(
                interpreted_question=extraction.question_text or "[empty question]",
                proposed_final_answer=None,
                solution_status=SolutionStatus.AMBIGUOUS,
                ambiguities=[reason],
                insufficiency_reason=reason,
            )
            return ReasoningResponse(
                request_id=req_id,
                solution_status=SolutionStatus.AMBIGUOUS,
                deterministic_verified=False,
                verification_status="not_verified",
                ir_parse_status="missing",
                reasoning=insufficient,
                uncertainty_inherited=True,
                usage=ReasoningUsageMetadata(
                    provider="openai",
                    model=self._model_name,
                    prompt_version=prompt_version,
                    input_tokens=None,
                    output_tokens=None,
                    total_tokens=None,
                    latency_ms=0.0,
                    retry_count=0,
                ),
            )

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
        hallucinated_id_issues = _find_hallucinated_ids(
            result,
            extraction=extraction,
            reasoning_context=reasoning_context,
        )
        sub_answer_issues = _validate_sub_answers(
            result,
            extraction=extraction,
            reasoning_context=reasoning_context,
        )
        result = _downgrade_unresolved_dependents(
            result,
            extraction=extraction,
            reasoning_context=reasoning_context,
        )
        integrity_issues = [*hallucinated_id_issues, *sub_answer_issues]
        base_uncertainty = (
            extraction.has_uncertainty
            or bool(extraction.uncertain_regions)
            or bool(extraction.missing_or_unreadable_regions)
        )
        ctx_conservative = bool(
            reasoning_context is not None and reasoning_context.requires_conservative_status
        )
        uncertainty_inherited = base_uncertainty or ctx_conservative or bool(integrity_issues)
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
            notes.extend(integrity_issues)
            if not notes:
                notes.append("Input extraction reported OCR uncertainty.")
            ext_insuff = result.insufficiency_reason
            if integrity_issues:
                joined_issues = "; ".join(integrity_issues)
                ext_insuff = f"{ext_insuff}; {joined_issues}" if ext_insuff else joined_issues
            result = result.model_copy(
                update={
                    "solution_status": SolutionStatus.AMBIGUOUS,
                    "ambiguities": list(dict.fromkeys([*result.ambiguities, *notes])),
                    "insufficiency_reason": ext_insuff,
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
