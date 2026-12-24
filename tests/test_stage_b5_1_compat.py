"""Stage B5.1 deterministic mocked unit tests for OpenAI v2.0.0 compatibility & failure paths."""

import json
from types import SimpleNamespace

import pytest

from app.core.config import Settings
from app.core.exceptions import ProviderResponseError, ProviderTimeoutError
from app.providers.base import ProviderRequest
from app.providers.openai import OpenAIReasoningProvider
from app.reasoning.prompts import (
    REASONING_PROMPT_VERSION,
    REASONING_PROMPT_VERSION_V2,
    get_reasoning_response_schema,
)
from app.reasoning.service import (
    MAX_IR_JSON_BYTES,
    parse_reasoning_result_with_ir_status,
)
from evals.runners.b5_1_live_compat import build_b5_1_cases


class _MockChatCompletions:
    def __init__(self, *, content: str | None = None, exc: BaseException | None = None) -> None:
        self._content = content
        self._exc = exc
        self.last_kwargs: dict | None = None

    async def create(self, **kwargs):
        self.last_kwargs = kwargs
        if self._exc is not None:
            raise self._exc
        return SimpleNamespace(
            model=kwargs["model"],
            choices=[SimpleNamespace(message=SimpleNamespace(content=self._content))],
            usage=SimpleNamespace(prompt_tokens=120, completion_tokens=60, total_tokens=180),
        )


def _mock_provider(completions: _MockChatCompletions) -> OpenAIReasoningProvider:
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions),
        close=_noop_close,
    )
    return OpenAIReasoningProvider(
        api_key=None,
        model="gpt-4.1",
        timeout_seconds=2.0,
        max_retries=0,
        client=client,
    )


async def _noop_close() -> None:
    return None


def test_production_default_remains_v1_and_cases_count_is_bounded() -> None:
    assert REASONING_PROMPT_VERSION == "1.0.0"
    assert REASONING_PROMPT_VERSION_V2 == "2.0.0"
    assert Settings().reasoning_prompt_version == "1.0.0"
    assert len(build_b5_1_cases()) == 8


def test_v2_schema_includes_verification_ir_and_defs() -> None:
    schema = get_reasoning_response_schema()
    assert "verification_ir" in schema["properties"]
    defs = schema.get("$defs", {})
    assert "VerificationIR" in defs
    assert "EvaluateExpressionClaim" in defs
    assert "SolveEquationClaim" in defs
    assert "EquivalenceClaim" in defs
    assert "ProgressionClaim" in defs


@pytest.mark.asyncio
async def test_provider_handles_refusal_truncation_and_timeout_safely() -> None:
    # 1. Refusal / empty content -> ProviderResponseError
    p_refuse = _mock_provider(_MockChatCompletions(content=""))
    with pytest.raises(ProviderResponseError):
        await p_refuse.reason(ProviderRequest(model="gpt-4.1", prompt="hi", metadata={}))

    # 2. Truncated malformed JSON -> ProviderResponseError in parser
    with pytest.raises(ProviderResponseError):
        parse_reasoning_result_with_ir_status('{"interpreted_question": "unterminated')

    # 3. Provider timeout -> ProviderTimeoutError
    p_to = _mock_provider(_MockChatCompletions(exc=TimeoutError("timed out")))
    with pytest.raises(ProviderTimeoutError):
        await p_to.reason(ProviderRequest(model="gpt-4.1", prompt="hi", metadata={}))


def test_missing_malformed_and_oversized_ir_classified_conservatively() -> None:
    base = {
        "interpreted_question": "Solve x = 1",
        "proposed_final_answer": "1",
        "solution_status": "solved",
    }
    _, s_miss = parse_reasoning_result_with_ir_status(json.dumps(base))
    assert s_miss == "missing"

    _, s_bad = parse_reasoning_result_with_ir_status(
        json.dumps({**base, "verification_ir": {"claims": "invalid"}})
    )
    assert s_bad == "invalid"

    _, s_big = parse_reasoning_result_with_ir_status(
        json.dumps({**base, "verification_ir": {"x": "a" * (MAX_IR_JSON_BYTES + 10)}})
    )
    assert s_big == "invalid"


def test_b5_2_prompt_v2_documents_exact_id_contract() -> None:
    from app.extraction.schemas import ExtractedQuestion
    from app.reasoning.prompts import build_reasoning_prompts
    from app.verification.ir import (
        PremiseNode,
        ProposedAssumption,
        SolveEquationClaim,
        VerificationIR,
    )

    ext = ExtractedQuestion(question_text="Solve x = 1", mathematical_expressions=["x = 1"])
    _, v2_sys, _ = build_reasoning_prompts(ext, prompt_version=REASONING_PROMPT_VERSION_V2)

    assert "^p_[a-z0-9_]{1,24}$" in v2_sys
    assert "^a_[a-z0-9_]{1,24}$" in v2_sys
    assert "^c_[a-z0-9_]{1,24}$" in v2_sys
    assert "final_claim_id" in v2_sys
    assert "unique" in v2_sys.lower()
    assert "premise_1" in v2_sys
    assert "assumption_1" in v2_sys
    assert "claim_1" in v2_sys

    # Verify documented patterns match actual Pydantic field constraints.
    assert PremiseNode.model_fields["premise_id"].metadata[0].pattern == "^p_[a-z0-9_]{1,24}$"
    assert (
        ProposedAssumption.model_fields["assumption_id"].metadata[0].pattern
        == "^a_[a-z0-9_]{1,24}$"
    )
    assert SolveEquationClaim.model_fields["claim_id"].metadata[0].pattern == "^c_[a-z0-9_]{1,24}$"
    assert VerificationIR.model_fields["final_claim_id"].metadata[0].pattern == "^c_[a-z0-9_]{1,24}$"
