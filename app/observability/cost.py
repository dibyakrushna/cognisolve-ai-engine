"""Pricing-config-driven, stateless, Decimal-accurate cost estimation.

All pricing rates are explicitly expressed in **USD per 1 million tokens**.
Unknown pricing or missing token counts always yield `None` (unknown cost),
which is strictly distinct from a known zero cost (`0.0`).

Memory safety:
`ConfiguredCostTracker` holds NO unbounded per-request history list. It performs
pure stateless calculations and emits sanitized structured logs on record.
"""

from decimal import ROUND_HALF_UP, Decimal
import json

from pydantic import BaseModel, Field, ValidationError

from app.core.logging import get_logger
from app.observability.metrics import CostEstimate, CostTracker, TokenUsage

logger = get_logger(__name__)

_ONE_MILLION = Decimal("1000000")
_COST_QUANTUM = Decimal("0.00000001")  # 8 decimal places (ROUND_HALF_UP)


class ModelPricing(BaseModel):
    """Explicit cost rates per 1 million tokens for a provider/model pair."""

    input_per_1m_usd: float = Field(..., ge=0.0)
    output_per_1m_usd: float = Field(..., ge=0.0)


class PricingConfig(BaseModel):
    """Explicit pricing table keyed by '<provider>:<model>' (or '<provider>:*' fallback)."""

    currency: str = Field(default="USD", min_length=3, max_length=3)
    models: dict[str, ModelPricing] = Field(default_factory=dict)


def parse_pricing_config(raw_json: str | None) -> PricingConfig:
    """Safely parse MODEL_PRICING_JSON into PricingConfig without fabricating rates."""
    if not raw_json or not raw_json.strip():
        return PricingConfig()
    try:
        payload = json.loads(raw_json)
        if not isinstance(payload, dict):
            raise ValueError("MODEL_PRICING_JSON must be a JSON object.")
        if "models" in payload and isinstance(payload["models"], dict):
            return PricingConfig.model_validate(payload)
        return PricingConfig(models=payload)
    except (json.JSONDecodeError, ValidationError, ValueError) as exc:
        logger.warning(
            "Invalid MODEL_PRICING_JSON; cost estimation will return None",
            extra={"error_type": type(exc).__name__},
        )
        return PricingConfig()


class ConfiguredCostTracker(CostTracker):
    """Stateless, memory-safe cost tracker using Decimal arithmetic."""

    def __init__(self, pricing_config: PricingConfig | None = None) -> None:
        self._pricing = pricing_config or PricingConfig()

    def _lookup_pricing(self, provider: str, model: str) -> ModelPricing | None:
        exact_key = f"{provider}:{model}"
        if exact_key in self._pricing.models:
            return self._pricing.models[exact_key]
        default_key = f"{provider}:*"
        return self._pricing.models.get(default_key)

    def estimate_optional(
        self,
        *,
        provider: str,
        model: str,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> CostEstimate | None:
        """Return CostEstimate only when pricing and valid token counts are known."""
        if input_tokens is None or output_tokens is None:
            return None
        if isinstance(input_tokens, bool) or isinstance(output_tokens, bool):
            return None
        if input_tokens < 0 or output_tokens < 0:
            logger.warning(
                "Negative token count rejected by cost estimator",
                extra={"provider": provider, "model": model},
            )
            return None

        entry = self._lookup_pricing(provider, model)
        if entry is None:
            return None

        input_cost = (
            (Decimal(input_tokens) * Decimal(str(entry.input_per_1m_usd))) / _ONE_MILLION
        ).quantize(_COST_QUANTUM, rounding=ROUND_HALF_UP)
        output_cost = (
            (Decimal(output_tokens) * Decimal(str(entry.output_per_1m_usd))) / _ONE_MILLION
        ).quantize(_COST_QUANTUM, rounding=ROUND_HALF_UP)

        return CostEstimate(
            provider=provider,
            model=model,
            currency=self._pricing.currency,
            input_cost=float(input_cost),
            output_cost=float(output_cost),
        )

    def estimate_cost(self, usage: TokenUsage) -> CostEstimate:
        estimate = self.estimate_optional(
            provider=usage.provider,
            model=usage.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )
        if estimate is None:
            raise ValueError(
                f"Cost cannot be estimated for '{usage.provider}:{usage.model}' "
                "(missing pricing or invalid token usage)."
            )
        return estimate

    async def record_usage(self, usage: TokenUsage, estimate: CostEstimate) -> None:
        """Emit sanitized cost telemetry without retaining records in memory."""
        logger.debug(
            "AI token cost estimated",
            extra={
                "provider": estimate.provider,
                "model": estimate.model,
                "currency": estimate.currency,
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "total_cost": estimate.total_cost,
            },
        )
