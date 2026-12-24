"""Pricing-config-driven cost estimation (returns None when pricing is absent)."""

from pydantic import BaseModel, Field

from app.observability.metrics import CostEstimate, CostTracker, TokenUsage


class ModelPricing(BaseModel):
    """Explicit USD cost per 1M tokens for a specific provider/model pair."""

    input_per_1m_usd: float = Field(..., ge=0.0)
    output_per_1m_usd: float = Field(..., ge=0.0)


class PricingConfig(BaseModel):
    """Explicit pricing table keyed by '<provider>:<model>'."""

    currency: str = Field(default="USD", min_length=3, max_length=3)
    models: dict[str, ModelPricing] = Field(default_factory=dict)


class ConfiguredCostTracker(CostTracker):
    """Estimates cost ONLY when reliable pricing configuration exists."""

    def __init__(self, pricing_config: PricingConfig | None = None) -> None:
        self._pricing = pricing_config or PricingConfig()
        self.recorded: list[tuple[TokenUsage, CostEstimate]] = []

    def estimate_optional(
        self,
        *,
        provider: str,
        model: str,
        input_tokens: int | None,
        output_tokens: int | None,
    ) -> CostEstimate | None:
        """Return CostEstimate only when both pricing and token counts are known."""
        if input_tokens is None or output_tokens is None:
            return None
        key = f"{provider}:{model}"
        entry = self._pricing.models.get(key)
        if entry is None:
            return None
        return CostEstimate(
            provider=provider,
            model=model,
            currency=self._pricing.currency,
            input_cost=round((input_tokens / 1_000_000.0) * entry.input_per_1m_usd, 8),
            output_cost=round((output_tokens / 1_000_000.0) * entry.output_per_1m_usd, 8),
        )

    def estimate_cost(self, usage: TokenUsage) -> CostEstimate:
        estimate = self.estimate_optional(
            provider=usage.provider,
            model=usage.model,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
        )
        if estimate is None:
            raise ValueError(f"No pricing configured for '{usage.provider}:{usage.model}'.")
        return estimate

    async def record_usage(self, usage: TokenUsage, estimate: CostEstimate) -> None:
        self.recorded.append((usage, estimate))
