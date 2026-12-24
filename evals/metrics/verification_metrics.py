"""Aggregate SymPy deterministic verification metrics."""

from pydantic import BaseModel, Field

from app.verification.schemas import VerificationResult, VerificationStatus


class VerificationRateMetrics(BaseModel):
    """Distribution of VERIFIED, INCORRECT, and UNVERIFIABLE outcomes."""

    total_checked: int = Field(..., ge=0)
    verified_count: int = Field(default=0, ge=0)
    incorrect_count: int = Field(default=0, ge=0)
    unverifiable_count: int = Field(default=0, ge=0)
    verified_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    incorrect_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    unverifiable_rate: float | None = Field(default=None, ge=0.0, le=1.0)


def compute_verification_metrics(results: list[VerificationResult]) -> VerificationRateMetrics:
    """Compute exact verification status rates without fabricating missing outcomes."""
    total = len(results)
    if total == 0:
        return VerificationRateMetrics(total_checked=0)

    verified = sum(1 for r in results if r.status == VerificationStatus.VERIFIED)
    incorrect = sum(1 for r in results if r.status == VerificationStatus.INCORRECT)
    unverifiable = sum(1 for r in results if r.status == VerificationStatus.UNVERIFIABLE)

    return VerificationRateMetrics(
        total_checked=total,
        verified_count=verified,
        incorrect_count=incorrect,
        unverifiable_count=unverifiable,
        verified_rate=round(verified / total, 6),
        incorrect_rate=round(incorrect / total, 6),
        unverifiable_rate=round(unverifiable / total, 6),
    )
