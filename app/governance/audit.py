"""Audit decision exporters emitting redacted structured records (no DB)."""

from abc import ABC, abstractmethod

from app.core.logging import get_logger, sanitize_mapping
from app.governance.schemas import AuditDecision

logger = get_logger(__name__)


class AuditExporter(ABC):
    """Contract for exporting immutable-style governance AuditDecision records."""

    @abstractmethod
    async def export(self, decision: AuditDecision) -> None:
        """Emit a sanitized AuditDecision record."""


class StructuredLogAuditExporter(AuditExporter):
    """Default stateless exporter writing redacted AuditDecision events to logs."""

    async def export(self, decision: AuditDecision) -> None:
        sanitized = sanitize_mapping(decision.model_dump(mode="json"))
        logger.info(
            "Governance audit decision recorded",
            extra={
                "audit_id": sanitized.get("audit_id"),
                "decision": sanitized.get("decision"),
                "policy_version": sanitized.get("policy_version"),
                "correlation_id": sanitized.get("correlation_id"),
                "reasons": sanitized.get("reasons"),
                "finding_count": len(sanitized.get("findings") or []),
            },
        )
