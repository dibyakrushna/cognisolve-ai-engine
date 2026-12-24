"""Stage B1: Python-owned deterministic source catalog for ExtractedQuestion.

Source IDs and SHA-256 content hashes are minted exclusively by Python after
extraction. The reasoning LLM may reference `source_id` strings, never invent them
or supply authoritative hashes.
"""

from enum import Enum
import hashlib
import re

from pydantic import BaseModel, ConfigDict, Field

from app.extraction.schemas import ExtractedQuestion


class SourceKind(str, Enum):
    """Origin category of an indexed source span."""

    QUESTION_TEXT = "question_text"
    MATH_EXPRESSION = "mathematical_expression"
    TABLE_CELL = "table_cell"
    DIAGRAM_DESCRIPTION = "diagram_description"
    MCQ_OPTION = "mcq_option"


class SourceSpan(BaseModel):
    """Immutable Python-minted source entry (read-only to reasoning models)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str = Field(..., pattern=r"^src_[a-z0-9_]{1,32}$")
    kind: SourceKind
    text: str = Field(..., min_length=1, max_length=2000)
    content_hash: str = Field(..., min_length=64, max_length=64)
    is_uncertain: bool = False
    is_placeholder: bool = False


class SourceCatalog(BaseModel):
    """Deterministic lookup catalog built strictly from an ExtractedQuestion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    catalog_id: str = Field(..., min_length=64, max_length=64)
    spans: dict[str, SourceSpan] = Field(default_factory=dict)

    def get(self, source_id: str) -> SourceSpan | None:
        return self.spans.get(source_id)


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_for_uncertainty(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _safe_label_slug(raw_label: str, fallback_idx: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", raw_label.strip().lower()).strip("_")
    if not slug:
        return str(fallback_idx)
    return slug[:16]


def build_source_catalog(extraction: ExtractedQuestion) -> SourceCatalog:
    """Build a deterministic SourceCatalog with stable IDs and SHA-256 digests."""
    spans: dict[str, SourceSpan] = {}

    uncertain_hints: list[str] = []
    for region in extraction.uncertain_regions:
        if region.raw_hint and region.raw_hint.strip():
            uncertain_hints.append(_normalize_for_uncertainty(region.raw_hint))
    for missing in extraction.missing_or_unreadable_regions:
        if missing.strip():
            uncertain_hints.append(_normalize_for_uncertainty(missing))

    def _span_is_uncertain(text: str, explicit_flag: bool = False) -> bool:
        if explicit_flag or extraction.has_uncertainty:
            return True
        norm = _normalize_for_uncertainty(text)
        return any(hint and (hint in norm or norm in hint) for hint in uncertain_hints)

    def _add(
        source_id: str,
        kind: SourceKind,
        text: str,
        explicit_uncertain: bool = False,
        is_placeholder: bool = False,
    ) -> None:
        cleaned = text.strip()
        if not cleaned:
            return
        spans[source_id] = SourceSpan(
            source_id=source_id,
            kind=kind,
            text=cleaned,
            content_hash=_sha256_hex(f"{kind.value}:{source_id}:{cleaned}"),
            is_uncertain=_span_is_uncertain(cleaned, explicit_uncertain),
            is_placeholder=is_placeholder,
        )

    if extraction.question_text.strip():
        _add("src_qt_0", SourceKind.QUESTION_TEXT, extraction.question_text)

    for idx, expr in enumerate(extraction.mathematical_expressions):
        _add(f"src_expr_{idx}", SourceKind.MATH_EXPRESSION, expr)

    for idx, opt in enumerate(extraction.mcq_options):
        slug = _safe_label_slug(opt.label, idx)
        opt_id = f"src_opt_{slug}"
        if opt_id in spans:
            opt_id = f"src_opt_{slug}_{idx}"
        if opt.text.strip():
            _add(opt_id, SourceKind.MCQ_OPTION, opt.text, explicit_uncertain=opt.is_uncertain)
        else:
            # Preserve unreadable/empty MCQ option evidence as an explicit placeholder
            # so downstream grounding never mistakes it for real mathematical content.
            _add(
                opt_id,
                SourceKind.MCQ_OPTION,
                "[unreadable]",
                explicit_uncertain=True,
                is_placeholder=True,
            )

    for t_idx, table in enumerate(extraction.tables):
        for r_idx, row in enumerate(table.rows):
            for c_idx, cell in enumerate(row):
                _add(f"src_tbl_{t_idx}_{r_idx}_{c_idx}", SourceKind.TABLE_CELL, cell)

    for idx, diag in enumerate(extraction.diagram_descriptions):
        _add(f"src_diag_{idx}", SourceKind.DIAGRAM_DESCRIPTION, diag)

    catalog_material = "|".join(
        f"{sid}={spans[sid].content_hash}" for sid in sorted(spans.keys())
    )
    return SourceCatalog(
        catalog_id=_sha256_hex(catalog_material),
        spans=spans,
    )
