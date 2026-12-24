"""Deterministic validation for structured Gemini extraction results."""

import json
import re

from pydantic import ValidationError

from app.core.exceptions import ProviderResponseError
from app.extraction.rich_schemas import (
    MAX_EVIDENCE_ITEMS,
    MAX_SHARED_CONTEXTS,
    MAX_SUB_QUESTIONS,
    MAX_TABLE_COLS,
    MAX_TABLE_ROWS,
    SharedContext,
    TranscriptionStatus,
)
from app.extraction.schemas import (
    ExtractedQuestion,
    ExtractionValidationIssue,
    ExtractionValidationResult,
    QuestionType,
)

# Conservative indicators that a question contains mathematical notation.
_MATH_INDICATOR_PATTERN = re.compile(
    r"([=+\-*/^√∫∑πθ]|\\frac|\\sqrt|\\int|\\sum|\b(solve|evaluate|simplify|integrate|"
    r"differentiate|derivative|equation|polynomial|quadratic|matrix|vector)\b)",
    re.IGNORECASE,
)


def parse_extracted_question(raw_content: str) -> ExtractedQuestion:
    """Parse and validate raw JSON string from provider into ExtractedQuestion."""
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise ProviderResponseError(
            "gemini",
            "Gemini extraction output is not valid JSON.",
        ) from exc

    if not isinstance(payload, dict):
        raise ProviderResponseError(
            "gemini",
            "Gemini extraction output must be a JSON object.",
        )

    try:
        return ExtractedQuestion.model_validate(payload)
    except ValidationError as exc:
        raise ProviderResponseError(
            "gemini",
            "Gemini extraction output failed schema validation.",
        ) from exc


def _has_dependency_cycle(graph: dict[str, list[str]]) -> list[str] | None:
    """Detect any cycle in a subquestion dependency graph using iterative DFS coloring."""
    # 0=unvisited, 1=visiting, 2=visited
    state: dict[str, int] = {}
    for start in sorted(graph):
        if state.get(start, 0) != 0:
            continue
        stack: list[tuple[str, int]] = [(start, 0)]
        state[start] = 1
        while stack:
            node, idx = stack[-1]
            neighbors = graph.get(node, [])
            if idx < len(neighbors):
                stack[-1] = (node, idx + 1)
                nxt = neighbors[idx]
                if nxt not in graph:
                    continue
                nxt_state = state.get(nxt, 0)
                if nxt_state == 1:
                    return [item[0] for item in stack] + [nxt]
                if nxt_state == 0:
                    state[nxt] = 1
                    stack.append((nxt, 0))
            else:
                state[node] = 2
                stack.pop()
    return None


def validate_shared_contexts(
    shared_contexts: list[SharedContext],
) -> tuple[set[str], list[ExtractionValidationIssue]]:
    """Validate page-level shared contexts (uniqueness, bounds, uncertainty)."""
    issues: list[ExtractionValidationIssue] = []
    seen_ids: set[str] = set()

    if len(shared_contexts) > MAX_SHARED_CONTEXTS:
        issues.append(
            ExtractionValidationIssue(
                code="TOO_MANY_SHARED_CONTEXTS",
                severity="error",
                field="shared_contexts",
                message=(
                    f"Shared context count ({len(shared_contexts)}) exceeds maximum "
                    f"of {MAX_SHARED_CONTEXTS}."
                ),
            )
        )

    for idx, ctx in enumerate(shared_contexts):
        if ctx.context_id in seen_ids:
            issues.append(
                ExtractionValidationIssue(
                    code="DUPLICATE_SHARED_CONTEXT_ID",
                    severity="error",
                    field=f"shared_contexts[{idx}].context_id",
                    message=f"Duplicate shared context ID '{ctx.context_id}'.",
                )
            )
        seen_ids.add(ctx.context_id)
        if ctx.is_uncertain or ctx.transcription_status == TranscriptionStatus.UNCERTAIN:
            issues.append(
                ExtractionValidationIssue(
                    code="UNCERTAIN_SHARED_CONTEXT",
                    severity="warning",
                    field=f"shared_contexts[{idx}]",
                    message=f"Shared context '{ctx.context_id}' is marked uncertain.",
                )
            )
    return seen_ids, issues


def validate_extraction(
    extraction: ExtractedQuestion,
    *,
    available_shared_context_ids: set[str] | None = None,
) -> ExtractionValidationResult:
    """Run deterministic completeness, uncertainty, and Stage C3 rich-structure checks."""
    issues: list[ExtractionValidationIssue] = []

    question_text = extraction.question_text.strip()
    if not question_text:
        issues.append(
            ExtractionValidationIssue(
                code="EMPTY_QUESTION_TEXT",
                severity="error",
                field="question_text",
                message="Extracted question text is empty.",
            )
        )

    # MCQ completeness checks
    options = extraction.mcq_options
    if extraction.question_type == QuestionType.MCQ and not options:
        issues.append(
            ExtractionValidationIssue(
                code="MISSING_MCQ_OPTIONS",
                severity="warning",
                field="mcq_options",
                message="Question is classified as MCQ but no options were extracted.",
            )
        )
    elif options:
        if len(options) < 2:
            issues.append(
                ExtractionValidationIssue(
                    code="INCOMPLETE_MCQ_OPTIONS",
                    severity="warning",
                    field="mcq_options",
                    message=f"Only {len(options)} MCQ option extracted; expected at least 2.",
                )
            )
        seen_labels: set[str] = set()
        seen_texts: dict[str, str] = {}
        for idx, opt in enumerate(options):
            normalized_label = opt.label.strip().upper()
            if normalized_label in seen_labels:
                issues.append(
                    ExtractionValidationIssue(
                        code="DUPLICATE_MCQ_LABEL",
                        severity="warning",
                        field=f"mcq_options[{idx}].label",
                        message=f"Duplicate MCQ option label '{opt.label}'.",
                    )
                )
            seen_labels.add(normalized_label)

            if not opt.text.strip():
                issues.append(
                    ExtractionValidationIssue(
                        code="EMPTY_MCQ_OPTION_TEXT",
                        severity="warning",
                        field=f"mcq_options[{idx}].text",
                        message=f"MCQ option '{opt.label}' has empty text.",
                    )
                )
            else:
                norm_text = re.sub(r"[\s,]+", "", opt.text.strip().lower())
                if norm_text in seen_texts:
                    issues.append(
                        ExtractionValidationIssue(
                            code="DUPLICATE_MCQ_OPTION_TEXT",
                            severity="warning",
                            field=f"mcq_options[{idx}].text",
                            message=(
                                f"MCQ option '{opt.label}' has the same normalized text as "
                                f"option '{seen_texts[norm_text]}'; possible OCR digit duplication."
                            ),
                        )
                    )
                else:
                    seen_texts[norm_text] = opt.label
            if opt.is_uncertain:
                issues.append(
                    ExtractionValidationIssue(
                        code="UNCERTAIN_MCQ_OPTION",
                        severity="warning",
                        field=f"mcq_options[{idx}]",
                        message=f"MCQ option '{opt.label}' was flagged as uncertain.",
                    )
                )

    # Mathematical expression presence check
    if (
        question_text
        and not extraction.mathematical_expressions
        and _MATH_INDICATOR_PATTERN.search(question_text)
    ):
        issues.append(
            ExtractionValidationIssue(
                code="MISSING_MATH_EXPRESSIONS",
                severity="info",
                field="mathematical_expressions",
                message=(
                    "Question text appears to contain mathematical content, "
                    "but no entries were listed in mathematical_expressions."
                ),
            )
        )

    # Explicit uncertainty and unreadable region checks
    if extraction.missing_or_unreadable_regions:
        issues.append(
            ExtractionValidationIssue(
                code="UNREADABLE_REGIONS",
                severity="warning",
                field="missing_or_unreadable_regions",
                message="One or more regions were reported as missing or unreadable.",
            )
        )

    if extraction.uncertain_regions or extraction.has_uncertainty:
        issues.append(
            ExtractionValidationIssue(
                code="UNCERTAIN_EXTRACTION",
                severity="warning",
                field="uncertain_regions",
                message=(
                    extraction.uncertainty_summary
                    or "Extractor reported uncertainty in transcribed content."
                ),
            )
        )

    # Stage C3: table dimension & bound checks
    for t_idx, table in enumerate(extraction.tables):
        if len(table.rows) > MAX_TABLE_ROWS:
            issues.append(
                ExtractionValidationIssue(
                    code="TABLE_TOO_MANY_ROWS",
                    severity="error",
                    field=f"tables[{t_idx}].rows",
                    message=f"Table row count ({len(table.rows)}) exceeds limit {MAX_TABLE_ROWS}.",
                )
            )
        expected_cols = len(table.headers) if table.headers else (
            len(table.rows[0]) if table.rows else 0
        )
        if expected_cols > MAX_TABLE_COLS:
            issues.append(
                ExtractionValidationIssue(
                    code="TABLE_TOO_MANY_COLS",
                    severity="error",
                    field=f"tables[{t_idx}]",
                    message=f"Table column count ({expected_cols}) exceeds limit {MAX_TABLE_COLS}.",
                )
            )
        for r_idx, row in enumerate(table.rows):
            if expected_cols and len(row) != expected_cols:
                issues.append(
                    ExtractionValidationIssue(
                        code="TABLE_ROW_DIMENSION_MISMATCH",
                        severity="warning",
                        field=f"tables[{t_idx}].rows[{r_idx}]",
                        message=(
                            f"Table row {r_idx} has {len(row)} cells; expected {expected_cols}."
                        ),
                    )
                )

    # Stage C3: evidence items uniqueness, bounds, and uncertainty
    known_evidence_ids: set[str] = set()
    if len(extraction.evidence_items) > MAX_EVIDENCE_ITEMS:
        issues.append(
            ExtractionValidationIssue(
                code="TOO_MANY_EVIDENCE_ITEMS",
                severity="error",
                field="evidence_items",
                message=(
                    f"Evidence item count ({len(extraction.evidence_items)}) exceeds limit "
                    f"{MAX_EVIDENCE_ITEMS}."
                ),
            )
        )
    for e_idx, item in enumerate(extraction.evidence_items):
        if item.evidence_id in known_evidence_ids:
            issues.append(
                ExtractionValidationIssue(
                    code="DUPLICATE_EVIDENCE_ID",
                    severity="error",
                    field=f"evidence_items[{e_idx}].evidence_id",
                    message=f"Duplicate evidence ID '{item.evidence_id}'.",
                )
            )
        known_evidence_ids.add(item.evidence_id)
        if item.is_uncertain or item.transcription_status == TranscriptionStatus.UNCERTAIN:
            issues.append(
                ExtractionValidationIssue(
                    code="UNCERTAIN_EVIDENCE",
                    severity="warning",
                    field=f"evidence_items[{e_idx}]",
                    message=f"Evidence item '{item.evidence_id}' is marked uncertain.",
                )
            )

    # Stage C3: question-level shared context reference validation
    known_ctx_ids = available_shared_context_ids or set()
    for ctx_id in extraction.shared_context_ids:
        if ctx_id not in known_ctx_ids:
            issues.append(
                ExtractionValidationIssue(
                    code="DANGLING_SHARED_CONTEXT_REF",
                    severity="error",
                    field="shared_context_ids",
                    message=f"Referenced shared context ID '{ctx_id}' does not exist.",
                )
            )

    # Stage C3: multipart subquestion uniqueness, references, and cycle detection
    if len(extraction.sub_questions) > MAX_SUB_QUESTIONS:
        issues.append(
            ExtractionValidationIssue(
                code="TOO_MANY_SUB_QUESTIONS",
                severity="error",
                field="sub_questions",
                message=(
                    f"Subquestion count ({len(extraction.sub_questions)}) exceeds limit "
                    f"{MAX_SUB_QUESTIONS}."
                ),
            )
        )
    sub_ids: set[str] = set()
    dep_graph: dict[str, list[str]] = {}
    for s_idx, sub in enumerate(extraction.sub_questions):
        if sub.sub_question_id in sub_ids:
            issues.append(
                ExtractionValidationIssue(
                    code="DUPLICATE_SUB_QUESTION_ID",
                    severity="error",
                    field=f"sub_questions[{s_idx}].sub_question_id",
                    message=f"Duplicate subquestion ID '{sub.sub_question_id}'.",
                )
            )
        sub_ids.add(sub.sub_question_id)
        dep_graph[sub.sub_question_id] = list(sub.depends_on)
        if sub.is_uncertain:
            issues.append(
                ExtractionValidationIssue(
                    code="UNCERTAIN_SUB_QUESTION",
                    severity="warning",
                    field=f"sub_questions[{s_idx}]",
                    message=f"Subquestion '{sub.sub_question_id}' is marked uncertain.",
                )
            )
        for ctx_id in sub.shared_context_ids:
            if ctx_id not in known_ctx_ids:
                issues.append(
                    ExtractionValidationIssue(
                        code="DANGLING_SHARED_CONTEXT_REF",
                        severity="error",
                        field=f"sub_questions[{s_idx}].shared_context_ids",
                        message=(
                            f"Subquestion '{sub.sub_question_id}' references unknown "
                            f"shared context ID '{ctx_id}'."
                        ),
                    )
                )
        for ev_id in sub.evidence_ids:
            if ev_id not in known_evidence_ids:
                issues.append(
                    ExtractionValidationIssue(
                        code="DANGLING_EVIDENCE_REF",
                        severity="error",
                        field=f"sub_questions[{s_idx}].evidence_ids",
                        message=(
                            f"Subquestion '{sub.sub_question_id}' references unknown "
                            f"evidence ID '{ev_id}'."
                        ),
                    )
                )

    for s_idx, sub in enumerate(extraction.sub_questions):
        for dep_id in sub.depends_on:
            if dep_id == sub.sub_question_id:
                issues.append(
                    ExtractionValidationIssue(
                        code="SUB_QUESTION_SELF_DEPENDENCY",
                        severity="error",
                        field=f"sub_questions[{s_idx}].depends_on",
                        message=f"Subquestion '{sub.sub_question_id}' cannot depend on itself.",
                    )
                )
            elif dep_id not in sub_ids:
                issues.append(
                    ExtractionValidationIssue(
                        code="DANGLING_SUB_QUESTION_REF",
                        severity="error",
                        field=f"sub_questions[{s_idx}].depends_on",
                        message=(
                            f"Subquestion '{sub.sub_question_id}' depends on unknown "
                            f"subquestion ID '{dep_id}'."
                        ),
                    )
                )

    if dep_graph:
        cycle = _has_dependency_cycle(dep_graph)
        if cycle:
            issues.append(
                ExtractionValidationIssue(
                    code="SUB_QUESTION_DEPENDENCY_CYCLE",
                    severity="error",
                    field="sub_questions",
                    message=f"Cyclic subquestion dependency detected: {' -> '.join(cycle)}.",
                )
            )

    has_error = any(issue.severity == "error" for issue in issues)
    has_warning = any(issue.severity == "warning" for issue in issues)

    if has_error:
        status_value = "invalid"
        is_valid = False
        needs_review = True
    elif has_warning:
        status_value = "needs_review"
        is_valid = True
        needs_review = True
    else:
        status_value = "valid"
        is_valid = True
        needs_review = False

    return ExtractionValidationResult(
        is_valid=is_valid,
        needs_review=needs_review,
        status=status_value,
        issues=issues,
    )
