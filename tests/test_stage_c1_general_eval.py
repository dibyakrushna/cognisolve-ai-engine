"""Stage C1 unit and integrity tests for v3_general datasets, metrics, and runner."""

from pathlib import Path

from evals.metrics.general_metrics import (
    compute_chemical_notation_fidelity,
    compute_code_formatting_fidelity,
    compute_element_recall,
    compute_percentile,
    compute_verification_integrity,
    evaluate_general_answer,
)
from evals.runners.general_eval_runner import (
    ALL_DOMAINS,
    ALL_SPLITS,
    DEFAULT_DATASET_DIR,
    GeneralEvalRecord,
    format_summary,
    load_split_records,
    run_offline_evaluation,
    save_report,
    validate_splits,
)


def test_v3_general_splits_balanced_and_independent() -> None:
    all_records: list[GeneralEvalRecord] = []
    for sp in ALL_SPLITS:
        records = load_split_records(DEFAULT_DATASET_DIR, sp)
        assert len(records) == 55, f"Expected 55 records in {sp}, got {len(records)}"
        all_records.extend(records)

    assert len(all_records) == 165
    report = validate_splits(all_records)
    assert report.valid, f"Split validation failed: {report.errors}"
    assert report.duplicate_case_ids == []
    assert report.cross_split_question_overlaps == []
    assert report.missing_provenance_ids == []
    assert report.missing_ground_truth_ids == []
    assert report.counts_by_split == {"dev": 55, "holdout": 55, "validation": 55}
    for sp in ALL_SPLITS:
        for domain in ALL_DOMAINS:
            assert report.counts_by_split_domain[sp][domain] == 5


def test_validate_splits_detects_duplicates_and_overlaps() -> None:
    r1 = GeneralEvalRecord(
        case_id="dup_1",
        split="dev",
        domain="mathematics_algebra",
        task_type="linear_equation",
        question_text="Solve for x: 2x = 8.",
        expected_answer="4",
        evaluation_mode="numeric_tolerance",
        expected_verification_applicable=True,
        expected_deterministic_verification=True,
        ground_truth_provenance="test",
    )
    r2 = r1.model_copy(update={"split": "holdout"})
    report = validate_splits([r1, r2])
    assert not report.valid
    assert "dup_1" in report.duplicate_case_ids
    assert len(report.cross_split_question_overlaps) == 1


def test_missing_ground_truth_never_counts_as_correct() -> None:
    res = evaluate_general_answer(
        evaluation_mode="exact_normalized",
        expected_answer=None,
        actual_answer="42",
    )
    assert res.status == "missing_ground_truth"

    res_mcq = evaluate_general_answer(
        evaluation_mode="mcq_exact",
        expected_answer="Mars",
        expected_mcq_option=None,
        actual_mcq_option="B",
        actual_answer="Mars",
    )
    assert res_mcq.status == "missing_ground_truth"


def test_manual_or_rubric_never_fabricated() -> None:
    res = evaluate_general_answer(
        evaluation_mode="manual_or_rubric_required",
        expected_answer="Some rubric summary",
        actual_answer="Some rubric summary",
    )
    assert res.status == "manual_or_rubric_required"


def test_answer_modes_numeric_symbolic_mcq() -> None:
    num_ok = evaluate_general_answer(
        evaluation_mode="numeric_tolerance",
        expected_answer="12.0",
        actual_answer="12 m/s",
        numeric_tolerance=1e-4,
    )
    assert num_ok.status == "correct"

    num_bad = evaluate_general_answer(
        evaluation_mode="numeric_tolerance",
        expected_answer="12.0",
        actual_answer="13.5",
        numeric_tolerance=1e-4,
    )
    assert num_bad.status == "incorrect"

    sym_ok = evaluate_general_answer(
        evaluation_mode="symbolic_equivalence",
        expected_answer="a**2 + 6*a + 9",
        actual_answer="(a + 3)**2",
    )
    assert sym_ok.status == "correct"
    assert sym_ok.symbolic_match is True

    mcq_ok = evaluate_general_answer(
        evaluation_mode="mcq_exact",
        expected_answer="Ohm",
        expected_mcq_option="B",
        actual_mcq_option="(b)",
        actual_answer="Ohm",
    )
    assert mcq_ok.status == "correct"


def test_fidelity_and_percentile_helpers() -> None:
    assert compute_code_formatting_fidelity("def f():\n    return 1", "```python\ndef f():\n    return 1\n```") == 1.0
    assert compute_chemical_notation_fidelity(["2H2", "O2", "->"], "Balance 2H2 + O2 -> 2H2O") == 1.0
    assert compute_element_recall(["(a)", "(b)"], "Solve (a) x and (b) y") == 1.0
    assert compute_percentile([], 50.0) is None
    assert compute_percentile([10.0, 20.0, 30.0, 40.0, 50.0], 50.0) == 30.0
    assert compute_percentile([10.0, 20.0, 30.0, 40.0, 50.0], 95.0) == 48.0


def test_false_verified_and_precision_calculation() -> None:
    summary = compute_verification_integrity(
        [
            (True, "verified", "correct"),
            (True, "verified", "incorrect"),
            (True, "unverifiable", "correct"),
            (True, "verified", "manual_or_rubric_required"),  # excluded from precision denom
            (False, "unverifiable", "correct"),
        ]
    )
    assert summary.applicable_count == 4
    assert summary.verified_count == 3
    assert summary.verified_evaluated_count == 2
    assert summary.false_verified_count == 1
    assert summary.false_verified_rate == 0.5
    assert summary.verification_precision == 0.5


def test_offline_runner_zero_api_calls_and_saves_report(tmp_path: Path) -> None:
    report = run_offline_evaluation(splits=["dev", "validation", "holdout"])
    assert report.mode == "offline"
    assert report.split_validation.valid is True
    assert len(report.cases) == 165
    assert report.answer_metrics["automated_answer_accuracy"] is None
    assert report.answer_metrics["automated_scored_count"] == 0
    assert report.verification_overall.false_verified_count == 0

    text = format_summary(report)
    assert "OFFLINE" in text
    assert "165" in text

    saved = save_report(report, reports_dir=tmp_path)
    assert saved.is_file()
