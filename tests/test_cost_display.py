"""The cost-and-history presentation helpers, which decide what money looks like.

Nothing here renders. These are the pure functions behind the new spend readout
and the run ledger, and they carry two invariants the rest of the suite already
protects elsewhere:

1. An unknown amount is "not measured", never ``$0.00``. A free-looking run is
   the one number that would make a cost dashboard worse than no dashboard.
2. Raw provider error text never reaches a row that a renderer can read, which
   is the same redaction ``api.main._published`` performs on the wire.

The golden-set count is here for a third reason: it was a literal 15 that had
outlived the 28-question file it described, so the derivation and its fallback
are now pinned by test rather than by whoever last counted.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from frontend.ui_theme import (
    FALLBACK_GOLDEN_SET_SIZE,
    GOLDEN_QUESTIONS_PATH,
    NOT_MEASURED_LABEL,
    HistoryStats,
    RunUsage,
    SpendSnapshot,
    format_percent,
    format_timestamp,
    format_tokens,
    format_usd,
    golden_set_size,
    history_table_records,
    mean_cost,
    normalise_run_rows,
    run_row,
    run_verdict,
    selected_row_index,
    spend_delta,
    usage_footnote,
)
from storage.records import RunRecord, SummaryStats

if TYPE_CHECKING:
    from collections.abc import Mapping


# One of the seven runs already stored in storage/runs.db: a real metered cost,
# a judge that failed, and therefore no scores at all.
STORED_ROW: Mapping[str, object] = {
    "run_id": "6af42dc5d1e04ad487d3d514d0358de0",
    "created_at": "2026-11-24T09:22:32.038889+00:00",
    "question": "How is it different from DevOps?",
    "reference_answer": "",
    "generated_answer": "MLOps extends DevOps practices.",
    "faithfulness_score": None,
    "relevance_score": None,
    "context_precision_score": None,
    "evaluation_passed": False,
    "healing_attempts": 0,
    "qa_status": "ok",
    "eval_status": "failed",
    "input_tokens": 444,
    "cached_tokens": 0,
    "output_tokens": 71,
    "reasoning_tokens": 0,
    "cost_usd": 7.99e-05,
    "qa_model": "gpt-6-luna",
    "judge_model": "gpt-6-sol",
    "healer_model": "gpt-6-sol",
    "error": 'faithfulness: OpenAIInvalidRequestError: Error code: 400 - {"prompt": "secret"}',
}


def _api_row(**overrides: object) -> dict[str, object]:
    """The same run as ``/history`` publishes it: no error text, a boolean."""
    row = {key: value for key, value in STORED_ROW.items() if key != "error"}
    row["has_error"] = True
    row.update(overrides)
    return row


# --- Dollar formatting ---------------------------------------------------


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, NOT_MEASURED_LABEL),
        (7.99e-05, "$0.000080"),
        (6.73e-05, "$0.000067"),
        (0.000_512, "$0.000512"),
        (0.0042, "$0.004200"),
        (0.01, "$0.0100"),
        (0.0423, "$0.0423"),
        (0.999, "$0.9990"),
        (1.0, "$1.00"),
        (12.3456, "$12.35"),
    ],
)
def test_format_usd_keeps_a_sub_cent_amount_legible(value: float | None, expected: str) -> None:
    assert format_usd(value) == expected


def test_format_usd_never_prints_a_real_run_as_free() -> None:
    # Given the real per-run costs in the shipped database, When formatted,
    # Then not one of them collapses to the "$0.00" that would read as free.
    for cost in (6.73e-05, 6.78e-05, 6.83e-05, 7.8e-05, 7.85e-05, 7.95e-05, 7.99e-05):
        rendered = format_usd(cost)
        assert rendered not in {"$0.00", "$0.0000", "$0.000000"}
        assert float(rendered.removeprefix("$")) > 0.0


def test_format_usd_reports_a_bound_rather_than_rounding_to_nothing() -> None:
    assert format_usd(1e-9) == "< $0.000001"


def test_format_usd_distinguishes_an_unknown_cost_from_a_measured_zero() -> None:
    assert format_usd(None) == NOT_MEASURED_LABEL
    assert format_usd(0.0) == "$0.000000"


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, NOT_MEASURED_LABEL), (0.0, "0.0%"), (0.5, "50.0%"), (1.0, "100.0%")],
)
def test_format_percent(value: float | None, expected: str) -> None:
    assert format_percent(value) == expected


def test_format_tokens_groups_thousands() -> None:
    assert format_tokens(0) == "0"
    assert format_tokens(1_234_567) == "1,234,567"


# --- Mean cost -----------------------------------------------------------


def test_mean_cost_divides_spend_over_every_recorded_run() -> None:
    assert mean_cost(0.0007, 7) == pytest.approx(0.0001)


@pytest.mark.parametrize(("total", "runs"), [(None, 7), (0.5, 0), (0.5, -1)])
def test_mean_cost_refuses_to_invent_a_rate(total: float | None, runs: int) -> None:
    assert mean_cost(total, runs) is None


# --- Per-run usage -------------------------------------------------------


def test_run_usage_reads_an_in_process_state() -> None:
    usage = RunUsage.from_result(
        {
            "input_tokens": 444,
            "cached_tokens": 100,
            "output_tokens": 71,
            "reasoning_tokens": 20,
            "cost_usd": 7.99e-05,
            "qa_model": "gpt-6-luna",
        }
    )

    assert usage is not None
    assert usage.billed_tokens == 515
    assert usage.cost_usd == pytest.approx(7.99e-05)
    assert usage.qa_model == "gpt-6-luna"


def test_run_usage_is_absent_only_when_the_payload_reports_no_usage_at_all() -> None:
    # The API's PipelineResponse carries no usage keys, which is a gap in the
    # contract rather than a measurement, so the panel is withheld entirely.
    assert RunUsage.from_result({"question": "q", "generated_answer": "a"}) is None


def test_run_usage_keeps_a_null_cost_as_unknown_rather_than_hiding_it() -> None:
    usage = RunUsage.from_result({"input_tokens": 0, "output_tokens": 0, "cost_usd": None})

    assert usage is not None
    assert usage.cost_usd is None
    assert format_usd(usage.cost_usd) == NOT_MEASURED_LABEL


@pytest.mark.parametrize("hostile", [True, False, "444", -3, None, 1.5])
def test_run_usage_reads_a_hostile_token_count_as_zero(hostile: object) -> None:
    usage = RunUsage.from_result({"input_tokens": hostile, "cost_usd": 0.001})

    assert usage is not None
    assert usage.input_tokens == 0


def test_run_usage_rejects_a_boolean_cost() -> None:
    usage = RunUsage.from_result({"cost_usd": True})

    assert usage is not None
    assert usage.cost_usd is None


def test_usage_footnote_says_unknown_is_not_free() -> None:
    footnote = usage_footnote(RunUsage(0, 0, 0, 0, None, None))

    assert "not the same as free" in footnote
    assert "$" not in footnote


def test_usage_footnote_explains_the_two_subset_counts_only_when_present() -> None:
    plain = usage_footnote(RunUsage(444, 0, 71, 0, 7.99e-05, "gpt-6-luna"))
    detailed = usage_footnote(RunUsage(444, 100, 71, 20, 7.99e-05, "gpt-6-luna"))

    assert plain == "515 billed tokens."
    assert "100 of the input served from cache" in detailed
    assert "20 reasoning tokens, billed as output" in detailed


def test_billed_tokens_never_double_counts_a_subset() -> None:
    usage = RunUsage(1000, 900, 200, 150, 0.01, "gpt-6-luna")

    assert usage.billed_tokens == 1200


# --- Golden-set count ----------------------------------------------------


def test_golden_set_size_matches_the_shipped_file() -> None:
    shipped = json.loads(GOLDEN_QUESTIONS_PATH.read_text(encoding="utf-8"))

    assert golden_set_size() == len(shipped)
    # The constant this replaced said 15 while the file held 28.
    assert golden_set_size() != 15


def test_golden_set_size_counts_whatever_the_file_holds(tmp_path: Path) -> None:
    questions = tmp_path / "golden.json"
    questions.write_text(json.dumps([{"question": "q"}] * 3), encoding="utf-8")

    assert golden_set_size(questions) == 3


def test_golden_set_size_falls_back_when_the_file_is_missing(tmp_path: Path) -> None:
    assert golden_set_size(tmp_path / "absent.json") == FALLBACK_GOLDEN_SET_SIZE


def test_golden_set_size_falls_back_on_unparseable_json(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")

    assert golden_set_size(broken) == FALLBACK_GOLDEN_SET_SIZE


def test_golden_set_size_falls_back_when_the_file_is_not_an_array(tmp_path: Path) -> None:
    mapping = tmp_path / "mapping.json"
    mapping.write_text(json.dumps({"questions": []}), encoding="utf-8")

    assert golden_set_size(mapping) == FALLBACK_GOLDEN_SET_SIZE


# --- Stored-run normalisation --------------------------------------------


def test_run_row_reads_a_stored_sqlite_row() -> None:
    row = run_row(STORED_ROW)

    assert row.run_id == STORED_ROW["run_id"]
    assert row.faithfulness is None
    assert row.relevance is None
    assert row.context_precision is None
    assert row.passed is False
    assert row.usage.cost_usd == pytest.approx(7.99e-05)
    assert row.usage.qa_model == "gpt-6-luna"
    assert row.judge_model == "gpt-6-sol"


def test_run_row_reads_a_typed_record_the_same_way_as_a_mapping() -> None:
    record = RunRecord(
        run_id="abc",
        created_at="2026-11-24T09:22:32+00:00",
        question="q",
        reference_answer="",
        generated_answer="a",
        faithfulness_score=0.91,
        relevance_score=None,
        context_precision_score=0.77,
        evaluation_passed=True,
        healing_attempts=2,
        qa_status="ok",
        eval_status="ok",
        input_tokens=10,
        cached_tokens=2,
        output_tokens=5,
        reasoning_tokens=1,
        cost_usd=0.000_12,
        qa_model="gpt-6-luna",
        judge_model="gpt-6-sol",
        healer_model="gpt-6-sol",
        error=None,
    )

    row = run_row(record)

    assert row.score("faithfulness") == 0.91
    assert row.score("relevance") is None
    assert row.score("context_precision") == 0.77
    assert row.passed is True
    assert row.healing_attempts == 2
    assert row.has_error is False
    assert row.error_id is None


def test_run_row_never_carries_the_provider_error_text() -> None:
    row = run_row(STORED_ROW)

    assert row.has_error is True
    assert row.error_id is not None
    assert len(row.error_id) == 8
    assert "secret" not in repr(row)
    assert "OpenAIInvalidRequestError" not in repr(row)


def test_run_row_honours_the_api_boolean_when_no_text_is_published() -> None:
    row = run_row(_api_row())

    assert row.has_error is True
    # The route strips the text, so there is nothing to derive a reference from
    # and the UI must not invent one.
    assert row.error_id is None


def test_run_row_reads_a_blank_error_column_as_no_error() -> None:
    assert run_row({**STORED_ROW, "error": "   "}).has_error is False


def test_run_row_error_reference_is_stable_across_the_two_backends() -> None:
    first = run_row(STORED_ROW).error_id
    second = run_row(dict(STORED_ROW)).error_id

    assert first == second


def test_normalise_run_rows_drops_a_row_with_no_id() -> None:
    rows = normalise_run_rows([STORED_ROW, {"question": "no id"}, {"run_id": "   "}])

    assert [row.run_id for row in rows] == [STORED_ROW["run_id"]]


@pytest.mark.parametrize("raw", [None, "a string", b"bytes", 7])
def test_normalise_run_rows_refuses_non_sequences(raw: object) -> None:
    assert normalise_run_rows(raw) == ()


# --- Verdict copy --------------------------------------------------------


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"qa_status": "failed"}, "no answer"),
        ({"eval_status": "failed"}, NOT_MEASURED_LABEL),
        ({"eval_status": "pending"}, "never evaluated"),
        ({"eval_status": "ok", "evaluation_passed": True}, "passed"),
        ({"eval_status": "ok", "evaluation_passed": False}, "below bar"),
    ],
)
def test_run_verdict_separates_unmeasured_from_failed(
    overrides: dict[str, object], expected: str
) -> None:
    assert run_verdict(run_row({**STORED_ROW, **overrides})) == expected


def test_the_seven_shipped_runs_read_as_unmeasured_not_as_failures() -> None:
    # Their judge failed before it could score anything, so calling them
    # "failed" would blame the answer for an outage in the evaluator.
    assert run_verdict(run_row(STORED_ROW)) == NOT_MEASURED_LABEL


# --- Ledger table --------------------------------------------------------


def test_history_table_records_keep_an_unmeasured_score_absent() -> None:
    (record,) = history_table_records(normalise_run_rows([STORED_ROW]))

    assert record["faithfulness"] is None
    assert record["relevance"] is None
    assert record["context_precision"] is None
    assert record["verdict"] == NOT_MEASURED_LABEL
    assert record["cost_usd"] == pytest.approx(7.99e-05)
    assert record["billed_tokens"] == 515
    assert record["when"] == "2026-11-24 09:22 UTC"


def test_history_table_records_never_expose_the_error_column() -> None:
    (record,) = history_table_records(normalise_run_rows([STORED_ROW]))

    assert "error" not in record
    assert "secret" not in json.dumps(record, default=str)


def test_history_table_records_are_empty_for_an_empty_page() -> None:
    assert history_table_records(()) == ()


# --- Timestamps ----------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("2026-11-24T09:22:32.038889+00:00", "2026-11-24 09:22 UTC"),
        ("2026-11-24T09:22:32", "2026-11-24 09:22 UTC"),
        ("2026-11-24T19:22:32+10:00", "2026-11-24 09:22 UTC"),
    ],
)
def test_format_timestamp_renders_utc(raw: str, expected: str) -> None:
    assert format_timestamp(raw) == expected


@pytest.mark.parametrize("raw", ["", "not a date", "24/11/2026"])
def test_format_timestamp_returns_unparseable_text_verbatim(raw: str) -> None:
    assert format_timestamp(raw) == raw


# --- Aggregates ----------------------------------------------------------


def test_history_stats_reads_the_metrics_route_payload() -> None:
    stats = HistoryStats.from_payload(
        {
            "total_runs": 7,
            "passed_runs": 0,
            "pass_rate": 0.0,
            "mean_faithfulness": None,
            "mean_relevance": None,
            "mean_context_precision": None,
            "total_cost_usd": 0.000_513,
            "mean_cost_usd": 0.000_073_28,
            "total_input_tokens": 3108,
            "total_output_tokens": 417,
        }
    )

    assert stats.total_runs == 7
    assert stats.pass_rate == 0.0
    assert stats.mean_faithfulness is None
    assert stats.billed_tokens == 3525
    assert stats.mean_cost_usd == pytest.approx(0.000_073_28)


def test_history_stats_reads_the_in_process_summary_and_derives_a_mean_cost() -> None:
    stats = HistoryStats.from_payload(
        SummaryStats(
            total_runs=7,
            passed_runs=0,
            pass_rate=0.0,
            avg_faithfulness=None,
            avg_relevance=None,
            avg_context_precision=None,
            total_input_tokens=3108,
            total_output_tokens=417,
            total_cost_usd=0.000_7,
        )
    )

    # SummaryStats publishes no mean cost, so it is computed over every run the
    # same way the /metrics route computes it.
    assert stats.mean_cost_usd == pytest.approx(0.0001)
    assert stats.mean_score("faithfulness") is None


def test_history_stats_on_an_empty_ledger_invents_nothing() -> None:
    stats = HistoryStats.from_payload({"total_runs": 0, "passed_runs": 0, "pass_rate": None})

    assert stats.total_runs == 0
    assert stats.pass_rate is None
    assert stats.total_cost_usd is None
    assert stats.mean_cost_usd is None
    assert format_usd(stats.total_cost_usd) == NOT_MEASURED_LABEL
    assert format_percent(stats.pass_rate) == NOT_MEASURED_LABEL


def test_history_stats_prefers_a_published_mean_over_a_derived_one() -> None:
    stats = HistoryStats.from_payload(
        {"total_runs": 2, "total_cost_usd": 1.0, "mean_cost_usd": 0.25}
    )

    # 1.0 / 2 would be 0.5; the route's own figure wins.
    assert stats.mean_cost_usd == 0.25


def test_history_stats_reads_a_zero_published_mean_rather_than_recomputing() -> None:
    stats = HistoryStats.from_payload(
        {"total_runs": 2, "total_cost_usd": 1.0, "mean_cost_usd": 0.0}
    )

    assert stats.mean_cost_usd == 0.0


# --- Spend windows -------------------------------------------------------


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (0.001, 0.004, 0.003),
        (None, 0.004, 0.004),
        (0.001, None, None),
        (None, None, None),
    ],
)
def test_spend_delta(before: float | None, after: float | None, expected: float | None) -> None:
    moved = spend_delta(before, after)

    if expected is None:
        assert moved is None
    else:
        assert moved == pytest.approx(expected)


def test_spend_snapshot_reports_what_a_batch_added() -> None:
    before = SpendSnapshot(cost_usd=0.000_513, billed_tokens=3525)
    after = SpendSnapshot(cost_usd=0.002_513, billed_tokens=20_000)

    batch = after.since(before)

    assert batch.cost_usd == pytest.approx(0.002)
    assert batch.billed_tokens == 16_475
    assert format_usd(batch.cost_usd) == "$0.002000"


def test_spend_snapshot_keeps_an_unpriced_ledger_unknown() -> None:
    batch = SpendSnapshot(cost_usd=None, billed_tokens=10).since(
        SpendSnapshot(cost_usd=None, billed_tokens=0)
    )

    assert batch.cost_usd is None
    assert format_usd(batch.cost_usd) == NOT_MEASURED_LABEL


def test_spend_snapshot_never_reports_negative_token_movement() -> None:
    shrunk = SpendSnapshot(cost_usd=0.1, billed_tokens=5).since(
        SpendSnapshot(cost_usd=0.1, billed_tokens=50)
    )

    assert shrunk.billed_tokens == 0


def test_history_stats_spend_is_the_snapshot_the_batch_brackets() -> None:
    stats = HistoryStats.from_payload(
        {
            "total_runs": 7,
            "total_cost_usd": 0.000_513,
            "total_input_tokens": 3108,
            "total_output_tokens": 417,
        }
    )

    assert stats.spend() == SpendSnapshot(cost_usd=0.000_513, billed_tokens=3525)


# --- Table selection -----------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Selection:
    """Not a Mapping, which is what an unexpected widget payload looks like."""

    rows: tuple[int, ...]


@pytest.mark.parametrize(
    ("event", "expected"),
    [
        ({"selection": {"rows": [3]}}, 3),
        ({"selection": {"rows": [0]}}, 0),
        ({"selection": {"rows": []}}, None),
        ({"selection": {"rows": [True]}}, None),
        ({"selection": {"rows": [-1]}}, None),
        ({"selection": {"rows": ["2"]}}, None),
        ({"selection": {"rows": None}}, None),
        ({"selection": None}, None),
        ({}, None),
        (None, None),
        (_Selection(rows=(1,)), None),
    ],
)
def test_selected_row_index_parses_the_widget_payload(event: object, expected: int | None) -> None:
    assert selected_row_index(event) == expected
