"""A stored run must say what it does not know.

The whole value of this table is that a chart built from it is honest, and the
one way to destroy that is to write 0.0 where the judge produced nothing and
0.0 where the provider reported no usage. Every test here therefore points the
database at ``tmp_path`` and reads the row back, rather than trusting the write.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from pipeline.state import PipelineState, default_state
from storage.history import (
    DB_PATH_VAR,
    db_path,
    get_run,
    list_runs,
    save_run,
    summary_stats,
)

QUESTION = "What does the document say?"


@pytest.fixture(autouse=True)
def isolated_database(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point every test in this module at its own throwaway database file."""
    location = tmp_path / "runs.db"
    monkeypatch.setenv(DB_PATH_VAR, str(location))
    return location


def _finished_run(**overrides: object) -> PipelineState:
    """A healthy, fully measured, metered run as ``run_pipeline`` returns one."""
    state = default_state()
    state["question"] = QUESTION
    state["reference_answer"] = "The document says so."
    state["generated_answer"] = "A grounded answer."
    state["retrieved_chunks"] = ["context"]
    state["qa_status"] = "ok"
    state["eval_status"] = "ok"
    state["faithfulness_score"] = 0.91
    state["relevance_score"] = 0.88
    state["context_precision_score"] = 0.77
    state["evaluation_passed"] = True
    state["healing_attempts"] = 1
    state["input_tokens"] = 1200
    state["cached_tokens"] = 200
    state["output_tokens"] = 300
    state["reasoning_tokens"] = 150
    state["cost_usd"] = 0.004_21
    state.update(overrides)
    return state


def test_the_database_file_is_created_on_demand(isolated_database: Path) -> None:
    assert not isolated_database.exists()

    save_run(_finished_run())

    assert isolated_database.exists()
    assert db_path() == isolated_database


def test_a_saved_run_reads_back_field_for_field() -> None:
    run_id = save_run(_finished_run())

    record = get_run(run_id)

    assert record is not None
    assert record.run_id == run_id
    assert record.question == QUESTION
    assert record.generated_answer == "A grounded answer."
    assert record.faithfulness_score == pytest.approx(0.91)
    assert record.relevance_score == pytest.approx(0.88)
    assert record.context_precision_score == pytest.approx(0.77)
    assert record.evaluation_passed is True
    assert record.healing_attempts == 1
    assert record.input_tokens == 1200
    assert record.cached_tokens == 200
    assert record.output_tokens == 300
    assert record.reasoning_tokens == 150
    assert record.cost_usd == pytest.approx(0.004_21)
    assert record.error is None


def test_the_run_id_is_a_uuid4_hex_and_is_unique() -> None:
    ids = {save_run(_finished_run()) for _ in range(5)}

    assert len(ids) == 5
    assert all(len(run_id) == 32 and run_id.isalnum() for run_id in ids)


def test_each_run_records_the_three_models_it_could_have_paid() -> None:
    record = get_run(save_run(_finished_run()))

    assert record is not None
    assert record.qa_model
    assert record.judge_model
    assert record.healer_model


def test_an_unmeasured_run_stores_none_not_zero() -> None:
    run_id = save_run(
        _finished_run(
            faithfulness_score=None,
            relevance_score=None,
            context_precision_score=None,
            cost_usd=None,
            evaluation_passed=False,
            eval_status="failed",
            error="judge down",
        )
    )

    record = get_run(run_id)

    assert record is not None
    assert record.faithfulness_score is None
    assert record.relevance_score is None
    assert record.context_precision_score is None
    assert record.cost_usd is None
    assert record.evaluation_passed is False
    assert record.error == "judge down"


def test_an_unknown_run_id_is_absent_rather_than_an_error() -> None:
    save_run(_finished_run())

    assert get_run("0" * 32) is None


def test_runs_are_listed_newest_first() -> None:
    first = save_run(_finished_run(question="first"))
    second = save_run(_finished_run(question="second"))

    listed = list_runs()

    assert [record.run_id for record in listed] == [second, first]


def test_the_listing_window_honors_limit_and_offset() -> None:
    saved = [save_run(_finished_run(question=f"q{index}")) for index in range(5)]
    newest_first = list(reversed(saved))

    page = list_runs(limit=2, offset=1)

    assert [record.run_id for record in page] == newest_first[1:3]


def test_an_empty_database_lists_nothing_and_averages_nothing() -> None:
    assert list_runs() == []

    stats = summary_stats()

    assert stats.total_runs == 0
    assert stats.pass_rate is None
    assert stats.avg_faithfulness is None
    assert stats.total_cost_usd is None


def test_summary_averages_cover_only_the_measured_rows() -> None:
    save_run(_finished_run(faithfulness_score=0.90))
    save_run(_finished_run(faithfulness_score=0.70, evaluation_passed=False))
    save_run(_finished_run(faithfulness_score=None, cost_usd=None, evaluation_passed=False))

    stats = summary_stats()

    assert stats.total_runs == 3
    assert stats.passed_runs == 1
    assert stats.pass_rate == pytest.approx(1 / 3)
    # The unmeasured row is absent from the average, not a zero dragging it down.
    assert stats.avg_faithfulness == pytest.approx(0.80)


def test_summary_sums_the_tokens_and_cost_that_were_actually_reported() -> None:
    save_run(_finished_run())
    save_run(_finished_run(cost_usd=None))

    stats = summary_stats()

    assert stats.total_input_tokens == 2400
    assert stats.total_output_tokens == 600
    assert stats.total_cost_usd == pytest.approx(0.004_21)


def test_concurrent_writers_lose_no_rows_and_corrupt_nothing() -> None:
    writers = 24

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(
            pool.map(lambda index: save_run(_finished_run(question=f"q{index}")), range(writers))
        )

    stats = summary_stats()

    assert len(set(ids)) == writers
    assert stats.total_runs == writers
    assert all(get_run(run_id) is not None for run_id in ids)


def test_a_reader_can_open_the_database_before_any_run_exists() -> None:
    assert summary_stats().total_runs == 0

    save_run(_finished_run())

    assert summary_stats().total_runs == 1
