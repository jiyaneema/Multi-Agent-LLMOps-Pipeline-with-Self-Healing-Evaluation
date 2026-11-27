"""Parallelising the golden set must not change a single reported number.

``ThreadPoolExecutor`` completes work out of order, so the two things that can
silently break here are row order -- which would attribute every score to the
wrong question -- and the averaging denominator, which covers the fully
measured rows rather than every row. Both are asserted against a question file
engineered so an unmeasured row would visibly move the averages if it were
counted.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from pipeline import graph as graph_module
from pipeline.graph import DEFAULT_EVAL_WORKERS, EVAL_WORKERS_VAR, _eval_workers
from pipeline.state import DEFAULT_CATEGORY, PipelineState, default_state

QUESTIONS = 9


@pytest.fixture
def questions_file(tmp_path: Path) -> str:
    """A golden file whose rows are distinguishable by question text alone."""
    path = tmp_path / "golden.json"
    path.write_text(
        json.dumps(
            [
                {"question": f"question-{index}", "reference_answer": f"reference-{index}"}
                for index in range(QUESTIONS)
            ]
        ),
        encoding="utf-8",
    )
    return str(path)


def _index_of(question: str) -> int:
    return int(question.removeprefix("question-"))


def _measured(question: str, score: float) -> PipelineState:
    state = default_state()
    state["question"] = question
    state["generated_answer"] = f"answer to {question}"
    state["qa_status"] = "ok"
    state["eval_status"] = "ok"
    state["faithfulness_score"] = score
    state["relevance_score"] = score
    state["context_precision_score"] = score
    state["evaluation_passed"] = score >= 0.8
    # Stamped with the row's own index so a result that drifted onto the wrong
    # question is visible in the summary. Without a per-row fingerprint, a
    # runner that returns correct labels paired with shuffled states passes.
    state["healing_attempts"] = _index_of(question)
    return state


def _unmeasured(question: str) -> PipelineState:
    state = default_state()
    state["question"] = question
    state["qa_status"] = "ok"
    state["eval_status"] = "failed"
    state["error"] = "judge down"
    state["healing_attempts"] = _index_of(question)
    return state


def _fake_run(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replace ``run_pipeline`` with an offline stand-in, recording concurrency.

    Every third row comes back unmeasured, so a denominator that counted all
    rows would report a different average than one that counted measured rows.
    """
    order: list[str] = []
    lock = threading.Lock()

    def run(
        question: str, reference_answer: str, *, category: str = DEFAULT_CATEGORY
    ) -> PipelineState:
        del reference_answer, category
        with lock:
            order.append(question)
        index = int(question.removeprefix("question-"))
        return _unmeasured(question) if index % 3 == 0 else _measured(question, 0.9)

    monkeypatch.setattr(graph_module, "run_pipeline", run)
    return order


def test_results_stay_in_the_question_files_order(
    monkeypatch: pytest.MonkeyPatch, questions_file: str
) -> None:
    _fake_run(monkeypatch)

    summary = graph_module.run_full_evaluation(questions_file)

    assert [row["question"] for row in summary["results"]] == [
        f"question-{index}" for index in range(QUESTIONS)
    ]
    assert [row["healing_attempts"] for row in summary["results"]] == list(range(QUESTIONS))


def test_each_row_carries_its_own_runs_scores(
    monkeypatch: pytest.MonkeyPatch, questions_file: str
) -> None:
    _fake_run(monkeypatch)

    summary = graph_module.run_full_evaluation(questions_file)

    unmeasured = [row for row in summary["results"] if row["eval_status"] == "failed"]

    assert [row["question"] for row in unmeasured] == ["question-0", "question-3", "question-6"]
    assert all(row["faithfulness"] is None for row in unmeasured)


def test_the_measured_rows_remain_the_averaging_denominator(
    monkeypatch: pytest.MonkeyPatch, questions_file: str
) -> None:
    _fake_run(monkeypatch)

    summary = graph_module.run_full_evaluation(questions_file)

    assert summary["total"] == QUESTIONS
    assert summary["measured_count"] == 6
    assert summary["passed"] == 6
    # 0.9 exactly: averaging over all nine rows is impossible without either a
    # TypeError on the None scores or a fabricated zero pulling this down.
    assert summary["avg_faithfulness"] == pytest.approx(0.9)
    assert summary["avg_relevance"] == pytest.approx(0.9)
    assert summary["avg_context_precision"] == pytest.approx(0.9)


def test_the_summary_keeps_exactly_its_documented_shape(
    monkeypatch: pytest.MonkeyPatch, questions_file: str
) -> None:
    _fake_run(monkeypatch)

    summary = graph_module.run_full_evaluation(questions_file)

    assert set(summary) == {
        "total",
        "passed",
        "measured_count",
        "faithfulness_not_applicable",
        "relevance_not_applicable",
        "context_precision_not_applicable",
        "avg_faithfulness",
        "avg_relevance",
        "avg_context_precision",
        "by_category",
        "results",
    }


def test_the_limit_still_truncates_the_question_set(
    monkeypatch: pytest.MonkeyPatch, questions_file: str
) -> None:
    order = _fake_run(monkeypatch)

    summary = graph_module.run_full_evaluation(questions_file, limit=2)

    assert summary["total"] == 2
    assert len(order) == 2


def test_an_empty_question_set_averages_nothing_instead_of_dividing_by_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _fake_run(monkeypatch)
    empty = tmp_path / "empty.json"
    empty.write_text("[]", encoding="utf-8")

    summary = graph_module.run_full_evaluation(str(empty))

    assert summary["total"] == 0
    assert summary["measured_count"] == 0
    assert summary["avg_faithfulness"] is None
    assert summary["results"] == []


def test_a_worker_failure_surfaces_rather_than_being_swallowed(
    monkeypatch: pytest.MonkeyPatch, questions_file: str
) -> None:
    def explode(
        question: str, reference_answer: str, *, category: str = DEFAULT_CATEGORY
    ) -> PipelineState:
        del reference_answer, category
        raise RuntimeError(f"pipeline died on {question}")

    monkeypatch.setattr(graph_module, "run_pipeline", explode)

    with pytest.raises(RuntimeError, match="pipeline died on"):
        graph_module.run_full_evaluation(questions_file)


def test_the_worker_count_defaults_and_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(EVAL_WORKERS_VAR, raising=False)

    assert _eval_workers() == DEFAULT_EVAL_WORKERS

    monkeypatch.setenv(EVAL_WORKERS_VAR, "7")

    assert _eval_workers() == 7


@pytest.mark.parametrize("value", ["", "0", "-3", "many", "2.5"])
def test_an_unusable_worker_count_falls_back_to_the_default(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(EVAL_WORKERS_VAR, value)

    assert _eval_workers() == DEFAULT_EVAL_WORKERS


def test_the_questions_really_run_concurrently(
    monkeypatch: pytest.MonkeyPatch, questions_file: str
) -> None:
    """Proves the pool is real: a serial runner deadlocks on this barrier.

    Each worker waits for ``workers`` arrivals before returning, so the batch
    can only complete if that many questions are genuinely in flight at once.
    """
    workers = 3
    monkeypatch.setenv(EVAL_WORKERS_VAR, str(workers))
    barrier = threading.Barrier(workers, timeout=10)

    def run(
        question: str, reference_answer: str, *, category: str = DEFAULT_CATEGORY
    ) -> PipelineState:
        del reference_answer, category
        barrier.wait()
        return _measured(question, 0.9)

    monkeypatch.setattr(graph_module, "run_pipeline", run)

    summary = graph_module.run_full_evaluation(questions_file)

    assert summary["total"] == QUESTIONS
    assert summary["measured_count"] == QUESTIONS
