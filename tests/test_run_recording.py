"""End to end: a finished run records its cost, and keeps the prompt that won.

These tests drive the real compiled graph through ``run_pipeline``, with only
the three paid calls replaced, because the wiring is where the three features
meet: the agents meter the calls, the graph picks the winning attempt, and the
recorders write the row and the prompt. A unit test of each part in isolation
cannot catch a winner that was stored with another attempt's score.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fakes import ChatRecorder, FakeVectorStore, usage_metadata

from agents import eval_agent as eval_module
from agents import healer_agent as healer_module
from agents import qa_agent as qa_module
from agents.eval_agent import CONTEXT_PRECISION, FAITHFULNESS, RELEVANCE, MetricOutcome
from pipeline.graph import run_pipeline
from prompts.store import DIRECTORY_VAR, ENABLED_VAR, list_versions
from storage.history import DB_PATH_VAR, list_runs, summary_stats

QUESTION = "How many dimensions does the embedding have?"
REFERENCE = "384 dimensions."
CONTEXT_CHUNK = "CONTEXT-SENTINEL: Qdrant stores 384-dimensional vectors."
HEALED_PROMPT = "HEALED-PROMPT-SENTINEL: quote the context verbatim."

FAILING = (0.1, 0.2, 0.3)
PASSING = (0.95, 0.95, 0.95)


@pytest.fixture(autouse=True)
def isolated_artifacts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the real run database and prompt store untouched by these tests."""
    monkeypatch.setenv(DB_PATH_VAR, str(tmp_path / "runs.db"))
    monkeypatch.setenv(DIRECTORY_VAR, str(tmp_path / "versions"))
    monkeypatch.delenv(ENABLED_VAR, raising=False)


def _outcomes(scores: tuple[float, float, float]) -> list[MetricOutcome]:
    names = (FAITHFULNESS, RELEVANCE, CONTEXT_PRECISION)
    return [
        MetricOutcome(name=name, status="ok", score=score, error=None)
        for name, score in zip(names, scores, strict=True)
    ]


def _wire(
    monkeypatch: pytest.MonkeyPatch,
    per_attempt: list[tuple[float, float, float]],
    qa_usage: dict[str, object] | None = None,
) -> ChatRecorder:
    """Replace the retriever, both models and the judge; score per attempt.

    The judge answers differently on each call, which is what lets a *healed*
    attempt genuinely win -- a fixed score makes ``max`` keep attempt 0 and the
    healed-prompt path is then never exercised.
    """
    qa_model = ChatRecorder(reply="384 dimensions, per the context.", usage=qa_usage)
    healer_model = ChatRecorder(reply=HEALED_PROMPT)
    calls: list[object] = []

    def record_evaluation(**kwargs: object) -> list[MetricOutcome]:
        scores = per_attempt[min(len(calls), len(per_attempt) - 1)]
        calls.append(kwargs)
        return _outcomes(scores)

    monkeypatch.setattr(qa_module, "shared_vector_store", FakeVectorStore([CONTEXT_CHUNK]))
    monkeypatch.setattr(qa_module, "ChatOpenAI", qa_model.model_class())
    monkeypatch.setattr(healer_module, "ChatOpenAI", healer_model.model_class())
    monkeypatch.setattr(eval_module, "evaluate_row", record_evaluation)
    return qa_model


def test_a_finished_run_is_recorded_with_what_it_measured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, [PASSING])

    state = run_pipeline(QUESTION, REFERENCE)
    stored = list_runs()

    assert len(stored) == 1
    record = stored[0]
    assert record.question == QUESTION
    assert record.reference_answer == REFERENCE
    assert record.generated_answer == state["generated_answer"]
    assert record.faithfulness_score == pytest.approx(0.95)
    assert record.evaluation_passed is True
    assert record.healing_attempts == 0
    assert any("Run history: saved as run" in line for line in state["pipeline_log"])


def test_a_recorded_run_carries_the_tokens_the_agents_metered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, [PASSING], qa_usage=usage_metadata(1200, 300, cache_read=200))

    run_pipeline(QUESTION, REFERENCE)
    record = list_runs()[0]

    assert record.input_tokens == 1200
    assert record.cached_tokens == 200
    assert record.output_tokens == 300
    assert record.cost_usd is not None
    assert record.cost_usd > 0.0
    assert summary_stats().total_cost_usd == pytest.approx(record.cost_usd)


def test_an_unmetered_run_is_recorded_with_an_unknown_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, [PASSING])

    run_pipeline(QUESTION, REFERENCE)
    record = list_runs()[0]

    assert record.cost_usd is None
    assert record.input_tokens == 0


def test_a_healing_run_records_every_call_it_paid_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, [FAILING, PASSING], qa_usage=usage_metadata(1000, 200))

    state = run_pipeline(QUESTION, REFERENCE)
    record = list_runs()[0]

    # Two QA calls either side of one healer call. The healer reports no usage,
    # so only the two metered QA calls appear -- doubled, not counted once.
    assert state["healing_attempts"] == 1
    assert record.input_tokens == 2000
    assert record.output_tokens == 400


def test_the_healed_prompt_is_not_stored_unless_reuse_is_switched_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, [FAILING, PASSING])

    state = run_pipeline(QUESTION, REFERENCE)

    assert state["healing_attempts"] == 1
    assert list_versions() == []


def test_a_winning_healed_prompt_is_stored_with_the_score_it_earned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENABLED_VAR, "true")
    _wire(monkeypatch, [FAILING, PASSING])

    state = run_pipeline(QUESTION, REFERENCE)
    versions = list_versions()

    assert len(versions) == 1
    assert versions[0].prompt == HEALED_PROMPT
    assert versions[0].mean_score == pytest.approx(0.95)
    assert any("healed prompt saved as v1" in line for line in state["pipeline_log"])


def test_a_run_that_never_healed_stores_no_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENABLED_VAR, "true")
    _wire(monkeypatch, [PASSING])

    state = run_pipeline(QUESTION, REFERENCE)

    assert state["healing_attempts"] == 0
    assert list_versions() == []


def test_the_next_run_starts_from_the_stored_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENABLED_VAR, "true")
    _wire(monkeypatch, [FAILING, PASSING])
    run_pipeline(QUESTION, REFERENCE)

    second_qa = _wire(monkeypatch, [PASSING])
    run_pipeline(QUESTION, REFERENCE)

    assert HEALED_PROMPT in second_qa.prompts[0]


def test_a_broken_history_database_costs_the_record_not_the_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    unwritable = tmp_path / "not-a-directory"
    unwritable.write_text("", encoding="utf-8")
    monkeypatch.setenv(DB_PATH_VAR, str(unwritable / "runs.db"))
    _wire(monkeypatch, [PASSING])

    state = run_pipeline(QUESTION, REFERENCE)

    assert state["generated_answer"] == "384 dimensions, per the context."
    assert state["evaluation_passed"] is True
    assert any("Run history: not recorded" in line for line in state["pipeline_log"])


def test_a_broken_prompt_store_costs_the_record_not_the_answer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    unwritable = tmp_path / "blocked"
    unwritable.write_text("", encoding="utf-8")
    monkeypatch.setenv(ENABLED_VAR, "true")
    monkeypatch.setenv(DIRECTORY_VAR, str(unwritable / "versions"))
    _wire(monkeypatch, [FAILING, PASSING])

    state = run_pipeline(QUESTION, REFERENCE)

    assert state["evaluation_passed"] is True
    assert any("could not store the healed prompt" in line for line in state["pipeline_log"])


def test_each_recording_line_is_written_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ENABLED_VAR, "true")
    _wire(monkeypatch, [FAILING, PASSING])

    log = run_pipeline(QUESTION, REFERENCE)["pipeline_log"]

    assert sum(1 for line in log if "Run history:" in line) == 1
    assert sum(1 for line in log if "Prompt store:" in line) == 1


def test_a_single_attempt_runs_log_still_holds_no_duplicate_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, [PASSING])

    log = run_pipeline(QUESTION, REFERENCE)["pipeline_log"]

    assert len(log) == len(set(log))
