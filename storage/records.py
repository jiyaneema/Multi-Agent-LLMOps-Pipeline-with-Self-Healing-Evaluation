"""What one stored run means, and how a database row becomes one.

Split from ``storage.history`` so the queries and the schema live apart from the
record shape. The narrowing helpers here are the reason this is a module rather
than a few ``row[...]`` reads: SQLite hands back ``Any``, and the whole point of
the nullable columns is that ``None`` survives the trip. A single ``float(...)``
on a NULL score would restore exactly the fabricated-zero bug the pipeline's
scores are typed ``float | None`` to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import sqlite3


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One stored run, with every unmeasured value still absent."""

    run_id: str
    created_at: str
    question: str
    reference_answer: str
    generated_answer: str
    faithfulness_score: float | None
    relevance_score: float | None
    context_precision_score: float | None
    evaluation_passed: bool
    healing_attempts: int
    qa_status: str
    eval_status: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cost_usd: float | None
    qa_model: str
    judge_model: str
    healer_model: str
    error: str | None


@dataclass(frozen=True, slots=True)
class SummaryStats:
    """Aggregate over every stored run.

    The averages cover the rows that produced a real number for the metric,
    which is the same "measured rows are the denominator" rule the batch
    evaluation summary uses -- SQL ``AVG`` skips NULLs, so a failed judge
    neither drags an average down nor inflates the row count behind it.
    """

    total_runs: int
    passed_runs: int
    pass_rate: float | None
    avg_faithfulness: float | None
    avg_relevance: float | None
    avg_context_precision: float | None
    total_input_tokens: int
    total_output_tokens: int
    total_cost_usd: float | None


def optional_float(value: object) -> float | None:
    """Narrow a nullable numeric column without inventing a zero.

    ``bool`` is rejected before ``int`` because it is an ``int`` subclass, so a
    column holding True would otherwise read back as the score 1.0.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value)


def count(value: object) -> int:
    """Narrow a NOT NULL integer column, reading anything else as zero."""
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value


def text(value: object) -> str:
    """Narrow a NOT NULL text column."""
    return value if isinstance(value, str) else ""


def optional_text(value: object) -> str | None:
    """Narrow a nullable text column, keeping absence distinct from empty."""
    return value if isinstance(value, str) else None


def record_from_row(row: sqlite3.Row) -> RunRecord:
    """Parse one database row into a typed record at the storage boundary."""
    return RunRecord(
        run_id=text(row["run_id"]),
        created_at=text(row["created_at"]),
        question=text(row["question"]),
        reference_answer=text(row["reference_answer"]),
        generated_answer=text(row["generated_answer"]),
        faithfulness_score=optional_float(row["faithfulness_score"]),
        relevance_score=optional_float(row["relevance_score"]),
        context_precision_score=optional_float(row["context_precision_score"]),
        evaluation_passed=bool(row["evaluation_passed"]),
        healing_attempts=count(row["healing_attempts"]),
        qa_status=text(row["qa_status"]),
        eval_status=text(row["eval_status"]),
        input_tokens=count(row["input_tokens"]),
        cached_tokens=count(row["cached_tokens"]),
        output_tokens=count(row["output_tokens"]),
        reasoning_tokens=count(row["reasoning_tokens"]),
        cost_usd=optional_float(row["cost_usd"]),
        qa_model=text(row["qa_model"]),
        judge_model=text(row["judge_model"]),
        healer_model=text(row["healer_model"]),
        error=optional_text(row["error"]),
    )
