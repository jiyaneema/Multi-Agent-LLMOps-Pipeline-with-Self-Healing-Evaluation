"""Typed readers for the two inputs the experiments consume.

The golden set is the authority on what each question asks and what a correct
answer looks like. The run database is the authority on what the pipeline
actually produced and what the judge actually scored it -- measurements that
were already paid for, and that therefore cost nothing to re-analyse.

Both readers parse at the boundary: a row that does not match the expected
shape raises here rather than travelling into an experiment as a dict of
``Any`` that fails three modules later with no provenance.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, cast, get_args

if TYPE_CHECKING:
    from collections.abc import Iterator

Category = Literal["factual", "refusal", "injection", "multi_hop"]

CATEGORIES: Final[tuple[Category, ...]] = get_args(Category)

GOLDEN_PATH: Final = Path(__file__).resolve().parents[1] / "golden_questions.json"

# The production history file. Named here only so :func:`load_stored_runs` can
# refuse it: a calibration session must not hold a handle on the database a
# concurrent pipeline run is writing, even read-only, and refusing the path
# outright is a clearer contract than relying on SQLite's locking.
PRODUCTION_DB: Final = Path(__file__).resolve().parents[2] / "storage" / "runs.db"

_RUN_COLUMNS: Final = (
    "created_at",
    "question",
    "reference_answer",
    "generated_answer",
    "faithfulness_score",
    "relevance_score",
    "context_precision_score",
    "healing_attempts",
    "judge_model",
)


@dataclass(frozen=True, slots=True)
class GoldenRow:
    """One golden question with its human-written reference answer."""

    id: int
    question: str
    reference_answer: str
    source_doc: str
    category: Category


@dataclass(frozen=True, slots=True)
class StoredRun:
    """One already-scored row recovered from run history.

    The three scores stay ``float | None`` because the database stores them
    nullable on purpose: a judge that could not compute a metric wrote ``NULL``,
    and reading that back as a number would manufacture the measurement the
    schema was designed to refuse.
    """

    created_at: str
    question: str
    reference_answer: str
    generated_answer: str
    faithfulness_score: float | None
    relevance_score: float | None
    context_precision_score: float | None
    healing_attempts: int
    judge_model: str


def _as_category(value: object, question_id: object) -> Category:
    """Narrow an untrusted category string to the closed set of categories."""
    if value in CATEGORIES:
        return value
    raise ValueError(f"golden question {question_id!r} has unknown category {value!r}")


def load_golden(path: Path = GOLDEN_PATH) -> tuple[GoldenRow, ...]:
    """Load the golden set in file order."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise TypeError(f"{path} must hold a JSON array of questions, got {type(raw).__name__}")

    rows: list[GoldenRow] = []
    for entry in raw:
        if not isinstance(entry, dict):
            raise TypeError(f"{path} contains a non-object entry: {entry!r}")
        rows.append(
            GoldenRow(
                id=int(entry["id"]),
                question=str(entry["question"]),
                reference_answer=str(entry["reference_answer"]),
                source_doc=str(entry["source_doc"]),
                category=_as_category(entry.get("category"), entry.get("id")),
            )
        )
    return tuple(rows)


def by_category(rows: tuple[GoldenRow, ...], category: Category) -> tuple[GoldenRow, ...]:
    """Select one category, preserving file order."""
    return tuple(row for row in rows if row.category == category)


@contextmanager
def _read_only_connection(path: Path) -> Iterator[sqlite3.Connection]:
    """Open ``path`` such that SQLite itself rejects any write."""
    connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        connection.row_factory = sqlite3.Row
        yield connection
    finally:
        connection.close()


def _optional_float(value: object) -> float | None:
    """Keep a stored NULL as an absence instead of coercing it to zero."""
    return None if value is None else float(cast("float", value))


def _run_from_row(row: sqlite3.Row) -> StoredRun:
    """Build one typed run record from a history row."""
    return StoredRun(
        created_at=str(row["created_at"]),
        question=str(row["question"]),
        reference_answer=str(row["reference_answer"]),
        generated_answer=str(row["generated_answer"]),
        faithfulness_score=_optional_float(row["faithfulness_score"]),
        relevance_score=_optional_float(row["relevance_score"]),
        context_precision_score=_optional_float(row["context_precision_score"]),
        healing_attempts=int(row["healing_attempts"]),
        judge_model=str(row["judge_model"]),
    )


def load_stored_runs(path: Path) -> tuple[StoredRun, ...]:
    """Load every stored run from a *copy* of the history database.

    Raises:
        ValueError: if handed the production database. The calibration harness
            is never the reason a live run loses a record.
        FileNotFoundError: if the copy does not exist.
    """
    resolved = path.expanduser().resolve()
    if resolved == PRODUCTION_DB:
        raise ValueError(
            f"refusing to read the production run database at {resolved}. "
            "Copy it elsewhere and point RUN_HISTORY_DB at the copy."
        )
    if not resolved.is_file():
        raise FileNotFoundError(f"no run-history database at {resolved}")

    statement = f"SELECT {', '.join(_RUN_COLUMNS)} FROM runs ORDER BY created_at"
    with _read_only_connection(resolved) as connection:
        return tuple(_run_from_row(row) for row in connection.execute(statement))
