"""SQLite persistence for finished pipeline runs.

Every run was paid for, so losing it to a process restart throws away the only
record of what the money bought. This module is the one place that knows the
schema, and it is written so the file can appear mid-flight: the table and its
index are created on demand, and every call opens its own connection because a
``sqlite3.Connection`` may not be shared between threads, which the parallel
golden-set runner relies on.

Nullability is load-bearing. The three scores and ``cost_usd`` are stored as
nullable ``REAL`` and read back as ``None``, never as ``0.0``: a metric the
judge could not compute and a call whose provider reported no usage are
*unknown*, and a stored zero would make an outage look like a free, perfectly
awful run on every chart built from this table.
"""

from __future__ import annotations

import os
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Final

from agents.model_config import resolve_model
from storage.records import RunRecord, SummaryStats, count, optional_float, record_from_row

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pipeline.state import PipelineState

# Pointed elsewhere by tests and by deployments with a writable volume. Read at
# call time rather than import time so a ``monkeypatch.setenv`` still lands.
DB_PATH_VAR: Final = "RUN_HISTORY_DB"

DEFAULT_DB_PATH: Final = Path(__file__).parent / "runs.db"

# Concurrent writers serialise on SQLite's write lock, and the golden-set runner
# can finish several runs at once. Without a busy timeout the losers raise
# "database is locked" immediately and the run record is lost.
BUSY_TIMEOUT_SECONDS: Final = 30.0

DEFAULT_PAGE_SIZE: Final = 50

_TABLE: Final = "runs"

_COLUMNS: Final = (
    "run_id",
    "created_at",
    "question",
    "reference_answer",
    "generated_answer",
    "faithfulness_score",
    "relevance_score",
    "context_precision_score",
    "evaluation_passed",
    "healing_attempts",
    "qa_status",
    "eval_status",
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost_usd",
    "qa_model",
    "judge_model",
    "healer_model",
    "error",
)

_SCHEMA: Final = f"""
CREATE TABLE IF NOT EXISTS {_TABLE} (
    run_id                  TEXT PRIMARY KEY,
    created_at              TEXT NOT NULL,
    question                TEXT NOT NULL,
    reference_answer        TEXT NOT NULL,
    generated_answer        TEXT NOT NULL,
    faithfulness_score      REAL,
    relevance_score         REAL,
    context_precision_score REAL,
    evaluation_passed       INTEGER NOT NULL,
    healing_attempts        INTEGER NOT NULL,
    qa_status               TEXT NOT NULL,
    eval_status             TEXT NOT NULL,
    input_tokens            INTEGER NOT NULL,
    cached_tokens           INTEGER NOT NULL,
    output_tokens           INTEGER NOT NULL,
    reasoning_tokens        INTEGER NOT NULL,
    cost_usd                REAL,
    qa_model                TEXT NOT NULL,
    judge_model             TEXT NOT NULL,
    healer_model            TEXT NOT NULL,
    error                   TEXT
)
"""

# Every read path orders by recency, which is a full table scan without this.
_INDEX: Final = f"CREATE INDEX IF NOT EXISTS idx_{_TABLE}_created_at ON {_TABLE} (created_at DESC)"

_INSERT: Final = (
    f"INSERT INTO {_TABLE} ({', '.join(_COLUMNS)}) "
    f"VALUES ({', '.join(':' + column for column in _COLUMNS)})"
)

_SELECT: Final = f"SELECT {', '.join(_COLUMNS)} FROM {_TABLE}"


def db_path() -> Path:
    """Return the database file this process reads and writes."""
    configured = os.getenv(DB_PATH_VAR, "").strip()
    return Path(configured) if configured else DEFAULT_DB_PATH


_BOOTSTRAP_LOCK: Final = threading.Lock()

_BOOTSTRAPPED: Final[set[Path]] = set()


def _bootstrap(path: Path) -> None:
    """Set the journal mode and schema once per database file.

    Journal mode is a property of the *file*, not the connection, so a database
    first created by a reader would otherwise stay in rollback mode where one
    writer blocks every reader. It cannot be set per connection either:
    switching it needs exclusive access and SQLite answers SQLITE_BUSY *without*
    consulting the busy timeout, so concurrent openers raced and lost whole run
    records to "database is locked". Behind this lock the switch happens once,
    leaving each later connection with an ordinary write lock, which the busy
    timeout does cover.
    """
    with _BOOTSTRAP_LOCK:
        if path in _BOOTSTRAPPED:
            return
        connection = sqlite3.connect(path, timeout=BUSY_TIMEOUT_SECONDS)
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            with connection:
                connection.execute(_SCHEMA)
                connection.execute(_INDEX)
        finally:
            connection.close()
        _BOOTSTRAPPED.add(path)


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """Open a schema-ready connection to the run database."""
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    _bootstrap(path)
    connection = sqlite3.connect(path, timeout=BUSY_TIMEOUT_SECONDS)
    try:
        connection.row_factory = sqlite3.Row
        yield connection
    finally:
        connection.close()


def _row_values(state: PipelineState, run_id: str) -> dict[str, object]:
    """Flatten a finished pipeline state into one insertable row.

    The three model names are resolved here rather than carried through the
    state: they come from the same ``resolve_model`` the agents called, and
    duplicating them into five more state channels would give the pipeline two
    sources of truth for one fact.
    """
    return {
        "run_id": run_id,
        "created_at": datetime.now(UTC).isoformat(),
        "question": state["question"],
        "reference_answer": state["reference_answer"],
        "generated_answer": state["generated_answer"],
        "faithfulness_score": state["faithfulness_score"],
        "relevance_score": state["relevance_score"],
        "context_precision_score": state["context_precision_score"],
        "evaluation_passed": int(state["evaluation_passed"]),
        "healing_attempts": state["healing_attempts"],
        "qa_status": state["qa_status"],
        "eval_status": state["eval_status"],
        "input_tokens": state["input_tokens"],
        "cached_tokens": state["cached_tokens"],
        "output_tokens": state["output_tokens"],
        "reasoning_tokens": state["reasoning_tokens"],
        "cost_usd": state["cost_usd"],
        "qa_model": resolve_model("qa")[0],
        "judge_model": resolve_model("judge")[0],
        "healer_model": resolve_model("healer")[0],
        "error": state["error"],
    }


def save_run(state: PipelineState) -> str:
    """Persist one finished run and return its new ``run_id``."""
    run_id = uuid.uuid4().hex
    with _connect() as connection, connection:
        connection.execute(_INSERT, _row_values(state, run_id))
    return run_id


def list_runs(limit: int = DEFAULT_PAGE_SIZE, offset: int = 0) -> list[RunRecord]:
    """Return stored runs newest first, bounded by ``limit`` and ``offset``."""
    with _connect() as connection:
        rows = connection.execute(
            f"{_SELECT} ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
            (max(limit, 0), max(offset, 0)),
        ).fetchall()
    return [record_from_row(row) for row in rows]


def get_run(run_id: str) -> RunRecord | None:
    """Return one stored run, or None when no run carries that id."""
    with _connect() as connection:
        row = connection.execute(f"{_SELECT} WHERE run_id = ?", (run_id,)).fetchone()
    return None if row is None else record_from_row(row)


def summary_stats() -> SummaryStats:
    """Aggregate every stored run into one dashboard-ready row."""
    with _connect() as connection:
        row = connection.execute(
            f"""
            SELECT
                COUNT(*)                      AS total_runs,
                SUM(evaluation_passed)        AS passed_runs,
                AVG(faithfulness_score)       AS avg_faithfulness,
                AVG(relevance_score)          AS avg_relevance,
                AVG(context_precision_score)  AS avg_context_precision,
                SUM(input_tokens)             AS total_input_tokens,
                SUM(output_tokens)            AS total_output_tokens,
                SUM(cost_usd)                 AS total_cost_usd
            FROM {_TABLE}
            """
        ).fetchone()

    total = count(row["total_runs"])
    passed = count(row["passed_runs"])
    return SummaryStats(
        total_runs=total,
        passed_runs=passed,
        # None rather than 0.0 on an empty table: "no runs yet" is not "every
        # run failed", and dividing by zero is the bug this replaced.
        pass_rate=None if total == 0 else passed / total,
        avg_faithfulness=optional_float(row["avg_faithfulness"]),
        avg_relevance=optional_float(row["avg_relevance"]),
        avg_context_precision=optional_float(row["avg_context_precision"]),
        total_input_tokens=count(row["total_input_tokens"]),
        total_output_tokens=count(row["total_output_tokens"]),
        total_cost_usd=optional_float(row["total_cost_usd"]),
    )
