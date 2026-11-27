"""Experiments 2, 3 and 4 (live arm) -- one scoring engine, three task lists.

All three ask the same thing of the judge: score a ``(question, response)`` pair
with the production ``answer_relevancy`` metric and keep the reverse-questions it
generated on the way. They differ only in which pairs they submit.

* **Experiment 3** submits each golden question with its *human-written
  reference answer*. ``ResponseRelevancy`` consumes only those two fields, so no
  retrieval and no generation is involved: the result is the metric's own ceiling
  on an answer that is correct by construction.
* **Experiment 4** submits the pipeline's *stored* answers repeatedly, which puts
  error bars on numbers that were previously single samples.
* **Experiment 2** needs no tasks of its own -- it is the reverse-question
  exhibit captured while the other two run.

Rows are scored strictly serially. The budget is checked *before* each request
rather than after, because a cap enforced after the fact is not a cap.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from ragas import SingleTurnSample

from eval.calibration.instrumentation import REQUESTS_PER_ROW
from eval.calibration.measurement import Measurement

if TYPE_CHECKING:
    from collections.abc import Sequence

    from eval.calibration.dataset import Category, GoldenRow, StoredRun
    from eval.calibration.instrumentation import (
        CapturingResponseRelevancy,
        JudgeLedger,
        RelevancyCapture,
    )


@dataclass(frozen=True, slots=True)
class ScoringTask:
    """One ``(question, response)`` pair to put through the metric."""

    task_id: str
    question_id: int
    category: Category
    response_kind: str
    question: str
    response: str
    repeat: int


@dataclass(frozen=True, slots=True)
class ScoringResult:
    """What came back for one task: a score, or the reason there is none."""

    task: ScoringTask
    measurement: Measurement
    capture: RelevancyCapture | None

    def as_json(self) -> dict[str, object]:
        """Render for an artifact file."""
        return {
            "task_id": self.task.task_id,
            "question_id": self.task.question_id,
            "category": self.task.category,
            "response_kind": self.task.response_kind,
            "repeat": self.task.repeat,
            "question": self.task.question,
            "measurement": self.measurement.as_json(),
            "capture": None if self.capture is None else self.capture.as_json(),
        }


def reference_ceiling_tasks(golden: tuple[GoldenRow, ...]) -> tuple[ScoringTask, ...]:
    """Experiment 3: every golden question paired with its reference answer.

    The refusal rows are included even though production marks relevance
    not-applicable for them. Their ceiling is the evidence *for* that decision,
    and leaving them out would make the table look like a choice rather than a
    measurement.
    """
    return tuple(
        ScoringTask(
            task_id=f"ref-{row.id}",
            question_id=row.id,
            category=row.category,
            response_kind="reference_answer",
            question=row.question,
            response=row.reference_answer,
            repeat=1,
        )
        for row in golden
    )


def latest_stored_answers(
    golden: tuple[GoldenRow, ...], runs: tuple[StoredRun, ...], category: Category
) -> dict[int, StoredRun]:
    """Pick the most recent stored run per question in one category."""
    wanted = {row.question: row.id for row in golden if row.category == category}
    latest: dict[int, StoredRun] = {}
    for run in sorted(runs, key=lambda item: item.created_at):
        question_id = wanted.get(run.question)
        if question_id is not None:
            latest[question_id] = run
    return latest


def repeat_tasks(
    golden: tuple[GoldenRow, ...], stored: dict[int, StoredRun], repeats: int
) -> tuple[ScoringTask, ...]:
    """Experiment 4: each stored answer resubmitted ``repeats`` times."""
    by_id = {row.id: row for row in golden}
    tasks: list[ScoringTask] = []
    for question_id, run in sorted(stored.items()):
        row = by_id[question_id]
        tasks.extend(
            ScoringTask(
                task_id=f"stored-{question_id}-r{index}",
                question_id=question_id,
                category=row.category,
                response_kind="stored_model_answer",
                question=row.question,
                response=run.generated_answer,
                repeat=index,
            )
            for index in range(1, repeats + 1)
        )
    return tuple(tasks)


@dataclass(frozen=True, slots=True)
class _Attempt:
    """One scoring attempt, separating a dead provider from an unscorable row."""

    measurement: Measurement
    capture: RelevancyCapture | None
    provider_failed: bool


def _score_one(task: ScoringTask, metric: CapturingResponseRelevancy) -> _Attempt:
    """Score one task, converting any judge failure into a stated absence."""
    captured_before = len(metric.captures)
    sample = SingleTurnSample(user_input=task.question, response=task.response)

    # Broad by intent: this is the boundary around a paid third-party judge, and
    # its job is to turn any failure into a reported non-measurement rather than
    # abandon the rows that would have been scored after it.
    try:
        raw = metric.single_turn_score(sample)
    except Exception as exc:
        return _Attempt(
            measurement=Measurement.missing(f"{type(exc).__name__}: {exc}"),
            capture=None,
            provider_failed=True,
        )

    capture = metric.captures[-1] if len(metric.captures) > captured_before else None
    if math.isnan(raw):
        return _Attempt(
            measurement=Measurement.missing("RAGAS returned NaN -- not computable for this row"),
            capture=capture,
            provider_failed=False,
        )
    return _Attempt(measurement=Measurement.of(float(raw)), capture=capture, provider_failed=False)


# RAGAS retries a rate-limit or connection error with backoff before giving up,
# so a provider that is down costs about a minute per row to rediscover. Two
# consecutive failures is enough to call it down and stop paying that minute for
# every remaining row; the rows still get recorded, as not attempted.
ABORT_AFTER_CONSECUTIVE_FAILURES: Final = 2


def score_tasks(
    tasks: Sequence[ScoringTask],
    *,
    metric: CapturingResponseRelevancy,
    ledger: JudgeLedger,
    budget_requests: int,
) -> tuple[ScoringResult, ...]:
    """Score every task serially, stopping cleanly at the cap or on a dead judge."""
    results: list[ScoringResult] = []
    consecutive_failures = 0
    abort_reason: str | None = None

    for task in tasks:
        skip_reason = abort_reason or _budget_block(ledger, budget_requests)
        if skip_reason is not None:
            results.append(
                ScoringResult(
                    task=task,
                    measurement=Measurement.missing(skip_reason),
                    capture=None,
                )
            )
            continue

        attempt = _score_one(task, metric)
        results.append(
            ScoringResult(task=task, measurement=attempt.measurement, capture=attempt.capture)
        )

        consecutive_failures = consecutive_failures + 1 if attempt.provider_failed else 0
        if consecutive_failures >= ABORT_AFTER_CONSECUTIVE_FAILURES:
            abort_reason = (
                f"not attempted: judge unreachable after {consecutive_failures} "
                f"consecutive failures -- {attempt.measurement.reason}"
            )

    return tuple(results)


def _budget_block(ledger: JudgeLedger, budget_requests: int) -> str | None:
    """Return the reason the next row must not be attempted, or None to proceed."""
    if ledger.requests + REQUESTS_PER_ROW > budget_requests:
        return (
            f"not attempted: budget cap of {budget_requests} judge requests "
            f"reached after {ledger.requests}"
        )
    return None
