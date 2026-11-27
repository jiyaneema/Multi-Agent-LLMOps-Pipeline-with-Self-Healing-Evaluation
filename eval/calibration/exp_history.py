"""Experiment 4, offline arm -- variance recovered from measurements already paid for.

The run database holds several scored attempts at each golden question, every
one produced by the same ``gpt-6-sol`` judge the live arm would use. Re-reading
them costs nothing and answers the question a single sample cannot: how wide is
the spread of ``answer_relevancy`` around the value a report quotes?

Replicates split into two kinds, and keeping them apart is the whole value of
this arm:

* **identical answer text** -- the pipeline produced byte-identical output twice,
  so the spread is the *metric's* own sampling noise with nothing else moving.
* **differing answer text** -- the spread mixes metric noise with genuine
  variation in what the pipeline generated, and cannot be attributed to either.

A margin defended with the second number alone would be defended with the wrong
error bar.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from eval.calibration.measurement import Summary, summarize_values

if TYPE_CHECKING:
    from eval.calibration.dataset import Category, GoldenRow, StoredRun

_DIGEST_LENGTH = 12


@dataclass(frozen=True, slots=True)
class Observation:
    """One historical relevance measurement of one answer."""

    created_at: str
    answer_digest: str
    answer_chars: int
    relevance: float
    healing_attempts: int
    judge_model: str


@dataclass(frozen=True, slots=True)
class ReplicateGroup:
    """Every historical relevance measurement for one golden question."""

    question_id: int
    category: Category
    question: str
    observations: tuple[Observation, ...]
    distinct_answers: int
    summary: Summary

    @property
    def spread_source(self) -> str:
        """Name what the spread in this group can honestly be attributed to."""
        if self.distinct_answers == 1:
            return "metric_sampling_only"
        return "metric_sampling_and_answer_variation"

    def as_json(self) -> dict[str, object]:
        """Render for an artifact file."""
        return {
            "question_id": self.question_id,
            "category": self.category,
            "question": self.question,
            "distinct_answers": self.distinct_answers,
            "spread_source": self.spread_source,
            "summary": self.summary.as_json(),
            "observations": [
                {
                    "created_at": observation.created_at,
                    "answer_digest": observation.answer_digest,
                    "answer_chars": observation.answer_chars,
                    "relevance": observation.relevance,
                    "healing_attempts": observation.healing_attempts,
                    "judge_model": observation.judge_model,
                }
                for observation in self.observations
            ],
        }


def _digest(text: str) -> str:
    """Short content fingerprint, so identical answers are detectable by eye."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:_DIGEST_LENGTH]


def replicates(
    golden: tuple[GoldenRow, ...], runs: tuple[StoredRun, ...]
) -> tuple[ReplicateGroup, ...]:
    """Group historical relevance measurements by golden question.

    Runs whose question is not in the current golden set are dropped: they came
    from ad-hoc dashboard queries, and attributing them to a category would
    invent provenance the database does not record. Rows whose relevance is
    NULL are dropped too -- the judge did not measure them, and the refusal
    category is marked not-applicable by design.
    """
    index = {row.question: row for row in golden}
    grouped: dict[int, list[Observation]] = defaultdict(list)

    for run in runs:
        row = index.get(run.question)
        if row is None or run.relevance_score is None:
            continue
        grouped[row.id].append(
            Observation(
                created_at=run.created_at,
                answer_digest=_digest(run.generated_answer),
                answer_chars=len(run.generated_answer),
                relevance=run.relevance_score,
                healing_attempts=run.healing_attempts,
                judge_model=run.judge_model,
            )
        )

    by_id = {row.id: row for row in golden}
    groups: list[ReplicateGroup] = []
    for question_id, observations in sorted(grouped.items()):
        row = by_id[question_id]
        ordered = tuple(sorted(observations, key=lambda item: item.created_at))
        groups.append(
            ReplicateGroup(
                question_id=question_id,
                category=row.category,
                question=row.question,
                observations=ordered,
                distinct_answers=len({item.answer_digest for item in ordered}),
                summary=summarize_values([item.relevance for item in ordered]),
            )
        )
    return tuple(groups)


@dataclass(frozen=True, slots=True)
class FixedAnswerSpread:
    """Metric-only spread: one question, one byte-identical answer, n scorings."""

    question_id: int
    category: Category
    answer_digest: str
    values: tuple[float, ...]
    summary: Summary

    def as_json(self) -> dict[str, object]:
        """Render for an artifact file."""
        return {
            "question_id": self.question_id,
            "category": self.category,
            "answer_digest": self.answer_digest,
            "values": list(self.values),
            "summary": self.summary.as_json(),
        }


def fixed_answer_spreads(groups: tuple[ReplicateGroup, ...]) -> tuple[FixedAnswerSpread, ...]:
    """Isolate the groups where only the metric moved."""
    spreads: list[FixedAnswerSpread] = []
    for group in groups:
        by_digest: dict[str, list[float]] = defaultdict(list)
        for observation in group.observations:
            by_digest[observation.answer_digest].append(observation.relevance)
        for digest, values in by_digest.items():
            if len(values) < 2:
                continue
            spreads.append(
                FixedAnswerSpread(
                    question_id=group.question_id,
                    category=group.category,
                    answer_digest=digest,
                    values=tuple(values),
                    summary=summarize_values(values),
                )
            )
    return tuple(spreads)
