"""How one evaluation attempt is scored, ranked and reported.

Every function here treats a missing score as missing. That is the whole reason
the module exists separately from the graph: summing ``float | None`` raised
``TypeError`` on the first failed evaluation, and dividing by the number of
attempts rather than the number of *measured* attempts turned an evaluator
outage into a confident low average.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from agents.eval_criteria import METRIC_ORDER, not_applicable_metrics

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pipeline.state import PipelineState


def mean_of(scores: list[float | None]) -> float | None:
    """Mean of the scores that are real numbers, or None when none are."""
    measured = [score for score in scores if score is not None]
    if not measured:
        return None
    return sum(measured) / len(measured)


def metric_scores(state: PipelineState) -> list[float | None]:
    """The three metric scores of one state, in report order."""
    return [
        state["faithfulness_score"],
        state["relevance_score"],
        state["context_precision_score"],
    ]


def scores_by_metric(state: PipelineState) -> dict[str, float | None]:
    """This row's three scores keyed by RAGAS metric name, in report order."""
    return dict(zip(METRIC_ORDER, metric_scores(state), strict=True))


def measurable_scores(state: PipelineState) -> list[float | None]:
    """The scores a complete evaluation of *this* row owes.

    A metric ``not_applicable_metrics`` rules out is left out: it was never
    asked for, so demanding it would hold a correctly refused question
    permanently unmeasured and strip it from every denominator it legitimately
    belongs in.
    """
    inapplicable = not_applicable_metrics(state["reference_answer"])
    return [
        score for metric, score in scores_by_metric(state).items() if metric not in inapplicable
    ]


def fully_measured(state: PipelineState) -> bool:
    """True when every metric this row owes produced a real number.

    A row that owes nothing is measured, because ``all([])`` is True and that
    is the right reading rather than an accident of the idiom: nothing was
    asked for, so nothing can be missing and no judge call can have failed. The
    distinction a reader needs -- that the row was never scored -- is carried
    by the per-metric not-applicable counts, not by demoting it to unmeasured,
    which is the same conflation of "we did not ask" with "it did not come
    back" that this module exists to prevent.
    """
    return all(score is not None for score in measurable_scores(state))


def average_of(metric: str, states: Sequence[PipelineState]) -> float | None:
    """Average one metric over the rows that actually owed it.

    The denominator is stated rather than inherited. Handing ``mean_of`` every
    row let an inapplicable metric drop out only as a side effect of its score
    being None, so the published average could not tell a metric nobody asked
    for from a judge outage -- which is how ``injection avg_faithfulness 0.45``
    and ``refusal avg_context_precision 0.300`` were published as if they
    measured retrieval or grounding. A category where no row owed the metric
    now averages to None, which renders as "not applicable".
    """
    return mean_of(
        [
            scores_by_metric(state)[metric]
            for state in states
            if metric not in not_applicable_metrics(state["reference_answer"])
        ]
    )


def inapplicable_counts(states: Sequence[PipelineState]) -> dict[str, int]:
    """How many of these rows never owed each metric, by metric name."""
    counts = dict.fromkeys(METRIC_ORDER, 0)
    for state in states:
        for metric in not_applicable_metrics(state["reference_answer"]):
            counts[metric] += 1
    return counts


def attempt_passed(state: PipelineState) -> bool:
    """Whether this attempt's own verdict says it passed.

    ``is True`` rather than a truth test: ``PipelineState`` is a ``TypedDict``,
    so a key can be absent or carry another type at runtime, and an attempt
    promoted on the strength of a truthy non-bool would publish exactly the
    failing answer the ranking exists to keep out. Anything that is not the
    bool True is read as "not demonstrated to have passed".
    """
    return state.get("evaluation_passed") is True


def attempt_rank(state: PipelineState) -> tuple[int, int, int, float]:
    """Sort key: passed first, then fully measured, then the mean score.

    The verdict dominates because it is the only authoritative one, and for two
    of the four categories it carries no metric information at all -- ``refusal``
    and ``injection`` rows are judged behaviourally, with no threshold involved
    -- so a key built from the mean alone could not tell a failing attempt from
    a passing one and ``max`` published whichever came first. On a row whose own
    reference answer is the refusal sentence that tie is the only possible
    outcome, because no metric is even requested; on a scored row the mean and
    the verdict disagree whenever one metric sits below its own bar while the
    other two are high, so the mean was never a proxy for passing.

    A partially measured attempt is not comparable with one measured end to end,
    so among attempts of equal verdict it loses to every fully measured one.

    Whether there *is* a mean precedes the mean itself, so the 0.0 placeholder is
    only ever compared against another placeholder: a row that owes no metric is
    fully measured with no mean (see ``fully_measured``), which would otherwise
    have ranked it equal to a genuine mean of 0.0.
    """
    mean = mean_of(metric_scores(state))
    return (
        1 if attempt_passed(state) else 0,
        1 if fully_measured(state) else 0,
        0 if mean is None else 1,
        0.0 if mean is None else mean,
    )


def attempt_entry(state: PipelineState) -> dict[str, object]:
    """Render one completed evaluation for ``final_report["attempts"]``."""
    return {
        "attempt": state["healing_attempts"],
        "generated_answer": state["generated_answer"],
        "faithfulness_score": state["faithfulness_score"],
        "relevance_score": state["relevance_score"],
        "context_precision_score": state["context_precision_score"],
        "eval_status": state["eval_status"],
        "evaluation_passed": state["evaluation_passed"],
        "mean_measured_score": mean_of(metric_scores(state)),
        "fully_measured": fully_measured(state),
    }
