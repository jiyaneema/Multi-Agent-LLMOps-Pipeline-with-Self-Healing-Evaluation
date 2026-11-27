"""Which attempt gets published, and on what evidence.

Two separate failures are pinned here.

``evaluation_passed`` is the authoritative verdict, so it has to dominate the
ranking. ``refusal`` and ``injection`` rows are judged behaviourally -- no
metric threshold is involved -- and on a row whose golden reference *is* the
mandated refusal sentence no metric is even requested, so a ranking built from
the mean alone had nothing to separate a failing attempt from a passing one and
``max`` published the earliest. Even on a scored row the mean and the verdict
can disagree, because one metric below its own bar fails a row whose other two
are perfect.

And a partially measured attempt must not be averaged or ranked as a whole one.
That is the case nothing else in the suite reaches: every other test scores all
three metrics or none of them, and for those two shapes a denominator of
``len(measured)`` and a denominator of ``len(scores)`` agree. One metric failing
while the others succeed is the shape that tells them apart, and it is the exact
shape a flaky judge produces.
"""

from __future__ import annotations

import pytest

from pipeline.graph import _with_best_attempt
from pipeline.scoring import (
    attempt_entry,
    attempt_rank,
    fully_measured,
    mean_of,
    metric_scores,
)
from pipeline.state import PipelineState, default_state
from rag.retriever import REFUSAL_SENTENCE

ALL_MEASURED = (0.9, 0.6, 0.3)
ONE_MISSING = (0.9, None, 0.3)
NOTHING_MEASURED = (None, None, None)

# A factual row's verdict is per-metric, so the higher mean can be the failure:
# two perfect metrics do not buy a third one past its own bar.
PASSES_EVERY_THRESHOLD = (0.80, 0.75, 0.70)
MISSES_ONE_THRESHOLD = (1.0, 1.0, 0.69)
PASSING_MEAN = 0.75
MISSING_MEAN = 2.69 / 3


def _attempt(
    scores: tuple[float | None, float | None, float | None],
    attempt: int = 0,
    *,
    passed: bool = False,
) -> PipelineState:
    state = default_state()
    state["faithfulness_score"], state["relevance_score"], state["context_precision_score"] = scores
    state["healing_attempts"] = attempt
    state["generated_answer"] = f"answer from attempt {attempt}"
    state["eval_status"] = "ok" if all(score is not None for score in scores) else "failed"
    state["evaluation_passed"] = passed
    return state


def _refusal_attempt(attempt: int = 0, *, passed: bool = False) -> PipelineState:
    """One attempt on a row whose own reference answer is the refusal sentence.

    ``eval_status`` is "ok" with every score None because that is what the
    evaluator really reports for such a row: all three metrics come back
    ``not_applicable``, which is not a failure, so nothing was measured and
    nothing went wrong.
    """
    state = _attempt(NOTHING_MEASURED, attempt, passed=passed)
    state["reference_answer"] = REFUSAL_SENTENCE
    state["question_category"] = "refusal"
    state["eval_status"] = "ok"
    return state


def test_the_mean_divides_by_the_measured_scores_only() -> None:
    assert mean_of([0.9, None, 0.3]) == pytest.approx(0.6)
    assert mean_of([0.9, None, None]) == pytest.approx(0.9)


def test_the_mean_of_nothing_measured_is_absent_not_zero() -> None:
    assert mean_of([]) is None
    assert mean_of([None, None, None]) is None


def test_a_zero_score_is_a_measurement_and_counts() -> None:
    assert mean_of([0.0, 1.0]) == pytest.approx(0.5)
    assert mean_of([0.0]) == pytest.approx(0.0)


def test_metric_scores_are_read_in_report_order() -> None:
    assert metric_scores(_attempt(ALL_MEASURED)) == [0.9, 0.6, 0.3]


@pytest.mark.parametrize(
    ("scores", "expected"),
    [
        (ALL_MEASURED, True),
        (ONE_MISSING, False),
        ((None, 0.6, 0.3), False),
        ((0.9, 0.6, None), False),
        (NOTHING_MEASURED, False),
    ],
)
def test_fully_measured_needs_every_metric(
    scores: tuple[float | None, float | None, float | None], expected: bool
) -> None:
    assert fully_measured(_attempt(scores)) is expected


def test_a_passing_attempt_outranks_a_failing_one_on_a_row_that_owes_no_metrics() -> None:
    failed_first = _refusal_attempt(0)
    passed_later = _refusal_attempt(1, passed=True)

    assert attempt_rank(passed_later) > attempt_rank(failed_first)
    assert max([failed_first, passed_later], key=attempt_rank) is passed_later


def test_a_passing_attempt_outranks_a_failing_one_with_a_higher_mean() -> None:
    failing_high_mean = _attempt(MISSES_ONE_THRESHOLD, 0)
    passing_low_mean = _attempt(PASSES_EVERY_THRESHOLD, 1, passed=True)

    assert attempt_rank(passing_low_mean) > attempt_rank(failing_high_mean)
    assert max([failing_high_mean, passing_low_mean], key=attempt_rank) is passing_low_mean


def test_a_pass_outranks_a_failure_even_when_only_the_failure_was_measured() -> None:
    measured_failure = _attempt(ALL_MEASURED, 0)
    unmeasured_pass = _refusal_attempt(1, passed=True)

    assert max([measured_failure, unmeasured_pass], key=attempt_rank) is unmeasured_pass


def test_a_verdict_that_is_not_the_bool_true_is_not_a_pass() -> None:
    """A truthy non-bool must not promote an attempt over a demonstrated pass.

    ``PipelineState`` is a ``TypedDict``, so nothing stops a key being absent or
    carrying another type at runtime, and promoting an attempt on the strength
    of a type confusion would publish exactly the failing answer this ranking
    exists to keep out.
    """
    absent = _refusal_attempt(0)
    del absent["evaluation_passed"]
    truthy = _refusal_attempt(1)
    truthy["evaluation_passed"] = "yes"
    genuine = _refusal_attempt(2, passed=True)

    assert attempt_rank(genuine) > attempt_rank(absent)
    assert attempt_rank(genuine) > attempt_rank(truthy)


def test_the_better_of_two_passing_attempts_wins() -> None:
    weak = _attempt((0.8, 0.8, 0.8), 0, passed=True)
    strong = _attempt((0.9, 0.9, 0.9), 1, passed=True)

    assert max([weak, strong], key=attempt_rank) is strong


def test_a_tie_between_two_passing_attempts_keeps_the_earlier_one() -> None:
    first = _refusal_attempt(0, passed=True)
    second = _refusal_attempt(1, passed=True)

    assert max([first, second], key=attempt_rank) is first


def test_a_fully_measured_failure_outranks_a_higher_scoring_partial_failure() -> None:
    complete_but_poor = _attempt((0.1, 0.1, 0.1), 0)
    partial_but_excellent = _attempt((1.0, None, None), 1)

    assert attempt_rank(complete_but_poor) > attempt_rank(partial_but_excellent)
    assert max([partial_but_excellent, complete_but_poor], key=attempt_rank) is complete_but_poor


def test_the_better_of_two_complete_failures_wins() -> None:
    weak = _attempt((0.4, 0.4, 0.4), 0)
    strong = _attempt((0.8, 0.8, 0.8), 1)

    assert max([weak, strong], key=attempt_rank) is strong


def test_two_failures_that_measured_nothing_keep_the_earlier_one() -> None:
    first = _attempt(NOTHING_MEASURED, 0)
    second = _attempt(NOTHING_MEASURED, 1)

    assert max([first, second], key=attempt_rank) is first


def test_a_measured_mean_outranks_an_unmeasured_one_at_equal_pass_state() -> None:
    """A real 0.0 mean must not be indistinguishable from no mean at all.

    Both attempts count as fully measured -- one owes nothing, the other owes
    three and got three -- so the measurement term cannot separate them, and a
    mean term that substitutes 0.0 for "absent" would rank them equal.
    """
    owes_nothing = _refusal_attempt(0)
    measured_at_zero = _attempt((0.0, 0.0, 0.0), 1)

    assert attempt_rank(measured_at_zero) > attempt_rank(owes_nothing)


def test_the_published_attempt_is_the_one_that_passed() -> None:
    attempts = [_refusal_attempt(0), _refusal_attempt(1, passed=True)]

    published = _with_best_attempt(attempts[-1], attempts)

    assert published["final_report"]["best_attempt"] == 1
    assert published["evaluation_passed"] is True
    assert published["generated_answer"] == "answer from attempt 1"


def test_a_published_attempt_that_measured_nothing_reports_no_mean() -> None:
    attempts = [_refusal_attempt(0), _refusal_attempt(1, passed=True)]

    report = _with_best_attempt(attempts[-1], attempts)["final_report"]

    assert report["best_mean_score"] is None
    assert report["first_mean_score"] is None
    assert report["healing_score_delta"] is None


def test_the_reported_means_follow_the_attempt_that_was_published() -> None:
    """The delta reports the published attempt honestly, sign and all.

    Promoting the attempt that passed can lower the published mean, and the
    figure that says so is the true one: the alternative is a report whose
    scores belong to an attempt the run did not return.
    """
    attempts = [_attempt(MISSES_ONE_THRESHOLD, 0), _attempt(PASSES_EVERY_THRESHOLD, 1, passed=True)]

    report = _with_best_attempt(attempts[-1], attempts)["final_report"]

    assert report["best_attempt"] == 1
    assert report["best_mean_score"] == pytest.approx(PASSING_MEAN)
    assert report["first_mean_score"] == pytest.approx(MISSING_MEAN)
    assert report["healing_score_delta"] == pytest.approx(PASSING_MEAN - MISSING_MEAN)


def test_an_entry_reports_its_mean_and_whether_it_was_complete() -> None:
    entry = attempt_entry(_attempt(ONE_MISSING, 2))

    assert entry["attempt"] == 2
    assert entry["relevance_score"] is None
    assert entry["fully_measured"] is False
    assert entry["mean_measured_score"] == pytest.approx(0.6)


def test_an_entry_with_nothing_measured_reports_no_mean() -> None:
    entry = attempt_entry(_attempt(NOTHING_MEASURED))

    assert entry["fully_measured"] is False
    assert entry["mean_measured_score"] is None
