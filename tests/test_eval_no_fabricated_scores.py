"""The evaluator must report failure as failure, never as a plausible number.

Every test here guards one way a score used to be invented: a dead judge
scored as 0.5, a not-computable metric scored as 0.0, a NaN sailing through
``float(raw or 0.0)``, and a pass decision that ignored context precision.
"""

from __future__ import annotations

import math

import pytest
from fakes import (
    HEALTHY_SCRIPT,
    NO_STATEMENTS,
    STATEMENTS,
    RaisingJudge,
    ScriptedJudge,
    fake_embeddings,
)

from agents import eval_agent as eval_module
from agents.eval_agent import (
    CONTEXT_PRECISION,
    FAITHFULNESS,
    METRIC_THRESHOLDS,
    RELEVANCE,
    MetricOutcome,
    eval_agent,
    evaluate_row,
)
from pipeline.state import default_state

QUESTION = "What does the document say?"
ANSWER = "The document says so."
CONTEXT = "The document says so, in writing."

JUDGE_FAILURE = "Connection refused by the judge provider"


def _state() -> dict[str, object]:
    """A state whose QA step already succeeded, ready for evaluation."""
    state = default_state()
    state["question"] = QUESTION
    state["generated_answer"] = ANSWER
    state["retrieved_chunks"] = [CONTEXT]
    return state


def _inject_judge(monkeypatch: pytest.MonkeyPatch, judge: object) -> None:
    """Point the node's shared components at an offline judge."""
    monkeypatch.setattr(eval_module, "_shared_components", lambda: (judge, fake_embeddings()))


def test_raising_judge_makes_every_metric_failed_with_no_score() -> None:
    judge = RaisingJudge(RuntimeError(JUDGE_FAILURE))

    outcomes = evaluate_row(QUESTION, ANSWER, [CONTEXT], llm=judge, embeddings=fake_embeddings())

    assert [outcome.status for outcome in outcomes] == ["failed", "failed", "failed"]
    assert [outcome.score for outcome in outcomes] == [None, None, None]
    assert all(JUDGE_FAILURE in str(outcome.error) for outcome in outcomes)


def test_judge_failure_is_never_reported_as_a_midpoint_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _inject_judge(monkeypatch, RaisingJudge(RuntimeError(JUDGE_FAILURE)))

    delta = eval_agent(_state())

    assert delta["faithfulness_score"] is None
    assert delta["relevance_score"] is None
    assert delta["context_precision_score"] is None
    assert delta["eval_status"] == "failed"
    assert delta["evaluation_passed"] is False
    assert JUDGE_FAILURE in str(delta["error"])
    # 0.5 was the old "neutral" substitute for a metric that never ran.
    assert "0.5" not in repr(delta)


def test_uncomputable_metric_is_indeterminate_not_failed() -> None:
    # The judge extracts zero statements from the answer, so faithfulness has
    # nothing to score; the other two metrics get no scripted reply and fail.
    judge = ScriptedJudge({STATEMENTS: NO_STATEMENTS})

    outcomes = evaluate_row(QUESTION, ANSWER, [CONTEXT], llm=judge, embeddings=fake_embeddings())
    by_name = {outcome.name: outcome for outcome in outcomes}

    assert by_name[FAITHFULNESS].status == "indeterminate"
    assert by_name[FAITHFULNESS].score is None
    assert by_name[RELEVANCE].status == "failed"
    assert by_name[CONTEXT_PRECISION].status == "failed"


def test_nan_is_truthy_so_it_must_be_rejected_explicitly() -> None:
    not_a_number = float("nan")

    # The trap the old code fell into: NaN survives an ``or`` fallback intact.
    assert bool(not_a_number) is True
    assert math.isnan(float(not_a_number or 0.0))

    outcome = eval_module._classify(FAITHFULNESS, not_a_number)

    assert outcome.status == "indeterminate"
    assert outcome.score is None


def test_no_nan_ever_reaches_a_reported_score(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Faithfulness cannot be computed (zero statements) while the other two
    # metrics answer normally, so the node reports a mix.
    _inject_judge(monkeypatch, ScriptedJudge({**HEALTHY_SCRIPT, STATEMENTS: NO_STATEMENTS}))

    delta = eval_agent(_state())
    reported = [
        delta["faithfulness_score"],
        delta["relevance_score"],
        delta["context_precision_score"],
    ]

    assert delta["faithfulness_score"] is None
    assert not any(score is not None and math.isnan(score) for score in reported)
    assert isinstance(delta["relevance_score"], float)
    assert isinstance(delta["context_precision_score"], float)
    # An unmeasurable metric cannot be waved through as a pass.
    assert delta["eval_status"] == "failed"
    assert delta["evaluation_passed"] is False


def _ok(name: str, score: float | None) -> MetricOutcome:
    """One metric outcome, measured when a score is given."""
    if score is None:
        return MetricOutcome(name=name, status="failed", score=None, error="boom")
    return MetricOutcome(name=name, status="ok", score=score, error=None)


@pytest.mark.parametrize(
    ("faithfulness", "relevance", "context_precision", "expected_pass"),
    [
        # The old gate displayed context precision but left it out of the
        # decision, so this row used to pass.
        (1.0, 1.0, 0.0, False),
        (
            METRIC_THRESHOLDS[FAITHFULNESS],
            METRIC_THRESHOLDS[RELEVANCE],
            METRIC_THRESHOLDS[CONTEXT_PRECISION],
            True,
        ),
        (1.0, 1.0, 0.69, False),
        (1.0, 1.0, None, False),
        (None, None, None, False),
    ],
)
def test_pass_requires_all_three_metrics_at_threshold(
    monkeypatch: pytest.MonkeyPatch,
    faithfulness: float | None,
    relevance: float | None,
    context_precision: float | None,
    expected_pass: bool,
) -> None:
    monkeypatch.setattr(
        eval_module,
        "evaluate_row",
        lambda *args, **kwargs: [
            _ok(FAITHFULNESS, faithfulness),
            _ok(RELEVANCE, relevance),
            _ok(CONTEXT_PRECISION, context_precision),
        ],
    )

    delta = eval_agent(_state())

    assert delta["evaluation_passed"] is expected_pass


@pytest.mark.parametrize("chunks", [[], [""], ["   ", "\n\t"]])
def test_empty_context_raises_instead_of_scoring_zero(chunks: list[str]) -> None:
    with pytest.raises(ValueError, match="retrieval failure"):
        evaluate_row(
            QUESTION,
            ANSWER,
            chunks,
            llm=ScriptedJudge(HEALTHY_SCRIPT),
            embeddings=fake_embeddings(),
        )


def test_empty_context_is_reported_as_a_failed_evaluation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _inject_judge(monkeypatch, ScriptedJudge(HEALTHY_SCRIPT))
    state = _state()
    state["retrieved_chunks"] = ["   "]

    delta = eval_agent(state)

    assert delta["eval_status"] == "failed"
    assert delta["evaluation_passed"] is False
    assert "ValueError" in str(delta["error"])
    assert delta["faithfulness_score"] is None


def test_healthy_judge_reports_three_real_numbers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _inject_judge(monkeypatch, ScriptedJudge(HEALTHY_SCRIPT))

    delta = eval_agent(_state())

    assert delta["eval_status"] == "ok"
    assert delta["error"] is None
    for key in ("faithfulness_score", "relevance_score", "context_precision_score"):
        assert isinstance(delta[key], float)
        assert not math.isnan(delta[key])
