"""The self-healing loop must terminate, and must not pay for infrastructure.

Worst case is exactly nine node executions: three QA, three eval, two healer.
The bound holds only because ``healer_agent`` counts its attempt *before* its
model call -- a healer that always fails would otherwise rewrite forever.
``should_heal`` additionally refuses to spend a healer call when the plumbing,
rather than the prompt, is what failed.
"""

from __future__ import annotations

import pytest
from langgraph.graph import END
from pipeline_harness import (
    FAILING_SCORES,
    PipelineFakes,
    starting_state,
    wire,
)

from pipeline.graph import MAX_HEALING_ATTEMPTS, should_heal
from pipeline.state import PipelineState, default_state

HEALER = "healer"


def _routing_state(
    eval_status: str = "ok",
    qa_status: str = "ok",
    chunks: tuple[str, ...] = ("context",),
    attempts: int = 0,
) -> PipelineState:
    """A post-evaluation state whose answer failed the quality gate."""
    state = default_state()
    state["eval_status"] = eval_status
    state["qa_status"] = qa_status
    state["retrieved_chunks"] = list(chunks)
    state["evaluation_passed"] = False
    state["healing_attempts"] = attempts
    return state


def test_end_is_the_langgraph_terminal_literal() -> None:
    assert END == "__end__"


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (_routing_state(), HEALER),
        (_routing_state(attempts=MAX_HEALING_ATTEMPTS - 1), HEALER),
        (_routing_state(eval_status="failed"), END),
        (_routing_state(eval_status="pending"), END),
        (_routing_state(qa_status="failed"), END),
        (_routing_state(qa_status="pending"), END),
        (_routing_state(chunks=()), END),
        (_routing_state(attempts=MAX_HEALING_ATTEMPTS), END),
        (_routing_state(attempts=MAX_HEALING_ATTEMPTS + 1), END),
    ],
)
def test_healer_runs_only_for_a_healthy_run_with_a_poor_answer(
    state: PipelineState, expected: str
) -> None:
    assert should_heal(state) == expected


def test_a_passing_evaluation_never_reaches_the_healer() -> None:
    state = _routing_state()
    state["evaluation_passed"] = True

    assert should_heal(state) == END


@pytest.mark.parametrize(
    "broken",
    [
        {"eval_status": "failed"},
        {"qa_status": "failed"},
        {"chunks": ()},
    ],
)
def test_infrastructure_failure_buys_zero_healer_calls(
    broken: dict[str, object],
) -> None:
    for attempts in range(MAX_HEALING_ATTEMPTS + 1):
        assert should_heal(_routing_state(attempts=attempts, **broken)) == END


def test_failing_healer_still_terminates_after_exactly_nine_nodes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = wire(
        monkeypatch,
        PipelineFakes(scores=FAILING_SCORES, healer_error=RuntimeError("healer provider down")),
    )

    final = wired.invoke(starting_state())

    assert wired.qa_model.call_count == 3
    assert len(wired.eval_runs) == 3
    assert wired.healer_model.call_count == 2
    assert wired.node_counts(final["pipeline_log"]) == {"qa": 3, "eval": 3, "healer": 2}
    assert final["healing_attempts"] == MAX_HEALING_ATTEMPTS
    assert final["evaluation_passed"] is False


def test_successful_healer_also_stops_at_the_attempt_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = wire(monkeypatch, PipelineFakes(scores=FAILING_SCORES))

    final = wired.invoke(starting_state())

    assert wired.node_counts(final["pipeline_log"]) == {"qa": 3, "eval": 3, "healer": 2}
    assert final["healing_attempts"] == MAX_HEALING_ATTEMPTS
    assert wired.healer_model.call_count == MAX_HEALING_ATTEMPTS


def test_qa_failure_short_circuits_the_loop_without_healing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = wire(monkeypatch, PipelineFakes(scores=FAILING_SCORES, chunks=()))

    final = wired.invoke(starting_state())

    assert final["qa_status"] == "failed"
    assert wired.healer_model.call_count == 0
    assert wired.node_counts(final["pipeline_log"]) == {"qa": 1, "eval": 1, "healer": 0}
