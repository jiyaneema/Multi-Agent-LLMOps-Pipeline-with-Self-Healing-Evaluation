"""Nodes return partial deltas; exactly one channel accumulates.

``pipeline_log`` is the only reduced channel, and a node must never append to
the list it was handed: LangGraph passes the node the same list object that
backs the channel, so an in-place append plus the reducer records every line
twice -- and leaks the mutation back into the caller's own dict.
"""

from __future__ import annotations

import copy
import operator
from typing import Annotated, get_args, get_origin, get_type_hints

import pytest
from pipeline_harness import (
    PASSING_SCORES,
    PipelineFakes,
    starting_state,
    wire,
)

from agents.eval_agent import eval_agent
from agents.healer_agent import healer_agent
from agents.qa_agent import qa_agent
from pipeline.state import PipelineState

PRIOR_LINE = "PRIOR-LOG-LINE: written by an earlier node"

QA_DELTA_KEYS = {
    "retrieved_chunks",
    "generated_answer",
    "qa_status",
    "pipeline_log",
    "error",
}
EVAL_DELTA_KEYS = {
    "faithfulness_score",
    "relevance_score",
    "context_precision_score",
    "eval_status",
    "evaluation_passed",
    "pipeline_log",
    "error",
}
HEALER_DELTA_KEYS = {
    "healing_attempts",
    "system_prompt",
    "generated_answer",
    "pipeline_log",
    "error",
}


def test_pipeline_log_is_the_only_reduced_channel() -> None:
    hints = get_type_hints(PipelineState, include_extras=True)
    reduced = {name for name, hint in hints.items() if get_origin(hint) is Annotated}

    assert reduced == {"pipeline_log"}
    assert operator.add in get_args(hints["pipeline_log"])[1:]


def test_single_attempt_run_records_each_log_line_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = wire(monkeypatch, PipelineFakes(scores=PASSING_SCORES))

    final = wired.invoke(starting_state())
    log = final["pipeline_log"]

    assert final["evaluation_passed"] is True
    assert wired.node_counts(log) == {"qa": 1, "eval": 1, "healer": 0}
    assert len(log) == len(set(log))


def test_graph_run_does_not_mutate_the_callers_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = wire(monkeypatch, PipelineFakes(scores=PASSING_SCORES))
    state = starting_state()
    before = copy.deepcopy(state)
    caller_log = state["pipeline_log"]

    final = wired.invoke(state)

    assert final["pipeline_log"], "the run produced no log at all"
    assert state == before
    assert caller_log == []


@pytest.mark.parametrize(
    ("node", "expected_keys"),
    [
        (qa_agent, QA_DELTA_KEYS),
        (eval_agent, EVAL_DELTA_KEYS),
        (healer_agent, HEALER_DELTA_KEYS),
    ],
)
def test_node_returns_only_the_keys_it_wrote(
    monkeypatch: pytest.MonkeyPatch,
    node: object,
    expected_keys: set[str],
) -> None:
    wire(monkeypatch, PipelineFakes(scores=PASSING_SCORES))
    state = starting_state()
    state["retrieved_chunks"] = ["context for the evaluator"]

    delta = node(state)

    assert set(delta) == expected_keys
    assert set(delta) <= set(PipelineState.__annotations__)


@pytest.mark.parametrize("node", [qa_agent, eval_agent, healer_agent])
def test_node_leaves_its_input_state_untouched(
    monkeypatch: pytest.MonkeyPatch, node: object
) -> None:
    wire(monkeypatch, PipelineFakes(scores=PASSING_SCORES))
    state = starting_state()
    state["retrieved_chunks"] = ["context for the evaluator"]
    state["pipeline_log"] = [PRIOR_LINE]
    before = copy.deepcopy(state)

    delta = node(state)

    assert state == before
    assert PRIOR_LINE not in delta["pipeline_log"]
