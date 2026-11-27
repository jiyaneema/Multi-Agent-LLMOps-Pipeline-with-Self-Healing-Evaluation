"""Run the real compiled graph with every network call replaced.

The graph under test is ``pipeline.graph.app`` itself -- the same nodes, edges
and conditional router that production uses. Only the three paid calls are
swapped: the QA model, the healer model, and the RAGAS judge.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from fakes import ChatRecorder, FakeVectorStore

from agents import eval_agent as eval_module
from agents import healer_agent as healer_module
from agents import qa_agent as qa_module
from agents.eval_agent import (
    CONTEXT_PRECISION,
    FAITHFULNESS,
    RELEVANCE,
    MetricOutcome,
)
from pipeline.graph import app
from pipeline.state import PipelineState, default_state

QA_MARKER = "🔵 QA Agent:"
EVAL_MARKER = "🔵 Eval Agent:"
HEALER_MARKER = "🔴 Healer Agent: Attempt #"

FAILING_SCORES = (0.1, 0.2, 0.3)
PASSING_SCORES = (0.9, 0.9, 0.9)

CONTEXT_CHUNK = "CONTEXT-SENTINEL: the retriever found this passage."


@dataclass(frozen=True)
class PipelineFakes:
    """What the offline substitutes should do during one graph run."""

    scores: tuple[float, float, float] = FAILING_SCORES
    healer_error: Exception | None = None
    chunks: tuple[str, ...] = (CONTEXT_CHUNK,)


@dataclass
class WiredPipeline:
    """Handles on the substituted seams, plus the graph entry point."""

    qa_model: ChatRecorder
    healer_model: ChatRecorder
    eval_runs: list[dict[str, object]] = field(default_factory=list)

    def invoke(self, state: PipelineState) -> PipelineState:
        return app.invoke(state)

    def node_counts(self, log: list[str]) -> dict[str, int]:
        """How many times each looping node reported itself in the log."""
        return {
            "qa": sum(1 for line in log if line.startswith(QA_MARKER)),
            "eval": sum(1 for line in log if line.startswith(EVAL_MARKER)),
            "healer": sum(1 for line in log if line.startswith(HEALER_MARKER)),
        }


def _outcomes(scores: tuple[float, float, float]) -> list[MetricOutcome]:
    """Three measured metric outcomes, in the order the node reads them."""
    names = (FAITHFULNESS, RELEVANCE, CONTEXT_PRECISION)
    return [
        MetricOutcome(name=name, status="ok", score=score, error=None)
        for name, score in zip(names, scores, strict=True)
    ]


def wire(monkeypatch: pytest.MonkeyPatch, fakes: PipelineFakes) -> WiredPipeline:
    """Replace the retriever, both chat models and the judge for one test."""
    qa_model = ChatRecorder(reply="A grounded answer.")
    healer_model = ChatRecorder(reply="Use only the context.", error=fakes.healer_error)
    wired = WiredPipeline(qa_model=qa_model, healer_model=healer_model)

    def record_evaluation(**kwargs: object) -> list[MetricOutcome]:
        wired.eval_runs.append(kwargs)
        return _outcomes(fakes.scores)

    monkeypatch.setattr(qa_module, "shared_vector_store", FakeVectorStore(list(fakes.chunks)))
    monkeypatch.setattr(qa_module, "ChatOpenAI", qa_model.model_class())
    monkeypatch.setattr(healer_module, "ChatOpenAI", healer_model.model_class())
    monkeypatch.setattr(eval_module, "evaluate_row", record_evaluation)
    return wired


def starting_state(question: str = "What does the document say?") -> PipelineState:
    """A fresh full state, as ``run_pipeline`` would build it."""
    state = default_state()
    state["question"] = question
    state["reference_answer"] = "The document says so."
    state["system_prompt"] = "Answer from the context only."
    return state
