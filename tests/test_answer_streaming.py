"""The answer may be shown as it is written, without paying for it twice.

Token streaming rides LangGraph's ``"messages"`` stream mode, which carries the
chunks the QA model already emits through the callback system. So the three
things that could go wrong are all asserted here: the text a viewer watched
must be exactly the text that got scored and stored, no other node's model may
write into the answer area, and a run that nobody is watching must ask for the
stream it has always asked for -- a 28-question batch has no answer area.

``StreamingChatRecorder`` is a real ``BaseChatModel``, which is what makes the
production mechanism (``_should_stream`` seeing LangGraph's streaming callback
handler and routing ``invoke`` through ``_stream``) run offline for real.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fakes import FakeVectorStore, StreamingChatRecorder, usage_metadata
from pipeline_harness import CONTEXT_CHUNK, starting_state

from agents import eval_agent as eval_module
from agents import healer_agent as healer_module
from agents import qa_agent as qa_module
from agents.eval_agent import CONTEXT_PRECISION, FAITHFULNESS, RELEVANCE, MetricOutcome
from pipeline import graph as graph_module
from pipeline.graph import (
    MESSAGES_MODE,
    VALUES_MODE,
    _qa_token,
    _stream_attempts,
    run_pipeline,
)
from pipeline.state import PipelineState
from prompts.store import DIRECTORY_VAR, ENABLED_VAR
from storage.history import DB_PATH_VAR, list_runs

QUESTION = "How many dimensions does the embedding have?"
REFERENCE = "384 dimensions."

QA_TOKENS = ("Qdrant ", "stores ", "384-dimensional ", "vectors.")
HEALER_TOKENS = ("HEALER-", "REWRITE-", "SENTINEL")
HEALER_FINGERPRINT = "HEALER"

FAILING = (0.1, 0.2, 0.3)
PASSING = (0.95, 0.95, 0.95)


@pytest.fixture(autouse=True)
def isolated_artifacts(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the real run database and prompt store untouched by these tests."""
    monkeypatch.setenv(DB_PATH_VAR, str(tmp_path / "runs.db"))
    monkeypatch.setenv(DIRECTORY_VAR, str(tmp_path / "versions"))
    monkeypatch.delenv(ENABLED_VAR, raising=False)


@dataclass
class RecordingSink:
    """Stands in for the UI's live answer slot, keeping each token's attempt."""

    received: list[tuple[str, int]] = field(default_factory=list)

    def __call__(self, token: str, *, attempt: int) -> None:
        self.received.append((token, attempt))

    @property
    def text(self) -> str:
        return "".join(token for token, _ in self.received)

    def text_for(self, attempt: int) -> str:
        return "".join(token for token, which in self.received if which == attempt)

    @property
    def attempts(self) -> list[int]:
        return sorted({attempt for _, attempt in self.received})


@dataclass
class StreamModeSpy:
    """Wraps the compiled graph to record which stream modes it was asked for."""

    inner: Any
    modes: list[object] = field(default_factory=list)

    def stream(self, state: PipelineState, *, stream_mode: object) -> Any:
        self.modes.append(stream_mode)
        return self.inner.stream(state, stream_mode=stream_mode)


@dataclass
class ListModeRefusingGraph:
    """A graph that will not take a list of stream modes, as an old one would not."""

    inner: Any
    eager: bool = True

    def stream(self, state: PipelineState, *, stream_mode: object) -> Any:
        if isinstance(stream_mode, list):
            if self.eager:
                raise TypeError("stream_mode must be a single mode")
            return self._refuse_lazily()
        return self.inner.stream(state, stream_mode=stream_mode)

    def _refuse_lazily(self) -> Any:
        raise TypeError("stream_mode must be a single mode")
        yield  # pragma: no cover - unreachable, makes this a generator


@dataclass
class WiredStream:
    """Handles on the two streaming models the graph was given."""

    qa: StreamingChatRecorder
    healer: StreamingChatRecorder
    eval_runs: list[dict[str, object]] = field(default_factory=list)


def _outcomes(scores: tuple[float, float, float]) -> list[MetricOutcome]:
    names = (FAITHFULNESS, RELEVANCE, CONTEXT_PRECISION)
    return [
        MetricOutcome(name=name, status="ok", score=score, error=None)
        for name, score in zip(names, scores, strict=True)
    ]


def _wire(
    monkeypatch: pytest.MonkeyPatch,
    per_attempt: list[tuple[float, float, float]],
) -> WiredStream:
    """Replace the retriever, both chat models and the judge with streaming doubles."""
    qa = StreamingChatRecorder(tokens=QA_TOKENS)
    healer = StreamingChatRecorder(tokens=HEALER_TOKENS)
    wired = WiredStream(qa=qa, healer=healer)

    def record_evaluation(**kwargs: object) -> list[MetricOutcome]:
        scores = per_attempt[min(len(wired.eval_runs), len(per_attempt) - 1)]
        wired.eval_runs.append(kwargs)
        return _outcomes(scores)

    monkeypatch.setattr(qa_module, "shared_vector_store", FakeVectorStore([CONTEXT_CHUNK]))
    monkeypatch.setattr(qa_module, "ChatOpenAI", qa.model_class())
    monkeypatch.setattr(healer_module, "ChatOpenAI", healer.model_class())
    monkeypatch.setattr(eval_module, "evaluate_row", record_evaluation)
    return wired


# --- What the viewer watched is what was scored ---------------------------


def test_the_tokens_add_up_to_exactly_the_answer_that_was_scored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = _wire(monkeypatch, [PASSING])
    sink = RecordingSink()

    state = run_pipeline(QUESTION, REFERENCE, sink)

    assert sink.text == state["generated_answer"]
    assert sink.text == wired.qa.reply
    assert state["evaluation_passed"] is True


def test_the_answer_arrives_in_more_than_one_piece(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, [PASSING])
    sink = RecordingSink()

    run_pipeline(QUESTION, REFERENCE, sink)

    # The point of the feature: a single chunk carrying the whole answer is
    # indistinguishable from no streaming at all.
    assert len(sink.received) == len(QA_TOKENS)


def test_the_persisted_row_holds_the_whole_answer_not_a_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = _wire(monkeypatch, [PASSING])

    run_pipeline(QUESTION, REFERENCE, RecordingSink())

    assert list_runs()[0].generated_answer == wired.qa.reply


def test_streaming_costs_no_extra_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = _wire(monkeypatch, [PASSING])

    run_pipeline(QUESTION, REFERENCE, RecordingSink())

    assert wired.qa.call_count == 1
    assert len(wired.eval_runs) == 1
    assert wired.healer.call_count == 0


def test_a_streamed_run_still_reports_what_it_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Streaming routes ``invoke`` through ``_stream``, where a provider reports
    # usage on the final chunk rather than on the response body. A run whose
    # cost silently became unknown the moment streaming was switched on would
    # be a regression in the one thing this project reports most carefully.
    wired = _wire(monkeypatch, [PASSING])
    wired.qa.usage = usage_metadata(1200, 300, cache_read=200)

    state = run_pipeline(QUESTION, REFERENCE, RecordingSink())
    record = list_runs()[0]

    assert state["input_tokens"] == 1200
    assert state["output_tokens"] == 300
    assert state["cached_tokens"] == 200
    assert record.cost_usd is not None
    assert record.cost_usd > 0.0


def test_the_qa_client_is_still_built_inside_the_node_without_a_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = _wire(monkeypatch, [PASSING])

    run_pipeline(QUESTION, REFERENCE, RecordingSink())
    kwargs = wired.qa.constructor_kwargs[0]

    assert "temperature" not in kwargs
    assert kwargs["timeout"] > 0


# --- Only the QA node writes the answer ----------------------------------


def test_the_healers_own_rewrite_never_reaches_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = _wire(monkeypatch, [FAILING, PASSING])
    sink = RecordingSink()

    run_pipeline(QUESTION, REFERENCE, sink)

    # The healer really did run, so this asserts filtering rather than absence.
    assert wired.healer.call_count == 1
    assert HEALER_FINGERPRINT not in sink.text
    assert all(token in QA_TOKENS for token, _ in sink.received)


def test_a_healing_retry_is_tagged_as_its_own_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wired = _wire(monkeypatch, [FAILING, PASSING])
    sink = RecordingSink()

    state = run_pipeline(QUESTION, REFERENCE, sink)

    assert state["healing_attempts"] == 1
    assert sink.attempts == [0, 1]
    assert sink.text_for(0) == wired.qa.reply
    assert sink.text_for(1) == wired.qa.reply


# --- A run nobody is watching streams nothing ----------------------------


def test_without_a_sink_the_graph_is_asked_for_values_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, [PASSING])
    spy = StreamModeSpy(inner=graph_module.app)
    monkeypatch.setattr(graph_module, "app", spy)

    run_pipeline(QUESTION, REFERENCE)

    assert spy.modes == [VALUES_MODE]


def test_with_a_sink_the_graph_is_asked_for_both_modes_in_a_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, [PASSING])
    spy = StreamModeSpy(inner=graph_module.app)
    monkeypatch.setattr(graph_module, "app", spy)

    run_pipeline(QUESTION, REFERENCE, RecordingSink())

    # A list, never a tuple: LangGraph labels the mode on each emission only
    # for a list, so a tuple would silently yield unlabelled payloads.
    assert spy.modes == [[VALUES_MODE, MESSAGES_MODE]]


def test_the_answer_is_identical_whether_or_not_anyone_is_watching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    streamed = _wire(monkeypatch, [PASSING])
    with_sink = run_pipeline(QUESTION, REFERENCE, RecordingSink())

    _wire(monkeypatch, [PASSING])
    without_sink = run_pipeline(QUESTION, REFERENCE)

    assert with_sink["generated_answer"] == without_sink["generated_answer"]
    assert with_sink["generated_answer"] == streamed.qa.reply


# --- Degrading when the two-mode stream is refused -----------------------


@pytest.mark.parametrize("eager", [True, False])
def test_a_graph_that_refuses_the_pair_still_answers_once(
    monkeypatch: pytest.MonkeyPatch, eager: bool
) -> None:
    wired = _wire(monkeypatch, [PASSING])
    refusing = ListModeRefusingGraph(inner=graph_module.app, eager=eager)
    monkeypatch.setattr(graph_module, "app", refusing)
    sink = RecordingSink()

    state = run_pipeline(QUESTION, REFERENCE, sink)

    assert state["generated_answer"] == wired.qa.reply
    assert state["evaluation_passed"] is True
    # The refusal is discovered before any node runs, so the whole run is paid
    # for exactly once rather than twice.
    assert wired.qa.call_count == 1
    assert sink.received == []


def test_an_empty_stream_yields_no_attempts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire(monkeypatch, [PASSING])

    class EmptyGraph:
        def stream(self, state: PipelineState, *, stream_mode: object) -> Any:
            del state, stream_mode
            return iter(())

    monkeypatch.setattr(graph_module, "app", EmptyGraph())
    initial = starting_state(QUESTION)

    attempts, final = _stream_attempts(initial, RecordingSink())

    assert attempts == []
    assert final == initial


# --- Parsing one "messages" emission -------------------------------------


def _chunk_emission(node: str, text: str) -> tuple[object, dict[str, object]]:
    from langchain_core.messages import AIMessageChunk

    return AIMessageChunk(content=text), {"langgraph_node": node, "langgraph_step": 2}


def test_a_qa_chunk_yields_its_text() -> None:
    assert _qa_token(_chunk_emission("qa", "hello")) == "hello"


@pytest.mark.parametrize("node", ["healer", "eval", "ingestion"])
def test_every_other_nodes_chunk_is_dropped(node: str) -> None:
    assert _qa_token(_chunk_emission(node, "hello")) is None


def test_the_trailing_empty_chunk_is_nothing_to_draw() -> None:
    assert _qa_token(_chunk_emission("qa", "")) is None


@pytest.mark.parametrize(
    "payload",
    [
        None,
        "a bare string",
        ("only one element",),
        ("wrong", "types"),
    ],
)
def test_an_unparseable_messages_payload_is_dropped(payload: object) -> None:
    assert _qa_token(payload) is None


def test_a_whole_message_a_node_returned_is_not_a_token() -> None:
    from langchain_core.messages import AIMessage

    payload = (AIMessage(content="a complete answer"), {"langgraph_node": "qa"})

    assert _qa_token(payload) is None
