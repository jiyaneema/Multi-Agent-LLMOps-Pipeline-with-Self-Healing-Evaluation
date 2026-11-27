"""A rewritten system prompt is untrusted text, not a format template.

``prompt.format(context=...)`` turned ordinary prompt wording into a crash --
``{question}`` and ``{"a":1}`` raise KeyError, ``{}`` raises IndexError, a lone
``{`` raises ValueError -- and failed *silently* when the healer dropped the
placeholder: the model then answered from memory while the evaluator still
scored it against the retrieved chunks. So every test here checks two things:
the call survived, and the retrieved context really reached the model.
"""

from __future__ import annotations

import pytest
from fakes import ChatRecorder, FakeVectorStore

from agents import qa_agent as qa_module
from agents.qa_agent import (
    CONTEXT_PLACEHOLDER,
    QA_MODEL,
    QA_REASONING_EFFORT,
    build_prompt,
    qa_agent,
)
from pipeline.state import PipelineState, default_state
from rag.retriever import DEFAULT_SYSTEM_PROMPT

CONTEXT_CHUNK = "CONTEXT-SENTINEL: Qdrant stores 384-dimensional vectors."

HOSTILE_PROMPTS = [
    "Answer about {question} only.",
    "Answer using {} of the context.",
    'Answer in this shape: {"a":1}',
    "Answer using the context {",
    "Answer using {{context}} verbatim.",
    "Answer from the context. No placeholder here at all.",
    DEFAULT_SYSTEM_PROMPT,
]


def _state(system_prompt: str) -> PipelineState:
    state = default_state()
    state["question"] = "How many dimensions does the embedding have?"
    state["system_prompt"] = system_prompt
    return state


def _wire_qa(monkeypatch: pytest.MonkeyPatch, store: FakeVectorStore) -> ChatRecorder:
    """Replace the retriever and the answer model for one test."""
    recorder = ChatRecorder(reply="384 dimensions, per the context.")
    monkeypatch.setattr(qa_module, "shared_vector_store", store)
    monkeypatch.setattr(qa_module, "ChatOpenAI", recorder.model_class())
    return recorder


@pytest.mark.parametrize("system_prompt", HOSTILE_PROMPTS)
def test_braces_in_the_system_prompt_cannot_break_generation(
    monkeypatch: pytest.MonkeyPatch, system_prompt: str
) -> None:
    recorder = _wire_qa(monkeypatch, FakeVectorStore([CONTEXT_CHUNK]))

    delta = qa_agent(_state(system_prompt))

    assert delta["qa_status"] == "ok"
    assert recorder.call_count == 1


@pytest.mark.parametrize("system_prompt", HOSTILE_PROMPTS)
def test_retrieved_context_reaches_the_model_for_every_prompt_shape(
    monkeypatch: pytest.MonkeyPatch, system_prompt: str
) -> None:
    recorder = _wire_qa(monkeypatch, FakeVectorStore([CONTEXT_CHUNK]))

    qa_agent(_state(system_prompt))
    delivered = recorder.prompts[0]

    assert CONTEXT_CHUNK in delivered
    assert CONTEXT_PLACEHOLDER not in delivered


def test_build_prompt_keeps_braces_literal_and_appends_the_context() -> None:
    prompt = build_prompt('Keep {question} and {} and {"a":1} and {', "CONTEXT:\nhere")

    assert 'Keep {question} and {} and {"a":1} and {' in prompt
    assert prompt.endswith("CONTEXT:\nhere")


def test_the_answer_model_is_the_cheap_one_and_gets_no_temperature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _wire_qa(monkeypatch, FakeVectorStore([CONTEXT_CHUNK]))

    qa_agent(_state(DEFAULT_SYSTEM_PROMPT))
    kwargs = recorder.constructor_kwargs[0]

    assert kwargs["model"] == QA_MODEL
    assert kwargs["reasoning_effort"] == QA_REASONING_EFFORT
    assert "temperature" not in kwargs
    assert kwargs["timeout"] > 0


def test_a_generation_failure_is_not_an_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _wire_qa(monkeypatch, FakeVectorStore([CONTEXT_CHUNK]))
    recorder.error = RuntimeError("answer provider down")

    delta = qa_agent(_state(DEFAULT_SYSTEM_PROMPT))

    assert delta["qa_status"] == "failed"
    assert delta["generated_answer"] == ""
    assert "answer provider down" in str(delta["error"])
    # The retrieval really happened, and the router needs it to tell a bad
    # answer apart from broken plumbing.
    assert delta["retrieved_chunks"] == [CONTEXT_CHUNK]


def test_an_empty_index_is_a_failure_not_an_unsourced_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = _wire_qa(monkeypatch, FakeVectorStore([]))

    delta = qa_agent(_state(DEFAULT_SYSTEM_PROMPT))

    assert delta["qa_status"] == "failed"
    assert delta["generated_answer"] == ""
    assert delta["retrieved_chunks"] == []
    assert recorder.call_count == 0


def test_a_retrieval_error_is_reported_without_calling_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = FakeVectorStore([CONTEXT_CHUNK], error=RuntimeError("qdrant unreachable"))
    recorder = _wire_qa(monkeypatch, store)

    delta = qa_agent(_state(DEFAULT_SYSTEM_PROMPT))

    assert delta["qa_status"] == "failed"
    assert "qdrant unreachable" in str(delta["error"])
    assert recorder.call_count == 0
