"""Token accounting must be exact, and silence must never cost $0.00.

Three ways to overstate or understate a bill are tested here, because every one
of them is a plausible reading of langchain's ``usage_metadata``:

1. ``cache_read`` is a *subset* of ``input_tokens``. Billing it on top of them
   charges the cached tokens twice.
2. ``reasoning`` tokens are already inside ``output_tokens``. Adding them bills
   the expensive output rate twice for the same tokens.
3. A provider that reports no usage has an *unknown* cost. Recording 0.0 makes
   an outage look like a free run.
"""

from __future__ import annotations

import pytest
from fakes import ChatRecorder, FakeVectorStore, chat_response, usage_metadata

from agents import healer_agent as healer_module
from agents import qa_agent as qa_module
from agents.cost_tracking import TokenUsage, read_usage, usage_delta
from agents.model_config import MODEL_CAPS, caps_for
from agents.qa_agent import QA_MODEL, qa_agent
from pipeline.state import PipelineState, default_state

CHEAP = "gpt-6-luna"
REASONER = "gpt-6-sol"

CONTEXT_CHUNK = "CONTEXT-SENTINEL: Qdrant stores 384-dimensional vectors."

COST_KEYS = {
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost_usd",
}


def _state(**overrides: object) -> PipelineState:
    state = default_state()
    state["question"] = "How many dimensions does the embedding have?"
    state["system_prompt"] = "Answer from the context only."
    state.update(overrides)
    return state


def _wire_qa(monkeypatch: pytest.MonkeyPatch, recorder: ChatRecorder) -> None:
    monkeypatch.setattr(qa_module, "shared_vector_store", FakeVectorStore([CONTEXT_CHUNK]))
    monkeypatch.setattr(qa_module, "ChatOpenAI", recorder.model_class())


def test_the_cheap_model_prices_a_known_call_exactly() -> None:
    # gpt-6-luna is $0.10/Mtok in and $0.50/Mtok out, so 1M in + 1M out is
    # exactly $0.60 with no cached tokens in play.
    usage = read_usage(chat_response("x", usage_metadata(1_000_000, 1_000_000)), CHEAP)

    assert usage is not None
    assert usage.cost_usd == pytest.approx(0.60)


def test_cached_input_is_discounted_not_added() -> None:
    # 1000 input of which 400 cached: 600 * 0.10/M + 400 * 0.01/M.
    usage = read_usage(
        chat_response("x", usage_metadata(1000, 0, cache_read=400)),
        CHEAP,
    )
    expected = (600 * 0.10 + 400 * 0.01) / 1_000_000

    assert usage is not None
    assert usage.cached_tokens == 400
    assert usage.cost_usd == pytest.approx(expected)


def test_reasoning_tokens_are_recorded_but_not_billed_twice() -> None:
    with_reasoning = read_usage(
        chat_response("x", usage_metadata(100, 900, reasoning=800)),
        REASONER,
    )
    without_reasoning = read_usage(chat_response("x", usage_metadata(100, 900)), REASONER)

    assert with_reasoning is not None
    assert without_reasoning is not None
    assert with_reasoning.reasoning_tokens == 800
    assert with_reasoning.cost_usd == without_reasoning.cost_usd


@pytest.mark.parametrize("model", sorted(MODEL_CAPS))
def test_every_priced_model_matches_its_own_capability_table(model: str) -> None:
    usage = read_usage(
        chat_response("x", usage_metadata(5000, 2000, cache_read=1000)),
        model,
    )
    expected = caps_for(model).cost_usd(input_tokens=5000, cached_tokens=1000, output_tokens=2000)

    assert usage is not None
    assert usage.cost_usd == pytest.approx(expected)


@pytest.mark.parametrize(
    "response",
    [
        chat_response("x"),
        chat_response("x", {}),
        chat_response("x", usage_metadata(0, 0)),
        object(),
    ],
)
def test_an_unreported_usage_is_unknown_not_free(response: object) -> None:
    assert read_usage(response, CHEAP) is None


def test_a_cached_count_larger_than_the_input_cannot_discount_phantom_tokens() -> None:
    usage = read_usage(
        chat_response("x", usage_metadata(100, 0, cache_read=10_000)),
        CHEAP,
    )
    expected = caps_for(CHEAP).cost_usd(input_tokens=100, cached_tokens=100, output_tokens=0)

    assert usage is not None
    assert usage.cached_tokens == 100
    assert usage.cost_usd == pytest.approx(expected)


def test_a_negative_token_count_reads_as_zero() -> None:
    usage = read_usage(chat_response("x", {"input_tokens": -5, "output_tokens": 10}), CHEAP)
    expected = caps_for(CHEAP).cost_usd(input_tokens=0, cached_tokens=0, output_tokens=10)

    assert usage is not None
    assert usage.input_tokens == 0
    assert usage.cost_usd == pytest.approx(expected)


def test_usage_accumulates_onto_the_running_state_totals() -> None:
    first = TokenUsage(
        input_tokens=100,
        cached_tokens=10,
        output_tokens=20,
        reasoning_tokens=5,
        cost_usd=0.001,
    )
    after_first = usage_delta(_state(), first)
    second_state = _state(**after_first)

    after_second = usage_delta(second_state, first)

    assert after_first["input_tokens"] == 100
    assert after_second["input_tokens"] == 200
    assert after_second["cached_tokens"] == 20
    assert after_second["reasoning_tokens"] == 10
    assert after_second["cost_usd"] == pytest.approx(0.002)


def test_an_unmeasured_call_records_nothing_rather_than_zeroing_the_total() -> None:
    measured = _state(**usage_delta(_state(), TokenUsage(100, 10, 20, 5, 0.001)))

    assert usage_delta(measured, None) == {}


def test_the_qa_node_reports_the_cost_of_a_metered_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = ChatRecorder(reply="384 dimensions.", usage=usage_metadata(1000, 500))
    _wire_qa(monkeypatch, recorder)
    expected = caps_for(QA_MODEL).cost_usd(input_tokens=1000, cached_tokens=0, output_tokens=500)

    delta = qa_agent(_state())

    assert delta["qa_status"] == "ok"
    assert delta["input_tokens"] == 1000
    assert delta["output_tokens"] == 500
    assert delta["cost_usd"] == pytest.approx(expected)


def test_the_qa_node_writes_no_cost_keys_when_the_provider_reports_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _wire_qa(monkeypatch, ChatRecorder(reply="384 dimensions."))

    delta = qa_agent(_state())

    assert delta["qa_status"] == "ok"
    assert COST_KEYS.isdisjoint(delta)


def test_a_failed_qa_call_records_no_cost_at_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = ChatRecorder(reply="unused", usage=usage_metadata(1000, 500))
    recorder.error = RuntimeError("answer provider down")
    _wire_qa(monkeypatch, recorder)

    delta = qa_agent(_state())

    assert delta["qa_status"] == "failed"
    assert COST_KEYS.isdisjoint(delta)


def test_the_qa_node_adds_its_call_to_an_earlier_attempts_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = ChatRecorder(reply="384 dimensions.", usage=usage_metadata(1000, 500))
    _wire_qa(monkeypatch, recorder)
    already_spent = usage_delta(_state(), TokenUsage(400, 0, 100, 0, 0.000_2))

    delta = qa_agent(_state(**already_spent))

    assert delta["input_tokens"] == 1400
    assert delta["output_tokens"] == 600


def test_an_unusable_healer_rewrite_still_records_what_it_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = ChatRecorder(reply="   ", usage=usage_metadata(2000, 800, reasoning=600))
    monkeypatch.setattr(healer_module, "ChatOpenAI", recorder.model_class())

    delta = healer_module.healer_agent(_state())

    assert "no usable prompt text" in str(delta["error"])
    assert delta["input_tokens"] == 2000
    assert delta["reasoning_tokens"] == 600
    assert isinstance(delta["cost_usd"], float)
    assert delta["cost_usd"] > 0.0
