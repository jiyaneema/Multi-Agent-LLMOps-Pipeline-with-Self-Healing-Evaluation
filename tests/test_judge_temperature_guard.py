"""No harness may put an illegal ``temperature`` on the judge client.

Every RAGAS judge call in this pipeline returned HTTP 400 --
``type: invalid_request_error``, ``code: unsupported_value``, ``param:
temperature``, "Unsupported value: 'temperature' does not support 0.01 with this
model. Only the default (1) value is supported." -- even though the judge was
constructed with no temperature at all. ``LangchainLLMWrapper`` assigns one onto
whatever client it was handed before every call, so the guarantee has to survive
post-construction assignment; checking the constructor kwargs alone passed while
all seven stored runs reported ``eval_status="failed"`` and three null scores.
"""

from __future__ import annotations

import pytest
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from ragas.llms.base import LangchainLLMWrapper  # ``ragas.llms`` exports a deprecation proxy

from agents import eval_agent as eval_module
from agents import model_config
from agents.eval_agent import JUDGE_MODEL, JUDGE_REASONING_EFFORT, build_components
from agents.model_config import (
    MODEL_CAPS,
    ModelCaps,
    TemperaturePinnedChatOpenAI,
    chat_kwargs,
    chat_model_class,
)

# The literal ``ragas.llms.base.LangchainLLMWrapper`` writes onto the client.
RAGAS_INJECTED_TEMPERATURE = 0.01

TEMPERATURE_FREE_MODELS = sorted(
    model for model, caps in MODEL_CAPS.items() if not caps.supports_temperature
)


class _OfflineEmbeddings(Embeddings):
    """Stands in for the sentence-transformers model, which costs 30s to load."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        del text
        return [1.0, 0.0]


def _judge(monkeypatch: pytest.MonkeyPatch) -> ChatOpenAI:
    """The real judge the eval agent would use, built without touching a model."""
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key-never-sent")
    monkeypatch.setattr(eval_module, "LocalSentenceTransformerEmbeddings", _OfflineEmbeddings)

    llm, _embeddings = build_components()

    assert isinstance(llm, LangchainLLMWrapper)
    return llm.langchain_llm


def test_the_judge_is_built_from_the_capability_table_not_bare_chatopenai(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert isinstance(_judge(monkeypatch), TemperaturePinnedChatOpenAI)


def test_the_judge_is_constructed_with_no_temperature_at_all() -> None:
    assert "temperature" not in chat_kwargs("judge")


def test_a_harness_assignment_never_reaches_the_judge_request_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    judge = _judge(monkeypatch)

    judge.temperature = RAGAS_INJECTED_TEMPERATURE

    assert judge.temperature is None
    assert "temperature" not in judge._default_params
    payload = judge._get_request_payload("Reply with OK.")
    assert "temperature" not in payload
    # The parameter the judge *does* need must survive the guard untouched.
    assert payload["reasoning_effort"] == JUDGE_REASONING_EFFORT
    assert payload["model"] == JUDGE_MODEL


def test_the_guard_blocks_only_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    # RAGAS assigns ``n`` on the same client; blocking that too would break it.
    judge = _judge(monkeypatch)

    judge.n = 1

    assert judge.n == 1


@pytest.mark.parametrize("model", TEMPERATURE_FREE_MODELS)
def test_every_model_that_rejects_temperature_gets_the_pinned_client(model: str) -> None:
    assert chat_model_class(model) is TemperaturePinnedChatOpenAI


def test_a_model_that_accepts_temperature_keeps_the_plain_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Proves the factory reads the table rather than pinning unconditionally.
    permissive = "fake-model-that-takes-temperature"
    monkeypatch.setattr(
        model_config,
        "MODEL_CAPS",
        {permissive: ModelCaps(True, frozenset({"none"}), 1.0, 0.1, 2.0)},
    )

    assert chat_model_class(permissive) is ChatOpenAI
