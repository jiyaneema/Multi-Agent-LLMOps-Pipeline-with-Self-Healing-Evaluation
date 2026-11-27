"""The judge must not lose connections to the event loop RAGAS throws away.

A real 28-question run lost 21 metric calls to exactly
``OpenAIConnectionError: Connection error.`` -- never a status code, never a
rate-limit message. That wording is ``openai``'s *default* text for
``APIConnectionError``, which it raises for any non-HTTP error escaping its
transport, and the error was non-HTTP: ``single_turn_score`` wraps every metric
in its own ``asyncio.run``, which closes the loop it created, while the judge
client is process-wide -- so its async pool kept handing back keep-alive
connections parented to a loop that no longer existed. Retry could not rescue
them either, because ``LangchainLLMWrapper.set_run_config`` narrows
``exception_types`` to ``RateLimitError`` alone for a ``ChatOpenAI`` client.

Nothing here opens a socket. Every assertion reads configuration or drives the
wrapper against an offline chat model, because the defect was in the wiring and
the wiring is what has to stay asserted.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from typing import Any

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.prompt_values import StringPromptValue
from openai import APIConnectionError, APITimeoutError, RateLimitError
from ragas.llms.base import LangchainLLMWrapper

from agents import eval_agent as eval_module
from agents.eval_agent import RETRYABLE_JUDGE_ERRORS, RUN_CONFIG, BlockingJudgeLLM, build_components
from pipeline.graph import DEFAULT_EVAL_WORKERS, EVAL_WORKERS_VAR, _eval_workers

JUDGE_REPLY = "the judge answered"

EXPECTED_TIMEOUT_SECONDS = 60
EXPECTED_MAX_RETRIES = 2


@dataclass
class _PathRecorder:
    """Counts which of the client's two code paths actually ran."""

    sync_calls: int = 0


class _OfflineEmbeddings(Embeddings):
    """Stands in for the sentence-transformers model, which costs 30s to load."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        del text
        return [1.0, 0.0]


def _sync_only_model(recorder: _PathRecorder) -> BaseChatModel:
    """A chat model that answers on the sync path and fails on the async one.

    The async refusal is the whole point: it is the path whose connection pool
    is bound to whichever loop happened to create a connection.
    """

    class SyncOnlyChatModel(BaseChatModel):
        @property
        def _llm_type(self) -> str:
            return "sync-only"

        def _generate(self, messages: Any, *args: Any, **kwargs: Any) -> ChatResult:
            del messages, args, kwargs
            recorder.sync_calls += 1
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=JUDGE_REPLY))])

        async def _agenerate(self, messages: Any, *args: Any, **kwargs: Any) -> ChatResult:
            del messages, args, kwargs
            raise AssertionError("the judge used the async client, whose pool is loop-affine")

    return SyncOnlyChatModel()


def _offline_judge() -> tuple[BlockingJudgeLLM, _PathRecorder]:
    """The real wrapper the eval agent builds, over an offline chat model."""
    recorder = _PathRecorder()
    judge = BlockingJudgeLLM(_sync_only_model(recorder), run_config=replace(RUN_CONFIG))
    return judge, recorder


def _real_judge(monkeypatch: pytest.MonkeyPatch) -> LangchainLLMWrapper:
    """The judge ``build_components`` returns, built without loading a model."""
    monkeypatch.setenv("OPENAI_API_KEY", "offline-test-key-never-sent")
    monkeypatch.setattr(eval_module, "LocalSentenceTransformerEmbeddings", _OfflineEmbeddings)

    llm, _embeddings = build_components()

    assert isinstance(llm, BlockingJudgeLLM)
    return llm


def test_ragas_is_configured_to_fan_out_no_further_than_one_call() -> None:
    assert RUN_CONFIG.max_workers == 1


def test_the_connection_ceiling_is_exactly_the_configured_pool_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The ceiling must be one configured number, not the product of two.

    With RAGAS allowed to fan out underneath the batch pool, four workers times
    four RAGAS workers meant up to sixteen simultaneous connections while the
    only number anyone had configured said four.
    """
    for configured in ("1", "3", "8"):
        monkeypatch.setenv(EVAL_WORKERS_VAR, configured)

        ceiling = _eval_workers() * RUN_CONFIG.max_workers

        assert ceiling == int(configured)


def test_the_outer_pool_still_owns_real_parallelism(monkeypatch: pytest.MonkeyPatch) -> None:
    """Serialising the batch runner would have hidden the defect, not fixed it."""
    monkeypatch.delenv(EVAL_WORKERS_VAR, raising=False)

    assert _eval_workers() == DEFAULT_EVAL_WORKERS
    assert DEFAULT_EVAL_WORKERS > 1


def test_the_retry_budget_stays_bounded() -> None:
    assert RUN_CONFIG.timeout == EXPECTED_TIMEOUT_SECONDS
    assert RUN_CONFIG.max_retries == EXPECTED_MAX_RETRIES
    # Gentler backoff than the 8s ceiling the losing run used, still far under
    # the 60s RAGAS defaults to.
    assert EXPECTED_MAX_RETRIES < RUN_CONFIG.max_wait < 60


def test_the_judge_reaches_the_provider_through_the_synchronous_client() -> None:
    judge, recorder = _offline_judge()

    result = asyncio.run(judge.agenerate_text(StringPromptValue(text="score this row")))

    assert recorder.sync_calls == 1
    assert result.generations[0][0].text == JUDGE_REPLY


def test_a_throwaway_event_loop_per_metric_leaves_the_judge_usable() -> None:
    """Three metrics mean three ``asyncio.run`` calls against one shared judge.

    This is the exact sequence that dropped connections: the second and third
    calls used to draw a pooled connection belonging to the first call's closed
    loop.
    """
    judge, recorder = _offline_judge()
    prompt = StringPromptValue(text="score this row")

    for _ in range(3):
        asyncio.run(judge.agenerate_text(prompt))

    assert recorder.sync_calls == 3


def test_a_dropped_connection_is_inside_the_retry_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    judge = _real_judge(monkeypatch)

    assert judge.run_config.exception_types == RETRYABLE_JUDGE_ERRORS
    assert APIConnectionError in RETRYABLE_JUDGE_ERRORS
    assert RateLimitError in RETRYABLE_JUDGE_ERRORS
    # A timeout is a connection error subclass, so it is covered without being
    # listed -- and listing it separately would read as if it were not.
    assert issubclass(APITimeoutError, APIConnectionError)


def test_ragas_alone_would_retry_rate_limits_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """Why ``max_retries=2`` never applied to the failures that actually arrived.

    Asserted against the real upstream wrapper so the claim stays checked: if a
    future RAGAS widens this itself, this test is what says the override has
    become redundant.
    """
    judge = _real_judge(monkeypatch)

    unguarded = LangchainLLMWrapper(judge.langchain_llm, run_config=replace(RUN_CONFIG))

    assert unguarded.run_config.exception_types is RateLimitError
