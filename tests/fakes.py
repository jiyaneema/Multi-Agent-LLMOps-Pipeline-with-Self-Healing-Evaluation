"""Offline doubles for the three seams the pipeline exposes to the network.

Nothing here reaches a provider or loads a model. The judges are real
``BaseRagasLLM`` implementations, so RAGAS' own prompt, parse and retry
machinery runs for real against them -- only the token source is fake.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel, generate_from_stream
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult, Generation, LLMResult
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms.base import BaseRagasLLM
from ragas.run_config import RunConfig

# Retry once, not ten times: these judges are expected to fail in several tests
# and tenacity's default backoff would put minutes of sleep into the suite.
FAST_RUN_CONFIG = RunConfig(timeout=5, max_retries=1, max_wait=1, max_workers=2)

_SCHEMA_PREFIX = "JSON Schema:\n"
_SCHEMA_SUFFIX = "Do not use single quotes"

# RAGAS asks for one pydantic model per prompt and names it in the JSON schema
# it embeds, so a fake judge can answer structurally instead of guessing.
STATEMENTS = "StatementGeneratorOutput"
NLI_VERDICTS = "NLIStatementOutput"
RELEVANCE = "ResponseRelevanceOutput"
CONTEXT_VERDICT = "Verification"

ONE_STATEMENT = json.dumps({"statements": ["The document says so."]})
NO_STATEMENTS = json.dumps({"statements": []})
ALL_FAITHFUL = json.dumps(
    {"statements": [{"statement": "The document says so.", "reason": "", "verdict": 1}]}
)
COMMITTAL_QUESTION = json.dumps({"question": "Does the document say so?", "noncommittal": 0})
USEFUL_CONTEXT = json.dumps({"reason": "", "verdict": 1})

# Every metric answers successfully, so the node reports three real numbers.
HEALTHY_SCRIPT = {
    STATEMENTS: ONE_STATEMENT,
    NLI_VERDICTS: ALL_FAITHFUL,
    RELEVANCE: COMMITTAL_QUESTION,
    CONTEXT_VERDICT: USEFUL_CONTEXT,
}


def requested_output_model(prompt_text: str) -> str:
    """Return the title of the pydantic model RAGAS asked the judge to fill."""
    start = prompt_text.index(_SCHEMA_PREFIX) + len(_SCHEMA_PREFIX)
    end = prompt_text.index(_SCHEMA_SUFFIX, start)
    return json.loads(prompt_text[start:end])["title"]


@dataclass
class FakeVectorStore:
    """Retrieval seam for ``agents.qa_agent.shared_vector_store``."""

    chunks: list[str] = field(default_factory=list)
    error: Exception | None = None

    def similarity_search(self, query: str, k: int = 5) -> list[Document]:
        del query
        if self.error is not None:
            raise self.error
        return [Document(page_content=chunk) for chunk in self.chunks[:k]]

    def iter_chunks(self) -> list[Document]:
        """Corpus snapshot the hybrid retriever scores lexically.

        Raises on the same failure as ``similarity_search``: both reads hit
        the one store, so a test that kills that store must kill both.
        """
        if self.error is not None:
            raise self.error
        return [Document(page_content=chunk) for chunk in self.chunks]


def usage_metadata(
    input_tokens: int,
    output_tokens: int,
    *,
    cache_read: int | None = None,
    reasoning: int | None = None,
) -> dict[str, Any]:
    """Build a langchain-shaped ``usage_metadata`` mapping.

    The two nested detail dicts are omitted unless asked for, because a real
    provider omits them too -- and code that reads them with ``[...]`` instead
    of ``.get`` only fails on exactly that shape.
    """
    metadata: dict[str, Any] = {"input_tokens": input_tokens, "output_tokens": output_tokens}
    if cache_read is not None:
        metadata["input_token_details"] = {"cache_read": cache_read}
    if reasoning is not None:
        metadata["output_token_details"] = {"reasoning": reasoning}
    return metadata


def _chunk_usage(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    """Complete a usage mapping for ``AIMessageChunk``, which requires a total.

    ``usage_metadata`` above deliberately omits whatever a provider omits, but
    a *chunk* is a validated pydantic model rather than a duck type, so the one
    field it insists on is filled in here instead of loosening that helper.
    """
    if raw is None:
        return None
    return {"total_tokens": raw["input_tokens"] + raw["output_tokens"], **raw}


@dataclass
class _FakeResponse:
    """The parts of a chat completion the agents read.

    ``usage_metadata`` defaults to None, which is the shape of a provider that
    reported no usage. That is the default on purpose: it keeps every test that
    does not care about cost on the path where the agents record no cost keys at
    all, so the node-delta contract those tests assert stays exact.
    """

    content: str
    usage_metadata: dict[str, Any] | None = None


def chat_response(content: str, usage: dict[str, Any] | None = None) -> _FakeResponse:
    """Build one fake chat completion for a test that calls the readers directly."""
    return _FakeResponse(content, usage)


def _payload_text(payload: object) -> str:
    """Flatten what was handed to ``invoke`` into the text the model received."""
    if isinstance(payload, str):
        return payload
    return "\n".join(str(getattr(message, "content", message)) for message in payload)


@dataclass
class ChatRecorder:
    """Records how a replaced ``ChatOpenAI`` was built and what it was sent."""

    reply: str = "A grounded answer."
    error: Exception | None = None
    usage: dict[str, Any] | None = None
    constructor_kwargs: list[dict[str, Any]] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)

    @property
    def call_count(self) -> int:
        """How many times the model was actually invoked, failures included."""
        return len(self.prompts)

    def model_class(self) -> type:
        """Return a drop-in replacement for the ``ChatOpenAI`` class object."""
        recorder = self

        class FakeChatOpenAI:
            def __init__(self, **kwargs: Any) -> None:
                recorder.constructor_kwargs.append(kwargs)

            def invoke(self, payload: object) -> _FakeResponse:
                recorder.prompts.append(_payload_text(payload))
                if recorder.error is not None:
                    raise recorder.error
                return _FakeResponse(recorder.reply, recorder.usage)

        return FakeChatOpenAI


@dataclass
class StreamingChatRecorder:
    """A replaced ``ChatOpenAI`` whose tokens reach LangGraph's "messages" mode.

    ``ChatRecorder``'s double is a bare duck type, so langchain_core never sees
    it and there is nothing for the callback system to emit. This one is a real
    ``BaseChatModel`` that implements ``_stream``, which is the one condition
    ``BaseChatModel._should_stream`` checks before routing a plain ``invoke``
    through the streaming path -- the same mechanism production relies on, so a
    test can prove the token sink without a provider.

    ``tokens`` are emitted one chunk at a time and their concatenation is the
    reply, which is what lets a test assert that what a viewer watched being
    typed is exactly what was scored and stored.
    """

    tokens: tuple[str, ...] = ("A ", "grounded ", "answer.")
    usage: dict[str, Any] | None = None
    constructor_kwargs: list[dict[str, Any]] = field(default_factory=list)
    prompts: list[str] = field(default_factory=list)

    @property
    def reply(self) -> str:
        """The whole answer the chunks add up to."""
        return "".join(self.tokens)

    @property
    def call_count(self) -> int:
        """How many times the model was actually invoked."""
        return len(self.prompts)

    def model_class(self) -> type:
        """Return a drop-in replacement for the ``ChatOpenAI`` class object."""
        recorder = self

        class FakeStreamingChatOpenAI(BaseChatModel):
            # Constructor kwargs are recorded rather than declared as pydantic
            # fields: the agents build their client with ``model``,
            # ``reasoning_effort``, ``timeout`` and ``max_retries``, none of
            # which this double needs to honour.
            def __init__(self, **kwargs: Any) -> None:
                super().__init__()
                recorder.constructor_kwargs.append(kwargs)

            @property
            def _llm_type(self) -> str:
                return "fake-streaming"

            def _stream(
                self,
                messages: list[BaseMessage],
                stop: list[str] | None = None,
                run_manager: CallbackManagerForLLMRun | None = None,
                **kwargs: Any,
            ) -> Iterator[ChatGenerationChunk]:
                del stop, run_manager, kwargs
                recorder.prompts.append(_payload_text(messages))
                for index, token in enumerate(recorder.tokens):
                    # Usage rides the last chunk only, the way a provider with
                    # ``stream_options.include_usage`` reports it.
                    last = index == len(recorder.tokens) - 1
                    yield ChatGenerationChunk(
                        message=AIMessageChunk(
                            content=token,
                            usage_metadata=_chunk_usage(recorder.usage) if last else None,  # type: ignore[arg-type]
                        )
                    )

            def _generate(
                self,
                messages: list[BaseMessage],
                stop: list[str] | None = None,
                run_manager: CallbackManagerForLLMRun | None = None,
                **kwargs: Any,
            ) -> ChatResult:
                return generate_from_stream(self._stream(messages, stop, run_manager, **kwargs))

        return FakeStreamingChatOpenAI


class _RecordingJudge(BaseRagasLLM):
    """Shared plumbing: a real RAGAS LLM that keeps every prompt it was sent."""

    def __init__(self) -> None:
        super().__init__(run_config=FAST_RUN_CONFIG)
        self.prompts: list[str] = []

    def _answer(self, prompt: Any) -> LLMResult:
        raise NotImplementedError

    def generate_text(
        self,
        prompt: Any,
        n: int = 1,
        temperature: float = 0.01,
        stop: list[str] | None = None,
        callbacks: Any = None,
    ) -> LLMResult:
        del n, temperature, stop, callbacks
        return self._answer(prompt)

    async def agenerate_text(
        self,
        prompt: Any,
        n: int = 1,
        temperature: float | None = 0.01,
        stop: list[str] | None = None,
        callbacks: Any = None,
    ) -> LLMResult:
        del n, temperature, stop, callbacks
        return self._answer(prompt)

    def is_finished(self, response: LLMResult) -> bool:
        del response
        return True


class RaisingJudge(_RecordingJudge):
    """Judge whose every call fails, like a dead provider or a revoked key."""

    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def _answer(self, prompt: Any) -> LLMResult:
        self.prompts.append(prompt.text)
        raise self.error


class ScriptedJudge(_RecordingJudge):
    """Judge that answers each prompt from a model-title -> JSON script."""

    def __init__(self, script: dict[str, str]) -> None:
        super().__init__()
        self.script = script

    def _answer(self, prompt: Any) -> LLMResult:
        self.prompts.append(prompt.text)
        wanted = requested_output_model(prompt.text)
        reply = self.script.get(wanted)
        if reply is None:
            raise LookupError(f"judge has no scripted reply for {wanted}")
        return LLMResult(generations=[[Generation(text=reply)]])


class _ConstantEmbeddings(Embeddings):
    """Offline embedder: one fixed vector, so cosine similarity is always 1.0."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        del text
        return [1.0, 0.0]


def fake_embeddings() -> LangchainEmbeddingsWrapper:
    """Return RAGAS-compatible embeddings that never load a model."""
    return LangchainEmbeddingsWrapper(_ConstantEmbeddings(), run_config=FAST_RUN_CONFIG)
