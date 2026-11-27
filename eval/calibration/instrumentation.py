"""Instrumented copies of the production judge and relevance metric.

Everything here is a subclass or a wrapper. The production modules are imported
and never edited, which is what makes a calibration number comparable to a
pipeline number: the judge transport, the model capabilities, the run config and
the embedder are the same objects a scored run uses.

Two seams are opened:

* :class:`JudgeLedger` is an ordinary langchain callback, so it sees one
  ``on_llm_end`` per HTTP request and can price the run from the same
  ``cost_tracking`` table the pipeline bills with.
* :class:`CapturingResponseRelevancy` overrides the one RAGAS method that
  already receives the generated reverse-questions, so the exhibit comes from
  the real scoring path rather than from a re-implementation of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Final

from langchain_core.callbacks import BaseCallbackHandler

# Both imports reach past the package's public name on purpose. ``ragas.metrics``
# serves ``ResponseRelevancy`` through a module ``__getattr__``, and
# ``ragas.embeddings`` serves the wrapper as a ``DeprecationHelper`` *instance*
# rather than a class; through either front door the type checker sees ``Any``,
# which silently withdraws every guarantee this harness relies on.
from ragas.embeddings.base import LangchainEmbeddingsWrapper
from ragas.metrics._answer_relevance import ResponseRelevancy

from agents.cost_tracking import read_usage
from agents.eval_agent import RUN_CONFIG, BlockingJudgeLLM
from agents.eval_criteria import RELEVANCE
from agents.judge_embeddings import TelemetrySafeEmbeddings
from agents.model_config import chat_kwargs, chat_model_class, resolve_model
from rag.embedder import EMBEDDING_MODEL_NAME, LocalSentenceTransformerEmbeddings

if TYPE_CHECKING:
    from collections.abc import Sequence
    from uuid import UUID

    from langchain_core.outputs import LLMResult
    from ragas.embeddings.base import BaseRagasEmbeddings
    from ragas.llms.base import BaseRagasLLM
    from ragas.metrics._answer_relevance import ResponseRelevanceOutput

    from agents.cost_tracking import TokenUsage

# ``ResponseRelevancy.strictness`` -- the number of reverse-questions sampled per
# answer. ChatOpenAI is in RAGAS' ``MULTIPLE_COMPLETION_SUPPORTED`` list, so all
# three arrive from a single ``n=3`` request: one priced HTTP call per scored row.
REQUESTS_PER_ROW: Final = 1


@dataclass(frozen=True, slots=True)
class ReverseQuestion:
    """One sampled reverse-question and how close it landed to the real one."""

    text: str
    noncommittal: int
    cosine: float


@dataclass(frozen=True, slots=True)
class RelevancyCapture:
    """The full working-out behind one ``answer_relevancy`` score."""

    question: str
    response: str
    score: float
    reverse_questions: tuple[ReverseQuestion, ...]

    def as_json(self) -> dict[str, object]:
        """Render for an artifact file."""
        return {
            "question": self.question,
            "response": self.response,
            "score": self.score,
            "reverse_questions": [
                {
                    "text": sample.text,
                    "noncommittal": sample.noncommittal,
                    "cosine": sample.cosine,
                }
                for sample in self.reverse_questions
            ],
        }


class JudgeLedger(BaseCallbackHandler):
    """Counts priced judge requests and totals their cost.

    Not thread-safe, and deliberately so: this harness scores rows serially
    because an earlier parallel run on this repo stacked its own thread pool on
    RAGAS' workers, opened roughly sixteen simultaneous connections, and lost
    eleven of twenty-eight measurements to dropped connections. A lock here
    would imply concurrency that must not be reintroduced.
    """

    def __init__(self, model: str) -> None:
        self.model = model
        self.requests = 0
        self.unpriced_requests = 0
        self.usage: TokenUsage | None = None

    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Record one completed request, pricing it when usage was reported."""
        self.requests += 1
        usage = self._read(response)
        if usage is None:
            self.unpriced_requests += 1
            return
        self.usage = usage if self.usage is None else self.usage.merge(usage)

    def _read(self, response: LLMResult) -> TokenUsage | None:
        """Price the request from exactly one generation's usage metadata.

        langchain-openai copies the *request-level* usage onto every generation
        it returns, so an ``n=3`` response carries the same counts three times.
        Reading only the first generation is what keeps the bill from tripling.
        """
        groups = response.generations
        if not groups or not groups[0]:
            return None
        message = getattr(groups[0][0], "message", None)
        return None if message is None else read_usage(message, self.model)

    @property
    def cost_usd(self) -> float | None:
        """Total spend, or None while no request has reported usage."""
        return None if self.usage is None else self.usage.cost_usd


@dataclass
class CapturingResponseRelevancy(ResponseRelevancy):
    """``ResponseRelevancy`` that also keeps the reverse-questions it scored.

    The override is on ``_calculate_score`` because that is the single point
    where RAGAS already holds both the parsed judge output and the embeddings
    needed to explain the number, so the capture is a read of the real scoring
    path rather than a parallel re-implementation that could drift from it.
    """

    captures: list[RelevancyCapture] = field(default_factory=list)

    def _calculate_score(
        self, answers: Sequence[ResponseRelevanceOutput], row: dict[Any, Any]
    ) -> float:
        score = super()._calculate_score(answers, row)
        texts = [answer.question for answer in answers]
        if all(text == "" for text in texts):
            return score

        cosines = [float(value) for value in self.calculate_similarity(row["user_input"], texts)]
        self.captures.append(
            RelevancyCapture(
                question=str(row["user_input"]),
                response=str(row["response"]),
                score=float(score),
                reverse_questions=tuple(
                    ReverseQuestion(
                        text=answer.question,
                        noncommittal=int(answer.noncommittal),
                        cosine=cosine,
                    )
                    for answer, cosine in zip(answers, cosines, strict=True)
                ),
            )
        )
        return score


_EMBEDDER: LocalSentenceTransformerEmbeddings | None = None


def shared_embedder() -> LocalSentenceTransformerEmbeddings:
    """Return the process-wide sentence-transformers model, loading it once.

    The model costs hundreds of megabytes and seconds of start-up, and both the
    offline cosine experiment and the metric itself need the same one -- using
    two copies would also risk them diverging if the pin ever changes.
    """
    global _EMBEDDER
    if _EMBEDDER is None:
        _EMBEDDER = LocalSentenceTransformerEmbeddings()
    return _EMBEDDER


def build_judge(ledger: JudgeLedger) -> BaseRagasLLM:
    """Build the production judge with the ledger attached as a callback."""
    model, _ = resolve_model("judge")
    client = chat_model_class(model)(**chat_kwargs("judge"), callbacks=[ledger])
    return BlockingJudgeLLM(client, run_config=replace(RUN_CONFIG))


def build_embeddings() -> BaseRagasEmbeddings:
    """Wrap the local embedder exactly as the evaluation agent does."""
    return LangchainEmbeddingsWrapper(
        TelemetrySafeEmbeddings(shared_embedder(), model=EMBEDDING_MODEL_NAME),
        run_config=replace(RUN_CONFIG),
    )


def build_metric(ledger: JudgeLedger) -> CapturingResponseRelevancy:
    """Build the instrumented metric under the production metric's own name."""
    return CapturingResponseRelevancy(
        llm=build_judge(ledger),
        embeddings=build_embeddings(),
        name=RELEVANCE,
    )
