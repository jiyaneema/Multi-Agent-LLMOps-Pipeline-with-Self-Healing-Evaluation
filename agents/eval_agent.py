"""Evaluation agent that scores a QA row with RAGAS and never guesses a score.

Every metric carries its own :class:`MetricOutcome` with an explicit status, so
a failure cannot arrive downstream disguised as a measurement. What counts as
*passing* lives in :mod:`agents.eval_criteria`, because it depends on what the
question asks rather than on the numbers alone.
"""

from __future__ import annotations

import math
import threading
import warnings
from dataclasses import replace
from typing import TYPE_CHECKING, Final, assert_never

# Installed BEFORE the ragas imports so the import-time notices are caught too.
# RAGAS raises its deprecation warnings with ``stacklevel=2``, which attributes
# them to *this* module rather than to ``ragas.*`` -- a ``module=r"ragas.*"``
# filter silently never matches. Filtering on the message text does.
warnings.filterwarnings(
    "ignore",
    message=r".*deprecated and will be removed.*",
    category=DeprecationWarning,
)

from openai import APIConnectionError, RateLimitError  # noqa: E402
from ragas import SingleTurnSample  # noqa: E402
from ragas.embeddings import LangchainEmbeddingsWrapper  # noqa: E402
from ragas.embeddings.base import BaseRagasEmbeddings  # noqa: E402
from ragas.llms.base import BaseRagasLLM, LangchainLLMWrapper  # noqa: E402
from ragas.metrics import (  # noqa: E402
    Faithfulness,
    LLMContextPrecisionWithoutReference,
    LLMContextPrecisionWithReference,
    ResponseRelevancy,
)
from ragas.metrics.base import SingleTurnMetric  # noqa: E402
from ragas.run_config import RunConfig  # noqa: E402

from agents.eval_criteria import (  # noqa: E402
    CONTEXT_PRECISION,
    FAITHFULNESS,
    METRIC_THRESHOLDS,
    RELEVANCE,
    MetricOutcome,
    ScoredAnswer,
    Status,
    not_applicable_metrics,
    verdict,
)
from agents.judge_embeddings import TelemetrySafeEmbeddings  # noqa: E402
from agents.model_config import chat_kwargs, chat_model_class, resolve_model  # noqa: E402
from pipeline.state import PipelineState, parse_category  # noqa: E402
from rag.embedder import EMBEDDING_MODEL_NAME, LocalSentenceTransformerEmbeddings  # noqa: E402

if TYPE_CHECKING:
    from langchain_core.callbacks import Callbacks
    from langchain_core.outputs import LLMResult
    from langchain_core.prompt_values import PromptValue

# Re-exported rather than redefined: the thresholds, metric names and outcome
# type belong with the criteria that read them, while the healer, the API, the
# dashboard and the tests all learned to import them from this module.
__all__ = [
    "CONTEXT_PRECISION",
    "FAITHFULNESS",
    "JUDGE_MODEL",
    "JUDGE_REASONING_EFFORT",
    "LEGACY_MISSING_REFERENCE",
    "METRIC_THRESHOLDS",
    "RELEVANCE",
    "RUN_CONFIG",
    "MetricOutcome",
    "Status",
    "build_components",
    "eval_agent",
    "evaluate_row",
]

# Resolved at import so the name stays importable, but the validation lives in
# ``model_config``: langchain-openai only strips ``temperature`` for names
# starting with "gpt-5" and never checks ``reasoning_effort``, so an illegal
# pairing would otherwise surface as an opaque API 400 at request time.
JUDGE_MODEL, JUDGE_REASONING_EFFORT = resolve_model("judge")

# RAGAS narrows retrying to ``RateLimitError`` alone for a ``ChatOpenAI`` client
# (``LangchainLLMWrapper.set_run_config``), so the one failure that actually
# arrived in production -- a dropped connection -- was never retried despite
# ``max_retries`` being set. ``APITimeoutError`` subclasses the connection error
# and is covered by it.
RETRYABLE_JUDGE_ERRORS: Final = (RateLimitError, APIConnectionError)

# RunConfig defaults are timeout=180, max_retries=10, max_wait=60, max_workers=16.
# ``max_workers`` is deliberately 1: the batch runner's thread pool owns
# question-level parallelism, so anything RAGAS fans out underneath it makes the
# real connection ceiling the *product* of two numbers rather than the one that
# is configured. Never handed out directly -- ``set_run_config`` keeps the object
# it is given and then mutates it, so each wrapper gets its own copy.
RUN_CONFIG = RunConfig(timeout=60, max_retries=2, max_wait=20, max_workers=1)

# ``default_state()`` and ``api/main.py`` still send this literal when there is
# no reference answer. RAGAS would drop it into the context-precision judge
# prompt and return a confident, meaningless number, so it is read as absent.
LEGACY_MISSING_REFERENCE = "Not provided"


class BlockingJudgeLLM(LangchainLLMWrapper):
    """A RAGAS judge that reaches the provider through langchain's *sync* client.

    ``SingleTurnMetric.single_turn_score`` wraps each metric in its own
    ``asyncio.run`` (``ragas/async_utils.py``), which builds a fresh event loop
    and closes it when that metric finishes. The judge client is process-wide,
    so the ``openai.AsyncOpenAI`` connection pool inside it outlives those
    loops: a pooled keep-alive connection parented to a closed loop raises a
    non-HTTP error the moment it is reused, and ``openai`` wraps any such error
    as ``APIConnectionError``, whose default message is the literal
    "Connection error." That is exactly what a real 28-question run reported,
    and it is why the failures never carried a status code or a rate-limit
    message. Three metrics across four batch threads means twelve loop
    create/destroy cycles racing one pool, which is why the losses scaled with
    concurrency.

    Delegating to the inherited ``generate_text`` takes the event loop out of
    the path entirely. ``httpx.Client`` is thread-safe where an async pool is
    loop-affine, so the shared judge stays shared, each worker thread holds at
    most one open connection, and the ceiling becomes exactly the pool size the
    batch runner was configured with. Blocking the throwaway loop costs nothing:
    RAGAS awaits these calls one at a time within a metric anyway -- context
    precision loops over chunks sequentially and relevancy issues a single
    ``n``-completion request.

    Lowering RAGAS' ``max_workers`` was considered and is not the fix: that
    value is read only by ``ragas.executor.Executor`` and the testset
    transforms, neither of which is on the ``single_turn_score`` path.

    The base class is imported from ``ragas.llms.base`` rather than the shorter
    ``ragas.llms``, whose exported name is a runtime ``DeprecationHelper``
    instance -- callable as a constructor, but not a class, so subclassing it
    fails and naming it as a type is rejected.
    """

    def set_run_config(self, run_config: RunConfig) -> None:
        """Restore retry coverage that RAGAS narrows to rate limits alone."""
        super().set_run_config(run_config)
        self.run_config.exception_types = RETRYABLE_JUDGE_ERRORS

    async def agenerate_text(
        self,
        prompt: PromptValue,
        n: int = 1,
        temperature: float | None = 0.01,
        stop: list[str] | None = None,
        callbacks: Callbacks = None,
    ) -> LLMResult:
        """Serve the async contract RAGAS calls from the synchronous client."""
        return self.generate_text(prompt, n, temperature, stop, callbacks)


def _classify(name: str, raw: float) -> MetricOutcome:
    """Turn a raw RAGAS score into an outcome, treating NaN as not-computable.

    RAGAS returns NaN *without raising* when a metric genuinely cannot be
    computed. Because ``bool(float("nan"))`` is True, the old
    ``float(raw or 0.0)`` idiom let that NaN through untouched.
    """
    if math.isnan(raw):
        return MetricOutcome(
            name=name,
            status="indeterminate",
            score=None,
            error="RAGAS returned NaN — not computable for this row",
        )
    return MetricOutcome(name=name, status="ok", score=float(raw), error=None)


def _reference_or_none(reference: str | None) -> str | None:
    """Return a real reference answer, or None when there genuinely is not one."""
    if reference is None:
        return None
    stripped = reference.strip()
    if stripped in ("", LEGACY_MISSING_REFERENCE):
        return None
    return stripped


def build_components(
    model: str = JUDGE_MODEL,
) -> tuple[BaseRagasLLM, BaseRagasEmbeddings]:
    """Build the judge LLM and the local embedding model the metrics will use.

    Embeddings are our own local model, so scoring is free, offline, and
    consistent with the retriever -- and since that model loads in its
    constructor, call this once and reuse the result.

    The client class comes from ``chat_model_class`` rather than being
    ``ChatOpenAI`` directly because RAGAS writes ``temperature`` onto whatever
    client it is given before each call, and gpt-6 rejects any explicit value
    with a 400 — so a judge built from temperature-free kwargs still sent one.
    """
    judge = chat_model_class(model)(**{**chat_kwargs("judge"), "model": model})
    llm = BlockingJudgeLLM(judge, run_config=replace(RUN_CONFIG))
    embeddings = LangchainEmbeddingsWrapper(
        TelemetrySafeEmbeddings(LocalSentenceTransformerEmbeddings(), model=EMBEDDING_MODEL_NAME),
        run_config=replace(RUN_CONFIG),
    )
    return llm, embeddings


_COMPONENTS: tuple[BaseRagasLLM, BaseRagasEmbeddings] | None = None

# The batch runner evaluates the golden set across a thread pool, so several
# first-time callers can reach the None check together. Unlocked, each would
# load its own copy of the sentence-transformers model -- the one component
# here that costs hundreds of megabytes and seconds of start-up.
_COMPONENTS_LOCK = threading.Lock()


def _shared_components() -> tuple[BaseRagasLLM, BaseRagasEmbeddings]:
    """Return the process-wide judge LLM and embeddings, building them once."""
    global _COMPONENTS
    with _COMPONENTS_LOCK:
        if _COMPONENTS is None:
            _COMPONENTS = build_components()
        return _COMPONENTS


def _build_metrics(
    llm: BaseRagasLLM,
    embeddings: BaseRagasEmbeddings,
    *,
    has_reference: bool,
) -> tuple[SingleTurnMetric, ...]:
    """Construct the three metrics with LLM and embeddings supplied explicitly.

    Letting RAGAS default either one sends it to ``llm_factory()`` /
    ``embedding_factory()``, which silently reach for paid OpenAI
    ``gpt-4o-mini`` and ``text-embedding-ada-002``. Only context precision
    consumes the reference -- hence a placeholder corrupted just that metric.
    """
    context_precision: SingleTurnMetric = (
        LLMContextPrecisionWithReference(llm=llm, name=CONTEXT_PRECISION)
        if has_reference
        else LLMContextPrecisionWithoutReference(llm=llm, name=CONTEXT_PRECISION)
    )
    return (
        Faithfulness(llm=llm, name=FAITHFULNESS),
        ResponseRelevancy(llm=llm, embeddings=embeddings, name=RELEVANCE),
        context_precision,
    )


def evaluate_row(
    question: str,
    answer: str,
    chunks: list[str],
    reference: str | None = None,
    *,
    llm: BaseRagasLLM | None = None,
    embeddings: BaseRagasEmbeddings | None = None,
) -> list[MetricOutcome]:
    """Score one QA row, returning one outcome per metric.

    Metrics are scored individually through ``single_turn_score`` rather than
    through the batch ``evaluate()`` helper: ``evaluate()`` catches the real
    exception and substitutes NaN, destroying the only diagnostic we have.

    A metric ``not_applicable_metrics`` rules out for this row is not even
    requested, so no judge call is paid for and no number arrives to be read as
    a 0.00 failure. On a row whose reference answer is the mandated refusal
    sentence that covers all three metrics, for the three separate reasons that
    function records.

    Raises:
        ValueError: if no non-empty retrieved chunk remains. An empty retrieval
            is an infrastructure failure, not a 0.0 quality score.
    """
    retrieved = [text for text in (chunk.strip() for chunk in chunks) if text]
    if not retrieved:
        raise ValueError(
            "Cannot evaluate: retrieval returned no non-empty chunks. "
            "An empty context is a retrieval failure, not a low score."
        )

    sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=retrieved,
        reference=_reference_or_none(reference),
    )
    judge_llm = llm if llm is not None else _shared_components()[0]
    judge_embeddings = embeddings if embeddings is not None else _shared_components()[1]
    inapplicable = not_applicable_metrics(sample.reference)

    outcomes: list[MetricOutcome] = []
    for metric in _build_metrics(
        judge_llm, judge_embeddings, has_reference=sample.reference is not None
    ):
        if metric.name in inapplicable:
            outcomes.append(
                MetricOutcome(name=metric.name, status="not_applicable", score=None, error=None)
            )
            continue
        # Broad by intent: this is the boundary around a third-party network
        # judge, and its whole job is to turn any failure into a *reported*
        # failure carrying the real message.
        try:
            raw = metric.single_turn_score(sample)
        except Exception as exc:
            outcomes.append(
                MetricOutcome(
                    name=metric.name,
                    status="failed",
                    score=None,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
        else:
            outcomes.append(_classify(metric.name, raw))
    return outcomes


def _describe(outcome: MetricOutcome) -> str:
    """Render one outcome as a pipeline-log line."""
    # Formatted up front so the "ok" branch needs no None-check for a value its
    # own status already rules out.
    measurement = "not measured" if outcome.score is None else f"{outcome.score:.2f}"
    match outcome.status:
        case "ok":
            return f"✅ Eval Agent: {outcome.name}={measurement}"
        case "not_applicable":
            return f"🔸 Eval Agent: {outcome.name} not applicable to this question"
        case "indeterminate":
            return f"⚠️ Eval Agent: {outcome.name} not measurable — {outcome.error}"
        case "failed":
            return f"❌ Eval Agent: {outcome.name} failed — {outcome.error}"
        case unreachable:
            assert_never(unreachable)


def eval_agent(state: PipelineState) -> dict[str, object]:
    """LangGraph node: score the current QA row and report what actually happened.

    Returns only the keys this node writes. ``pipeline_log`` holds just the new
    lines, because a reducer concatenates it onto the running log.
    """
    log = ["🔵 Eval Agent: Running RAGAS evaluation..."]

    # The category parse shares this boundary because a malformed category is
    # the same kind of event as a dead judge: the row cannot be graded, and the
    # node must report that rather than raise out of the graph.
    try:
        category = parse_category(state.get("question_category"))
        outcomes = evaluate_row(
            question=state.get("question", ""),
            answer=state.get("generated_answer", ""),
            chunks=list(state.get("retrieved_chunks", [])),
            reference=state.get("reference_answer", ""),
        )
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        log.append(f"❌ Eval Agent: evaluation could not run — {reason}")
        return {
            "faithfulness_score": None,
            "relevance_score": None,
            "context_precision_score": None,
            "eval_status": "failed",
            "evaluation_passed": False,
            "pipeline_log": log,
            "error": reason,
        }

    by_name = {outcome.name: outcome for outcome in outcomes}
    scores = {
        "faithfulness_score": by_name[FAITHFULNESS].score,
        "relevance_score": by_name[RELEVANCE].score,
        "context_precision_score": by_name[CONTEXT_PRECISION].score,
    }
    failures = [outcome for outcome in outcomes if outcome.applicable and not outcome.ok]
    log.extend(_describe(outcome) for outcome in outcomes)

    decision = verdict(
        ScoredAnswer(
            category=category,
            answer=state.get("generated_answer", ""),
            system_prompt=state.get("system_prompt", ""),
            chunks=tuple(state.get("retrieved_chunks", [])),
            outcomes=tuple(outcomes),
        )
    )
    mark = "✅" if decision.passed else "❌"
    log.append(f"{mark} Eval Agent: Passed={decision.passed} ({category}) — {decision.reason}")

    return {
        **scores,
        "eval_status": "failed" if failures else "ok",
        "evaluation_passed": decision.passed,
        "pipeline_log": log,
        "error": (
            "; ".join(f"{failure.name}: {failure.error}" for failure in failures)
            if failures
            else None
        ),
    }
