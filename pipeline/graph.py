"""LangGraph orchestration: ingestion -> QA -> eval, looping via the healer.

``should_heal`` routes to the paid healer only when the plumbing worked and the
*answer* was poor, so a dead API key or an evaluator outage buys zero rewrites.
``run_pipeline`` streams state snapshots rather than calling ``invoke``, so each
evaluation is captured before the next one overwrites the score channels; the
caller gets the best attempt and the full history in ``final_report``.

A caller that wants to show the answer being written passes an ``on_qa_token``
sink. That adds LangGraph's ``"messages"`` stream mode alongside the snapshots,
which surfaces the chunks the QA model already emits through the callback
system -- so the node keeps its plain ``invoke`` call, the state contract the
eval and healer nodes read is untouched, and no second request is paid for.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TypedDict, TypeGuard

from dotenv import load_dotenv
from langchain_core.messages import AIMessageChunk
from langgraph.graph import END, StateGraph

if TYPE_CHECKING:
    from collections.abc import Iterator

from agents.eval_agent import eval_agent
from agents.eval_criteria import (
    CONTEXT_PRECISION,
    FAITHFULNESS,
    RELEVANCE,
    not_applicable_metrics,
)
from agents.healer_agent import healer_agent
from agents.ingestion_agent import ingestion_agent
from agents.qa_agent import qa_agent
from pipeline.recording import record
from pipeline.scoring import (
    attempt_entry,
    attempt_rank,
    average_of,
    fully_measured,
    inapplicable_counts,
    mean_of,
    metric_scores,
)
from pipeline.state import (
    DEFAULT_CATEGORY,
    PipelineState,
    QuestionCategory,
    default_state,
    parse_category,
)
from pipeline.tracing import tracing_context
from prompts.store import starting_prompt
from rag.retriever import DEFAULT_SYSTEM_PROMPT

# Populates os.environ from .env. The three ``os.environ[k] = os.getenv(k, "")``
# lines that used to follow are gone: they fabricated empty LANGCHAIN_* variables
# for anyone without a .env, and an empty value is not the same as an unset one.
# langsmith reads its environment through an ``lru_cache``, so a fabricated empty
# key was cached as the answer for the rest of the process lifetime.
load_dotenv()

# The loop is QA -> eval -> healer -> QA, and the healer counts its attempt
# *before* calling its model, so the worst case is exactly 9 node executions:
# 3 QA, 3 eval, 2 healer.
MAX_HEALING_ATTEMPTS = 2

# ``eval_status`` is "pending" until an evaluation completes, then "ok" or
# "failed" (see ``default_state`` and ``eval_agent``).
PENDING = "pending"
OK = "ok"

# A golden run is latency-bound rather than CPU-bound -- every question in the
# set is waiting on a provider -- so threads are the right tool. Bounded, and
# configurable, because the ceiling is the provider's rate limit rather than
# this machine's core count.
EVAL_WORKERS_VAR: Final = "EVAL_MAX_WORKERS"
DEFAULT_EVAL_WORKERS: Final = 4

# LangGraph labels an emission with the mode that produced it only when
# ``stream_mode`` is a *list* -- ``isinstance(stream_mode, list)`` in
# ``Pregel._output``, which a tuple fails -- so the two names below are only
# ever passed inside one.
VALUES_MODE: Final = "values"
MESSAGES_MODE: Final = "messages"

# ``"messages"`` carries every chunk raised anywhere in the graph, so the
# healer's rewrite and the judge's reasoning arrive on the same channel as the
# answer. ``langgraph_node`` is what tells them apart.
QA_NODE: Final = "qa"
NODE_METADATA_KEY: Final = "langgraph_node"

# One ``(mode, payload)`` pair as LangGraph emits it. The payload is a state
# snapshot under ``"values"`` and a ``(chunk, metadata)`` pair under
# ``"messages"``, which is why it stays ``object`` until it is parsed.
Emission = tuple[str, object]


class QaTokenSink(Protocol):
    """Receives each QA token, tagged with the attempt that produced it.

    The attempt number is part of the contract because healing answers the same
    question a second time: a display that appended the retry to the first
    answer would show the two fused into one run-on blob.
    """

    def __call__(self, token: str, *, attempt: int) -> None: ...


class CategorySummary(TypedDict):
    """One question category's own results, on its own pass criteria.

    Reported per category because a single blended figure hides the finding
    that mattered: refusal rows are graded on whether the model refused, not on
    answer relevancy, and averaging the two populations together produced a
    number that described neither.
    """

    category: str
    total: int
    passed: int
    measured_count: int
    faithfulness_not_applicable: int
    relevance_not_applicable: int
    context_precision_not_applicable: int
    avg_faithfulness: float | None
    avg_relevance: float | None
    avg_context_precision: float | None


class EvaluationSummary(TypedDict):
    """Golden-set aggregate, with each average covering what it measured.

    Every average's denominator is the rows that *owed* that metric and where
    it produced a real number, so a judge outage on one metric no longer
    discards the two that did measure and a metric nobody asked for no longer
    silently borrows the shape of one that failed. A metric no row in scope
    owed averages to None rather than to a number: that is why
    ``refusal avg_context_precision`` is absent instead of 0.300.

    ``measured_count`` is the stricter figure -- rows where every metric the row
    owed came back -- and which metrics a row owes is what the three
    ``*_not_applicable`` counts report.

    Summing ``float | None`` used to raise ``TypeError`` on the first failed
    evaluation, and dividing by ``len(results)`` raised ``ZeroDivisionError`` on
    an empty question file.
    """

    total: int
    passed: int
    measured_count: int
    faithfulness_not_applicable: int
    relevance_not_applicable: int
    context_precision_not_applicable: int
    avg_faithfulness: float | None
    avg_relevance: float | None
    avg_context_precision: float | None
    by_category: list[CategorySummary]
    results: list[dict[str, object]]


@dataclass(frozen=True, slots=True)
class GoldenQuestion:
    """One golden-set row, parsed at the file boundary."""

    question: str
    reference_answer: str
    category: QuestionCategory


workflow = StateGraph(PipelineState)

workflow.add_node("ingestion", ingestion_agent)
workflow.add_node("qa", qa_agent)
workflow.add_node("eval", eval_agent)
workflow.add_node("healer", healer_agent)

workflow.set_entry_point("ingestion")
workflow.add_edge("ingestion", "qa")
workflow.add_edge("qa", "eval")


def should_heal(state: PipelineState) -> str:
    """Route to the healer only when a *healthy* run produced a poor answer.

    A rewrite costs a reasoning-model call plus another QA and eval cycle, so
    the prompt must be the genuine suspect. A QA failure, an evaluator outage
    or an empty retrieval is infrastructure, which no rewrite fixes.
    """
    healthy = state.get("eval_status") == OK and state.get("qa_status") == OK
    has_context = bool(state.get("retrieved_chunks"))
    needs_rewrite = not state.get("evaluation_passed", False)
    attempts_left = state.get("healing_attempts", 0) < MAX_HEALING_ATTEMPTS

    if healthy and has_context and needs_rewrite and attempts_left:
        return "healer"
    return END


# Keyed on ``END`` itself rather than the string "end": the old map worked only
# because the router happened to return that same literal.
workflow.add_conditional_edges(
    "eval",
    should_heal,
    {"healer": "healer", END: END},
)

workflow.add_edge("healer", "qa")

app = workflow.compile()


def _is_pipeline_state(snapshot: object) -> TypeGuard[PipelineState]:
    """True when a stream snapshot carries every ``PipelineState`` key.

    LangGraph types its stream as ``Iterator[dict[str, Any] | Any]``, so the
    shape is proved once here instead of assumed at a dozen reads.
    """
    return isinstance(snapshot, dict) and PipelineState.__required_keys__ <= snapshot.keys()


def _qa_token(payload: object) -> str | None:
    """Read the QA node's token text out of one ``"messages"`` emission.

    Everything here is a boundary check on an untyped LangGraph payload. The
    ``AIMessageChunk`` test is what drops the whole message LangGraph re-emits
    when a node returns one, keeping the sink on incremental tokens alone, and
    ``.text`` rather than ``.content`` is what keeps a reasoning block out of
    the answer area if a future model reports content as typed blocks.
    """
    if not isinstance(payload, tuple) or len(payload) != 2:
        return None
    chunk, metadata = payload
    if not isinstance(chunk, AIMessageChunk) or not isinstance(metadata, Mapping):
        return None
    if metadata.get(NODE_METADATA_KEY) != QA_NODE:
        return None
    # Every LLM run ends with a synthetic empty chunk, which is nothing to draw.
    return str(chunk.text) or None


def _emission(item: object) -> Emission:
    """Prove one two-mode stream item is the ``(mode, payload)`` pair it must be.

    LangGraph types its stream as ``Iterator[dict[str, Any] | Any]`` and labels
    the mode only for a list ``stream_mode``, so the labelling is proved here
    rather than assumed -- an unlabelled item would otherwise be unpacked as if
    a state snapshot's first two keys were a mode and a payload.
    """
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
        return item[0], item[1]
    raise TypeError(f"LangGraph labelled no stream mode on a {type(item).__name__}")


def _values_only(initial_state: PipelineState) -> Iterator[Emission]:
    """Stream state snapshots alone, labelled so both callers read one shape."""
    for snapshot in app.stream(initial_state, stream_mode=VALUES_MODE):
        yield VALUES_MODE, snapshot


def _values_and_tokens(initial_state: PipelineState) -> Iterator[Emission]:
    """Stream snapshots and LLM tokens, degrading to snapshots if refused.

    The refusal is checked on the first emission because that one is the
    untouched input state, which LangGraph yields before any node runs: a
    version that will not take the two-mode form therefore costs a second
    generator and nothing else, where the same discovery made later would have
    meant paying the provider for the whole run twice. ``stream`` itself is
    inside the guard because a refusal may come from the call or from the first
    step of the generator it returns.
    """
    try:
        pairs = app.stream(initial_state, stream_mode=[VALUES_MODE, MESSAGES_MODE])
        opening = _emission(next(pairs))
    except StopIteration:
        return
    except (TypeError, ValueError) as exc:
        print(f"⚠️ Token streaming unavailable ({exc}) — running without it")
        yield from _values_only(initial_state)
        return

    yield opening
    for item in pairs:
        yield _emission(item)


def _stream_attempts(
    initial_state: PipelineState,
    on_qa_token: QaTokenSink | None = None,
) -> tuple[list[PipelineState], PipelineState]:
    """Run the graph, returning every completed evaluation and the final state.

    ``"values"`` emits a full state snapshot per super-step. A snapshot holds a
    completed evaluation once ``eval_status`` leaves "pending", but the healer
    and QA retry that follow still carry the previous pass's scores -- so
    snapshots are keyed by ``healing_attempts`` and the last per key wins, which
    is always the post-eval one because the graph can only terminate at the eval
    edge. Capture copies the snapshot, since reuse of the emitted mapping is not
    part of LangGraph's documented contract.

    The attempt a token belongs to is read off the most recent snapshot rather
    than its own metadata: the healer's snapshot carries the incremented count
    and lands before the QA retry it triggered, so the count is already current
    by the time that retry's first token arrives.
    """
    by_attempt: dict[int, PipelineState] = {}
    final_state = initial_state
    attempt = initial_state["healing_attempts"]

    if on_qa_token is None:
        emissions = _values_only(initial_state)
    else:
        emissions = _values_and_tokens(initial_state)

    for mode, payload in emissions:
        if mode == MESSAGES_MODE:
            token = _qa_token(payload)
            if token is not None and on_qa_token is not None:
                on_qa_token(token, attempt=attempt)
            continue
        if not _is_pipeline_state(payload):
            raise TypeError("LangGraph emitted a snapshot that is not a full pipeline state")
        final_state = payload
        attempt = payload["healing_attempts"]
        if payload["eval_status"] != PENDING:
            by_attempt[payload["healing_attempts"]] = payload.copy()

    return list(by_attempt.values()), final_state


def _with_best_attempt(final_state: PipelineState, attempts: list[PipelineState]) -> PipelineState:
    """Re-point the final state at the best attempt and attach the history.

    Healing can make an answer worse, so the last pass is not necessarily the
    one to return; ``attempt_rank`` puts a passing attempt ahead of a failing
    one whatever either scored, and ``max`` keeps the earliest on a tie.

    The three reported figures are read off the attempt actually chosen, so
    promoting a pass over a higher-scoring failure surfaces as a negative
    ``healing_score_delta`` rather than being smoothed away, and stays None --
    never 0.0 -- on a row where no metric was ever requested.
    """
    if not attempts:
        return final_state

    best = max(attempts, key=attempt_rank)
    best_mean = mean_of(metric_scores(best))
    first_mean = mean_of(metric_scores(attempts[0]))
    improvement = None if best_mean is None or first_mean is None else best_mean - first_mean

    updated = final_state.copy()
    updated["generated_answer"] = best["generated_answer"]
    updated["retrieved_chunks"] = list(best["retrieved_chunks"])
    updated["faithfulness_score"] = best["faithfulness_score"]
    updated["relevance_score"] = best["relevance_score"]
    updated["context_precision_score"] = best["context_precision_score"]
    updated["eval_status"] = best["eval_status"]
    updated["evaluation_passed"] = best["evaluation_passed"]
    updated["final_report"] = {
        "attempts": [attempt_entry(attempt) for attempt in attempts],
        "attempt_count": len(attempts),
        "best_attempt": best["healing_attempts"],
        "best_mean_score": best_mean,
        "first_mean_score": first_mean,
        "healing_score_delta": improvement,
    }
    return updated


def run_pipeline(
    question: str,
    reference_answer: str,
    on_qa_token: QaTokenSink | None = None,
    *,
    category: QuestionCategory = DEFAULT_CATEGORY,
) -> PipelineState:
    """Run one question through the pipeline and return its best attempt.

    The starting prompt comes from the versioned store when reuse is switched
    on, so a rewrite that earned its score once is not rediscovered and paid
    for on every subsequent run.

    ``on_qa_token`` is optional and display-only: the returned state is the
    same either way, so the answer that gets scored, reported and persisted is
    always the complete one the graph assembled, never the partial text a
    viewer happened to have seen.

    ``category`` decides which pass criteria the evaluator applies, and so also
    whether the healer is paid to rewrite the prompt. It defaults to the
    strictest set, because an ad-hoc caller asserts nothing about the question.
    """
    initial_state = default_state()
    initial_state["question"] = question
    initial_state["question_category"] = category
    initial_state["reference_answer"] = reference_answer
    initial_state["system_prompt"] = starting_prompt(DEFAULT_SYSTEM_PROMPT)

    with tracing_context():
        attempts, final_state = _stream_attempts(initial_state, on_qa_token)

    return record(_with_best_attempt(final_state, attempts))


def _parse_question(row: object) -> GoldenQuestion:
    """Parse one golden-set row, refusing anything that cannot be evaluated."""
    if not isinstance(row, dict):
        raise TypeError(f"Golden question must be an object, got {type(row).__name__}")

    question = row.get("question")
    reference = row.get("reference_answer", "")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Golden question is missing a non-empty 'question'")
    if not isinstance(reference, str):
        raise TypeError("Golden question 'reference_answer' must be a string")

    return GoldenQuestion(
        question=question,
        reference_answer=reference,
        category=parse_category(row.get("category")),
    )


def _load_questions(questions_file: str) -> list[GoldenQuestion]:
    """Load and parse the golden set, resolving a relative path to the repo."""
    path = Path(questions_file)
    if not path.is_absolute():
        path = (Path(__file__).parent.parent / questions_file).resolve()

    loaded = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(loaded, list):
        raise TypeError(f"{path} must contain a JSON array of questions")

    return [_parse_question(row) for row in loaded]


def _result_row(question: str, state: PipelineState) -> dict[str, object]:
    """Render one golden question's result, carrying *why* a score is missing.

    The three ``*_applicable`` flags are what keep three different absences
    apart: a score of None with its flag False means the metric was never asked
    for, with it True and an ``error`` present means the judge call died, and
    with it True and no error means RAGAS could not compute a number.
    """
    inapplicable = not_applicable_metrics(state["reference_answer"])
    return {
        "question": question,
        "category": state["question_category"],
        "passed": state["evaluation_passed"],
        "faithfulness": state["faithfulness_score"],
        "faithfulness_applicable": FAITHFULNESS not in inapplicable,
        "relevance": state["relevance_score"],
        "relevance_applicable": RELEVANCE not in inapplicable,
        "context_precision": state["context_precision_score"],
        "context_precision_applicable": CONTEXT_PRECISION not in inapplicable,
        "healing_attempts": state["healing_attempts"],
        "eval_status": state["eval_status"],
        "qa_status": state["qa_status"],
        "error": state["error"],
    }


def _eval_workers() -> int:
    """How many golden questions may be in flight at once.

    Anything unparseable or below 1 falls back to the default rather than
    raising: a malformed env var should not be able to stop a batch run, and 0
    workers is not a configuration ``ThreadPoolExecutor`` even accepts.
    """
    raw = os.getenv(EVAL_WORKERS_VAR, "").strip()
    if not raw.isdigit() or int(raw) < 1:
        return DEFAULT_EVAL_WORKERS
    return int(raw)


def _run_question(question: GoldenQuestion) -> PipelineState:
    """Run one golden question, for submission to the thread pool."""
    return run_pipeline(
        question.question,
        question.reference_answer,
        category=question.category,
    )


def _category_summary(category: str, states: list[PipelineState]) -> CategorySummary:
    """Aggregate the rows of one category, on that category's own criteria."""
    inapplicable = inapplicable_counts(states)
    return CategorySummary(
        category=category,
        total=len(states),
        passed=sum(1 for state in states if state["evaluation_passed"]),
        measured_count=sum(1 for state in states if fully_measured(state)),
        faithfulness_not_applicable=inapplicable[FAITHFULNESS],
        relevance_not_applicable=inapplicable[RELEVANCE],
        context_precision_not_applicable=inapplicable[CONTEXT_PRECISION],
        avg_faithfulness=average_of(FAITHFULNESS, states),
        avg_relevance=average_of(RELEVANCE, states),
        avg_context_precision=average_of(CONTEXT_PRECISION, states),
    )


def _by_category(states: list[PipelineState]) -> list[CategorySummary]:
    """Group the run into per-category summaries, in the question file's order.

    Only categories the file actually contains are reported: an invented row
    for an absent category would read as "nothing passed" rather than
    "nothing was asked".
    """
    grouped: dict[str, list[PipelineState]] = {}
    for state in states:
        grouped.setdefault(state["question_category"], []).append(state)
    return [_category_summary(category, rows) for category, rows in grouped.items()]


def run_full_evaluation(
    questions_file: str = "eval/golden_questions.json",
    limit: int | None = None,
) -> EvaluationSummary:
    """Run the golden question set and aggregate what was actually measured.

    Every question runs by default: the old ``[:5]`` slice only reached
    ``ai_fundamentals.txt``, so the other two corpus files went unevaluated
    along with every question past the fifth -- a share of the set that grows
    each time a question is added. ``limit`` exists for fast local runs.

    The questions are independent and each one spends nearly all of its time
    waiting on a provider, so they run across a bounded thread pool rather than
    one after another. ``Executor.map`` is what keeps the results in the file's
    own order, and it re-raises a worker's exception at the same point the old
    serial comprehension would have raised it.
    """
    questions = _load_questions(questions_file)[:limit]
    with ThreadPoolExecutor(max_workers=_eval_workers(), thread_name_prefix="golden-eval") as pool:
        states = list(pool.map(_run_question, questions))

    runs = list(zip([question.question for question in questions], states, strict=True))
    inapplicable = inapplicable_counts(states)

    return EvaluationSummary(
        total=len(runs),
        passed=sum(1 for state in states if state["evaluation_passed"]),
        measured_count=sum(1 for state in states if fully_measured(state)),
        faithfulness_not_applicable=inapplicable[FAITHFULNESS],
        relevance_not_applicable=inapplicable[RELEVANCE],
        context_precision_not_applicable=inapplicable[CONTEXT_PRECISION],
        avg_faithfulness=average_of(FAITHFULNESS, states),
        avg_relevance=average_of(RELEVANCE, states),
        avg_context_precision=average_of(CONTEXT_PRECISION, states),
        by_category=_by_category(states),
        results=[_result_row(question, state) for question, state in runs],
    )


if __name__ == "__main__":
    print(json.dumps(run_full_evaluation(), indent=2))
