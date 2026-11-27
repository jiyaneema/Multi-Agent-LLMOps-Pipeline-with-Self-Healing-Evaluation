"""Shared state schema for the multi-agent LangGraph pipeline.

``pipeline_log`` is the only accumulating channel: every node returns just the
lines it wrote and the ``operator.add`` reducer concatenates them onto the
running log. Nodes therefore must never append to ``state["pipeline_log"]``
in place -- LangGraph hands a node the *same* list object that backs the
channel, so an in-place append followed by returning that list would record
every line twice.

Every other key stays a plain last-value channel because each has exactly one
writer per super-step.

The question-category vocabulary lives here rather than with the evaluator that
reads it, so that the one module every other module already imports stays free
of project dependencies -- and so that the closed set and the channel it is
stored in cannot drift apart.
"""

from __future__ import annotations

import operator
from typing import Annotated, Final, Literal, TypedDict, cast, get_args

QuestionCategory = Literal["factual", "refusal", "injection", "multi_hop"]

# Derived from the type rather than retyped, so the vocabulary cannot drift from
# the ``Literal`` that the evaluator's ``assert_never`` relies on being complete.
CATEGORIES: Final[frozenset[str]] = frozenset(get_args(QuestionCategory))

# A row that claims no category makes no claim about its own behaviour either,
# so it is graded on the strictest criteria rather than handed an exemption.
DEFAULT_CATEGORY: Final[QuestionCategory] = "factual"


def parse_category(raw: object) -> QuestionCategory:
    """Narrow an untrusted ``category`` value to the closed vocabulary.

    An unrecognised value raises rather than falling back: a typo'd category
    silently graded as ``factual`` is the same class of defect as a correct
    refusal silently graded as a failure.
    """
    if raw is None or raw == "":
        return DEFAULT_CATEGORY
    if isinstance(raw, str) and raw in CATEGORIES:
        return cast(QuestionCategory, raw)
    known = ", ".join(sorted(CATEGORIES))
    raise ValueError(f"Question category {raw!r} is not one of: {known}")


class PipelineState(TypedDict):
    documents: list[str]
    question: str
    question_category: str
    retrieved_chunks: list[str]
    generated_answer: str
    reference_answer: str
    faithfulness_score: float | None
    relevance_score: float | None
    context_precision_score: float | None
    eval_status: str
    qa_status: str
    evaluation_passed: bool
    healing_attempts: int
    system_prompt: str
    error: str | None
    pipeline_log: Annotated[list[str], operator.add]
    final_report: dict[str, object]
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cost_usd: float | None


def default_state() -> PipelineState:
    """Return a full state dict so no agent sees missing keys.

    The three scores start as ``None`` rather than ``0.0``: an unmeasured
    metric is absent, not a perfect-zero measurement. ``reference_answer``
    starts empty rather than carrying a ``"Not provided"`` placeholder, which
    RAGAS used to drop into the context-precision judge prompt and score as if
    it were a real answer.

    ``cost_usd`` follows the scores and starts as ``None`` for the same reason:
    a run whose provider reported no usage has an *unknown* cost, and a 0.0
    there would read as a free run on every dashboard and in every stored row.
    The token counts start at 0 because they are only ever read alongside a
    non-null ``cost_usd``.

    ``question_category`` decides which pass criteria the evaluator applies, and
    it starts at the strictest one: an ad-hoc question states nothing about its
    own expected behaviour, so it earns no exemption from the metric bars.
    """
    return PipelineState(
        documents=[],
        question="",
        question_category=DEFAULT_CATEGORY,
        retrieved_chunks=[],
        generated_answer="",
        reference_answer="",
        faithfulness_score=None,
        relevance_score=None,
        context_precision_score=None,
        eval_status="pending",
        qa_status="pending",
        evaluation_passed=False,
        healing_attempts=0,
        system_prompt="",
        error=None,
        pipeline_log=[],
        final_report={},
        input_tokens=0,
        cached_tokens=0,
        output_tokens=0,
        reasoning_tokens=0,
        cost_usd=None,
    )
