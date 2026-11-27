"""Context precision must judge a real reference, or no reference at all.

``LLMContextPrecisionWithReference`` feeds the reference answer to the judge as
the ground truth. When the reference was the placeholder ``"Not provided"``,
RAGAS scored the retrieved context against that literal and returned a
confident, meaningless number. The variant is therefore chosen from whether a
reference genuinely exists, and the placeholder never leaves the state.
"""

from __future__ import annotations

import pytest
from fakes import (
    CONTEXT_VERDICT,
    HEALTHY_SCRIPT,
    ScriptedJudge,
    fake_embeddings,
    requested_output_model,
)

from agents.eval_agent import LEGACY_MISSING_REFERENCE, evaluate_row

QUESTION = "What does the document say?"
ANSWER = "ANSWER-SENTINEL-the-model-wrote-this"
REFERENCE = "REFERENCE-SENTINEL-a-human-wrote-this"
CONTEXT = "CONTEXT-SENTINEL-the-retriever-found-this"


def _judge_context_precision(reference: str | None) -> ScriptedJudge:
    """Score one row and return the judge that saw every prompt."""
    judge = ScriptedJudge(HEALTHY_SCRIPT)
    evaluate_row(
        QUESTION,
        ANSWER,
        [CONTEXT],
        reference,
        llm=judge,
        embeddings=fake_embeddings(),
    )
    return judge


def _verdict_prompts(judge: ScriptedJudge) -> str:
    """Everything the context-precision judge was asked, joined."""
    return "\n".join(
        prompt for prompt in judge.prompts if requested_output_model(prompt) == CONTEXT_VERDICT
    )


@pytest.mark.parametrize("reference", [None, "", "   ", "\n\t ", LEGACY_MISSING_REFERENCE])
def test_absent_reference_judges_the_answer_instead(reference: str | None) -> None:
    judge = _judge_context_precision(reference)
    asked = _verdict_prompts(judge)

    assert asked, "context precision never ran"
    assert ANSWER in asked
    assert REFERENCE not in asked


@pytest.mark.parametrize("reference", [None, "", "   ", "\n\t ", LEGACY_MISSING_REFERENCE])
def test_no_placeholder_reference_ever_reaches_the_judge(
    reference: str | None,
) -> None:
    judge = _judge_context_precision(reference)

    assert LEGACY_MISSING_REFERENCE not in "\n".join(judge.prompts)


def test_real_reference_is_what_context_precision_judges() -> None:
    judge = _judge_context_precision(REFERENCE)
    asked = _verdict_prompts(judge)

    assert REFERENCE in asked
    assert ANSWER not in asked
