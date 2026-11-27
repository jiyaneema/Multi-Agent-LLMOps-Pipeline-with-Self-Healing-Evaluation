"""Healer agent that rewrites the system prompt after a poor evaluation.

This node used to be the only one with no error handling at all, so an OpenAI
error escaped ``app.invoke`` entirely: a 500 for a single request, and inside
batch evaluation the loss of every already-paid-for result. It now reports a
failure and keeps the prompt it was given.
"""

from __future__ import annotations

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from agents.cost_tracking import read_usage, usage_delta
from agents.eval_agent import FAITHFULNESS, METRIC_THRESHOLDS, RELEVANCE
from agents.model_config import chat_kwargs, resolve_model
from pipeline.state import PipelineState
from rag.retriever import DEFAULT_SYSTEM_PROMPT

load_dotenv()

# Runs at most twice per question and is the one call that genuinely benefits
# from reasoning, so it takes the stronger model at a higher effort. The
# name/effort pairing is validated in ``model_config`` because langchain-openai
# checks neither and a bad pairing only fails as an opaque API 400.
HEALER_MODEL, HEALER_REASONING_EFFORT = resolve_model("healer")

# How much of the failing answer to quote back to the prompt engineer.
ANSWER_EXCERPT_CHARS = 200


def _format_score(score: float | None) -> str:
    """Render a score for the meta-prompt, saying so when there is not one.

    Scores are ``float | None`` now. The old ``float(state.get(...) or 0.0)``
    idiom could not express "not measured" and, because
    ``bool(float("nan"))`` is True, passed NaN straight through to ``:.2f``.
    """
    if score is None:
        return "not measured"
    return f"{score:.2f}"


def build_meta_prompt(state: PipelineState) -> str:
    """Build the prompt-engineering request sent to the healer model.

    The template is authored here, so f-string interpolation is safe: the
    untrusted values are the *arguments*, and their braces stay literal.
    """
    faithfulness = _format_score(state.get("faithfulness_score"))
    relevance = _format_score(state.get("relevance_score"))

    # Quoted from the live thresholds so the healer is never told to clear a bar
    # the eval gate no longer uses.
    faithfulness_target = METRIC_THRESHOLDS[FAITHFULNESS]
    relevance_target = METRIC_THRESHOLDS[RELEVANCE]
    current_prompt = state.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
    question = state.get("question", "")
    excerpt = state.get("generated_answer", "")[:ANSWER_EXCERPT_CHARS]

    return f"""You are an expert prompt engineer. The following system prompt for a RAG-based QA system is producing low quality answers.

Current System Prompt:
{current_prompt}

Performance Issues:
- Faithfulness Score: {faithfulness} (target: >= {faithfulness_target:.2f}) — measures if answer is grounded in context
- Relevance Score: {relevance} (target: >= {relevance_target:.2f}) — measures if answer addresses the question

Question that failed: {question}
Generated Answer: {excerpt}

Write an improved system prompt that:
1. More strongly instructs the model to ONLY use the provided context
2. Tells the model to directly address the specific question asked
3. Instructs the model to quote or reference specific parts of the context
4. Contains NO placeholders of any kind — the retrieved context is appended to your prompt automatically, so do not write {{context}} or any other template token

Return ONLY the improved system prompt text, nothing else."""


def healer_agent(state: PipelineState) -> dict[str, object]:
    """LangGraph node: rewrite the system prompt, or report that it could not.

    Returns only the keys this node writes. ``pipeline_log`` holds just the new
    lines, because a reducer concatenates it onto the running log.
    """
    # Counted before the call, so the loop bound still holds when the call
    # fails -- otherwise a reliably failing provider would heal forever.
    attempts = state.get("healing_attempts", 0) + 1
    current_prompt = state.get("system_prompt") or DEFAULT_SYSTEM_PROMPT

    log = [
        f"🔴 Healer Agent: Attempt #{attempts} — low scores detected. "
        f"Faithfulness={_format_score(state.get('faithfulness_score'))}, "
        f"Relevance={_format_score(state.get('relevance_score'))}"
    ]

    # Priced from the same kwargs that built the client, so the price can never
    # describe a different model than the one actually called.
    client_kwargs = chat_kwargs("healer")
    model = str(client_kwargs["model"])

    # Broad by intent: the boundary around the OpenAI call. Construction is
    # inside the try because a missing API key raises there.
    try:
        llm = ChatOpenAI(**client_kwargs)
        response = llm.invoke(build_meta_prompt(state))
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        log.append(
            f"❌ Healer Agent: Prompt rewrite failed — {reason}. Keeping the current system prompt."
        )
        return {
            "healing_attempts": attempts,
            "system_prompt": current_prompt,
            "generated_answer": "",
            "pipeline_log": log,
            "error": reason,
        }

    # Recorded before the usability check: a model that answered with unusable
    # text still billed for the call, and dropping the cost of a wasted rewrite
    # is exactly the spend an operator most needs to see.
    spent = usage_delta(state, read_usage(response, model))

    rewritten = response.content.strip() if isinstance(response.content, str) else ""
    if not rewritten:
        reason = "Healer model returned no usable prompt text"
        log.append(f"❌ Healer Agent: {reason}. Keeping the current system prompt.")
        return {
            "healing_attempts": attempts,
            "system_prompt": current_prompt,
            "generated_answer": "",
            "pipeline_log": log,
            "error": reason,
            **spent,
        }

    log.append("✅ Healer Agent: System prompt updated. Re-running QA pipeline...")
    return {
        "healing_attempts": attempts,
        "system_prompt": rewritten,
        "generated_answer": "",
        "pipeline_log": log,
        "error": None,
        **spent,
    }
