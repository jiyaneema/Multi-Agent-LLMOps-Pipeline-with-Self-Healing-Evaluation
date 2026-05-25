"""Healer agent that improves the system prompt after poor evaluation."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from pipeline.state import PipelineState
from rag.retriever import DEFAULT_SYSTEM_PROMPT

from dotenv import load_dotenv
load_dotenv()

def healer_agent(state: PipelineState) -> PipelineState:
    """Refine the system prompt when evaluation scores fall below threshold."""
    attempts = state.get("healing_attempts", 0) + 1
    state["healing_attempts"] = attempts

    faithfulness = float(state.get("faithfulness_score") or 0.0)
    relevance = float(state.get("relevance_score") or 0.0)

    pl = list(state.get("pipeline_log", []))
    pl.append(
        "🔴 Healer Agent: Attempt #{} — Low scores detected. Faithfulness={:.2f}, Relevance={:.2f}".format(
            attempts,
            faithfulness,
            relevance,
        )
    )
    state["pipeline_log"] = pl

    current_prompt = state.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
    question = state.get("question", "")
    generated_answer = state.get("generated_answer", "")

    meta_prompt = f"""You are an expert prompt engineer. The following system prompt for a RAG-based QA system is producing low quality answers.

Current System Prompt:
{current_prompt}

Performance Issues:
- Faithfulness Score: {faithfulness:.2f} (target: >= 0.7) — measures if answer is grounded in context
- Relevance Score: {relevance:.2f} (target: >= 0.7) — measures if answer addresses the question

Question that failed: {question}
Generated Answer: {generated_answer[:200]}...

Write an improved system prompt that:
1. More strongly instructs the model to ONLY use the provided context
2. Tells the model to directly address the specific question asked
3. Instructs the model to quote or reference specific parts of the context
4. Keeps the {{context}} placeholder exactly as is

Return ONLY the improved system prompt text, nothing else."""

    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.3)
    response = llm.invoke(meta_prompt)

    state["system_prompt"] = response.content if isinstance(response.content, str) else str(response.content)
    state["generated_answer"] = ""

    pl = list(state.get("pipeline_log", []))
    pl.append("✅ Healer Agent: System prompt updated. Re-running QA pipeline...")
    state["pipeline_log"] = pl

    return state
