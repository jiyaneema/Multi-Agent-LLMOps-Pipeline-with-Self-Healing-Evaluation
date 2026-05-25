"""LangGraph orchestration for the multi-agent LLMOps pipeline."""

from __future__ import annotations

import json
import os

from dotenv import load_dotenv
from langgraph.graph import END, StateGraph

from agents.eval_agent import eval_agent
from agents.healer_agent import healer_agent
from agents.ingestion_agent import ingestion_agent
from agents.qa_agent import qa_agent
from pipeline.state import PipelineState, default_state
from rag.retriever import DEFAULT_SYSTEM_PROMPT

load_dotenv()

# LangSmith tracing — set these in .env file
os.environ["LANGCHAIN_TRACING_V2"] = os.getenv("LANGCHAIN_TRACING_V2", "false")
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "llmops-pipeline")

workflow = StateGraph(PipelineState)

workflow.add_node("ingestion", ingestion_agent)
workflow.add_node("qa", qa_agent)
workflow.add_node("eval", eval_agent)
workflow.add_node("healer", healer_agent)

workflow.set_entry_point("ingestion")
workflow.add_edge("ingestion", "qa")
workflow.add_edge("qa", "eval")


def should_heal(state: PipelineState) -> str:
    """Choose whether to finish or run the healer and retry QA."""
    if state.get("evaluation_passed", False):
        return "end"
    if state.get("healing_attempts", 0) >= 2:
        return "end"  # Stop after 2 healing attempts to prevent infinite loop
    return "healer"


workflow.add_conditional_edges(
    "eval",
    should_heal,
    {"end": END, "healer": "healer"},
)

workflow.add_edge("healer", "qa")

app = workflow.compile()


def run_pipeline(question: str, reference_answer: str) -> PipelineState:
    """Run a single question through the full ingestion->QA->eval pipeline."""
    load_dotenv()

    tracing_enabled = os.getenv("LANGCHAIN_TRACING_V2", "false").lower() == "true"
    langsmith_key = os.getenv("LANGCHAIN_API_KEY", "")

    initial_state = default_state()
    initial_state["question"] = question
    initial_state["reference_answer"] = reference_answer
    initial_state["system_prompt"] = DEFAULT_SYSTEM_PROMPT

    # Only use tracing if both env vars are set and valid
    if tracing_enabled and langsmith_key and langsmith_key.startswith("ls__"):
        try:
            from langchain_core.tracers.context import tracing_v2_enabled

            with tracing_v2_enabled(project_name="llmops-pipeline"):
                final_state = app.invoke(initial_state)
        except Exception as trace_err:
            print(f"⚠️ LangSmith tracing failed: {trace_err} — running without tracing")
            final_state = app.invoke(initial_state)
    else:
        # Run without tracing — safe default
        final_state = app.invoke(initial_state)

    return final_state


def run_full_evaluation(questions_file: str = "eval/golden_questions.json") -> dict:
    """Run pipeline on first five golden questions and return aggregate summary."""
    questions_path = questions_file
    if not os.path.isabs(questions_path):
        questions_path = os.path.join(os.path.dirname(__file__), "..", questions_file)
        questions_path = os.path.normpath(questions_path)

    with open(questions_path, encoding="utf-8") as file:
        questions = json.load(file)

    results = []
    for q in questions[:5]:  # Test first 5 questions
        state = run_pipeline(q["question"], q["reference_answer"])
        results.append(
            {
                "question": q["question"],
                "passed": state.get("evaluation_passed", False),
                "faithfulness": state.get("faithfulness_score", 0.0),
                "relevance": state.get("relevance_score", 0.0),
                "healing_attempts": state.get("healing_attempts", 0),
            }
        )

    summary = {
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "avg_faithfulness": sum(r["faithfulness"] for r in results) / len(results),
        "avg_relevance": sum(r["relevance"] for r in results) / len(results),
        "results": results,
    }
    return summary


if __name__ == "__main__":
    evaluation_summary = run_full_evaluation()
    print(json.dumps(evaluation_summary, indent=2))

