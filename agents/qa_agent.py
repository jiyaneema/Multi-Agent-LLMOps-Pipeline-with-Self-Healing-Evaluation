"""QA agent for retrieval-augmented answer generation."""

from __future__ import annotations

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from agents.ingestion_agent import shared_vector_store
from pipeline.state import PipelineState
from rag.retriever import DEFAULT_SYSTEM_PROMPT, RAGRetriever

load_dotenv()


def qa_agent(state: PipelineState) -> PipelineState:
    """Retrieve context from vector store and generate an answer with OpenAI."""
    pl = list(state.get("pipeline_log", []))
    pl.append("🔵 QA Agent: Retrieving context for question...")
    state["pipeline_log"] = pl

    question = state.get("question", "")

    try:
        retriever = RAGRetriever(shared_vector_store, k=5)
        chunks = retriever.retrieve(question)
        state["retrieved_chunks"] = chunks

        formatted_context = retriever.format_context(chunks)
        system_prompt_template = state.get("system_prompt") or DEFAULT_SYSTEM_PROMPT
        prompt = system_prompt_template.format(context=formatted_context)

        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
        response = llm.invoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(content=question),
            ]
        )

        state["generated_answer"] = response.content if isinstance(response.content, str) else str(response.content)
        pl = list(state.get("pipeline_log", []))
        pl.append(f"✅ QA Agent: Generated answer ({len(state.get('generated_answer', ''))} chars)")
        state["pipeline_log"] = pl
    except Exception as exc:  # pragma: no cover - runtime/API safety
        state["generated_answer"] = "ERROR: API call failed"
        pl = list(state.get("pipeline_log", []))
        pl.append(f"❌ QA Agent: API call failed - {exc}")
        state["pipeline_log"] = pl

    return state
