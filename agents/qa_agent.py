"""QA agent for retrieval-augmented answer generation.

The system prompt reaching this node may have been written by the healer
agent's LLM, so it is treated as untrusted text: the context block is
*concatenated* onto it, never substituted into it. The previous
``prompt.format(context=...)`` call turned ordinary prompt wording into a
crash (``{question}`` and ``{"a":1}`` raise KeyError, ``{}`` raises IndexError,
a lone ``{`` raises ValueError) and, worse, failed silently when a rewritten
prompt simply dropped the placeholder -- the model then answered from memory
while the evaluator still scored it against the retrieved chunks.
"""

from __future__ import annotations

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from agents.cost_tracking import read_usage, usage_delta
from agents.ingestion_agent import shared_vector_store
from agents.model_config import chat_kwargs, resolve_model
from pipeline.state import PipelineState
from rag.retriever import DEFAULT_SYSTEM_PROMPT, RAGRetriever, describe_sources

load_dotenv()

# This node runs on every request and on every healing retry, so it takes the
# cheapest model. The name and effort live in ``model_config`` because
# langchain-openai validates neither: it strips ``temperature`` only for names
# starting with "gpt-5", and ``reasoning_effort`` is an unchecked string, so a
# bad pairing surfaces as an opaque API 400 instead of a local error.
QA_MODEL, QA_REASONING_EFFORT = resolve_model("qa")

RETRIEVAL_K = 5

# ``DEFAULT_SYSTEM_PROMPT`` (and any rewrite that obeyed the old healer
# instructions) still carries a literal "{context}" token. Nothing substitutes
# it any more, so it is removed rather than shipped to the model as noise.
CONTEXT_PLACEHOLDER = "{context}"


def build_prompt(system_prompt: str, formatted_context: str) -> str:
    """Join an untrusted system prompt and the context block by concatenation.

    No ``.format``, no ``%``, no template engine: braces in either argument
    stay literal text, so no prompt wording can change the control flow here.
    """
    return system_prompt.replace(CONTEXT_PLACEHOLDER, "").rstrip() + "\n\n" + formatted_context


def qa_agent(state: PipelineState) -> dict[str, object]:
    """LangGraph node: retrieve context and generate a grounded answer.

    Returns only the keys this node writes. ``pipeline_log`` holds just the new
    lines, because a reducer concatenates it onto the running log. A failure is
    reported as a failure -- never as an ``"ERROR: ..."`` string in
    ``generated_answer``, which the evaluator used to score as a real answer
    and the UI used to render as one.
    """
    log = ["🔵 QA Agent: Retrieving context for question..."]
    question = state.get("question", "")

    retriever = RAGRetriever(shared_vector_store, k=RETRIEVAL_K)
    # Broad by intent: the boundary around the vector store.
    try:
        # Attributed, so a wrong answer stays traceable to the chunk that caused it.
        retrieved = retriever.retrieve_with_sources(question)
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        log.append(f"❌ QA Agent: Retrieval failed — {reason}")
        return {
            "retrieved_chunks": [],
            "generated_answer": "",
            "qa_status": "failed",
            "pipeline_log": log,
            "error": reason,
        }

    chunks = [chunk.content for chunk in retrieved]
    if not chunks:
        reason = (
            "Retrieval returned no chunks — the document store is empty or "
            "unreachable. Answering with no context would be a guess, not an answer."
        )
        log.append(f"❌ QA Agent: {reason}")
        return {
            "retrieved_chunks": [],
            "generated_answer": "",
            "qa_status": "failed",
            "pipeline_log": log,
            "error": reason,
        }

    log.append(f"✅ QA Agent: Retrieved {len(chunks)} chunks — {describe_sources(retrieved)}")
    prompt = build_prompt(
        state.get("system_prompt") or DEFAULT_SYSTEM_PROMPT,
        retriever.format_context(chunks),
    )

    # Priced from the same kwargs that built the client, so the price can never
    # describe a different model than the one actually called -- re-resolving
    # the role after the call would read the environment a second time.
    client_kwargs = chat_kwargs("qa")
    model = str(client_kwargs["model"])

    # Broad by intent: the boundary around the OpenAI call. Construction is
    # inside the try because a missing API key raises there, and that is a
    # reported failure rather than a 500 out of ``app.invoke``.
    try:
        llm = ChatOpenAI(**client_kwargs)
        response = llm.invoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(content=question),
            ]
        )
    except Exception as exc:
        reason = f"{type(exc).__name__}: {exc}"
        log.append(f"❌ QA Agent: Generation failed — {reason}")
        # The retrieved context is still reported: it is real work, and the
        # router needs it to tell a bad answer apart from broken plumbing.
        return {
            "retrieved_chunks": chunks,
            "generated_answer": "",
            "qa_status": "failed",
            "pipeline_log": log,
            "error": reason,
        }

    answer = response.content if isinstance(response.content, str) else str(response.content)
    log.append(f"✅ QA Agent: Generated answer ({len(answer)} chars)")
    usage = read_usage(response, model)
    if usage is not None:
        log.append(
            f"💰 QA Agent: {usage.input_tokens} in / {usage.output_tokens} out "
            f"tokens on {model} — ${usage.cost_usd:.6f}"
        )
    return {
        "retrieved_chunks": chunks,
        "generated_answer": answer,
        "qa_status": "ok",
        "pipeline_log": log,
        "error": None,
        # Spread last and only when usage was reported: a provider that sends no
        # usage metadata must leave the running totals alone rather than
        # overwrite a real measurement from an earlier attempt with zeros.
        **usage_delta(state, usage),
    }
