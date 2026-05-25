"""Ingestion agent for loading and indexing source documents."""

from __future__ import annotations

from pipeline.state import PipelineState
from rag.embedder import VectorStoreManager
from rag.loader import DocumentLoader

# At the top of the file, OUTSIDE the function:
# Created once, shared across all agents and API lifespan.
shared_vector_store = VectorStoreManager()


def ingestion_agent(state: PipelineState) -> PipelineState:
    """Load sample documents, index them in ChromaDB, and update pipeline state."""
    pl = list(state.get("pipeline_log", []))
    pl.append("🔵 Ingestion Agent: Starting document loading...")
    state["pipeline_log"] = pl

    try:
        loader = DocumentLoader()
        chunks = loader.load_and_chunk("data/sample_docs/", chunk_size=500)

        shared_vector_store.clear_collection()
        added_count = shared_vector_store.add_documents(chunks)

        state["documents"] = [chunk.page_content for chunk in chunks]
        pl = list(state.get("pipeline_log", []))
        pl.append(f"✅ Ingestion Agent: Loaded {added_count} chunks into ChromaDB")
        state["pipeline_log"] = pl
    except Exception as exc:  # pragma: no cover - runtime safety
        state["documents"] = []
        pl = list(state.get("pipeline_log", []))
        pl.append(f"❌ Ingestion Agent: Failed to load documents - {exc}")
        state["pipeline_log"] = pl

    return state
