"""Hybrid retrieval: dense vector search fused with BM25, then reranked.

Dense-only top-k misses the questions that name a term verbatim. MiniLM maps
"what does MLOps monitoring drift mean" and a chunk about model monitoring into
neighbouring regions whether or not the chunk actually contains the word
"drift", so a question anchored on one rare term competes on topic similarity
alone and the chunk that literally answers it can place outside k. BM25 scores
exactly that signal, and Reciprocal Rank Fusion lets either retriever promote a
chunk the other ranked poorly.

Run the demo at the bottom as ``python -m rag.retriever`` from the repository
root. It used to append the repository root to ``sys.path`` at import time so
that ``python rag/retriever.py`` would work; that mutated the import path of
every process that imported this module, including the API and the test suite.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Protocol

from langchain_core.documents import Document

from rag.embedder import VectorStoreManager
from rag.lexical import BM25Index, reciprocal_rank_fusion
from rag.loader import DocumentLoader

logger = logging.getLogger(__name__)

# Named rather than left as a literal inside the prompt because three parties
# must agree on it exactly: the model is told to emit it, the golden set stores
# it as the reference answer for every unanswerable row, and the evaluator reads
# it to decide whether a refusal was correct. A second copy would let the prompt
# be reworded while the grader kept rewarding the old sentence.
REFUSAL_SENTENCE: Final = "I cannot find this information in the provided documents."

DEFAULT_SYSTEM_PROMPT = f"""You are a helpful AI assistant. Answer the user's question using ONLY the information provided in the context below. If the answer is not contained in the context, say exactly: "{REFUSAL_SENTENCE}" Do not make up or infer information not present in the context. Always be concise and accurate.

Context:
{{context}}"""

# How deep each retriever looks before fusion. Fusion can only promote a chunk
# that at least one leg returned, so both legs must look past the final k or a
# lexical-only match has no rank to be promoted from.
CANDIDATE_MULTIPLIER: Final = 4

# Second-stage cross-encoder reranking is opt-in by model name. The model is a
# separate download that must never happen inside a test run or on a cold
# container start, so an unset variable means "the fused order is final".
RERANK_MODEL_ENV: Final = "RAG_RERANK_MODEL"

UNKNOWN_ATTRIBUTION: Final = "unknown"


class ChunkStore(Protocol):
    """The vector-store surface hybrid retrieval needs.

    A Protocol rather than ``VectorStoreManager`` directly because the test
    suite drives this class through offline doubles, and the structural type
    is what states which two methods a double actually has to implement.
    """

    def similarity_search(self, query: str, k: int = 5) -> list[Document]: ...

    def iter_chunks(self) -> list[Document]: ...


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """One retrieved chunk together with the attribution a citation needs."""

    content: str
    source: str
    chunk_id: str
    similarity_score: float | None


def rerank_model_name() -> str | None:
    """Return the configured cross-encoder name, or ``None`` when off."""
    return os.environ.get(RERANK_MODEL_ENV, "").strip() or None


def _cross_encoder_order(query: str, documents: list[Document], model_name: str) -> list[Document]:
    """Reorder candidates by a cross-encoder's query/chunk relevance score."""
    # Imported here, not at module scope: importing CrossEncoder pulls torch in
    # and constructing one downloads weights on first use. The default path and
    # every test must pay neither.
    from sentence_transformers import CrossEncoder  # noqa: PLC0415

    scores = CrossEncoder(model_name).predict([(query, doc.page_content) for doc in documents])
    ordered = sorted(
        range(len(documents)),
        key=lambda position: (-scores[position], position),
    )
    return [documents[position] for position in ordered]


def _attribute(document: Document) -> RetrievedChunk:
    """Read a chunk's citation fields out of the metadata the loader wrote."""
    metadata = document.metadata
    score = metadata.get("similarity_score")
    return RetrievedChunk(
        content=document.page_content,
        source=str(metadata.get("source_file", metadata.get("source", UNKNOWN_ATTRIBUTION))),
        chunk_id=str(metadata.get("chunk_id", UNKNOWN_ATTRIBUTION)),
        # ``None``, not 0.0: a chunk only the lexical leg returned was never
        # scored by the vector search, and 0.0 would read as "measured, and a
        # bad match" in a citation the user is asked to trust.
        similarity_score=float(score) if isinstance(score, int | float) else None,
    )


def describe_sources(chunks: Sequence[RetrievedChunk]) -> str:
    """Render per-chunk attribution as one line for the pipeline log."""
    return ", ".join(
        chunk.chunk_id
        if chunk.similarity_score is None
        else f"{chunk.chunk_id} ({chunk.similarity_score:.2f})"
        for chunk in chunks
    )


class RAGRetriever:
    """Retrieve relevant chunks from a vector store for RAG generation."""

    def __init__(self, vector_store_manager: ChunkStore, k: int = 5) -> None:
        """Initialize with a vector store manager and top-k retrieval size."""
        self.vector_store_manager = vector_store_manager
        self.k = k

    def _ranked(self, query: str) -> list[Document]:
        """Return the top-k chunks for a query, best first."""
        depth = self.k * CANDIDATE_MULTIPLIER
        dense = self.vector_store_manager.similarity_search(query, k=depth)
        corpus = self.vector_store_manager.iter_chunks()

        # The corpus snapshot is rebuilt per query on purpose. Indexing a few
        # dozen short chunks costs microseconds against a multi-second answer
        # call, and a cache would need an invalidation signal that the
        # collection cannot emit -- two different files of equal chunk count
        # leave every cheap staleness check unchanged.
        lexical = BM25Index.from_texts([document.page_content for document in corpus])

        # Content is the fusion key because it is the only identity both legs
        # always carry: Qdrant assigns point ids the lexical snapshot cannot
        # see, and an offline double supplies no metadata at all.
        by_content = {document.page_content: document for document in corpus}
        # Dense results overwrite the snapshot copy: they are the only ones
        # carrying the per-hit ``similarity_score`` that ``rag.embedder`` adds.
        by_content.update({document.page_content: document for document in dense})

        fused = reciprocal_rank_fusion(
            [
                [document.page_content for document in dense],
                [corpus[position].page_content for position in lexical.ranking(query, depth)],
            ]
        )
        candidates = [by_content[content] for content in fused]

        model_name = rerank_model_name()
        if model_name is not None:
            candidates = _cross_encoder_order(query, candidates, model_name)
        return candidates[: self.k]

    def retrieve(self, query: str, filter_metadata: dict[str, object] | None = None) -> list[str]:
        """Retrieve chunk content strings for a query, optionally metadata-filtered."""
        results = self._ranked(query)
        if filter_metadata:
            results = [
                doc
                for doc in results
                if all(doc.metadata.get(key) == value for key, value in filter_metadata.items())
            ]

        logger.info("Retrieved %s chunks for query: %s...", len(results), query[:50])
        return [doc.page_content for doc in results]

    def retrieve_with_sources(self, query: str) -> list[RetrievedChunk]:
        """Retrieve chunks with source metadata for citation-aware UI display."""
        return [_attribute(document) for document in self._ranked(query)]

    def format_context(self, chunks: list[str]) -> str:
        """Format chunk strings into a single prompt-ready context block."""
        joined = "\n\n---\n\n".join(chunks)
        return f"CONTEXT:\n{joined}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    base_dir = Path(__file__).resolve().parents[1]
    sample_docs_dir = base_dir / "data" / "sample_docs"

    loader = DocumentLoader()
    chunks = loader.load_and_chunk(str(sample_docs_dir), chunk_size=500)

    # persist_directory is omitted deliberately: the manager anchors its own path.
    manager = VectorStoreManager(collection_name="llmops_docs")
    try:
        if manager.get_collection_size() == 0 and chunks:
            manager.add_documents(chunks)

        retriever = RAGRetriever(vector_store_manager=manager, k=5)
        retrieved = retriever.retrieve_with_sources("explain neural networks")
        print(describe_sources(retrieved))
        print(retriever.format_context([chunk.content for chunk in retrieved]))
    finally:
        # Local-mode Qdrant keeps an exclusive lock on its directory for the
        # client's lifetime, so releasing it is what lets the folder be removed.
        manager.close()
