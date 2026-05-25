"""Retrieval helpers for querying the vector store and formatting context."""

from __future__ import annotations

import logging
from pathlib import Path
import sys
from typing import Optional

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from rag.embedder import VectorStoreManager
from rag.loader import DocumentLoader

logger = logging.getLogger(__name__)

DEFAULT_SYSTEM_PROMPT = """You are a helpful AI assistant. Answer the user's question using ONLY the information provided in the context below. If the answer is not contained in the context, say exactly: "I cannot find this information in the provided documents." Do not make up or infer information not present in the context. Always be concise and accurate.

Context:
{context}"""


class RAGRetriever:
    """Retrieve relevant chunks from a vector store for RAG generation."""

    def __init__(self, vector_store_manager: VectorStoreManager, k: int = 5) -> None:
        """Initialize with a vector store manager and top-k retrieval size."""
        self.vector_store_manager = vector_store_manager
        self.k = k

    def retrieve(self, query: str, filter_metadata: Optional[dict] = None) -> list[str]:
        """Retrieve chunk content strings for a query, optionally metadata-filtered."""
        results = self.vector_store_manager.similarity_search(query, k=self.k)
        if filter_metadata:
            results = [
                doc
                for doc in results
                if all(doc.metadata.get(key) == value for key, value in filter_metadata.items())
            ]

        logger.info("Retrieved %s chunks for query: %s...", len(results), query[:50])
        return [doc.page_content for doc in results]

    def retrieve_with_sources(self, query: str) -> list[dict]:
        """Retrieve chunks with source metadata for citation-aware UI display."""
        results = self.vector_store_manager.similarity_search(query, k=self.k)
        return [
            {
                "content": doc.page_content,
                "source": doc.metadata.get("source_file", doc.metadata.get("source", "unknown")),
                "chunk_id": doc.metadata.get("chunk_id", "unknown"),
            }
            for doc in results
        ]

    def format_context(self, chunks: list[str]) -> str:
        """Format chunk strings into a single prompt-ready context block."""
        joined = "\n\n---\n\n".join(chunks)
        return f"CONTEXT:\n{joined}"


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    base_dir = Path(__file__).resolve().parents[1]
    sample_docs_dir = base_dir / "data" / "sample_docs"
    chroma_dir = base_dir / "chroma_db"

    loader = DocumentLoader()
    chunks = loader.load_and_chunk(str(sample_docs_dir), chunk_size=500)

    manager = VectorStoreManager(
        collection_name="llmops_docs",
        persist_directory=str(chroma_dir),
    )
    if manager.get_collection_size() == 0 and chunks:
        manager.add_documents(chunks)

    retriever = RAGRetriever(vector_store_manager=manager, k=5)
    retrieved_chunks = retriever.retrieve("explain neural networks")
    formatted = retriever.format_context(retrieved_chunks)
    print(formatted)

