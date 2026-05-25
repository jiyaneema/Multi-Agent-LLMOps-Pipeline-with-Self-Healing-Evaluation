"""Vector store utilities for embedding and retrieval with ChromaDB."""

from __future__ import annotations

from pathlib import Path
import sys

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from rag.loader import DocumentLoader


class LocalSentenceTransformerEmbeddings(Embeddings):
    """Local embedding wrapper backed by sentence-transformers."""

    def __init__(self, model_name: str) -> None:
        self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, convert_to_numpy=True)
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(text, convert_to_numpy=True)
        return vector.tolist()


class VectorStoreManager:
    """Manage a persistent Chroma vector store for RAG documents."""

    def __init__(
        self,
        collection_name: str = "llmops_docs",
        persist_directory: str = "./chroma_db",
    ) -> None:
        """Initialize embedding model and create/load persistent Chroma collection."""
        self.collection_name = collection_name
        self.persist_directory = persist_directory

        self.embeddings = LocalSentenceTransformerEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vector_store = Chroma(
            collection_name=self.collection_name,
            embedding_function=self.embeddings,
            persist_directory=self.persist_directory,
        )

    def add_documents(self, documents: list[Document]) -> int:
        """Add LangChain documents to the collection and return count added."""
        if not documents:
            return 0

        added_count = 0
        for idx, doc in enumerate(documents, start=1):
            self.vector_store.add_documents([doc])
            added_count += 1
            if idx % 10 == 0:
                print(f"Added {idx} documents...")

        return added_count

    def similarity_search(self, query: str, k: int = 5) -> list[Document]:
        """Return top-k similar documents with similarity score in metadata."""
        scored_results = self.vector_store.similarity_search_with_score(query, k=k)
        documents: list[Document] = []
        for doc, score in scored_results:
            doc.metadata = {**doc.metadata, "similarity_score": score}
            documents.append(doc)
        return documents

    def get_collection_size(self) -> int:
        """Return the number of stored documents in the collection."""
        return self.vector_store._collection.count()

    def clear_collection(self) -> None:
        """Delete all documents from the current collection."""
        all_items = self.vector_store._collection.get(include=[])
        ids = all_items.get("ids", [])
        if ids:
            self.vector_store._collection.delete(ids=ids)


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parents[1]
    sample_docs_path = base_dir / "data" / "sample_docs"
    chroma_path = base_dir / "chroma_db"

    loader = DocumentLoader()
    chunks = loader.load_and_chunk(str(sample_docs_path), chunk_size=500)
    print(f"Loaded and chunked {len(chunks)} documents.")

    manager = VectorStoreManager(
        collection_name="llmops_docs",
        persist_directory=str(chroma_path),
    )
    manager.clear_collection()
    added = manager.add_documents(chunks)
    print(f"Added {added} chunks to collection.")
    print(f"Collection size: {manager.get_collection_size()}")

    query = "what is machine learning"
    results = manager.similarity_search(query, k=3)
    print(f"\nTop 3 results for query: '{query}'")
    for i, result in enumerate(results, start=1):
        preview = result.page_content[:200].replace("\n", " ")
        score = result.metadata.get("similarity_score")
        print(f"{i}. score={score} | source={result.metadata.get('source_file')}")
        print(f"   {preview}...")

