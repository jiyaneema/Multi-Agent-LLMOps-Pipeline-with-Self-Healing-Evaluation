"""Vector store utilities for embedding and retrieval with embedded Qdrant.

Qdrant runs in local (on-disk) mode via ``QdrantClient(path=...)``, so there is
no server, no Docker, and no compiled vector engine to crash. The client holds
an exclusive filesystem lock on its directory, so exactly one client is created
per :class:`VectorStoreManager` instance and reused by every method.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import cast

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.conversions.common_types import PointId
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_PERSIST_DIRECTORY = Path(__file__).resolve().parents[1] / "qdrant_db"

# Left to auto-select, sentence-transformers picks Apple's MPS backend on this
# hardware, and MPS is not thread-safe: ``run_full_evaluation``'s thread pool and
# RAGAS's own ``max_workers`` both drive this one model concurrently, which
# segfaults, hangs, or aborts the interpreter at the Metal layer where Python
# cannot intervene. CPU is also what ships -- ``Dockerfile`` and the torch index
# in ``pyproject.toml`` install the CPU-only build -- so pinning it here makes a
# laptop reproduce production instead of diverging from it.
EMBEDDING_DEVICE_VAR = "EMBEDDING_DEVICE"
DEFAULT_EMBEDDING_DEVICE = "cpu"


def resolve_embedding_device() -> str:
    """Read at call time, so a host with a thread-safe accelerator can opt in."""
    configured = os.getenv(EMBEDDING_DEVICE_VAR, "").strip()
    return configured or DEFAULT_EMBEDDING_DEVICE


# Scroll is paginated. One page covers this corpus several times over, so the
# loop around it is what keeps that a convenience rather than a correctness
# assumption that breaks the day the corpus grows.
SCROLL_PAGE_SIZE = 256

# Written by ``rag.loader.DocumentLoader.chunk_documents``; renaming it there
# silently turns per-file deletion into a no-op that deletes nothing.
SOURCE_FILE_KEY = "source_file"


class LocalSentenceTransformerEmbeddings(Embeddings):
    """Local embedding wrapper backed by sentence-transformers."""

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME) -> None:
        self.model = SentenceTransformer(model_name, device=resolve_embedding_device())

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(texts, convert_to_numpy=True)
        # sentence-transformers ships no type stubs, so ``.tolist()`` is untyped
        # here even though it always yields nested Python floats.
        return cast("list[list[float]]", vectors.tolist())

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(text, convert_to_numpy=True)
        return cast("list[float]", vector.tolist())


class VectorStoreManager:
    """Manage a persistent on-disk Qdrant collection for RAG documents."""

    def __init__(
        self,
        collection_name: str = "llmops_docs",
        persist_directory: str | None = None,
    ) -> None:
        """Initialize the embedding model and create/load the Qdrant collection.

        ``persist_directory`` is always resolved to an absolute path. When it is
        omitted the location is derived from this file rather than the process
        working directory, so launching the app from any folder reuses the same
        store instead of silently creating an empty one.
        """
        self.collection_name = collection_name
        self.persist_directory = str(
            Path(persist_directory).expanduser().resolve()
            if persist_directory is not None
            else DEFAULT_PERSIST_DIRECTORY
        )

        self.embeddings = LocalSentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL_NAME)
        # all-MiniLM-L6-v2 emits 384-dim L2-normalized vectors; probed at runtime
        # so swapping the model does not require editing this module.
        self.vector_size = len(self.embeddings.embed_query("probe"))

        self.client = QdrantClient(path=self.persist_directory)
        self._ensure_collection()

        self.vector_store = QdrantVectorStore(
            client=self.client,
            collection_name=self.collection_name,
            embedding=self.embeddings,
        )

    def _ensure_collection(self) -> None:
        """Create the collection if it does not already exist."""
        if self.client.collection_exists(self.collection_name):
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.vector_size,
                distance=Distance.COSINE,
            ),
        )
        logger.info(
            "Created Qdrant collection %r (size=%s, distance=cosine) at %s",
            self.collection_name,
            self.vector_size,
            self.persist_directory,
        )

    def add_documents(self, documents: list[Document]) -> None:
        """Add LangChain documents to the collection in a single batched write."""
        if not documents:
            logger.info("No documents to add to collection %r", self.collection_name)
            return

        self.vector_store.add_documents(documents)
        logger.info(
            "Added %s documents to collection %r",
            len(documents),
            self.collection_name,
        )

    def similarity_search(self, query: str, k: int = 5) -> list[Document]:
        """Return top-k similar documents with similarity score in metadata."""
        scored_results = self.vector_store.similarity_search_with_score(query, k=k)
        documents: list[Document] = []
        for doc, score in scored_results:
            doc.metadata = {**doc.metadata, "similarity_score": score}
            documents.append(doc)
        return documents

    def iter_chunks(self) -> list[Document]:
        """Return every stored chunk, ordered by source file then chunk index.

        Hybrid retrieval scores the whole corpus lexically, which needs the
        text of every chunk rather than the k the vector search returned.
        Payloads only (``with_vectors=False``): pulling 384 floats per chunk
        back out of storage would cost more than scoring the words.

        The sort is load-bearing. Scroll yields points in point-id order,
        which is UUID order, so two stores holding identical corpora would
        otherwise break Reciprocal Rank Fusion's ties differently.
        """
        content_key = self.vector_store.content_payload_key
        metadata_key = self.vector_store.metadata_payload_key

        documents: list[Document] = []
        offset: PointId | None = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                limit=SCROLL_PAGE_SIZE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload = record.payload or {}
                documents.append(
                    Document(
                        page_content=str(payload.get(content_key, "")),
                        metadata=dict(payload.get(metadata_key) or {}),
                    )
                )
            if offset is None:
                break

        documents.sort(
            key=lambda document: (
                str(document.metadata.get(SOURCE_FILE_KEY, "")),
                int(document.metadata.get("chunk_index", 0)),
            )
        )
        return documents

    def delete_by_source_file(self, source_file: str) -> int:
        """Delete only the chunks that came from one file, and report how many.

        Incremental re-ingestion replaces one file at a time. Dropping the
        whole collection instead -- what ingestion used to do for any single
        edit -- left every concurrent reader with an empty index for as long
        as re-embedding the entire corpus took.
        """
        selector = Filter(
            must=[
                FieldCondition(
                    # ``langchain_qdrant`` nests document metadata one level
                    # down under its own payload key, so an unprefixed path
                    # matches nothing and deletes nothing.
                    key=f"{self.vector_store.metadata_payload_key}.{SOURCE_FILE_KEY}",
                    match=MatchValue(value=source_file),
                )
            ]
        )

        removed = self.client.count(
            collection_name=self.collection_name,
            count_filter=selector,
            exact=True,
        ).count
        if removed:
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=FilterSelector(filter=selector),
            )
        logger.info(
            "Removed %s chunk(s) sourced from %s in collection %r",
            removed,
            source_file,
            self.collection_name,
        )
        return removed

    def get_collection_size(self) -> int:
        """Return the number of stored documents in the collection."""
        return self.client.count(
            collection_name=self.collection_name,
            exact=True,
        ).count

    def clear_collection(self) -> None:
        """Drop and recreate the collection, discarding all stored vectors."""
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        self._ensure_collection()
        logger.info("Cleared Qdrant collection %r", self.collection_name)

    def close(self) -> None:
        """Release the Qdrant client's exclusive lock on the storage directory.

        Local-mode Qdrant keeps the directory locked for the client's lifetime;
        on Windows any later delete or move of that folder fails with
        ``PermissionError [WinError 32]`` until the client is closed.
        """
        self.client.close()
