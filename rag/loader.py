"""Utilities for loading and chunking local RAG source documents."""

from __future__ import annotations

import logging
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class DocumentLoader:
    """Load text/PDF documents and split them into retrieval chunks."""

    def load_text_files(self, directory_path: str) -> list[Document]:
        """Load all .txt files in a directory as LangChain documents."""
        directory = Path(directory_path)
        if not directory.exists() or not directory.is_dir():
            logger.warning("Directory does not exist: %s", directory_path)
            return []

        documents: list[Document] = []
        for text_path in sorted(directory.glob("*.txt")):
            try:
                loader = TextLoader(str(text_path), encoding="utf-8")
                documents.extend(loader.load())
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                logger.warning("Failed to load text file %s: %s", text_path, exc)
        return documents

    def load_pdfs(self, directory_path: str) -> list[Document]:
        """Load all .pdf files in a directory as LangChain documents."""
        directory = Path(directory_path)
        if not directory.exists() or not directory.is_dir():
            logger.warning("Directory does not exist: %s", directory_path)
            return []

        documents: list[Document] = []
        for pdf_path in sorted(directory.glob("*.pdf")):
            try:
                loader = PyPDFLoader(str(pdf_path))
                documents.extend(loader.load())
            except Exception as exc:  # pragma: no cover - defensive runtime guard
                logger.warning("Failed to load PDF file %s: %s", pdf_path, exc)
        return documents

    def chunk_documents(
        self,
        documents: list[Document],
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ) -> list[Document]:
        """Split documents into chunks and add chunk metadata fields."""
        if not documents:
            return []

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        split_docs = splitter.split_documents(documents)

        chunk_counters: dict[str, int] = {}
        for global_idx, chunk in enumerate(split_docs):
            source_path = str(chunk.metadata.get("source", "unknown"))
            source_file = Path(source_path).name if source_path else "unknown"

            source_chunk_index = chunk_counters.get(source_file, 0)
            chunk_counters[source_file] = source_chunk_index + 1

            chunk.metadata["source_file"] = source_file
            chunk.metadata["chunk_index"] = source_chunk_index
            chunk.metadata["chunk_id"] = f"{source_file}:{global_idx}"

        return split_docs

    def load_and_chunk(
        self,
        directory_path: str,
        chunk_size: int = 500,
    ) -> list[Document]:
        """Load text and PDF files from a directory, then return chunks."""
        directory = Path(directory_path)
        if not directory.exists() or not directory.is_dir():
            logger.warning("Directory does not exist: %s", directory_path)
            return []

        text_docs = self.load_text_files(directory_path)
        pdf_docs = self.load_pdfs(directory_path)
        all_documents = text_docs + pdf_docs
        return self.chunk_documents(all_documents, chunk_size=chunk_size, chunk_overlap=100)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    base_dir = Path(__file__).resolve().parents[1]
    sample_docs_dir = base_dir / "data" / "sample_docs"

    loader = DocumentLoader()
    chunks = loader.load_and_chunk(str(sample_docs_dir), chunk_size=500)
    print(f"Created {len(chunks)} chunks from {sample_docs_dir}")

