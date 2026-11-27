"""Utilities for loading and chunking local RAG source documents.

Reading is done with the standard library and ``pypdf`` directly rather than
through ``langchain_community.document_loaders``. That package warns on import
that it is being sunset, and it is pinned here at 0.4.1 for exactly one
unrelated reason (ragas unconditionally imports its ``vertexai`` module), so
nothing in this project should depend on it for real work. ``Document`` still
comes from ``langchain_core``, which is a stable, supported path.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Final

from langchain_core.documents import Document
from pypdf import PdfReader

from rag.chunking import split_text

logger = logging.getLogger(__name__)

# Every text read below passes this explicitly. Python 3.14 still falls back to
# the locale encoding when ``encoding=`` is omitted (``sys.flags.utf8_mode`` is
# 0; PEP 686 only makes UTF-8 the default in 3.15), so on Windows an implicit
# read decodes as cp1252 and raises UnicodeDecodeError on the first non-ASCII
# byte of a user-supplied document.
TEXT_ENCODING: Final = "utf-8"

# Strict on purpose, rather than ``errors="replace"``. A mangled document still
# embeds and still retrieves, so tolerated bad bytes would surface later as a
# confidently wrong answer; a file that is not UTF-8 is skipped with a log line
# naming it instead.
TEXT_DECODE_ERRORS: Final = "strict"

TEXT_SUFFIX: Final = ".txt"
PDF_SUFFIX: Final = ".pdf"

# The extensions this loader actually reads. ``agents.ingestion_agent`` mirrors
# this tuple for its corpus fingerprint.
SUPPORTED_SUFFIXES: Final = (TEXT_SUFFIX, PDF_SUFFIX)

# Pages are joined with the splitter's highest-priority separator, so a page
# boundary becomes a preferred chunk boundary instead of an arbitrary cut.
PDF_PAGE_SEPARATOR: Final = "\n\n"

# The value every chunk metadata key falls back to, so a chunk is never
# attributed to an empty string that the UI would render as a blank citation.
UNKNOWN_SOURCE: Final = "unknown"


class DocumentLoader:
    """Load text/PDF documents and split them into retrieval chunks."""

    def load_file(self, path: Path) -> Document | None:
        """Load one file as a document, or ``None`` when it cannot be read.

        Incremental re-ingestion replaces one file at a time, so a single-file
        entry point is what lets it avoid re-reading the whole corpus. Failure
        is ``None`` rather than an exception for the same reason the directory
        loaders skip and continue: one unreadable file must not take the rest
        of the corpus down with it.
        """
        suffix = path.suffix.lower()
        if suffix == TEXT_SUFFIX:
            return self._load_text_file(path)
        if suffix == PDF_SUFFIX:
            return self._load_pdf_file(path)

        logger.warning(
            "Skipped %s: %r is not one of %s",
            path,
            suffix,
            ", ".join(SUPPORTED_SUFFIXES),
        )
        return None

    def load_text_files(self, directory_path: str) -> list[Document]:
        """Load all .txt files in a directory as LangChain documents."""
        return self._load_directory(directory_path, TEXT_SUFFIX)

    def load_pdfs(self, directory_path: str) -> list[Document]:
        """Load all .pdf files in a directory as LangChain documents.

        One document per file, with every page's text joined, and ``source``
        set to the same string the old loader recorded so downstream
        ``source_file`` / ``chunk_id`` metadata is unchanged. The per-page
        ``page`` key the old loader emitted has no meaning for a joined
        document and is replaced by ``total_pages``.
        """
        return self._load_directory(directory_path, PDF_SUFFIX)

    def _load_directory(self, directory_path: str, suffix: str) -> list[Document]:
        directory = Path(directory_path)
        if not directory.exists() or not directory.is_dir():
            logger.warning("Directory does not exist: %s", directory_path)
            return []

        loaded = (self.load_file(path) for path in sorted(directory.glob(f"*{suffix}")))
        return [document for document in loaded if document is not None]

    def _load_text_file(self, path: Path) -> Document | None:
        try:
            content = path.read_text(encoding=TEXT_ENCODING, errors=TEXT_DECODE_ERRORS)
        except UnicodeDecodeError as exc:
            logger.warning(
                "Skipped text file %s: not valid UTF-8 (%s) — re-save it as UTF-8",
                path,
                exc,
            )
            return None
        except OSError as exc:  # pragma: no cover - defensive runtime guard
            logger.warning("Failed to load text file %s: %s", path, exc)
            return None

        return Document(page_content=content, metadata={"source": str(path)})

    def _load_pdf_file(self, path: Path) -> Document | None:
        # Broad by intent: pypdf's failure modes on a malformed, truncated
        # or encrypted file are not enumerable, and one unreadable PDF must
        # not take the rest of the corpus down with it.
        try:
            reader = PdfReader(path)
            pages = [page.extract_text().strip() for page in reader.pages]
        except Exception as exc:  # pragma: no cover - defensive runtime guard
            logger.warning("Failed to load PDF file %s: %s", path, exc)
            return None

        content = PDF_PAGE_SEPARATOR.join(page for page in pages if page)
        if not content:
            logger.warning(
                "Skipped PDF file %s: %d page(s) yielded no extractable text "
                "(a scanned PDF needs OCR before ingestion)",
                path,
                len(pages),
            )
            return None

        return Document(
            page_content=content,
            metadata={"source": str(path), "total_pages": len(pages)},
        )

    def chunk_documents(
        self,
        documents: list[Document],
        chunk_size: int = 500,
        chunk_overlap: int = 100,
    ) -> list[Document]:
        """Split documents on authored boundaries and add chunk metadata fields.

        ``chunk_id`` stays ``f"{source_file}:{global_idx}"`` over the chunks
        this call produced, and ``chunk_index`` stays per-source: downstream
        code and the UI's citations read both keys by name.
        """
        if not documents:
            return []

        chunks: list[Document] = []
        chunk_counters: dict[str, int] = {}
        for document in documents:
            source_path = str(document.metadata.get("source", UNKNOWN_SOURCE))
            source_file = Path(source_path).name if source_path else UNKNOWN_SOURCE

            for text in split_text(document.page_content, chunk_size, chunk_overlap):
                source_chunk_index = chunk_counters.get(source_file, 0)
                chunk_counters[source_file] = source_chunk_index + 1

                chunks.append(
                    Document(
                        page_content=text,
                        metadata={
                            **document.metadata,
                            "source_file": source_file,
                            "chunk_index": source_chunk_index,
                            "chunk_id": f"{source_file}:{len(chunks)}",
                        },
                    )
                )
        return chunks

    def load_and_chunk(
        self,
        directory_path: str,
        chunk_size: int = 500,
    ) -> list[Document]:
        """Load text and PDF files from a directory, then return chunks.

        Returns an empty list rather than raising when there is nothing to
        ingest: ``agents.ingestion_agent`` already treats an empty result as an
        ingestion failure and reports it to the caller.
        """
        searched = ", ".join(f"*{suffix}" for suffix in SUPPORTED_SUFFIXES)

        directory = Path(directory_path)
        if not directory.exists() or not directory.is_dir():
            logger.warning(
                "Corpus directory not found: %s — expected a directory holding %s files",
                directory,
                searched,
            )
            return []

        text_docs = self.load_text_files(directory_path)
        pdf_docs = self.load_pdfs(directory_path)
        all_documents = text_docs + pdf_docs
        chunks = self.chunk_documents(all_documents, chunk_size=chunk_size, chunk_overlap=100)

        if not chunks:
            logger.warning(
                "No chunks produced from %s: searched for %s and read %d document(s). "
                "Add documents to that directory, or check the warnings above for "
                "files that failed to decode or parse.",
                directory,
                searched,
                len(all_documents),
            )
        return chunks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    base_dir = Path(__file__).resolve().parents[1]
    sample_docs_dir = base_dir / "data" / "sample_docs"

    loader = DocumentLoader()
    chunks = loader.load_and_chunk(str(sample_docs_dir), chunk_size=500)
    print(f"Created {len(chunks)} chunks from {sample_docs_dir}")
    if chunks:
        print(f"First chunk metadata: {chunks[0].metadata}")
