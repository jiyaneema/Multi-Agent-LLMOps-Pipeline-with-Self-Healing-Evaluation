"""Ingestion agent that keeps the index in step with the corpus, incrementally.

Ingestion is idempotent and serialized: a file is embedded on the first request
that sees it and skipped afterwards unless that file on disk actually changed.
Fingerprints are kept per file rather than as one digest of the whole corpus,
because a single digest cannot say *which* file moved -- so editing one
sentence used to drop the entire collection and re-embed every document, which
left every concurrent reader with an empty index for the duration.

Serialization matters because the collection is a single process-wide resource
and several threads reach it concurrently -- the FastAPI batch endpoint runs its
sync handlers in a threadpool, and Streamlit gives every browser tab its own
script thread.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from pipeline.state import PipelineState
from rag.embedder import VectorStoreManager
from rag.loader import DocumentLoader

# Created once, shared across all agents and the API lifespan. ``qa_agent``
# imports this exact name.
shared_vector_store = VectorStoreManager()

# Anchored to the repository instead of the process working directory, so the
# corpus is found whether the app is launched from the repo root, from
# ``frontend/``, or by a supervisor with an unrelated CWD.
CORPUS_DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "sample_docs"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

# Mirrors the extensions ``DocumentLoader`` actually reads.
SUPPORTED_SUFFIXES = (".txt", ".pdf")

# One ingest at a time, process-wide, so two concurrent callers cannot both
# decide the collection needs filling and double-index the corpus.
_INGEST_LOCK = threading.Lock()

# File name -> fingerprint of the copy this process has already embedded.
_ingested_fingerprints: dict[str, str] = {}


@dataclass(frozen=True, slots=True)
class _CorpusDelta:
    """Which files the index is out of step with, and the marks to record."""

    changed: tuple[str, ...]
    removed: tuple[str, ...]
    fingerprints: dict[str, str]


def _corpus_fingerprints(directory: Path) -> dict[str, str]:
    """Return one size/mtime fingerprint per ingestible file, keyed by name.

    An empty mapping means there is nothing to ingest.
    """
    if not directory.is_dir():
        return {}

    fingerprints: dict[str, str] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        stats = path.stat()
        fingerprints[path.name] = f"{stats.st_size}:{stats.st_mtime_ns}"
    return fingerprints


def _corpus_delta(directory: Path, indexed: int) -> _CorpusDelta:
    """Compare the corpus on disk against what this process has embedded."""
    fingerprints = _corpus_fingerprints(directory)
    # An externally emptied collection -- a deleted ``qdrant_db/``, a manual
    # clear -- has to be refilled, not reported as unchanged, so every
    # recorded mark is treated as absent while the index reads empty.
    known = _ingested_fingerprints if indexed > 0 else {}

    return _CorpusDelta(
        changed=tuple(name for name, mark in fingerprints.items() if known.get(name) != mark),
        removed=tuple(sorted(set(known) - set(fingerprints))),
        fingerprints=fingerprints,
    )


def _reembed(directory: Path, names: Sequence[str]) -> list[Document]:
    """Replace each named file's chunks in the index, and return what was added.

    Deleting that file's chunks before adding the new ones is what makes a
    changed file a replacement rather than a duplicate, and it is unconditional
    for the same reason: after a process restart the fingerprints are empty
    while the collection is still full, so skipping the delete for a
    "new-looking" file would double the corpus on every restart.
    """
    loader = DocumentLoader()
    added: list[Document] = []
    for name in names:
        shared_vector_store.delete_by_source_file(name)

        document = loader.load_file(directory / name)
        if document is None:
            continue

        chunks = loader.chunk_documents(
            [document],
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
        )
        if not chunks:
            continue

        shared_vector_store.add_documents(chunks)
        added.extend(chunks)
    return added


def ingestion_agent(state: PipelineState) -> dict[str, object]:
    """LangGraph node: bring the index in step with the corpus, and report what changed.

    Returns only the keys this node writes. ``pipeline_log`` holds just the new
    lines, because a reducer concatenates it onto the running log.
    """
    global _ingested_fingerprints

    log = ["🔵 Ingestion Agent: Starting document loading..."]

    with _INGEST_LOCK:
        # Broad by intent: this is the boundary around the filesystem and the
        # vector store, and its job is to turn any failure into a *reported*
        # failure rather than a 500 from ``app.invoke``.
        try:
            indexed = shared_vector_store.get_collection_size()
            delta = _corpus_delta(CORPUS_DIRECTORY, indexed)

            # Zero ingestible files is an ingestion failure: treating it as
            # success produced a cheerful "Loaded 0 chunks" line and left
            # every later retrieval silently empty.
            if not delta.fingerprints:
                reason = (
                    f"No ingestible documents found in {CORPUS_DIRECTORY} "
                    f"(looked for {', '.join(SUPPORTED_SUFFIXES)})"
                )
                log.append(f"❌ Ingestion Agent: {reason}")
                return {"documents": [], "pipeline_log": log, "error": reason}

            if not delta.changed and not delta.removed:
                log.append(
                    "⏭️ Ingestion Agent: Corpus unchanged — skipped re-ingesting, "
                    f"{indexed} chunks already indexed"
                )
                return {"pipeline_log": log}

            for name in delta.removed:
                shared_vector_store.delete_by_source_file(name)

            chunks = _reembed(CORPUS_DIRECTORY, delta.changed)
            remaining = shared_vector_store.get_collection_size()

            # Files exist but none of them yielded a single chunk, and nothing
            # was left over from an earlier pass: the same silent-empty-index
            # failure as an absent corpus, reported the same way and with no
            # fingerprints recorded, so re-saving a file retries it.
            if not chunks and remaining == 0:
                reason = (
                    f"No ingestible content in {CORPUS_DIRECTORY}: "
                    f"{len(delta.fingerprints)} file(s) produced zero chunks"
                )
                log.append(f"❌ Ingestion Agent: {reason}")
                return {"documents": [], "pipeline_log": log, "error": reason}

            # Recorded even for a file that yielded nothing: its mark moves
            # the moment it is re-saved, so the retry is driven by the edit
            # rather than by re-reading an unreadable file on every request.
            _ingested_fingerprints = dict(delta.fingerprints)

            log.append(
                f"✅ Ingestion Agent: Re-embedded {len(delta.changed)} changed file(s) "
                f"into {len(chunks)} chunks, dropped {len(delta.removed)} removed file(s) — "
                f"{remaining} chunks indexed"
            )
            return {
                "documents": [chunk.page_content for chunk in chunks],
                "pipeline_log": log,
                "error": None,
            }
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            log.append(f"❌ Ingestion Agent: Failed to load documents — {reason}")
            return {"documents": [], "pipeline_log": log, "error": reason}
