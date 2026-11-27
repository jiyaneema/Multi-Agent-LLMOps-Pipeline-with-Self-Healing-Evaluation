"""Editing one file must re-embed one file, not drop and rebuild the corpus.

The agent used to hold a single digest of the whole corpus, so it could tell
*that* something moved but never *which* file. Any one-character edit therefore
called ``clear_collection()`` and re-embedded every document, which left every
concurrent reader -- the FastAPI threadpool, each Streamlit script thread --
querying an empty index for the duration.

Like ``test_ingestion_safety``, the real module is executed from source under a
private name with a recording store injected, because the production module
builds a ``VectorStoreManager`` at module scope: a model load plus an exclusive
lock on the repository's ``qdrant_db/``. Loading it per test also resets its
module-scope fingerprints.
"""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from langchain_core.documents import Document

import rag.embedder
from pipeline.state import default_state

INGESTION_SOURCE = Path(__file__).resolve().parents[1] / "agents" / "ingestion_agent.py"

# Distinct vocabulary per file, so an assertion can name which file's chunks
# are in the index without depending on chunk ordering.
ALPHA_TEXT = "Alpha discusses sourdough fermentation and the behaviour of wild yeast."
BETA_TEXT = "Beta discusses turbochargers and the compressed air they force into cylinders."
GAMMA_TEXT = "Gamma discusses capital gains tax assessed when an appreciated asset is sold."
ALPHA_REWRITTEN = "Alpha now discusses rye starters, hydration ratios and a much longer bake."


@dataclass
class RecordingStore:
    """In-memory ``VectorStoreManager`` that records every write it was asked for."""

    documents: list[Document] = field(default_factory=list)
    added_sources: list[str] = field(default_factory=list)
    deleted_sources: list[str] = field(default_factory=list)
    clear_calls: int = 0

    def get_collection_size(self) -> int:
        return len(self.documents)

    def add_documents(self, documents: list[Document]) -> None:
        self.added_sources.extend(
            sorted({str(document.metadata["source_file"]) for document in documents})
        )
        self.documents.extend(documents)

    def delete_by_source_file(self, source_file: str) -> int:
        self.deleted_sources.append(source_file)
        kept = [
            document
            for document in self.documents
            if document.metadata.get("source_file") != source_file
        ]
        removed = len(self.documents) - len(kept)
        self.documents[:] = kept
        return removed

    def clear_collection(self) -> None:
        self.clear_calls += 1
        self.documents.clear()

    def close(self) -> None:
        return None

    def indexed_sources(self) -> set[str]:
        return {str(document.metadata["source_file"]) for document in self.documents}

    def text_of(self, source_file: str) -> str:
        return " ".join(
            document.page_content
            for document in self.documents
            if document.metadata.get("source_file") == source_file
        )


@dataclass
class Ingestion:
    """A freshly executed copy of the real module, plus its store."""

    module: object
    store: RecordingStore

    def run(self) -> dict[str, object]:
        return self.module.ingestion_agent(default_state())

    def point_at(self, directory: Path) -> None:
        self.module.CORPUS_DIRECTORY = directory


@pytest.fixture
def ingestion(monkeypatch: pytest.MonkeyPatch) -> Ingestion:
    store = RecordingStore()
    monkeypatch.setattr(rag.embedder, "VectorStoreManager", lambda *args, **kwargs: store)
    spec = importlib.util.spec_from_file_location("_incremental_ingestion_agent", INGESTION_SOURCE)
    module = importlib.util.module_from_spec(spec)
    # Registered before exec because `from __future__ import annotations` makes
    # every annotation a string, and @dataclass resolves those strings through
    # sys.modules[cls.__module__]; absent, that lookup returns None and class
    # creation fails inside dataclasses.py with no visible cause.
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return Ingestion(module=module, store=store)


def _corpus(directory: Path) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "alpha.txt").write_text(ALPHA_TEXT, encoding="utf-8")
    (directory / "beta.txt").write_text(BETA_TEXT, encoding="utf-8")
    (directory / "gamma.txt").write_text(GAMMA_TEXT, encoding="utf-8")
    return directory


@pytest.fixture
def seeded(ingestion: Ingestion, tmp_path: Path) -> Ingestion:
    """An ingestion whose first full pass has already happened."""
    ingestion.point_at(_corpus(tmp_path / "corpus"))
    ingestion.run()
    ingestion.store.added_sources.clear()
    ingestion.store.deleted_sources.clear()
    return ingestion


def test_the_first_pass_embeds_every_file(ingestion: Ingestion, tmp_path: Path) -> None:
    ingestion.point_at(_corpus(tmp_path / "corpus"))

    delta = ingestion.run()

    assert delta["error"] is None
    assert ingestion.store.added_sources == ["alpha.txt", "beta.txt", "gamma.txt"]
    assert ingestion.store.indexed_sources() == {"alpha.txt", "beta.txt", "gamma.txt"}


def test_editing_one_file_re_embeds_only_that_file(seeded: Ingestion, tmp_path: Path) -> None:
    (tmp_path / "corpus" / "alpha.txt").write_text(ALPHA_REWRITTEN, encoding="utf-8")

    delta = seeded.run()

    assert seeded.store.added_sources == ["alpha.txt"]
    assert seeded.store.deleted_sources == ["alpha.txt"]
    assert seeded.store.clear_calls == 0
    assert delta["documents"] == [ALPHA_REWRITTEN]
    assert "rye starters" in seeded.store.text_of("alpha.txt")
    assert seeded.store.text_of("beta.txt") == BETA_TEXT
    assert seeded.store.text_of("gamma.txt") == GAMMA_TEXT


def test_editing_one_file_does_not_duplicate_its_chunks(seeded: Ingestion, tmp_path: Path) -> None:
    before = seeded.store.get_collection_size()

    (tmp_path / "corpus" / "alpha.txt").write_text(ALPHA_REWRITTEN, encoding="utf-8")
    seeded.run()

    assert seeded.store.get_collection_size() == before
    assert ALPHA_TEXT not in seeded.store.text_of("alpha.txt")


def test_deleting_a_file_removes_exactly_its_chunks(seeded: Ingestion, tmp_path: Path) -> None:
    (tmp_path / "corpus" / "beta.txt").unlink()

    delta = seeded.run()

    assert seeded.store.deleted_sources == ["beta.txt"]
    assert seeded.store.added_sources == []
    assert seeded.store.clear_calls == 0
    assert seeded.store.indexed_sources() == {"alpha.txt", "gamma.txt"}
    assert delta["error"] is None
    assert delta["documents"] == []


def test_adding_a_file_leaves_the_others_untouched(seeded: Ingestion, tmp_path: Path) -> None:
    (tmp_path / "corpus" / "delta.txt").write_text(
        "Delta discusses the Maillard reaction in roasted coffee beans.", encoding="utf-8"
    )

    seeded.run()

    assert seeded.store.added_sources == ["delta.txt"]
    assert seeded.store.deleted_sources == ["delta.txt"]
    assert seeded.store.text_of("alpha.txt") == ALPHA_TEXT


def test_an_unchanged_corpus_touches_the_store_not_at_all(seeded: Ingestion) -> None:
    delta = seeded.run()

    assert seeded.store.added_sources == []
    assert seeded.store.deleted_sources == []
    assert seeded.store.clear_calls == 0
    assert set(delta) == {"pipeline_log"}
    assert "⏭️" in "\n".join(delta["pipeline_log"])


def test_a_renamed_file_is_added_and_its_old_name_dropped(
    seeded: Ingestion, tmp_path: Path
) -> None:
    corpus = tmp_path / "corpus"
    (corpus / "gamma.txt").rename(corpus / "gamma_renamed.txt")

    seeded.run()

    assert seeded.store.deleted_sources == ["gamma.txt", "gamma_renamed.txt"]
    assert seeded.store.added_sources == ["gamma_renamed.txt"]
    assert seeded.store.indexed_sources() == {"alpha.txt", "beta.txt", "gamma_renamed.txt"}


def test_an_externally_emptied_index_is_refilled_rather_than_reported_unchanged(
    seeded: Ingestion,
) -> None:
    seeded.store.clear_collection()
    seeded.store.clear_calls = 0

    seeded.run()

    assert seeded.store.added_sources == ["alpha.txt", "beta.txt", "gamma.txt"]
    assert seeded.store.indexed_sources() == {"alpha.txt", "beta.txt", "gamma.txt"}


def test_a_restarted_process_replaces_rather_than_duplicates(
    ingestion: Ingestion, tmp_path: Path
) -> None:
    corpus = _corpus(tmp_path / "corpus")
    ingestion.point_at(corpus)
    ingestion.run()
    already_indexed = ingestion.store.get_collection_size()

    # A second module instance has no fingerprints but shares the store, which
    # is exactly the state after a process restart.
    restarted = Ingestion(module=_reload(ingestion), store=ingestion.store)
    restarted.point_at(corpus)
    restarted.run()

    assert restarted.store.get_collection_size() == already_indexed
    assert restarted.store.deleted_sources[-3:] == ["alpha.txt", "beta.txt", "gamma.txt"]


def test_a_file_that_cannot_be_decoded_is_skipped_without_failing_the_rest(
    ingestion: Ingestion, tmp_path: Path
) -> None:
    corpus = _corpus(tmp_path / "corpus")
    (corpus / "broken.txt").write_bytes(b"\xff\xfe not utf-8 at all")
    ingestion.point_at(corpus)

    delta = ingestion.run()

    assert delta["error"] is None
    assert "broken.txt" not in ingestion.store.indexed_sources()
    assert ingestion.store.indexed_sources() == {"alpha.txt", "beta.txt", "gamma.txt"}


def test_a_corpus_of_only_undecodable_files_is_an_ingestion_failure(
    ingestion: Ingestion, tmp_path: Path
) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "broken.txt").write_bytes(b"\xff\xfe not utf-8 at all")
    ingestion.point_at(corpus)

    delta = ingestion.run()

    assert delta["error"] is not None
    assert delta["documents"] == []
    assert "✅" not in "\n".join(delta["pipeline_log"])


def _reload(ingestion: Ingestion) -> object:
    spec = importlib.util.spec_from_file_location("_restarted_ingestion_agent", INGESTION_SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[spec.name]
    return module
