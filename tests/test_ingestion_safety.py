"""An ingest that found nothing must not drop the index and claim success.

The real ``agents/ingestion_agent.py`` is executed here from source under a
private module name with a recording vector store injected, because the
production module builds a ``VectorStoreManager`` at module scope -- a model
load plus an exclusive lock on the repository's ``qdrant_db/``. Loading it per
test also resets its module-scope ingest fingerprint.
"""

from __future__ import annotations

import copy
import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path

import pytest

import rag.embedder
from pipeline.state import default_state

INGESTION_SOURCE = Path(__file__).resolve().parents[1] / "agents" / "ingestion_agent.py"

PRIOR_LINE = "PRIOR-LOG-LINE: written by an earlier node"
CORPUS_TEXT = "Qdrant stores 384-dimensional vectors for every chunk."
CHANGED_CORPUS_TEXT = "MiniLM emits L2-normalized embeddings scored by cosine."


@dataclass
class RecordingStore:
    """In-memory stand-in for ``VectorStoreManager``, with call accounting."""

    documents: list[object] = field(default_factory=list)
    add_calls: int = 0
    clear_calls: int = 0
    deleted_sources: list[str] = field(default_factory=list)

    def get_collection_size(self) -> int:
        return len(self.documents)

    def add_documents(self, documents: list[object]) -> None:
        self.add_calls += 1
        self.documents.extend(documents)

    def clear_collection(self) -> None:
        self.clear_calls += 1
        self.documents.clear()

    def delete_by_source_file(self, source_file: str) -> int:
        self.deleted_sources.append(source_file)
        kept = [
            document
            for document in self.documents
            if getattr(document, "metadata", {}).get("source_file") != source_file
        ]
        removed = len(self.documents) - len(kept)
        self.documents[:] = kept
        return removed

    def close(self) -> None:
        return None


@dataclass
class Ingestion:
    """A freshly executed copy of the real module, plus its store."""

    module: object
    store: RecordingStore

    def run(self, state: dict[str, object] | None = None) -> dict[str, object]:
        return self.module.ingestion_agent(default_state() if state is None else state)

    def point_at(self, directory: Path) -> None:
        self.module.CORPUS_DIRECTORY = directory


@pytest.fixture
def ingestion(monkeypatch: pytest.MonkeyPatch) -> Ingestion:
    store = RecordingStore()
    monkeypatch.setattr(rag.embedder, "VectorStoreManager", lambda *args, **kwargs: store)
    spec = importlib.util.spec_from_file_location("_real_ingestion_agent", INGESTION_SOURCE)
    module = importlib.util.module_from_spec(spec)
    # Registered before exec because `from __future__ import annotations` makes
    # every annotation a string, and @dataclass resolves those strings through
    # sys.modules[cls.__module__] -- absent, that lookup returns None and the
    # module raises AttributeError at class-creation time. monkeypatch removes
    # the entry again so each test still gets a freshly executed copy.
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return Ingestion(module=module, store=store)


def _corpus(directory: Path, text: str = CORPUS_TEXT) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "notes.txt").write_text(text, encoding="utf-8")
    return directory


@pytest.mark.parametrize("corpus_name", ["missing", "empty", "unsupported"])
def test_an_unusable_corpus_fails_loudly_and_leaves_the_index_intact(
    ingestion: Ingestion, tmp_path: Path, corpus_name: str
) -> None:
    ingestion.store.documents.extend(f"already-indexed-{index}" for index in range(7))
    corpus = tmp_path / corpus_name
    if corpus_name != "missing":
        corpus.mkdir()
    if corpus_name == "unsupported":
        (corpus / "notes.md").write_text(CORPUS_TEXT, encoding="utf-8")
    ingestion.point_at(corpus)

    delta = ingestion.run()
    log = "\n".join(delta["pipeline_log"])

    assert delta["error"] is not None
    assert delta["documents"] == []
    assert "✅" not in log
    assert "Loaded 0 chunks" not in log
    assert ingestion.store.get_collection_size() == 7
    assert ingestion.store.clear_calls == 0
    assert ingestion.store.add_calls == 0


def test_a_populated_corpus_is_indexed_and_reported_as_success(
    ingestion: Ingestion, tmp_path: Path
) -> None:
    ingestion.point_at(_corpus(tmp_path / "corpus"))

    delta = ingestion.run()

    assert delta["error"] is None
    assert delta["documents"] == [CORPUS_TEXT]
    assert set(delta) == {"documents", "pipeline_log", "error"}
    assert ingestion.store.add_calls == 1
    assert ingestion.store.get_collection_size() == 1
    assert "✅" in "\n".join(delta["pipeline_log"])


def test_an_unchanged_corpus_is_not_re_embedded(ingestion: Ingestion, tmp_path: Path) -> None:
    ingestion.point_at(_corpus(tmp_path / "corpus"))
    ingestion.run()

    delta = ingestion.run()

    assert ingestion.store.add_calls == 1
    assert ingestion.store.clear_calls == 0
    assert set(delta) == {"pipeline_log"}
    assert "⏭️" in "\n".join(delta["pipeline_log"])


def test_a_changed_corpus_is_replaced_rather_than_duplicated(
    ingestion: Ingestion, tmp_path: Path
) -> None:
    corpus = _corpus(tmp_path / "corpus")
    ingestion.point_at(corpus)
    ingestion.run()

    _corpus(corpus, CHANGED_CORPUS_TEXT)
    delta = ingestion.run()

    assert ingestion.store.add_calls == 2
    # Replaced by deleting that one file's chunks, never by dropping the
    # collection: a full clear emptied the index for every concurrent reader
    # for as long as re-embedding the whole corpus took.
    assert ingestion.store.clear_calls == 0
    assert ingestion.store.deleted_sources == ["notes.txt", "notes.txt"]
    assert delta["documents"] == [CHANGED_CORPUS_TEXT]
    assert ingestion.store.get_collection_size() == 1


def test_a_vector_store_failure_is_reported_not_raised(
    ingestion: Ingestion, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ingestion.point_at(_corpus(tmp_path / "corpus"))

    def explode(documents: list[object]) -> None:
        raise RuntimeError("qdrant write rejected")

    monkeypatch.setattr(ingestion.store, "add_documents", explode)
    delta = ingestion.run()

    assert "qdrant write rejected" in str(delta["error"])
    assert delta["documents"] == []
    assert "✅" not in "\n".join(delta["pipeline_log"])


def test_ingestion_leaves_its_input_state_untouched(ingestion: Ingestion, tmp_path: Path) -> None:
    ingestion.point_at(_corpus(tmp_path / "corpus"))
    state = default_state()
    state["pipeline_log"] = [PRIOR_LINE]
    before = copy.deepcopy(state)

    delta = ingestion.run(state)

    assert state == before
    assert PRIOR_LINE not in delta["pipeline_log"]
