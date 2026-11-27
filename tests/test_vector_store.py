"""Qdrant round-trip against a throwaway directory, with the real embedder.

Marked ``slow`` because it loads sentence-transformers (~30s cold); run the
rest of the suite with ``-m "not slow"``. Local-mode Qdrant takes an exclusive
lock on its directory, so the store is built once per module, lives in a
``tmp_path_factory`` directory -- never the repository's ``qdrant_db/`` -- and
is closed in teardown. Each test starts by emptying the collection, so the two
tests are order-independent.
"""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from langchain_core.documents import Document

from rag.embedder import VectorStoreManager

BREAD = "Sourdough bread rises slowly because wild yeast ferments the dough."
TAXES = "Capital gains tax is assessed when an appreciated asset is sold."
ENGINES = "A turbocharger forces compressed air into the engine's cylinders."

CORPUS = [
    Document(page_content=BREAD, metadata={"source_file": "baking.txt"}),
    Document(page_content=TAXES, metadata={"source_file": "finance.txt"}),
    Document(page_content=ENGINES, metadata={"source_file": "cars.txt"}),
]

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[VectorStoreManager]:
    directory = tmp_path_factory.mktemp("qdrant_round_trip")
    manager = VectorStoreManager(
        collection_name="round_trip_docs", persist_directory=str(directory)
    )
    try:
        yield manager
    finally:
        manager.close()


def test_documents_round_trip_and_rank_by_meaning(
    store: VectorStoreManager,
) -> None:
    store.clear_collection()

    store.add_documents(CORPUS)
    results = store.similarity_search("how does yeast make bread rise?", k=3)

    assert store.get_collection_size() == 3
    assert len(results) == 3
    assert results[0].page_content == BREAD
    assert "similarity_score" in results[0].metadata
    assert isinstance(results[0].metadata["similarity_score"], float)


def test_clearing_the_collection_empties_it_and_keeps_it_usable(
    store: VectorStoreManager,
) -> None:
    store.clear_collection()
    store.add_documents(CORPUS)

    store.clear_collection()

    assert store.get_collection_size() == 0
    store.add_documents([CORPUS[0]])
    assert store.get_collection_size() == 1
    assert store.similarity_search("bread", k=1)[0].page_content == BREAD
