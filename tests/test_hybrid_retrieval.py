"""Dense top-k alone cannot retrieve a chunk it ranked outside k.

MiniLM scores topic similarity, so a question anchored on one rare term
competes on topic alone and the chunk that literally answers it can place
below five vaguer neighbours. The dense ranking in these tests is fixed by
hand for exactly that reason: it is the ranking a cosine search produced,
held still so the assertions measure what fusion adds rather than what the
embedding model happened to do that day.

Nothing here loads a model or reaches the network. The cross-encoder path is
asserted through its seam, never by constructing one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
from langchain_core.documents import Document

from rag import retriever as retriever_module
from rag.lexical import BM25Index, reciprocal_rank_fusion, tokenize
from rag.retriever import (
    RERANK_MODEL_ENV,
    RAGRetriever,
    RetrievedChunk,
    describe_sources,
    rerank_model_name,
)

CORPUS: dict[str, str] = {
    "pipeline.txt:0": "The pipeline evaluates every generated answer before it is returned to a user.",
    "pipeline.txt:1": "Evaluation produces three scores and a pass or fail verdict for the run.",
    "pipeline.txt:2": "A failed verdict sends the system prompt to the healer agent for one rewrite.",
    "tuning.txt:0": "Hyperparameter search with Optuna sweeps learning rates across many trials.",
    "tuning.txt:1": "The orchestrator records every trial so a sweep can be resumed after a crash.",
    "serving.txt:0": "Serving a model behind an HTTP endpoint needs request batching to stay cheap.",
}

# A cosine ranking that puts the three on-topic pipeline chunks first and never
# reaches the one chunk naming Optuna.
DENSE_ORDER = (
    "pipeline.txt:0",
    "pipeline.txt:1",
    "pipeline.txt:2",
    "serving.txt:0",
    "tuning.txt:1",
)

LEXICAL_ONLY_QUERY = "Which tool runs the Optuna hyperparameter sweep?"
LEXICAL_ONLY_CHUNK = "tuning.txt:0"


def _document(chunk_id: str, similarity_score: float | None = None) -> Document:
    source_file, chunk_index = chunk_id.split(":")
    metadata: dict[str, object] = {
        "chunk_id": chunk_id,
        "source_file": source_file,
        "chunk_index": int(chunk_index),
        "source": f"/corpus/{source_file}",
    }
    if similarity_score is not None:
        metadata["similarity_score"] = similarity_score
    return Document(page_content=CORPUS[chunk_id], metadata=metadata)


@dataclass
class StubStore:
    """A store whose dense ranking is fixed, so fusion is what is measured."""

    dense_order: tuple[str, ...] = DENSE_ORDER
    search_depths: list[int] = field(default_factory=list)

    def similarity_search(self, query: str, k: int = 5) -> list[Document]:
        del query
        self.search_depths.append(k)
        return [
            _document(chunk_id, similarity_score=0.90 - 0.05 * rank)
            for rank, chunk_id in enumerate(self.dense_order[:k])
        ]

    def iter_chunks(self) -> list[Document]:
        return [_document(chunk_id) for chunk_id in CORPUS]


@dataclass
class RerankRecorder:
    """Stands in for the cross-encoder so no model is ever constructed."""

    model_names: list[str] = field(default_factory=list)

    def order(self, query: str, documents: list[Document], model_name: str) -> list[Document]:
        del query
        self.model_names.append(model_name)
        return list(reversed(documents))


def _chunk_ids(chunks: list[RetrievedChunk]) -> list[str]:
    return [chunk.chunk_id for chunk in chunks]


@pytest.fixture(autouse=True)
def _reranking_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts with reranking off, whatever the developer exported."""
    monkeypatch.delenv(RERANK_MODEL_ENV, raising=False)


def test_a_lexically_exact_chunk_the_dense_ranking_missed_is_retrieved() -> None:
    retrieved = RAGRetriever(StubStore(), k=3).retrieve_with_sources(LEXICAL_ONLY_QUERY)

    # The premise: dense top-3 does not contain it, so this cannot pass by luck.
    assert LEXICAL_ONLY_CHUNK not in DENSE_ORDER[:3]
    assert LEXICAL_ONLY_CHUNK in _chunk_ids(retrieved)


def test_both_legs_look_deeper_than_k_so_fusion_has_something_to_promote() -> None:
    store = StubStore()

    RAGRetriever(store, k=3).retrieve_with_sources(LEXICAL_ONLY_QUERY)

    assert store.search_depths == [3 * retriever_module.CANDIDATE_MULTIPLIER]


def test_fusion_returns_exactly_k_chunks() -> None:
    retrieved = RAGRetriever(StubStore(), k=2).retrieve_with_sources(LEXICAL_ONLY_QUERY)

    assert len(retrieved) == 2


def test_the_fused_order_is_identical_across_repeated_runs() -> None:
    store = StubStore()
    retriever = RAGRetriever(store, k=4)

    first = _chunk_ids(retriever.retrieve_with_sources(LEXICAL_ONLY_QUERY))
    second = _chunk_ids(RAGRetriever(StubStore(), k=4).retrieve_with_sources(LEXICAL_ONLY_QUERY))

    assert first == second
    assert len(set(first)) == len(first)


def test_a_query_sharing_no_term_with_the_corpus_leaves_the_dense_order_intact() -> None:
    retrieved = RAGRetriever(StubStore(), k=3).retrieve_with_sources("zxqv wombat telemetry")

    assert _chunk_ids(retrieved) == list(DENSE_ORDER[:3])


def test_a_dense_hit_keeps_its_vector_score_and_its_citation() -> None:
    retrieved = RAGRetriever(StubStore(), k=5).retrieve_with_sources(LEXICAL_ONLY_QUERY)
    by_id = {chunk.chunk_id: chunk for chunk in retrieved}

    assert by_id["pipeline.txt:0"].similarity_score == pytest.approx(0.90)
    assert by_id["pipeline.txt:0"].source == "pipeline.txt"
    assert by_id["pipeline.txt:0"].content == CORPUS["pipeline.txt:0"]


def test_a_lexical_only_hit_reports_no_vector_score_rather_than_zero() -> None:
    retrieved = RAGRetriever(StubStore(), k=5).retrieve_with_sources(LEXICAL_ONLY_QUERY)
    by_id = {chunk.chunk_id: chunk for chunk in retrieved}

    assert by_id[LEXICAL_ONLY_CHUNK].similarity_score is None


def test_a_chunk_with_no_metadata_at_all_is_attributed_as_unknown() -> None:
    @dataclass
    class BareStore:
        def similarity_search(self, query: str, k: int = 5) -> list[Document]:
            del query, k
            return [Document(page_content="A bare chunk with no metadata.")]

        def iter_chunks(self) -> list[Document]:
            return [Document(page_content="A bare chunk with no metadata.")]

    retrieved = RAGRetriever(BareStore(), k=1).retrieve_with_sources("bare chunk")

    assert retrieved[0].source == "unknown"
    assert retrieved[0].chunk_id == "unknown"
    assert retrieved[0].similarity_score is None


def test_describe_sources_names_each_chunk_and_its_score() -> None:
    line = describe_sources(
        [
            RetrievedChunk(content="x", source="a.txt", chunk_id="a.txt:1", similarity_score=0.734),
            RetrievedChunk(content="y", source="b.txt", chunk_id="b.txt:4", similarity_score=None),
        ]
    )

    assert line == "a.txt:1 (0.73), b.txt:4"


def test_retrieve_still_returns_plain_strings() -> None:
    chunks = RAGRetriever(StubStore(), k=3).retrieve(LEXICAL_ONLY_QUERY)

    assert chunks == [chunk for chunk in chunks if isinstance(chunk, str)]
    assert CORPUS[LEXICAL_ONLY_CHUNK] in chunks


def test_retrieve_honours_a_metadata_filter() -> None:
    retriever = RAGRetriever(StubStore(), k=5)

    unfiltered = retriever.retrieve(LEXICAL_ONLY_QUERY)
    filtered = retriever.retrieve(LEXICAL_ONLY_QUERY, filter_metadata={"source_file": "tuning.txt"})

    tuning = {CORPUS["tuning.txt:0"], CORPUS["tuning.txt:1"]}
    assert filtered
    assert set(filtered) <= tuning
    assert set(unfiltered) - tuning


def test_reranking_is_off_when_no_model_is_named() -> None:
    assert rerank_model_name() is None


@pytest.mark.parametrize("value", ["", "   "])
def test_an_empty_model_name_leaves_reranking_off(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(RERANK_MODEL_ENV, value)

    assert rerank_model_name() is None


def test_the_default_path_never_reaches_the_cross_encoder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(query: str, documents: list[Document], model_name: str) -> list[Document]:
        raise AssertionError("a test must never download or construct a cross-encoder")

    monkeypatch.setattr(retriever_module, "_cross_encoder_order", forbidden)

    assert RAGRetriever(StubStore(), k=3).retrieve_with_sources(LEXICAL_ONLY_QUERY)


def test_naming_a_model_routes_the_fused_candidates_through_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorder = RerankRecorder()
    monkeypatch.setenv(RERANK_MODEL_ENV, "cross-encoder/ms-marco-MiniLM-L-6-v2")
    monkeypatch.setattr(retriever_module, "_cross_encoder_order", recorder.order)

    fused = _chunk_ids(RAGRetriever(StubStore(), k=6).retrieve_with_sources(LEXICAL_ONLY_QUERY))
    monkeypatch.setattr(retriever_module, "_cross_encoder_order", lambda *args: args[1])
    unranked = _chunk_ids(RAGRetriever(StubStore(), k=6).retrieve_with_sources(LEXICAL_ONLY_QUERY))

    assert recorder.model_names == ["cross-encoder/ms-marco-MiniLM-L-6-v2"]
    assert fused == list(reversed(unranked))


def test_tokenize_keeps_alphanumerics_and_drops_punctuation() -> None:
    assert tokenize("Optuna's HTTP/2 sweep, v1.5!") == [
        "optuna",
        "s",
        "http",
        "2",
        "sweep",
        "v1",
        "5",
    ]


def test_bm25_ignores_a_term_carried_by_most_of_the_corpus() -> None:
    index = BM25Index.from_texts(["the cat", "the dog", "the bird", "the fish rare"])

    assert index.scores("the") == {}
    assert list(index.scores("rare")) == [3]


def test_bm25_over_an_empty_corpus_scores_nothing() -> None:
    assert BM25Index.from_texts([]).scores("anything") == {}
    assert BM25Index.from_texts([]).ranking("anything", 5) == []


def test_rrf_prefers_a_chunk_both_rankings_found_over_either_ones_favourite() -> None:
    fused = reciprocal_rank_fusion([["dense_only", "shared"], ["lexical_only", "shared"]])

    assert fused == ["shared", "dense_only", "lexical_only"]


def test_rrf_breaks_ties_on_first_appearance_not_hash_order() -> None:
    first = reciprocal_rank_fusion([["x", "y"], ["x", "y"]])
    second = reciprocal_rank_fusion([["y", "x"], ["y", "x"]])

    assert first == ["x", "y"]
    assert second == ["y", "x"]
