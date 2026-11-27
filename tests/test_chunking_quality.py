"""A chunk that starts mid-clause answers no question and poisons the judge.

Fixed-width splitting cut sentences wherever the 500th character happened to
fall. The embedding of half a sentence sits between the meanings of both
halves, so it matches neither question well, and the fragment that does surface
reads as a non-sequitur to the RAGAS context-precision judge. Every test here
pins one half of the replacement: boundaries land only where the author put
one, and the metadata contract downstream code reads by name is unchanged.

Sentence boundaries are detected here with the test's own regex rather than the
splitter's, so a bug in the splitter's own notion of a sentence cannot make
these assertions agree with it.
"""

from __future__ import annotations

import re
from itertools import pairwise
from pathlib import Path

import pytest
from langchain_core.documents import Document

from rag.chunking import split_text
from rag.loader import DocumentLoader

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

TERMINATORS = ".!?\"')]"

# Each paragraph is deliberately longer than the 300-character budget these
# tests use. A paragraph that already fits is split by any implementation at
# the blank line, so a short fixture would pass against the fixed-width
# splitter this module replaced and prove nothing.
PARAGRAPHS = [
    "Retrieval augmented generation grounds an answer in retrieved text. "
    "The retriever picks the passages and the model is instructed to use only those. "
    "A passage that is half a sentence grounds nothing at all, because the reader "
    "cannot tell which claim the fragment was making. "
    "Grounding is therefore a property of the chunk boundary, not of the model.",
    "Embeddings place similar text near each other in a high dimensional space. "
    "Cosine distance then ranks the candidate passages for one question. "
    "Truncating a clause moves its vector somewhere between two unrelated meanings, "
    "so the fragment ranks highly for neither of them. "
    "That is why a boundary is chosen before a budget is enforced.",
    "Evaluation closes the loop on any retrieval change in this pipeline. "
    "Faithfulness asks whether the generated answer follows from the supplied context. "
    "Context precision asks whether the retrieved passages were worth sending at all. "
    "A corpus of mangled fragments depresses the second score without touching the first. "
    "Measuring both is what distinguishes a retrieval defect from a generation defect.",
]
PROSE = "\n\n".join(PARAGRAPHS)

CORPUS_DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "sample_docs"

SHORT_FACTS = " ".join(f"Fact number {number} is recorded here." for number in range(1, 13))

LONG_WORD = "supercalibrated" * 60


def _sentences(text: str) -> list[str]:
    return [part for part in _SENTENCE_SPLIT.split(text.strip()) if part]


def _chunk(text: str, source: str = "notes.txt", **metadata: object) -> list[Document]:
    document = Document(page_content=text, metadata={"source": f"/corpus/{source}", **metadata})
    return DocumentLoader().chunk_documents([document], chunk_size=300, chunk_overlap=100)


def test_no_chunk_ends_in_the_middle_of_a_sentence() -> None:
    chunks = split_text(PROSE, 300, 100)

    assert len(chunks) > 1
    assert [chunk for chunk in chunks if chunk[-1] not in TERMINATORS] == []


def test_no_chunk_starts_in_the_middle_of_a_sentence() -> None:
    chunks = split_text(PROSE, 300, 100)

    starts = [chunk[0] for chunk in chunks]
    assert starts == [character for character in starts if character.isupper()]


def test_every_sentence_of_the_source_survives_intact_in_some_chunk() -> None:
    chunks = split_text(PROSE, 300, 100)

    emitted = {sentence for chunk in chunks for sentence in _sentences(chunk)}
    for paragraph in PARAGRAPHS:
        for sentence in _sentences(paragraph):
            assert sentence in emitted


def test_no_chunk_exceeds_the_character_budget() -> None:
    chunks = split_text(PROSE, 300, 100)

    assert max(len(chunk) for chunk in chunks) <= 300


def test_overlap_repeats_a_whole_trailing_sentence_not_a_character_window() -> None:
    chunks = split_text(SHORT_FACTS, 120, 40)

    assert len(chunks) > 2
    for earlier, later in pairwise(chunks):
        assert _sentences(earlier)[-1] == _sentences(later)[0]


def test_a_paragraph_over_budget_is_cut_between_its_sentences() -> None:
    sentences = [f"Sentence {number} carries its own complete thought." for number in range(1, 9)]
    chunks = split_text(" ".join(sentences), 150, 0)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk[-1] == "."


def test_a_single_sentence_over_budget_falls_back_to_a_hard_character_cut() -> None:
    chunks = split_text(f"{LONG_WORD}.", 200, 50)

    assert len(chunks) > 1
    assert max(len(chunk) for chunk in chunks) <= 200
    assert "".join(chunks).replace(" ", "") == f"{LONG_WORD}."


def test_a_heading_opens_a_chunk_instead_of_being_orphaned_at_the_end() -> None:
    text = f"{PARAGRAPHS[0]}\n# Scoring\n{PARAGRAPHS[1]}"

    chunks = split_text(text, 200, 0)
    heading_chunks = [chunk for chunk in chunks if "# Scoring" in chunk]

    assert len(heading_chunks) == 1
    assert heading_chunks[0].startswith("# Scoring")


@pytest.mark.parametrize("text", ["", "   ", "\n\n  \t\n"])
def test_text_with_no_content_produces_no_chunks(text: str) -> None:
    assert split_text(text, 300, 100) == []


def test_a_non_positive_budget_is_rejected_rather_than_looping() -> None:
    with pytest.raises(ValueError, match="chunk_size must be positive"):
        split_text(PROSE, 0, 0)


def test_every_chunk_carries_the_three_contract_keys() -> None:
    chunks = _chunk(PROSE)

    assert len(chunks) > 1
    for position, chunk in enumerate(chunks):
        assert chunk.metadata["source_file"] == "notes.txt"
        assert chunk.metadata["chunk_index"] == position
        assert chunk.metadata["chunk_id"] == f"notes.txt:{position}"


def test_chunk_index_counts_per_source_while_chunk_id_counts_the_batch() -> None:
    documents = [
        Document(page_content=PROSE, metadata={"source": "/corpus/first.txt"}),
        Document(page_content=PROSE, metadata={"source": "/corpus/second.txt"}),
    ]

    chunks = DocumentLoader().chunk_documents(documents, chunk_size=300, chunk_overlap=100)
    second = [chunk for chunk in chunks if chunk.metadata["source_file"] == "second.txt"]

    assert [chunk.metadata["chunk_index"] for chunk in second] == list(range(len(second)))
    assert second[0].metadata["chunk_id"] == f"second.txt:{chunks.index(second[0])}"


def test_chunk_ids_are_unique_and_identical_across_repeated_runs() -> None:
    first_run = [chunk.metadata["chunk_id"] for chunk in _chunk(PROSE)]
    second_run = [chunk.metadata["chunk_id"] for chunk in _chunk(PROSE)]

    assert first_run == second_run
    assert len(set(first_run)) == len(first_run)


def test_re_chunking_one_file_alone_reproduces_its_own_ids() -> None:
    standalone = [chunk.metadata["chunk_id"] for chunk in _chunk(PROSE, source="notes.txt")]
    reingested = [chunk.metadata["chunk_id"] for chunk in _chunk(PROSE, source="notes.txt")]

    assert standalone == reingested
    assert standalone[0] == "notes.txt:0"


def test_the_parent_documents_metadata_is_carried_onto_every_chunk() -> None:
    chunks = _chunk(PROSE, source="paper.pdf", total_pages=4)

    for chunk in chunks:
        assert chunk.metadata["total_pages"] == 4
        assert chunk.metadata["source"] == "/corpus/paper.pdf"


def test_no_documents_means_no_chunks() -> None:
    assert DocumentLoader().chunk_documents([]) == []


def test_the_shipped_corpus_produces_no_mid_sentence_chunks() -> None:
    chunks = DocumentLoader().load_and_chunk(str(CORPUS_DIRECTORY), chunk_size=500)

    assert len(chunks) > 10
    mangled = [
        chunk.metadata["chunk_id"]
        for chunk in chunks
        if chunk.page_content[-1] not in TERMINATORS or not chunk.page_content[0].isupper()
    ]
    assert mangled == []
