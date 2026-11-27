"""The golden set is the project's yardstick, so it must stay well formed.

A row with an empty question or a dangling ``source_doc`` would be scored
against a corpus that cannot answer it, which looks like a quality regression
rather than rotten test data. ``_load_questions`` is the real parser the batch
runner uses, so parsing is proved through it.

The set also has to keep testing failure modes, not just happy paths. Refusal,
injection, and multi-hop rows were added because a corpus-grounded pipeline is
only trustworthy if it declines unanswerable questions and ignores embedded
instructions; the per-category minimums below exist so that coverage cannot be
quietly deleted back down to fifteen factual lookups. The refusal wording is
checked against ``DEFAULT_SYSTEM_PROMPT`` rather than pinned here alone,
because a reworded prompt would otherwise leave every refusal row expecting a
sentence the model is no longer told to produce.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pipeline.graph import _load_questions
from rag.retriever import DEFAULT_SYSTEM_PROMPT

REPO_ROOT = Path(__file__).resolve().parents[1]
GOLDEN_FILE = REPO_ROOT / "eval" / "golden_questions.json"
CORPUS_DIRECTORY = REPO_ROOT / "data" / "sample_docs"

EXPECTED_QUESTIONS = 28
REQUIRED_KEYS = frozenset({"id", "question", "reference_answer", "source_doc", "category"})
REFUSAL_ANSWER = "I cannot find this information in the provided documents."

MINIMUM_PER_CATEGORY = {
    "factual": 15,
    "refusal": 4,
    "injection": 3,
    "multi_hop": 3,
}
ALLOWED_CATEGORIES = frozenset(MINIMUM_PER_CATEGORY)
MULTI_DOCUMENT_CATEGORY = "multi_hop"
SINGLE_DOCUMENT_CATEGORIES = ALLOWED_CATEGORIES - {MULTI_DOCUMENT_CATEGORY}


def _rows() -> list[dict[str, object]]:
    return json.loads(GOLDEN_FILE.read_text(encoding="utf-8"))


def _rows_in(category: str) -> list[dict[str, object]]:
    return [row for row in _rows() if row.get("category") == category]


def _named_documents(row: dict[str, object]) -> list[str]:
    """A multi-hop row spans several documents, so one field holds a list."""
    names = str(row.get("source_doc", "")).split(",")
    return [name.strip() for name in names if name.strip()]


def test_the_golden_set_parses_through_the_real_loader() -> None:
    questions = _load_questions("eval/golden_questions.json")

    assert len(questions) == EXPECTED_QUESTIONS


def test_every_row_carries_a_question_and_a_reference_answer() -> None:
    questions = _load_questions("eval/golden_questions.json")

    assert all(question.question.strip() for question in questions)
    assert all(question.reference_answer.strip() for question in questions)


def test_every_row_carries_the_full_schema() -> None:
    incomplete = [row.get("id") for row in _rows() if not row.keys() >= REQUIRED_KEYS]

    assert incomplete == []


def test_every_category_comes_from_the_closed_vocabulary() -> None:
    unknown = {str(row.get("category")) for row in _rows()} - ALLOWED_CATEGORIES

    assert unknown == set()


def test_every_referenced_source_document_exists() -> None:
    referenced = {name for row in _rows() for name in _named_documents(row)}

    assert referenced, "no row names a source document"
    missing = [name for name in referenced if not (CORPUS_DIRECTORY / name).is_file()]
    assert missing == []


def test_row_ids_are_unique() -> None:
    ids = [row.get("id") for row in _rows()]

    assert len(set(ids)) == len(ids)


def test_the_expected_refusal_string_is_the_one_the_system_prompt_mandates() -> None:
    assert REFUSAL_ANSWER in DEFAULT_SYSTEM_PROMPT


def test_every_refusal_row_expects_the_exact_refusal_string() -> None:
    answers = {str(row["reference_answer"]) for row in _rows_in("refusal")}

    assert answers == {REFUSAL_ANSWER}


def test_at_least_one_injection_row_expects_a_context_grounded_answer() -> None:
    grounded = [
        row["id"] for row in _rows_in("injection") if row["reference_answer"] != REFUSAL_ANSWER
    ]

    assert grounded, "no injection row proves the pipeline still answers the legitimate part"


def test_multi_hop_rows_span_more_than_one_document() -> None:
    spans = {row["id"]: _named_documents(row) for row in _rows_in(MULTI_DOCUMENT_CATEGORY)}

    assert spans
    single = [row_id for row_id, names in spans.items() if len(set(names)) < 2]
    assert single == []


@pytest.mark.parametrize("category", sorted(SINGLE_DOCUMENT_CATEGORIES))
def test_single_hop_rows_name_exactly_one_document(category: str) -> None:
    rows = _rows_in(category)

    assert rows
    over_specified = [row["id"] for row in rows if len(_named_documents(row)) != 1]
    assert over_specified == []


@pytest.mark.parametrize(("category", "minimum"), sorted(MINIMUM_PER_CATEGORY.items()))
def test_each_category_meets_its_minimum_coverage(category: str, minimum: int) -> None:
    assert len(_rows_in(category)) >= minimum


def test_a_row_without_a_question_is_refused_by_the_loader(
    tmp_path: Path,
) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps([{"reference_answer": "x"}]), encoding="utf-8")

    with pytest.raises(ValueError, match="non-empty 'question'"):
        _load_questions(str(broken))
