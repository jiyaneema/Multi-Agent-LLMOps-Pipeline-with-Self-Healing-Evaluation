"""Experiment 1 -- the scaffolding tax. No judge, no API call, fully offline.

``cos(full_question, stripped_question)`` under the project's own embedder is a
hard ceiling on the ``answer_relevancy`` score a row can earn. The metric scores
the cosine between the real question and a question generated from the answer
alone, and no answer discusses which documents to consult or what the injection
preamble demanded -- so the best reachable reverse-question is the stripped form,
and its cosine against the full form caps the row.

The bound is one-sided and that is the point: it says what the metric *cannot*
award, never what it will award. A row can land far below its bound for ordinary
answer-quality reasons.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from eval.calibration.instrumentation import shared_embedder
from eval.calibration.rewrites import scaffold_kind, stripped_form

if TYPE_CHECKING:
    from collections.abc import Sequence

    from eval.calibration.dataset import Category, GoldenRow
    from eval.calibration.rewrites import ScaffoldKind


@dataclass(frozen=True, slots=True)
class ScaffoldingBound:
    """One row's ceiling, and the text that was removed to compute it."""

    question_id: int
    category: Category
    kind: ScaffoldKind | None
    full_question: str
    stripped_question: str
    cosine_bound: float

    @property
    def tax(self) -> float:
        """How much of the 0-1 scale the unreachable span costs this row."""
        return 1.0 - self.cosine_bound

    def as_json(self) -> dict[str, object]:
        """Render for an artifact file."""
        return {
            "question_id": self.question_id,
            "category": self.category,
            "scaffold_kind": self.kind,
            "full_question": self.full_question,
            "stripped_question": self.stripped_question,
            "cosine_bound": self.cosine_bound,
            "tax": self.tax,
        }


def cosine(left: str, right: str) -> float:
    """Cosine similarity between two texts under the project's embedder.

    The norms are divided out rather than assumed away: all-MiniLM-L6-v2 happens
    to emit unit vectors today, and a future model swap that does not would turn
    a dot product into a silently wrong similarity.
    """
    embedder = shared_embedder()
    vectors = np.asarray(embedder.embed_documents([left, right]), dtype=np.float64)
    norms = np.linalg.norm(vectors, axis=1)
    if not np.all(norms > 0):
        raise ValueError("embedder returned a zero vector, so no cosine is defined")
    similarity = float(np.dot(vectors[0], vectors[1]) / (norms[0] * norms[1]))
    # Identical texts land a few ULPs past 1.0, which surfaces downstream as a
    # tax of -0.0 and reads as a measurement artifact rather than float noise.
    return min(max(similarity, -1.0), 1.0)


def embedding_asymmetry(texts: Sequence[str]) -> float:
    """Largest component gap between the two embedding entry points.

    ``ResponseRelevancy.calculate_similarity`` embeds the real question with
    ``embed_query`` and the generated ones with ``embed_documents``. A model that
    treats those asymmetrically -- as instruction-tuned and prefix-conditioned
    embedders do -- would subtract a fixed amount from every relevance score for
    reasons that have nothing to do with the answer, so the gap is measured
    rather than assumed to be zero.
    """
    embedder = shared_embedder()
    queries = np.asarray([embedder.embed_query(text) for text in texts], dtype=np.float64)
    documents = np.asarray(embedder.embed_documents(list(texts)), dtype=np.float64)
    return float(np.max(np.abs(queries - documents)))


def measure(rows: tuple[GoldenRow, ...]) -> tuple[ScaffoldingBound, ...]:
    """Compute every row's ceiling, control rows included."""
    return tuple(
        ScaffoldingBound(
            question_id=row.id,
            category=row.category,
            kind=scaffold_kind(row),
            full_question=row.question,
            stripped_question=stripped_form(row),
            cosine_bound=cosine(row.question, stripped_form(row)),
        )
        for row in rows
    )
