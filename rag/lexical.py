"""Okapi BM25 lexical scoring and Reciprocal Rank Fusion, dependency-free.

``rank_bm25`` was considered and rejected. It is the same few lines of Okapi
arithmetic, and every dependency added to this project has to be re-verified
for a cp314 wheel on four platforms (see the dependency notes in
``pyproject.toml``) -- an unreasonable standing cost for arithmetic this small.

Fusion is RRF rather than a weighted score blend because dense cosine
similarity and BM25 are on incomparable scales: a blend needs a normalization
constant re-tuned per corpus, whereas RRF consumes only the *ranks* each
retriever produced and so needs no tuning at all.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Hashable, Sequence
from dataclasses import dataclass
from typing import Final

# Okapi BM25 defaults from Robertson & Zaragoza: k1 saturates the reward for
# repeating a term, b controls how hard a long chunk is penalized.
BM25_K1: Final = 1.5
BM25_B: Final = 0.75

# Cormack et al.'s RRF constant. Large enough that rank 1 does not dominate so
# completely that the second retriever can never move an item.
RRF_K: Final = 60

# ``ln(2)`` is exactly the smoothed IDF of a term carried by half the corpus,
# so this floor drops a query term that appears in more than half of it -- a
# self-tuning stopword filter with no word list to maintain.
#
# It is load-bearing, not hygiene. Without it every chunk containing "the"
# earns a lexical rank, the lexical leg effectively returns the whole corpus,
# and Reciprocal Rank Fusion then favours any chunk that placed in *both*
# legs over the one chunk that genuinely matched a rare term -- measured on
# this corpus, it buried the only chunk naming the term in the query.
DISCRIMINATION_FLOOR: Final = math.log(2.0)

# A lexical candidate is submitted to fusion only if it scores at least this
# fraction of the best lexical score for the query, so the leg returns actual
# hits rather than a full ranking of the corpus.
#
# This is the weight knob, and it has to be depth rather than a weight. RRF
# gives a dense rank-5 candidate 1/65, so a lexical weight below 61/65 ~= 0.94
# makes it arithmetically impossible for a lexical-only chunk to enter the top
# five at all -- down-weighting turns hybrid search into dense search with
# extra steps. Truncating the leg instead keeps full authority for a genuine
# hit while a paraphrase-style query, which has no strong lexical signal,
# submits almost nothing and leaves the dense order intact.
#
# Measured over eval/golden_questions.json (28 questions, k=5, 37 chunks)
# against dense-only: an untruncated leg cost 10 questions reference-answer
# coverage and gained 4; at 0.80 that is 1 against 3, mean coverage rises
# 0.484 -> 0.497, and the leg still promotes 11 chunks the dense ranking
# placed outside k.
LEXICAL_HIT_FLOOR: Final = 0.80

_TERM = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Split text into lowercase alphanumeric terms."""
    return _TERM.findall(text.lower())


@dataclass(frozen=True, slots=True)
class BM25Index:
    """Okapi BM25 over a fixed corpus, addressed by position in that corpus."""

    postings: dict[str, dict[int, int]]
    lengths: tuple[int, ...]
    average_length: float

    @classmethod
    def from_texts(cls, texts: Sequence[str]) -> BM25Index:
        """Build an index over ``texts``, keyed by their positions."""
        postings: dict[str, dict[int, int]] = {}
        lengths: list[int] = []
        for position, text in enumerate(texts):
            terms = Counter(tokenize(text))
            lengths.append(sum(terms.values()))
            for term, count in terms.items():
                postings.setdefault(term, {})[position] = count

        return cls(
            postings=postings,
            lengths=tuple(lengths),
            average_length=sum(lengths) / len(lengths) if lengths else 0.0,
        )

    def scores(self, query: str) -> dict[int, float]:
        """Return the BM25 score of every corpus position the query touches."""
        if not self.lengths:
            return {}

        total = len(self.lengths)
        mean_length = self.average_length or 1.0
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            matched = self.postings.get(term)
            if not matched:
                continue

            # Lucene's smoothed IDF, not the textbook form. The textbook
            # numerator goes negative for a term carried by more than half the
            # corpus, which on a three-document corpus means an ordinary
            # shared word actively pushes its own chunk down the ranking.
            idf = math.log(1.0 + (total - len(matched) + 0.5) / (len(matched) + 0.5))
            if idf <= DISCRIMINATION_FLOOR:
                continue

            for position, count in matched.items():
                norm = BM25_K1 * (1.0 - BM25_B + BM25_B * self.lengths[position] / mean_length)
                scores[position] = scores.get(position, 0.0) + idf * count * (BM25_K1 + 1.0) / (
                    count + norm
                )
        return scores

    def ranking(self, query: str, limit: int) -> list[int]:
        """Return the corpus positions this query genuinely hits, best first."""
        scored = self.scores(query)
        if not scored:
            return []

        floor = LEXICAL_HIT_FLOOR * max(scored.values())
        # Ties break on corpus position, never on dict order, so two processes
        # holding the same corpus produce byte-identical rankings.
        ordered = sorted(
            (position for position, score in scored.items() if score >= floor),
            key=lambda position: (-scored[position], position),
        )
        return ordered[:limit]


def reciprocal_rank_fusion[K: Hashable](
    rankings: Sequence[Sequence[K]],
    rrf_k: int = RRF_K,
) -> list[K]:
    """Fuse several rankings of the same keys into one, best first."""
    fused: dict[K, float] = {}
    first_seen: dict[K, int] = {}
    for ranking in rankings:
        for rank, key in enumerate(ranking):
            fused[key] = fused.get(key, 0.0) + 1.0 / (rrf_k + rank + 1)
            first_seen.setdefault(key, len(first_seen))

    # Equal scores break on first appearance rather than on hash order: a
    # fusion that reshuffles tied chunks between two identical runs makes the
    # RAGAS context-precision score irreproducible.
    return sorted(fused, key=lambda key: (-fused[key], first_seen[key]))
