"""Structure-aware text splitting for RAG chunks.

Fixed-width splitting cut sentences in half, and a half sentence is the one
defect a retrieval corpus cannot absorb: its embedding points somewhere between
the meanings of both halves, so it matches neither question well, and the
fragment that does surface reads as a non-sequitur to the judge scoring context
precision. Boundaries are therefore taken from what the author already wrote --
blank lines first, then sentence ends -- and a hard character cut is used only
for a single sentence longer than the entire budget, where no authored boundary
is left to prefer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Final

PARAGRAPH_JOINER: Final = "\n\n"
SENTENCE_JOINER: Final = " "

# A hard-cut slice resumes mid-word, so re-joining it must add nothing.
CONTINUATION_JOINER: Final = ""

_BLANK_LINE = re.compile(r"\n[ \t]*\n\s*")

# Zero-width, so the heading line itself starts the next block: a heading is a
# section boundary even when the author left no blank line above it, and a
# chunk that ends on an orphaned heading wastes its whole budget.
_HEADING_LINE = re.compile(r"(?m)^(?=\#{1,6}[ \t])")

# Two fixed-width alternatives because Python's `re` rejects a variable-width
# lookbehind; the second covers a sentence that closes with a quote or bracket
# after its terminator. An abbreviation ("e.g. ") can still split early, which
# costs a slightly short chunk and never a broken word.
_SENTENCE_END = re.compile(r"""(?<=[.!?])\s+|(?<=[.!?]["'\u2019\u201d)\]])\s+""")


@dataclass(frozen=True, slots=True)
class _Piece:
    """An atomic unit, with the separator that re-joins it to its predecessor.

    Chunk boundaries may fall only between pieces, which is what makes "no
    mid-sentence cut" a property of the packing loop rather than a hope.
    """

    text: str
    joiner: str


def _blocks(text: str) -> list[str]:
    """Split text into author-delimited blocks: paragraphs and heading sections."""
    blocks: list[str] = []
    for paragraph in _BLANK_LINE.split(text):
        blocks.extend(section.strip() for section in _HEADING_LINE.split(paragraph))
    return [block for block in blocks if block]


def _sentences(block: str) -> list[str]:
    """Split one block into whole sentences."""
    return [stripped for part in _SENTENCE_END.split(block) if (stripped := part.strip())]


def _pieces(text: str, chunk_size: int) -> list[_Piece]:
    """Reduce text to pieces that each fit the budget, largest unit preferred."""
    pieces: list[_Piece] = []
    for block in _blocks(text):
        if len(block) <= chunk_size:
            pieces.append(_Piece(text=block, joiner=PARAGRAPH_JOINER))
            continue

        for position, sentence in enumerate(_sentences(block)):
            joiner = PARAGRAPH_JOINER if position == 0 else SENTENCE_JOINER
            if len(sentence) <= chunk_size:
                pieces.append(_Piece(text=sentence, joiner=joiner))
                continue

            for start in range(0, len(sentence), chunk_size):
                pieces.append(
                    _Piece(
                        text=sentence[start : start + chunk_size],
                        joiner=joiner if start == 0 else CONTINUATION_JOINER,
                    )
                )
    return pieces


def _render(pieces: list[_Piece]) -> str:
    """Join pieces back into chunk text using each piece's own separator."""
    if not pieces:
        return ""
    body = "".join(piece.joiner + piece.text for piece in pieces[1:])
    return (pieces[0].text + body).strip()


def _overlap_seed(pieces: list[_Piece], budget: int) -> list[_Piece]:
    """Return the trailing whole pieces that fit in the overlap budget.

    The first piece is never eligible, so the seed can never reproduce the
    chunk that was just emitted -- that is what guarantees the packing loop
    makes progress instead of re-emitting the same text forever.
    """
    seed: list[_Piece] = []
    for piece in reversed(pieces[1:]):
        candidate = [piece, *seed]
        if len(_render(candidate)) > budget:
            break
        seed = candidate
    return seed


def split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text into chunks of at most ``chunk_size`` characters.

    Overlap is carried as whole trailing pieces, never as a character window:
    a character window re-introduces exactly the mid-sentence fragment this
    module exists to avoid.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    pieces = _pieces(text, chunk_size)
    if not pieces:
        return []

    # Capped at half the budget: a carried tail larger than that leaves no room
    # for new content, so every chunk after the first would be mostly overlap.
    overlap_budget = max(0, min(chunk_overlap, chunk_size // 2))

    chunks: list[str] = []
    current: list[_Piece] = []
    length = 0
    for piece in pieces:
        cost = len(piece.text) + (len(piece.joiner) if current else 0)
        if current and length + cost > chunk_size:
            chunks.append(_render(current))
            # The incoming piece's own cost is subtracted from the seed budget
            # so the carried tail can never push the next chunk over the limit.
            room = chunk_size - len(piece.text) - len(piece.joiner)
            current = _overlap_seed(current, min(overlap_budget, max(0, room)))
            length = len(_render(current))
            cost = len(piece.text) + (len(piece.joiner) if current else 0)

        current.append(piece)
        length += cost

    if current:
        chunks.append(_render(current))
    return [chunk for chunk in chunks if chunk]
