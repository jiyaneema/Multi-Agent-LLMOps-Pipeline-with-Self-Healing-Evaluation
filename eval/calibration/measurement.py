"""The only shape a result in this harness is allowed to take.

A quantity that could not be obtained is ``None`` carrying the reason it is
missing -- never ``0.0``, never an interpolated midpoint. The harness exists to
inform a threshold decision, and a plausible-looking stand-in for an absent
number would decide that threshold on invented evidence, which is worse than
deciding it with an acknowledged gap.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence


@dataclass(frozen=True, slots=True)
class Measurement:
    """One quantity, or the stated reason there is no quantity."""

    score: float | None
    reason: str | None

    @classmethod
    def of(cls, score: float) -> Measurement:
        """Record an observed value."""
        return cls(score=score, reason=None)

    @classmethod
    def missing(cls, reason: str) -> Measurement:
        """Record that the value could not be obtained, and why."""
        return cls(score=None, reason=reason)

    @property
    def is_measured(self) -> bool:
        """True only when a real observation is held."""
        return self.score is not None

    def as_json(self) -> dict[str, object]:
        """Render for an artifact file, keeping the absence explicit."""
        return {"score": self.score, "unmeasured_reason": self.reason}


@dataclass(frozen=True, slots=True)
class Summary:
    """Descriptive statistics over the measured subset of a group.

    ``stdev`` is ``None`` below two observations rather than ``0.0``: one point
    has no spread to report, and a zero there would read as perfect stability.
    """

    measured_count: int
    unmeasured_count: int
    mean: float | None
    stdev: float | None
    minimum: float | None
    maximum: float | None

    def as_json(self) -> dict[str, object]:
        """Render for an artifact file."""
        return {
            "measured_count": self.measured_count,
            "unmeasured_count": self.unmeasured_count,
            "mean": self.mean,
            "stdev": self.stdev,
            "min": self.minimum,
            "max": self.maximum,
        }


def summarize(measurements: Iterable[Measurement]) -> Summary:
    """Summarise a group, counting rather than imputing what is missing."""
    collected = list(measurements)
    values = [item.score for item in collected if item.score is not None]
    return summarize_values(values, unmeasured_count=len(collected) - len(values))


def summarize_values(values: Sequence[float], *, unmeasured_count: int = 0) -> Summary:
    """Summarise raw observations that are already known to exist."""
    if not values:
        return Summary(
            measured_count=0,
            unmeasured_count=unmeasured_count,
            mean=None,
            stdev=None,
            minimum=None,
            maximum=None,
        )
    return Summary(
        measured_count=len(values),
        unmeasured_count=unmeasured_count,
        mean=statistics.fmean(values),
        stdev=statistics.stdev(values) if len(values) > 1 else None,
        minimum=min(values),
        maximum=max(values),
    )
