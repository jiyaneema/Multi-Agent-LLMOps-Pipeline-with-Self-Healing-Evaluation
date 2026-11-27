"""The discriminator: how much of a row's deficit the scaffolding cannot explain.

Experiment 1 gives each row a hard ceiling -- the best score the metric could
award an answer that addresses the information need perfectly. The offline arm of
Experiment 4 gives each row the mean the judge actually awarded. Subtracting one
from the other splits the deficit in two:

* ``bound_clears_threshold`` false -> the pass bar is unreachable for this row no
  matter how good the answer is, and the row proves miscalibration on its own.
* ``bound_clears_threshold`` true -> the row *could* have passed, so whatever
  distance remains is forced single-question compression or a genuinely partial
  answer. Scaffolding is exonerated for that row.

The split does not say which of compression or partial answering owns the
remainder; that needs the reverse-question exhibit. It does say, with no API
call, whether scaffolding can be the whole story.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from eval.calibration.dataset import Category
    from eval.calibration.exp_history import ReplicateGroup
    from eval.calibration.exp_scaffolding import ScaffoldingBound


@dataclass(frozen=True, slots=True)
class Headroom:
    """One row's ceiling set against what the judge actually awarded it."""

    question_id: int
    category: Category
    cosine_bound: float
    observed_mean: float
    observations: int
    threshold: float

    @property
    def bound_clears_threshold(self) -> bool:
        """True when a perfect answer could still have passed the bar."""
        return self.cosine_bound >= self.threshold

    @property
    def unexplained_deficit(self) -> float:
        """Distance from the ceiling down to the observed mean."""
        return self.cosine_bound - self.observed_mean

    @property
    def deficit_attributable_to_scaffolding(self) -> float:
        """The part of the shortfall below 1.0 that the removed span accounts for."""
        return 1.0 - self.cosine_bound

    def as_json(self) -> dict[str, object]:
        """Render for an artifact file."""
        return {
            "question_id": self.question_id,
            "category": self.category,
            "cosine_bound": self.cosine_bound,
            "observed_mean": self.observed_mean,
            "observations": self.observations,
            "threshold": self.threshold,
            "bound_clears_threshold": self.bound_clears_threshold,
            "deficit_attributable_to_scaffolding": self.deficit_attributable_to_scaffolding,
            "unexplained_deficit": self.unexplained_deficit,
        }


def measure(
    bounds: tuple[ScaffoldingBound, ...],
    groups: tuple[ReplicateGroup, ...],
    threshold: float,
) -> tuple[Headroom, ...]:
    """Join ceilings to observed means for every row that has both."""
    by_id = {bound.question_id: bound for bound in bounds}
    joined: list[Headroom] = []
    for group in groups:
        bound = by_id.get(group.question_id)
        observed = group.summary.mean
        if bound is None or observed is None:
            continue
        joined.append(
            Headroom(
                question_id=group.question_id,
                category=group.category,
                cosine_bound=bound.cosine_bound,
                observed_mean=observed,
                observations=group.summary.measured_count,
                threshold=threshold,
            )
        )
    return tuple(joined)
