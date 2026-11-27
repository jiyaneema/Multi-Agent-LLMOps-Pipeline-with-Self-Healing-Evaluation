"""Console rendering and per-category aggregation for the calibration run.

Separated from the orchestrator so that the numbers printed to a terminal and
the numbers written to the JSON artifacts come from one aggregation, not two.

Every formatter prints ``n/a`` for an absent value and never a dash that could
be mistaken for a zero, because the tables in this harness are read next to
real scores.
"""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from eval.calibration.dataset import CATEGORIES
from eval.calibration.measurement import Summary, summarize, summarize_values

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from eval.calibration.dataset import Category
    from eval.calibration.exp_history import FixedAnswerSpread, ReplicateGroup
    from eval.calibration.exp_relevancy import ScoringResult
    from eval.calibration.exp_scaffolding import ScaffoldingBound
    from eval.calibration.headroom import Headroom
    from eval.calibration.instrumentation import JudgeLedger
    from eval.calibration.measurement import Measurement

_ABSENT = "n/a"


def _number(value: float | None, places: int = 4) -> str:
    """Format a value, keeping an absence visibly distinct from a zero."""
    return _ABSENT if value is None else f"{value:.{places}f}"


def bounds_by_category(
    bounds: Sequence[ScaffoldingBound],
) -> dict[Category, Summary]:
    """Summarise scaffolding ceilings per category."""
    grouped: dict[Category, list[float]] = defaultdict(list)
    for bound in bounds:
        grouped[bound.category].append(bound.cosine_bound)
    return {
        category: summarize_values(grouped[category])
        for category in CATEGORIES
        if grouped[category]
    }


def measurements_by_category(
    pairs: Iterable[tuple[Category, Measurement]],
) -> dict[Category, Summary]:
    """Summarise measurements per category, counting the unmeasured ones."""
    grouped: dict[Category, list[Measurement]] = defaultdict(list)
    for category, measurement in pairs:
        grouped[category].append(measurement)
    return {category: summarize(grouped[category]) for category in CATEGORIES if grouped[category]}


def print_scaffolding(bounds: Sequence[ScaffoldingBound]) -> None:
    """Experiment 1 tables: per-row ceilings and the per-category rollup."""
    print("\n=== Experiment 1: scaffolding tax (offline, exact) ===")
    print(f"{'id':>3} {'category':<9} {'scaffold kind':<20} {'cos(full,stripped)':>19} {'tax':>7}")
    for bound in bounds:
        kind = bound.kind or "none (control)"
        print(
            f"{bound.question_id:>3} {bound.category:<9} {kind:<20} "
            f"{bound.cosine_bound:>19.4f} {bound.tax:>7.4f}"
        )

    print(f"\n{'category':<10} {'n':>3} {'mean':>8} {'stdev':>8} {'min':>8} {'max':>8}")
    for category, summary in bounds_by_category(bounds).items():
        print(
            f"{category:<10} {summary.measured_count:>3} {_number(summary.mean):>8} "
            f"{_number(summary.stdev):>8} {_number(summary.minimum):>8} "
            f"{_number(summary.maximum):>8}"
        )


def print_ceiling(results: Sequence[ScoringResult], title: str) -> None:
    """Per-row and per-category view of a live scoring arm."""
    print(f"\n=== {title} ===")
    print(f"{'task':<22} {'cat':<9} {'score':>8}  unmeasured reason")
    for result in results:
        reason = result.measurement.reason or ""
        print(
            f"{result.task.task_id:<22} {result.task.category:<9} "
            f"{_number(result.measurement.score):>8}  {reason}"
        )

    pairs = [(result.task.category, result.measurement) for result in results]
    header = f"{'category':<10} {'n':>3} {'missing':>8} {'mean':>8}"
    print(f"\n{header} {'stdev':>8} {'min':>8} {'max':>8}")
    for category, summary in measurements_by_category(pairs).items():
        print(
            f"{category:<10} {summary.measured_count:>3} {summary.unmeasured_count:>8} "
            f"{_number(summary.mean):>8} {_number(summary.stdev):>8} "
            f"{_number(summary.minimum):>8} {_number(summary.maximum):>8}"
        )


def print_history(
    groups: Sequence[ReplicateGroup],
    spreads: Sequence[FixedAnswerSpread],
    threshold: float,
) -> None:
    """Experiment 4 offline arm: historical replicates and their attribution."""
    print("\n=== Experiment 4 (offline arm): historical replicate spread ===")
    print(
        f"{'id':>3} {'category':<9} {'n':>2} {'answers':>7} {'mean':>8} {'stdev':>8} "
        f"{'min':>8} {'max':>8} {'vs bar':>8}"
    )
    for group in groups:
        summary = group.summary
        if summary.mean is None:
            continue
        side = "above" if summary.mean >= threshold else "below"
        print(
            f"{group.question_id:>3} {group.category:<9} {summary.measured_count:>2} "
            f"{group.distinct_answers:>7} {_number(summary.mean):>8} "
            f"{_number(summary.stdev):>8} {_number(summary.minimum):>8} "
            f"{_number(summary.maximum):>8} {side:>8}"
        )

    print("\nMetric-only spread (byte-identical answer scored more than once):")
    if not spreads:
        print("  none in history")
    for spread in spreads:
        values = ", ".join(f"{value:.6f}" for value in spread.values)
        print(
            f"  id={spread.question_id:<3} {spread.category:<9} ans#{spread.answer_digest} "
            f"n={spread.summary.measured_count} stdev={_number(spread.summary.stdev, 6)} "
            f"values=[{values}]"
        )


def print_headroom(rows: Sequence[Headroom]) -> None:
    """The discriminator table: ceiling, observed mean, and what is left over."""
    print("\n=== Ceiling vs observed (Experiment 1 joined to Experiment 4 offline arm) ===")
    print(
        f"{'id':>3} {'category':<9} {'ceiling':>8} {'observed':>9} {'scaffold':>9} "
        f"{'unexpl.':>9} {'bar reachable':>14}"
    )
    for row in rows:
        reachable = "yes" if row.bound_clears_threshold else "NO"
        print(
            f"{row.question_id:>3} {row.category:<9} {row.cosine_bound:>8.4f} "
            f"{row.observed_mean:>9.4f} {row.deficit_attributable_to_scaffolding:>9.4f} "
            f"{row.unexplained_deficit:>9.4f} {reachable:>14}"
        )


def print_ledger(ledger: JudgeLedger, budget_requests: int) -> None:
    """Running cost accounting, with unpriced requests reported, not hidden."""
    usage = ledger.usage
    print("\n=== Judge spend ===")
    print(f"priced HTTP requests : {ledger.requests} / {budget_requests} cap")
    print(f"requests with no usage reported: {ledger.unpriced_requests}")
    if usage is None:
        print("cost: n/a (no request reported usage)")
        return
    print(
        f"tokens: input={usage.input_tokens} cached={usage.cached_tokens} "
        f"output={usage.output_tokens} reasoning={usage.reasoning_tokens}"
    )
    print(f"cost: ${usage.cost_usd:.6f}")
