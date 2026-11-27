"""Orchestrator: ``python -m eval.calibration.run``.

Runs the offline arms unconditionally and the paid arms only when a judge is
reachable, writing one JSON artifact per experiment plus a manifest that pins
every version and setting the numbers depend on.

The offline arms come first on purpose. They cost nothing, they cannot fail for
provider reasons, and if the paid arms are blocked the session still produces
evidence rather than an empty directory.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Final

from dotenv import load_dotenv
from ragas.metrics._answer_relevance import ResponseRelevancy

from agents.eval_criteria import METRIC_THRESHOLDS, RELEVANCE
from agents.model_config import resolve_model
from eval.calibration import exp_history, exp_relevancy, exp_scaffolding, headroom, report
from eval.calibration.dataset import load_golden, load_stored_runs
from eval.calibration.instrumentation import REQUESTS_PER_ROW, JudgeLedger, build_metric
from rag.embedder import EMBEDDING_MODEL_NAME

if TYPE_CHECKING:
    from collections.abc import Sequence

RESULTS_DIR: Final = Path(__file__).resolve().parent / "results"

# One scored row costs one HTTP request carrying ``strictness`` completions. The
# brief caps the session at roughly 250 paid judge calls; capping requests at 80
# keeps the run under that ceiling even on the stricter reading where each
# sampled completion counts as a call (80 x 3 = 240).
MAX_JUDGE_REQUESTS: Final = 80

DEFAULT_REPEATS: Final = 3

MULTI_HOP: Final = "multi_hop"


def _noncommittal_aggregator() -> str:
    """Report which numpy reducer the installed RAGAS uses for the hedge flag.

    Older releases used ``np.any``, where a single hedged sample forces the score
    to 0.0; current code uses ``np.all``. Which one is installed changes how a
    low score should be read, so it is detected rather than assumed.
    """
    source = inspect.getsource(ResponseRelevancy._calculate_score)
    if "np.all(" in source:
        return "np.all (lenient: all samples must be noncommittal to zero the score)"
    if "np.any(" in source:
        return "np.any (strict: one noncommittal sample zeroes the score)"
    return "unknown: neither np.all nor np.any found in _calculate_score"


def _write(name: str, payload: object) -> Path:
    """Write one artifact and return where it landed."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / name
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def _runs_db(explicit: str | None) -> Path:
    """Resolve the history-database copy to read.

    Raises:
        ValueError: when neither the flag nor ``RUN_HISTORY_DB`` is set. There is
            no default: silently falling back to the production file is exactly
            what this harness must not do.
    """
    configured = explicit or os.getenv("RUN_HISTORY_DB", "").strip()
    if not configured:
        raise ValueError(
            "no run-history database given. Copy storage/runs.db somewhere "
            "writable-free and pass --runs-db or set RUN_HISTORY_DB."
        )
    return Path(configured)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse the harness flags."""
    parser = argparse.ArgumentParser(description="answer_relevancy threshold calibration harness")
    parser.add_argument("--runs-db", default=None, help="path to a COPY of storage/runs.db")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS)
    parser.add_argument("--max-requests", type=int, default=MAX_JUDGE_REQUESTS)
    parser.add_argument(
        "--offline-only",
        action="store_true",
        help="run only the arms that need no provider call",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the harness and report where every artifact landed."""
    load_dotenv()
    args = _parse_args(argv)

    golden = load_golden()
    runs = load_stored_runs(_runs_db(args.runs_db))
    judge_model, judge_effort = resolve_model("judge")
    threshold = METRIC_THRESHOLDS[RELEVANCE]

    manifest: dict[str, object] = {
        "generated_at": datetime.now(UTC).isoformat(),
        "ragas_version": version("ragas"),
        "openai_sdk_version": version("openai"),
        "langchain_openai_version": version("langchain-openai"),
        "sentence_transformers_version": version("sentence-transformers"),
        "noncommittal_aggregator": _noncommittal_aggregator(),
        "relevancy_strictness": ResponseRelevancy.strictness,
        "requests_per_scored_row": REQUESTS_PER_ROW,
        "judge_model": judge_model,
        "judge_reasoning_effort": judge_effort,
        "embedding_model": EMBEDDING_MODEL_NAME,
        "metric_thresholds": dict(METRIC_THRESHOLDS),
        "golden_questions": len(golden),
        "stored_runs_read": len(runs),
        "budget_request_cap": args.max_requests,
    }

    manifest["embed_query_vs_documents_max_abs_gap"] = exp_scaffolding.embedding_asymmetry(
        [row.question for row in golden]
    )

    bounds = exp_scaffolding.measure(golden)
    report.print_scaffolding(bounds)
    paths = {
        "exp1_scaffolding": str(
            _write(
                "exp1_scaffolding.json",
                {
                    "rows": [bound.as_json() for bound in bounds],
                    "by_category": {
                        category: summary.as_json()
                        for category, summary in report.bounds_by_category(bounds).items()
                    },
                },
            )
        )
    }

    groups = exp_history.replicates(golden, runs)
    spreads = exp_history.fixed_answer_spreads(groups)
    report.print_history(groups, spreads, threshold)
    paths["exp4_history_variance"] = str(
        _write(
            "exp4_history_variance.json",
            {
                "relevance_threshold_at_capture": threshold,
                "groups": [group.as_json() for group in groups],
                "metric_only_spreads": [spread.as_json() for spread in spreads],
            },
        )
    )

    joined = headroom.measure(bounds, groups, threshold)
    report.print_headroom(joined)
    paths["headroom"] = str(_write("headroom.json", {"rows": [row.as_json() for row in joined]}))

    if args.offline_only:
        manifest["paid_arms"] = "skipped: --offline-only"
    else:
        ledger = JudgeLedger(judge_model)
        metric = build_metric(ledger)

        ceiling = exp_relevancy.score_tasks(
            exp_relevancy.reference_ceiling_tasks(golden),
            metric=metric,
            ledger=ledger,
            budget_requests=args.max_requests,
        )
        report.print_ceiling(ceiling, "Experiment 3: reference-answer ceiling")

        stored = exp_relevancy.latest_stored_answers(golden, runs, MULTI_HOP)
        live = exp_relevancy.score_tasks(
            exp_relevancy.repeat_tasks(golden, stored, args.repeats),
            metric=metric,
            ledger=ledger,
            budget_requests=args.max_requests,
        )
        report.print_ceiling(live, "Experiment 4 (live arm): stored-answer variance")
        report.print_ledger(ledger, args.max_requests)

        paths["exp3_reference_ceiling"] = str(
            _write(
                "exp3_reference_ceiling.json",
                {
                    "rows": [result.as_json() for result in ceiling],
                    "by_category": {
                        category: summary.as_json()
                        for category, summary in report.measurements_by_category(
                            [(result.task.category, result.measurement) for result in ceiling]
                        ).items()
                    },
                },
            )
        )
        paths["exp4_live_variance"] = str(
            _write(
                "exp4_live_variance.json",
                {
                    "repeats_requested": args.repeats,
                    "stored_answer_sources": {
                        str(question_id): run.created_at for question_id, run in stored.items()
                    },
                    "rows": [result.as_json() for result in live],
                },
            )
        )
        exhibit = [capture.as_json() for capture in metric.captures]
        paths["exp2_reverse_questions"] = str(_write("exp2_reverse_questions.json", exhibit))
        manifest["judge_requests"] = ledger.requests
        manifest["judge_requests_without_usage"] = ledger.unpriced_requests
        manifest["judge_cost_usd"] = ledger.cost_usd

    manifest["artifacts"] = paths
    manifest_path = _write("run_manifest.json", manifest)

    print("\n=== Artifacts ===")
    for name, path in sorted(paths.items()):
        print(f"{name}: {path}")
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
