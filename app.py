"""Streamlit UI for the multi-agent LLMOps pipeline — the canonical entry point.

This is the HuggingFace Spaces entry point and the single UI in the repo;
``frontend/app.py`` is a shim that runs this file, so the two can no longer
drift. It speaks to the pipeline either in-process (``USE_API=false``, the
default) or over the FastAPI backend (``USE_API=true``), and the paid API
routes now require ``APP_API_KEY``.

The one rule this file exists to honour: the backend reports a metric it could
not measure as ``None``, and the UI renders that as "not measured". It never
coerces it to ``0.00`` -- a measured 0.00 means "scored, and bad", which is a
completely different statement, and turning the first into the second would
undo the whole point of trustworthy evaluation at the very last inch.
"""

from __future__ import annotations

# allow: SIZE_OK — this file owns the Streamlit page: backend dispatch plus the
# four tabs. The natural split is frontend/api_client.py + a results view
# module, but this change is restricted to the files named in the task; see the
# report for the follow-up.
import json
import logging
import os
import queue
import sys
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

# Python 3.14 still leaves UTF-8 mode off (that lands in 3.15), so on Windows
# the locale encoding is cp1252 and the ✅/❌/⚠️/🔧/🔵 glyphs in the pipeline log
# raise UnicodeEncodeError the moment stdout is a file or a pipe rather than a
# live console. Runs before anything can log. errors="replace" buys a degraded
# glyph instead of a dead run.
for stream in (sys.stdout, sys.stderr):
    with suppress(AttributeError, OSError):
        # TextIO does not declare reconfigure; only the concrete TextIOWrapper a
        # console hands back does, which is what the AttributeError guard covers.
        stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

# Streamlit leaves the root logger bare, so ``rag.loader``'s warnings about a
# skipped non-UTF-8 document, an empty corpus or an unreadable PDF -- a user's
# only signal that ingestion dropped a file -- would otherwise go nowhere. It
# is also where ``render_eval_status`` files the detail behind an error id.
logging.basicConfig(level=logging.INFO)

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import requests  # noqa: E402
import streamlit as st  # noqa: E402

from frontend.ui_theme import (  # noqa: E402
    METRIC_COLORS,
    METRIC_LABELS,
    NOT_MEASURED_LABEL,
    PIPELINE_STAGES,
    PLOT_LAYOUT,
    AnswerStream,
    EvalOutcome,
    HistoryStats,
    LiveRun,
    RunRow,
    RunUsage,
    SpendSnapshot,
    StageTracker,
    category_table_records,
    celebrate_evaluation_pass,
    corpus_documents,
    format_percent,
    format_score,
    format_tokens,
    format_usd,
    golden_set_size,
    history_table_records,
    inject_global_styles,
    load_metric_thresholds,
    mean_cost,
    metric_thresholds,
    normalise_run_rows,
    normalise_source_records,
    parse_score,
    render_agent_showcase,
    render_answer_box,
    render_eval_status,
    render_healing_panel,
    render_hero,
    render_history_stats,
    render_pipeline_flow,
    render_run_cost,
    render_run_detail,
    render_score_cards,
    render_source_cards,
    render_stack_card,
    render_upload_panel,
    render_warning_callout,
    selected_row_index,
)

logger = logging.getLogger(__name__)

API_URL: Final = os.getenv("API_URL", "http://localhost:8000")
USE_API: Final = os.getenv("USE_API", "false").lower() == "true"

# Counted from eval/golden_questions.json rather than restated: the constant
# that used to live here said 15 long after the file had grown to 28, so the
# batch tab advertised a workload the runner did not run.
GOLDEN_SET_SIZE: Final = golden_set_size()
SCORE_COLUMNS: Final = ("faithfulness", "relevance", "context_precision")

# The suffixes the batch summary publishes its per-metric applicability under,
# on each result row and on each category. Held here so every column name is
# derived from SCORE_COLUMNS rather than restated once per metric.
APPLICABLE_SUFFIX: Final = "_applicable"
NOT_APPLICABLE_SUFFIX: Final = "_not_applicable"

MEASURED_LABEL: Final = "measured"

HISTORY_PAGE_SIZE: Final = 25
READ_TIMEOUT_SECONDS: Final = 30

# Context precision used to be charted nowhere even though the eval gate counts
# it, so a question could fail for a reason the charts never showed.
CHART_METRICS: Final = SCORE_COLUMNS

RETRIEVAL_PREVIEW_K: Final = 5
STAGE_NODE_NAMES: Final = frozenset(spec.node for spec in PIPELINE_STAGES)
PROGRESS_POLL_SECONDS: Final = 0.1

API_KEY_HINT: Final = "Set APP_API_KEY in your environment to the value the API expects."

API_STATUS_MESSAGES: Final[Mapping[int, str]] = MappingProxyType(
    {
        401: f"The API rejected the credentials. {API_KEY_HINT}",
        403: (
            "The API refused this route — it is disabled until the server itself is "
            f"given an APP_API_KEY. {API_KEY_HINT}"
        ),
        429: "Rate limit reached, try again shortly.",
        502: (
            "The answer model could not be reached, so no answer was produced. This "
            "is an upstream provider outage, not a failure in the pipeline."
        ),
    }
)


class PipelineUIError(Exception):
    """A backend failure already translated into user-facing language.

    Every path in this file converts its own failure mode into this one type,
    so the tab bodies catch exactly one exception and never put a status code
    or a traceback on screen.
    """


def _api_failure_message(status_code: int) -> str:
    """Translate a response status into something a viewer can act on."""
    known = API_STATUS_MESSAGES.get(status_code)
    if known is not None:
        return known
    if status_code >= 500:
        return (
            "The API reported a server-side failure. Its log holds the correlation "
            "id for this request."
        )
    return "The API could not process this request."


def _api_headers() -> Mapping[str, str]:
    """The app key header every keyed route needs, and the open ones ignore."""
    return {"X-API-Key": os.getenv("APP_API_KEY", "")}


def _api_json(response: requests.Response) -> Mapping[str, object]:
    """Narrow an API response to a JSON object, or raise a readable failure."""
    if response.status_code != requests.codes.ok:
        raise PipelineUIError(_api_failure_message(response.status_code))
    try:
        payload = response.json()
    except ValueError as exc:
        raise PipelineUIError("The API returned a body that is not JSON.") from exc
    if not isinstance(payload, dict):
        raise PipelineUIError("The API returned a JSON body of an unexpected shape.")
    return payload


def _post_api(
    path: str, *, timeout: int, body: Mapping[str, str] | None = None
) -> Mapping[str, object]:
    """POST to a paid API route with the app key, or raise a readable failure."""
    try:
        response = requests.post(
            f"{API_URL}{path}", json=body, headers=_api_headers(), timeout=timeout
        )
    except requests.RequestException as exc:
        raise PipelineUIError(f"Could not reach the API at {API_URL}: {exc}") from exc
    return _api_json(response)


def _get_api(
    path: str, *, timeout: int, params: Mapping[str, int] | None = None
) -> Mapping[str, object]:
    """GET a read-only API route with the app key, or raise a readable failure."""
    try:
        response = requests.get(
            f"{API_URL}{path}", params=params, headers=_api_headers(), timeout=timeout
        )
    except requests.RequestException as exc:
        raise PipelineUIError(f"Could not reach the API at {API_URL}: {exc}") from exc
    return _api_json(response)


# (kind, node, seconds) where kind is "start", "done" or "failed".
StageEvent = tuple[str, str, float]

# (token, healing attempt) exactly as the QA node emitted it.
TokenEvent = tuple[str, int]


def _apply_stage_events(tracker: StageTracker, events: queue.Queue[StageEvent]) -> None:
    """Move every queued node transition onto the progress panel."""
    while True:
        try:
            kind, node, seconds = events.get_nowait()
        except queue.Empty:
            return
        if kind == "start":
            tracker.start(node)
        else:
            tracker.finish(node, seconds, failed=kind == "failed")


def _apply_token_events(answer: AnswerStream, tokens: queue.Queue[TokenEvent]) -> None:
    """Fold every queued QA token into the live answer, then draw it once."""
    while True:
        try:
            token, attempt = tokens.get_nowait()
        except queue.Empty:
            answer.draw()
            return
        answer.accept(token, attempt=attempt)


def _run_in_process(question: str, reference_answer: str, live: LiveRun) -> Mapping[str, object]:
    """Run the graph in a worker thread, reporting each node as it completes.

    The progress panel needs node transitions *while* the run is in flight, and
    a Streamlit script is single-threaded, so the graph runs on a worker and the
    script thread drains a queue. The probe reaches LangGraph through the
    ambient ``RunnableConfig`` ContextVar, which ``ensure_config`` merges into
    every ``Runnable`` invocation -- that is why ``run_pipeline`` needs no
    per-node callback argument of its own. ContextVars do not cross threads, so
    the probe is installed inside the worker rather than here.

    The answer tokens travel the same way for the same reason: Streamlit's
    script thread owns every widget, so the worker only ever puts them on a
    queue and this thread is what writes them to the page.

    Imported inside the function so API-backed deployments never load LangGraph,
    RAGAS or a vector store they do not use.
    """
    from langchain_core.callbacks.base import BaseCallbackHandler  # noqa: PLC0415
    from langchain_core.runnables.config import (  # noqa: PLC0415
        RunnableConfig,
        var_child_runnable_config,
    )

    from agents.model_config import resolve_model  # noqa: PLC0415
    from pipeline.graph import run_pipeline  # noqa: PLC0415
    from rag.retriever import DEFAULT_SYSTEM_PROMPT  # noqa: PLC0415

    events: queue.Queue[StageEvent] = queue.Queue()
    tokens: queue.Queue[TokenEvent] = queue.Queue()

    class NodeProbe(BaseCallbackHandler):
        """Time the four graph nodes and nothing else.

        LangGraph raises a chain event for every nested runnable, so the node
        name is matched against the stage table; ``on_chain_end`` does not carry
        a name, which is why the open runs are tracked by ``run_id``.
        """

        def __init__(self) -> None:
            self._open: dict[object, tuple[str, float]] = {}

        def on_chain_start(
            self,
            serialized: dict[str, object],
            inputs: dict[str, object],
            **kwargs: object,
        ) -> None:
            name = kwargs.get("name")
            run_id = kwargs.get("run_id")
            if isinstance(name, str) and name in STAGE_NODE_NAMES:
                self._open[run_id] = (name, time.monotonic())
                events.put(("start", name, 0.0))

        def on_chain_end(self, outputs: dict[str, object], **kwargs: object) -> None:
            self._close(kwargs.get("run_id"), failed=False)

        def on_chain_error(self, error: BaseException, **kwargs: object) -> None:
            self._close(kwargs.get("run_id"), failed=True)

        def _close(self, run_id: object, *, failed: bool) -> None:
            entry = self._open.pop(run_id, None)
            if entry is None:
                return
            node, started = entry
            events.put(("failed" if failed else "done", node, time.monotonic() - started))

    def collect_token(token: str, *, attempt: int) -> None:
        tokens.put((token, attempt))

    def worker() -> Mapping[str, object]:
        var_child_runnable_config.set(RunnableConfig(callbacks=[NodeProbe()]))
        return dict(run_pipeline(question, reference_answer, collect_token))

    start = time.time()
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="pipeline") as pool:
        future = pool.submit(worker)
        while not future.done():
            _apply_stage_events(live.stages, events)
            _apply_token_events(live.answer, tokens)
            live.stages.redraw()
            time.sleep(PROGRESS_POLL_SECONDS)
        _apply_stage_events(live.stages, events)

    # The live answer is dropped rather than drained: the finished card below
    # renders the winning attempt from state, which a losing attempt's trailing
    # tokens would otherwise sit above and contradict.
    live.answer.clear()

    try:
        state = future.result()
    except Exception as exc:
        live.stages.skip_idle()
        raise PipelineUIError(f"The in-process pipeline failed: {exc}") from exc

    live.stages.skip_idle()
    result = dict(state)
    result["time_taken_seconds"] = round(time.time() - start, 2)
    # The healer's rewrite is only meaningful against the prompt it started
    # from, and that baseline is not part of any state channel.
    result["baseline_system_prompt"] = DEFAULT_SYSTEM_PROMPT
    # Named here from the same resolver the QA node used, rather than read back
    # at render time: a later edit to QA_MODEL must not relabel a finished run.
    result["qa_model"] = resolve_model("qa")[0]
    return result


def _fetch_result(
    question: str, reference_answer: str, live: LiveRun | None
) -> Mapping[str, object]:
    """Run one question, in-process or over the API.

    ``reference_answer`` goes through verbatim. Both UIs used to substitute the
    literal "Not provided" for an empty one, and RAGAS scored that placeholder
    as though it were a real ground truth.
    """
    if USE_API or live is None:
        return _post_api(
            "/run-pipeline",
            timeout=120,
            body={"question": question, "reference_answer": reference_answer},
        )
    return _run_in_process(question, reference_answer, live)


def _fetch_summary() -> Mapping[str, object]:
    """Run the golden set and normalise the two backends to one shape."""
    if USE_API:
        summary = dict(_post_api("/evaluate", timeout=600))
    else:
        from pipeline.graph import run_full_evaluation  # noqa: PLC0415

        try:
            summary = dict(run_full_evaluation())
        except Exception as exc:
            raise PipelineUIError(f"The golden-set run failed: {exc}") from exc

    rows = summary.get("details")
    summary["details"] = rows if isinstance(rows, list) else summary.get("results", [])
    return summary


def _storage_failure(exc: Exception) -> PipelineUIError:
    """Translate a history-database failure into copy that names no path.

    The exception text quotes the database file's location, so only its type
    reaches the screen and the rest goes to the log.
    """
    logger.exception("run history read failed")
    return PipelineUIError(
        f"The run history could not be read ({type(exc).__name__}). "
        "The detail is in the server log."
    )


def _fetch_history_stats() -> HistoryStats:
    """Read the aggregate over every persisted run, in whichever mode is live.

    ``/metrics`` is the open route and publishes exactly these counters, so API
    mode never has to reach the SQLite file the API host owns.
    """
    if USE_API:
        return HistoryStats.from_payload(_get_api("/metrics", timeout=READ_TIMEOUT_SECONDS))

    from storage.history import summary_stats  # noqa: PLC0415

    # Broad by intent: the boundary around SQLite, whose failure must stay a
    # message in the tab rather than a traceback on the page.
    try:
        return HistoryStats.from_payload(summary_stats())
    except Exception as exc:
        raise _storage_failure(exc) from exc


def _fetch_runs(limit: int, offset: int) -> tuple[RunRow, ...]:
    """Read one page of persisted runs, newest first, in whichever mode is live."""
    if USE_API:
        payload = _get_api(
            "/history",
            timeout=READ_TIMEOUT_SECONDS,
            params={"limit": limit, "offset": offset},
        )
        return normalise_run_rows(payload.get("runs"))

    from storage.history import list_runs  # noqa: PLC0415

    # Broad by intent: see _fetch_history_stats.
    try:
        return normalise_run_rows(list_runs(limit=limit, offset=offset))
    except Exception as exc:
        raise _storage_failure(exc) from exc


def _spend_snapshot() -> SpendSnapshot | None:
    """Take the ledger's position, or None when it will not answer.

    Secondary to whatever it brackets: a history database that cannot be read
    must cost the operator a cost figure, never the results themselves.
    """
    try:
        return _fetch_history_stats().spend()
    except PipelineUIError:
        logger.warning("recorded-spend snapshot unavailable", exc_info=True)
        return None


def _batch_spend(before: SpendSnapshot | None) -> SpendSnapshot | None:
    """What the ledger recorded while the golden set was running."""
    after = _spend_snapshot()
    if before is None or after is None:
        return None
    return after.since(before)


def _as_int(raw: object) -> int:
    """Read a count from an untyped payload, defaulting to zero."""
    return raw if isinstance(raw, int) and not isinstance(raw, bool) else 0


def _as_str(raw: object) -> str | None:
    """Read a non-empty string from an untyped payload."""
    return raw if isinstance(raw, str) and raw.strip() else None


# --- Single-run results --------------------------------------------------


@dataclass(frozen=True, slots=True)
class ChatTurn:
    """One question and whatever came back, kept so follow-ups have a history."""

    question: str
    reference: str
    result: Mapping[str, object] | None
    failure: str | None


def _render_run_spend(result: Mapping[str, object]) -> None:
    """Report what this one run cost, or say why this backend cannot tell.

    The in-process state carries the usage channels; the API's
    ``PipelineResponse`` does not publish them at all, and inventing a zero
    there would be the same fabrication the score handling refuses.
    """
    usage = RunUsage.from_result(result)
    if usage is not None:
        render_run_cost(usage)
        return
    st.caption(
        "The API's run response does not carry token usage, so this run's cost "
        "cannot be shown here. It was still recorded — the **Run history** tab "
        "reads it back from `/history`."
    )


def _render_result(result: Mapping[str, object], *, key_prefix: str, fresh: bool) -> None:
    """Render one pipeline run: answer, verdict, gauges, healing, evidence."""
    outcome = EvalOutcome.from_result(result)
    elapsed = parse_score(result.get("time_taken_seconds"))
    report = result.get("final_report")

    answer_col, score_col = st.columns([2, 1])
    with answer_col:
        render_answer_box(str(result.get("generated_answer", "")), key_prefix=key_prefix)
        st.caption(
            f"⏱ {format_score(elapsed)}s · healing attempts: {outcome.healing_attempts}"
            f" · eval: {outcome.eval_status}"
        )
        render_eval_status(outcome)
        if outcome.evaluation_passed and fresh:
            celebrate_evaluation_pass(first_try=outcome.passed_first_try)
        _render_run_spend(result)
    with score_col:
        render_score_cards(
            parse_score(result.get("faithfulness_score")),
            parse_score(result.get("relevance_score")),
            parse_score(result.get("context_precision_score")),
            key_prefix=key_prefix,
        )

    if isinstance(report, Mapping) and outcome.healing_attempts > 0:
        render_healing_panel(
            report,
            key_prefix=key_prefix,
            baseline_prompt=_as_str(result.get("baseline_system_prompt")),
            healed_prompt=_as_str(result.get("system_prompt")),
        )

    records = normalise_source_records(
        result.get("retrieved_sources") or result.get("retrieved_chunks")
    )
    with st.expander(f"📚 Sources cited ({len(records)})", key=f"{key_prefix}_sources"):
        render_source_cards(records)

    pipeline_log = result.get("pipeline_log")
    with st.expander("🪵 Pipeline log", key=f"{key_prefix}_log"):
        for log_item in pipeline_log if isinstance(pipeline_log, list) else []:
            st.markdown(f"- `{log_item}`")


def _render_turn(turn: ChatTurn, *, index: int, fresh: bool = False) -> None:
    """Render one conversation turn as a user/assistant message pair."""
    with st.chat_message("user", avatar="🧑‍💻"):
        # Markdown with HTML disabled: the question is user input, so it is
        # formatted but never interpreted as markup.
        st.markdown(turn.question)
        if turn.reference.strip():
            st.caption("A reference answer was supplied, so context precision used it.")

    with st.chat_message("assistant", avatar="🤖"):
        if turn.result is None:
            st.error(turn.failure or "The run did not produce a result.")
            return
        _render_result(turn.result, key_prefix=f"turn{index}", fresh=fresh)


# --- Batch evaluation ----------------------------------------------------


def _numeric_scores(frame: pd.DataFrame) -> pd.DataFrame:
    """Force the score columns to a float dtype so an absent score is NaN.

    A column holding ``[0.94, None]`` stays ``object`` dtype, and Streamlit then
    prints the literal string "None" in the cell. NaN is what the table and the
    charts both read as "there is no number here".
    """
    numeric = frame.copy()
    for column in SCORE_COLUMNS:
        if column in numeric.columns:
            numeric[column] = pd.to_numeric(numeric[column], errors="coerce")
    return numeric


def _measurement_labels(frame: pd.DataFrame) -> pd.Series:
    """Label each row measured or not, counting only the metrics it owed.

    A metric the evaluator deliberately never asked for cannot be missing, so a
    correctly refused question must not be reported as "not measured" merely
    because the metrics that carry no information for it have no number — that
    is the same conflation of "not applicable" with "failed" the pass criteria
    were rewritten to remove. Every score column is checked against its own
    flag, because a refusal row now has all three marked inapplicable.
    """
    present = frame[[column for column in SCORE_COLUMNS if column in frame.columns]].notna()
    for column in present.columns:
        flag = f"{column}{APPLICABLE_SUFFIX}"
        if flag in frame.columns:
            present[column] = present[column] | ~frame[flag].fillna(True).astype(bool)
    return present.all(axis=1).map({True: MEASURED_LABEL, False: NOT_MEASURED_LABEL})


def _measured_frame(frame: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """Split off the chartable rows, and count the two reasons for the rest.

    ``dropna`` on its own cannot tell a judge outage from a metric nobody asked
    for, so both used to leave the charts as one undifferentiated lump that the
    caption had to hedge. The ``measurement`` label already knows the
    difference: a dropped row still labelled measured is one the charts have no
    bar for because no bar was owed.
    """
    chartable = frame.dropna(subset=list(CHART_METRICS))
    dropped = frame.drop(index=chartable.index)
    if "measurement" not in dropped.columns:
        return chartable, 0, len(dropped)
    inapplicable = int((dropped["measurement"] == MEASURED_LABEL).sum())
    return chartable, inapplicable, len(dropped) - inapplicable


def _render_batch_charts(frame: pd.DataFrame) -> None:
    """Chart the measured rows only, and say how many were left out, and why.

    An unmeasured metric plotted as a zero-height bar reads as a measured zero,
    which is the exact lie this migration removes.
    """
    measured, inapplicable, unmeasured = _measured_frame(frame)
    if measured.empty:
        st.info("No question produced a full set of scores, so there is nothing to plot.")
        return
    if inapplicable:
        st.caption(
            f"{inapplicable} question(s) left out of these charts because the metrics "
            "do not apply to them — a question the corpus cannot answer is graded on "
            "whether it was declined, so there is no score to plot and none missing. "
            "The category table above counts them."
        )
    if unmeasured:
        st.caption(
            f"{unmeasured} question(s) left out because a metric they did owe never "
            "came back. The grouped bars need all three."
        )

    long_form = measured.melt(
        id_vars=["question_short"],
        value_vars=list(CHART_METRICS),
        var_name="metric",
        value_name="score",
    )
    long_form["metric"] = long_form["metric"].map(dict(METRIC_LABELS)).fillna(long_form["metric"])
    palette = {METRIC_LABELS[key]: value for key, value in METRIC_COLORS.items()}

    bars = px.bar(
        long_form,
        x="question_short",
        y="score",
        color="metric",
        barmode="group",
        title="All three metrics per measured question",
        labels={"question_short": "Question", "score": "Score"},
        color_discrete_map=palette,
    )
    bars.update_layout(**PLOT_LAYOUT, yaxis_range=[0, 1.05])
    st.plotly_chart(bars, width="stretch", key="batch_bars")

    spread = px.histogram(
        long_form,
        x="score",
        color="metric",
        nbins=10,
        barmode="overlay",
        opacity=0.65,
        range_x=[0, 1],
        title="Score distribution across the measured questions",
        labels={"score": "Score", "count": "Questions"},
        color_discrete_map=palette,
    )
    spread.update_layout(**PLOT_LAYOUT, bargap=0.05)
    for metric, bar in metric_thresholds().items():
        spread.add_vline(
            x=bar,
            line_dash="dash",
            line_color=METRIC_COLORS[metric],
            annotation_text=f"{METRIC_LABELS[metric]} bar",
            annotation_position="top",
        )
    st.plotly_chart(spread, width="stretch", key="batch_histogram")


def _render_batch_headline(summary: Mapping[str, object]) -> None:
    """Render the four counters and the three averages."""
    total = _as_int(summary.get("total"))
    passed = _as_int(summary.get("passed"))
    measured = _as_int(summary.get("measured_count"))
    pass_rate = passed / total if total else None

    head = st.columns(4)
    head[0].metric("Questions", total)
    head[1].metric("Measured", f"{measured} / {total}")
    head[2].metric("Passed", passed)
    head[3].metric("Pass rate", format_percent(pass_rate))
    st.caption(
        "Each average covers the rows that owed that metric **and** where it "
        "produced a number — a metric whose judge call failed contributes nothing "
        "rather than a zero, and a metric nobody asked for is not in the "
        "denominator at all. An average shown as not measured means no question "
        "in scope owed it. **Measured** is the stricter count: rows where every "
        "metric the question owed came back. The pass rate blends four categories "
        "graded on different criteria, so read the breakdown below before reading "
        "it as quality."
    )

    averages = st.columns(3)
    for column, key in zip(averages, SCORE_COLUMNS, strict=True):
        bar = metric_thresholds().get(key)
        column.metric(
            f"Avg {METRIC_LABELS[key].lower()}",
            format_score(parse_score(summary.get(f"avg_{key}"))),
            help=None if bar is None else f"Pass bar for this metric is {bar:.2f}.",
        )


def _render_batch_categories(summary: Mapping[str, object]) -> None:
    """Break the headline apart by category, because the blend hides the story."""
    records = category_table_records(summary.get("by_category"))
    if not records:
        return

    st.markdown("#### Results by question category")
    st.caption(
        "A refusal question passes by actually refusing, so **all three** metrics "
        "are not applicable to it: relevancy has no answer to be relevant to, "
        "faithfulness cannot entail a claim about what the documents do not "
        "contain, and precision is judged against a reference saying there is "
        "nothing to retrieve. The n/a columns count those rows; none of them is "
        "ever averaged in as a zero. Applying one metric set to every category is "
        "what made an earlier run report correct refusals as failures."
    )
    numeric = {
        column: st.column_config.NumberColumn(METRIC_LABELS[column], format="%.2f")
        for column in SCORE_COLUMNS
    }
    not_applicable = {
        f"{column}{NOT_APPLICABLE_SUFFIX}": st.column_config.NumberColumn(
            f"{METRIC_LABELS[column]} n/a"
        )
        for column in SCORE_COLUMNS
    }
    st.dataframe(
        pd.DataFrame(list(records)),
        width="stretch",
        hide_index=True,
        key="batch_categories",
        column_config={
            "category": st.column_config.TextColumn("Category"),
            "criteria": st.column_config.TextColumn("Passing means", width="large"),
            "passed": st.column_config.TextColumn("Passed"),
            "pass_rate": st.column_config.TextColumn("Pass rate"),
            "measured": st.column_config.TextColumn("Measured"),
            **not_applicable,
            **numeric,
        },
    )


def _render_batch_spend(total_questions: int) -> None:
    """Report what the golden-set run itself cost, from the recorded ledger."""
    spend = st.session_state.get("batch_spend")
    if not isinstance(spend, SpendSnapshot):
        st.caption(
            "A batch's cost is read from the recorded run history, which was not "
            "readable around this run, so its spend is not shown."
        )
        return

    columns = st.columns(3)
    columns[0].metric("Cost of this batch", format_usd(spend.cost_usd))
    columns[1].metric("Cost per question", format_usd(mean_cost(spend.cost_usd, total_questions)))
    columns[2].metric("Billed tokens", format_tokens(spend.billed_tokens))
    st.caption(
        "The golden-set summary carries no cost of its own, so this is the movement "
        "in recorded spend across the run — every question is persisted as it "
        "finishes. Any other run recorded in the same window is counted here too."
    )


def _filter_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Apply the viewer's verdict / measurement / text filters."""
    controls = st.columns([1, 1, 2])
    verdicts = controls[0].multiselect(
        "Verdict",
        options=["passed", "failed"],
        default=["passed", "failed"],
        key="batch_verdict_filter",
    )
    measured_only = controls[1].checkbox(
        "Measured rows only", value=False, key="batch_measured_filter"
    )
    needle = controls[2].text_input(
        "Search questions", value="", placeholder="substring match…", key="batch_search_filter"
    )

    shown = frame
    if "passed" in shown.columns:
        wanted = {verdict == "passed" for verdict in verdicts}
        shown = shown[shown["passed"].isin(wanted)]
    if measured_only:
        # Filtered on the label rather than on the raw columns, so a correctly
        # refused question is not hidden for lacking a metric nobody asked for.
        shown = (
            shown[shown["measurement"] == MEASURED_LABEL]
            if "measurement" in shown.columns
            else shown.dropna(subset=[c for c in SCORE_COLUMNS if c in shown.columns])
        )
    if needle.strip():
        shown = shown[shown["question"].astype(str).str.contains(needle.strip(), case=False)]
    return shown


def _render_batch_table(frame: pd.DataFrame, rows: Sequence[object]) -> None:
    """Render the sortable results table plus the CSV and JSON downloads."""
    shown = _filter_rows(frame.drop(columns=["question_short"]))
    # Scores stay numeric so the column headers sort numerically, which means a
    # missing one renders as Streamlit's greyed `None` rather than the words.
    # The Measurement column carries the wording, and neither is ever a 0.00.
    st.caption(
        f"{len(shown)} of {len(frame)} row(s) shown. Click a column header to sort. "
        "A greyed **None** in a score column means that metric was never measured — "
        "it is the absence of a number, not a zero. The **Measurement** column says "
        "the same thing in words."
    )

    numeric_columns = {
        column: st.column_config.NumberColumn(
            METRIC_LABELS[column], format="%.2f", min_value=0.0, max_value=1.0
        )
        for column in SCORE_COLUMNS
        if column in shown.columns
    }
    leading = [
        column
        for column in ("question", "measurement", "passed", *SCORE_COLUMNS)
        if column in shown.columns
    ]
    st.dataframe(
        shown,
        width="stretch",
        hide_index=True,
        key="batch_table",
        column_order=[*leading, *(c for c in shown.columns if c not in leading)],
        column_config={
            "question": st.column_config.TextColumn("Question", width="large"),
            "measurement": st.column_config.TextColumn("Measurement", width="medium"),
            "passed": st.column_config.CheckboxColumn("Passed"),
            **numeric_columns,
        },
    )

    downloads = st.columns(2)
    downloads[0].download_button(
        "⬇ Download CSV",
        data=shown.to_csv(index=False).encode("utf-8"),
        file_name="golden_set_results.csv",
        mime="text/csv",
        width="stretch",
        key="batch_csv",
    )
    downloads[1].download_button(
        "⬇ Download JSON",
        data=json.dumps(list(rows), indent=2, default=str).encode("utf-8"),
        file_name="golden_set_results.json",
        mime="application/json",
        width="stretch",
        key="batch_json",
    )


def _render_batch(summary: Mapping[str, object]) -> None:
    """Render the golden-set summary, guarding every ``float | None`` average."""
    _render_batch_headline(summary)
    _render_batch_categories(summary)
    _render_batch_spend(_as_int(summary.get("total")))

    rows = summary.get("details")
    if not isinstance(rows, list) or not rows:
        st.info("No per-question results were returned.")
        return

    frame = _numeric_scores(pd.DataFrame(rows))
    frame["question_short"] = frame["question"].astype(str).str.slice(0, 55) + "…"
    frame["measurement"] = _measurement_labels(frame)

    _render_batch_charts(frame)
    _render_batch_table(frame, rows)


# --- Run history --------------------------------------------------------

# Cost sits directly after the verdict rather than at the far right: spend is
# the subject of this tab, and nine columns overflow 980px, so the trailing
# ones are the ones a viewer has to scroll for.
_HISTORY_COLUMN_ORDER: Final = (
    "when",
    "question",
    "verdict",
    "cost_usd",
    *SCORE_COLUMNS,
    "healing_attempts",
    "billed_tokens",
)


def _render_history_page(rows: Sequence[RunRow], *, total_runs: int) -> None:
    """Render one page of the ledger, and whichever run the viewer opened."""
    if not rows:
        st.info("That page holds no runs.")
        return

    st.caption(
        f"{len(rows)} of {total_runs} recorded run(s), newest first. Select a row to "
        "open it in full. A greyed **None** in a score or cost column is the "
        "absence of a number, not a zero — the **Verdict** column says which."
    )
    score_columns = {
        column: st.column_config.NumberColumn(
            METRIC_LABELS[column], format="%.2f", min_value=0.0, max_value=1.0
        )
        for column in SCORE_COLUMNS
    }
    event = st.dataframe(
        pd.DataFrame(history_table_records(rows)),
        width="stretch",
        hide_index=True,
        key="history_table",
        on_select="rerun",
        selection_mode="single-row",
        column_order=list(_HISTORY_COLUMN_ORDER),
        column_config={
            "when": st.column_config.TextColumn("Recorded", width="medium"),
            "question": st.column_config.TextColumn("Question", width="medium"),
            "verdict": st.column_config.TextColumn("Verdict", width="medium"),
            "healing_attempts": st.column_config.NumberColumn("Healing", format="%d"),
            # Six decimals because a run costs a small fraction of a cent, and
            # the two money normally gets would print every row as 0.00.
            "cost_usd": st.column_config.NumberColumn("Cost (USD)", format="%.6f"),
            "billed_tokens": st.column_config.NumberColumn("Tokens", format="%d"),
            **score_columns,
        },
    )

    opened = selected_row_index(event)
    if opened is None or opened >= len(rows):
        st.caption("Nothing is open. Click a row above to see that run's full detail.")
        return

    st.markdown("---")
    render_run_detail(rows[opened], key_prefix=f"history_{rows[opened].run_id[:12]}")


def _render_history(stats: HistoryStats) -> None:
    """Render the persisted-run ledger: aggregates, a page of runs, one detail."""
    render_history_stats(stats)
    if stats.total_runs == 0:
        st.info(
            "No run has been recorded yet. Ask a question on the first tab and it "
            "will appear here, with what it cost."
        )
        return

    st.markdown("---")
    pages = -(-stats.total_runs // HISTORY_PAGE_SIZE)
    page = (
        _as_int(
            st.number_input(
                "Page",
                min_value=1,
                max_value=pages,
                value=1,
                step=1,
                key="history_page",
                help=f"{HISTORY_PAGE_SIZE} runs per page, newest first.",
            )
        )
        or 1
    )
    _render_history_page(
        _fetch_runs(HISTORY_PAGE_SIZE, (page - 1) * HISTORY_PAGE_SIZE),
        total_runs=stats.total_runs,
    )


# --- Knowledge base -----------------------------------------------------


@st.cache_resource(show_spinner="Opening the Qdrant collection…")
def _shared_store() -> object:
    """Hold the one process-wide vector store the agents already share.

    Imported lazily and cached as a resource because constructing it loads the
    sentence-transformers model and takes an exclusive lock on ``qdrant_db/``;
    the knowledge-base tab must be able to render its document list without
    paying either cost.
    """
    from agents.ingestion_agent import shared_vector_store  # noqa: PLC0415

    return shared_vector_store


def _chunk_counts(store: object) -> Mapping[str, int]:
    """Tally indexed chunks per source document straight from the collection."""
    counts: dict[str, int] = {}
    offset: object = None
    while True:
        points, offset = store.client.scroll(  # type: ignore[attr-defined]
            collection_name=store.collection_name,  # type: ignore[attr-defined]
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points:
            payload = point.payload or {}
            metadata = payload.get("metadata") or {}
            name = metadata.get("source_file") or Path(str(metadata.get("source", ""))).name
            counts[str(name) or "unknown"] = counts.get(str(name) or "unknown", 0) + 1
        if offset is None:
            return counts


def _render_index_stats() -> None:
    """Show the live collection size and the per-document chunk counts."""
    if USE_API:
        try:
            response = requests.get(f"{API_URL}/docs-count", timeout=15)
            payload = response.json() if response.status_code == requests.codes.ok else {}
        except (requests.RequestException, ValueError) as exc:
            st.error(f"Could not read the index size from the API: {exc}")
            return
        st.metric("Chunks indexed (reported by the API)", _as_int(payload.get("document_count")))
        st.caption("Per-document chunk counts are not exposed by the API.")
        return

    # Broad by intent: the boundary around the vector store, whose failure must
    # stay a message in this tab rather than a traceback on the page.
    try:
        store = _shared_store()
        total = store.get_collection_size()  # type: ignore[attr-defined]
        counts = _chunk_counts(store)
    except Exception as exc:
        reference = f"{type(exc).__name__}"
        logger.exception("knowledge-base stats failed")
        st.error(
            f"The vector store could not be read ({reference}). The detail is in the server log."
        )
        return

    st.metric("Chunks indexed in Qdrant", total)
    if not counts:
        st.info("The collection is empty. Run the pipeline once to index the corpus.")
        return
    st.dataframe(
        pd.DataFrame(
            sorted(counts.items(), key=lambda item: item[1], reverse=True),
            columns=["document", "chunks"],
        ),
        width="stretch",
        hide_index=True,
        key="kb_chunk_counts",
    )


def _render_retrieval_probe() -> None:
    """Query the retriever directly, with no generation and no evaluation."""
    st.markdown("##### 🔎 Raw retrieval")
    st.caption(
        "Queries the vector store only — no answer model, no RAGAS, no cost. "
        "This is what the QA agent would be handed as context."
    )
    if USE_API:
        st.info("Raw retrieval reads the local vector store, so it is unavailable in API mode.")
        return

    probe = st.text_input(
        "Retrieval query",
        value="",
        placeholder="e.g. how does backpropagation work?",
        key="kb_probe_query",
    )
    if not probe.strip() or not st.button("Retrieve chunks", key="kb_probe_btn"):
        return

    # Broad by intent: see _render_index_stats.
    try:
        documents = _shared_store().similarity_search(  # type: ignore[attr-defined]
            probe.strip(), k=RETRIEVAL_PREVIEW_K
        )
    except Exception:
        logger.exception("retrieval probe failed")
        st.error("The retrieval probe failed. The detail is in the server log.")
        return

    render_source_cards(normalise_source_records(documents))


def _render_knowledge_base() -> None:
    """Corpus visibility: what is on disk, what is indexed, and what it returns."""
    documents = corpus_documents()
    overview = st.columns(3)
    overview[0].metric("Documents on disk", len(documents))
    overview[1].metric(
        "Corpus size",
        f"{sum(doc.size_bytes for doc in documents) / (1024 * 1024):.2f} MB",
    )
    overview[2].metric("Mode", "API backend" if USE_API else "In-process")

    if documents:
        st.dataframe(
            pd.DataFrame(
                [{"document": doc.name, "size": doc.size_label} for doc in documents],
            ),
            width="stretch",
            hide_index=True,
            key="kb_documents",
        )
    else:
        st.info(
            "No .pdf or .txt files in `data/sample_docs/` yet — add some in the "
            "**Upload documents** tab."
        )

    actions = st.columns([1, 1])
    if actions[0].button("📊 Load index stats", width="stretch", key="kb_load_stats"):
        st.session_state["kb_stats_loaded"] = True
    if actions[1].button("♻️ Reindex on next run", width="stretch", key="kb_reindex"):
        if USE_API:
            st.info("Reindexing is driven by the API host, so it cannot be triggered from here.")
        else:
            # Broad by intent: see _render_index_stats.
            try:
                _shared_store().clear_collection()  # type: ignore[attr-defined]
            except Exception:
                logger.exception("clearing the collection failed")
                st.error("The collection could not be cleared. The detail is in the server log.")
            else:
                st.session_state["kb_stats_loaded"] = True
                st.success(
                    "Collection dropped. The next pipeline run re-embeds every document on disk."
                )

    if st.session_state.get("kb_stats_loaded"):
        _render_index_stats()
    else:
        st.caption(
            "Index stats open the Qdrant collection and load the embedding model, "
            "so they are behind the button above."
        )

    st.markdown("---")
    _render_retrieval_probe()


# --- Page ---------------------------------------------------------------

st.set_page_config(
    page_title="LLMOps Pipeline",
    layout="wide",
    page_icon="🤖",
    initial_sidebar_state="expanded",
)

inject_global_styles()
render_hero()
render_pipeline_flow()
render_agent_showcase()

st.markdown("---")

with st.sidebar:
    st.markdown("### ⚡ Control panel")
    st.caption(f"Mode: **{'API backend' if USE_API else 'In-process (local)'}**")
    render_stack_card("LangGraph · Qdrant · RAGAS · OpenAI")

    if USE_API:
        st.caption(f"Backend: `{API_URL}`")
        if not os.getenv("APP_API_KEY", "").strip():
            st.warning(f"No app key found. {API_KEY_HINT}")
        if st.button("Check API health", width="stretch"):
            try:
                health = requests.get(f"{API_URL}/health", timeout=10)
                if health.status_code == requests.codes.ok:
                    st.success("API is healthy and reachable.")
                else:
                    st.error(_api_failure_message(health.status_code))
            except requests.RequestException as exc:
                st.error(f"API check failed: {exc}")
    else:
        st.info(
            "Runs the agents in this process against `data/sample_docs/`. Add PDFs "
            "or `.txt` files in the **Upload documents** tab to extend the corpus."
        )

    st.markdown("---")
    st.markdown("#### Quality bars")
    # The roster that used to sit here restated the four agent cards already on
    # the page; the thresholds are information the main body does not carry.
    if st.session_state.get("thresholds_requested"):
        sidebar_bars = load_metric_thresholds()
    else:
        sidebar_bars = metric_thresholds()

    if sidebar_bars:
        for key, bar in sidebar_bars.items():
            st.markdown(f"`{bar:.2f}` — {METRIC_LABELS[key]}")
        st.caption("All three must clear their own bar for a run to pass.")
    else:
        st.caption(
            "Read live from the eval agent, which loads RAGAS — so it waits for "
            "your first question rather than slowing the page down."
        )
        if st.button("Load quality bars now", width="stretch", key="load_bars"):
            st.session_state["thresholds_requested"] = True
            st.rerun()

tab_ask, tab_eval, tab_history, tab_kb, tab_upload = st.tabs(
    [
        "💬 Ask a question",
        "📈 Batch evaluation",
        "💸 Run history",
        "🗂 Knowledge base",
        "📎 Upload documents",
    ]
)

with tab_ask:
    turns: list[ChatTurn] = st.session_state.setdefault("ask_turns", [])

    intro, reset = st.columns([4, 1])
    intro.markdown("#### Ask the pipeline — follow-up questions keep their history")
    if reset.button("🧹 Clear chat", width="stretch", key="ask_clear"):
        turns.clear()
        st.rerun()

    with st.expander("Reference answer (optional — sharpens context precision)"):
        st.text_area(
            "Ground truth for RAGAS evaluation",
            value="",
            height=80,
            key="ask_reference",
            placeholder="Paste the known-good answer and RAGAS will grade against it…",
        )

    for position, past_turn in enumerate(turns):
        _render_turn(past_turn, index=position)

    asked = st.chat_input("Ask anything covered in your knowledge base…", key="ask_input")
    if asked and asked.strip():
        reference_answer = str(st.session_state.get("ask_reference", ""))
        new_turn = ChatTurn(
            question=asked.strip(), reference=reference_answer, result=None, failure=None
        )

        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(new_turn.question)
        with st.chat_message("assistant", avatar="🤖"):
            live: LiveRun | None = None
            if not USE_API:
                st.caption("Agents, as they finish:")
                # Built in this order so the tokens land under the progress
                # panel: both own a placeholder, and a placeholder holds the
                # position it was created in.
                live = LiveRun(stages=StageTracker(), answer=AnswerStream())
            else:
                st.caption(
                    "The API host runs the agents, so per-node timing is not exposed "
                    "and its one JSON response carries a finished answer — there is "
                    "nothing to stream, so the answer appears all at once below."
                )
            try:
                with st.spinner("Orchestrating agents…"):
                    payload = _fetch_result(new_turn.question, reference_answer, live)
            except PipelineUIError as exc:
                new_turn = ChatTurn(
                    question=new_turn.question,
                    reference=reference_answer,
                    result=None,
                    failure=str(exc),
                )
                st.error(str(exc))
            else:
                new_turn = ChatTurn(
                    question=new_turn.question,
                    reference=reference_answer,
                    result=payload,
                    failure=None,
                )
                _render_result(payload, key_prefix=f"turn{len(turns)}", fresh=True)

        turns.append(new_turn)

with tab_eval:
    st.markdown(f"#### Golden-set evaluation ({GOLDEN_SET_SIZE} questions)")
    render_warning_callout(
        "⚠️ Runs the full golden set through OpenAI + RAGAS (several minutes). Use "
        "when benchmarking quality, not casually."
    )

    if st.button(f"Run evaluation ({GOLDEN_SET_SIZE} questions)", width="stretch"):
        spend_before = _spend_snapshot()
        try:
            with st.status("Evaluating golden questions…", expanded=True) as status:
                st.write(f"Running {GOLDEN_SET_SIZE} questions through the full pipeline…")
                st.session_state["batch_summary"] = _fetch_summary()
                status.update(label="Evaluation complete", state="complete")
        except PipelineUIError as exc:
            st.session_state.pop("batch_summary", None)
            st.session_state.pop("batch_spend", None)
            st.error(str(exc))
        else:
            st.session_state["batch_spend"] = _batch_spend(spend_before)

    cached_summary = st.session_state.get("batch_summary")
    if isinstance(cached_summary, Mapping):
        _render_batch(cached_summary)

with tab_history:
    st.markdown("#### What every run actually cost")
    st.caption(
        "Read from the persisted run history, so it survives a reload and a "
        "restart — unlike the chat transcript on the first tab. "
        + (
            "Served by the API's open `/metrics` route and its key-gated `/history` route."
            if USE_API
            else "Read straight from the local SQLite run log."
        )
    )
    try:
        _render_history(_fetch_history_stats())
    except PipelineUIError as exc:
        st.error(str(exc))

with tab_kb:
    st.markdown("#### What the retriever actually knows")
    _render_knowledge_base()

with tab_upload:
    st.markdown("#### Extend your knowledge base")
    st.markdown(
        "Upload **PDF** or **TXT** files. They are stored in `data/sample_docs/` and "
        "indexed on the next question (ingestion re-embeds a changed corpus)."
    )
    render_upload_panel(key_prefix="tab_upload")
