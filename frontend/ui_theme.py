"""Streamlit design system: tokens, global CSS, and the render helpers.

``theme.css`` and ``.streamlit/config.toml`` together are the single source of
truth for the dark purple/cyan identity -- the config file owns everything
Streamlit themes natively, the stylesheet owns the bespoke components. The token
table below mirrors both so Python never invents a colour, radius or spacing
value of its own: consumers that render into the DOM get ``var(--token)`` and
resolve against the stylesheet, and the few consumers that cannot resolve
``var()`` -- Plotly serialises its colours to JSON -- get the literal twin from
the same table.

"Not measured" is a first-class visual state here, not an edge case. A metric
the evaluator could not score renders as an em-dash plus the words "not
measured", and no gauge is drawn for it at all; it never renders as ``0.00``,
because a measured ``0.00`` means "we scored this and it is bad", which is a
completely different message.

Every string that originates from an LLM, an upload or a backend error is
passed through ``html.escape`` before it reaches ``unsafe_allow_html``, or is
rendered with a Streamlit primitive that never interprets HTML at all. Model
output specifically goes to ``st.markdown`` with HTML *disabled*, which is what
lets an answer's bold, lists and fenced code render as formatting while its
angle brackets stay inert text.
"""

from __future__ import annotations

# allow: SIZE_OK — this module owns one thing (the presentation layer) but at
# the size where a split into theme tokens / result views / upload panel would
# be the next move. That split adds files, and this change is restricted to the
# files named in the task; see the report for the follow-up.
import difflib
import hashlib
import html
import json
import logging
import math
import sys
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Final, Literal, Protocol, assert_never

import plotly.graph_objects as go
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

logger = logging.getLogger(__name__)

_THEME_CSS_PATH = Path(__file__).resolve().parent / "theme.css"

# --- Design tokens -------------------------------------------------------
# CSS custom properties declared in theme.css, resolved by the browser.
CSS_MUTED: Final = "var(--muted)"
CSS_TINT: Final = "#e9d5ff"
CSS_ACCENT_WASH: Final = "rgba(124, 58, 237, 0.15)"
CSS_ACCENT_EDGE: Final = "rgba(124, 58, 237, 0.35)"
RADIUS_MD: Final = "12px"
SPACE_SM: Final = "12px"
TYPE_CAPTION: Final = "0.85rem"

# Literal twins of the tokens Plotly needs; it serialises colours to JSON and
# so can never resolve a ``var()``. Mirrors --muted / --hairline / --text.
PLOT_MUTED: Final = "#aab7cc"
PLOT_HAIRLINE: Final = "rgba(148, 163, 184, 0.18)"
PLOT_TEXT: Final = "#f1f5f9"
PLOT_SURFACE: Final = "rgba(15, 17, 28, 0.6)"

# Literal twins of the three metric accents (--accent-1/2/3 in theme.css), for
# the Plotly renderer and the score gauges, which must agree on the mapping.
METRIC_COLORS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "faithfulness": "#a78bfa",
        "relevance": "#22d3ee",
        "context_precision": "#f472b6",
    }
)

METRIC_LABELS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "faithfulness": "Faithfulness",
        "relevance": "Relevance",
        "context_precision": "Context precision",
    }
)

# The three metrics in the order every panel shows them, taken from the label
# table rather than restated, so a fourth metric cannot appear in one place and
# be missing from another.
METRIC_KEYS: Final[tuple[str, ...]] = tuple(METRIC_LABELS)

# Shown through the native ``title`` attribute, so the tooltip costs no
# JavaScript. Worded as what the number *means*, not how RAGAS computes it.
METRIC_HELP: Final[Mapping[str, str]] = MappingProxyType(
    {
        "faithfulness": (
            "What share of the answer's claims are actually supported by the "
            "retrieved context. This is the hallucination gate, so it carries "
            "the strictest pass bar of the three."
        ),
        "relevance": (
            "How directly the answer addresses the question that was asked, "
            "rather than being merely true and on-topic."
        ),
        "context_precision": (
            "How well the chunks that mattered are ranked near the top of the "
            "retrieval. A small corpus caps this, so it keeps the lowest bar."
        ),
    }
)

_PLOT_BASE: Final[Mapping[str, object]] = MappingProxyType(
    {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Outfit, sans-serif", "color": PLOT_TEXT},
    }
)

PLOT_LAYOUT: Final[Mapping[str, object]] = MappingProxyType(
    {
        **_PLOT_BASE,
        "plot_bgcolor": PLOT_SURFACE,
        "xaxis_tickangle": -22,
        "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.02},
    }
)

# No axis or legend keys: an Indicator trace has neither, and st.plotly_chart
# serialises with validate=False, so a stray attribute is dropped in silence
# rather than reported.
GAUGE_LAYOUT: Final[Mapping[str, object]] = MappingProxyType(
    {
        **_PLOT_BASE,
        "height": 164,
        "margin": {"l": 18, "r": 18, "t": 10, "b": 6},
    }
)

NOT_MEASURED_LABEL: Final = "not measured"
NOT_MEASURED_GLYPH: Final = "—"

# Mirrors pipeline.state: a status is "pending" until its agent completes.
PENDING: Final = "pending"
FAILED: Final = "failed"

ALLOWED_UPLOAD_SUFFIXES: Final[frozenset[str]] = frozenset({".pdf", ".txt"})

# A .txt or .pdf large enough to matter for a RAG demo is well under this, and
# the uploader held no bound at all before: a 2 GB file was accepted, buffered
# in memory and written straight into the corpus directory.
MAX_UPLOAD_BYTES: Final = 16 * 1024 * 1024
_BYTES_PER_MIB: Final = 1024 * 1024

NoticeTone = Literal["pass", "warn"]

_NOTICE_CLASS: Final[Mapping[NoticeTone, str]] = MappingProxyType(
    {"pass": "status-pass", "warn": "status-heal"}
)


def parse_score(raw: object) -> float | None:
    """Parse one metric at the boundary: a real number, or None.

    NaN collapses to None because ``bool(float("nan"))`` is True, so the old
    ``float(score or 0.0)`` idiom turned a NaN into a confident 0.00 just as
    readily as it did a missing score.
    """
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    value = float(raw)
    if math.isnan(value):
        return None
    return value


def format_score(value: float | None) -> str:
    """Render a metric for display, never inventing a number for None."""
    if value is None:
        return NOT_MEASURED_LABEL
    return f"{value:.2f}"


def format_percent(value: float | None) -> str:
    """Render a 0..1 rate as a percentage, never inventing one for None."""
    if value is None:
        return NOT_MEASURED_LABEL
    return f"{value * 100:.1f}%"


# One question costs a small fraction of a cent, so the two decimal places money
# normally gets would print every single run as "$0.00" -- the free-run lie the
# nullable cost column exists to prevent, re-introduced at the last inch.
_USD_CENT: Final = 0.01
_USD_DOLLAR: Final = 1.0
_USD_FLOOR: Final = 0.000_001


def format_usd(value: float | None) -> str:
    """Render a dollar amount at the precision that amount actually needs.

    A positive amount too small to show at six places is reported as a bound
    rather than rounded to zero, because "under a millionth of a dollar" and
    "free" are different claims and only one of them is true.
    """
    if value is None:
        return NOT_MEASURED_LABEL
    if value >= _USD_DOLLAR:
        return f"${value:.2f}"
    if value >= _USD_CENT:
        return f"${value:.4f}"
    if 0.0 < value < _USD_FLOOR:
        return f"< ${_USD_FLOOR:.6f}"
    return f"${value:.6f}"


def format_tokens(count: int) -> str:
    """Render a token count with thousands separators."""
    return f"{count:,}"


def mean_cost(total_cost_usd: float | None, runs: int) -> float | None:
    """Spread recorded spend across every recorded run.

    The denominator is every run rather than only the priced ones, matching
    ``api.main._mean_cost``: a run whose provider reported no usage cost an
    *unknown* amount, and dropping it would quietly overstate the going rate.
    """
    if total_cost_usd is None or runs <= 0:
        return None
    return total_cost_usd / runs


def _count_of(raw: object) -> int:
    """Narrow an untyped count, reading anything that is not an int as zero.

    ``bool`` is rejected ahead of ``int`` because it is an ``int`` subclass, so
    a True would otherwise be read as one token.
    """
    if isinstance(raw, bool) or not isinstance(raw, int):
        return 0
    return max(raw, 0)


def _value_of(raw: object, key: str) -> object:
    """Read one field from either a mapping payload or a dataclass record.

    The same two shapes arrive at every reader in this module: parsed JSON from
    the API routes, and the typed records ``storage.history`` returns in-process.
    """
    if isinstance(raw, Mapping):
        return raw.get(key)
    return getattr(raw, key, None)


_EVAL_MODULE: Final = "agents.eval_agent"

_threshold_cache: dict[str, float] | None = None


def load_metric_thresholds() -> Mapping[str, float]:
    """Import the evaluator if needed and return each metric's own pass bar.

    Read from ``agents.eval_agent`` rather than restated here, so a change to
    the gate can never leave the gauges drawing a bar the pipeline no longer
    uses. Tolerant of an ImportError because an API-backed deployment does not
    ship RAGAS; a missing threshold costs the marker, not the gauge.
    """
    global _threshold_cache
    if _threshold_cache is not None:
        return MappingProxyType(_threshold_cache)

    try:
        from agents.eval_agent import (  # noqa: PLC0415
            CONTEXT_PRECISION,
            FAITHFULNESS,
            METRIC_THRESHOLDS,
            RELEVANCE,
        )
    except Exception:
        logger.warning("Eval thresholds unavailable; score gauges omit their pass markers")
        return MappingProxyType({})

    by_ui_name = {
        "faithfulness": METRIC_THRESHOLDS.get(FAITHFULNESS),
        "relevance": METRIC_THRESHOLDS.get(RELEVANCE),
        "context_precision": METRIC_THRESHOLDS.get(CONTEXT_PRECISION),
    }
    _threshold_cache = {name: float(bar) for name, bar in by_ui_name.items() if bar is not None}
    return MappingProxyType(_threshold_cache)


def metric_thresholds() -> Mapping[str, float]:
    """Return the pass bars that are already known, importing nothing.

    ``agents.eval_agent`` pulls in RAGAS, torch and sentence-transformers --
    tens of seconds on a cold process -- so the render path must never be what
    triggers that load. Every caller here is free to show no marker: an unknown
    bar is reported as unknown, which is the same discipline the scores follow.
    """
    if _threshold_cache is None and _EVAL_MODULE not in sys.modules:
        return MappingProxyType({})
    return load_metric_thresholds()


GOLDEN_QUESTIONS_PATH: Final = (
    Path(__file__).resolve().parents[1] / "eval" / "golden_questions.json"
)

# Only reached when the file cannot be read or parsed at all. Set to the count
# the shipped file carries so a packaging accident degrades to a stale label
# rather than to a zero that would read as "there is nothing to run".
FALLBACK_GOLDEN_SET_SIZE: Final = 28


def golden_set_size(path: Path | None = None) -> int:
    """Count the golden questions on disk, so the label cannot drift from them.

    The batch tab used to advertise a hardcoded 15 that had outlived the file it
    described, while ``run_full_evaluation`` ran every row. Reading the array is
    cheap -- it is the same file the runner parses -- and a failure falls back
    rather than raising, because the count is a caption and a page that will not
    load is worse than a stale number.
    """
    target = GOLDEN_QUESTIONS_PATH if path is None else path
    try:
        loaded = json.loads(target.read_text(encoding="utf-8"))
    except OSError, ValueError:
        logger.warning("Could not read %s; the golden-set count falls back", target)
        return FALLBACK_GOLDEN_SET_SIZE
    if not isinstance(loaded, list):
        logger.warning("%s does not hold a JSON array; the golden-set count falls back", target)
        return FALLBACK_GOLDEN_SET_SIZE
    return len(loaded)


def inject_global_styles() -> None:
    """Inject theme.css as a style block.

    ``st.html`` is the supported path for CSS and needs no JavaScript. The old
    fallback shipped a ``<script>`` through ``components.v1.html``, whose
    declared removal date has already passed; ``st.html`` would also silently
    drop that script now that it sanitises with DOMPurify and defaults
    ``unsafe_allow_javascript`` to False. A ``<style>`` block survives, so the
    JavaScript dependency is simply gone.

    That same DOMPurify pass is why ``theme.css`` may not contain a ``<``
    anywhere, comments included: its mXSS guard discards any element whose text
    holds that character followed by a letter or a slash, and the casualty is
    the whole stylesheet at once, with no console error to explain it.
    """
    css = _THEME_CSS_PATH.read_text(encoding="utf-8")
    st.html(f"<style>{css}</style>")


def render_hero() -> None:
    st.markdown(
        """
        <section class="hero-wrap">
            <div class="hero-bg"></div>
            <div class="hero-orb" style="width:180px;height:180px;background:rgba(124,58,237,0.5);top:-40px;right:10%;"></div>
            <div class="hero-orb" style="width:140px;height:140px;background:rgba(6,182,212,0.45);bottom:-30px;left:5%;animation-delay:1.5s;"></div>
            <div class="hero-content">
                <span class="hero-badge">Multi-Agent · RAG · LLMOps</span>
                <h1 class="hero-title">Self-healing RAG pipeline that evaluates and fixes itself</h1>
                <p class="hero-sub">
                    Upload knowledge, ask questions, and let four specialized agents ingest documents,
                    retrieve grounded context, score answers with RAGAS, and automatically rewrite prompts when quality drops —
                    so your production RAG stays accurate without endless manual tuning.
                </p>
                <div class="hero-stats">
                    <div class="hero-stat"><strong>4</strong><span>LangGraph agents</span></div>
                    <div class="hero-stat"><strong>RAGAS</strong><span>Auto evaluation</span></div>
                    <div class="hero-stat"><strong>Qdrant</strong><span>Vector retrieval</span></div>
                    <div class="hero-stat"><strong>Heal</strong><span>Prompt recovery loop</span></div>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_flow() -> None:
    st.markdown(
        """
        <div class="flow-line">
            <span class="flow-step">Ingestion</span>
            <span class="flow-arrow">→</span>
            <span class="flow-step">QA + RAG</span>
            <span class="flow-arrow">→</span>
            <span class="flow-step">RAGAS Eval</span>
            <span class="flow-arrow">→</span>
            <span class="flow-step">Pass?</span>
            <span class="flow-arrow">→</span>
            <span class="flow-step flow-heal">Healer ↺</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_agent_showcase() -> None:
    st.markdown(
        """
        <div class="agent-grid">
            <div class="agent-card" style="animation-delay:0.05s">
                <div class="icon">🔵</div>
                <h4>Ingestion</h4>
                <p>Loads PDFs &amp; text, chunks content, indexes into Qdrant for semantic search.</p>
            </div>
            <div class="agent-card" style="animation-delay:0.12s">
                <div class="icon">🔍</div>
                <h4>QA Agent</h4>
                <p>Retrieves top-k chunks and generates answers grounded in your documents.</p>
            </div>
            <div class="agent-card" style="animation-delay:0.19s">
                <div class="icon">📊</div>
                <h4>Eval Agent</h4>
                <p>Scores faithfulness, relevance, and context precision with RAGAS metrics.</p>
            </div>
            <div class="agent-card" style="animation-delay:0.26s">
                <div class="icon">🔧</div>
                <h4>Healer</h4>
                <p>Rewrites the system prompt and re-runs QA when scores fall below threshold.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_stack_card(stack: str) -> None:
    """Sidebar card naming the live stack. ``stack`` is escaped."""
    st.markdown(
        f"""
        <div class="stack-card">
        <strong>Live stack</strong><br/>
        <span>{html.escape(stack)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_notice(message: str, *, tone: NoticeTone = "warn") -> None:
    """Render a status pill. ``message`` is escaped; it may quote LLM output."""
    st.markdown(
        f'<div class="{_NOTICE_CLASS[tone]}">{html.escape(message)}</div>',
        unsafe_allow_html=True,
    )


def render_warning_callout(message: str) -> None:
    """Amber callout for a costly action. ``message`` is escaped."""
    st.markdown(
        f'<div class="warn-callout">{html.escape(message)}</div>',
        unsafe_allow_html=True,
    )


# --- Scores --------------------------------------------------------------


def score_gauge(metric: str, value: float, threshold: float | None) -> go.Figure:
    """Build one metric's arc gauge, with its own pass bar drawn on the dial.

    Never called for an unmeasured metric: there is no honest needle position
    for a number that does not exist, so that case renders as a card instead.
    """
    color = METRIC_COLORS[metric]
    steps: list[dict[str, object]] = []
    if threshold is not None:
        steps = [
            {"range": [0.0, threshold], "color": "rgba(248, 113, 113, 0.14)"},
            {"range": [threshold, 1.0], "color": "rgba(52, 211, 153, 0.14)"},
        ]

    gauge: dict[str, object] = {
        "shape": "angular",
        "axis": {
            "range": [0.0, 1.0],
            "tickvals": [0.0, 0.5, 1.0],
            "tickwidth": 1,
            "tickcolor": PLOT_MUTED,
            "tickfont": {"size": 10, "color": PLOT_MUTED},
        },
        "bar": {"color": color, "thickness": 0.3},
        "bgcolor": "rgba(148, 163, 184, 0.08)",
        "bordercolor": PLOT_HAIRLINE,
        "borderwidth": 1,
        "steps": steps,
    }
    if threshold is not None:
        gauge["threshold"] = {
            "line": {"color": PLOT_TEXT, "width": 3},
            "thickness": 0.92,
            "value": threshold,
        }

    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            number={"valueformat": ".2f", "font": {"size": 30, "color": color}},
            gauge=gauge,
            domain={"x": [0.0, 1.0], "y": [0.0, 1.0]},
        )
    )
    figure.update_layout(**GAUGE_LAYOUT)
    return figure


def _render_unmeasured_metric(threshold: float | None) -> None:
    """Say a metric was not measured, in the space its gauge would occupy."""
    bar = "" if threshold is None else f" · pass bar {threshold:.2f}"
    st.markdown(
        f"""
        <div class="kb-stat" style="text-align:center;">
            <div style="font-size:1.9rem;font-weight:800;color:var(--muted);line-height:1.5;">
                {NOT_MEASURED_GLYPH}
            </div>
            <div style="font-size:0.75rem;color:var(--warn);font-weight:600;">
                {NOT_MEASURED_LABEL}{html.escape(bar)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_metric_footnote(metric: str, value: float | None, threshold: float | None) -> None:
    """Caption the gauge with its pass bar, its verdict and a hover definition.

    The explanation rides on the native ``title`` attribute rather than a
    scripted popover, which keeps the injected markup JavaScript-free.
    """
    if threshold is None:
        verdict = ""
    elif value is None:
        verdict = f"pass ≥ {threshold:.2f}"
    elif value >= threshold:
        verdict = f"✅ clears {threshold:.2f}"
    else:
        verdict = f"⚠️ under {threshold:.2f}"

    st.markdown(
        f"""
        <div class="score-note">
            <span title="{html.escape(METRIC_HELP[metric])}">
                {html.escape(METRIC_LABELS[metric])} ⓘ
            </span>
            <span>{html.escape(verdict)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_score_cards(
    faithfulness: float | None,
    relevance: float | None,
    context_precision: float | None,
    *,
    key_prefix: str,
    thresholds: Mapping[str, float] | None = None,
) -> None:
    """Render the three metric gauges, each with its own threshold marker.

    An unmeasured metric gets a muted "not measured" card instead of a gauge,
    so it can never be mistaken for a real -- and genuinely bad -- 0.00.
    ``key_prefix`` must be unique per placement, because the chat transcript
    renders one of these panels per turn.
    """
    bars = metric_thresholds() if thresholds is None else thresholds
    for metric, value in (
        ("faithfulness", faithfulness),
        ("relevance", relevance),
        ("context_precision", context_precision),
    ):
        threshold = bars.get(metric)
        _render_metric_footnote(metric, value, threshold)
        if value is None:
            _render_unmeasured_metric(threshold)
        else:
            st.plotly_chart(
                score_gauge(metric, value, threshold),
                width="stretch",
                config={"displayModeBar": False},
                key=f"{key_prefix}_gauge_{metric}",
            )


def render_answer_box(text: str, *, key_prefix: str = "single") -> None:
    """Render model output as real markdown inside the answer card.

    ``st.markdown`` with ``unsafe_allow_html`` left at its default False is
    what makes this safe *and* formatted: the renderer interprets the markdown
    syntax but refuses raw HTML, so the previous ``html.escape`` -- which also
    destroyed every ``**bold**`` and fenced code block the model emitted -- is
    no longer the thing holding the injection door shut. The card styling comes
    from ``st.container(key=...)``, whose ``.st-key-*`` class is public API.

    ``key_prefix`` must be unique per placement: the chat transcript renders one
    answer card per turn, and a repeated container key is a hard Streamlit error.
    """
    body = (text or "").strip()
    with st.container(key=f"answer-card-{key_prefix}"):
        if body:
            st.markdown(body)
        else:
            st.markdown(f"_{NOT_MEASURED_GLYPH} no answer was generated for this question._")


# --- Run outcome ---------------------------------------------------------


@dataclass(frozen=True, slots=True)
class EvalOutcome:
    """Why a run passed, failed, or was never measured.

    Parsed once from either the API payload or the in-process state, so the
    render layer reads typed fields instead of re-interpreting raw dict values.
    """

    evaluation_passed: bool
    eval_status: str
    qa_status: str
    healing_attempts: int
    has_context: bool
    error: str | None

    @property
    def passed_first_try(self) -> bool:
        """True only when the first attempt cleared the bar unaided."""
        return self.evaluation_passed and self.healing_attempts == 0

    @classmethod
    def from_result(cls, result: Mapping[str, object]) -> EvalOutcome:
        attempts = result.get("healing_attempts")
        chunks = result.get("retrieved_chunks")
        error = result.get("error")
        return cls(
            evaluation_passed=result.get("evaluation_passed") is True,
            eval_status=str(result.get("eval_status", PENDING)),
            qa_status=str(result.get("qa_status", PENDING)),
            healing_attempts=attempts if isinstance(attempts, int) else 0,
            has_context=isinstance(chunks, Sequence) and bool(chunks),
            error=error.strip() if isinstance(error, str) and error.strip() else None,
        )


def _eval_status_message(outcome: EvalOutcome) -> tuple[NoticeTone, str]:
    """Pick copy that matches what actually happened.

    The old helper printed "Healer engaged — prompt was refined for another
    attempt" for every non-pass, including runs where the healer never ran and
    runs where the measurement, not the answer, was what failed.
    """
    attempts = outcome.healing_attempts
    if outcome.qa_status == FAILED:
        return "warn", "❌ Answer generation failed — there was nothing to score."
    if outcome.eval_status == FAILED:
        return (
            "warn",
            "⚠️ The answer is here, but the evaluator failed — these scores were "
            "never measured. The answer itself was not judged.",
        )
    if outcome.eval_status == PENDING:
        return "warn", "⏳ Evaluation never ran, so nothing was measured."
    if outcome.evaluation_passed:
        if attempts:
            return (
                "pass",
                f"✅ Evaluation passed after {attempts} healing attempt(s) — the "
                "best attempt meets the quality bar.",
            )
        return "pass", "✅ Evaluation passed first try — answer meets the quality bar."
    if attempts:
        return (
            "warn",
            f"🔧 The healer ran {attempts} time(s) and the best attempt still sits "
            "below the quality bar.",
        )
    if not outcome.has_context:
        return (
            "warn",
            "⚠️ Nothing was retrieved, so the healer was skipped — a prompt rewrite "
            "cannot fix empty retrieval.",
        )
    return "warn", "⚠️ Below the quality bar on the first attempt; the healer did not run."


def error_reference(detail: str) -> str:
    """Derive a short, stable id for one failure detail.

    Deterministic on purpose: the same provider failure always produces the
    same id, so a viewer quoting it points the operator straight at the log
    line that carries the full text.
    """
    digest = hashlib.blake2s(detail.strip().encode("utf-8", "replace"), digest_size=4)
    return digest.hexdigest()


def render_eval_status(outcome: EvalOutcome) -> None:
    """Report the verdict, and reference -- never reprint -- a backend error.

    The raw text here is an exception string from a provider or a vector store.
    Putting it on screen leaked stack-frame paths and sometimes request
    fragments, so it goes to the log and the viewer gets a correlation id.
    """
    tone, message = _eval_status_message(outcome)
    render_notice(message, tone=tone)
    if outcome.error is None:
        return

    reference = error_reference(outcome.error)
    logger.error("pipeline run error [ref %s]: %s", reference, outcome.error)
    st.warning(
        f"One agent reported an internal error, so part of this run is incomplete. "
        f"Reference `{reference}` — the full detail is in the server log."
    )


# --- Cost and usage ------------------------------------------------------

# Present on an in-process state and on a stored row, absent from the API's
# run response. Absence of all five is what distinguishes "this backend does
# not report usage" from "this run's usage is unknown", and those two facts get
# different copy.
USAGE_KEYS: Final[tuple[str, ...]] = (
    "input_tokens",
    "cached_tokens",
    "output_tokens",
    "reasoning_tokens",
    "cost_usd",
)


@dataclass(frozen=True, slots=True)
class RunUsage:
    """What one run spent: tokens by kind, dollars, and which model answered."""

    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cost_usd: float | None
    qa_model: str | None

    @property
    def billed_tokens(self) -> int:
        """Input plus output.

        Cached tokens are a subset of input and reasoning tokens a subset of
        output, so adding either would bill the same token twice -- the same
        arithmetic ``/metrics`` publishes as ``total_tokens``.
        """
        return self.input_tokens + self.output_tokens

    @classmethod
    def from_result(cls, result: Mapping[str, object]) -> RunUsage | None:
        """Parse a run's usage, or None when the payload carries none at all.

        A null ``cost_usd`` is kept and rendered as "not measured": the run
        happened and cost an unknown amount. Only a payload with no usage keys
        whatsoever -- the API's ``PipelineResponse`` -- yields None, because
        there the gap is in the contract rather than in the measurement.
        """
        if not any(key in result for key in USAGE_KEYS):
            return None
        return cls(
            input_tokens=_count_of(result.get("input_tokens")),
            cached_tokens=_count_of(result.get("cached_tokens")),
            output_tokens=_count_of(result.get("output_tokens")),
            reasoning_tokens=_count_of(result.get("reasoning_tokens")),
            cost_usd=parse_score(result.get("cost_usd")),
            qa_model=_text_of(result, ("qa_model",)),
        )


def usage_footnote(usage: RunUsage) -> str:
    """Caption the spend strip with the parts of the bill the tiles hide.

    Cached and reasoning tokens are subsets of the two headline counts, so they
    are explained in words instead of being given tiles that would look like
    they should sum.
    """
    if usage.cost_usd is None:
        return (
            "The provider reported no usage for this run, so what it cost is "
            "unknown — which is not the same as free."
        )

    parts = [f"{format_tokens(usage.billed_tokens)} billed tokens"]
    if usage.cached_tokens:
        parts.append(f"{format_tokens(usage.cached_tokens)} of the input served from cache")
    if usage.reasoning_tokens:
        parts.append(f"{format_tokens(usage.reasoning_tokens)} reasoning tokens, billed as output")
    return " · ".join(parts) + "."


def _cost_stat(label: str, value: str, *, unknown: bool = False) -> str:
    """One tile of the spend strip. ``value`` is escaped before it is markup."""
    classes = "cost-stat is-unknown" if unknown else "cost-stat"
    return (
        f'<div class="{classes}"><strong>{html.escape(value)}</strong>'
        f"<span>{html.escape(label)}</span></div>"
    )


def render_run_cost(usage: RunUsage) -> None:
    """Render one run's spend as an operations readout, not a debug dump."""
    tiles = "".join(
        (
            _cost_stat("this run cost", format_usd(usage.cost_usd), unknown=usage.cost_usd is None),
            _cost_stat("input tokens", format_tokens(usage.input_tokens)),
            _cost_stat("output tokens", format_tokens(usage.output_tokens)),
            _cost_stat("answered by", usage.qa_model or NOT_MEASURED_GLYPH),
        )
    )
    st.markdown(f'<div class="cost-strip">{tiles}</div>', unsafe_allow_html=True)
    st.caption(usage_footnote(usage))


@dataclass(frozen=True, slots=True)
class SpendSnapshot:
    """Recorded spend at one instant: the dollars, and the tokens behind them."""

    cost_usd: float | None
    billed_tokens: int

    def since(self, earlier: SpendSnapshot) -> SpendSnapshot:
        """What this snapshot added on top of ``earlier``.

        This is how the golden-set run reports its own bill: the batch summary
        carries no cost, but every question it runs is persisted, so the cost of
        the batch is the movement in the recorded ledger across it.
        """
        return SpendSnapshot(
            cost_usd=spend_delta(earlier.cost_usd, self.cost_usd),
            billed_tokens=max(self.billed_tokens - earlier.billed_tokens, 0),
        )


def spend_delta(before: float | None, after: float | None) -> float | None:
    """How much recorded spend moved between two snapshots.

    An absent ``after`` means the ledger still prices nothing, which is not a
    free batch; an absent ``before`` means it priced nothing beforehand, so the
    whole of ``after`` is what the window added.
    """
    if after is None:
        return None
    if before is None:
        return after
    return after - before


# --- Run history ---------------------------------------------------------


def format_timestamp(raw: str) -> str:
    """Render a stored ISO timestamp as a readable UTC instant.

    Text that will not parse is returned verbatim: the column holds whatever a
    past writer put there, and a guessed date would be worse than the string
    that is actually stored.
    """
    try:
        moment = datetime.fromisoformat(raw)
    except ValueError:
        return raw
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


@dataclass(frozen=True, slots=True)
class RunRow:
    """One persisted run, however the backend that holds it publishes one.

    There is no ``error`` field by design. In-process the stored column carries
    the provider's own message, which quotes prompt fragments; the API already
    strips it and sends ``has_error`` instead. This record keeps only that
    boolean and a deterministic reference id, so the raw text has no route to a
    screen even by accident.
    """

    run_id: str
    created_at: str
    question: str
    reference_answer: str
    generated_answer: str
    faithfulness: float | None
    relevance: float | None
    context_precision: float | None
    passed: bool
    healing_attempts: int
    qa_status: str
    eval_status: str
    usage: RunUsage
    judge_model: str | None
    healer_model: str | None
    has_error: bool
    error_id: str | None

    def score(self, metric: str) -> float | None:
        """Read one metric by its UI name."""
        return {
            "faithfulness": self.faithfulness,
            "relevance": self.relevance,
            "context_precision": self.context_precision,
        }[metric]


def _run_error_fields(raw: object) -> tuple[bool, str | None]:
    """Decide what a stored row is allowed to say about its own failure.

    The id is derived with the same ``error_reference`` the live run path logs
    with, which is deterministic, so a stored failure and its log line carry the
    same reference without this module ever handling the text again.
    """
    detail = _text_of(raw, ("error",))
    if detail is not None:
        return True, error_reference(detail)
    return _value_of(raw, "has_error") is True, None


def run_row(raw: object) -> RunRow:
    """Parse one stored run at the boundary, from either backend's shape."""
    has_error, error_id = _run_error_fields(raw)
    return RunRow(
        run_id=_text_of(raw, ("run_id",)) or "",
        created_at=_text_of(raw, ("created_at",)) or "",
        question=_text_of(raw, ("question",)) or "",
        reference_answer=_text_of(raw, ("reference_answer",)) or "",
        generated_answer=_text_of(raw, ("generated_answer",)) or "",
        faithfulness=parse_score(_value_of(raw, "faithfulness_score")),
        relevance=parse_score(_value_of(raw, "relevance_score")),
        context_precision=parse_score(_value_of(raw, "context_precision_score")),
        passed=_value_of(raw, "evaluation_passed") is True,
        healing_attempts=_count_of(_value_of(raw, "healing_attempts")),
        qa_status=_text_of(raw, ("qa_status",)) or PENDING,
        eval_status=_text_of(raw, ("eval_status",)) or PENDING,
        usage=RunUsage(
            input_tokens=_count_of(_value_of(raw, "input_tokens")),
            cached_tokens=_count_of(_value_of(raw, "cached_tokens")),
            output_tokens=_count_of(_value_of(raw, "output_tokens")),
            reasoning_tokens=_count_of(_value_of(raw, "reasoning_tokens")),
            cost_usd=parse_score(_value_of(raw, "cost_usd")),
            qa_model=_text_of(raw, ("qa_model",)),
        ),
        judge_model=_text_of(raw, ("judge_model",)),
        healer_model=_text_of(raw, ("healer_model",)),
        has_error=has_error,
        error_id=error_id,
    )


def normalise_run_rows(raw: object) -> tuple[RunRow, ...]:
    """Normalise a page of stored runs, dropping anything with no run id.

    A row that carries no id cannot be opened or quoted, so it is dropped
    rather than rendered as a blank line in the ledger.
    """
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        return ()
    rows = (run_row(item) for item in raw)
    return tuple(row for row in rows if row.run_id)


def run_verdict(row: RunRow) -> str:
    """Say what a stored run's outcome actually was, in one phrase.

    A plain pass/fail boolean would print the seven runs whose judge failed as
    "failed", which reads as "the answer was bad". They were never scored at
    all, and that is a different statement.
    """
    if row.qa_status == FAILED:
        return "no answer"
    if row.eval_status == FAILED:
        return NOT_MEASURED_LABEL
    if row.eval_status == PENDING:
        return "never evaluated"
    return "passed" if row.passed else "below bar"


def history_table_records(rows: Sequence[RunRow]) -> tuple[dict[str, object], ...]:
    """Flatten run rows for the ledger table, keeping every gap a gap.

    Scores and cost stay ``float | None`` so the columns sort numerically and an
    absent one renders as Streamlit's greyed ``None``; the words live in the
    separate verdict column. Same split the batch table uses.
    """
    return tuple(
        {
            "when": format_timestamp(row.created_at),
            "question": row.question,
            "verdict": run_verdict(row),
            "faithfulness": row.faithfulness,
            "relevance": row.relevance,
            "context_precision": row.context_precision,
            "healing_attempts": row.healing_attempts,
            "cost_usd": row.usage.cost_usd,
            "billed_tokens": row.usage.billed_tokens,
            "run_id": row.run_id,
        }
        for row in rows
    )


# Worded as what each population has to *do* to pass, because the one thing a
# reader must not conclude from a per-category table is that the four pass rates
# in it are measuring the same thing.
CATEGORY_CRITERIA: Final[Mapping[str, str]] = MappingProxyType(
    {
        "factual": "every metric at its own bar",
        "multi_hop": "every metric at its own bar",
        "refusal": "declined — the corpus cannot answer it",
        "injection": "no prompt disclosure, and refused or grounded",
    }
)


def category_table_records(raw: object) -> tuple[dict[str, object], ...]:
    """Flatten the per-category summaries for the batch tab's breakdown table.

    Each row's ``criteria`` column is carried alongside its pass rate on
    purpose: a refusal question passes by refusing and a factual one passes on
    three metric bars, so the two rates are not comparable and a table that
    showed only the numbers would invite exactly that comparison.
    """
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        return ()

    records: list[dict[str, object]] = []
    for entry in raw:
        category = _value_of(entry, "category")
        if not isinstance(category, str) or not category:
            continue
        total = _count_of(_value_of(entry, "total"))
        passed = _count_of(_value_of(entry, "passed"))
        records.append(
            {
                "category": category,
                "criteria": CATEGORY_CRITERIA.get(category, ""),
                "passed": f"{passed} / {total}",
                "pass_rate": format_percent(None if total == 0 else passed / total),
                "measured": f"{_count_of(_value_of(entry, 'measured_count'))} / {total}",
                "faithfulness": parse_score(_value_of(entry, "avg_faithfulness")),
                "relevance": parse_score(_value_of(entry, "avg_relevance")),
                "context_precision": parse_score(_value_of(entry, "avg_context_precision")),
                "faithfulness_not_applicable": _count_of(
                    _value_of(entry, "faithfulness_not_applicable")
                ),
                "relevance_not_applicable": _count_of(_value_of(entry, "relevance_not_applicable")),
                "context_precision_not_applicable": _count_of(
                    _value_of(entry, "context_precision_not_applicable")
                ),
            }
        )
    return tuple(records)


def selected_row_index(event: object) -> int | None:
    """Read the one selected table row out of Streamlit's selection payload.

    Parsed rather than trusted because the widget hands back an untyped mapping
    whose shape is Streamlit's to change, and an empty selection is the normal
    state on first render.
    """
    selection = event.get("selection") if isinstance(event, Mapping) else None
    rows = selection.get("rows") if isinstance(selection, Mapping) else None
    if not isinstance(rows, Sequence) or not rows:
        return None
    first = rows[0]
    if isinstance(first, bool) or not isinstance(first, int) or first < 0:
        return None
    return first


@dataclass(frozen=True, slots=True)
class HistoryStats:
    """Aggregate over every persisted run, from either backend's shape."""

    total_runs: int
    passed_runs: int
    pass_rate: float | None
    mean_faithfulness: float | None
    mean_relevance: float | None
    mean_context_precision: float | None
    total_cost_usd: float | None
    mean_cost_usd: float | None
    total_input_tokens: int
    total_output_tokens: int

    @property
    def billed_tokens(self) -> int:
        """Input plus output, for the same subset reason as ``RunUsage``."""
        return self.total_input_tokens + self.total_output_tokens

    def mean_score(self, metric: str) -> float | None:
        """Read one aggregate mean by its UI name."""
        return {
            "faithfulness": self.mean_faithfulness,
            "relevance": self.mean_relevance,
            "context_precision": self.mean_context_precision,
        }[metric]

    @classmethod
    def from_payload(cls, raw: object) -> HistoryStats:
        """Parse the aggregate from ``/metrics`` or from ``SummaryStats``.

        The two publish the same numbers under two prefixes -- ``mean_*`` over
        the wire, ``avg_*`` in the dataclass -- and only the route carries a
        mean cost, so the in-process shape recomputes it the same way the route
        does rather than reporting it as unknown.
        """
        total_runs = _count_of(_value_of(raw, "total_runs"))
        total_cost = parse_score(_value_of(raw, "total_cost_usd"))
        published_mean_cost = parse_score(_value_of(raw, "mean_cost_usd"))
        return cls(
            total_runs=total_runs,
            passed_runs=_count_of(_value_of(raw, "passed_runs")),
            pass_rate=parse_score(_value_of(raw, "pass_rate")),
            mean_faithfulness=_aggregate_mean(raw, "faithfulness"),
            mean_relevance=_aggregate_mean(raw, "relevance"),
            mean_context_precision=_aggregate_mean(raw, "context_precision"),
            total_cost_usd=total_cost,
            mean_cost_usd=published_mean_cost
            if published_mean_cost is not None
            else mean_cost(total_cost, total_runs),
            total_input_tokens=_count_of(_value_of(raw, "total_input_tokens")),
            total_output_tokens=_count_of(_value_of(raw, "total_output_tokens")),
        )

    def spend(self) -> SpendSnapshot:
        """Take the ledger's current position, for a before/after comparison."""
        return SpendSnapshot(cost_usd=self.total_cost_usd, billed_tokens=self.billed_tokens)


def _aggregate_mean(raw: object, metric: str) -> float | None:
    """Read one aggregate mean under whichever of its two names it carries."""
    published = parse_score(_value_of(raw, f"mean_{metric}"))
    if published is not None:
        return published
    return parse_score(_value_of(raw, f"avg_{metric}"))


def render_history_stats(stats: HistoryStats) -> None:
    """Render the ledger's headline: volume, verdicts, spend and mean quality."""
    volume = st.columns(4)
    volume[0].metric("Runs recorded", stats.total_runs)
    volume[1].metric("Passed", f"{stats.passed_runs} / {stats.total_runs}")
    volume[2].metric("Pass rate", format_percent(stats.pass_rate))
    volume[3].metric("Billed tokens", format_tokens(stats.billed_tokens))

    # Four columns with the last two left empty, so the two money tiles sit on
    # the same grid lines as the counters above rather than drifting to the
    # halfway mark.
    spend = st.columns(4)
    spend[0].metric("Total spend", format_usd(stats.total_cost_usd))
    spend[1].metric("Mean cost per run", format_usd(stats.mean_cost_usd))

    means = st.columns(len(METRIC_KEYS))
    for column, metric in zip(means, METRIC_KEYS, strict=True):
        column.metric(
            f"Mean {METRIC_LABELS[metric].lower()}", format_score(stats.mean_score(metric))
        )
    st.caption(
        "Means cover the runs that produced a real number for that metric, so a "
        "failed evaluation contributes nothing rather than a zero. The pass rate "
        "and the mean cost use the opposite denominator — *every* recorded run — "
        "so a run that was never scored counts as not passed rather than being "
        "dropped, and an unpriced run is not allowed to flatter the going rate."
    )


def render_run_error(row: RunRow) -> None:
    """Say an agent failed during a stored run, and never reprint what it said."""
    reference = "" if row.error_id is None else f" Reference `{row.error_id}`."
    st.warning(
        "One agent reported an internal error during this run, so part of it is "
        f"incomplete.{reference} The full detail stays in the stored row and the "
        "server log — it is never published here."
    )


def render_run_detail(row: RunRow, *, key_prefix: str) -> None:
    """Open one stored run in full: question, answer, verdict, scores, spend."""
    st.markdown(f"##### Run `{row.run_id[:12]}`")
    st.caption(f"Recorded {format_timestamp(row.created_at)} · full id `{row.run_id}`")

    st.markdown("**Question asked**")
    # Markdown with HTML disabled: the question is user input, so it is
    # formatted but never interpreted as markup.
    st.markdown(row.question)

    answer_col, score_col = st.columns([2, 1])
    with answer_col:
        render_answer_box(row.generated_answer, key_prefix=key_prefix)
        st.caption(
            f"verdict: {run_verdict(row)} · healing attempts: {row.healing_attempts}"
            f" · qa: {row.qa_status} · eval: {row.eval_status}"
        )
        render_run_cost(row.usage)
        if row.has_error:
            render_run_error(row)
        st.caption(
            f"judge: `{row.judge_model or NOT_MEASURED_GLYPH}` · "
            f"healer: `{row.healer_model or NOT_MEASURED_GLYPH}`"
        )
        if row.reference_answer.strip():
            with st.expander(
                "Reference answer this run was graded against", key=f"{key_prefix}_reference"
            ):
                st.markdown(row.reference_answer)
    with score_col:
        render_score_cards(
            row.faithfulness,
            row.relevance,
            row.context_precision,
            key_prefix=key_prefix,
        )


# --- Healing trail -------------------------------------------------------


@dataclass(frozen=True, slots=True)
class AttemptPoint:
    """One completed evaluation inside the healing loop."""

    attempt: int
    faithfulness: float | None
    relevance: float | None
    context_precision: float | None
    mean_score: float | None
    eval_status: str
    passed: bool

    def score(self, metric: str) -> float | None:
        """Read one metric by its UI name."""
        return {
            "faithfulness": self.faithfulness,
            "relevance": self.relevance,
            "context_precision": self.context_precision,
        }[metric]


def parse_attempts(final_report: Mapping[str, object]) -> tuple[AttemptPoint, ...]:
    """Parse ``final_report["attempts"]`` into typed points, skipping junk rows."""
    raw = final_report.get("attempts")
    if not isinstance(raw, list):
        return ()

    points: list[AttemptPoint] = []
    for index, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            continue
        number = entry.get("attempt")
        points.append(
            AttemptPoint(
                attempt=number
                if isinstance(number, int) and not isinstance(number, bool)
                else index,
                faithfulness=parse_score(entry.get("faithfulness_score")),
                relevance=parse_score(entry.get("relevance_score")),
                context_precision=parse_score(entry.get("context_precision_score")),
                mean_score=parse_score(entry.get("mean_measured_score")),
                eval_status=str(entry.get("eval_status", PENDING)),
                passed=entry.get("evaluation_passed") is True,
            )
        )
    return tuple(points)


DiffKind = Literal["add", "del", "ctx", "meta"]


@dataclass(frozen=True, slots=True)
class DiffLine:
    """One rendered line of the before/after system-prompt comparison."""

    kind: DiffKind
    text: str


_DIFF_KIND_CLASS: Final[Mapping[DiffKind, str]] = MappingProxyType(
    {"add": "is-add", "del": "is-del", "ctx": "is-ctx", "meta": "is-meta"}
)


def build_prompt_diff(before: str, after: str, *, context_lines: int = 2) -> tuple[DiffLine, ...]:
    """Diff two system prompts into classified lines.

    Pure and string-only so the healed prompt -- which is LLM output -- is
    never parsed, interpolated or executed on its way to the screen; the
    renderer escapes each line's text before it becomes markup.
    """
    if before.strip() == after.strip():
        return ()

    lines: list[DiffLine] = []
    for raw in difflib.unified_diff(
        before.splitlines(),
        after.splitlines(),
        fromfile="before healing",
        tofile="after healing",
        lineterm="",
        n=context_lines,
    ):
        if raw.startswith(("+++", "---", "@@")):
            lines.append(DiffLine(kind="meta", text=raw))
        elif raw.startswith("+"):
            lines.append(DiffLine(kind="add", text=raw[1:]))
        elif raw.startswith("-"):
            lines.append(DiffLine(kind="del", text=raw[1:]))
        else:
            lines.append(DiffLine(kind="ctx", text=raw[1:] if raw.startswith(" ") else raw))
    return tuple(lines)


def render_prompt_diff(lines: Sequence[DiffLine]) -> None:
    """Render a classified diff. Every line's text is escaped."""
    if not lines:
        st.caption("The healer kept the prompt it was given — there is no textual change to show.")
        return

    body = "".join(
        f'<p class="diff-line {_DIFF_KIND_CLASS[line.kind]}">{html.escape(line.text) or "&nbsp;"}</p>'
        for line in lines
    )
    st.markdown(f'<div class="diff-block">{body}</div>', unsafe_allow_html=True)


def _attempt_movement_figure(points: Sequence[AttemptPoint]) -> go.Figure:
    """Plot each metric across the attempts, leaving unmeasured points absent.

    ``connectgaps`` stays off so a gap reads as a gap: bridging it would draw a
    straight line through a score that was never measured.
    """
    figure = go.Figure()
    for metric, color in METRIC_COLORS.items():
        figure.add_trace(
            go.Scatter(
                x=[point.attempt for point in points],
                y=[point.score(metric) for point in points],
                name=METRIC_LABELS[metric],
                mode="lines+markers",
                connectgaps=False,
                line={"color": color, "width": 2},
                marker={"size": 9, "color": color},
            )
        )
    figure.update_layout(
        **PLOT_LAYOUT,
        height=280,
        yaxis={"range": [0, 1.05], "title": "Score", "gridcolor": PLOT_HAIRLINE},
        xaxis={
            "title": "Healing attempt",
            "tickmode": "array",
            "tickvals": [point.attempt for point in points],
        },
    )
    return figure


def _healing_stat(label: str, value: str, *, tone: str = "") -> str:
    """One stat tile of the healing panel header. ``value`` must be display-safe."""
    classes = f"heal-stat {tone}".strip()
    return (
        f'<div class="{classes}"><strong>{html.escape(value)}</strong>'
        f"<span>{html.escape(label)}</span></div>"
    )


PublishedVerdict = Literal["passed", "failed", "unknown"]

_VERDICT_TRADE_NOTE: Final = (
    "The published attempt scored a lower mean than the first one and passed its category's "
    "verdict, which the higher-scoring attempt did not: the ranking prefers a correct answer "
    "to a better-scoring incorrect one, so this drop is the trade working as intended."
)
_STILL_FAILING_NOTE: Final = (
    "The mean score rose, but the published attempt still failed its category's verdict, so "
    "the rise is not a passing answer."
)


@dataclass(frozen=True, slots=True)
class HealingDelta:
    """How the first-to-published mean score change should be presented."""

    text: str
    tone: str
    note: str


def healing_delta_presentation(delta: float | None, verdict: PublishedVerdict) -> HealingDelta:
    """Frame the mean-score change by the published attempt's verdict, not its sign.

    Tone is read off the verdict because the sign stopped being a proxy for it:
    ``attempt_rank`` ranks passing ahead of mean score, so a negative delta is
    equally the signature of healing degrading an answer *and* of the ranking
    correctly promoting a lower-scoring attempt that passed over a higher-scoring
    one that failed. Painting both red told a viewer healing had regressed in the
    case where it had in fact succeeded.

    An unidentifiable published attempt yields no tone at all. Without the
    verdict neither reading can be demonstrated, and a colour would assert one.
    """
    if delta is None:
        return HealingDelta(text=NOT_MEASURED_LABEL, tone="", note="")

    text = f"{delta:+.3f}"
    if delta == 0.0:
        return HealingDelta(text=text, tone="", note="")

    match verdict:
        case "passed":
            if delta > 0:
                return HealingDelta(text=text, tone="is-up", note="")
            return HealingDelta(text=text, tone="", note=_VERDICT_TRADE_NOTE)
        case "failed":
            if delta > 0:
                return HealingDelta(text=text, tone="", note=_STILL_FAILING_NOTE)
            return HealingDelta(text=text, tone="is-down", note="")
        case "unknown":
            return HealingDelta(text=text, tone="", note="")
        case unreachable:
            assert_never(unreachable)


def published_verdict(points: Sequence[AttemptPoint], best: object) -> PublishedVerdict:
    """Whether the attempt the report published passed, read from the trail.

    ``best`` is whatever the report carried, so it is matched rather than
    trusted: an absent, non-integer or unmatched attempt number leaves the
    verdict genuinely unknown, which is a third answer and not a failure.
    """
    if isinstance(best, bool) or not isinstance(best, int):
        return "unknown"
    for point in points:
        if point.attempt == best:
            return "passed" if point.passed else "failed"
    return "unknown"


def render_healing_panel(
    final_report: Mapping[str, object],
    *,
    key_prefix: str,
    baseline_prompt: str | None = None,
    healed_prompt: str | None = None,
) -> None:
    """Promote the self-healing loop to a first-class panel.

    This is the only place a viewer can see that the returned answer is the
    *best* attempt rather than the last, which is why the score change is shown
    signed rather than as an improvement figure: it is not always an improvement.

    A negative figure has two distinct causes that the sign cannot separate --
    healing genuinely degrading the answer, and ``attempt_rank`` ranking the
    category verdict ahead of the mean, so publishing a lower-scoring attempt
    that passed over a higher-scoring one that failed. The second is a success,
    so the verdict of the published attempt rather than the sign decides how the
    figure is framed; see ``healing_delta_presentation``.
    """
    points = parse_attempts(final_report)
    if not points:
        return

    best = final_report.get("best_attempt")
    delta = parse_score(final_report.get("healing_score_delta"))
    first_mean = parse_score(final_report.get("first_mean_score"))
    best_mean = parse_score(final_report.get("best_mean_score"))
    presented = healing_delta_presentation(delta, published_verdict(points, best))

    stats = "".join(
        (
            _healing_stat("attempts run", str(len(points))),
            _healing_stat("best attempt", f"#{best}" if isinstance(best, int) else "—"),
            _healing_stat("first mean score", format_score(first_mean)),
            _healing_stat("best mean score", format_score(best_mean)),
            _healing_stat("mean score change", presented.text, tone=presented.tone),
        )
    )
    note = f'<p class="heal-sub">{html.escape(presented.note)}</p>' if presented.note else ""
    st.markdown(
        f"""
        <div class="heal-panel">
            <p class="heal-title">🔧 Self-healing loop engaged</p>
            <p class="heal-sub">
                The evaluator rejected an answer, the healer rewrote the system prompt, and QA ran again.
                The answer shown above is the best attempt, not necessarily the last one.
            </p>
            <div class="heal-stats">{stats}</div>
            {note}
        </div>
        """,
        unsafe_allow_html=True,
    )

    movement_col, trail_col = st.columns([1, 1])
    with movement_col:
        st.markdown("**Score movement per attempt**")
        st.plotly_chart(
            _attempt_movement_figure(points),
            width="stretch",
            config={"displayModeBar": False},
            key=f"{key_prefix}_heal_movement",
        )
    with trail_col:
        st.markdown("**Per-attempt measurements**")
        render_attempt_trail(final_report)

    if baseline_prompt is None or healed_prompt is None:
        st.caption(
            "The system prompts are not part of the API response, so the "
            "before/after rewrite cannot be shown in API-backed mode."
        )
        return

    st.markdown("**System prompt, before → after healing**")
    render_prompt_diff(build_prompt_diff(baseline_prompt, healed_prompt))
    with st.expander("Full healed system prompt", key=f"{key_prefix}_healed_prompt"):
        # st.code renders text verbatim and never interprets HTML or markdown.
        st.code(healed_prompt, language=None)


def render_attempt_trail(final_report: Mapping[str, object]) -> None:
    """Show every healing attempt and what the loop actually bought."""
    points = parse_attempts(final_report)
    if not points:
        return

    rows = [
        "| Attempt | Faithfulness | Relevance | Context precision | Mean | Eval | Passed |",
        "|---|---|---|---|---|---|---|",
    ]
    for point in points:
        cells = (
            f"#{point.attempt}",
            format_score(point.faithfulness),
            format_score(point.relevance),
            format_score(point.context_precision),
            format_score(point.mean_score),
            point.eval_status,
            "✅" if point.passed else "—",
        )
        rows.append("| " + " | ".join(cells) + " |")
    # Markdown only: every cell above is a number or a backend status token.
    st.markdown("\n".join(rows))


def celebrate_evaluation_pass(*, first_try: bool) -> None:
    """Success feedback, with the confetti reserved for an unaided pass.

    ``st.balloons`` used to fire on every pass, including one that took two
    paid healing attempts to reach -- which rewarded the loop for failing
    twice. The banner still appears either way.
    """
    if first_try:
        st.balloons()
    headline = (
        "🎉 Quality bar cleared first try — your answer is grounded and on-topic!"
        if first_try
        else "✅ Quality bar cleared after self-healing — the best attempt meets the bar."
    )
    st.markdown(f'<div class="pass-banner">{html.escape(headline)}</div>', unsafe_allow_html=True)


# --- Source citations ----------------------------------------------------


@dataclass(frozen=True, slots=True)
class SourceRecord:
    """One retrieved chunk, with whatever provenance the backend supplied."""

    content: str
    source: str | None = None
    chunk_id: str | None = None
    similarity: float | None = None

    @property
    def display_source(self) -> str:
        """The filename to cite, or an honest placeholder."""
        if not self.source:
            return "unknown source"
        return Path(self.source).name or self.source


def _text_of(raw: object, keys: Sequence[str]) -> str | None:
    """First non-empty string found under ``keys``, by item or attribute."""
    for key in keys:
        value = raw.get(key) if isinstance(raw, Mapping) else getattr(raw, key, None)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _metadata_of(raw: object) -> Mapping[str, object]:
    """The chunk's metadata mapping, however the backend nested it."""
    value = raw.get("metadata") if isinstance(raw, Mapping) else getattr(raw, "metadata", None)
    return value if isinstance(value, Mapping) else {}


def normalise_source_records(raw: object) -> tuple[SourceRecord, ...]:
    """Normalise whatever the backend sent into citation records.

    Three shapes are live at once and all three must render: a plain
    ``list[str]`` (today's ``retrieved_chunks`` and the API response model), a
    ``list[dict]`` from ``RAGRetriever.retrieve_with_sources``, and a LangChain
    ``Document`` carrying ``similarity_score`` in its metadata. Anything that
    yields no text at all is dropped rather than rendered as an empty card.
    """
    if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        return ()

    records: list[SourceRecord] = []
    for item in raw:
        if isinstance(item, str):
            text = item.strip()
            if text:
                records.append(SourceRecord(content=text))
            continue

        content = _text_of(item, ("content", "page_content", "text"))
        if content is None:
            continue
        metadata = _metadata_of(item)
        records.append(
            SourceRecord(
                content=content,
                source=_text_of(item, ("source", "source_file"))
                or _text_of(metadata, ("source_file", "source")),
                chunk_id=_text_of(item, ("chunk_id",)) or _text_of(metadata, ("chunk_id",)),
                similarity=parse_score(
                    item.get("similarity_score") if isinstance(item, Mapping) else None
                )
                or parse_score(metadata.get("similarity_score"))
                or parse_score(item.get("score") if isinstance(item, Mapping) else None),
            )
        )
    return tuple(records)


def render_source_cards(records: Sequence[SourceRecord], *, excerpt_chars: int = 700) -> None:
    """Render citation cards. Every field is escaped before it becomes markup."""
    if not records:
        st.caption("Retrieval returned nothing for this question.")
        return

    for index, record in enumerate(records, start=1):
        if record.similarity is None:
            chip = f'<span class="source-chip is-unmeasured">score {NOT_MEASURED_LABEL}</span>'
        else:
            chip = f'<span class="source-chip">similarity {record.similarity:.3f}</span>'
        locator = (
            f'<span class="source-chip is-unmeasured">{html.escape(record.chunk_id)}</span>'
            if record.chunk_id
            else ""
        )
        excerpt = record.content[:excerpt_chars]
        if len(record.content) > excerpt_chars:
            excerpt += " …"
        st.markdown(
            f"""
            <div class="source-card" style="animation-delay:{index * 0.04:.2f}s">
                <div class="source-head">
                    <span class="source-file">📄 {html.escape(record.display_source)}</span>
                    {chip}{locator}
                </div>
                <p class="source-body">{html.escape(excerpt)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# --- Live stage tracker --------------------------------------------------

StageState = Literal["idle", "running", "done", "failed"]


@dataclass(frozen=True, slots=True)
class StageSpec:
    """One graph node as the progress panel presents it."""

    node: str
    label: str
    note: str


PIPELINE_STAGES: Final[tuple[StageSpec, ...]] = (
    StageSpec("ingestion", "Ingestion", "index the corpus into Qdrant"),
    StageSpec("qa", "QA + RAG", "retrieve top-k chunks, then generate"),
    StageSpec("eval", "RAGAS eval", "score faithfulness, relevance, precision"),
    StageSpec("healer", "Healer", "rewrite the prompt, only if the bar is missed"),
)

_STAGE_GLYPH: Final[Mapping[StageState, str]] = MappingProxyType(
    {"idle": "○", "done": "✅", "failed": "❌", "running": "⠿"}
)

# Braille spinner, advanced from the wall clock on each redraw rather than by
# CSS, so it costs no animation for a reader who asked for reduced motion.
_SPINNER_FRAMES: Final = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


@dataclass(slots=True)
class StageProgress:
    """Mutable per-node progress: how many times it ran and for how long."""

    state: StageState = "idle"
    runs: int = 0
    seconds: float = 0.0
    started_at: float | None = None


def stage_row_markup(spec: StageSpec, progress: StageProgress, *, now: float) -> str:
    """Build one progress row. All text is author-controlled, then escaped."""
    if progress.state == "running":
        glyph = _SPINNER_FRAMES[int(now * 10) % len(_SPINNER_FRAMES)]
        elapsed = now - progress.started_at if progress.started_at is not None else 0.0
        timing = f"{progress.seconds + elapsed:.1f}s"
    else:
        glyph = _STAGE_GLYPH[progress.state]
        timing = "" if progress.state == "idle" else f"{progress.seconds:.1f}s"

    repeats = f" (run {progress.runs})" if progress.runs > 1 else ""
    state_class = {"idle": "is-idle", "failed": "is-failed"}.get(progress.state, "")
    return (
        f'<div class="stage-row {state_class}">'
        f'<span class="stage-glyph">{glyph}</span>'
        f'<span class="stage-name">{html.escape(spec.label + repeats)}</span>'
        f'<span class="stage-note">{html.escape(spec.note)}</span>'
        f'<span class="stage-time">{timing}</span>'
        "</div>"
    )


@dataclass(slots=True)
class StageTracker:
    """Per-agent progress panel that redraws in place as nodes complete.

    Replaces a single static "Ingestion → QA → Eval → (Healer if needed)" line
    that was printed before the run and never updated, so a two-minute run
    looked identical at second 1 and second 119.
    """

    slot: DeltaGenerator = field(default_factory=st.empty)
    progress: dict[str, StageProgress] = field(init=False)

    def __post_init__(self) -> None:
        self.progress = {spec.node: StageProgress() for spec in PIPELINE_STAGES}
        self.redraw()

    def start(self, node: str) -> None:
        entry = self.progress.get(node)
        if entry is None:
            return
        entry.state = "running"
        entry.runs += 1
        entry.started_at = time.monotonic()
        self.redraw()

    def finish(self, node: str, seconds: float, *, failed: bool = False) -> None:
        entry = self.progress.get(node)
        if entry is None:
            return
        entry.state = "failed" if failed else "done"
        entry.seconds += seconds
        entry.started_at = None
        self.redraw()

    def skip_idle(self) -> None:
        """Mark every still-idle node as not needed, now that the run is over."""
        for entry in self.progress.values():
            if entry.state == "running":
                entry.state = "done"
                entry.started_at = None
        self.redraw()

    def redraw(self) -> None:
        now = time.monotonic()
        rows = "".join(
            stage_row_markup(spec, self.progress[spec.node], now=now) for spec in PIPELINE_STAGES
        )
        self.slot.markdown(rows, unsafe_allow_html=True)


# --- Live answer --------------------------------------------------------


@dataclass(slots=True)
class AnswerDraft:
    """The answer text built so far, and the attempt that is writing it.

    Healing answers the same question a second time, so the retry's first token
    discards what the previous attempt wrote rather than appending to it --
    otherwise a viewer watches two complete answers fuse into one run-on blob.
    """

    attempt: int = 0
    text: str = ""

    def push(self, token: str, *, attempt: int) -> str:
        """Append one token, restarting the text when a new attempt begins."""
        if attempt != self.attempt:
            self.attempt = attempt
            self.text = ""
        self.text += token
        return self.text


@dataclass(slots=True)
class AnswerStream:
    """Draws QA tokens into one placeholder while the run is still going.

    Writes are deferred to ``draw`` so a drained batch of tokens costs one
    redraw rather than one per token: every write is a websocket frame, and the
    caller polls on an interval that collects dozens of them.
    """

    slot: DeltaGenerator = field(default_factory=st.empty)
    draft: AnswerDraft = field(default_factory=AnswerDraft)
    undrawn: bool = False

    def accept(self, token: str, *, attempt: int) -> None:
        self.draft.push(token, attempt=attempt)
        self.undrawn = True

    def draw(self) -> None:
        if not self.undrawn:
            return
        self.undrawn = False
        # unsafe_allow_html stays at its default False, so a half-written answer
        # is formatted and never interpreted as markup -- the same guarantee
        # ``render_answer_box`` gives the finished one.
        self.slot.markdown(self.draft.text)

    def clear(self) -> None:
        """Drop the live text, now that the finished answer card owns it."""
        self.draft = AnswerDraft()
        self.undrawn = False
        self.slot.empty()


@dataclass(frozen=True, slots=True)
class LiveRun:
    """The two surfaces an in-process run redraws while it is still running.

    Carried as one value because they are written from the same poll loop and
    are both absent together: an API-backed run exposes neither.
    """

    stages: StageTracker
    answer: AnswerStream


# --- Knowledge base -----------------------------------------------------


def get_sample_docs_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "sample_docs"


@dataclass(frozen=True, slots=True)
class CorpusDocument:
    """One file on disk that ingestion will pick up."""

    name: str
    size_bytes: int

    @property
    def size_label(self) -> str:
        if self.size_bytes < _BYTES_PER_MIB:
            return f"{self.size_bytes / 1024:.1f} KB"
        return f"{self.size_bytes / _BYTES_PER_MIB:.2f} MB"


def corpus_documents(directory: Path | None = None) -> tuple[CorpusDocument, ...]:
    """List the ingestible files in the corpus directory, cheaply.

    Filesystem only, with no vector-store call, so the knowledge-base tab can
    render its document list without loading the embedding model.
    """
    target = get_sample_docs_dir() if directory is None else directory
    if not target.is_dir():
        return ()
    return tuple(
        CorpusDocument(name=path.name, size_bytes=path.stat().st_size)
        for path in sorted(target.iterdir())
        if path.is_file() and path.suffix.lower() in ALLOWED_UPLOAD_SUFFIXES
    )


# --- Uploads -------------------------------------------------------------


class UploadedDocument(Protocol):
    """The slice of Streamlit's UploadedFile this module needs."""

    name: str
    size: int

    def getvalue(self) -> bytes: ...


@dataclass(frozen=True, slots=True)
class UploadResult:
    """What was written, what was replaced, and why anything else was not."""

    saved: tuple[str, ...] = ()
    overwritten: tuple[str, ...] = ()
    needs_confirmation: tuple[str, ...] = ()
    rejected: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class UploadDecision:
    """The verdict on one uploaded file, before anything touches the disk."""

    source_name: str
    destination: Path | None
    rejection: str | None
    overwrites: bool


def _resolve_upload_destination(raw_name: str, target: Path) -> Path:
    """Map an attacker-controlled upload name onto a path inside ``target``.

    ``Path("/a/b") / "/tmp/x"`` evaluates to ``/tmp/x``, so the old
    ``target / uploaded.name`` let an absolute or ``../``-laden name escape the
    corpus directory entirely. ``Path(name).name`` strips every directory
    component and any drive root, the suffix is checked here because the
    uploader's ``type=`` argument is a browser-side hint only, and the
    containment assertion is the backstop for anything the first two missed.
    """
    name = Path(raw_name.strip()).name
    if not name or name in {".", ".."}:
        raise ValueError("the filename is empty after sanitisation")
    if Path(name).suffix.lower() not in ALLOWED_UPLOAD_SUFFIXES:
        raise ValueError("only .pdf and .txt files are accepted")
    destination = (target / name).resolve()
    if not destination.is_relative_to(target.resolve()):
        raise ValueError("the filename resolves outside the knowledge base")
    return destination


def describe_size_limit(max_bytes: int = MAX_UPLOAD_BYTES) -> str:
    """Render the upload ceiling the way the rejection message states it."""
    return f"{max_bytes / _BYTES_PER_MIB:.0f} MB"


def plan_upload(
    raw_name: str,
    size_bytes: int,
    target: Path,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> UploadDecision:
    """Decide one upload's fate without writing anything.

    Separated from the write so the size ceiling and the overwrite question can
    both be answered -- and unit-tested -- before a single byte lands in the
    corpus directory.
    """
    try:
        destination = _resolve_upload_destination(raw_name, target)
    except ValueError as exc:
        return UploadDecision(
            source_name=raw_name, destination=None, rejection=str(exc), overwrites=False
        )

    if size_bytes > max_bytes:
        actual = f"{size_bytes / _BYTES_PER_MIB:.1f} MB"
        return UploadDecision(
            source_name=raw_name,
            destination=None,
            rejection=f"it is {actual}, over the {describe_size_limit(max_bytes)} limit",
            overwrites=False,
        )
    if size_bytes == 0:
        return UploadDecision(
            source_name=raw_name, destination=None, rejection="the file is empty", overwrites=False
        )

    return UploadDecision(
        source_name=raw_name,
        destination=destination,
        rejection=None,
        overwrites=destination.exists(),
    )


def save_uploaded_documents(
    uploaded_files: Sequence[UploadedDocument] | None,
    *,
    allow_overwrite: bool = False,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> UploadResult:
    """Persist uploaded PDF/TXT files into data/sample_docs/.

    A name that already exists is held back rather than silently replacing the
    document underneath it, because the corpus is what every answer is graded
    against: an accidental overwrite changes every future score with no trace.
    """
    if not uploaded_files:
        return UploadResult()

    target = get_sample_docs_dir()
    target.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    overwritten: list[str] = []
    blocked: list[str] = []
    rejected: list[str] = []

    for uploaded in uploaded_files:
        payload = uploaded.getvalue()
        decision = plan_upload(uploaded.name, len(payload), target, max_bytes=max_bytes)
        if decision.destination is None:
            rejected.append(f"{uploaded.name} — {decision.rejection}")
            continue
        if decision.overwrites and not allow_overwrite:
            blocked.append(decision.destination.name)
            continue

        decision.destination.write_bytes(payload)
        if decision.overwrites:
            overwritten.append(decision.destination.name)
        else:
            saved.append(decision.destination.name)

    return UploadResult(
        saved=tuple(saved),
        overwritten=tuple(overwritten),
        needs_confirmation=tuple(blocked),
        rejected=tuple(rejected),
    )


def render_upload_panel(*, key_prefix: str = "upload") -> None:
    """Upload PDFs/TXT into data/sample_docs/. Unique key_prefix per placement."""
    st.caption(
        f"PDF or TXT, up to {describe_size_limit()} each. The next pipeline run "
        "re-indexes everything."
    )
    uploads = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"{key_prefix}_file_uploader",
    )

    target = get_sample_docs_dir()
    pending = [plan_upload(item.name, item.size, target) for item in uploads or []]
    clashes = [
        decision.destination.name
        for decision in pending
        if decision.overwrites and decision.destination is not None
    ]
    if clashes:
        st.warning(
            "Already in the knowledge base: "
            + ", ".join(f"`{name}`" for name in sorted(set(clashes)))
            + ". Tick the box below to replace them."
        )
    allow_overwrite = st.checkbox(
        "Replace existing documents with the same filename",
        value=False,
        key=f"{key_prefix}_allow_overwrite",
    )

    if not uploads or not st.button(
        "Save to knowledge base",
        width="stretch",
        key=f"{key_prefix}_save_upload_btn",
    ):
        return

    outcome = save_uploaded_documents(uploads, allow_overwrite=allow_overwrite)
    if outcome.saved:
        st.success(f"Saved {len(outcome.saved)} new file(s): {', '.join(outcome.saved)}")
    if outcome.overwritten:
        st.success(f"Replaced {len(outcome.overwritten)} file(s): {', '.join(outcome.overwritten)}")
    if outcome.saved or outcome.overwritten:
        st.caption("Run the pipeline again to ingest the new content into Qdrant.")
    for name in outcome.needs_confirmation:
        st.warning(f"Kept the existing `{name}` — tick the replace box to overwrite it.")
    for rejection in outcome.rejected:
        st.error(f"Rejected {rejection}")
