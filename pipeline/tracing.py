"""Optional LangSmith tracing setup, isolated from the graph it wraps.

Separated from ``pipeline.graph`` because only *setup* belongs in a guarded
block: an earlier version wrapped the whole pipeline in the same ``try`` and
re-ran it from the handler, paying for any failure twice. Keeping the guard in
its own module makes that boundary impossible to widen by accident.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
    from collections.abc import Iterator

# Key formats LangSmith issues today (``lsv2_pt_`` personal, ``lsv2_sk_``
# service) plus the legacy prefix. Gating on ``ls__`` alone silently disabled
# tracing for every key the console hands out now.
LANGSMITH_KEY_PREFIXES: Final = ("lsv2_pt_", "lsv2_sk_", "ls__")

DEFAULT_PROJECT_NAME: Final = "llmops-pipeline"


def _tracing_project() -> str:
    """Return the LangSmith project, honoring both env var spellings."""
    return os.getenv("LANGCHAIN_PROJECT") or os.getenv("LANGSMITH_PROJECT") or DEFAULT_PROJECT_NAME


def _langsmith_key() -> str | None:
    """Return the LangSmith key when it looks like a key LangSmith issues."""
    key = os.getenv("LANGCHAIN_API_KEY", "").strip()
    if key.startswith(LANGSMITH_KEY_PREFIXES):
        return key
    return None


@contextmanager
def tracing_context() -> Iterator[None]:
    """Run the body inside a LangSmith trace when tracing is configured."""
    if os.getenv("LANGCHAIN_TRACING_V2", "false").strip().lower() != "true":
        yield
        return

    if _langsmith_key() is None:
        print(
            "⚠️ LangSmith tracing requested but LANGCHAIN_API_KEY is missing or is "
            f"not one of {', '.join(LANGSMITH_KEY_PREFIXES)} — running without tracing"
        )
        yield
        return

    # Broad by intent: the boundary around an optional third-party integration.
    try:
        from langchain_core.tracers.context import tracing_v2_enabled  # noqa: PLC0415

        tracer = tracing_v2_enabled(project_name=_tracing_project())
    except Exception as exc:
        print(f"⚠️ LangSmith tracing unavailable: {exc} — running without tracing")
        yield
        return

    with tracer:
        yield
