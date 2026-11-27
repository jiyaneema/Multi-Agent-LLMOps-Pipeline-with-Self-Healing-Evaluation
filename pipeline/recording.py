"""What a finished run leaves behind: a history row and maybe a better prompt.

Both recorders return a log line instead of raising. By the time they run the
provider calls have been made and the answer exists, so a full disk or a locked
database must cost the operator a record -- never the caller their answer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pipeline.scoring import mean_of, metric_scores
from prompts.store import save_prompt, store_enabled
from storage.history import save_run

if TYPE_CHECKING:
    from pipeline.state import PipelineState


def remember_healed_prompt(best: PipelineState) -> str | None:
    """Store the prompt behind a winning healed attempt, or say why it was not.

    Only a *healed* attempt is stored: attempt 0 ran the prompt the run started
    from, which is either the default or already the best record in the store,
    so writing it back would fill the store with duplicates. Returns a log line
    when something happened, and None when there was nothing to do.
    """
    if not store_enabled() or best["healing_attempts"] == 0:
        return None

    mean = mean_of(metric_scores(best))
    if mean is None:
        return "⚠️ Prompt store: the winning attempt has no mean score, so it was not stored"

    # Broad by intent: the boundary around the prompt-store filesystem. Losing
    # a record is a lost optimisation; raising here would throw away the answer
    # the caller has already paid for.
    try:
        stored = save_prompt(best["system_prompt"], mean)
    except Exception as exc:
        return f"⚠️ Prompt store: could not store the healed prompt — {type(exc).__name__}: {exc}"
    return f"📝 Prompt store: healed prompt saved as v{stored.version} (mean {mean:.2f})"


def persist(state: PipelineState) -> str:
    """Write the finished run to the history database, reporting either way."""
    # Broad by intent: the boundary around SQLite. A run that cannot be recorded
    # has still been paid for and must still be returned to the caller.
    try:
        run_id = save_run(state)
    except Exception as exc:
        return f"⚠️ Run history: not recorded — {type(exc).__name__}: {exc}"
    return f"💾 Run history: saved as run {run_id}"


def record(state: PipelineState) -> PipelineState:
    """Return ``state`` with the post-run recording lines appended to its log.

    A new list, not an append: ``state`` is a shallow copy of a LangGraph
    snapshot, so its ``pipeline_log`` is still the list object backing the
    channel. Appending in place is the same double-logging bug the node delta
    contract exists to prevent, one layer further out.
    """
    lines = [line for line in (remember_healed_prompt(state), persist(state)) if line]
    if not lines:
        return state

    recorded = state.copy()
    recorded["pipeline_log"] = [*state["pipeline_log"], *lines]
    return recorded
