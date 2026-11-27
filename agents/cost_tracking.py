"""Turn an OpenAI response's usage metadata into priced, accumulable totals.

Three facts about langchain's ``usage_metadata`` drive every decision here, and
getting any of them wrong overstates the bill:

1. ``cached_tokens`` is a *subset* of ``input_tokens``, not an addition, so it
   is handed to :meth:`ModelCaps.cost_usd` which prices the cached part cheaply
   and the remainder at full rate.
2. ``reasoning`` tokens are *billed as output tokens* and are already counted
   inside ``output_tokens``. They are recorded separately for observability and
   deliberately never added to the priced output count.
3. Both nested detail dicts are optional, and a provider that reports no usage
   at all is normal (a streamed call, a stubbed client, an older API shape).

The last point is why a missing measurement is ``None`` rather than a zeroed
:class:`TokenUsage`: this pipeline's standing invariant is that a failure is
never recorded as a confident zero, and a free-looking run is exactly the lie
that invariant exists to prevent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from agents.model_config import caps_for

# Keys langchain-openai writes into ``usage_metadata``. Spelled out as constants
# because a typo in any of them is silent: the ``.get`` default would simply
# report zero tokens and a free call.
_INPUT_KEY: Final = "input_tokens"
_OUTPUT_KEY: Final = "output_tokens"
_INPUT_DETAILS_KEY: Final = "input_token_details"
_OUTPUT_DETAILS_KEY: Final = "output_token_details"
_CACHE_READ_KEY: Final = "cache_read"
_REASONING_KEY: Final = "reasoning"

_USAGE_ATTRIBUTE: Final = "usage_metadata"


@dataclass(frozen=True, slots=True)
class TokenUsage:
    """One or more priced model calls, aggregated.

    ``cost_usd`` is a plain ``float`` rather than ``float | None``: an instance
    only ever exists for a call whose usage *was* reported, and every model this
    pipeline can resolve has a verified price in ``MODEL_CAPS``. Absence is
    modelled one level up, by the absence of a ``TokenUsage``.
    """

    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cost_usd: float

    def merge(self, other: TokenUsage) -> TokenUsage:
        """Add another call's usage to this one.

        Costs are summed rather than recomputed from the token totals, because
        a single run can mix models at different prices (the cheap QA model and
        the reasoning healer), and re-pricing a mixed total at one rate would be
        wrong for whichever model lost the coin toss.
        """
        return TokenUsage(
            input_tokens=self.input_tokens + other.input_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            cost_usd=self.cost_usd + other.cost_usd,
        )


def _token_count(source: object, key: str) -> int:
    """Read one token count out of untrusted provider metadata.

    Anything that is not a non-negative ``int`` reads as zero. ``bool`` is
    excluded explicitly because it is an ``int`` subclass, so ``True`` would
    otherwise be billed as one token.
    """
    if not isinstance(source, dict):
        return 0
    value = source.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(value, 0)


def read_usage(response: object, model: str) -> TokenUsage | None:
    """Price one chat response, or return None when it reported no usage.

    ``getattr`` rather than attribute access: the agents accept any object with
    ``.content``, and a response type without ``usage_metadata`` is a missing
    measurement, not an error worth failing a paid run over.
    """
    metadata = getattr(response, _USAGE_ATTRIBUTE, None)
    if not isinstance(metadata, dict):
        return None

    input_tokens = _token_count(metadata, _INPUT_KEY)
    output_tokens = _token_count(metadata, _OUTPUT_KEY)
    cached_tokens = _token_count(metadata.get(_INPUT_DETAILS_KEY), _CACHE_READ_KEY)
    reasoning_tokens = _token_count(metadata.get(_OUTPUT_DETAILS_KEY), _REASONING_KEY)

    # A metadata dict present but empty of counts means the provider answered
    # the question "how many tokens?" with "none", which is not a measurement.
    if input_tokens == 0 and output_tokens == 0:
        return None

    # Clamped because the cache-read count arrives from the provider
    # independently of the input total; a cached figure larger than the input it
    # is a subset of would otherwise discount tokens that were never sent.
    cached_tokens = min(cached_tokens, input_tokens)

    return TokenUsage(
        input_tokens=input_tokens,
        cached_tokens=cached_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        cost_usd=caps_for(model).cost_usd(
            input_tokens=input_tokens,
            cached_tokens=cached_tokens,
            # Reasoning tokens are billed as output tokens and are already part
            # of ``output_tokens``; adding them here would double-bill them.
            output_tokens=output_tokens,
        ),
    )


def usage_delta(state: object, usage: TokenUsage | None) -> dict[str, object]:
    """Return the state keys that record ``usage`` on top of the running totals.

    An empty dict when there is nothing to record, so a node returns no cost
    keys at all rather than writing zeros over what earlier calls measured.
    The token channels are plain last-value channels, so the running total is
    read and rewritten here instead of being reduced by LangGraph -- only one
    node writes them per super-step, which is what makes that safe.
    """
    if usage is None:
        return {}

    running = _running_total(state)
    total = usage if running is None else running.merge(usage)
    return {
        "input_tokens": total.input_tokens,
        "cached_tokens": total.cached_tokens,
        "output_tokens": total.output_tokens,
        "reasoning_tokens": total.reasoning_tokens,
        "cost_usd": total.cost_usd,
    }


def _running_total(state: object) -> TokenUsage | None:
    """Read the totals already on the state, or None when nothing is recorded.

    A ``cost_usd`` of ``None`` is the signal that no call has been priced yet,
    so the token counts beside it are not treated as a measurement either.
    """
    if not isinstance(state, dict):
        return None
    cost = state.get("cost_usd")
    if not isinstance(cost, float):
        return None
    return TokenUsage(
        input_tokens=_token_count(state, "input_tokens"),
        cached_tokens=_token_count(state, "cached_tokens"),
        output_tokens=_token_count(state, "output_tokens"),
        reasoning_tokens=_token_count(state, "reasoning_tokens"),
        cost_usd=cost,
    )
