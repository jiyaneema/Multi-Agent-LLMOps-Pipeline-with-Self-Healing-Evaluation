"""Capability-validated construction of the OpenAI chat models this pipeline uses.

``ChatOpenAI`` does not protect callers from sending a parameter the target model
rejects. ``validate_temperature`` strips ``temperature`` only when the model name
starts with ``"gpt-5"``, so a ``gpt-6-*`` model receives it verbatim and the API
answers 400. ``reasoning_effort`` is an unvalidated ``str``, so an effort that is
legal on one model and rejected by another also fails only at request time, after
money and latency have been spent.

This module front-loads both checks against a table of verified capabilities, so
an illegal combination raises a local ``ValueError`` naming the offending model
instead of surfacing as an opaque upstream 400. The same table carries per-token
prices, which keeps cost accounting honest: a model may only be used if its cost
is known.

Omitting a parameter at construction is not by itself enough to keep it out of
the request, so the table also decides *which client class* may hold a model --
see :func:`chat_model_class`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Literal

from langchain_openai import ChatOpenAI

if TYPE_CHECKING:
    from collections.abc import Mapping

Role = Literal["qa", "judge", "healer"]


@dataclass(frozen=True, slots=True)
class ModelCaps:
    """What one model accepts, and what it costs per million tokens."""

    supports_temperature: bool
    efforts: frozenset[str]
    input_per_mtok: float
    cached_input_per_mtok: float
    output_per_mtok: float

    def cost_usd(self, *, input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
        """Price one call.

        ``cached_tokens`` is the subset of ``input_tokens`` served from the prompt
        cache, so it is billed at the cheaper rate and removed from the full-price
        remainder rather than added on top.
        """
        billed_fresh = max(input_tokens - cached_tokens, 0)
        return (
            billed_fresh * self.input_per_mtok
            + cached_tokens * self.cached_input_per_mtok
            + output_tokens * self.output_per_mtok
        ) / 1_000_000


# Prices and effort levels verified against the OpenAI model reference and the
# profile table langchain-openai ships in ``langchain_openai/data/_profiles.py``.
# Every GPT-6 model rejects ``temperature``; the gpt-6.2 family additionally
# rejects ``reasoning_effort="none"``, which is why the sets differ per row.
_STANDARD_EFFORTS: Final = frozenset({"none", "low", "medium", "high", "xhigh", "max"})
_NO_NONE_EFFORTS: Final = _STANDARD_EFFORTS - {"none"}

MODEL_CAPS: Final[Mapping[str, ModelCaps]] = MappingProxyType(
    {
        "gpt-6-luna": ModelCaps(False, _STANDARD_EFFORTS, 0.10, 0.01, 0.50),
        "gpt-6.1-terra": ModelCaps(False, _STANDARD_EFFORTS, 1.00, 0.05, 5.00),
        "gpt-6-sol": ModelCaps(False, _STANDARD_EFFORTS, 2.00, 0.20, 10.00),
        "gpt-6.1-sol": ModelCaps(False, _NO_NONE_EFFORTS, 2.00, 0.10, 10.00),
        "gpt-6.2-sol": ModelCaps(False, _NO_NONE_EFFORTS, 2.00, 0.10, 10.00),
    }
)

# The QA node runs on every request and on every healing retry, so it takes the
# cheapest model at the cheapest effort. The judge and healer run less often and
# are the two calls whose quality decides whether the loop converges, so they pay
# for reasoning. Effort is a separate env var per role because raising it is the
# first thing to try when answers are weak, and it is cheaper than a model swap.
_ROLE_DEFAULTS: Final[Mapping[Role, tuple[str, str]]] = MappingProxyType(
    {
        "qa": ("gpt-6-luna", "none"),
        "judge": ("gpt-6-sol", "medium"),
        "healer": ("gpt-6-sol", "high"),
    }
)

REQUEST_TIMEOUT_SECONDS: Final = 60
MAX_RETRIES: Final = 2


def resolve_model(role: Role) -> tuple[str, str]:
    """Return the ``(model, reasoning_effort)`` configured for ``role``.

    Read at call time rather than import time so tests and ``.env`` edits take
    effect without reimporting the agent modules.
    """
    default_model, default_effort = _ROLE_DEFAULTS[role]
    prefix = role.upper()
    model = os.getenv(f"{prefix}_MODEL", default_model).strip() or default_model
    effort = os.getenv(f"{prefix}_REASONING_EFFORT", default_effort).strip() or default_effort

    caps = MODEL_CAPS.get(model)
    if caps is None:
        known = ", ".join(sorted(MODEL_CAPS))
        raise ValueError(
            f"{prefix}_MODEL={model!r} is not in the capability table. "
            f"Add it with verified pricing and effort levels, or use one of: {known}"
        )
    if effort not in caps.efforts:
        allowed = ", ".join(sorted(caps.efforts))
        raise ValueError(
            f"{prefix}_REASONING_EFFORT={effort!r} is rejected by {model}. Allowed: {allowed}"
        )
    return model, effort


def caps_for(model: str) -> ModelCaps:
    """Look up a model's capabilities, raising rather than guessing a price."""
    caps = MODEL_CAPS.get(model)
    if caps is None:
        raise ValueError(f"No capability entry for {model!r}, so its cost cannot be computed")
    return caps


def chat_kwargs(role: Role) -> dict[str, Any]:
    """Build the validated ``ChatOpenAI`` kwargs for ``role``.

    Returns kwargs instead of a constructed client because the agent nodes build
    their model inside the node body, which is what lets tests substitute a fake
    class after import.

    The value type is ``Any`` rather than ``object`` because this dict is splatted
    into a constructor whose parameters are all narrower than ``object``.
    """
    model, effort = resolve_model(role)
    kwargs: dict[str, Any] = {
        "model": model,
        "reasoning_effort": effort,
        "timeout": REQUEST_TIMEOUT_SECONDS,
        "max_retries": MAX_RETRIES,
    }
    if caps_for(model).supports_temperature:
        kwargs["temperature"] = 0.0
    return kwargs


class TemperaturePinnedChatOpenAI(ChatOpenAI):
    """A chat client that drops the one assignment its model cannot honour.

    ``temperature`` is a plain mutable pydantic field, so leaving it out of the
    constructor kwargs only keeps it out of the *first* payload. RAGAS'
    ``LangchainLLMWrapper`` assigns it on the client it was handed before every
    single call (``ragas/llms/base.py`` L241 sync, L293 async), which is how a
    judge built with no temperature at all still sent one. The gpt-6 family
    answers any explicit value with ``400 invalid_request_error`` /
    ``code: unsupported_value``, ``param: temperature``: "Unsupported value:
    'temperature' does not support 0.01 with this model. Only the default (1)
    value is supported." Every judge call in this pipeline failed that way.

    Ignoring the assignment is what makes the client honest rather than lenient:
    for a model whose caps say ``supports_temperature=False`` the unset default
    is the only state the API will accept, so there is nothing to preserve.
    langchain already does exactly this for gpt-5 in ``validate_temperature``;
    this extends the same protection past construction, where the gap was.

    RAGAS' own ``bypass_temperature`` flag is deliberately not used instead: its
    synchronous ``generate_text`` path ignores the flag, so it would leave the
    hole half-open and make the guarantee depend on which RAGAS code path ran.
    """

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "temperature":
            return
        super().__setattr__(name, value)


def chat_model_class(model: str) -> type[ChatOpenAI]:
    """Return the client class allowed to hold ``model``.

    Keyed on the model rather than the role so that every role, and any future
    one, inherits the same protection from the one capability table.
    """
    if caps_for(model).supports_temperature:
        return ChatOpenAI
    return TemperaturePinnedChatOpenAI
