"""What the API publishes about itself, and the log it publishes it alongside.

Split out of ``api.main`` so the composition root stays one readable screen.
This module owns what a caller can learn about the *deployment* rather than
about its own question. ``/version`` and ``/metrics`` resolve every value they
publish from the code that uses it, so neither can drift from the running
pipeline, and an empty history answers with explicit nulls rather than a
flattering zero.

The one thing a client ever learns about a failure is a correlation id, which
is why every log record is a single JSON object carrying that id: the id in the
response body is the grep key for the line that holds the traceback.

``build_router`` is handed the limiter, the key guard and the error funnel
rather than importing them, because those three belong to the composition root
and reaching back for them would make these two modules import each other.
"""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Annotated, Final

from fastapi import APIRouter, Depends, HTTPException, Path, Query, Request, status
from pydantic import BaseModel, Field
from slowapi import Limiter
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agents.eval_agent import METRIC_THRESHOLDS
from agents.ingestion_agent import shared_vector_store
from agents.model_config import Role, resolve_model
from rag.embedder import EMBEDDING_MODEL_NAME
from storage.history import get_run, list_runs, summary_stats
from storage.records import RunRecord, SummaryStats

# The two hooks this module cannot own: the dependency FastAPI resolves to
# decide whether a caller may read stored rows, and the funnel that logs an
# exception and answers with a 500 carrying nothing but a correlation id.
type ApiKeyGuard = Callable[..., None]
type InternalError = Callable[[str], HTTPException]

# Set on every HTTP request by ``RequestLogMiddleware`` and read by both the log
# formatter and the error helpers, so the id a client is told to quote is the id
# that appears in the log line holding the traceback.
_correlation_id: ContextVar[str | None] = ContextVar("correlation_id", default=None)

# Attached to a log record via ``extra=`` by ``_log_request``. None of these
# names collides with a ``LogRecord`` attribute, which logging rejects outright.
REQUEST_LOG_FIELDS: Final = ("method", "path", "status_code", "duration_ms")

API_VERSION: Final = "1.0.0"

# The read-only routes spend nothing and a dashboard polls them, so their limit
# only has to stop a loop from monopolising the SQLite file.
READ_RATE_LIMIT: Final = "60/minute"

DEFAULT_HISTORY_LIMIT: Final = 20

# An uncapped ``limit`` lets one keyed request load every stored run into memory
# and serialise it, which is a denial of service with a valid API key.
MAX_HISTORY_LIMIT: Final = 100

# ``save_run`` ids are a ``uuid4().hex``, so anything longer is a probe and is
# rejected before it reaches a query.
MAX_RUN_ID_CHARS: Final = 64

# ``/metrics`` averages healing attempts over this many of the newest runs and
# publishes the denominator it used. The storage aggregate exposes no AVG for
# that column, and reading the whole table to compute one mean would make this
# route slower every day the service runs.
METRICS_SAMPLE_RUNS: Final = 500

ROLES: Final[tuple[Role, ...]] = ("qa", "judge", "healer")

logger = logging.getLogger(__name__)


def correlation_id_value() -> str:
    """Return this request's log id, minting one when called outside a request.

    A minted id is written back into the context rather than just returned, so
    the record this error is about to write carries the same string the caller
    is handed; without the write-back the client would hold an id that appears
    in no log line anywhere.
    """
    existing = _correlation_id.get()
    if existing is not None:
        return existing
    minted = uuid.uuid4().hex[:12]
    _correlation_id.set(minted)
    return minted


def _safe_message(record: logging.LogRecord) -> str:
    """Interpolate a record, naming a broken format string instead of raising."""
    try:
        return record.getMessage()
    except Exception as exc:
        return f"<unformattable log message: {type(exc).__name__}>"


def _dump(payload: dict[str, object]) -> str:
    """Serialise a log payload, never raising on a value ``json`` cannot encode.

    A formatter that raises loses the record *and* the reason it was written:
    logging swallows the failure, prints its own traceback to stderr and drops
    the message, so the one line an operator needed is the one that never
    arrives.
    """
    try:
        return json.dumps(payload, default=repr)
    except Exception:
        # ``default`` is never consulted for a circular reference, so the
        # fallback stringifies every value before ``json`` ever sees it.
        return json.dumps({str(key): repr(value) for key, value in payload.items()})


class JsonLogFormatter(logging.Formatter):
    """Render one log record as a single JSON object on a single line."""

    def format(self, record: logging.LogRecord) -> str:
        """Build the record's JSON line, stamped with the active correlation id."""
        payload: dict[str, object] = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": _safe_message(record),
            "correlation_id": _correlation_id.get(),
        }
        for field in REQUEST_LOG_FIELDS:
            if hasattr(record, field):
                payload[field] = getattr(record, field)
        if record.exc_info is not None:
            # The traceback lives here and nowhere else: the response body
            # carries the correlation id and nothing more.
            payload["exception"] = self.formatException(record.exc_info)
        return _dump(payload)


def configure_structured_logging() -> None:
    """Give the root logger a handler that emits JSON.

    uvicorn configures its own loggers but leaves the root logger bare, so
    without a handler here every record this application writes is dropped. The
    guard matters under ``--reload``, which re-imports the app into the same
    process and would otherwise print every line once per reload.
    """
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    if any(isinstance(handler.formatter, JsonLogFormatter) for handler in root.handlers):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    root.addHandler(handler)


def _log_request(scope: Scope, status_code: int, started: float) -> None:
    """Write the single structured line that records a finished request.

    Always INFO, even for a 5xx: the failure has already written its own ERROR
    record carrying the same correlation id, so raising this line's level would
    report one incident twice.
    """
    logger.info(
        "%s %s -> %s",
        scope.get("method", "-"),
        scope.get("path", "-"),
        status_code,
        extra={
            "method": scope.get("method", "-"),
            "path": scope.get("path", "-"),
            "status_code": status_code,
            "duration_ms": round((time.perf_counter() - started) * 1000, 2),
        },
    )


class RequestLogMiddleware:
    """Stamp each HTTP request with a correlation id and log how it ended.

    Pure ASGI rather than ``BaseHTTPMiddleware`` because the id lives in a
    ContextVar: ``BaseHTTPMiddleware`` runs the route in a child task, which
    gets a *copy* of the context, so an id minted downstream by the error
    funnel would be invisible to the line written here.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Time one request, capture the status it answered with, and log it."""
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        token = _correlation_id.set(uuid.uuid4().hex[:12])
        started = time.perf_counter()
        # An exception escaping the app never sends a response-start message,
        # and that is exactly the case the log must not record as a 200.
        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR

        async def capture(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, capture)
        finally:
            _log_request(scope, status_code, started)
            _correlation_id.reset(token)


class VersionResponse(BaseModel):
    """What this deployment is actually running.

    Every value is resolved from the code that uses it -- the models from the
    same ``resolve_model`` the agents call, the thresholds from the table the
    evaluator grades against -- so this route cannot drift from the pipeline
    the way a hand-maintained constant would. The role keys match the
    ``*_model`` columns on a stored run, so a client can join the two.
    """

    app_version: str
    models: dict[str, str]
    reasoning_efforts: dict[str, str]
    embedding_model: str
    metric_thresholds: dict[str, float]


class MetricsResponse(BaseModel):
    """Operational counters over the recorded history and the vector store.

    Every mean is ``None`` on an empty store rather than 0.0, for the same
    reason the pipeline's scores are ``float | None``: "nothing has run yet" is
    not "everything scored zero", and that fabricated zero is the one number
    that would make this endpoint not worth reading.
    """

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
    total_tokens: int
    mean_healing_attempts: float | None
    healing_sample_runs: int
    document_count: int


class HistoryPage(BaseModel):
    """The window of stored runs a caller asked for, capped before any query."""

    limit: int = Field(DEFAULT_HISTORY_LIMIT, ge=1, le=MAX_HISTORY_LIMIT)
    offset: int = Field(0, ge=0)


class StoredRun(BaseModel):
    """One recorded run as the API publishes it: everything but the error text.

    The stored ``error`` is dropped rather than forwarded. It is the provider's
    own message, which quotes request fragments and prompt text -- a judge
    outage lands an entire OpenAI 400 payload in that column -- and returning
    it would undo the very redaction the live route's 502 performs.
    ``has_error`` plus ``qa_status`` and ``eval_status`` say what went wrong;
    the text stays in the database and the log, for the operator.
    """

    run_id: str
    created_at: str
    question: str
    reference_answer: str
    generated_answer: str
    faithfulness_score: float | None
    relevance_score: float | None
    context_precision_score: float | None
    evaluation_passed: bool
    healing_attempts: int
    qa_status: str
    eval_status: str
    input_tokens: int
    cached_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cost_usd: float | None
    qa_model: str
    judge_model: str
    healer_model: str
    has_error: bool


class HistoryResponse(BaseModel):
    """One page of recorded runs, newest first, plus the full row count."""

    total_runs: int
    limit: int
    offset: int
    runs: list[StoredRun]


def _published(record: RunRecord) -> StoredRun:
    """Narrow a stored row to the publishable shape.

    The ``pop`` is the redaction and is written to fail loudly: renaming the
    column without revisiting this line raises a KeyError here rather than
    quietly resuming publication of the provider's message.
    """
    fields = asdict(record)
    error = fields.pop("error")
    return StoredRun(**fields, has_error=error is not None)


def _mean_cost(stats: SummaryStats) -> float | None:
    """Spread the recorded spend across every recorded run.

    The denominator is every run rather than only the priced ones: a run whose
    provider reported no usage has an *unknown* cost, and dropping it from the
    denominator would quietly overstate what a run really costs.
    """
    if stats.total_cost_usd is None or stats.total_runs == 0:
        return None
    return stats.total_cost_usd / stats.total_runs


def _mean_healing_attempts(sample: list[RunRecord]) -> float | None:
    """Average healing attempts over the sampled runs, or None when none exist."""
    if not sample:
        return None
    return sum(run.healing_attempts for run in sample) / len(sample)


def _collect_metrics() -> MetricsResponse:
    """Read every number ``/metrics`` publishes, in one worker thread."""
    stats = summary_stats()
    sample = list_runs(limit=METRICS_SAMPLE_RUNS)
    return MetricsResponse(
        total_runs=stats.total_runs,
        passed_runs=stats.passed_runs,
        pass_rate=stats.pass_rate,
        mean_faithfulness=stats.avg_faithfulness,
        mean_relevance=stats.avg_relevance,
        mean_context_precision=stats.avg_context_precision,
        total_cost_usd=stats.total_cost_usd,
        mean_cost_usd=_mean_cost(stats),
        total_input_tokens=stats.total_input_tokens,
        total_output_tokens=stats.total_output_tokens,
        # Cached tokens are a subset of input and reasoning tokens a subset of
        # output, so adding either would count the same token twice.
        total_tokens=stats.total_input_tokens + stats.total_output_tokens,
        mean_healing_attempts=_mean_healing_attempts(sample),
        healing_sample_runs=len(sample),
        document_count=shared_vector_store.get_collection_size(),
    )


def _history_page(page: HistoryPage) -> HistoryResponse:
    """Read one page of runs plus the total row count, in one worker thread."""
    return HistoryResponse(
        total_runs=summary_stats().total_runs,
        limit=page.limit,
        offset=page.offset,
        runs=[_published(record) for record in list_runs(limit=page.limit, offset=page.offset)],
    )


def build_router(
    limiter: Limiter,
    api_key_guard: ApiKeyGuard,
    internal_error: InternalError,
) -> APIRouter:
    """Register the four published-state routes against the app's own policy.

    A factory rather than a module-level router so the limiter, the key guard
    and the error funnel arrive from the composition root: the alternative is
    importing ``api.main`` from here, which is the import cycle this split
    exists to avoid. Every route is governed by the limiter instance passed in,
    so a reset of that instance still clears these buckets.
    """
    router = APIRouter()
    keyed = [Depends(api_key_guard)]

    @router.get("/version", response_model=VersionResponse)
    @limiter.limit(READ_RATE_LIMIT)
    async def version_endpoint(request: Request) -> VersionResponse:
        """Report the configuration this process resolved, naming no filesystem path.

        Open like ``/health``: it publishes which model answers, not anything
        the model was asked. ``resolve_model`` only reads environment
        variables, so there is no blocking work to hand to a worker thread.
        """
        models: dict[str, str] = {}
        efforts: dict[str, str] = {}
        try:
            for role in ROLES:
                models[role], efforts[role] = resolve_model(role)
        except ValueError as exc:
            raise internal_error("/version") from exc

        return VersionResponse(
            app_version=API_VERSION,
            models=models,
            reasoning_efforts=efforts,
            embedding_model=EMBEDDING_MODEL_NAME,
            metric_thresholds=dict(METRIC_THRESHOLDS),
        )

    @router.get("/metrics", response_model=MetricsResponse)
    @limiter.limit(READ_RATE_LIMIT)
    async def metrics_endpoint(request: Request) -> MetricsResponse:
        """Report operational counters over every run this deployment has recorded.

        Open like ``/docs-count``: the body is counters only, with no question,
        no answer and no credential in it. The SQLite reads block, so they run
        in a worker thread rather than stalling every other request on the
        event loop.
        """
        try:
            return await run_in_threadpool(_collect_metrics)
        except Exception as exc:
            raise internal_error("/metrics") from exc

    @router.get("/history", response_model=HistoryResponse, dependencies=keyed)
    @limiter.limit(READ_RATE_LIMIT)
    async def history_endpoint(
        request: Request,
        page: Annotated[HistoryPage, Query()],
    ) -> HistoryResponse:
        """Return one page of recorded runs, newest first.

        Key-gated like the write routes: a stored row holds the caller's
        question and the model's answer, which is exactly the content
        ``/metrics`` leaves out so it can stay open.
        """
        try:
            return await run_in_threadpool(_history_page, page)
        except Exception as exc:
            raise internal_error("/history") from exc

    @router.get("/history/{run_id}", response_model=StoredRun, dependencies=keyed)
    @limiter.limit(READ_RATE_LIMIT)
    async def history_run_endpoint(
        request: Request,
        run_id: Annotated[str, Path(min_length=1, max_length=MAX_RUN_ID_CHARS)],
    ) -> StoredRun:
        """Return one recorded run, or 404 when nothing is stored under that id."""
        try:
            record = await run_in_threadpool(get_run, run_id)
        except Exception as exc:
            raise internal_error("/history/{run_id}") from exc

        if record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No run is stored under that id.",
            )
        return _published(record)

    return router
