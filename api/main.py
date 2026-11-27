"""FastAPI application exposing the multi-agent LangGraph pipeline.

Every paid route is gated three ways -- an API key, a rate limit, and (for the
batch route) a single-slot semaphore -- because one anonymous caller could
otherwise drive an unbounded number of OpenAI calls. Failures are reported as
failures: a missing score is ``None`` rather than a confident ``0.00``, an
upstream model outage is a 502 rather than a cheerful 200 with an empty answer,
and no response body ever carries a traceback.

This module is the composition root: it owns the key guard, the limiter, the
error funnel and the two routes that spend money. The published-state routes
and the structured access log live in ``api.observability`` and are wired in
below, so the three policies a reviewer has to trust -- fail closed, rate
limit, never leak -- stay readable in one place.
"""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from dotenv import load_dotenv

# Loaded before the imports below: the pipeline and agent modules read their
# configuration at import time.
load_dotenv()

import uvicorn  # noqa: E402
from fastapi import Depends, FastAPI, HTTPException, Request, status  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.security import APIKeyHeader  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402
from slowapi import Limiter, _rate_limit_exceeded_handler  # noqa: E402
from slowapi.errors import RateLimitExceeded  # noqa: E402
from slowapi.util import get_remote_address  # noqa: E402
from starlette.concurrency import run_in_threadpool  # noqa: E402

from agents.ingestion_agent import ingestion_agent, shared_vector_store  # noqa: E402
from api import observability  # noqa: E402
from pipeline.graph import run_full_evaluation, run_pipeline  # noqa: E402
from pipeline.state import default_state  # noqa: E402

observability.configure_structured_logging()
logger = logging.getLogger(__name__)

# Streamlit's default port, for both loopback spellings. A wildcard origin
# together with ``allow_credentials=True`` makes Starlette reflect the caller's
# Origin and allow credentials, so any page the user visits can drive the cost
# attack this module exists to prevent.
DEFAULT_ALLOWED_ORIGINS = "http://localhost:8501,http://127.0.0.1:8501"

RUN_PIPELINE_RATE_LIMIT = "10/minute"
EVALUATE_RATE_LIMIT = "2/hour"

MAX_QUESTION_CHARS = 2000
MAX_REFERENCE_CHARS = 8000

FAILED = "failed"

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
limiter = Limiter(key_func=get_remote_address)

# ``/evaluate`` runs the whole golden set, so two concurrent callers would
# double an already expensive job.
batch_slot = asyncio.Semaphore(1)


def _configured_api_key() -> str | None:
    """Return the deployment's app key, or None when it has none."""
    key = os.getenv("APP_API_KEY", "").strip()
    return key or None


def _allowed_origins() -> list[str]:
    """Return the CORS allowlist read from ``ALLOWED_ORIGINS``."""
    raw = os.getenv("ALLOWED_ORIGINS", DEFAULT_ALLOWED_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def require_api_key(presented: str | None = Depends(api_key_header)) -> None:
    """Guard the routes that spend money, failing closed when unconfigured.

    An unset ``APP_API_KEY`` disables the route rather than opening it: the
    alternative is an anonymous caller spending an unbounded amount.
    """
    expected = _configured_api_key()
    if expected is None:
        logger.error("Refused a paid-route request: APP_API_KEY is not set")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="This endpoint is disabled until the server is given an APP_API_KEY.",
        )

    if presented is None or not secrets.compare_digest(presented, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid X-API-Key header.",
        )


def _internal_error(route: str) -> HTTPException:
    """Log the active exception and return a 500 that leaks nothing.

    The old handler put ``traceback.format_exc()`` into ``detail``, publishing
    absolute paths, the module layout and library versions to any caller. The
    id is read from ``api.observability`` rather than minted here so the string
    the client is told to quote is the one on the record carrying the traceback.
    """
    correlation_id = observability.correlation_id_value()
    logger.exception("%s failed (correlation id %s)", route, correlation_id)
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=f"Internal error. Quote correlation id {correlation_id} to the operator.",
    )


def _upstream_error(reason: str | None) -> HTTPException:
    """Return a 502 for a failed answer model, keeping its text in the log.

    The provider's message can quote request fragments, so it is logged rather
    than returned.
    """
    correlation_id = observability.correlation_id_value()
    logger.error("QA generation failed (correlation id %s): %s", correlation_id, reason)
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=(
            "The answer model could not be reached, so no answer was produced. "
            f"Quote correlation id {correlation_id} to the operator."
        ),
    )


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Index the corpus before serving, and release the Qdrant lock after.

    Local-mode Qdrant holds an exclusive lock on its directory for the client's
    lifetime, so the shutdown step is what lets the folder be deleted or moved.
    """
    if _configured_api_key() is None:
        logger.warning(
            "APP_API_KEY is not set — /run-pipeline and /evaluate will refuse every "
            "request. Set APP_API_KEY in the environment to enable them."
        )

    logger.info("Pre-loading documents into Qdrant...")
    ingest_error = ingestion_agent(default_state()).get("error")
    if ingest_error is None:
        logger.info("Documents loaded. API ready.")
    else:
        logger.error("Startup ingestion failed — retrieval will return nothing: %s", ingest_error)

    try:
        yield
    finally:
        shared_vector_store.close()
        logger.info("Released the Qdrant storage lock.")


app = FastAPI(
    title="LLMOps Pipeline API",
    description="Multi-Agent Self-Healing RAG Pipeline",
    version=observability.API_VERSION,
    lifespan=lifespan,
)

app.state.limiter = limiter
# slowapi types its handler against RateLimitExceeded while Starlette's registry
# is declared against bare Exception, so the narrower signature cannot type-match.
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)

# Must stay below the CORS registration. Starlette runs the most recently
# registered middleware outermost, and only the outermost layer measures the
# latency the client really saw and has the correlation id set before any route
# or exception handler can read it.
app.add_middleware(observability.RequestLogMiddleware)

app.include_router(observability.build_router(limiter, require_api_key, _internal_error))


class QuestionRequest(BaseModel):
    """Request payload for running the pipeline on a single question."""

    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_CHARS)
    reference_answer: str = Field("", max_length=MAX_REFERENCE_CHARS)


class PipelineResponse(BaseModel):
    """One pipeline run, including why a score is missing when one is.

    The scores are ``float | None`` because ``float(score or 0.0)`` turned an
    unmeasured metric -- and NaN, which is truthy -- into a confident 0.00.
    """

    question: str
    generated_answer: str
    faithfulness_score: float | None
    relevance_score: float | None
    context_precision_score: float | None
    evaluation_passed: bool
    healing_attempts: int
    eval_status: str
    qa_status: str
    error: str | None
    retrieved_chunks: list[str]
    pipeline_log: list[str]
    final_report: dict[str, object]
    time_taken_seconds: float


class EvalSummaryResponse(BaseModel):
    """Batch evaluation summary, with each average covering what it measured.

    ``pass_rate`` is the blended figure and is the one number here that must not
    be read as a quality verdict on its own: a refusal row passes by refusing
    and a factual row passes on three metric bars, so ``by_category`` is what
    says which population moved. It is published because the aggregate is still
    what a caller polls for, not because it is self-explanatory.

    A null average means no row in scope owed that metric, which the matching
    ``*_not_applicable`` count quantifies. It is not a zero and not an outage.
    """

    total: int
    passed: int
    measured_count: int
    faithfulness_not_applicable: int
    relevance_not_applicable: int
    context_precision_not_applicable: int
    pass_rate: float | None
    avg_faithfulness: float | None
    avg_relevance: float | None
    avg_context_precision: float | None
    by_category: list[dict[str, object]] = Field(default_factory=list)
    details: list[dict[str, object]] = Field(default_factory=list)


@app.get("/health")
def health() -> dict[str, str]:
    """Health check. The only public route, and the only free one."""
    return {"status": "healthy", "message": "LLMOps Pipeline is running"}


@app.post(
    "/run-pipeline",
    response_model=PipelineResponse,
    dependencies=[Depends(require_api_key)],
)
@limiter.limit(RUN_PIPELINE_RATE_LIMIT)
async def run_pipeline_endpoint(request: Request, body: QuestionRequest) -> PipelineResponse:
    """Run the full pipeline for a single question.

    ``request`` is unused here but mandatory: slowapi looks it up by name.
    ``run_pipeline`` blocks for minutes, so it runs in a worker thread -- on the
    event loop it stalled every other request, ``/health`` included.
    """
    start = time.time()
    try:
        result = await run_in_threadpool(run_pipeline, body.question, body.reference_answer)
    except Exception as exc:
        raise _internal_error("/run-pipeline") from exc

    if result["qa_status"] == FAILED:
        raise _upstream_error(result["error"])

    return PipelineResponse(
        question=result["question"],
        generated_answer=result["generated_answer"],
        faithfulness_score=result["faithfulness_score"],
        relevance_score=result["relevance_score"],
        context_precision_score=result["context_precision_score"],
        evaluation_passed=result["evaluation_passed"],
        healing_attempts=result["healing_attempts"],
        eval_status=result["eval_status"],
        qa_status=result["qa_status"],
        error=result["error"],
        retrieved_chunks=list(result["retrieved_chunks"]),
        pipeline_log=list(result["pipeline_log"]),
        final_report=dict(result["final_report"]),
        time_taken_seconds=round(time.time() - start, 2),
    )


@app.post(
    "/evaluate",
    response_model=EvalSummaryResponse,
    dependencies=[Depends(require_api_key)],
)
@limiter.limit(EVALUATE_RATE_LIMIT)
async def evaluate_endpoint(request: Request) -> EvalSummaryResponse:
    """Run the golden question set. One caller at a time, by design."""
    async with batch_slot:
        try:
            summary = await run_in_threadpool(run_full_evaluation)
        except Exception as exc:
            raise _internal_error("/evaluate") from exc

    total = summary["total"]
    return EvalSummaryResponse(
        total=total,
        passed=summary["passed"],
        measured_count=summary["measured_count"],
        faithfulness_not_applicable=summary["faithfulness_not_applicable"],
        relevance_not_applicable=summary["relevance_not_applicable"],
        context_precision_not_applicable=summary["context_precision_not_applicable"],
        pass_rate=summary["passed"] / total if total else None,
        avg_faithfulness=summary["avg_faithfulness"],
        avg_relevance=summary["avg_relevance"],
        avg_context_precision=summary["avg_context_precision"],
        by_category=[dict(entry) for entry in summary["by_category"]],
        details=summary["results"],
    )


@app.get("/docs-count")
def docs_count() -> dict[str, int]:
    """Return the number of chunks currently stored in Qdrant."""
    try:
        return {"document_count": shared_vector_store.get_collection_size()}
    except Exception as exc:
        raise _internal_error("/docs-count") from exc


if __name__ == "__main__":
    # Loopback by default. Set API_HOST=0.0.0.0 for HuggingFace Spaces or any
    # container that must accept external traffic.
    uvicorn.run(
        "api.main:app",
        host=os.getenv("API_HOST", "127.0.0.1"),
        port=8000,
        reload=True,
    )
