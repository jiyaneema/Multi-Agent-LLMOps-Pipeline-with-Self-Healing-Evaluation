"""FastAPI application exposing the multi-agent LangGraph pipeline."""

from __future__ import annotations

import json
import time
import traceback
from contextlib import asynccontextmanager
from dotenv import load_dotenv
load_dotenv()

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agents.ingestion_agent import ingestion_agent, shared_vector_store
from pipeline.graph import run_full_evaluation, run_pipeline
from pipeline.state import default_state


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load documents when API starts so ChromaDB is ready before requests."""
    print("🔵 Pre-loading documents into ChromaDB...")
    init_state = default_state()
    ingestion_agent(init_state)
    print("✅ Documents loaded. API ready.")
    yield


app = FastAPI(
    title="LLMOps Pipeline API",
    description="Multi-Agent Self-Healing RAG Pipeline",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QuestionRequest(BaseModel):
    """Request payload for running the pipeline on a single question."""

    question: str
    reference_answer: str = ""


class PipelineResponse(BaseModel):
    """Response payload for a single run of the LangGraph pipeline."""

    question: str
    generated_answer: str
    faithfulness_score: float
    relevance_score: float
    context_precision_score: float
    evaluation_passed: bool
    healing_attempts: int
    pipeline_log: list[str]
    time_taken_seconds: float


class EvalSummaryResponse(BaseModel):
    """Response payload for batch evaluation summary."""

    total: int
    passed: int
    pass_rate: float
    avg_faithfulness: float
    avg_relevance: float
    details: list[dict] = Field(default_factory=list)


@app.get("/health")
def health() -> dict:
    """Health check endpoint."""
    return {"status": "healthy", "message": "LLMOps Pipeline is running"}


@app.post("/run-pipeline", response_model=PipelineResponse)
async def run_pipeline_endpoint(request: QuestionRequest) -> PipelineResponse:
    """Run the full pipeline for a single question."""
    try:
        start = time.time()
        reference = request.reference_answer if request.reference_answer else "Not provided"
        result = run_pipeline(request.question, reference)
        elapsed = round(time.time() - start, 2)
        return PipelineResponse(
            question=result["question"],
            generated_answer=result.get("generated_answer", ""),
            faithfulness_score=float(result.get("faithfulness_score") or 0.0),
            relevance_score=float(result.get("relevance_score") or 0.0),
            context_precision_score=float(result.get("context_precision_score") or 0.0),
            evaluation_passed=bool(result.get("evaluation_passed", False)),
            healing_attempts=int(result.get("healing_attempts", 0)),
            pipeline_log=list(result.get("pipeline_log", [])),
            time_taken_seconds=elapsed,
        )
    except Exception as e:
        error_detail = traceback.format_exc()
        print(f"\n❌ PIPELINE ERROR:\n{error_detail}")  # Prints to terminal
        raise HTTPException(
            status_code=500,
            detail=f"Pipeline failed: {str(e)}\n\nFull traceback:\n{error_detail}",
        ) from e


@app.post("/evaluate", response_model=EvalSummaryResponse)
def evaluate_endpoint() -> EvalSummaryResponse:
    """Run batch evaluation (warning: multiple OpenAI API calls, may take 2-3 minutes)."""
    try:
        summary = run_full_evaluation()
        total = int(summary.get("total", 0))
        passed = int(summary.get("passed", 0))
        pass_rate = (passed / total) if total else 0.0

        # Keep a JSON-safe shape in API responses.
        details = json.loads(json.dumps(summary.get("results", [])))
        return EvalSummaryResponse(
            total=total,
            passed=passed,
            pass_rate=pass_rate,
            avg_faithfulness=float(summary.get("avg_faithfulness", 0.0)),
            avg_relevance=float(summary.get("avg_relevance", 0.0)),
            details=details,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}") from exc


@app.get("/docs-count")
def docs_count() -> dict:
    """Return number of documents currently stored in ChromaDB."""
    try:
        return {"document_count": shared_vector_store.get_collection_size()}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not fetch document count: {exc}") from exc


if __name__ == "__main__":
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
