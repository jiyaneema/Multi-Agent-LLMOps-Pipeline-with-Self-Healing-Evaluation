"""Shared state schema for the multi-agent LangGraph pipeline."""

from __future__ import annotations

from typing import List, TypedDict


class PipelineState(TypedDict):
    documents: List[str]
    question: str
    retrieved_chunks: List[str]
    generated_answer: str
    reference_answer: str
    faithfulness_score: float
    relevance_score: float
    context_precision_score: float
    evaluation_passed: bool
    healing_attempts: int
    system_prompt: str
    pipeline_log: List[str]
    final_report: dict


def default_state() -> PipelineState:
    """Return a full state dict so no agent sees missing keys."""
    return PipelineState(
        documents=[],
        question="",
        retrieved_chunks=[],
        generated_answer="",
        reference_answer="Not provided",
        faithfulness_score=0.0,
        relevance_score=0.0,
        context_precision_score=0.0,
        evaluation_passed=False,
        healing_attempts=0,
        system_prompt="",
        pipeline_log=[],
        final_report={},
    )
