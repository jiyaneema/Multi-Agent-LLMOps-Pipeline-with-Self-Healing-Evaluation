"""Evaluation agent that runs RAGAS metrics on QA output."""

from __future__ import annotations

from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.llms import LangchainLLMWrapper
from datasets import Dataset
from langchain_openai import ChatOpenAI

from pipeline.state import PipelineState


def eval_agent(state: PipelineState) -> PipelineState:
    """Run RAGAS on the current question/answer pair and update scores."""
    pl = list(state.get("pipeline_log", []))
    pl.append("🔵 Eval Agent: Running RAGAS evaluation...")
    state["pipeline_log"] = pl

    # "contexts" must be a LIST OF LISTS — [[chunk1, chunk2, ...]] for one row
    eval_dataset = Dataset.from_dict(
        {
            "question": [state.get("question", "")],
            "answer": [state.get("generated_answer", "")],
            "contexts": [list(state.get("retrieved_chunks", []))],
            "ground_truth": [state.get("reference_answer", "Not provided")],
        }
    )

    ragas_ok = False
    try:
        ragas_llm = LangchainLLMWrapper(ChatOpenAI(model="gpt-3.5-turbo", temperature=0))
        result = evaluate(
            eval_dataset,
            metrics=[faithfulness, answer_relevancy, context_precision],
            llm=ragas_llm,
            raise_exceptions=False,
        )
        # ragas 0.1.x often returns a Dataset; use first row for scalar scores
        if hasattr(result, "to_pandas"):
            row = result.to_pandas().iloc[0]
            state["faithfulness_score"] = float(row.get("faithfulness") or 0.0)
            state["relevance_score"] = float(row.get("answer_relevancy") or 0.0)
            state["context_precision_score"] = float(row.get("context_precision") or 0.0)
        else:

            def _first_scalar(val: object) -> float:
                if isinstance(val, (list, tuple)) and val:
                    val = val[0]
                return float(val or 0.0)

            state["faithfulness_score"] = _first_scalar(result["faithfulness"])  # type: ignore[index]
            state["relevance_score"] = _first_scalar(result["answer_relevancy"])  # type: ignore[index]
            state["context_precision_score"] = _first_scalar(result["context_precision"])  # type: ignore[index]
        ragas_ok = True

    except Exception as e:
        print(f"RAGAS eval error: {e}")
        state["faithfulness_score"] = 0.5
        state["relevance_score"] = 0.5
        state["context_precision_score"] = 0.5
        pl = list(state.get("pipeline_log", []))
        pl.append(f"⚠️ RAGAS eval failed: {str(e)} — using default scores")
        state["pipeline_log"] = pl

    faith = float(state.get("faithfulness_score") or 0.0)
    rel = float(state.get("relevance_score") or 0.0)
    ctxp = float(state.get("context_precision_score") or 0.0)
    state["evaluation_passed"] = faith >= 0.7 and rel >= 0.7

    if ragas_ok:
        pl = list(state.get("pipeline_log", []))
        pl.append(
            "✅ Eval Agent: Faithfulness={:.2f}, Relevance={:.2f}, ContextPrecision={:.2f}, Passed={}".format(
                faith,
                rel,
                ctxp,
                state.get("evaluation_passed", False),
            )
        )
        state["pipeline_log"] = pl

    return state
