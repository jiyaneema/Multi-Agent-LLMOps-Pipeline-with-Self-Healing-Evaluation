"""Streamlit UI (HuggingFace / root entry) — runs pipeline in-process."""

from __future__ import annotations

import os
import time

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.ui_theme import (
    celebrate_evaluation_pass,
    inject_global_styles,
    render_agent_showcase,
    render_answer_box,
    render_eval_status,
    render_hero,
    render_pipeline_flow,
    render_score_cards,
    render_upload_panel,
)
from pipeline.graph import run_full_evaluation, run_pipeline

API_URL = os.getenv("API_URL", "http://localhost:8000")
USE_API = os.getenv("USE_API", "false").lower() == "true"

st.set_page_config(
    page_title="LLMOps Pipeline",
    layout="wide",
    page_icon="🤖",
    initial_sidebar_state="expanded",
)

inject_global_styles()
render_hero()
render_pipeline_flow()
render_agent_showcase()

st.markdown("---")

with st.sidebar:
    st.markdown("### ⚡ Control panel")
    mode = "API backend" if USE_API else "In-process (local)"
    st.caption(f"Mode: **{mode}**")
    st.info(
        "This demo uses a pre-loaded document set under `data/sample_docs/`. "
        "Extend the corpus by adding PDFs or `.txt` files there, then restart."
    )
    if USE_API:
        import requests

        if st.button("Check API health", use_container_width=True):
            try:
                r = requests.get(f"{API_URL}/health", timeout=10)
                r.raise_for_status()
                st.success("API is healthy.")
            except Exception as exc:
                st.error(str(exc))

    st.markdown("---")
    st.markdown("#### Agent roster")
    st.markdown("🔵 **Ingestion** · 🔍 **QA** · 📊 **Eval** · 🔧 **Healer**")
    st.markdown("---")
    st.caption("Add documents in the **Upload documents** tab.")

tab_ask, tab_eval, tab_upload = st.tabs(
    ["💬 Ask a question", "📈 Batch evaluation", "📎 Upload documents"]
)

with tab_ask:
    st.markdown("#### Run the full multi-agent pipeline on your question")
    question = st.text_input("Your question", value="What is machine learning?")
    reference_answer = st.text_area("Reference answer (optional)", value="", height=68)

    if st.button("Run pipeline", type="primary", use_container_width=True):
        try:
            with st.status("Orchestrating agents…", expanded=True):
                start = time.time()
                reference = reference_answer if reference_answer else "Not provided"
                if USE_API:
                    import requests

                    payload = {"question": question, "reference_answer": reference}
                    resp = requests.post(f"{API_URL}/run-pipeline", json=payload, timeout=120)
                    resp.raise_for_status()
                    result = resp.json()
                    result.setdefault("retrieved_chunks", [])
                else:
                    state = run_pipeline(question, reference)
                    result = {
                        "generated_answer": state.get("generated_answer", ""),
                        "faithfulness_score": float(state.get("faithfulness_score") or 0.0),
                        "relevance_score": float(state.get("relevance_score") or 0.0),
                        "context_precision_score": float(state.get("context_precision_score") or 0.0),
                        "evaluation_passed": bool(state.get("evaluation_passed", False)),
                        "healing_attempts": int(state.get("healing_attempts", 0)),
                        "pipeline_log": list(state.get("pipeline_log", [])),
                        "retrieved_chunks": list(state.get("retrieved_chunks", [])),
                        "time_taken_seconds": round(time.time() - start, 2),
                    }

            faith = float(result.get("faithfulness_score") or 0.0)
            rel = float(result.get("relevance_score") or 0.0)
            ctx = float(result.get("context_precision_score") or 0.0)

            st.markdown("### Results")
            left_col, right_col = st.columns([2, 1])
            with left_col:
                st.markdown("**Generated answer**")
                render_answer_box(result.get("generated_answer", ""))
                st.caption(
                    f"⏱ {result.get('time_taken_seconds', 0):.2f}s · "
                    f"Healing attempts: {int(result.get('healing_attempts', 0))}"
                )
                render_eval_status(bool(result.get("evaluation_passed", False)))
                if result.get("evaluation_passed"):
                    celebrate_evaluation_pass()
            with right_col:
                st.markdown("**Quality scores**")
                render_score_cards(faith, rel, ctx)

            with st.expander("Pipeline logs"):
                for log_item in result.get("pipeline_log", []):
                    st.markdown(f"- `{log_item}`")
            with st.expander("Retrieved chunks"):
                for i, chunk in enumerate(result.get("retrieved_chunks", []), start=1):
                    st.markdown(f"**Chunk {i}**")
                    st.code(chunk)

        except Exception as exc:
            st.error(f"Pipeline failed: {exc}")

with tab_eval:
    st.markdown("#### Golden-set evaluation (~5 questions)")
    if st.button("Run evaluation", use_container_width=True):
        try:
            with st.spinner("Running batch evaluation…"):
                if USE_API:
                    import requests

                    resp = requests.post(f"{API_URL}/evaluate", timeout=180)
                    resp.raise_for_status()
                    summary = resp.json()
                    summary.setdefault(
                        "pass_rate",
                        summary.get("passed", 0) / max(summary.get("total", 1), 1),
                    )
                    details = summary.get("details", summary.get("results", []))
                else:
                    summary = run_full_evaluation()
                    details = summary.get("results", [])
                    summary["pass_rate"] = summary.get("passed", 0) / max(summary.get("total", 1), 1)

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total", int(summary.get("total", 0)))
            c2.metric("Passed", int(summary.get("passed", 0)))
            c3.metric("Pass rate", f"{float(summary.get('pass_rate', 0)) * 100:.1f}%")
            c4.metric("Avg faithfulness", f"{float(summary.get('avg_faithfulness', 0)):.2f}")
            c5.metric("Avg relevance", f"{float(summary.get('avg_relevance', 0)):.2f}")

            if details:
                df = pd.DataFrame(details)
                df["question_short"] = df["question"].str.slice(0, 55) + "..."
                chart_df = df.melt(
                    id_vars=["question_short"],
                    value_vars=["faithfulness", "relevance"],
                    var_name="metric",
                    value_name="score",
                )
                fig = px.bar(
                    chart_df,
                    x="question_short",
                    y="score",
                    color="metric",
                    barmode="group",
                    color_discrete_map={"faithfulness": "#a78bfa", "relevance": "#22d3ee"},
                )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15,17,28,0.6)",
                    font=dict(family="Outfit, sans-serif"),
                    xaxis_tickangle=-22,
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(df.drop(columns=["question_short"]), use_container_width=True, hide_index=True)
        except Exception as exc:
            st.error(str(exc))

with tab_upload:
    st.markdown("#### Extend your knowledge base")
    st.markdown(
        "Upload **PDF** or **TXT** files to `data/sample_docs/`. "
        "The next pipeline run re-indexes all documents into ChromaDB."
    )
    render_upload_panel(key_prefix="tab_upload")
