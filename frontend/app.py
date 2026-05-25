"""Streamlit UI for the multi-agent LLMOps pipeline."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

# Allow `from frontend.ui_theme import ...` when run as streamlit run frontend/app.py
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from frontend.ui_theme import (  # noqa: E402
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

API_URL = "http://localhost:8000"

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
    st.caption("Connect to the FastAPI backend and explore the agent stack.")
    st.markdown(
        """
        <div style="padding:12px;border-radius:12px;background:rgba(124,58,237,0.15);border:1px solid rgba(124,58,237,0.35);margin-bottom:12px;">
        <strong style="color:#e9d5ff;">Live stack</strong><br/>
        <span style="color:#94a3b8;font-size:0.85rem;">LangGraph · Chroma · RAGAS · OpenAI</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Check API health", use_container_width=True):
        try:
            health_response = requests.get(f"{API_URL}/health", timeout=10)
            health_response.raise_for_status()
            st.success("API is healthy and reachable.")
        except requests.RequestException as exc:
            st.error(f"API check failed: {exc}")

    st.markdown("---")
    st.markdown("#### Agent roster")
    st.markdown("🔵 **Ingestion** — Chroma indexing")
    st.markdown("🔍 **QA** — RAG + generation")
    st.markdown("📊 **Eval** — RAGAS scoring")
    st.markdown("🔧 **Healer** — Prompt recovery")

    st.markdown("---")
    st.caption("Add documents in the **Upload documents** tab.")

tab_ask, tab_eval, tab_upload = st.tabs(
    ["💬 Ask a question", "📈 Batch evaluation", "📎 Upload documents"]
)

with tab_ask:
    st.markdown("#### Run the full multi-agent pipeline on your question")
    q_col, ref_col = st.columns([1, 1])
    with q_col:
        question = st.text_input(
            "Your question",
            value="What is machine learning?",
            placeholder="Ask anything covered in your knowledge base…",
        )
    with ref_col:
        reference_answer = st.text_area(
            "Reference answer (optional)",
            value="",
            height=68,
            placeholder="Ground truth for RAGAS evaluation…",
        )

    run_clicked = st.button("Run pipeline", type="primary", use_container_width=True)

    if run_clicked:
        payload = {"question": question, "reference_answer": reference_answer}
        try:
            with st.status("Orchestrating agents…", expanded=True) as status:
                st.write("Ingestion → QA → Eval → (Healer if needed)")
                start_time = time.time()
                response = requests.post(f"{API_URL}/run-pipeline", json=payload, timeout=120)
                response.raise_for_status()
                result = response.json()
                elapsed = time.time() - start_time
                status.update(label="Pipeline complete", state="complete")

            faith = float(result.get("faithfulness_score") or 0.0)
            rel = float(result.get("relevance_score") or 0.0)
            ctx = float(result.get("context_precision_score") or 0.0)

            st.markdown("### Results")
            left_col, right_col = st.columns([2, 1])
            with left_col:
                st.markdown("**Generated answer**")
                render_answer_box(result.get("generated_answer", ""))
                st.caption(
                    f"⏱ {result.get('time_taken_seconds', elapsed):.2f}s · "
                    f"Healing attempts: {int(result.get('healing_attempts', 0))}"
                )
                render_eval_status(bool(result.get("evaluation_passed", False)))
                if result.get("evaluation_passed"):
                    celebrate_evaluation_pass()

            with right_col:
                st.markdown("**Quality scores**")
                render_score_cards(faith, rel, ctx)

            with st.expander("Pipeline logs", expanded=False):
                for log_item in result.get("pipeline_log", []):
                    st.markdown(f"- `{log_item}`")

            with st.expander("Retrieved context chunks", expanded=False):
                chunks = result.get("retrieved_chunks", [])
                if chunks:
                    for i, chunk in enumerate(chunks, start=1):
                        st.markdown(f"**Chunk {i}**")
                        st.code(chunk, language=None)
                else:
                    st.info("Chunk text is returned when the API includes `retrieved_chunks`.")

        except requests.RequestException as exc:
            st.error(f"Pipeline request failed: {exc}")
        except ValueError as exc:
            st.error(f"Invalid response from API: {exc}")

with tab_eval:
    st.markdown("#### Golden-set evaluation")
    st.markdown(
        """
        <div style="padding:14px 16px;border-radius:14px;background:rgba(251,191,36,0.1);
        border:1px solid rgba(251,191,36,0.35);color:#fde68a;margin-bottom:1rem;">
        ⚠️ Runs multiple OpenAI + RAGAS calls (~2–3 minutes). Use when benchmarking quality.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Run evaluation (5 questions)", use_container_width=True):
        try:
            with st.spinner("Evaluating golden questions…"):
                response = requests.post(f"{API_URL}/evaluate", timeout=180)
                response.raise_for_status()
                summary = response.json()

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total", int(summary.get("total", 0)))
            c2.metric("Passed", int(summary.get("passed", 0)))
            c3.metric("Pass rate", f"{float(summary.get('pass_rate', 0.0)) * 100:.1f}%")
            c4.metric("Avg faithfulness", f"{float(summary.get('avg_faithfulness', 0.0)):.2f}")
            c5.metric("Avg relevance", f"{float(summary.get('avg_relevance', 0.0)):.2f}")

            details = summary.get("details", [])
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
                    title="Faithfulness & relevance per question",
                    labels={"question_short": "Question", "score": "Score"},
                    color_discrete_map={"faithfulness": "#a78bfa", "relevance": "#22d3ee"},
                )
                fig.update_layout(
                    template="plotly_dark",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(15,17,28,0.6)",
                    font=dict(family="Outfit, sans-serif"),
                    xaxis_tickangle=-22,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02),
                )
                st.plotly_chart(fig, use_container_width=True)
                st.dataframe(df.drop(columns=["question_short"]), use_container_width=True, hide_index=True)
            else:
                st.info("No detailed results returned.")

        except requests.RequestException as exc:
            st.error(f"Evaluation request failed: {exc}")

with tab_upload:
    st.markdown("#### Extend your knowledge base")
    st.markdown(
        "Upload **PDF** or **TXT** files. They are stored in `data/sample_docs/` "
        "and indexed on the next **Run pipeline** (ingestion clears and reloads Chroma)."
    )
    render_upload_panel(key_prefix="tab_upload")
