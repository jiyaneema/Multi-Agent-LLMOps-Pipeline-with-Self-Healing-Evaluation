"""Shared Streamlit UI styles and HTML components."""

from __future__ import annotations

import html
import json
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

_THEME_CSS_PATH = Path(__file__).resolve().parent / "theme.css"


def inject_global_styles() -> None:
    """Inject global CSS without Markdown (attribute selectors must not be linkified)."""
    css = _THEME_CSS_PATH.read_text(encoding="utf-8")
    block = f"<style>{css}</style>"
    if hasattr(st, "html"):
        st.html(block)
        return
    components.html(
        f"<script>parent.document.head.insertAdjacentHTML('beforeend', '<style>' + {json.dumps(css)} + '</style>');</script>",
        height=0,
    )


def render_hero() -> None:
    st.markdown(
        """
        <section class="hero-wrap">
            <div class="hero-bg"></div>
            <div class="hero-orb" style="width:180px;height:180px;background:rgba(124,58,237,0.5);top:-40px;right:10%;"></div>
            <div class="hero-orb" style="width:140px;height:140px;background:rgba(6,182,212,0.45);bottom:-30px;left:5%;animation-delay:1.5s;"></div>
            <div class="hero-content">
                <span class="hero-badge">Multi-Agent · RAG · LLMOps</span>
                <h1 class="hero-title">Self-healing RAG pipeline that evaluates and fixes itself</h1>
                <p class="hero-sub">
                    Upload knowledge, ask questions, and let four specialized agents ingest documents,
                    retrieve grounded context, score answers with RAGAS, and automatically rewrite prompts when quality drops —
                    so your production RAG stays accurate without endless manual tuning.
                </p>
                <div class="hero-stats">
                    <div class="hero-stat"><strong>4</strong><span>LangGraph agents</span></div>
                    <div class="hero-stat"><strong>RAGAS</strong><span>Auto evaluation</span></div>
                    <div class="hero-stat"><strong>Chroma</strong><span>Vector retrieval</span></div>
                    <div class="hero-stat"><strong>Heal</strong><span>Prompt recovery loop</span></div>
                </div>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_pipeline_flow() -> None:
    st.markdown(
        """
        <div class="flow-line">
            <span class="flow-step">Ingestion</span>
            <span class="flow-arrow">→</span>
            <span class="flow-step">QA + RAG</span>
            <span class="flow-arrow">→</span>
            <span class="flow-step">RAGAS Eval</span>
            <span class="flow-arrow">→</span>
            <span class="flow-step">Pass?</span>
            <span class="flow-arrow">→</span>
            <span class="flow-step" style="background:rgba(244,114,182,0.2);border-color:rgba(244,114,182,0.4);color:#fbcfe8;">Healer ↺</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_agent_showcase() -> None:
    st.markdown(
        """
        <div class="agent-grid">
            <div class="agent-card" style="animation-delay:0.05s">
                <div class="icon">🔵</div>
                <h4>Ingestion</h4>
                <p>Loads PDFs & text, chunks content, indexes into ChromaDB for semantic search.</p>
            </div>
            <div class="agent-card" style="animation-delay:0.12s">
                <div class="icon">🔍</div>
                <h4>QA Agent</h4>
                <p>Retrieves top-k chunks and generates answers grounded in your documents.</p>
            </div>
            <div class="agent-card" style="animation-delay:0.19s">
                <div class="icon">📊</div>
                <h4>Eval Agent</h4>
                <p>Scores faithfulness, relevance, and context precision with RAGAS metrics.</p>
            </div>
            <div class="agent-card" style="animation-delay:0.26s">
                <div class="icon">🔧</div>
                <h4>Healer</h4>
                <p>Rewrites the system prompt and re-runs QA when scores fall below threshold.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_score_cards(faith: float, rel: float, ctx: float) -> None:
    for label, val, color in [
        ("Faithfulness", faith, "#a78bfa"),
        ("Relevance", rel, "#22d3ee"),
        ("Context precision", ctx, "#f472b6"),
    ]:
        st.markdown(
            f"""
            <div class="score-ring">
                <div class="val" style="color:{color}">{val:.2f}</div>
                <div class="lbl">{html.escape(label)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_answer_box(text: str) -> None:
    safe = html.escape(text or "")
    st.markdown(f'<div class="answer-card">{safe}</div>', unsafe_allow_html=True)


def render_eval_status(passed: bool) -> None:
    if passed:
        st.markdown(
            '<div class="status-pass">✅ Evaluation passed — answer meets quality bar</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-heal">🔧 Healer engaged — prompt was refined for another attempt</div>',
            unsafe_allow_html=True,
        )


def get_sample_docs_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "data" / "sample_docs"


def save_uploaded_documents(uploaded_files) -> list[str]:
    """Persist uploaded PDF/TXT files into data/sample_docs/."""
    if not uploaded_files:
        return []
    target = get_sample_docs_dir()
    target.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for uploaded in uploaded_files:
        dest = target / uploaded.name
        dest.write_bytes(uploaded.getvalue())
        saved.append(uploaded.name)
    return saved


def celebrate_evaluation_pass() -> None:
    """Lightweight success feedback when RAGAS gate passes."""
    st.balloons()
    st.markdown(
        """
        <div style="margin-top:8px;padding:12px 16px;border-radius:14px;
        background:linear-gradient(90deg,rgba(52,211,153,0.2),rgba(6,182,212,0.15));
        border:1px solid rgba(52,211,153,0.45);color:#6ee7b7;font-weight:600;
        animation:fadeUp 0.5s ease-out;">
        🎉 Quality bar cleared — your answer is grounded and on-topic!
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_upload_panel(*, key_prefix: str = "upload") -> None:
    """Upload PDFs/TXT into data/sample_docs/. Use unique key_prefix per placement."""
    st.markdown("#### 📎 Knowledge base")
    st.caption("Add documents — the next pipeline run re-indexes everything.")
    uploads = st.file_uploader(
        "Upload PDF or TXT",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"{key_prefix}_file_uploader",
    )
    if uploads and st.button(
        "Save to knowledge base",
        use_container_width=True,
        key=f"{key_prefix}_save_upload_btn",
    ):
        names = save_uploaded_documents(uploads)
        if names:
            st.success(f"Saved {len(names)} file(s): {', '.join(names)}")
            st.caption("Run the pipeline again to ingest new content into ChromaDB.")
