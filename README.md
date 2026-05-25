# Multi-Agent LLMOps Pipeline

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![LangGraph](https://img.shields.io/badge/Orchestration-LangGraph-6f42c1)
![RAGAS](https://img.shields.io/badge/Evaluation-RAGAS-0ea5e9)
![FastAPI](https://img.shields.io/badge/API-FastAPI-059669)
![Streamlit](https://img.shields.io/badge/UI-Streamlit-ef4444)

A production-grade multi-agent LLMOps system that autonomously evaluates and self-heals RAG pipelines using LangGraph orchestration and RAGAS metrics.

## 🚀 Live Demo

[🚀 Try it on HuggingFace Spaces](DEMO_LINK_HERE)

## 🧠 Architecture

```mermaid
flowchart LR
    U[User Query] --> I[Ingestion Agent]
    I --> Q[QA Agent]
    Q --> E[Eval Agent]
    E -->|Passed| O[Output]
    E -->|Failed and healing_attempts < 2| H[Healer Agent]
    H --> Q
```

## Key Features

- 4-agent LangGraph stateful pipeline
- Automated RAGAS evaluation (faithfulness, relevance, context precision)
- Self-healing: rewrites system prompt when quality drops below threshold
- Full LangSmith observability — every agent call is traced
- FastAPI REST backend with Swagger docs
- Streamlit visual dashboard with real-time metrics

## Tech Stack

| Tool | Purpose | Version |
|---|---|---|
| Python | Runtime | 3.10+ |
| LangGraph | Agent orchestration and state transitions | 0.2.28 |
| LangChain | LLM and document pipeline primitives | 0.2.16 |
| RAGAS | RAG quality evaluation metrics | 0.1.21 |
| FastAPI | REST API layer | 0.115.0 |
| Uvicorn | ASGI server | 0.30.6 |
| Streamlit | Interactive frontend dashboard | 1.38.0 |
| ChromaDB | Vector storage and similarity search | 0.5.3 |
| Sentence Transformers | Local embeddings model inference | 3.1.1 |
| OpenAI API | Answer generation and evaluator LLM | 1.45.0 |
| LangSmith | Traceability, observability, debugging | Enabled via env |

## Results

- Avg faithfulness score: X.XX
- Avg answer relevance: X.XX
- Self-healing improved scores by X% on average
- Pipeline latency: Xs avg

## ⚡ Quick Start

```bash
git clone https://github.com/YOUR_USERNAME/llmops-pipeline.git
cd llmops-pipeline
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env  # On Windows PowerShell: Copy-Item .env.example .env
```

Edit `.env` and set:

- `OPENAI_API_KEY=your_key_here`
- `LANGCHAIN_TRACING_V2=true`
- `LANGCHAIN_API_KEY=ls__your_key_here`
- `LANGCHAIN_PROJECT=llmops-pipeline`

Run backend and frontend:

```bash
python -m uvicorn api.main:app --reload
```

```bash
python -m streamlit run frontend/app.py
```

## Project Structure

```text
llmops-pipeline/
├── agents/
│   ├── ingestion_agent.py
│   ├── qa_agent.py
│   ├── eval_agent.py
│   └── healer_agent.py
├── pipeline/
│   ├── graph.py
│   └── state.py
├── rag/
│   ├── loader.py
│   ├── embedder.py
│   └── retriever.py
├── api/
│   └── main.py
├── frontend/
│   └── app.py
├── data/
│   └── sample_docs/
├── eval/
│   ├── ragas_eval.py
│   └── golden_questions.json
├── tests/
│   └── test_pipeline.py
├── .env.example
├── requirements.txt
├── README.md
└── run.py
```

## How It Works

- **Ingestion Agent:** Loads `.txt`/`.pdf` documents, chunks them, and indexes them into ChromaDB.
- **QA Agent:** Retrieves top-k relevant chunks, builds grounded context, and generates an answer.
- **Eval Agent:** Scores the answer with RAGAS (faithfulness, relevance, context precision).
- **Healer Agent:** If scores are below threshold, rewrites the system prompt and re-runs QA (up to 2 attempts).

<details>
<summary><strong>Interview Notes</strong></summary>

### What interview questions this project can answer

- How do you design multi-agent workflows with explicit state and guardrails?
- How do you evaluate RAG quality beyond anecdotal testing?
- How do you operationalize self-healing loops without infinite retries?
- How do you instrument LLM systems with production-grade observability?
- How do you expose LLM pipelines as reliable APIs and user-facing tools?
- How do you balance cost, latency, and answer quality in production?
- How do you design fallback/error handling for external model dependencies?

</details>

