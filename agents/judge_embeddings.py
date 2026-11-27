"""Adapter that stops RAGAS' usage telemetry from choking on our embedder.

``LangchainEmbeddingsWrapper`` reports usage with
``model=getattr(embeddings, "model", None)`` into a pydantic event whose
``model`` field is a ``str``, while ``LocalSentenceTransformerEmbeddings`` keeps
the loaded SentenceTransformer there. Unadapted, that object reaches pydantic
and *every* embed call dies with a ValidationError, which makes answer
relevancy permanently unmeasurable.

Kept in its own module because it is a workaround for someone else's defect:
when the upstream event stops coercing the field, this file is what gets
deleted, rather than a block spliced into the evaluation agent.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings


class TelemetrySafeEmbeddings(Embeddings):
    """Expose a plain ``str`` model name while delegating the real embedding."""

    def __init__(self, inner: Embeddings, model: str) -> None:
        self.inner = inner
        self.model = model

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.inner.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self.inner.embed_query(text)
