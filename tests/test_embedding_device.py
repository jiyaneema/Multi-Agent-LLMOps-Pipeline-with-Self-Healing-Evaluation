"""Guards the embedding model's device pin.

A batch evaluation aborted the interpreter (SIGABRT, ``failed assertion
_status < MTLCommandBufferStatusCommitted``) because the model auto-selected
Apple's MPS backend while two thread pools drove it at once. The whole suite
stayed green through that bug because every other test stubs the model out, so
these tests assert the *construction contract* instead of running inference.
"""

from __future__ import annotations

from typing import ClassVar

import pytest

from rag.embedder import (
    DEFAULT_EMBEDDING_DEVICE,
    EMBEDDING_DEVICE_VAR,
    LocalSentenceTransformerEmbeddings,
    resolve_embedding_device,
)


@pytest.fixture(autouse=True)
def _clear_device_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(EMBEDDING_DEVICE_VAR, raising=False)


class _SpyTransformer:
    instances: ClassVar[list[dict[str, object]]] = []

    def __init__(self, model_name: str, **kwargs: object) -> None:
        self.model_name = model_name
        type(self).instances.append({"model_name": model_name, **kwargs})


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> type[_SpyTransformer]:
    _SpyTransformer.instances = []
    monkeypatch.setattr("rag.embedder.SentenceTransformer", _SpyTransformer)
    return _SpyTransformer


def test_the_default_device_is_cpu() -> None:
    assert resolve_embedding_device() == "cpu"
    assert DEFAULT_EMBEDDING_DEVICE == "cpu"


def test_the_default_device_is_never_the_thread_unsafe_metal_backend() -> None:
    assert resolve_embedding_device() not in {"mps", "mps:0"}


def test_a_host_can_opt_into_another_device(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(EMBEDDING_DEVICE_VAR, "cuda")

    assert resolve_embedding_device() == "cuda"


def test_a_blank_override_falls_back_rather_than_passing_an_empty_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(EMBEDDING_DEVICE_VAR, "   ")

    assert resolve_embedding_device() == "cpu"


def test_the_device_is_read_per_call_so_an_override_needs_no_reimport(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    first = resolve_embedding_device()
    monkeypatch.setenv(EMBEDDING_DEVICE_VAR, "cuda")

    assert first == "cpu"
    assert resolve_embedding_device() == "cuda"


def test_the_model_is_constructed_with_an_explicit_device(
    spy: type[_SpyTransformer],
) -> None:
    LocalSentenceTransformerEmbeddings()

    assert len(spy.instances) == 1
    assert spy.instances[0]["device"] == "cpu"


def test_the_constructed_device_follows_the_override(
    spy: type[_SpyTransformer], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(EMBEDDING_DEVICE_VAR, "cuda")

    LocalSentenceTransformerEmbeddings()

    assert spy.instances[0]["device"] == "cuda"


def test_the_model_name_is_still_honoured(spy: type[_SpyTransformer]) -> None:
    LocalSentenceTransformerEmbeddings(model_name="sentence-transformers/all-MiniLM-L12-v2")

    assert spy.instances[0]["model_name"] == "sentence-transformers/all-MiniLM-L12-v2"
    assert spy.instances[0]["device"] == "cpu"
