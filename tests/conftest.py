"""Session-wide test setup: offline by construction, no model loads, no keys.

Two things happen at *import* time, before pytest imports any test module, and
both are load-bearing:

1. Credentials and third-party telemetry are removed from the environment, so a
   test that accidentally reaches for a provider fails loudly instead of
   spending money.
2. ``agents.ingestion_agent`` is replaced in ``sys.modules`` by a stub. The real
   module builds a ``VectorStoreManager`` at module scope, which loads a
   sentence-transformers model and takes an *exclusive* filesystem lock on the
   repository's ``qdrant_db/``. Every importer of that name -- ``agents.qa_agent``,
   ``pipeline.graph`` and ``api.main`` -- therefore imports cheaply and offline.
   The real ingestion logic is still tested: ``test_ingestion_safety.py`` loads
   ``agents/ingestion_agent.py`` from source under a private module name with a
   fake vector store injected.
"""

from __future__ import annotations

import os
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# A test that needs one of these is a test that talks to the internet.
for _credential in (
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "LANGCHAIN_API_KEY",
    "LANGSMITH_API_KEY",
    "APP_API_KEY",
):
    os.environ.pop(_credential, None)

# The agents resolve these at call time and ``load_dotenv`` reads the repo's own
# .env, so leaving them set would make the model/effort assertions depend on
# whoever is running the suite.
for _override in (
    "QA_MODEL",
    "JUDGE_MODEL",
    "HEALER_MODEL",
    "QA_REASONING_EFFORT",
    "JUDGE_REASONING_EFFORT",
    "HEALER_REASONING_EFFORT",
):
    os.environ.pop(_override, None)

os.environ["LANGCHAIN_TRACING_V2"] = "false"
# RAGAS posts usage events to t.explodinggradients.com from its own thread.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"

STUB_INGESTION_LOG = "🔵 Ingestion Agent: stub — corpus already indexed"


class StubVectorStore:
    """Stand-in for the module-scope ``shared_vector_store`` singleton.

    Deliberately inert: a test that depends on retrieval monkeypatches
    ``agents.qa_agent.shared_vector_store`` with a configured fake instead.
    """

    def similarity_search(self, query: str, k: int = 5) -> list[object]:
        del query, k
        return []

    def iter_chunks(self) -> list[object]:
        return []

    def get_collection_size(self) -> int:
        return 0

    def clear_collection(self) -> None:
        return None

    def delete_by_source_file(self, source_file: str) -> int:
        del source_file
        return 0

    def add_documents(self, documents: list[object]) -> None:
        del documents

    def close(self) -> None:
        return None


def _stub_ingestion_node(state: object) -> dict[str, object]:
    """Graph-compatible ingestion node that touches no disk and no model."""
    del state
    return {"documents": [], "pipeline_log": [STUB_INGESTION_LOG], "error": None}


def _install_ingestion_stub() -> None:
    """Pre-seed ``sys.modules`` so the real module never executes."""
    stub = types.ModuleType("agents.ingestion_agent")
    stub.shared_vector_store = StubVectorStore()
    stub.ingestion_agent = _stub_ingestion_node
    sys.modules["agents.ingestion_agent"] = stub


_install_ingestion_stub()


def pytest_configure(config: object) -> None:
    """Register the ``slow`` marker so ``-m 'not slow'`` runs warning-free."""
    config.addinivalue_line(
        "markers",
        "slow: loads a real sentence-transformers model (~30s cold start)",
    )
