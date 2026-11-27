"""The HTTP surface must fail closed, fail honestly, and leak nothing.

``api.main`` is imported with the agent modules already stubbed in
``sys.modules`` by ``conftest.py``, so no model loads and no provider is
contacted. Every route that would spend money is driven through a replaced
``api.main.run_pipeline``.

The surface spans two modules: ``api.main`` owns the key guard, the limiter and
the paid routes, while ``api.observability`` owns the published-state routes,
the access log and the correlation id. Each symbol is read from the module that
defines it, so a test cannot pass against a re-export that has drifted.
"""

from __future__ import annotations

import io
import json
import logging
import re
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import api.main as api_module
from agents.eval_agent import METRIC_THRESHOLDS
from agents.model_config import resolve_model
from api import observability
from pipeline.state import PipelineState, default_state
from rag.embedder import EMBEDDING_MODEL_NAME
from storage.history import DB_PATH_VAR, save_run

API_KEY = "test-app-key"
QUESTION = "What does the document say?"

ALLOWED_ORIGIN = "http://localhost:8501"
FORBIDDEN_ORIGIN = "https://evil.example"

LEAK_MARKERS = ("Traceback", "/Users/", "api.main", "api.observability", 'File "')

CORRELATION_ID = "abc123def456"

# In the capability table and accepts the default "none" effort, so a run can
# actually be configured onto it.
OTHER_QA_MODEL = "gpt-6.1-terra"

UNKNOWN_RUN_ID = "0" * 32

# Shaped like the text the judge's provider really writes into a stored row, so
# the redaction is proven against a payload that quotes the request back.
PROVIDER_ERROR_TEXT = (
    "faithfulness: OpenAIInvalidRequestError: Error code: 400 - "
    "{'error': {'message': \"Unsupported value: 'temperature'\"}}"
)

CORRELATION_PATTERN = re.compile(r"correlation id (\w+)")


class LeakyBoom(RuntimeError):
    """Named so the test can prove the class name never reaches the client."""


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(api_module.app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def fresh_rate_limits() -> None:
    api_module.limiter.reset()


@pytest.fixture(autouse=True)
def isolated_history_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Keep every test in this module off the repository's real run database."""
    location = tmp_path / "runs.db"
    monkeypatch.setenv(DB_PATH_VAR, str(location))
    return location


@pytest.fixture
def configured_key(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("APP_API_KEY", API_KEY)
    return API_KEY


@pytest.fixture
def correlation_id() -> Iterator[str]:
    """Pin the request-scoped log id, then put the context back as it was."""
    token = observability._correlation_id.set(CORRELATION_ID)
    yield CORRELATION_ID
    observability._correlation_id.reset(token)


@pytest.fixture
def log_stream() -> Iterator[io.StringIO]:
    """Capture the JSON log output produced while one test runs."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(observability.JsonLogFormatter())
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield stream
    finally:
        root.removeHandler(handler)


def _result(**overrides: object) -> PipelineState:
    """A finished pipeline state, as ``run_pipeline`` would return it."""
    state = default_state()
    state["question"] = QUESTION
    state["generated_answer"] = "A grounded answer."
    state["retrieved_chunks"] = ["context"]
    state["qa_status"] = "ok"
    state["eval_status"] = "ok"
    state["faithfulness_score"] = 0.9
    state["relevance_score"] = 0.9
    state["context_precision_score"] = 0.9
    state.update(overrides)
    return state


def _answer_with(monkeypatch: pytest.MonkeyPatch, result: PipelineState) -> None:
    monkeypatch.setattr(api_module, "run_pipeline", lambda *args: result)


def _post(client: TestClient, key: str | None = None) -> object:
    headers = {} if key is None else {"X-API-Key": key}
    return client.post("/run-pipeline", json={"question": QUESTION}, headers=headers)


def _recorded(**overrides: object) -> str:
    """Store one finished run in the isolated database and return its id."""
    return save_run(_result(**overrides))


def _get(client: TestClient, url: str, key: str | None = None) -> object:
    headers = {} if key is None else {"X-API-Key": key}
    return client.get(url, headers=headers)


def _record(**extra: object) -> logging.LogRecord:
    """A log record as ``logger.info`` builds one, carrying any extra fields."""
    record = logging.LogRecord(
        name="api.main",
        level=logging.INFO,
        pathname="api/main.py",
        lineno=1,
        msg="ran %s",
        args=("once",),
        exc_info=None,
    )
    for key, value in extra.items():
        setattr(record, key, value)
    return record


def _entries(stream: io.StringIO) -> list[dict[str, object]]:
    """Parse the captured output, proving each line stands alone as JSON."""
    return [json.loads(line) for line in stream.getvalue().splitlines() if line]


def _raise_leaky() -> None:
    """Raise so a caller can capture a real ``exc_info`` triple to format."""
    raise LeakyBoom("/Users/someone/secret/path.py exploded")


def test_health_stays_public(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200


def test_a_paid_route_without_a_key_is_unauthorized(
    client: TestClient, configured_key: str
) -> None:
    assert _post(client).status_code == 401


def test_a_paid_route_with_the_wrong_key_is_unauthorized(
    client: TestClient, configured_key: str
) -> None:
    assert _post(client, key="not-the-key").status_code == 401


def test_an_unconfigured_deployment_fails_closed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("APP_API_KEY", raising=False)

    assert _post(client, key=API_KEY).status_code == 403


def test_the_right_key_runs_the_pipeline(
    client: TestClient, configured_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer_with(monkeypatch, _result())

    response = _post(client, key=configured_key)

    assert response.status_code == 200
    assert response.json()["faithfulness_score"] == 0.9


def test_an_unhandled_route_error_leaks_no_internals(
    client: TestClient, configured_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(*args: object) -> PipelineState:
        raise LeakyBoom("/Users/someone/secret/path.py exploded")

    monkeypatch.setattr(api_module, "run_pipeline", explode)

    response = _post(client, key=configured_key)
    body = response.text

    assert response.status_code == 500
    assert "LeakyBoom" not in body
    for marker in LEAK_MARKERS:
        assert marker not in body


def test_an_answer_model_outage_is_a_bad_gateway(
    client: TestClient, configured_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer_with(
        monkeypatch,
        _result(qa_status="failed", generated_answer="", error="provider down"),
    )

    response = _post(client, key=configured_key)

    assert response.status_code == 502
    assert "provider down" not in response.text


def test_an_evaluator_outage_is_a_success_with_null_scores(
    client: TestClient, configured_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _answer_with(
        monkeypatch,
        _result(
            eval_status="failed",
            faithfulness_score=None,
            relevance_score=None,
            context_precision_score=None,
            error="judge down",
        ),
    )

    response = _post(client, key=configured_key)
    body = response.json()

    assert response.status_code == 200
    assert body["faithfulness_score"] is None
    assert body["relevance_score"] is None
    assert body["context_precision_score"] is None
    assert body["eval_status"] == "failed"


@pytest.mark.parametrize("question", ["", "x" * 2001])
def test_an_unusable_question_is_rejected_before_any_spending(
    client: TestClient,
    configured_key: str,
    monkeypatch: pytest.MonkeyPatch,
    question: str,
) -> None:
    calls: list[object] = []

    def record(*args: object) -> PipelineState:
        calls.append(args)
        return _result()

    monkeypatch.setattr(api_module, "run_pipeline", record)

    response = client.post(
        "/run-pipeline",
        json={"question": question},
        headers={"X-API-Key": configured_key},
    )

    assert response.status_code == 422
    assert calls == []


def test_an_allowlisted_origin_is_granted_cors(client: TestClient) -> None:
    response = client.get("/health", headers={"Origin": ALLOWED_ORIGIN})

    assert response.headers["access-control-allow-origin"] == ALLOWED_ORIGIN


def test_an_unknown_origin_is_not_granted_cors(client: TestClient) -> None:
    response = client.get("/health", headers={"Origin": FORBIDDEN_ORIGIN})

    assert "access-control-allow-origin" not in response.headers


def test_the_document_count_route_reports_the_store_size(client: TestClient) -> None:
    response = client.get("/docs-count")

    assert response.status_code == 200
    assert response.json() == {"document_count": 0}


def test_a_failing_document_count_leaks_no_internals(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode() -> int:
        raise LeakyBoom("/Users/someone/qdrant exploded")

    monkeypatch.setattr(api_module.shared_vector_store, "get_collection_size", explode)

    response = client.get("/docs-count")

    assert response.status_code == 500
    assert "LeakyBoom" not in response.text
    for marker in LEAK_MARKERS:
        assert marker not in response.text


def test_the_version_route_stays_public(client: TestClient) -> None:
    assert client.get("/version").status_code == 200


def test_the_version_route_reports_the_resolved_configuration(client: TestClient) -> None:
    body = client.get("/version").json()

    assert body["app_version"] == observability.API_VERSION
    assert body["models"] == {role: resolve_model(role)[0] for role in observability.ROLES}
    assert body["reasoning_efforts"] == {
        role: resolve_model(role)[1] for role in observability.ROLES
    }
    assert body["embedding_model"] == EMBEDDING_MODEL_NAME
    assert body["metric_thresholds"] == dict(METRIC_THRESHOLDS)


def test_the_version_route_follows_a_reconfigured_model(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_MODEL", OTHER_QA_MODEL)

    body = client.get("/version").json()

    assert body["models"]["qa"] == OTHER_QA_MODEL
    assert body["models"]["judge"] == resolve_model("judge")[0]


def test_the_version_route_publishes_the_real_thresholds(client: TestClient) -> None:
    thresholds = client.get("/version").json()["metric_thresholds"]

    assert thresholds["faithfulness"] == 0.80
    assert thresholds["answer_relevancy"] == 0.75
    assert thresholds["context_precision"] == 0.70


def test_the_version_route_leaks_no_secret_and_no_path(
    client: TestClient, configured_key: str
) -> None:
    body = client.get("/version").text

    assert configured_key not in body
    for marker in LEAK_MARKERS:
        assert marker not in body


def test_a_misconfigured_model_makes_the_version_route_fail_without_leaking(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QA_MODEL", "gpt-9-not-in-the-table")

    response = client.get("/version")

    assert response.status_code == 500
    assert "gpt-9-not-in-the-table" not in response.text


def test_metrics_on_an_empty_store_reports_absence_not_zero(client: TestClient) -> None:
    body = client.get("/metrics").json()

    assert body["total_runs"] == 0
    assert body["passed_runs"] == 0
    assert body["pass_rate"] is None
    assert body["mean_faithfulness"] is None
    assert body["mean_relevance"] is None
    assert body["mean_context_precision"] is None
    assert body["total_cost_usd"] is None
    assert body["mean_cost_usd"] is None
    assert body["total_tokens"] == 0
    assert body["mean_healing_attempts"] is None
    assert body["healing_sample_runs"] == 0
    assert body["document_count"] == 0


def test_metrics_aggregates_a_populated_store(client: TestClient) -> None:
    _recorded(
        evaluation_passed=True,
        healing_attempts=0,
        input_tokens=1000,
        output_tokens=200,
        cost_usd=0.002,
    )
    _recorded(
        evaluation_passed=False,
        healing_attempts=2,
        input_tokens=500,
        output_tokens=100,
        cost_usd=0.001,
    )

    body = client.get("/metrics").json()

    assert body["total_runs"] == 2
    assert body["passed_runs"] == 1
    assert body["pass_rate"] == 0.5
    assert body["mean_faithfulness"] == pytest.approx(0.9)
    assert body["total_input_tokens"] == 1500
    assert body["total_output_tokens"] == 300
    assert body["total_tokens"] == 1800
    assert body["total_cost_usd"] == pytest.approx(0.003)
    assert body["mean_cost_usd"] == pytest.approx(0.0015)
    assert body["mean_healing_attempts"] == pytest.approx(1.0)
    assert body["healing_sample_runs"] == 2


def test_metrics_never_reports_an_unmeasured_run_as_a_free_perfect_zero(
    client: TestClient,
) -> None:
    _recorded(
        faithfulness_score=None,
        relevance_score=None,
        context_precision_score=None,
        cost_usd=None,
    )

    body = client.get("/metrics").json()

    assert body["total_runs"] == 1
    assert body["mean_faithfulness"] is None
    assert body["mean_relevance"] is None
    assert body["mean_context_precision"] is None
    assert body["total_cost_usd"] is None
    assert body["mean_cost_usd"] is None


def test_metrics_reports_the_vector_store_size(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(api_module.shared_vector_store, "get_collection_size", lambda: 42)

    assert client.get("/metrics").json()["document_count"] == 42


def test_a_failing_metrics_read_leaks_no_internals(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode() -> int:
        raise LeakyBoom("/Users/someone/runs.db exploded")

    monkeypatch.setattr(api_module.shared_vector_store, "get_collection_size", explode)

    response = client.get("/metrics")

    assert response.status_code == 500
    assert "LeakyBoom" not in response.text
    for marker in LEAK_MARKERS:
        assert marker not in response.text


def test_metrics_stays_public(client: TestClient, configured_key: str) -> None:
    assert _get(client, "/metrics").status_code == 200


def test_history_without_a_key_is_unauthorized(client: TestClient, configured_key: str) -> None:
    assert _get(client, "/history").status_code == 401


def test_history_with_the_wrong_key_is_unauthorized(
    client: TestClient, configured_key: str
) -> None:
    assert _get(client, "/history", key="not-the-key").status_code == 401


def test_history_on_an_unconfigured_deployment_fails_closed(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("APP_API_KEY", raising=False)

    assert _get(client, "/history", key=API_KEY).status_code == 403


def test_a_single_run_route_without_a_key_is_unauthorized(
    client: TestClient, configured_key: str
) -> None:
    assert _get(client, f"/history/{UNKNOWN_RUN_ID}").status_code == 401


def test_history_pages_through_the_newest_runs_first(
    client: TestClient, configured_key: str
) -> None:
    stored = [_recorded(question=f"question {index}") for index in range(3)]

    first = _get(client, "/history?limit=2", key=configured_key).json()
    second = _get(client, "/history?limit=2&offset=2", key=configured_key).json()

    assert first["total_runs"] == 3
    assert first["limit"] == 2
    assert first["offset"] == 0
    assert [run["run_id"] for run in first["runs"]] == [stored[2], stored[1]]
    assert [run["run_id"] for run in second["runs"]] == [stored[0]]
    assert second["offset"] == 2


def test_history_defaults_to_a_bounded_page(client: TestClient, configured_key: str) -> None:
    body = _get(client, "/history", key=configured_key).json()

    assert body["limit"] == observability.DEFAULT_HISTORY_LIMIT
    assert body["runs"] == []


@pytest.mark.parametrize(
    "window",
    [
        f"limit={observability.MAX_HISTORY_LIMIT + 1}",
        "limit=0",
        "limit=-1",
        "offset=-1",
        "limit=all",
    ],
)
def test_history_refuses_an_out_of_range_window(
    client: TestClient, configured_key: str, window: str
) -> None:
    assert _get(client, f"/history?{window}", key=configured_key).status_code == 422


def test_history_allows_exactly_the_maximum_page(client: TestClient, configured_key: str) -> None:
    url = f"/history?limit={observability.MAX_HISTORY_LIMIT}"

    assert _get(client, url, key=configured_key).status_code == 200


def test_history_returns_one_recorded_run_in_full(client: TestClient, configured_key: str) -> None:
    run_id = _recorded(healing_attempts=1, cost_usd=0.004, input_tokens=120)

    body = _get(client, f"/history/{run_id}", key=configured_key).json()

    assert body["run_id"] == run_id
    assert body["question"] == QUESTION
    assert body["faithfulness_score"] == 0.9
    assert body["healing_attempts"] == 1
    assert body["cost_usd"] == pytest.approx(0.004)
    assert body["qa_model"] == resolve_model("qa")[0]


def test_a_stored_providers_error_text_never_reaches_a_history_body(
    client: TestClient, configured_key: str
) -> None:
    run_id = _recorded(eval_status="failed", error=PROVIDER_ERROR_TEXT)

    page = _get(client, "/history", key=configured_key)
    single = _get(client, f"/history/{run_id}", key=configured_key)

    for response in (page, single):
        assert response.status_code == 200
        assert PROVIDER_ERROR_TEXT not in response.text
        assert "OpenAIInvalidRequestError" not in response.text
    assert single.json()["has_error"] is True
    assert single.json()["eval_status"] == "failed"
    assert "error" not in single.json()


def test_a_clean_stored_run_reports_no_error(client: TestClient, configured_key: str) -> None:
    run_id = _recorded(error=None)

    body = _get(client, f"/history/{run_id}", key=configured_key).json()

    assert body["has_error"] is False


def test_an_unmeasured_stored_run_reads_back_as_null_not_zero(
    client: TestClient, configured_key: str
) -> None:
    run_id = _recorded(faithfulness_score=None, cost_usd=None)

    body = _get(client, f"/history/{run_id}", key=configured_key).json()

    assert body["faithfulness_score"] is None
    assert body["cost_usd"] is None


def test_an_unknown_run_id_is_not_found(client: TestClient, configured_key: str) -> None:
    response = _get(client, f"/history/{UNKNOWN_RUN_ID}", key=configured_key)

    assert response.status_code == 404
    for marker in LEAK_MARKERS:
        assert marker not in response.text


def test_an_oversized_run_id_is_rejected_before_any_query(
    client: TestClient, configured_key: str
) -> None:
    url = "/history/" + "a" * (observability.MAX_RUN_ID_CHARS + 1)

    assert _get(client, url, key=configured_key).status_code == 422


def test_the_log_formatter_emits_one_parseable_json_object(correlation_id: str) -> None:
    line = observability.JsonLogFormatter().format(
        _record(method="GET", path="/health", status_code=200, duration_ms=1.5)
    )
    payload = json.loads(line)

    assert "\n" not in line
    assert payload["correlation_id"] == correlation_id
    assert payload["message"] == "ran once"
    assert payload["level"] == "INFO"
    assert payload["logger"] == "api.main"
    assert payload["timestamp"].startswith("20")
    assert payload["method"] == "GET"
    assert payload["path"] == "/health"
    assert payload["status_code"] == 200
    assert payload["duration_ms"] == 1.5


def test_the_log_formatter_reprs_a_value_json_cannot_encode(correlation_id: str) -> None:
    line = observability.JsonLogFormatter().format(_record(path=object()))
    payload = json.loads(line)

    assert payload["level"] == "INFO"
    assert "object object" in payload["path"]


def test_the_log_formatter_survives_a_circular_value(correlation_id: str) -> None:
    circular: dict[str, object] = {}
    circular["self"] = circular

    line = observability.JsonLogFormatter().format(_record(path=circular))

    assert "\n" not in line
    assert isinstance(json.loads(line), dict)
    assert correlation_id in line


def test_the_log_formatter_reports_a_broken_format_string(correlation_id: str) -> None:
    record = logging.LogRecord(
        name="api.main",
        level=logging.INFO,
        pathname="api/main.py",
        lineno=1,
        msg="ran %d times",
        args=("not-a-number",),
        exc_info=None,
    )

    payload = json.loads(observability.JsonLogFormatter().format(record))

    assert "unformattable" in payload["message"]


def test_the_log_formatter_keeps_the_traceback_out_of_the_message(
    correlation_id: str,
) -> None:
    try:
        _raise_leaky()
    except LeakyBoom:
        payload = json.loads(
            observability.JsonLogFormatter().format(_record(exc_info=sys.exc_info()))
        )

    assert "Traceback" in payload["exception"]
    assert "Traceback" not in payload["message"]


def test_every_request_is_logged_as_structured_json(
    client: TestClient, log_stream: io.StringIO
) -> None:
    client.get("/health")

    entry = next(item for item in _entries(log_stream) if item.get("path") == "/health")

    assert entry["method"] == "GET"
    assert entry["status_code"] == 200
    assert entry["level"] == "INFO"
    assert entry["logger"] == "api.observability"
    assert entry["duration_ms"] >= 0
    assert entry["correlation_id"]


def test_each_request_gets_its_own_correlation_id(
    client: TestClient, log_stream: io.StringIO
) -> None:
    client.get("/health")
    client.get("/health")

    ids = [
        entry["correlation_id"] for entry in _entries(log_stream) if entry.get("path") == "/health"
    ]

    assert len(ids) == 2
    assert ids[0] != ids[1]


def test_the_error_id_a_client_is_given_can_be_grepped_out_of_the_log(
    client: TestClient,
    configured_key: str,
    monkeypatch: pytest.MonkeyPatch,
    log_stream: io.StringIO,
) -> None:
    def explode(*args: object) -> PipelineState:
        raise LeakyBoom("/Users/someone/secret/path.py exploded")

    monkeypatch.setattr(api_module, "run_pipeline", explode)

    response = _post(client, key=configured_key)
    quoted = CORRELATION_PATTERN.search(response.json()["detail"])
    entries = _entries(log_stream)

    assert response.status_code == 500
    assert quoted is not None
    assert any(
        entry["correlation_id"] == quoted.group(1) and "Traceback" in str(entry.get("exception"))
        for entry in entries
    )
    assert any(
        entry["correlation_id"] == quoted.group(1) and entry.get("status_code") == 500
        for entry in entries
    )


def _summary(**overrides: object) -> dict[str, object]:
    """A batch summary as ``run_full_evaluation`` returns one, refusals included."""
    summary: dict[str, object] = {
        "total": 2,
        "passed": 2,
        "measured_count": 2,
        "faithfulness_not_applicable": 1,
        "relevance_not_applicable": 1,
        "context_precision_not_applicable": 1,
        "avg_faithfulness": 1.0,
        "avg_relevance": 0.9,
        "avg_context_precision": 0.8,
        "by_category": [
            {
                "category": "factual",
                "total": 1,
                "passed": 1,
                "measured_count": 1,
                "faithfulness_not_applicable": 0,
                "relevance_not_applicable": 0,
                "context_precision_not_applicable": 0,
                "avg_faithfulness": 1.0,
                "avg_relevance": 0.9,
                "avg_context_precision": 0.8,
            },
            {
                "category": "refusal",
                "total": 1,
                "passed": 1,
                "measured_count": 1,
                "faithfulness_not_applicable": 1,
                "relevance_not_applicable": 1,
                "context_precision_not_applicable": 1,
                "avg_faithfulness": None,
                "avg_relevance": None,
                "avg_context_precision": None,
            },
        ],
        "results": [
            {
                "question": QUESTION,
                "category": "refusal",
                "faithfulness_applicable": False,
                "relevance_applicable": False,
                "context_precision_applicable": False,
            }
        ],
    }
    summary.update(overrides)
    return summary


def test_the_batch_route_is_key_gated_like_every_other_paid_route(
    client: TestClient, configured_key: str
) -> None:
    del configured_key

    assert client.post("/evaluate").status_code == 401


def test_the_batch_route_publishes_the_per_category_breakdown(
    client: TestClient, configured_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A field the summary gains but the response model omits is silently lost."""
    monkeypatch.setattr(api_module, "run_full_evaluation", _summary)

    body = client.post("/evaluate", headers={"X-API-Key": configured_key}).json()
    by_name = {entry["category"]: entry for entry in body["by_category"]}

    assert body["pass_rate"] == 1.0
    assert body["faithfulness_not_applicable"] == 1
    assert body["relevance_not_applicable"] == 1
    assert body["context_precision_not_applicable"] == 1
    assert set(by_name) == {"factual", "refusal"}
    # None, not 0.0: no refusal row owed any of the three, so none was averaged.
    assert by_name["refusal"]["avg_faithfulness"] is None
    assert by_name["refusal"]["avg_relevance"] is None
    assert by_name["refusal"]["avg_context_precision"] is None
    assert by_name["refusal"]["faithfulness_not_applicable"] == 1
    assert by_name["refusal"]["context_precision_not_applicable"] == 1
    for flag in (
        "faithfulness_applicable",
        "relevance_applicable",
        "context_precision_applicable",
    ):
        assert body["details"][0][flag] is False


def test_an_empty_batch_reports_no_pass_rate_rather_than_zero(
    client: TestClient, configured_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        api_module,
        "run_full_evaluation",
        lambda: _summary(total=0, passed=0, measured_count=0, by_category=[], results=[]),
    )

    body = client.post("/evaluate", headers={"X-API-Key": configured_key}).json()

    assert body["pass_rate"] is None


def test_a_batch_failure_leaks_no_traceback(
    client: TestClient, configured_key: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode() -> dict[str, object]:
        raise LeakyBoom("/Users/someone/secret/path.py exploded")

    monkeypatch.setattr(api_module, "run_full_evaluation", explode)

    response = client.post("/evaluate", headers={"X-API-Key": configured_key})

    assert response.status_code == 500
    assert not any(marker in response.text for marker in LEAK_MARKERS)
