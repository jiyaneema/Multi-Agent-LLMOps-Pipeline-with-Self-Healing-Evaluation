"""The presentation layer's pure helpers, which had no coverage at all.

Nothing here renders: every ``render_*`` function in ``frontend.ui_theme`` needs
a live Streamlit script context, so the tests target the functions that decide
*what* is rendered -- score parsing, source normalisation, upload admission, the
prompt diff and the status copy. Those are where the project's two load-bearing
invariants live: an unmeasured metric never becomes a number, and nothing an LLM
or an uploader produced is ever trusted as markup or as a path.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest

from frontend.ui_theme import (
    MAX_UPLOAD_BYTES,
    METRIC_COLORS,
    METRIC_HELP,
    METRIC_LABELS,
    NOT_MEASURED_LABEL,
    PIPELINE_STAGES,
    AnswerDraft,
    AttemptPoint,
    EvalOutcome,
    PublishedVerdict,
    SourceRecord,
    StageProgress,
    _eval_status_message,
    _resolve_upload_destination,
    build_prompt_diff,
    category_table_records,
    corpus_documents,
    describe_size_limit,
    error_reference,
    format_score,
    healing_delta_presentation,
    load_metric_thresholds,
    metric_thresholds,
    normalise_source_records,
    parse_attempts,
    parse_score,
    plan_upload,
    published_verdict,
    save_uploaded_documents,
    score_gauge,
    stage_row_markup,
)


@dataclass(frozen=True, slots=True)
class FakeUpload:
    """The three members of the UploadedDocument protocol, and nothing else."""

    name: str
    payload: bytes

    @property
    def size(self) -> int:
        return len(self.payload)

    def getvalue(self) -> bytes:
        return self.payload


# --- Score parsing -------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (0.0, 0.0),
        (1, 1.0),
        (0.73, 0.73),
        (None, None),
        ("0.9", None),
        (True, None),
        (False, None),
        (float("nan"), None),
    ],
)
def test_parse_score_accepts_only_real_numbers(raw: object, expected: float | None) -> None:
    assert parse_score(raw) == expected or (parse_score(raw) is None and expected is None)


def test_parse_score_keeps_a_measured_zero_distinct_from_absence() -> None:
    # The whole point of the invariant: 0.0 is a verdict, None is a gap.
    assert parse_score(0.0) == 0.0
    assert parse_score(None) is None
    assert format_score(parse_score(0.0)) == "0.00"
    assert format_score(parse_score(None)) == NOT_MEASURED_LABEL


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.0, "0.00"), (0.8156, "0.82"), (1.0, "1.00"), (None, NOT_MEASURED_LABEL)],
)
def test_format_score(value: float | None, expected: str) -> None:
    assert format_score(value) == expected


# --- Thresholds ----------------------------------------------------------


def test_metric_thresholds_never_imports_the_evaluator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("frontend.ui_theme._threshold_cache", None)
    monkeypatch.delitem(sys.modules, "agents.eval_agent", raising=False)
    assert metric_thresholds() == {}
    assert "agents.eval_agent" not in sys.modules


def test_metric_thresholds_serves_the_cache_without_the_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("frontend.ui_theme._threshold_cache", {"faithfulness": 0.8})
    monkeypatch.delitem(sys.modules, "agents.eval_agent", raising=False)
    assert metric_thresholds() == {"faithfulness": 0.8}


def test_load_metric_thresholds_rekeys_the_evaluator_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("frontend.ui_theme._threshold_cache", None)
    from agents.eval_agent import CONTEXT_PRECISION, FAITHFULNESS, METRIC_THRESHOLDS, RELEVANCE

    bars = load_metric_thresholds()

    # "answer_relevancy" is the RAGAS metric name; the UI calls it "relevance".
    assert bars["faithfulness"] == METRIC_THRESHOLDS[FAITHFULNESS]
    assert bars["relevance"] == METRIC_THRESHOLDS[RELEVANCE]
    assert bars["context_precision"] == METRIC_THRESHOLDS[CONTEXT_PRECISION]
    assert set(bars) == set(METRIC_COLORS)


def test_every_metric_has_a_colour_a_label_and_a_tooltip() -> None:
    assert set(METRIC_COLORS) == set(METRIC_LABELS) == set(METRIC_HELP)


# --- Gauges --------------------------------------------------------------


def test_score_gauge_plots_the_measured_value_and_its_own_threshold() -> None:
    figure = score_gauge("faithfulness", 0.42, 0.80)
    indicator = figure.data[0]

    assert indicator.value == 0.42
    assert indicator.gauge.threshold.value == 0.80
    assert indicator.gauge.bar.color == METRIC_COLORS["faithfulness"]
    assert [step.range for step in indicator.gauge.steps] == [(0.0, 0.80), (0.80, 1.0)]


def test_score_gauge_without_a_threshold_draws_no_marker() -> None:
    figure = score_gauge("relevance", 0.9, None)
    indicator = figure.data[0]

    assert indicator.value == 0.9
    assert indicator.gauge.threshold.value is None
    assert indicator.gauge.steps == ()


# --- Source citations ----------------------------------------------------


def test_normalise_plain_string_chunks_keeps_text_and_admits_no_provenance() -> None:
    records = normalise_source_records(["  first chunk  ", "second chunk"])

    assert [record.content for record in records] == ["first chunk", "second chunk"]
    assert all(record.source is None for record in records)
    assert all(record.similarity is None for record in records)
    assert records[0].display_source == "unknown source"


def test_normalise_reads_retrieve_with_sources_rows() -> None:
    (record,) = normalise_source_records(
        [
            {
                "content": "MLOps extends DevOps.",
                "source": "/abs/data/sample_docs/mlops_guide.txt",
                "chunk_id": "mlops_guide.txt:12",
                "similarity_score": 0.8421,
            }
        ]
    )

    assert record.content == "MLOps extends DevOps."
    assert record.display_source == "mlops_guide.txt"
    assert record.chunk_id == "mlops_guide.txt:12"
    assert record.similarity == pytest.approx(0.8421)


def test_normalise_reads_a_langchain_document_shape() -> None:
    (record,) = normalise_source_records(
        [
            {
                "page_content": "Neural networks stack layers.",
                "metadata": {
                    "source_file": "ai_fundamentals.txt",
                    "chunk_id": "ai_fundamentals.txt:3",
                    "similarity_score": 0.7719,
                },
            }
        ]
    )

    assert record.display_source == "ai_fundamentals.txt"
    assert record.similarity == pytest.approx(0.7719)


def test_normalise_reads_an_object_with_attributes() -> None:
    document = SimpleNamespace(
        page_content="attribute-carrying chunk",
        metadata={"source_file": "llm_concepts.txt", "similarity_score": 0.5},
    )

    (record,) = normalise_source_records([document])

    assert record.content == "attribute-carrying chunk"
    assert record.display_source == "llm_concepts.txt"
    assert record.similarity == 0.5


def test_normalise_drops_rows_that_carry_no_text() -> None:
    records = normalise_source_records(["", "   ", {"source": "x.txt"}, {"content": "kept"}, None])

    assert [record.content for record in records] == ["kept"]


@pytest.mark.parametrize("raw", [None, "a bare string", b"bytes", 7])
def test_normalise_refuses_non_sequences(raw: object) -> None:
    assert normalise_source_records(raw) == ()


def test_normalise_never_invents_a_similarity_score() -> None:
    (record,) = normalise_source_records([{"content": "no score here"}])
    assert record.similarity is None


def test_display_source_falls_back_to_the_raw_value_when_it_has_no_basename() -> None:
    assert SourceRecord(content="x", source="plain-name").display_source == "plain-name"


# --- Healing trail -------------------------------------------------------


def test_parse_attempts_keeps_unmeasured_metrics_as_none() -> None:
    points = parse_attempts(
        {
            "attempts": [
                {
                    "attempt": 0,
                    "faithfulness_score": 0.42,
                    "relevance_score": None,
                    "context_precision_score": float("nan"),
                    "mean_measured_score": 0.42,
                    "eval_status": "failed",
                    "evaluation_passed": False,
                }
            ]
        }
    )

    (point,) = points
    assert point.faithfulness == 0.42
    assert point.relevance is None
    assert point.context_precision is None
    assert point.eval_status == "failed"
    assert point.passed is False


def test_parse_attempts_skips_rows_that_are_not_mappings() -> None:
    points = parse_attempts({"attempts": ["junk", 3, {"attempt": 1}]})
    assert [point.attempt for point in points] == [1]


@pytest.mark.parametrize("report", [{}, {"attempts": None}, {"attempts": []}, {"attempts": "no"}])
def test_parse_attempts_handles_a_missing_trail(report: dict[str, object]) -> None:
    assert parse_attempts(report) == ()


def test_attempt_point_reads_a_metric_by_its_ui_name() -> None:
    point = AttemptPoint(
        attempt=1,
        faithfulness=0.9,
        relevance=None,
        context_precision=0.6,
        mean_score=0.75,
        eval_status="ok",
        passed=False,
    )

    assert point.score("faithfulness") == 0.9
    assert point.score("relevance") is None
    assert point.score("context_precision") == 0.6


# --- Healing delta framing -----------------------------------------------

# The case the verdict-first ``attempt_rank`` introduced: a high mean that fails
# one threshold, beaten by a lower mean that passes. 0.69 context precision sits
# under its 0.70 bar, so attempt 0 fails on 0.8967.
_FAILING_HIGH_MEAN = 0.8967
_PASSING_LOW_MEAN = 0.75


def _trail(*, published_passed: bool) -> dict[str, object]:
    return {
        "attempts": [
            {
                "attempt": 0,
                "faithfulness_score": 1.0,
                "relevance_score": 1.0,
                "context_precision_score": 0.69,
                "mean_measured_score": _FAILING_HIGH_MEAN,
                "eval_status": "ok",
                "evaluation_passed": False,
            },
            {
                "attempt": 1,
                "faithfulness_score": 0.8,
                "relevance_score": 0.76,
                "context_precision_score": 0.69,
                "mean_measured_score": _PASSING_LOW_MEAN,
                "eval_status": "ok",
                "evaluation_passed": published_passed,
            },
        ],
        "best_attempt": 1,
    }


def test_negative_delta_on_a_passing_attempt_is_not_a_regression() -> None:
    """Given the published attempt passed, When the mean fell, Then no failure tone."""
    report = _trail(published_passed=True)
    delta = _PASSING_LOW_MEAN - _FAILING_HIGH_MEAN

    presented = healing_delta_presentation(
        delta, published_verdict(parse_attempts(report), report["best_attempt"])
    )

    assert presented.tone != "is-down"
    assert presented.tone == ""
    assert presented.text == "-0.147"
    assert "passed its category's verdict" in presented.note


def test_negative_delta_on_a_failing_attempt_stays_a_regression() -> None:
    """Given the published attempt failed, When the mean fell, Then the failure tone."""
    report = _trail(published_passed=False)

    presented = healing_delta_presentation(
        _PASSING_LOW_MEAN - _FAILING_HIGH_MEAN,
        published_verdict(parse_attempts(report), report["best_attempt"]),
    )

    assert presented.tone == "is-down"
    assert presented.note == ""


def test_a_rise_that_still_fails_is_not_painted_as_success() -> None:
    presented = healing_delta_presentation(0.2, "failed")

    assert presented.tone == ""
    assert presented.text == "+0.200"
    assert "still failed" in presented.note


def test_a_rise_that_passes_reads_as_success() -> None:
    presented = healing_delta_presentation(0.2, "passed")

    assert presented.tone == "is-up"
    assert presented.text == "+0.200"
    assert presented.note == ""


@pytest.mark.parametrize("verdict", ["passed", "failed", "unknown"])
def test_an_unmeasured_delta_never_becomes_a_number(verdict: PublishedVerdict) -> None:
    presented = healing_delta_presentation(None, verdict)

    assert presented.text == NOT_MEASURED_LABEL
    assert presented.tone == ""


@pytest.mark.parametrize("verdict", ["passed", "failed", "unknown"])
def test_an_unmoved_delta_carries_no_tone(verdict: PublishedVerdict) -> None:
    presented = healing_delta_presentation(0.0, verdict)

    assert presented.text == "+0.000"
    assert presented.tone == ""


def test_an_unidentifiable_published_attempt_is_framed_without_a_tone() -> None:
    """Given no verdict is reachable, When the mean fell, Then neither reading is asserted."""
    points = parse_attempts(_trail(published_passed=True))
    presented = healing_delta_presentation(-0.147, published_verdict(points, 7))

    assert presented.tone == ""
    assert presented.text == "-0.147"


@pytest.mark.parametrize("best", [None, "1", True, 1.0])
def test_a_non_integer_best_attempt_leaves_the_verdict_unknown(best: object) -> None:
    points = parse_attempts(_trail(published_passed=True))
    assert published_verdict(points, best) == "unknown"


# --- Prompt diff ---------------------------------------------------------


def test_build_prompt_diff_reports_no_change_when_only_whitespace_differs() -> None:
    assert build_prompt_diff("same text", "  same text  ") == ()


def test_build_prompt_diff_classifies_added_and_removed_lines() -> None:
    lines = build_prompt_diff("one\ntwo\nthree", "one\ntwo rewritten\nthree")

    added = [line.text for line in lines if line.kind == "add"]
    removed = [line.text for line in lines if line.kind == "del"]
    assert added == ["two rewritten"]
    assert removed == ["two"]
    assert [line.kind for line in lines[:3]] == ["meta", "meta", "meta"]


def test_build_prompt_diff_keeps_markup_as_inert_text() -> None:
    lines = build_prompt_diff("before", "<script>alert(1)</script>")

    assert any(line.text == "<script>alert(1)</script>" and line.kind == "add" for line in lines)


def test_build_prompt_diff_context_window_is_configurable() -> None:
    before = "\n".join(str(n) for n in range(20))
    after = before.replace("10", "ten")

    tight = build_prompt_diff(before, after, context_lines=0)
    loose = build_prompt_diff(before, after, context_lines=5)
    assert len(tight) < len(loose)


# --- Error references ----------------------------------------------------


def test_error_reference_is_short_stable_and_whitespace_insensitive() -> None:
    reference = error_reference("RuntimeError: provider exploded")

    assert len(reference) == 8
    assert int(reference, 16) >= 0
    assert reference == error_reference("  RuntimeError: provider exploded\n")


def test_error_reference_separates_different_failures() -> None:
    assert error_reference("timeout") != error_reference("bad key")


# --- Verdict copy --------------------------------------------------------


def _outcome(**overrides: object) -> EvalOutcome:
    base: dict[str, object] = {
        "evaluation_passed": False,
        "eval_status": "ok",
        "qa_status": "ok",
        "healing_attempts": 0,
        "has_context": True,
        "error": None,
    }
    return EvalOutcome(**{**base, **overrides})  # type: ignore[arg-type]


def test_eval_status_message_covers_seven_distinct_outcomes() -> None:
    cases = [
        _outcome(qa_status="failed"),
        _outcome(eval_status="failed"),
        _outcome(eval_status="pending"),
        _outcome(evaluation_passed=True, healing_attempts=2),
        _outcome(evaluation_passed=True),
        _outcome(healing_attempts=2),
        _outcome(has_context=False),
        _outcome(),
    ]
    messages = [_eval_status_message(case)[1] for case in cases]

    assert len(set(messages)) == len(messages)
    assert all(message for message in messages)


@pytest.mark.parametrize(
    ("outcome", "tone"),
    [
        (_outcome(evaluation_passed=True), "pass"),
        (_outcome(evaluation_passed=True, healing_attempts=1), "pass"),
        (_outcome(qa_status="failed"), "warn"),
        (_outcome(eval_status="failed"), "warn"),
        (_outcome(eval_status="pending"), "warn"),
        (_outcome(has_context=False), "warn"),
    ],
)
def test_eval_status_tone(outcome: EvalOutcome, tone: str) -> None:
    assert _eval_status_message(outcome)[0] == tone


def test_a_failed_evaluation_never_claims_the_answer_was_judged() -> None:
    _, message = _eval_status_message(_outcome(eval_status="failed"))
    assert "never measured" in message


def test_passed_first_try_requires_an_unaided_pass() -> None:
    assert _outcome(evaluation_passed=True).passed_first_try is True
    assert _outcome(evaluation_passed=True, healing_attempts=1).passed_first_try is False
    assert _outcome(healing_attempts=0).passed_first_try is False


def test_eval_outcome_from_result_reads_an_untyped_payload() -> None:
    outcome = EvalOutcome.from_result(
        {
            "evaluation_passed": "yes",
            "healing_attempts": "2",
            "retrieved_chunks": ["a"],
            "error": "   ",
        }
    )

    # A truthy non-True value is not a pass, and a blank error is not an error.
    assert outcome.evaluation_passed is False
    assert outcome.healing_attempts == 0
    assert outcome.has_context is True
    assert outcome.error is None


# --- Stage tracker -------------------------------------------------------


def test_stage_row_markup_shows_the_measured_duration_once_a_node_is_done() -> None:
    spec = PIPELINE_STAGES[0]
    row = stage_row_markup(spec, StageProgress(state="done", runs=1, seconds=1.25), now=100.0)

    assert "1.2s" in row
    assert "✅" in row
    assert spec.label in row


def test_stage_row_markup_counts_repeat_runs_of_a_looping_node() -> None:
    spec = PIPELINE_STAGES[1]
    row = stage_row_markup(spec, StageProgress(state="done", runs=3, seconds=4.0), now=0.0)

    assert "(run 3)" in row


def test_an_idle_stage_claims_no_time() -> None:
    row = stage_row_markup(PIPELINE_STAGES[3], StageProgress(), now=0.0)

    assert "is-idle" in row
    assert "s</span>" not in row


def test_a_running_stage_adds_live_elapsed_time_to_what_it_already_spent() -> None:
    row = stage_row_markup(
        PIPELINE_STAGES[2],
        StageProgress(state="running", runs=1, seconds=2.0, started_at=10.0),
        now=13.0,
    )

    assert "5.0s" in row


def test_stage_row_markup_escapes_its_labels() -> None:
    from frontend.ui_theme import StageSpec

    row = stage_row_markup(
        StageSpec(node="x", label="<b>bold</b>", note="a & b"),
        StageProgress(state="done", runs=1, seconds=0.5),
        now=0.0,
    )

    assert "<b>bold</b>" not in row
    assert "&lt;b&gt;bold&lt;/b&gt;" in row
    assert "a &amp; b" in row


def test_every_pipeline_stage_is_uniquely_named() -> None:
    nodes = [spec.node for spec in PIPELINE_STAGES]
    assert len(set(nodes)) == len(nodes)
    assert nodes == ["ingestion", "qa", "eval", "healer"]


# --- Live answer ---------------------------------------------------------


def test_tokens_of_one_attempt_accumulate_in_order() -> None:
    draft = AnswerDraft()

    for token in ("Qdrant ", "stores ", "vectors."):
        draft.push(token, attempt=0)

    assert draft.text == "Qdrant stores vectors."


def test_a_healing_retry_replaces_the_previous_answer_rather_than_extending_it() -> None:
    draft = AnswerDraft()
    draft.push("A poor first answer.", attempt=0)

    draft.push("A better ", attempt=1)
    draft.push("second answer.", attempt=1)

    assert draft.text == "A better second answer."
    assert draft.attempt == 1


def test_push_returns_the_text_drawn_so_far() -> None:
    draft = AnswerDraft()

    assert draft.push("half", attempt=0) == "half"
    assert draft.push(" done", attempt=0) == "half done"


def test_a_third_attempt_starts_clean_again() -> None:
    draft = AnswerDraft()
    draft.push("first", attempt=0)
    draft.push("second", attempt=1)

    draft.push("third", attempt=2)

    assert draft.text == "third"


# --- Upload admission ----------------------------------------------------


def test_plan_upload_accepts_an_ordinary_new_file(tmp_path: Path) -> None:
    decision = plan_upload("notes.txt", 1024, tmp_path)

    assert decision.rejection is None
    assert decision.overwrites is False
    assert decision.destination == tmp_path / "notes.txt"


def test_plan_upload_rejects_a_file_over_the_ceiling(tmp_path: Path) -> None:
    decision = plan_upload("huge.txt", MAX_UPLOAD_BYTES + 1, tmp_path)

    assert decision.destination is None
    assert decision.rejection is not None
    assert describe_size_limit() in decision.rejection
    assert "over the" in decision.rejection


def test_plan_upload_accepts_a_file_exactly_on_the_ceiling(tmp_path: Path) -> None:
    assert plan_upload("edge.txt", MAX_UPLOAD_BYTES, tmp_path).rejection is None


def test_plan_upload_rejects_an_empty_file(tmp_path: Path) -> None:
    decision = plan_upload("empty.txt", 0, tmp_path)

    assert decision.destination is None
    assert decision.rejection == "the file is empty"


def test_plan_upload_flags_an_existing_name_instead_of_silently_replacing(tmp_path: Path) -> None:
    (tmp_path / "corpus.txt").write_text("original", encoding="utf-8")

    decision = plan_upload("corpus.txt", 10, tmp_path)

    assert decision.overwrites is True
    assert decision.rejection is None


@pytest.mark.parametrize("hostile", ["   ", ".", "..", "payload.exe", "archive.tar.gz", "x.PDF.js"])
def test_plan_upload_refuses_a_name_it_cannot_make_safe(hostile: str, tmp_path: Path) -> None:
    decision = plan_upload(hostile, 10, tmp_path)

    assert decision.destination is None
    assert decision.rejection is not None


@pytest.mark.parametrize(
    "hostile",
    ["../escape.txt", "../../../../etc/passwd.txt", "/etc/passwd.txt", "sub/dir/notes.txt"],
)
def test_plan_upload_strips_a_traversal_rather_than_following_it(
    hostile: str, tmp_path: Path
) -> None:
    # The defence neutralises rather than rejects: every directory component is
    # stripped, so the write lands inside the corpus under a bare filename.
    decision = plan_upload(hostile, 10, tmp_path)

    assert decision.destination is not None
    assert decision.destination.parent == tmp_path.resolve()
    assert decision.destination.name == Path(hostile).name


@pytest.mark.parametrize(
    "hostile",
    ["../escape.txt", "/etc/passwd.txt", "sub/dir/notes.txt", "..\\windows\\evil.txt"],
)
def test_resolve_upload_destination_never_leaves_the_corpus(hostile: str, tmp_path: Path) -> None:
    try:
        destination = _resolve_upload_destination(hostile, tmp_path)
    except ValueError:
        return
    assert destination.is_relative_to(tmp_path.resolve())
    assert destination.parent == tmp_path.resolve()


def test_describe_size_limit_matches_the_constant() -> None:
    assert describe_size_limit(16 * 1024 * 1024) == "16 MB"
    assert describe_size_limit(4 * 1024 * 1024) == "4 MB"


# --- Upload writing ------------------------------------------------------


@pytest.fixture
def corpus(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "sample_docs"
    target.mkdir()
    monkeypatch.setattr("frontend.ui_theme.get_sample_docs_dir", lambda: target)
    return target


def test_save_writes_a_new_document(corpus: Path) -> None:
    result = save_uploaded_documents([FakeUpload("notes.txt", b"hello")])

    assert result.saved == ("notes.txt",)
    assert result.rejected == ()
    assert (corpus / "notes.txt").read_bytes() == b"hello"


def test_save_holds_back_an_overwrite_until_it_is_allowed(corpus: Path) -> None:
    (corpus / "notes.txt").write_bytes(b"original")

    blocked = save_uploaded_documents([FakeUpload("notes.txt", b"replacement")])

    assert blocked.needs_confirmation == ("notes.txt",)
    assert blocked.saved == ()
    assert (corpus / "notes.txt").read_bytes() == b"original"


def test_save_replaces_only_when_overwrite_is_allowed(corpus: Path) -> None:
    (corpus / "notes.txt").write_bytes(b"original")

    allowed = save_uploaded_documents(
        [FakeUpload("notes.txt", b"replacement")], allow_overwrite=True
    )

    assert allowed.overwritten == ("notes.txt",)
    assert allowed.saved == ()
    assert (corpus / "notes.txt").read_bytes() == b"replacement"


def test_save_rejects_an_oversize_payload_by_its_real_byte_count(corpus: Path) -> None:
    result = save_uploaded_documents([FakeUpload("big.txt", b"x" * 64)], max_bytes=32)

    assert result.saved == ()
    assert len(result.rejected) == 1
    assert "over the" in result.rejected[0]
    assert not (corpus / "big.txt").exists()


def test_save_reports_each_file_separately(corpus: Path) -> None:
    (corpus / "existing.txt").write_bytes(b"original")

    result = save_uploaded_documents(
        [
            FakeUpload("fresh.txt", b"new"),
            FakeUpload("existing.txt", b"replacement"),
            FakeUpload("huge.txt", b"y" * (2 * 1024 * 1024)),
            FakeUpload("../escape.txt", b"nope"),
        ],
        max_bytes=1024 * 1024,
    )

    assert result.saved == ("fresh.txt", "escape.txt")
    assert result.needs_confirmation == ("existing.txt",)
    assert result.rejected == ("huge.txt — it is 2.0 MB, over the 1 MB limit",)
    assert (corpus / "escape.txt").exists()
    assert not (corpus.parent / "escape.txt").exists()


@pytest.mark.parametrize("uploads", [None, []])
def test_save_with_nothing_to_do(uploads: list[object] | None) -> None:
    result = save_uploaded_documents(uploads)  # type: ignore[arg-type]

    assert result.saved == ()
    assert result.rejected == ()
    assert result.needs_confirmation == ()


# --- Corpus listing ------------------------------------------------------


def test_corpus_documents_lists_only_ingestible_files(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a", encoding="utf-8")
    (tmp_path / "b.pdf").write_bytes(b"%PDF-")
    (tmp_path / "c.md").write_text("ignored", encoding="utf-8")
    (tmp_path / "nested").mkdir()

    names = [document.name for document in corpus_documents(tmp_path)]

    assert names == ["a.txt", "b.pdf"]


def test_corpus_documents_on_a_missing_directory(tmp_path: Path) -> None:
    assert corpus_documents(tmp_path / "absent") == ()


def test_corpus_document_size_label_switches_unit_at_one_mib(tmp_path: Path) -> None:
    (tmp_path / "small.txt").write_bytes(b"x" * 2048)
    (tmp_path / "large.txt").write_bytes(b"x" * (2 * 1024 * 1024))

    labels = {document.name: document.size_label for document in corpus_documents(tmp_path)}

    assert labels["small.txt"] == "2.0 KB"
    assert labels["large.txt"] == "2.00 MB"


# --- the per-category batch breakdown -----------------------------------

FACTUAL_SUMMARY = {
    "category": "factual",
    "total": 15,
    "passed": 9,
    "measured_count": 15,
    "faithfulness_not_applicable": 0,
    "relevance_not_applicable": 0,
    "context_precision_not_applicable": 0,
    "avg_faithfulness": 0.97,
    "avg_relevance": 0.81,
    "avg_context_precision": 0.75,
}

# Every metric absent and every count at the row total, which is what a refusal
# category now publishes: ``avg_faithfulness 1.0`` and ``avg_context_precision
# 0.46`` were the figures the per-metric change removed, not numbers to keep.
REFUSAL_SUMMARY = {
    "category": "refusal",
    "total": 5,
    "passed": 5,
    "measured_count": 5,
    "faithfulness_not_applicable": 5,
    "relevance_not_applicable": 5,
    "context_precision_not_applicable": 5,
    "avg_faithfulness": None,
    "avg_relevance": None,
    "avg_context_precision": None,
}


def test_each_category_row_carries_the_criteria_that_decided_it() -> None:
    """Two pass rates graded on different rules must not look comparable."""
    rows = category_table_records([FACTUAL_SUMMARY, REFUSAL_SUMMARY])
    by_name = {row["category"]: row for row in rows}

    assert by_name["factual"]["criteria"] == "every metric at its own bar"
    assert "declined" in str(by_name["refusal"]["criteria"])
    assert by_name["factual"]["passed"] == "9 / 15"
    assert by_name["factual"]["pass_rate"] == "60.0%"


def test_a_not_applicable_average_is_reported_as_absent_not_as_zero() -> None:
    (row,) = category_table_records([REFUSAL_SUMMARY])

    assert row["faithfulness"] is None
    assert row["relevance"] is None
    assert row["context_precision"] is None
    assert row["faithfulness_not_applicable"] == 5
    assert row["relevance_not_applicable"] == 5
    assert row["context_precision_not_applicable"] == 5


def test_a_category_that_did_measure_still_renders_every_average() -> None:
    """The absent-average path must not swallow a category that has numbers."""
    (row,) = category_table_records([FACTUAL_SUMMARY])

    assert row["faithfulness"] == 0.97
    assert row["relevance"] == 0.81
    assert row["context_precision"] == 0.75
    assert row["faithfulness_not_applicable"] == 0
    assert row["context_precision_not_applicable"] == 0


def test_an_empty_category_reports_no_pass_rate_rather_than_zero() -> None:
    (row,) = category_table_records([{**FACTUAL_SUMMARY, "total": 0, "passed": 0}])

    assert row["pass_rate"] == NOT_MEASURED_LABEL
    assert row["passed"] == "0 / 0"


@pytest.mark.parametrize("raw", [None, "by_category", b"bytes", 7, {}])
def test_a_summary_without_a_breakdown_renders_nothing(raw: object) -> None:
    assert category_table_records(raw) == ()


def test_a_row_with_no_category_name_is_dropped_rather_than_shown_blank() -> None:
    rows = category_table_records([{**FACTUAL_SUMMARY, "category": ""}, REFUSAL_SUMMARY])

    assert [row["category"] for row in rows] == ["refusal"]


def test_an_unknown_category_still_renders_its_numbers() -> None:
    (row,) = category_table_records([{**FACTUAL_SUMMARY, "category": "invented"}])

    assert row["criteria"] == ""
    assert row["faithfulness"] == 0.97
