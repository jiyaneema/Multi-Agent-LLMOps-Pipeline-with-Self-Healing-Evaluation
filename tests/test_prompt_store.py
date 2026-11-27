"""Stored prompts must be opt-in, versioned, and ranked by evidence.

The default-off switch is the load-bearing one: with reuse on by default, a
prompt left in the store by someone else's run would silently change what every
later run sends to the model, and no test in this suite could be trusted to be
measuring the code rather than yesterday's rewrite.
"""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from prompts.store import (
    DIRECTORY_VAR,
    ENABLED_VAR,
    PromptStoreError,
    best_version,
    list_versions,
    save_prompt,
    starting_prompt,
    store_directory,
    store_enabled,
)

DEFAULT = "DEFAULT-PROMPT-SENTINEL: answer from the context only."
HEALED = "HEALED-PROMPT-SENTINEL: quote the context verbatim."
BETTER = "BETTER-PROMPT-SENTINEL: cite the passage you used."


@pytest.fixture(autouse=True)
def isolated_store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point every test at its own directory, leaving reuse switched off."""
    directory = tmp_path / "versions"
    monkeypatch.setenv(DIRECTORY_VAR, str(directory))
    monkeypatch.delenv(ENABLED_VAR, raising=False)
    return directory


def _enable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ENABLED_VAR, "true")


def test_reuse_is_off_until_it_is_switched_on(monkeypatch: pytest.MonkeyPatch) -> None:
    save_prompt(HEALED, 0.95)

    assert store_enabled() is False
    assert starting_prompt(DEFAULT) == DEFAULT

    _enable(monkeypatch)

    assert starting_prompt(DEFAULT) == HEALED


@pytest.mark.parametrize("value", ["1", "true", "TRUE", " yes ", "on"])
def test_every_plausible_spelling_of_on_switches_reuse_on(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(ENABLED_VAR, value)

    assert store_enabled() is True


@pytest.mark.parametrize("value", ["", "0", "false", "no", "off", "maybe"])
def test_anything_else_leaves_reuse_off(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    monkeypatch.setenv(ENABLED_VAR, value)

    assert store_enabled() is False


def test_an_enabled_but_empty_store_still_starts_from_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _enable(monkeypatch)

    assert starting_prompt(DEFAULT) == DEFAULT
    assert best_version() is None


def test_each_save_takes_the_next_version(isolated_store: Path) -> None:
    first = save_prompt(HEALED, 0.80)
    second = save_prompt(BETTER, 0.90)

    assert (first.version, second.version) == (1, 2)
    assert sorted(path.name for path in isolated_store.iterdir()) == ["v0001.json", "v0002.json"]


def test_a_record_carries_the_prompt_its_score_and_a_timestamp(
    isolated_store: Path,
) -> None:
    record = save_prompt(HEALED, 0.83)

    stored = json.loads((isolated_store / "v0001.json").read_text(encoding="utf-8"))

    assert stored == {
        "version": 1,
        "prompt": HEALED,
        "mean_score": pytest.approx(0.83),
        "created_at": record.created_at,
    }
    assert record.created_at.endswith("+00:00")


def test_the_best_prompt_is_the_highest_scoring_one_not_the_newest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    save_prompt(BETTER, 0.95)
    save_prompt(HEALED, 0.60)
    _enable(monkeypatch)

    best = best_version()

    assert best is not None
    assert best.version == 1
    assert starting_prompt(DEFAULT) == BETTER


def test_a_tie_keeps_the_earlier_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    save_prompt(HEALED, 0.90)
    save_prompt(BETTER, 0.90)
    _enable(monkeypatch)

    assert starting_prompt(DEFAULT) == HEALED


def test_versions_are_listed_lowest_first() -> None:
    for index in range(3):
        save_prompt(f"{HEALED} {index}", 0.5 + index / 10)

    assert [record.version for record in list_versions()] == [1, 2, 3]


def test_an_empty_prompt_is_refused() -> None:
    with pytest.raises(PromptStoreError, match="empty system prompt"):
        save_prompt("   \n\t ", 0.9)


def test_a_corrupted_record_is_reported_rather_than_skipped(
    isolated_store: Path,
) -> None:
    save_prompt(HEALED, 0.9)
    (isolated_store / "v0002.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(PromptStoreError, match="not valid JSON"):
        list_versions()


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        ({"prompt": HEALED, "mean_score": 0.9, "created_at": "now"}, "positive integer"),
        ({"version": 2, "mean_score": 0.9, "created_at": "now"}, "non-empty"),
        ({"version": 2, "prompt": HEALED, "created_at": "now"}, "numeric"),
        ({"version": 2, "prompt": HEALED, "mean_score": 0.9}, "timestamp"),
        ({"version": 2, "prompt": HEALED, "mean_score": "high", "created_at": "now"}, "numeric"),
        ({"version": 0, "prompt": HEALED, "mean_score": 0.9, "created_at": "now"}, "positive"),
    ],
)
def test_a_record_missing_a_rankable_field_is_refused(
    isolated_store: Path, payload: dict[str, object], expected: str
) -> None:
    isolated_store.mkdir(parents=True, exist_ok=True)
    (isolated_store / "v0002.json").write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(PromptStoreError, match=expected):
        list_versions()


def test_a_half_written_record_is_waited_out_not_reported(isolated_store: Path) -> None:
    save_prompt(HEALED, 0.9)
    # A zero-byte file is a version another writer has claimed and not yet
    # filled, which the parallel golden-set runner makes genuinely reachable.
    (isolated_store / "v0002.json").write_text("", encoding="utf-8")

    assert [record.version for record in list_versions()] == [1]


def test_a_file_that_is_not_a_version_record_is_ignored(isolated_store: Path) -> None:
    save_prompt(HEALED, 0.9)
    (isolated_store / "notes.json").write_text("{}", encoding="utf-8")
    (isolated_store / "vlatest.json").write_text("{}", encoding="utf-8")

    assert [record.version for record in list_versions()] == [1]


def test_concurrent_writers_each_claim_a_distinct_version() -> None:
    writers = 16

    with ThreadPoolExecutor(max_workers=8) as pool:
        records = list(
            pool.map(lambda index: save_prompt(f"{HEALED} {index}", 0.5), range(writers))
        )

    versions = [record.version for record in records]

    assert sorted(versions) == list(range(1, writers + 1))
    assert len(list_versions()) == writers


def test_the_default_directory_lives_beside_the_store_module(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(DIRECTORY_VAR, raising=False)

    assert store_directory().name == "versions"
    assert store_directory().parent.name == "prompts"
