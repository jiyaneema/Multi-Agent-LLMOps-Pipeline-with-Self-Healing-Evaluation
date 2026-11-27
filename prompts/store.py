"""Versioned store for the system prompts the healer agent writes.

Self-healing used to be amnesiac: every run started from
``DEFAULT_SYSTEM_PROMPT``, so a rewrite that measurably improved the answers
was thrown away the moment the process exited and the next run paid the healer
to rediscover it. Each healed prompt is therefore written here as one immutable
JSON record carrying the mean score it actually achieved, and a later run can
start from the best of them.

Reuse is **opt-in** and off by default. A prompt file dropped into the store
would otherwise silently change what every subsequent run sends to the model,
which makes the test suite depend on whatever the last run happened to produce
and makes a regression impossible to attribute.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

# Read at call time, never cached, so a ``monkeypatch.setenv`` in a test and an
# operator's mid-deployment change both take effect without a reimport.
ENABLED_VAR: Final = "PROMPT_STORE_ENABLED"
DIRECTORY_VAR: Final = "PROMPT_STORE_DIR"

DEFAULT_DIRECTORY: Final = Path(__file__).parent / "versions"

# Values an operator plausibly types meaning "on". Anything else, the unset
# case included, leaves the store read-only as far as the pipeline is concerned.
_TRUTHY: Final = frozenset({"1", "true", "yes", "on"})

_FILE_PREFIX: Final = "v"
_FILE_SUFFIX: Final = ".json"
_VERSION_DIGITS: Final = 4

# Two runs of a parallel golden-set evaluation can heal at the same instant and
# compute the same next version. Each writer creates its file exclusively and
# recomputes on collision, so the loser takes the next number instead of
# overwriting the winner's record.
_MAX_VERSION_COLLISIONS: Final = 16

_VERSION_KEY: Final = "version"
_PROMPT_KEY: Final = "prompt"
_SCORE_KEY: Final = "mean_score"
_CREATED_KEY: Final = "created_at"


@dataclass(frozen=True, slots=True)
class PromptVersion:
    """One stored prompt and the mean score it achieved."""

    version: int
    prompt: str
    mean_score: float
    created_at: str


class PromptStoreError(RuntimeError):
    """A stored record could not be parsed, or a prompt could not be saved."""


def store_enabled() -> bool:
    """True when runs are allowed to start from a stored prompt."""
    return os.getenv(ENABLED_VAR, "").strip().lower() in _TRUTHY


def store_directory() -> Path:
    """Return the directory holding the version records."""
    configured = os.getenv(DIRECTORY_VAR, "").strip()
    return Path(configured) if configured else DEFAULT_DIRECTORY


def _filename(version: int) -> str:
    """Zero-padded record filename, so a plain name sort is a version sort."""
    return f"{_FILE_PREFIX}{version:0{_VERSION_DIGITS}d}{_FILE_SUFFIX}"


def _version_of(path: Path) -> int | None:
    """Parse the version out of a record filename, or None when it is not one."""
    digits = path.name.removeprefix(_FILE_PREFIX).removesuffix(_FILE_SUFFIX)
    return int(digits) if digits.isdigit() else None


def _numbered_records() -> list[tuple[int, Path]]:
    """Every version record on disk as ``(version, path)``, lowest first."""
    directory = store_directory()
    if not directory.is_dir():
        return []
    found = [
        (version, path)
        for path in directory.glob(f"{_FILE_PREFIX}*{_FILE_SUFFIX}")
        if (version := _version_of(path)) is not None
    ]
    return sorted(found)


def _parse_record(raw: object, source: Path) -> PromptVersion:
    """Parse one JSON record, refusing anything that cannot be ranked.

    A record without a usable score could never win the ``best_version``
    comparison, so accepting it would mean carrying a prompt that can never be
    selected while hiding a corrupted file behind a silent skip.
    """
    if not isinstance(raw, dict):
        raise PromptStoreError(f"{source} does not contain a JSON object")

    version = raw.get(_VERSION_KEY)
    prompt = raw.get(_PROMPT_KEY)
    score = raw.get(_SCORE_KEY)
    created_at = raw.get(_CREATED_KEY)

    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise PromptStoreError(f"{source} has no positive integer {_VERSION_KEY!r}")
    if not isinstance(prompt, str) or not prompt.strip():
        raise PromptStoreError(f"{source} has no non-empty {_PROMPT_KEY!r}")
    if isinstance(score, bool) or not isinstance(score, int | float):
        raise PromptStoreError(f"{source} has no numeric {_SCORE_KEY!r}")
    if not isinstance(created_at, str):
        raise PromptStoreError(f"{source} has no {_CREATED_KEY!r} timestamp")

    return PromptVersion(
        version=version,
        prompt=prompt,
        mean_score=float(score),
        created_at=created_at,
    )


def list_versions() -> list[PromptVersion]:
    """Return every readable stored prompt, lowest version first."""
    versions: list[PromptVersion] = []
    for _, path in _numbered_records():
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise PromptStoreError(f"{path} could not be read: {exc}") from exc
        # A zero-byte record is a version another writer has just claimed and
        # not yet filled, which the parallel runner makes genuinely reachable.
        # Malformed *content*, by contrast, is corruption and must be reported.
        if not text.strip():
            continue
        try:
            raw = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PromptStoreError(f"{path} is not valid JSON: {exc}") from exc
        versions.append(_parse_record(raw, path))
    return versions


def _next_version() -> int:
    """One past the highest version on disk."""
    return max((version for version, _ in _numbered_records()), default=0) + 1


def _payload(record: PromptVersion) -> str:
    """Serialise one record to the JSON text stored on disk."""
    return json.dumps(
        {
            _VERSION_KEY: record.version,
            _PROMPT_KEY: record.prompt,
            _SCORE_KEY: record.mean_score,
            _CREATED_KEY: record.created_at,
        },
        indent=2,
    )


def save_prompt(prompt: str, mean_score: float) -> PromptVersion:
    """Store ``prompt`` as the next version and return the record written."""
    text = prompt.strip()
    if not text:
        raise PromptStoreError("Refusing to store an empty system prompt")

    directory = store_directory()
    directory.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(UTC).isoformat()

    for _ in range(_MAX_VERSION_COLLISIONS):
        record = PromptVersion(
            version=_next_version(),
            prompt=text,
            mean_score=mean_score,
            created_at=created_at,
        )
        # Exclusive create, so a writer that lost the race to this version
        # number fails here instead of overwriting the winner's record.
        try:
            with (directory / _filename(record.version)).open("x", encoding="utf-8") as stream:
                stream.write(_payload(record))
        except FileExistsError:
            continue
        return record

    raise PromptStoreError(
        f"Could not claim a prompt version after {_MAX_VERSION_COLLISIONS} attempts"
    )


def best_version() -> PromptVersion | None:
    """Return the highest-scoring stored prompt, or None when there is none.

    Ties go to the *lowest* version: when two prompts score identically there is
    no evidence the later rewrite helped, and preferring it would let every run
    drift onto the newest prompt for free.
    """
    versions = list_versions()
    if not versions:
        return None
    return min(versions, key=lambda candidate: (-candidate.mean_score, candidate.version))


def starting_prompt(default: str) -> str:
    """Return the prompt a new run should start from.

    ``default`` unless reuse is switched on *and* a stored prompt exists, so the
    pipeline's behaviour is unchanged for anyone who has not opted in.
    """
    if not store_enabled():
        return default
    best = best_version()
    return default if best is None else best.prompt
