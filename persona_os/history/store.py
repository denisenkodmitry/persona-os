"""Storage contract for persistent run history.

Design notes:
  * ``StoredRun`` wraps the full ``RuntimeResult`` plus identifying
    metadata (persona, hash, session, timestamp, tags). Wrapping rather
    than monkey-patching keeps ``RuntimeResult`` provider-neutral and
    free of storage concerns.
  * ``ArtifactStore`` is intentionally narrow: ``save``, ``get``,
    ``list``, ``query``, ``delete``. Backends with richer features can
    add methods, but every backend must implement at least these.
  * ``persona_hash`` produces a deterministic hash of a persona's
    semantic content (sorted JSON dump), so two specs with identical
    content but different file order get the same hash.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from abc import ABC, abstractmethod
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from persona_os.runtime.engine import RuntimeResult
from persona_os.spec.models import PersonaSpec

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utcnow() -> datetime:
    return datetime.now(UTC)


def persona_hash(spec: PersonaSpec) -> str:
    """Stable semantic hash of a persona spec.

    Two specs with identical content but different file ordering or
    formatting must produce the same hash. We dump the model as JSON
    with sorted keys and hash the bytes.
    """
    payload = json.dumps(spec.model_dump(mode="json"), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


# ---------------------------------------------------------------------------
# StoredRun
# ---------------------------------------------------------------------------


class StoredRun(BaseModel):
    """A persisted runtime result with identifying metadata."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    timestamp: datetime = Field(default_factory=_utcnow)
    persona_name: str
    persona_version: str
    persona_hash: str
    session_id: str | None = None
    tags: list[str] = Field(default_factory=list)
    user_message: str
    result: RuntimeResult

    @classmethod
    def from_result(
        cls,
        spec: PersonaSpec,
        user_message: str,
        result: RuntimeResult,
        session_id: str | None = None,
        tags: list[str] | None = None,
    ) -> StoredRun:
        return cls(
            persona_name=spec.metadata.name,
            persona_version=spec.metadata.version,
            persona_hash=persona_hash(spec),
            session_id=session_id,
            tags=tags or [],
            user_message=user_message,
            result=result,
        )

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------


class RunQuery(BaseModel):
    """Filter spec for ``ArtifactStore.query``.

    All filters are optional and combined with AND. Stores should
    interpret unknown fields as no-op rather than raising — the query
    surface is meant to be additive.
    """

    model_config = ConfigDict(extra="forbid")

    persona_name: str | None = None
    persona_version: str | None = None
    persona_hash: str | None = None
    session_id: str | None = None
    tag: str | None = None
    after: datetime | None = None
    before: datetime | None = None
    limit: int | None = None

    def matches(self, run: StoredRun) -> bool:
        if self.persona_name and run.persona_name != self.persona_name:
            return False
        if self.persona_version and run.persona_version != self.persona_version:
            return False
        if self.persona_hash and run.persona_hash != self.persona_hash:
            return False
        if self.session_id and run.session_id != self.session_id:
            return False
        if self.tag and self.tag not in run.tags:
            return False
        if self.after and run.timestamp < self.after:
            return False
        if self.before and run.timestamp > self.before:
            return False
        return True


# ---------------------------------------------------------------------------
# ArtifactStore ABC
# ---------------------------------------------------------------------------


class ArtifactStore(ABC):
    """Pluggable storage for ``StoredRun`` records.

    Implementations must provide append-style ``save``, point lookup
    ``get``, full enumeration ``list``, and filtered ``query``. They
    should not raise on duplicate ids — overwriting is acceptable.
    """

    @abstractmethod
    def save(self, run: StoredRun) -> StoredRun:
        """Persist a run. Returns the stored record (possibly enriched)."""

    @abstractmethod
    def get(self, run_id: str) -> StoredRun | None:
        """Look up a single run by id."""

    @abstractmethod
    def list(self, limit: int | None = None) -> list[StoredRun]:
        """Return all runs, newest first, optionally truncated."""

    def query(self, query: RunQuery) -> list[StoredRun]:
        """Default: filter ``list()`` in memory.

        Backends with native indexes (SQLite, etc.) should override
        this for efficiency.
        """
        out: list[StoredRun] = []
        for run in self.list():
            if query.matches(run):
                out.append(run)
                if query.limit is not None and len(out) >= query.limit:
                    break
        return out

    def delete(self, run_id: str) -> bool:
        """Optional. Default raises so callers know it's unsupported."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support delete()"
        )

    def __len__(self) -> int:
        return len(self.list())
