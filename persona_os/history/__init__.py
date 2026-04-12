"""Persistent run history.

The history module records every ``RuntimeResult`` so that:

  * runs can be audited after the fact
  * historical user messages can be replayed against new persona versions
  * downstream tooling (simulator, A/B, benchmark) has a stable corpus

Storage is pluggable. ``ArtifactStore`` is the ABC; ``JSONLArtifactStore``
is the zero-dependency default; ``SQLiteArtifactStore`` is included as
a richer-query option that ships with Python.
"""
from persona_os.history.jsonl_store import JSONLArtifactStore
from persona_os.history.sqlite_store import SQLiteArtifactStore
from persona_os.history.store import (
    ArtifactStore,
    RunQuery,
    StoredRun,
    persona_hash,
)

__all__ = [
    "ArtifactStore",
    "JSONLArtifactStore",
    "RunQuery",
    "SQLiteArtifactStore",
    "StoredRun",
    "persona_hash",
]
