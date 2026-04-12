"""JSONL-backed artifact store.

The default, zero-dependency persistence layer. One JSON object per
line in append-only mode. Reads are O(file size); for richer queries,
use ``SQLiteArtifactStore``.

The file is created on first ``save()`` if it does not exist. Concurrent
writers from a single process are safe; cross-process safety relies on
``os.O_APPEND`` semantics on POSIX and is best-effort elsewhere.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from persona_os.history.store import ArtifactStore, StoredRun


class JSONLArtifactStore(ArtifactStore):
    """One JSONL file holding all runs.

    Each line is a single ``StoredRun`` serialized via Pydantic's
    JSON mode (so datetimes round-trip as ISO 8601).
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # ArtifactStore contract
    # ------------------------------------------------------------------

    def save(self, run: StoredRun) -> StoredRun:
        line = json.dumps(run.model_dump(mode="json"), separators=(",", ":"))
        # O_APPEND for atomic per-write append on POSIX.
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        fd = os.open(str(self.path), flags, 0o644)
        try:
            os.write(fd, (line + "\n").encode("utf-8"))
        finally:
            os.close(fd)
        return run

    def get(self, run_id: str) -> StoredRun | None:
        for run in self._iter():
            if run.id == run_id:
                return run
        return None

    def list(self, limit: int | None = None) -> list[StoredRun]:
        runs = list(self._iter())
        runs.sort(key=lambda r: r.timestamp, reverse=True)
        if limit is not None:
            runs = runs[:limit]
        return runs

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _iter(self):
        if not self.path.exists():
            return
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    # Skip corrupt lines rather than aborting the load.
                    continue
                try:
                    yield StoredRun.model_validate(data)
                except Exception:
                    continue
