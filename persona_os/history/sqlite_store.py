"""SQLite-backed artifact store.

A richer-query option that ships with the Python stdlib (no extra
install needed). Indexed on ``persona_name``, ``persona_hash``, and
``timestamp`` so common filters stay cheap as history grows.

The schema is intentionally narrow: identifying columns are
denormalized for fast filtering, and the full ``StoredRun`` JSON sits
in a payload column for round-trip fidelity.
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from persona_os.history.store import ArtifactStore, RunQuery, StoredRun

_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    persona_name TEXT NOT NULL,
    persona_version TEXT NOT NULL,
    persona_hash TEXT NOT NULL,
    session_id TEXT,
    tags TEXT NOT NULL,
    user_message TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_persona_name ON runs(persona_name);
CREATE INDEX IF NOT EXISTS idx_runs_persona_hash ON runs(persona_hash);
CREATE INDEX IF NOT EXISTS idx_runs_timestamp ON runs(timestamp);
CREATE INDEX IF NOT EXISTS idx_runs_session_id ON runs(session_id);
"""


class SQLiteArtifactStore(ArtifactStore):
    """SQLite-backed run store with native filter pushdown."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    # ------------------------------------------------------------------
    # ArtifactStore contract
    # ------------------------------------------------------------------

    def save(self, run: StoredRun) -> StoredRun:
        payload = json.dumps(run.model_dump(mode="json"), separators=(",", ":"))
        self._conn.execute(
            """
            INSERT OR REPLACE INTO runs
            (id, timestamp, persona_name, persona_version, persona_hash,
             session_id, tags, user_message, payload)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run.id,
                run.timestamp.isoformat(),
                run.persona_name,
                run.persona_version,
                run.persona_hash,
                run.session_id,
                json.dumps(run.tags),
                run.user_message,
                payload,
            ),
        )
        self._conn.commit()
        return run

    def get(self, run_id: str) -> StoredRun | None:
        row = self._conn.execute(
            "SELECT payload FROM runs WHERE id = ?", (run_id,)
        ).fetchone()
        if row is None:
            return None
        return StoredRun.model_validate_json(row["payload"])

    def list(self, limit: int | None = None) -> list[StoredRun]:
        sql = "SELECT payload FROM runs ORDER BY timestamp DESC"
        params: tuple = ()
        if limit is not None:
            sql += " LIMIT ?"
            params = (limit,)
        return [
            StoredRun.model_validate_json(r["payload"])
            for r in self._conn.execute(sql, params).fetchall()
        ]

    def query(self, query: RunQuery) -> list[StoredRun]:
        clauses: list[str] = []
        params: list = []
        if query.persona_name:
            clauses.append("persona_name = ?")
            params.append(query.persona_name)
        if query.persona_version:
            clauses.append("persona_version = ?")
            params.append(query.persona_version)
        if query.persona_hash:
            clauses.append("persona_hash = ?")
            params.append(query.persona_hash)
        if query.session_id:
            clauses.append("session_id = ?")
            params.append(query.session_id)
        if query.after:
            clauses.append("timestamp >= ?")
            params.append(query.after.isoformat())
        if query.before:
            clauses.append("timestamp <= ?")
            params.append(query.before.isoformat())
        sql = "SELECT payload FROM runs"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY timestamp DESC"
        if query.limit is not None:
            sql += " LIMIT ?"
            params.append(query.limit)
        rows = self._conn.execute(sql, tuple(params)).fetchall()
        runs = [StoredRun.model_validate_json(r["payload"]) for r in rows]
        # Tag filter is post-filtered because tags are stored as JSON.
        if query.tag:
            runs = [r for r in runs if query.tag in r.tags]
        return runs

    def delete(self, run_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SQLiteArtifactStore:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @staticmethod
    def _parse_dt(value: str) -> datetime:
        return datetime.fromisoformat(value)
