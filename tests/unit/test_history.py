"""Unit tests for the history module: stores, queries, and runtime hooks."""
from __future__ import annotations

from pathlib import Path

from persona_os.adapters.mock import MockAdapter
from persona_os.history.jsonl_store import JSONLArtifactStore
from persona_os.history.sqlite_store import SQLiteArtifactStore
from persona_os.history.store import RunQuery, StoredRun, persona_hash
from persona_os.runtime.async_engine import AsyncRuntime
from persona_os.runtime.engine import Runtime


# ---------------------------------------------------------------------------
# persona_hash
# ---------------------------------------------------------------------------


def test_persona_hash_is_stable_for_same_content(support_persona) -> None:
    h1 = persona_hash(support_persona)
    h2 = persona_hash(support_persona)
    assert h1 == h2
    assert len(h1) == 16


def test_persona_hash_changes_with_content(support_persona) -> None:
    h1 = persona_hash(support_persona)
    modified = support_persona.model_copy(deep=True)
    modified.metadata.description = "totally different now"
    h2 = persona_hash(modified)
    assert h1 != h2


# ---------------------------------------------------------------------------
# JSONL store
# ---------------------------------------------------------------------------


def _make_run(spec, message: str = "hi", session: str | None = None, tag: str | None = None):
    adapter = MockAdapter(default="ok")
    runtime = Runtime(spec, adapter)
    result = runtime.step(message)
    return StoredRun.from_result(
        spec=spec,
        user_message=message,
        result=result,
        session_id=session,
        tags=[tag] if tag else [],
    )


def test_jsonl_store_save_and_get(tmp_path: Path, support_persona) -> None:
    store = JSONLArtifactStore(tmp_path / "runs.jsonl")
    run = _make_run(support_persona)
    store.save(run)
    fetched = store.get(run.id)
    assert fetched is not None
    assert fetched.id == run.id
    assert fetched.persona_name == support_persona.metadata.name
    assert fetched.user_message == "hi"


def test_jsonl_store_list_newest_first(tmp_path: Path, support_persona) -> None:
    store = JSONLArtifactStore(tmp_path / "runs.jsonl")
    r1 = _make_run(support_persona, "first")
    r2 = _make_run(support_persona, "second")
    store.save(r1)
    store.save(r2)
    runs = store.list()
    assert len(runs) == 2
    assert runs[0].timestamp >= runs[1].timestamp


def test_jsonl_store_query_by_session(tmp_path: Path, support_persona) -> None:
    store = JSONLArtifactStore(tmp_path / "runs.jsonl")
    store.save(_make_run(support_persona, "a", session="alpha"))
    store.save(_make_run(support_persona, "b", session="beta"))
    store.save(_make_run(support_persona, "c", session="alpha"))
    alpha = store.query(RunQuery(session_id="alpha"))
    assert {r.user_message for r in alpha} == {"a", "c"}


def test_jsonl_store_skips_corrupt_lines(tmp_path: Path, support_persona) -> None:
    path = tmp_path / "runs.jsonl"
    store = JSONLArtifactStore(path)
    store.save(_make_run(support_persona, "good"))
    # Append corruption
    with path.open("a", encoding="utf-8") as f:
        f.write("not json\n")
        f.write("{ also broken \n")
    runs = store.list()
    assert len(runs) == 1
    assert runs[0].user_message == "good"


# ---------------------------------------------------------------------------
# SQLite store
# ---------------------------------------------------------------------------


def test_sqlite_store_roundtrip(tmp_path: Path, support_persona) -> None:
    store = SQLiteArtifactStore(tmp_path / "runs.db")
    run = _make_run(support_persona, "hello")
    store.save(run)
    fetched = store.get(run.id)
    assert fetched is not None
    assert fetched.user_message == "hello"
    store.close()


def test_sqlite_store_native_query_filters(tmp_path: Path, support_persona) -> None:
    store = SQLiteArtifactStore(":memory:")
    store.save(_make_run(support_persona, "a", session="alpha"))
    store.save(_make_run(support_persona, "b", session="beta"))
    alpha = store.query(RunQuery(session_id="alpha"))
    assert len(alpha) == 1
    assert alpha[0].user_message == "a"
    store.close()


def test_sqlite_store_delete(tmp_path: Path, support_persona) -> None:
    store = SQLiteArtifactStore(":memory:")
    run = _make_run(support_persona)
    store.save(run)
    assert store.delete(run.id) is True
    assert store.get(run.id) is None
    assert store.delete("nonexistent") is False
    store.close()


def test_sqlite_store_tag_filter(tmp_path: Path, support_persona) -> None:
    store = SQLiteArtifactStore(":memory:")
    store.save(_make_run(support_persona, "x", tag="canary"))
    store.save(_make_run(support_persona, "y"))
    matched = store.query(RunQuery(tag="canary"))
    assert len(matched) == 1
    assert matched[0].user_message == "x"
    store.close()


# ---------------------------------------------------------------------------
# Runtime auto-persistence
# ---------------------------------------------------------------------------


def test_runtime_auto_persists_when_store_attached(tmp_path: Path, support_persona) -> None:
    store = JSONLArtifactStore(tmp_path / "runs.jsonl")
    adapter = MockAdapter(default="ok")
    runtime = Runtime(
        support_persona,
        adapter,
        store=store,
        session_id="session-1",
        tags=["smoke"],
    )
    runtime.step("hello")
    runtime.step("again")
    runs = store.list()
    assert len(runs) == 2
    assert all(r.session_id == "session-1" for r in runs)
    assert all("smoke" in r.tags for r in runs)


def test_runtime_without_store_does_not_persist(tmp_path: Path, support_persona) -> None:
    store = JSONLArtifactStore(tmp_path / "runs.jsonl")
    runtime = Runtime(support_persona, MockAdapter(default="ok"))
    runtime.step("nothing should be saved here")
    assert store.list() == []


async def test_async_runtime_persists_step(tmp_path: Path, support_persona) -> None:
    store = JSONLArtifactStore(tmp_path / "runs.jsonl")
    runtime = AsyncRuntime(
        support_persona,
        MockAdapter(default="ok"),
        store=store,
        session_id="async",
    )
    await runtime.step("hello")
    runs = store.list()
    assert len(runs) == 1
    assert runs[0].session_id == "async"


async def test_async_runtime_persists_stream(tmp_path: Path, support_persona) -> None:
    store = JSONLArtifactStore(tmp_path / "runs.jsonl")
    runtime = AsyncRuntime(
        support_persona,
        MockAdapter(default="one two three"),
        store=store,
    )
    chunks = []
    async for c in runtime.stream("question"):
        chunks.append(c)
    runs = store.list()
    assert len(runs) == 1
    assert runs[0].result.text == "one two three"


# ---------------------------------------------------------------------------
# RunQuery filter unit
# ---------------------------------------------------------------------------


def test_run_query_matches_by_window(support_persona) -> None:
    run = _make_run(support_persona)
    earlier = run.timestamp.replace(year=run.timestamp.year - 1)
    later = run.timestamp.replace(year=run.timestamp.year + 1)
    assert RunQuery(after=earlier, before=later).matches(run) is True
    assert RunQuery(after=later).matches(run) is False
    assert RunQuery(before=earlier).matches(run) is False
