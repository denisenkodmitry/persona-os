"""Tests for PersistentSummaryMemory."""
from __future__ import annotations

import json

import pytest

from persona_os.adapters.mock import MockAdapter
from persona_os.adapters.base import Message, Role
from persona_os.memory import PersistentSummaryMemory, SummaryConfig


def _msgs(pairs: int) -> list[Message]:
    out: list[Message] = []
    for i in range(pairs):
        out.append(Message(role=Role.USER, content=f"user turn {i}"))
        out.append(Message(role=Role.ASSISTANT, content=f"assistant turn {i}"))
    return out


@pytest.fixture
def cache_file(tmp_path):
    return tmp_path / "memory_cache.json"


@pytest.fixture
def adapter():
    return MockAdapter(default="• Summary bullet\n• Another point")


# ---- basic cache round-trip -----------------------------------------------

def test_cache_file_created_after_summary(cache_file, adapter):
    mem = PersistentSummaryMemory(
        adapter,
        cache_path=cache_file,
        config=SummaryConfig(max_pairs_before_summary=4, keep_pairs_after_summary=1),
    )
    assert not cache_file.exists()

    # Feed enough messages to trigger summary
    mem.compress(_msgs(5))

    assert cache_file.exists()
    data = json.loads(cache_file.read_text())
    assert "sessions" in data
    assert "default" in data["sessions"]
    assert data["sessions"]["default"]["summary"] is not None


def test_cache_persists_across_instances(cache_file, adapter):
    cfg = SummaryConfig(max_pairs_before_summary=4, keep_pairs_after_summary=1)

    # First instance triggers summary
    mem1 = PersistentSummaryMemory(adapter, cache_path=cache_file, config=cfg)
    mem1.compress(_msgs(5))
    saved_summary = mem1._summary_text
    assert saved_summary is not None

    # Second instance should load the persisted summary
    mem2 = PersistentSummaryMemory(adapter, cache_path=cache_file, config=cfg)
    assert mem2._summary_text == saved_summary
    assert mem2.stats["cache_loads"] == 1


def test_multiple_sessions_in_same_file(cache_file, adapter):
    cfg = SummaryConfig(max_pairs_before_summary=4, keep_pairs_after_summary=1)

    mem_a = PersistentSummaryMemory(adapter, cache_path=cache_file, config=cfg, session_id="sess-a")
    mem_b = PersistentSummaryMemory(adapter, cache_path=cache_file, config=cfg, session_id="sess-b")

    mem_a.compress(_msgs(5))
    mem_b.compress(_msgs(5))

    data = json.loads(cache_file.read_text())
    assert "sess-a" in data["sessions"]
    assert "sess-b" in data["sessions"]


def test_clear_cache(cache_file, adapter):
    cfg = SummaryConfig(max_pairs_before_summary=4, keep_pairs_after_summary=1)
    mem = PersistentSummaryMemory(adapter, cache_path=cache_file, config=cfg)
    mem.compress(_msgs(5))
    assert mem._summary_text is not None

    mem.clear_cache()
    assert mem._summary_text is None

    # Cache file should reflect the cleared state
    data = json.loads(cache_file.read_text())
    assert data["sessions"]["default"]["summary"] is None


# ---- summary injection on restart ----------------------------------------

def test_previous_summary_injected_into_short_session(cache_file, adapter):
    """After restart, the persisted summary is injected as a system message."""
    cfg = SummaryConfig(max_pairs_before_summary=4, keep_pairs_after_summary=1)

    # Session 1: generate summary
    mem1 = PersistentSummaryMemory(adapter, cache_path=cache_file, config=cfg)
    mem1.compress(_msgs(5))
    summary_text = mem1._summary_text

    # Session 2 (restart): only 2 pairs, below threshold
    mem2 = PersistentSummaryMemory(adapter, cache_path=cache_file, config=cfg)
    result = mem2.compress(_msgs(2))

    system_contents = [m.content for m in result if m.role == Role.SYSTEM]
    assert any("Previous session summary" in c for c in system_contents)
    assert any(summary_text in c for c in system_contents)


def test_no_double_injection(cache_file, adapter):
    """Summary is not injected twice if already present."""
    cfg = SummaryConfig(max_pairs_before_summary=4, keep_pairs_after_summary=1)
    mem = PersistentSummaryMemory(adapter, cache_path=cache_file, config=cfg)
    mem.compress(_msgs(5))

    # Call compress again — should not add duplicate summary messages
    result = mem.compress(_msgs(2))
    summary_msgs = [m for m in result if "summary" in m.content.lower()]
    assert len(summary_msgs) <= 1


# ---- stats ---------------------------------------------------------------

def test_stats_keys(cache_file, adapter):
    mem = PersistentSummaryMemory(adapter, cache_path=cache_file)
    s = mem.stats
    assert "cache_path" in s
    assert "session_id" in s
    assert "cache_loads" in s
    assert "cache_saves" in s
    assert "summaries_created" in s


# ---- corrupt cache file --------------------------------------------------

def test_corrupt_cache_starts_fresh(cache_file, adapter):
    cache_file.write_text("not valid json {{{{")
    mem = PersistentSummaryMemory(adapter, cache_path=cache_file)
    assert mem._summary_text is None   # corrupt cache ignored, no crash
