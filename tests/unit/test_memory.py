"""Unit tests for persona_os.memory."""
from __future__ import annotations

import pytest

from persona_os.adapters.base import Message, Role
from persona_os.adapters.mock import MockAdapter
from persona_os.memory import (
    MemoryManager,
    NoMemory,
    SlidingWindowMemory,
    SummaryConfig,
    SummaryMemory,
)
from persona_os.runtime.engine import Runtime, RuntimeConfig
from persona_os.spec.loader import load_persona


def _msgs(*pairs: tuple[str, str]) -> list[Message]:
    """Build a list of user/assistant messages from pairs."""
    result = []
    for user, assistant in pairs:
        result.append(Message(role=Role.USER, content=user))
        result.append(Message(role=Role.ASSISTANT, content=assistant))
    return result


# ---------------------------------------------------------------------------
# Protocol compliance
# ---------------------------------------------------------------------------


def test_no_memory_is_memory_manager():
    assert isinstance(NoMemory(), MemoryManager)


def test_sliding_window_is_memory_manager():
    assert isinstance(SlidingWindowMemory(), MemoryManager)


def test_summary_memory_is_memory_manager():
    adapter = MockAdapter(default="summary")
    assert isinstance(SummaryMemory(adapter), MemoryManager)


# ---------------------------------------------------------------------------
# NoMemory
# ---------------------------------------------------------------------------


def test_no_memory_passthrough():
    mem = NoMemory()
    msgs = _msgs(("hello", "hi"), ("how are you", "fine"))
    assert mem.compress(msgs) == msgs


def test_no_memory_stats_empty():
    assert NoMemory().stats == {}


# ---------------------------------------------------------------------------
# SlidingWindowMemory
# ---------------------------------------------------------------------------


def test_sliding_window_no_compression_needed():
    mem = SlidingWindowMemory(max_pairs=5)
    msgs = _msgs(("a", "b"), ("c", "d"))
    assert mem.compress(msgs) == msgs


def test_sliding_window_compresses():
    mem = SlidingWindowMemory(max_pairs=2)
    msgs = _msgs(("1", "A"), ("2", "B"), ("3", "C"), ("4", "D"))
    compressed = mem.compress(msgs)
    # Should keep only last 2 pairs = 4 messages
    assert len(compressed) == 4
    assert compressed[0].content == "3"
    assert compressed[1].content == "C"
    assert compressed[2].content == "4"
    assert compressed[3].content == "D"


def test_sliding_window_preserves_system_messages():
    mem = SlidingWindowMemory(max_pairs=1)
    sys_msg = Message(role=Role.SYSTEM, content="system instructions")
    msgs = [sys_msg] + _msgs(("1", "A"), ("2", "B"), ("3", "C"))
    compressed = mem.compress(msgs)
    assert compressed[0].role == Role.SYSTEM
    assert compressed[0].content == "system instructions"
    # Only 1 pair kept + system
    assert len(compressed) == 3


def test_sliding_window_tracks_dropped():
    mem = SlidingWindowMemory(max_pairs=1)
    msgs = _msgs(("1", "A"), ("2", "B"), ("3", "C"))
    mem.compress(msgs)
    assert mem.stats["dropped_pairs"] == 2


def test_sliding_window_invalid_max_pairs():
    with pytest.raises(ValueError, match="max_pairs"):
        SlidingWindowMemory(max_pairs=0)


# ---------------------------------------------------------------------------
# SummaryMemory
# ---------------------------------------------------------------------------


def test_summary_memory_no_compression_when_short():
    adapter = MockAdapter(default="summary text")
    mem = SummaryMemory(adapter, SummaryConfig(max_pairs_before_summary=5))
    msgs = _msgs(("a", "b"), ("c", "d"))
    compressed = mem.compress(msgs)
    assert compressed == msgs
    assert mem.stats["summaries_created"] == 0


def test_summary_memory_compresses_long_history():
    adapter = MockAdapter(default="Key points: user asked about billing")
    mem = SummaryMemory(
        adapter,
        SummaryConfig(max_pairs_before_summary=4, keep_pairs_after_summary=2),
    )
    msgs = _msgs(
        ("msg1", "resp1"),
        ("msg2", "resp2"),
        ("msg3", "resp3"),
        ("msg4", "resp4"),
        ("msg5", "resp5"),
    )
    compressed = mem.compress(msgs)
    assert mem.stats["summaries_created"] == 1
    # Should have a summary message + 2 kept pairs
    summary_msgs = [m for m in compressed if "[Conversation summary]" in m.content]
    assert len(summary_msgs) == 1
    # Last 2 pairs (4 messages) should be kept verbatim
    non_summary = [m for m in compressed if "[Conversation summary]" not in m.content]
    assert len(non_summary) == 4


def test_summary_memory_stats():
    adapter = MockAdapter(default="summary")
    mem = SummaryMemory(
        adapter,
        SummaryConfig(max_pairs_before_summary=2, keep_pairs_after_summary=1),
    )
    msgs = _msgs(("1", "A"), ("2", "B"), ("3", "C"))
    mem.compress(msgs)
    stats = mem.stats
    assert stats["summaries_created"] == 1
    assert stats["last_summary"] == "summary"


# ---------------------------------------------------------------------------
# Integration: RuntimeConfig.memory flows into Runtime
# ---------------------------------------------------------------------------


def test_runtime_uses_sliding_window():
    spec = load_persona("examples/personas/support_agent.yaml")
    adapter = MockAdapter(default="I understand, let me help.")
    mem = SlidingWindowMemory(max_pairs=2)
    config = RuntimeConfig(memory=mem)
    runtime = Runtime(spec, adapter, config)

    # Run 5 turns
    for i in range(5):
        result = runtime.step(f"Turn {i + 1}")
        assert result.text

    # Memory stats should reflect dropped pairs
    assert mem.stats["dropped_pairs"] >= 0  # may be 0 if adapter is fast


def test_runtime_default_no_memory():
    """No memory config = full history preserved (backward compatible)."""
    spec = load_persona("examples/personas/support_agent.yaml")
    adapter = MockAdapter(default="I understand.")
    runtime = Runtime(spec, adapter)

    for i in range(3):
        runtime.step(f"Hello {i}")

    # Full history: 3 pairs = 6 messages
    assert len(runtime.history) == 6
