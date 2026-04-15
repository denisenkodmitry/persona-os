"""Conversation memory management for long-running sessions.

The core problem: as a session grows, the full message history is sent to the
model on every turn. At 20+ turns this wastes tokens, slows responses, and
causes the model to start ignoring the system prompt.

This module provides a ``MemoryManager`` Protocol and three built-in
implementations:

- ``NoMemory``          — default, no-op (current behaviour)
- ``SlidingWindowMemory`` — keeps the last N message pairs
- ``SummaryMemory``     — compresses old turns into a single summary message
                          using the model adapter (requires an adapter reference)

All implementations take ``list[Message]`` → ``list[Message]``, so they slot
transparently into ``Runtime`` without changing any downstream code.

Usage::

    from persona_os.memory import SlidingWindowMemory
    from persona_os import Runtime, RuntimeConfig

    runtime = Runtime(
        spec, adapter,
        RuntimeConfig(memory=SlidingWindowMemory(max_pairs=10))
    )
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict

from persona_os.adapters.base import Message, Role

if TYPE_CHECKING:
    from persona_os.adapters.base import ModelAdapter


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class MemoryManager(Protocol):
    """Reduce a conversation history to fit within context limits.

    Called by ``Runtime`` before each adapter call. The implementation
    may drop, summarise, or otherwise compress old messages.
    The first system message (if any) must always be preserved.
    """

    def compress(self, messages: list[Message]) -> list[Message]:
        """Return a (possibly shorter) list of messages."""
        ...

    @property
    def stats(self) -> dict[str, Any]:
        """Return compression statistics (dropped_pairs, summaries_created, etc)."""
        ...


# ---------------------------------------------------------------------------
# No-op (default)
# ---------------------------------------------------------------------------


class NoMemory:
    """Pass-through — no compression. This is the default behaviour."""

    def compress(self, messages: list[Message]) -> list[Message]:
        return messages

    @property
    def stats(self) -> dict[str, Any]:
        return {}


# ---------------------------------------------------------------------------
# Sliding window
# ---------------------------------------------------------------------------


class SlidingWindowMemory:
    """Keep only the most recent ``max_pairs`` user/assistant message pairs.

    Older pairs are dropped. The context window stays bounded regardless of
    session length.

    Args:
        max_pairs: Maximum number of user+assistant pairs to retain.
                   Default is 10 (20 messages).
    """

    def __init__(self, max_pairs: int = 10) -> None:
        if max_pairs < 1:
            raise ValueError("max_pairs must be >= 1")
        self._max_pairs = max_pairs
        self._dropped_pairs = 0

    def compress(self, messages: list[Message]) -> list[Message]:
        # Keep system messages at the start untouched
        system_msgs = [m for m in messages if m.role == Role.SYSTEM]
        convo_msgs = [m for m in messages if m.role != Role.SYSTEM]

        # Count pairs (user + assistant = 1 pair; trailing user without
        # assistant counts as 1 pair too)
        if len(convo_msgs) <= self._max_pairs * 2:
            return messages

        keep_count = self._max_pairs * 2
        dropped_count = len(convo_msgs) - keep_count
        self._dropped_pairs += dropped_count // 2
        return system_msgs + convo_msgs[-keep_count:]

    @property
    def stats(self) -> dict[str, Any]:
        return {"dropped_pairs": self._dropped_pairs, "max_pairs": self._max_pairs}


# ---------------------------------------------------------------------------
# Summary memory
# ---------------------------------------------------------------------------


class SummaryConfig(BaseModel):
    """Configuration for SummaryMemory."""

    model_config = ConfigDict(extra="forbid")

    max_pairs_before_summary: int = 8
    """Number of pairs to accumulate before compressing into a summary."""

    keep_pairs_after_summary: int = 3
    """How many recent pairs to keep verbatim after compression."""

    summary_prompt: str = (
        "Summarise the following conversation in 3-5 bullet points, "
        "preserving the key facts and any unresolved issues. "
        "Be concise. Do not add commentary."
    )


class SummaryMemory:
    """Periodically compress old turns into a summary message.

    When the conversation exceeds ``max_pairs_before_summary`` pairs, the
    oldest ``max_pairs_before_summary - keep_pairs_after_summary`` pairs are
    replaced with a single summary message produced by the adapter.

    This keeps the context window small while preserving semantic continuity.

    Args:
        adapter: The model adapter used to generate summaries.
        config:  Tuning knobs (thresholds, prompt).
    """

    def __init__(
        self,
        adapter: ModelAdapter,
        config: SummaryConfig | None = None,
    ) -> None:
        self._adapter = adapter
        self._cfg = config or SummaryConfig()
        self._summaries_created = 0
        self._summary_text: str | None = None

    def compress(self, messages: list[Message]) -> list[Message]:
        system_msgs = [m for m in messages if m.role == Role.SYSTEM]
        convo_msgs = [m for m in messages if m.role != Role.SYSTEM]

        # Count full pairs (user+assistant)
        pair_count = sum(
            1 for i in range(0, len(convo_msgs) - 1, 2)
            if convo_msgs[i].role == Role.USER and convo_msgs[i + 1].role == Role.ASSISTANT
        )

        if pair_count <= self._cfg.max_pairs_before_summary:
            return messages

        # How many pairs to summarise
        pairs_to_summarise = pair_count - self._cfg.keep_pairs_after_summary
        msgs_to_summarise = convo_msgs[: pairs_to_summarise * 2]
        msgs_to_keep = convo_msgs[pairs_to_summarise * 2 :]

        summary = self._summarise(msgs_to_summarise)
        self._summaries_created += 1
        self._summary_text = summary

        summary_msg = Message(
            role=Role.SYSTEM,
            content=f"[Conversation summary]\n{summary}",
        )
        return system_msgs + [summary_msg] + msgs_to_keep

    def _summarise(self, messages: list[Message]) -> str:
        """Call the adapter to produce a summary of the given messages."""
        from persona_os.adapters.base import AdapterRequest

        transcript_lines = []
        for m in messages:
            prefix = "User" if m.role == Role.USER else "Assistant"
            transcript_lines.append(f"{prefix}: {m.content}")
        transcript = "\n".join(transcript_lines)

        request = AdapterRequest(
            system=self._cfg.summary_prompt,
            messages=[Message(role=Role.USER, content=transcript)],
        )
        try:
            response = self._adapter.generate(request)
            return response.text.strip()
        except Exception:
            # Fallback: concatenate user messages as bullet points
            user_msgs = [m.content for m in messages if m.role == Role.USER]
            return "\n".join(f"• {t[:120]}" for t in user_msgs[-5:])

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "summaries_created": self._summaries_created,
            "last_summary": self._summary_text,
            "max_pairs_before_summary": self._cfg.max_pairs_before_summary,
        }


# ---------------------------------------------------------------------------
# Persistent summary memory
# ---------------------------------------------------------------------------


class PersistentSummaryMemory(SummaryMemory):
    """SummaryMemory that caches the summary to a JSON file.

    On startup the previous summary is loaded from the cache file so
    context is preserved across process restarts. Useful for long-running
    CLI chat sessions where the user restarts the process but wants to
    keep context continuity.

    Args:
        adapter:    Model adapter for generating summaries.
        cache_path: Path to a JSON file. Created automatically.
        config:     Tuning knobs passed to SummaryMemory.
        session_id: Optional session key within the cache file.
                    Allows multiple sessions to share one cache file.

    Example::

        from persona_os.memory import PersistentSummaryMemory
        from persona_os.runtime.engine import RuntimeConfig

        memory = PersistentSummaryMemory(adapter, cache_path=".persona_cache/session1.json")
        rt = Runtime(spec, adapter, RuntimeConfig(memory=memory))
    """

    def __init__(
        self,
        adapter: ModelAdapter,
        cache_path: str | Path,
        config: SummaryConfig | None = None,
        session_id: str = "default",
    ) -> None:
        super().__init__(adapter, config)
        self._cache_path = Path(cache_path)
        self._session_id = session_id
        self._cache_loads = 0
        self._cache_saves = 0
        # Load any existing summary from disk
        self._load_cache()

    # ------------------------------------------------------------------
    # cache I/O
    # ------------------------------------------------------------------

    def _load_cache(self) -> None:
        if not self._cache_path.exists():
            return
        try:
            data = json.loads(self._cache_path.read_text(encoding="utf-8"))
            session = data.get("sessions", {}).get(self._session_id, {})
            cached_summary = session.get("summary")
            if cached_summary:
                self._summary_text = cached_summary
                self._cache_loads += 1
        except (json.JSONDecodeError, OSError):
            pass  # corrupt or missing cache — start fresh

    def _save_cache(self) -> None:
        try:
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            # Read existing cache to preserve other sessions
            existing: dict[str, Any] = {}
            if self._cache_path.exists():
                try:
                    existing = json.loads(self._cache_path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    pass
            sessions = existing.setdefault("sessions", {})
            sessions[self._session_id] = {
                "summary": self._summary_text,
                "summaries_created": self._summaries_created,
            }
            self._cache_path.write_text(
                json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            self._cache_saves += 1
        except OSError:
            pass  # disk write failure — non-fatal

    # ------------------------------------------------------------------
    # override compress to persist after each summary
    # ------------------------------------------------------------------

    def compress(self, messages: list[Message]) -> list[Message]:
        prev_count = self._summaries_created
        result = super().compress(messages)
        if self._summaries_created > prev_count:
            # A new summary was just created — persist it
            self._save_cache()
        elif self._summary_text and messages:
            # Inject the persisted summary even if no new summary was created.
            # This restores context after a restart.
            system_msgs = [m for m in result if m.role == Role.SYSTEM]
            convo_msgs = [m for m in result if m.role != Role.SYSTEM]
            # Only inject if no summary message already present
            has_summary = any("[Conversation summary]" in m.content for m in system_msgs)
            if not has_summary and len(convo_msgs) < self._cfg.max_pairs_before_summary * 2:
                summary_msg = Message(
                    role=Role.SYSTEM,
                    content=f"[Previous session summary]\n{self._summary_text}",
                )
                base_system = [m for m in system_msgs if "[Conversation summary]" not in m.content]
                return base_system + [summary_msg] + convo_msgs
        return result

    def clear_cache(self) -> None:
        """Delete the persisted summary for this session."""
        self._summary_text = None
        self._save_cache()

    @property
    def stats(self) -> dict[str, Any]:
        return {
            **super().stats,
            "cache_path": str(self._cache_path),
            "session_id": self._session_id,
            "cache_loads": self._cache_loads,
            "cache_saves": self._cache_saves,
        }
