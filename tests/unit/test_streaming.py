"""Streaming contract tests.

Verifies that every adapter is streaming-compatible through the base
class contract, and that the mock adapter's native streaming yields
chunks progressively (not just a single lump).

Also covers AsyncRuntime.stream() integration: terminal chunk not lost,
history accumulation, and base-class fallback behaviour.
"""
from __future__ import annotations

import pytest

from persona_os.adapters.base import (
    AdapterRequest,
    AdapterResponse,
    Message,
    ModelAdapter,
    Role,
    StreamChunk,
)
from persona_os.adapters.mock import MockAdapter


def _req(text: str = "hi") -> AdapterRequest:
    return AdapterRequest(
        system="sys",
        messages=[Message(role=Role.USER, content=text)],
    )


# ---------------------------------------------------------------------------
# MockAdapter sync streaming
# ---------------------------------------------------------------------------


def test_mock_stream_yields_word_deltas() -> None:
    adapter = MockAdapter(default="one two three four")
    chunks = list(adapter.generate_stream(_req()))
    # Four words → four chunks
    assert len(chunks) == 4
    # First three are not done
    assert all(not c.done for c in chunks[:-1])
    # Last is done, carries finish_reason + usage
    assert chunks[-1].done
    assert chunks[-1].finish_reason == "stop"
    assert chunks[-1].usage is not None
    # Reconstruction matches the original text
    full = "".join(c.delta for c in chunks)
    assert full == "one two three four"


def test_mock_stream_terminal_chunk_not_lost() -> None:
    """The final done=True chunk must always be yielded and not swallowed."""
    adapter = MockAdapter(default="alpha beta")
    chunks = list(adapter.generate_stream(_req()))
    done_chunks = [c for c in chunks if c.done]
    assert len(done_chunks) == 1, "exactly one terminal done=True chunk expected"
    assert done_chunks[-1] is chunks[-1], "terminal chunk must be the last yielded"


def test_mock_stream_single_word() -> None:
    """A one-word response yields a single chunk that is immediately done."""
    adapter = MockAdapter(default="hello")
    chunks = list(adapter.generate_stream(_req()))
    assert len(chunks) == 1
    assert chunks[0].done
    assert chunks[0].delta == "hello"


def test_mock_stream_responder_callable() -> None:
    """Responder callable is used when provided."""
    def echo(req: AdapterRequest) -> str:
        return req.messages[-1].content.upper()

    adapter = MockAdapter(responder=echo)
    chunks = list(adapter.generate_stream(_req("ping")))
    full = "".join(c.delta for c in chunks)
    assert full == "PING"
    assert chunks[-1].done


# ---------------------------------------------------------------------------
# MockAdapter async streaming
# ---------------------------------------------------------------------------


async def test_mock_agenerate_stream_is_native() -> None:
    adapter = MockAdapter(default="alpha beta gamma")
    chunks: list[StreamChunk] = []
    async for chunk in adapter.agenerate_stream(_req()):
        chunks.append(chunk)
    assert len(chunks) == 3
    assert chunks[-1].done


async def test_mock_agenerate_stream_terminal_chunk_not_lost() -> None:
    """Async stream must also guarantee the terminal done=True chunk."""
    adapter = MockAdapter(default="x y z")
    chunks: list[StreamChunk] = []
    async for chunk in adapter.agenerate_stream(_req()):
        chunks.append(chunk)
    done_chunks = [c for c in chunks if c.done]
    assert len(done_chunks) == 1
    assert done_chunks[0] is chunks[-1]


async def test_mock_agenerate_stream_reconstructs_full_text() -> None:
    """Concatenating all deltas from async stream recreates the full response."""
    text = "the quick brown fox"
    adapter = MockAdapter(default=text)
    chunks: list[StreamChunk] = []
    async for chunk in adapter.agenerate_stream(_req()):
        chunks.append(chunk)
    reconstructed = "".join(c.delta for c in chunks)
    assert reconstructed == text


# ---------------------------------------------------------------------------
# StreamChunk model validation
# ---------------------------------------------------------------------------


def test_stream_chunk_model_forbids_extra() -> None:
    with pytest.raises(ValueError):
        StreamChunk(delta="x", bogus=True)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# Base-class fallback behaviour
# ---------------------------------------------------------------------------


class _PlainSyncAdapter(ModelAdapter):
    """Adapter that only implements sync ``generate()``.

    Used to verify the default ``generate_stream`` fallback.
    """

    name = "plain"

    def __init__(self, text: str) -> None:
        self._text = text

    def generate(self, request):  # type: ignore[override]
        return AdapterResponse(text=self._text, model="plain", provider="plain")


def test_default_generate_stream_wraps_generate() -> None:
    adapter = _PlainSyncAdapter("hello world")
    chunks = list(adapter.generate_stream(_req()))
    assert len(chunks) == 1
    assert chunks[0].done
    assert chunks[0].delta == "hello world"


async def test_default_agenerate_wraps_generate_in_thread() -> None:
    adapter = _PlainSyncAdapter("async ok")
    response = await adapter.agenerate(_req())
    assert response.text == "async ok"


async def test_default_agenerate_stream_wraps_sync_stream() -> None:
    adapter = _PlainSyncAdapter("one two three")
    chunks: list[StreamChunk] = []
    async for chunk in adapter.agenerate_stream(_req()):
        chunks.append(chunk)
    assert len(chunks) == 1
    assert chunks[0].done
    assert chunks[0].delta == "one two three"


# ---------------------------------------------------------------------------
# AsyncRuntime integration: streaming accumulates text in history
# ---------------------------------------------------------------------------


async def test_async_runtime_stream_accumulates_text_in_history(
    support_persona,
) -> None:
    """The full assistant text must be persisted to history after streaming."""
    from persona_os.adapters.mock import MockAdapter
    from persona_os.runtime.async_engine import AsyncRuntime

    response_text = "streaming works correctly"
    adapter = MockAdapter(default=response_text)
    runtime = AsyncRuntime(support_persona, adapter)

    chunks: list[StreamChunk] = []
    async for chunk in runtime.stream("hello"):
        chunks.append(chunk)

    # Terminal done=True chunk must be the last one
    assert chunks[-1].done, "last chunk must be done=True"

    # History must contain the full accumulated text
    last_assistant = runtime.history[-1]
    assert last_assistant.role.value == "assistant"
    reconstructed = "".join(c.delta for c in chunks)
    assert last_assistant.content == reconstructed


async def test_async_runtime_stream_terminal_chunk_carries_finish_reason(
    support_persona,
) -> None:
    """The terminal chunk emitted by AsyncRuntime.stream() must have a finish_reason."""
    from persona_os.adapters.mock import MockAdapter
    from persona_os.runtime.async_engine import AsyncRuntime

    adapter = MockAdapter(default="done now")
    runtime = AsyncRuntime(support_persona, adapter)

    terminal: StreamChunk | None = None
    async for chunk in runtime.stream("hi"):
        if chunk.done:
            terminal = chunk

    assert terminal is not None, "no terminal chunk received"
    assert terminal.finish_reason is not None, "terminal chunk must carry finish_reason"
