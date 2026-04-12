"""Streaming contract tests.

Verifies that every adapter is streaming-compatible through the base
class contract, and that the mock adapter's native streaming yields
chunks progressively (not just a single lump).
"""
from __future__ import annotations

import pytest

from persona_os.adapters.base import (
    AdapterRequest,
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


def test_stream_chunk_model_forbids_extra() -> None:
    with pytest.raises(ValueError):
        StreamChunk(delta="x", bogus=True)  # type: ignore[call-arg]


class _PlainSyncAdapter(ModelAdapter):
    """Adapter that only implements sync ``generate()``.

    Used to verify the default ``generate_stream`` fallback.
    """

    name = "plain"

    def __init__(self, text: str) -> None:
        self._text = text

    def generate(self, request):  # type: ignore[override]
        from persona_os.adapters.base import AdapterResponse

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


async def test_mock_agenerate_stream_is_native() -> None:
    adapter = MockAdapter(default="alpha beta gamma")
    chunks: list[StreamChunk] = []
    async for chunk in adapter.agenerate_stream(_req()):
        chunks.append(chunk)
    assert len(chunks) == 3
    assert chunks[-1].done
