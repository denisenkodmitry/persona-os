"""Provider-neutral model adapter interface.

Adapters are the only place that knows about specific model providers.
The runtime always speaks the neutral message contract defined here.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Iterator
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class Role(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class Message(BaseModel):
    """A single conversation turn in the neutral format."""

    model_config = ConfigDict(extra="forbid")

    role: Role
    content: str
    name: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AdapterRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system: str
    messages: list[Message]
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    stop: list[str] | None = None
    extra: dict[str, Any] = Field(default_factory=dict)
    # Observability — optional, set by the runtime when a tracer is active.
    # Adapters should pass it through to provider SDKs when supported.
    trace_id: str | None = None


class AdapterResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    model: str | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    raw: dict[str, Any] = Field(default_factory=dict)
    # Observability — adapters populate these when they have the data.
    # ``None`` means "unknown", not "zero".
    provider: str | None = None
    latency_ms: float | None = None
    cost_usd: float | None = None


class StreamChunk(BaseModel):
    """A single streamed token/delta from a model.

    Adapters that don't natively stream can still be "streaming-
    compatible" by emitting a single chunk with the full text and
    ``done=True``. Callers should treat ``done`` as the only reliable
    signal that a stream has ended.
    """

    model_config = ConfigDict(extra="forbid")

    delta: str
    done: bool = False
    finish_reason: str | None = None
    # When available, adapters may attach a final usage/cost payload to
    # the terminating chunk so callers can compute totals without a
    # separate call. Intermediate chunks should leave these as None.
    usage: dict[str, int] | None = None
    cost_usd: float | None = None
    model: str | None = None


class ModelAdapter(ABC):
    """Base class for all model adapters.

    Implementations must be importable without their optional provider
    dependency. They should fail loudly only when ``generate()`` is called.

    The sync ``generate()`` method is the only required contract. Async
    and streaming are opt-in — adapters that override nothing still work
    through a fallback path that reuses ``generate()``.
    """

    name: str = "base"
    supports_async: bool = False
    supports_streaming: bool = False

    @abstractmethod
    def generate(self, request: AdapterRequest) -> AdapterResponse:
        """Run a single non-streaming generation."""

    async def agenerate(self, request: AdapterRequest) -> AdapterResponse:
        """Async version of :meth:`generate`.

        The default implementation runs ``generate`` in a worker thread
        so every adapter is async-compatible even without a native
        implementation. Override this for real async providers.
        """
        import asyncio

        return await asyncio.to_thread(self.generate, request)

    def generate_stream(self, request: AdapterRequest) -> Iterator[StreamChunk]:
        """Stream a generation as an iterator of chunks.

        The default implementation calls ``generate`` and yields a
        single final chunk with the full text. This keeps every adapter
        streaming-compatible, even if the underlying provider is not.
        """
        response = self.generate(request)
        yield StreamChunk(
            delta=response.text,
            done=True,
            finish_reason="stop",
            usage=dict(response.usage) if response.usage else None,
            cost_usd=response.cost_usd,
            model=response.model,
        )

    async def agenerate_stream(
        self, request: AdapterRequest
    ) -> AsyncIterator[StreamChunk]:
        """Async version of :meth:`generate_stream`.

        Default implementation wraps the sync stream in a thread so
        callers can always ``async for`` over an adapter. Override for
        true async streaming.
        """
        import asyncio

        queue: asyncio.Queue[StreamChunk | None] = asyncio.Queue()

        def _pump() -> None:
            try:
                for chunk in self.generate_stream(request):
                    queue.put_nowait(chunk)
            finally:
                queue.put_nowait(None)

        loop = asyncio.get_running_loop()
        task = loop.run_in_executor(None, _pump)
        try:
            while True:
                chunk = await queue.get()
                if chunk is None:
                    break
                yield chunk
        finally:
            await task

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{self.__class__.__name__} name={self.name!r}>"
