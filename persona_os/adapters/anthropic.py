"""Anthropic Messages API adapter.

Imported lazily so the package does not require ``anthropic`` at install time.
Provides native sync/async generation and streaming.
"""
from __future__ import annotations

import time
from collections.abc import AsyncIterator, Iterator
from typing import Any

from persona_os.adapters.base import (
    AdapterRequest,
    AdapterResponse,
    ModelAdapter,
    StreamChunk,
)
from persona_os.observability.cost import CostCalculator


class AnthropicAdapter(ModelAdapter):
    """Adapter for the Anthropic Messages API."""

    name = "anthropic"
    supports_async = True
    supports_streaming = True

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        client: Any | None = None,
        async_client: Any | None = None,
        cost_calculator: CostCalculator | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._client = client
        self._async_client = async_client
        self._cost = cost_calculator

    # ------------------------------------------------------------------
    # client lifecycle
    # ------------------------------------------------------------------

    def _client_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {}
        if self._api_key:
            kwargs["api_key"] = self._api_key
        return kwargs

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from anthropic import Anthropic  # type: ignore
        except ImportError as e:
            raise ImportError(
                "AnthropicAdapter requires the 'anthropic' extra. Install with: pip install persona-os[anthropic]"
            ) from e
        self._client = Anthropic(**self._client_kwargs())
        return self._client

    def _get_async_client(self) -> Any:
        if self._async_client is not None:
            return self._async_client
        try:
            from anthropic import AsyncAnthropic  # type: ignore
        except ImportError as e:
            raise ImportError(
                "AnthropicAdapter async requires the 'anthropic' extra. Install with: pip install persona-os[anthropic]"
            ) from e
        self._async_client = AsyncAnthropic(**self._client_kwargs())
        return self._async_client

    # ------------------------------------------------------------------
    # request building + response parsing
    # ------------------------------------------------------------------

    def _build_kwargs(self, request: AdapterRequest) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        for m in request.messages:
            if m.role.value == "system":
                continue
            messages.append({"role": m.role.value, "content": m.content})
        kwargs: dict[str, Any] = {
            "model": request.model or self.model,
            "system": request.system,
            "messages": messages,
            "max_tokens": request.max_tokens or 1024,
        }
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.stop:
            kwargs["stop_sequences"] = request.stop
        kwargs.update(request.extra)
        return kwargs

    def _parse_message(
        self, msg: Any, default_model: str, latency_ms: float
    ) -> AdapterResponse:
        text = "".join(
            block.text for block in msg.content if getattr(block, "type", None) == "text"
        )
        usage_obj = getattr(msg, "usage", None)
        usage: dict[str, int] = {}
        if usage_obj is not None:
            usage = {
                "prompt_tokens": getattr(usage_obj, "input_tokens", 0),
                "completion_tokens": getattr(usage_obj, "output_tokens", 0),
            }
        resolved_model = getattr(msg, "model", default_model)
        cost_usd: float | None = None
        if self._cost is not None and usage:
            cost_usd = self._cost.cost_for(
                "anthropic",
                resolved_model,
                usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0),
            )
        return AdapterResponse(
            text=text,
            model=resolved_model,
            usage=usage,
            raw={"id": getattr(msg, "id", None)},
            provider="anthropic",
            latency_ms=latency_ms,
            cost_usd=cost_usd,
        )

    # ------------------------------------------------------------------
    # sync
    # ------------------------------------------------------------------

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        client = self._get_client()
        kwargs = self._build_kwargs(request)
        start = time.perf_counter()
        msg = client.messages.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return self._parse_message(msg, kwargs["model"], latency_ms)

    def generate_stream(self, request: AdapterRequest) -> Iterator[StreamChunk]:
        client = self._get_client()
        kwargs = self._build_kwargs(request)
        buffer: list[str] = []
        with client.messages.stream(**kwargs) as stream:
            for text_delta in stream.text_stream:
                buffer.append(text_delta)
                yield StreamChunk(delta=text_delta, done=False)
            final_msg = stream.get_final_message()
        final = self._parse_message(final_msg, kwargs["model"], 0.0)
        yield StreamChunk(
            delta="",
            done=True,
            finish_reason=getattr(final_msg, "stop_reason", "stop"),
            usage=dict(final.usage) if final.usage else None,
            cost_usd=final.cost_usd,
            model=final.model,
        )

    # ------------------------------------------------------------------
    # async
    # ------------------------------------------------------------------

    async def agenerate(self, request: AdapterRequest) -> AdapterResponse:
        client = self._get_async_client()
        kwargs = self._build_kwargs(request)
        start = time.perf_counter()
        msg = await client.messages.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return self._parse_message(msg, kwargs["model"], latency_ms)

    async def agenerate_stream(
        self, request: AdapterRequest
    ) -> AsyncIterator[StreamChunk]:
        client = self._get_async_client()
        kwargs = self._build_kwargs(request)
        async with client.messages.stream(**kwargs) as stream:
            async for text_delta in stream.text_stream:
                yield StreamChunk(delta=text_delta, done=False)
            final_msg = await stream.get_final_message()
        final = self._parse_message(final_msg, kwargs["model"], 0.0)
        yield StreamChunk(
            delta="",
            done=True,
            finish_reason=getattr(final_msg, "stop_reason", "stop"),
            usage=dict(final.usage) if final.usage else None,
            cost_usd=final.cost_usd,
            model=final.model,
        )
