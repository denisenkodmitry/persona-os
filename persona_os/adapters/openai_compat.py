"""OpenAI-compatible adapter (works with OpenAI, Azure OpenAI, vLLM, Together, etc).

Imported lazily so the package does not require ``openai`` at install time.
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


class OpenAICompatAdapter(ModelAdapter):
    """Adapter for any service that speaks the OpenAI Chat Completions API."""

    name = "openai_compat"
    supports_async = True
    supports_streaming = True

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any | None = None,
        async_client: Any | None = None,
        cost_calculator: CostCalculator | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._base_url = base_url
        self._client = client
        self._async_client = async_client
        self._cost = cost_calculator

    # ------------------------------------------------------------------
    # client lifecycle
    # ------------------------------------------------------------------

    def _client_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {"api_key": self._api_key or "not-needed"}
        if self._base_url:
            kwargs["base_url"] = self._base_url
        return kwargs

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:
            raise ImportError(
                "OpenAICompatAdapter requires the 'openai' extra. Install with: pip install persona-os[openai]"
            ) from e
        self._client = OpenAI(**self._client_kwargs())
        return self._client

    def _get_async_client(self) -> Any:
        if self._async_client is not None:
            return self._async_client
        try:
            from openai import AsyncOpenAI  # type: ignore
        except ImportError as e:
            raise ImportError(
                "OpenAICompatAdapter async requires the 'openai' extra. Install with: pip install persona-os[openai]"
            ) from e
        self._async_client = AsyncOpenAI(**self._client_kwargs())
        return self._async_client

    # ------------------------------------------------------------------
    # request building + response parsing
    # ------------------------------------------------------------------

    def _build_kwargs(self, request: AdapterRequest) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": request.system}]
        for m in request.messages:
            messages.append({"role": m.role.value, "content": m.content})
        kwargs: dict[str, Any] = {
            "model": request.model or self.model,
            "messages": messages,
        }
        if request.temperature is not None:
            kwargs["temperature"] = request.temperature
        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens
        if request.stop:
            kwargs["stop"] = request.stop
        kwargs.update(request.extra)
        return kwargs

    def _parse_completion(
        self, completion: Any, default_model: str, latency_ms: float
    ) -> AdapterResponse:
        text = completion.choices[0].message.content or ""
        usage_obj = getattr(completion, "usage", None)
        usage: dict[str, int] = {}
        if usage_obj is not None:
            usage = {
                "prompt_tokens": getattr(usage_obj, "prompt_tokens", 0),
                "completion_tokens": getattr(usage_obj, "completion_tokens", 0),
            }
        resolved_model = getattr(completion, "model", default_model)
        cost_usd: float | None = None
        if self._cost is not None and usage:
            cost_usd = self._cost.cost_for(
                "openai",
                resolved_model,
                usage.get("prompt_tokens", 0),
                usage.get("completion_tokens", 0),
            )
        return AdapterResponse(
            text=text,
            model=resolved_model,
            usage=usage,
            raw={"id": getattr(completion, "id", None)},
            provider="openai",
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
        completion = client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return self._parse_completion(completion, kwargs["model"], latency_ms)

    def generate_stream(self, request: AdapterRequest) -> Iterator[StreamChunk]:
        client = self._get_client()
        kwargs = self._build_kwargs(request)
        kwargs["stream"] = True
        stream = client.chat.completions.create(**kwargs)
        last_model: str | None = kwargs["model"]
        finish_reason: str | None = None
        pending: StreamChunk | None = None
        for event in stream:
            if pending is not None:
                yield pending
            choice = event.choices[0] if event.choices else None
            delta_text = ""
            if choice is not None and getattr(choice, "delta", None) is not None:
                delta_text = getattr(choice.delta, "content", "") or ""
                finish_reason = getattr(choice, "finish_reason", None) or finish_reason
            last_model = getattr(event, "model", last_model)
            pending = StreamChunk(delta=delta_text, done=False)
        if pending is not None:
            pending.done = True
            pending.finish_reason = finish_reason or "stop"
            pending.model = last_model
            yield pending

    # ------------------------------------------------------------------
    # async
    # ------------------------------------------------------------------

    async def agenerate(self, request: AdapterRequest) -> AdapterResponse:
        client = self._get_async_client()
        kwargs = self._build_kwargs(request)
        start = time.perf_counter()
        completion = await client.chat.completions.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return self._parse_completion(completion, kwargs["model"], latency_ms)

    async def agenerate_stream(
        self, request: AdapterRequest
    ) -> AsyncIterator[StreamChunk]:
        client = self._get_async_client()
        kwargs = self._build_kwargs(request)
        kwargs["stream"] = True
        stream = await client.chat.completions.create(**kwargs)
        last_model: str | None = kwargs["model"]
        finish_reason: str | None = None
        pending: StreamChunk | None = None
        async for event in stream:
            if pending is not None:
                yield pending
            choice = event.choices[0] if event.choices else None
            delta_text = ""
            if choice is not None and getattr(choice, "delta", None) is not None:
                delta_text = getattr(choice.delta, "content", "") or ""
                finish_reason = getattr(choice, "finish_reason", None) or finish_reason
            last_model = getattr(event, "model", last_model)
            pending = StreamChunk(delta=delta_text, done=False)
        if pending is not None:
            pending.done = True
            pending.finish_reason = finish_reason or "stop"
            pending.model = last_model
            yield pending
