"""LiteLLM adapter — single entry-point for many providers.

Provides native sync/async generation and streaming through LiteLLM's
unified interface. All provider-specific quirks are delegated to
LiteLLM itself.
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


class LiteLLMAdapter(ModelAdapter):
    """Adapter for the LiteLLM unified completion interface."""

    name = "litellm"
    supports_async = True
    supports_streaming = True

    def __init__(
        self,
        model: str,
        cost_calculator: CostCalculator | None = None,
    ) -> None:
        self.model = model
        self._cost = cost_calculator

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------

    def _import(self) -> Any:
        try:
            import litellm  # type: ignore
        except ImportError as e:
            raise ImportError(
                "LiteLLMAdapter requires the 'litellm' extra. Install with: pip install persona-os[litellm]"
            ) from e
        return litellm

    def _build_kwargs(self, request: AdapterRequest) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": request.system}
        ]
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

    def _parse(self, response: Any, default_model: str, latency_ms: float) -> AdapterResponse:
        text = response["choices"][0]["message"]["content"] or ""
        usage_raw = response.get("usage", {}) or {}
        usage = {
            "prompt_tokens": int(usage_raw.get("prompt_tokens", 0)),
            "completion_tokens": int(usage_raw.get("completion_tokens", 0)),
        }
        resolved_model = response.get("model", default_model)
        cost_usd: float | None = response.get("_hidden_params", {}).get("response_cost")
        if cost_usd is None and self._cost is not None:
            provider = (
                "openai"
                if "gpt" in str(resolved_model).lower()
                else ("anthropic" if "claude" in str(resolved_model).lower() else "litellm")
            )
            cost_usd = self._cost.cost_for(
                provider,
                resolved_model,
                usage["prompt_tokens"],
                usage["completion_tokens"],
            )
        return AdapterResponse(
            text=text,
            model=resolved_model,
            usage=usage,
            raw={},
            provider="litellm",
            latency_ms=latency_ms,
            cost_usd=cost_usd,
        )

    # ------------------------------------------------------------------
    # sync
    # ------------------------------------------------------------------

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        litellm = self._import()
        kwargs = self._build_kwargs(request)
        start = time.perf_counter()
        response = litellm.completion(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return self._parse(response, kwargs["model"], latency_ms)

    def generate_stream(self, request: AdapterRequest) -> Iterator[StreamChunk]:
        litellm = self._import()
        kwargs = self._build_kwargs(request)
        kwargs["stream"] = True
        stream = litellm.completion(**kwargs)
        last_model = kwargs["model"]
        finish_reason: str | None = None
        pending: StreamChunk | None = None
        for event in stream:
            if pending is not None:
                yield pending
            delta_text = ""
            try:
                choice = event["choices"][0]
                delta_text = choice.get("delta", {}).get("content", "") or ""
                finish_reason = choice.get("finish_reason") or finish_reason
            except (KeyError, IndexError, AttributeError):
                pass
            last_model = event.get("model", last_model) if hasattr(event, "get") else last_model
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
        litellm = self._import()
        kwargs = self._build_kwargs(request)
        start = time.perf_counter()
        response = await litellm.acompletion(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000.0
        return self._parse(response, kwargs["model"], latency_ms)

    async def agenerate_stream(
        self, request: AdapterRequest
    ) -> AsyncIterator[StreamChunk]:
        litellm = self._import()
        kwargs = self._build_kwargs(request)
        kwargs["stream"] = True
        stream = await litellm.acompletion(**kwargs)
        last_model = kwargs["model"]
        finish_reason: str | None = None
        pending: StreamChunk | None = None
        async for event in stream:
            if pending is not None:
                yield pending
            delta_text = ""
            try:
                choice = event["choices"][0]
                delta_text = choice.get("delta", {}).get("content", "") or ""
                finish_reason = choice.get("finish_reason") or finish_reason
            except (KeyError, IndexError, AttributeError):
                pass
            last_model = event.get("model", last_model) if hasattr(event, "get") else last_model
            pending = StreamChunk(delta=delta_text, done=False)
        if pending is not None:
            pending.done = True
            pending.finish_reason = finish_reason or "stop"
            pending.model = last_model
            yield pending
