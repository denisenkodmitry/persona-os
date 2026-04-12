"""Deterministic mock adapter used by tests and examples.

Behavior is configured via a callable or a static mapping. The mock
captures every request so tests can assert on what the runtime sent.
"""
from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Iterator

from persona_os.adapters.base import (
    AdapterRequest,
    AdapterResponse,
    ModelAdapter,
    StreamChunk,
)
from persona_os.observability.cost import CostCalculator

ResponseFn = Callable[[AdapterRequest], str]


class MockAdapter(ModelAdapter):
    """A test-friendly adapter.

    Pass either ``responses`` (a list consumed in order) or ``responder``
    (a callable taking the request and returning the assistant text).
    """

    name = "mock"
    supports_async = True
    supports_streaming = True

    def __init__(
        self,
        responses: list[str] | None = None,
        responder: ResponseFn | None = None,
        default: str = "OK",
        simulated_latency_ms: float = 0.0,
        cost_calculator: CostCalculator | None = None,
    ) -> None:
        if responses is not None and responder is not None:
            raise ValueError("Pass either responses= or responder=, not both")
        self._responses = list(responses) if responses else None
        self._responder = responder
        self._default = default
        self._simulated_latency_ms = simulated_latency_ms
        self._cost = cost_calculator
        self.calls: list[AdapterRequest] = []

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        self.calls.append(request)
        start = time.perf_counter()
        if self._responder is not None:
            text = self._responder(request)
        elif self._responses:
            text = self._responses.pop(0)
        else:
            text = self._default
        # Approximate token counts; real adapters get these from the
        # provider. The mock is deterministic, so word count is fine.
        prompt_tokens = sum(len(m.content.split()) for m in request.messages) + len(
            request.system.split()
        )
        completion_tokens = len(text.split())
        measured_ms = (time.perf_counter() - start) * 1000.0
        latency_ms = measured_ms + self._simulated_latency_ms
        cost_usd: float | None = None
        if self._cost is not None:
            cost_usd = self._cost.cost_for(
                "mock", request.model or "mock", prompt_tokens, completion_tokens
            )
        return AdapterResponse(
            text=text,
            model=request.model or "mock",
            usage={
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
            raw={"adapter": "mock"},
            provider="mock",
            latency_ms=latency_ms,
            cost_usd=cost_usd,
        )

    def _pick_text(self, request: AdapterRequest) -> str:
        if self._responder is not None:
            return self._responder(request)
        if self._responses:
            return self._responses.pop(0)
        return self._default

    async def agenerate(self, request: AdapterRequest) -> AdapterResponse:
        # Native async path: no thread hop, so tests can prove the mock
        # really supports async without relying on the default fallback.
        if self._simulated_latency_ms > 0:
            await asyncio.sleep(self._simulated_latency_ms / 1000.0)
        return self.generate(request)

    def generate_stream(self, request: AdapterRequest) -> Iterator[StreamChunk]:
        self.calls.append(request)
        text = self._pick_text(request)
        words = text.split(" ")
        for i, word in enumerate(words):
            is_last = i == len(words) - 1
            delta = word if i == 0 else " " + word
            if is_last:
                prompt_tokens = sum(
                    len(m.content.split()) for m in request.messages
                ) + len(request.system.split())
                completion_tokens = len(words)
                cost_usd: float | None = None
                if self._cost is not None:
                    cost_usd = self._cost.cost_for(
                        "mock",
                        request.model or "mock",
                        prompt_tokens,
                        completion_tokens,
                    )
                yield StreamChunk(
                    delta=delta,
                    done=True,
                    finish_reason="stop",
                    usage={
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": completion_tokens,
                    },
                    cost_usd=cost_usd,
                    model=request.model or "mock",
                )
            else:
                yield StreamChunk(delta=delta, done=False)

    async def agenerate_stream(
        self, request: AdapterRequest
    ) -> AsyncIterator[StreamChunk]:
        for chunk in self.generate_stream(request):
            if self._simulated_latency_ms > 0:
                await asyncio.sleep(
                    self._simulated_latency_ms / 1000.0 / max(1, len(request.messages))
                )
            yield chunk

    @property
    def last_request(self) -> AdapterRequest | None:
        return self.calls[-1] if self.calls else None
