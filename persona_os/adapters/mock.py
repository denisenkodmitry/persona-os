"""Deterministic mock adapter used by tests and examples.

Behavior is configured via a callable or a static mapping. The mock
captures every request so tests can assert on what the runtime sent.
"""
from __future__ import annotations

from collections.abc import Callable

from persona_os.adapters.base import AdapterRequest, AdapterResponse, ModelAdapter

ResponseFn = Callable[[AdapterRequest], str]


class MockAdapter(ModelAdapter):
    """A test-friendly adapter.

    Pass either ``responses`` (a list consumed in order) or ``responder``
    (a callable taking the request and returning the assistant text).
    """

    name = "mock"

    def __init__(
        self,
        responses: list[str] | None = None,
        responder: ResponseFn | None = None,
        default: str = "OK",
    ) -> None:
        if responses is not None and responder is not None:
            raise ValueError("Pass either responses= or responder=, not both")
        self._responses = list(responses) if responses else None
        self._responder = responder
        self._default = default
        self.calls: list[AdapterRequest] = []

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        self.calls.append(request)
        if self._responder is not None:
            text = self._responder(request)
        elif self._responses:
            text = self._responses.pop(0)
        else:
            text = self._default
        return AdapterResponse(
            text=text,
            model=request.model or "mock",
            usage={"prompt_tokens": 0, "completion_tokens": len(text.split())},
            raw={"adapter": "mock"},
        )

    @property
    def last_request(self) -> AdapterRequest | None:
        return self.calls[-1] if self.calls else None
