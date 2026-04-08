"""Anthropic Messages API adapter.

Imported lazily so the package does not require ``anthropic`` at install time.
"""
from __future__ import annotations

from typing import Any

from persona_os.adapters.base import AdapterRequest, AdapterResponse, ModelAdapter


class AnthropicAdapter(ModelAdapter):
    """Adapter for the Anthropic Messages API."""

    name = "anthropic"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from anthropic import Anthropic  # type: ignore
        except ImportError as e:
            raise ImportError(
                "AnthropicAdapter requires the 'anthropic' extra. Install with: pip install persona-os[anthropic]"
            ) from e
        kwargs: dict[str, Any] = {}
        if self._api_key:
            kwargs["api_key"] = self._api_key
        self._client = Anthropic(**kwargs)
        return self._client

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        client = self._get_client()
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
        msg = client.messages.create(**kwargs)
        text = "".join(block.text for block in msg.content if getattr(block, "type", None) == "text")
        usage_obj = getattr(msg, "usage", None)
        usage = {}
        if usage_obj is not None:
            usage = {
                "prompt_tokens": getattr(usage_obj, "input_tokens", 0),
                "completion_tokens": getattr(usage_obj, "output_tokens", 0),
            }
        return AdapterResponse(
            text=text,
            model=getattr(msg, "model", kwargs["model"]),
            usage=usage,
            raw={"id": getattr(msg, "id", None)},
        )
