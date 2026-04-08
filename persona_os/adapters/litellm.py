"""LiteLLM adapter — single entry-point for many providers."""
from __future__ import annotations

from typing import Any

from persona_os.adapters.base import AdapterRequest, AdapterResponse, ModelAdapter


class LiteLLMAdapter(ModelAdapter):
    """Adapter for the LiteLLM unified completion interface."""

    name = "litellm"

    def __init__(self, model: str) -> None:
        self.model = model

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        try:
            import litellm  # type: ignore
        except ImportError as e:
            raise ImportError(
                "LiteLLMAdapter requires the 'litellm' extra. Install with: pip install persona-os[litellm]"
            ) from e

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
        response = litellm.completion(**kwargs)
        text = response["choices"][0]["message"]["content"] or ""
        usage = response.get("usage", {}) or {}
        return AdapterResponse(
            text=text,
            model=response.get("model", kwargs["model"]),
            usage={
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
            },
            raw={},
        )
