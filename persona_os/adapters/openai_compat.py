"""OpenAI-compatible adapter (works with OpenAI, Azure OpenAI, vLLM, Together, etc).

Imported lazily so the package does not require ``openai`` at install time.
"""
from __future__ import annotations

from typing import Any

from persona_os.adapters.base import AdapterRequest, AdapterResponse, ModelAdapter


class OpenAICompatAdapter(ModelAdapter):
    """Adapter for any service that speaks the OpenAI Chat Completions API."""

    name = "openai_compat"

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self._api_key = api_key
        self._base_url = base_url
        self._client = client

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as e:
            raise ImportError(
                "OpenAICompatAdapter requires the 'openai' extra. Install with: pip install persona-os[openai]"
            ) from e
        kwargs: dict[str, Any] = {}
        if self._api_key:
            kwargs["api_key"] = self._api_key
        if self._base_url:
            kwargs["base_url"] = self._base_url
        self._client = OpenAI(**kwargs)
        return self._client

    def generate(self, request: AdapterRequest) -> AdapterResponse:
        client = self._get_client()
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
        completion = client.chat.completions.create(**kwargs)
        text = completion.choices[0].message.content or ""
        usage_obj = getattr(completion, "usage", None)
        usage = {}
        if usage_obj is not None:
            usage = {
                "prompt_tokens": getattr(usage_obj, "prompt_tokens", 0),
                "completion_tokens": getattr(usage_obj, "completion_tokens", 0),
            }
        return AdapterResponse(
            text=text,
            model=getattr(completion, "model", kwargs["model"]),
            usage=usage,
            raw={"id": getattr(completion, "id", None)},
        )
