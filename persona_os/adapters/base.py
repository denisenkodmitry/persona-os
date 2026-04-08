"""Provider-neutral model adapter interface.

Adapters are the only place that knows about specific model providers.
The runtime always speaks the neutral message contract defined here.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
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


class AdapterResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    model: str | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    raw: dict[str, Any] = Field(default_factory=dict)


class ModelAdapter(ABC):
    """Base class for all model adapters.

    Implementations must be importable without their optional provider
    dependency. They should fail loudly only when ``generate()`` is called.
    """

    name: str = "base"

    @abstractmethod
    def generate(self, request: AdapterRequest) -> AdapterResponse:
        """Run a single non-streaming generation."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"<{self.__class__.__name__} name={self.name!r}>"
