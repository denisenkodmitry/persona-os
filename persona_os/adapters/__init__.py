"""Model adapter layer.

The base interface and the neutral message contract live here. Provider
adapters are kept thin and import only when their optional dependency is
present.
"""
from persona_os.adapters.base import (
    AdapterRequest,
    AdapterResponse,
    Message,
    ModelAdapter,
    Role,
)
from persona_os.adapters.mock import MockAdapter

__all__ = [
    "AdapterRequest",
    "AdapterResponse",
    "Message",
    "MockAdapter",
    "ModelAdapter",
    "Role",
]
