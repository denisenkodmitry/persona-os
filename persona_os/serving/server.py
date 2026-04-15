"""FastAPI serving layer for Persona OS.

Wraps a PersonaSpec as a stateless REST API with:
  GET  /health          — liveness probe
  GET  /info            — persona metadata
  POST /chat            — single sync turn (returns full response)
  POST /stream          — single streaming turn (SSE)
  POST /reset           — clear session history
  DELETE /session/{id}  — drop a session entirely

Each unique ``session_id`` in a request gets its own :class:`AsyncRuntime`.
Sessions are in-memory; state is lost on server restart.

Install extras:  pip install 'persona-os[serve]'
"""
from __future__ import annotations

import uuid
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any

from persona_os.adapters.base import ModelAdapter
from persona_os.runtime.async_engine import AsyncRuntime
from persona_os.runtime.engine import RuntimeConfig
from persona_os.spec.models import PersonaSpec

if TYPE_CHECKING:
    pass

_MISSING_MSG = (
    "persona serve requires extra dependencies.\n"
    "Install with:  pip install 'persona-os[serve]'"
)


def _require_fastapi() -> None:
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError as exc:
        raise ImportError(_MISSING_MSG) from exc


# ---------------------------------------------------------------------------
# Request / response schemas — defined at module level so FastAPI can
# introspect them correctly (locally-defined classes confuse its DI system).
# ---------------------------------------------------------------------------

try:
    from pydantic import BaseModel as _ServingBase

    class ChatRequest(_ServingBase):
        """Single-turn chat request."""

        message: str
        session_id: str | None = None

    class ChatResponse(_ServingBase):
        """Single-turn chat response."""

        text: str
        session_id: str
        state: str | None = None
        drift_score: float | None = None
        active_modes: list[str] = []
        latency_ms: float | None = None

    class ResetRequest(_ServingBase):
        """Request to reset a session's history."""

        session_id: str

    class StatusResponse(_ServingBase):
        """Generic status response."""

        status: str
        session_id: str

except ImportError:
    # pydantic not available at import time — will fail at runtime if used
    pass  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Server
# ---------------------------------------------------------------------------


class PersonaServer:
    """In-process FastAPI application wrapping a :class:`PersonaSpec`.

    Each unique ``session_id`` gets its own :class:`AsyncRuntime`.
    All sessions share the same compiled spec and adapter.

    Example::

        from persona_os.serving import PersonaServer
        from persona_os.adapters.openai_compat import OpenAICompatAdapter

        spec = load_persona("support.yaml")
        adapter = OpenAICompatAdapter(model="gpt-4o", api_key="sk-...")
        server = PersonaServer(spec, adapter)
        server.run(port=8000)
    """

    def __init__(
        self,
        spec: PersonaSpec,
        adapter: ModelAdapter,
        config: RuntimeConfig | None = None,
        title: str | None = None,
    ) -> None:
        _require_fastapi()
        self.spec = spec
        self.adapter = adapter
        self.config = config or RuntimeConfig()
        self.title = title or f"Persona OS — {spec.metadata.name}"
        self._sessions: dict[str, AsyncRuntime] = {}

    # ------------------------------------------------------------------
    # session management
    # ------------------------------------------------------------------

    def _get_session(self, session_id: str | None) -> tuple[str, AsyncRuntime]:
        if session_id is None:
            session_id = str(uuid.uuid4())
        if session_id not in self._sessions:
            self._sessions[session_id] = AsyncRuntime(
                self.spec,
                self.adapter,
                config=self.config,
                session_id=session_id,
            )
        return session_id, self._sessions[session_id]

    # ------------------------------------------------------------------
    # app factory
    # ------------------------------------------------------------------

    def build(self) -> Any:
        """Build and return the FastAPI ``app`` instance."""
        import json as _json

        from fastapi import FastAPI
        from fastapi.responses import StreamingResponse

        app = FastAPI(
            title=self.title,
            description=self.spec.metadata.description or "",
            version=self.spec.metadata.version,
        )

        # Capture self for use in route closures
        _server = self

        # ---- routes ----------------------------------------------------

        @app.get("/health")
        async def health() -> dict[str, Any]:
            """Liveness probe — always returns 200 OK."""
            return {
                "status": "ok",
                "persona": _server.spec.metadata.name,
                "version": _server.spec.metadata.version,
            }

        @app.get("/info")
        async def info() -> dict[str, Any]:
            """Persona metadata and active session count."""
            return {
                "persona": _server.spec.metadata.name,
                "version": _server.spec.metadata.version,
                "description": _server.spec.metadata.description,
                "tags": list(_server.spec.metadata.tags or []),
                "active_sessions": len(_server._sessions),
            }

        @app.post("/chat", response_model=ChatResponse)
        async def chat(req: ChatRequest) -> ChatResponse:
            """Run one turn and return the full response."""
            sid, rt = _server._get_session(req.session_id)
            result = await rt.step(req.message)
            return ChatResponse(
                text=result.text,
                session_id=sid,
                state=result.state_after,
                drift_score=result.drift.overall_score if result.drift else None,
                active_modes=list(result.compiled.active_mode_names),
                latency_ms=result.latency_ms,
            )

        @app.post("/stream")
        async def stream(req: ChatRequest) -> StreamingResponse:
            """Stream one turn as Server-Sent Events (SSE).

            Each event is a JSON object:
              ``{"delta": "...", "done": false, "session_id": "..."}``
            """
            sid, rt = _server._get_session(req.session_id)

            async def _gen() -> AsyncGenerator[str, None]:
                async for chunk in rt.stream(req.message):
                    payload = _json.dumps(
                        {
                            "delta": chunk.delta,
                            "done": chunk.done,
                            "session_id": sid,
                        }
                    )
                    yield f"data: {payload}\n\n"

            return StreamingResponse(_gen(), media_type="text/event-stream")

        @app.post("/reset", response_model=StatusResponse)
        async def reset(req: ResetRequest) -> StatusResponse:
            """Clear history for a session (keeps the session alive)."""
            if req.session_id in _server._sessions:
                _server._sessions[req.session_id].reset()
                return StatusResponse(status="ok", session_id=req.session_id)
            return StatusResponse(status="not_found", session_id=req.session_id)

        @app.delete("/session/{session_id}", response_model=StatusResponse)
        async def delete_session(session_id: str) -> StatusResponse:
            """Destroy a session and free its memory."""
            if session_id in _server._sessions:
                del _server._sessions[session_id]
                return StatusResponse(status="deleted", session_id=session_id)
            return StatusResponse(status="not_found", session_id=session_id)

        return app

    # ------------------------------------------------------------------
    # run (blocking)
    # ------------------------------------------------------------------

    def run(
        self,
        host: str = "0.0.0.0",
        port: int = 8000,
        log_level: str = "info",
        **kwargs: Any,
    ) -> None:
        """Start uvicorn (blocking). Suitable for development and production."""
        import uvicorn

        uvicorn.run(self.build(), host=host, port=port, log_level=log_level, **kwargs)


__all__ = ["ChatRequest", "ChatResponse", "PersonaServer", "ResetRequest", "StatusResponse"]
