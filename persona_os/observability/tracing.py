"""Lightweight tracing for Persona OS.

The tracer is intentionally minimal and has **no external dependencies**.
Every `Runtime.step()` can produce a tree of spans — compile, generate,
drift, repair — that downstream tools can inspect, persist, or ship to
OpenTelemetry (via the optional ``otel`` extra).

Design notes:
  * A `Tracer` is a context-aware recorder. It tracks a "current span"
    stack and attaches child spans to their parent automatically.
  * `Span` is a plain Pydantic model so it serialises cleanly as JSON
    into `RuntimeResult.spans` and into the artifact store.
  * `NullTracer` is the default. It records spans into a local list but
    does not emit anywhere. Zero overhead for users who don't care.
  * An OpenTelemetry bridge can wrap a `Tracer` and mirror each span
    into OTel's tracer. It lives in a separate optional module so the
    core never imports OTel.
"""
from __future__ import annotations

import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


def new_trace_id() -> str:
    """Generate a short, URL-safe trace id."""
    return uuid.uuid4().hex[:16]


class Span(BaseModel):
    """One recorded span in a trace.

    A span has a name, absolute start/end timestamps in milliseconds,
    an arbitrary attribute dict, and a list of child spans. The tree
    shape follows the nesting order in which `Tracer.span()` was used.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    start_ms: float
    end_ms: float | None = None
    duration_ms: float | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    children: list[Span] = Field(default_factory=list)

    def finalize(self, end_ms: float) -> None:
        self.end_ms = end_ms
        self.duration_ms = max(0.0, end_ms - self.start_ms)


Span.model_rebuild()


class Tracer:
    """Records spans into an in-memory tree.

    Usage::

        tracer = Tracer()
        with tracer.span("runtime.step") as root:
            with tracer.span("compile") as s:
                s.attributes["signals"] = ["user_angry"]
            ...
        spans = tracer.spans  # list of root spans
    """

    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id: str = trace_id or new_trace_id()
        self._stack: list[Span] = []
        self._roots: list[Span] = []

    @property
    def spans(self) -> list[Span]:
        """Return the list of recorded root spans."""
        return list(self._roots)

    @property
    def current(self) -> Span | None:
        return self._stack[-1] if self._stack else None

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        """Open a new span; closes it automatically on context exit."""
        start = time.perf_counter() * 1000.0
        s = Span(name=name, start_ms=start, attributes=dict(attributes))
        if self._stack:
            self._stack[-1].children.append(s)
        else:
            self._roots.append(s)
        self._stack.append(s)
        try:
            yield s
        finally:
            end = time.perf_counter() * 1000.0
            s.finalize(end)
            self._stack.pop()

    def record(self, name: str, duration_ms: float, **attributes: Any) -> Span:
        """Record a completed span without opening a context."""
        now = time.perf_counter() * 1000.0
        s = Span(
            name=name,
            start_ms=now - duration_ms,
            end_ms=now,
            duration_ms=duration_ms,
            attributes=dict(attributes),
        )
        if self._stack:
            self._stack[-1].children.append(s)
        else:
            self._roots.append(s)
        return s

    def reset(self) -> None:
        self._stack.clear()
        self._roots.clear()


class NullTracer(Tracer):
    """A tracer that discards everything. Used as a safe default."""

    def __init__(self) -> None:
        super().__init__()

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:  # type: ignore[override]
        # Still create a span object so callers can attach attributes,
        # but never record it into the tree.
        s = Span(name=name, start_ms=0.0, attributes=dict(attributes))
        yield s
        s.finalize(0.0)

    def record(self, name: str, duration_ms: float, **attributes: Any) -> Span:  # type: ignore[override]
        return Span(name=name, start_ms=0.0, end_ms=0.0, duration_ms=duration_ms, attributes=dict(attributes))
