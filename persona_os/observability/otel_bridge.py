"""OpenTelemetry bridge for Persona OS.

Mirrors every internal :class:`Span` into the OpenTelemetry SDK so that
Persona OS traces appear alongside your application traces in Jaeger,
Grafana Tempo, Honeycomb, Datadog, etc.

Install extras::

    pip install 'persona-os[otel]'

Quickstart::

    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import ConsoleSpanExporter, BatchSpanProcessor

    provider = TracerProvider()
    provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))
    trace.set_tracer_provider(provider)

    from persona_os.observability.otel_bridge import OTelTracer
    from persona_os.runtime.engine import Runtime, RuntimeConfig

    tracer_config = RuntimeConfig(tracer=OTelTracer())
    runtime = Runtime(spec, adapter, config=tracer_config)
    result = runtime.step("hello")
    # → spans appear in your OTel backend

Architecture
------------
``OTelTracer`` extends the built-in ``Tracer`` so it is a drop-in
replacement. For each span opened via ``tracer.span()``, it also opens
a corresponding OTel span. The OTel span receives all attributes as
string-valued OTel attributes (OTel doesn't accept arbitrary Python
objects). Nested spans become OTel child spans via OTel's context
propagation.

Attribute mapping
-----------------
Every attribute set on a Persona OS ``Span`` is forwarded to the OTel
span with keys prefixed ``persona_os.``.  The following well-known
attributes are mapped to standard OTel semantic conventions:

  ``persona``           → ``persona_os.persona_name``
  ``persona_version``   → ``persona_os.persona_version``
  ``total_ms``          → ``persona_os.latency_ms``
  ``active_modes``      → ``persona_os.active_modes``
  ``drift_score``       → ``persona_os.drift_score``
  ``model``             → ``gen_ai.response.model``
"""
from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from persona_os.observability.tracing import Span, Tracer

_OTEL_MISSING = (
    "OpenTelemetry bridge requires the 'opentelemetry-api' and "
    "'opentelemetry-sdk' packages.\n"
    "Install with:  pip install 'persona-os[otel]'"
)

# Mapping: Persona OS attribute key → OTel semantic convention key
_ATTR_MAP: dict[str, str] = {
    "persona": "persona_os.persona_name",
    "persona_version": "persona_os.persona_version",
    "total_ms": "persona_os.latency_ms",
    "model": "gen_ai.response.model",
    "provider": "gen_ai.system",
}


def _to_otel_attrs(attributes: dict[str, Any]) -> dict[str, Any]:
    """Convert Persona OS span attributes to OTel-compatible flat dict."""
    out: dict[str, Any] = {}
    for k, v in attributes.items():
        otel_key = _ATTR_MAP.get(k, f"persona_os.{k}")
        # OTel only accepts str, int, float, bool, or sequences thereof
        if isinstance(v, (str, int, float, bool)):
            out[otel_key] = v
        elif isinstance(v, (list, tuple, frozenset, set)):
            out[otel_key] = [str(x) for x in v]
        else:
            out[otel_key] = str(v)
    return out


class OTelTracer(Tracer):
    """Tracer that mirrors Persona OS spans into OpenTelemetry.

    Args:
        tracer_name:  Name passed to ``opentelemetry.trace.get_tracer()``.
                      Defaults to ``"persona_os"``.
        service_name: Optional service name added to every span attribute
                      as ``service.name``. Falls back to the OTel SDK
                      resource if not set.

    Raises:
        ImportError: if ``opentelemetry-api`` is not installed.
    """

    def __init__(
        self,
        tracer_name: str = "persona_os",
        service_name: str | None = None,
    ) -> None:
        try:
            from opentelemetry import trace as _otrace  # noqa: F401
        except ImportError as exc:
            raise ImportError(_OTEL_MISSING) from exc

        super().__init__()
        self._tracer_name = tracer_name
        self._service_name = service_name

    def _get_otel_tracer(self) -> Any:
        from opentelemetry import trace as _otrace
        return _otrace.get_tracer(self._tracer_name)

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        """Open a Persona OS span and a parallel OTel span."""
        otel_tracer = self._get_otel_tracer()
        otel_attrs = _to_otel_attrs(attributes)
        if self._service_name:
            otel_attrs["service.name"] = self._service_name

        with otel_tracer.start_as_current_span(name, attributes=otel_attrs) as otel_span:
            start = time.perf_counter() * 1000.0
            ps = Span(name=name, start_ms=start, attributes=dict(attributes))
            if self._stack:
                self._stack[-1].children.append(ps)
            else:
                self._roots.append(ps)
            self._stack.append(ps)
            try:
                yield ps
            except Exception as exc:
                # Record exception in OTel span
                otel_span.record_exception(exc)
                from opentelemetry.trace import StatusCode
                otel_span.set_status(StatusCode.ERROR, str(exc))
                raise
            finally:
                end = time.perf_counter() * 1000.0
                ps.finalize(end)
                self._stack.pop()
                # Forward any attributes set during the span body
                for k, v in ps.attributes.items():
                    if k not in attributes:
                        for otel_k, otel_v in _to_otel_attrs({k: v}).items():
                            otel_span.set_attribute(otel_k, otel_v)
                # Duration
                otel_span.set_attribute("persona_os.duration_ms", round(ps.duration_ms or 0.0, 2))


# ---------------------------------------------------------------------------
# Convenience factory
# ---------------------------------------------------------------------------


def configure_otel_tracing(
    service_name: str = "persona-os",
    exporter: Any | None = None,
    endpoint: str | None = None,
    headers: dict[str, str] | None = None,
) -> OTelTracer:
    """Configure OTel SDK and return a ready-to-use OTelTracer.

    This is a batteries-included helper for the common case: you want
    Persona OS traces exported to an OTel collector without writing
    boilerplate yourself.

    Args:
        service_name: Service name shown in your OTel backend.
        exporter:     Pre-built SpanExporter. If given, ``endpoint``
                      and ``headers`` are ignored.
        endpoint:     OTLP gRPC endpoint, e.g. ``"http://localhost:4317"``.
                      Defaults to the environment variable
                      ``OTEL_EXPORTER_OTLP_ENDPOINT`` if set, otherwise
                      falls back to a ``ConsoleSpanExporter``.
        headers:      Extra HTTP headers for the OTLP exporter.

    Returns:
        Configured :class:`OTelTracer` ready for use with ``RuntimeConfig``.

    Raises:
        ImportError: if OTel SDK packages are not installed.

    Example::

        from persona_os.observability.otel_bridge import configure_otel_tracing
        from persona_os.runtime.engine import RuntimeConfig

        tracer = configure_otel_tracing(
            service_name="my-assistant",
            endpoint="http://localhost:4317",
        )
        config = RuntimeConfig(tracer=tracer)
    """
    try:
        import os

        from opentelemetry import trace as _otrace
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as exc:
        raise ImportError(_OTEL_MISSING) from exc

    resource = Resource.create({"service.name": service_name})
    provider = TracerProvider(resource=resource)

    if exporter is None:
        _endpoint = endpoint or os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")
        if _endpoint:
            try:
                from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
                exporter = OTLPSpanExporter(endpoint=_endpoint, headers=headers or {})
            except ImportError:
                # gRPC exporter not installed — try HTTP
                try:
                    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                        OTLPSpanExporter as OTLPHttpExporter,
                    )
                    exporter = OTLPHttpExporter(endpoint=_endpoint, headers=headers or {})
                except ImportError as exc2:
                    raise ImportError(
                        "OTLP exporter not found. Install either:\n"
                        "  pip install opentelemetry-exporter-otlp-proto-grpc\n"
                        "  pip install opentelemetry-exporter-otlp-proto-http"
                    ) from exc2
        else:
            from opentelemetry.sdk.trace.export import ConsoleSpanExporter
            exporter = ConsoleSpanExporter()

    provider.add_span_processor(BatchSpanProcessor(exporter))
    _otrace.set_tracer_provider(provider)

    return OTelTracer(tracer_name=service_name, service_name=service_name)


__all__ = ["OTelTracer", "configure_otel_tracing"]
