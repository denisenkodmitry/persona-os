"""Tests for OTel bridge — run with a fake OTel SDK stub.

We don't require the real opentelemetry packages in CI. Instead we
inject a minimal stub that mimics the OTel API surface used by the
bridge, then verify that spans are emitted correctly.
"""
from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import pytest


# ---------------------------------------------------------------------------
# Minimal OTel stub injected into sys.modules before importing the bridge
# ---------------------------------------------------------------------------


class _FakeSpan:
    def __init__(self, name: str):
        self.name = name
        self.attributes: dict[str, Any] = {}
        self.events: list[str] = []
        self.status: Any = None

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def record_exception(self, exc: Exception) -> None:
        self.events.append(str(exc))

    def set_status(self, status: Any, description: str = "") -> None:
        self.status = (status, description)


class _FakeTracer:
    def __init__(self):
        self.spans: list[_FakeSpan] = []

    @contextmanager
    def start_as_current_span(self, name: str, attributes: dict | None = None) -> Iterator[_FakeSpan]:
        span = _FakeSpan(name)
        span.attributes.update(attributes or {})
        self.spans.append(span)
        yield span


_fake_tracer_instance = _FakeTracer()


class _FakeTraceModule:
    class StatusCode:
        ERROR = "ERROR"
        OK = "OK"

    def get_tracer(self, name: str) -> _FakeTracer:
        return _fake_tracer_instance

    def set_tracer_provider(self, provider: Any) -> None:
        pass


# Inject stub before any import of the bridge.
#
# We FORCE-replace sys.modules["opentelemetry"] rather than using setdefault
# because pytest plugins (e.g. langsmith) import the real opentelemetry SDK
# before test modules are collected, so setdefault would be a no-op.
# We restore the originals after the module's tests run via an autouse fixture.
_saved_otel_pkg   = sys.modules.get("opentelemetry")
_saved_otel_trace = sys.modules.get("opentelemetry.trace")

_fake_trace_module = _FakeTraceModule()
_otel_pkg = type(sys)("opentelemetry")
_otel_pkg.trace = _fake_trace_module  # type: ignore[assignment]
sys.modules["opentelemetry"]       = _otel_pkg           # type: ignore[assignment]
sys.modules["opentelemetry.trace"] = _fake_trace_module  # type: ignore[assignment]


# Now import the bridge (it will find our stub)
from persona_os.observability.otel_bridge import OTelTracer, _to_otel_attrs  # noqa: E402


# ---------------------------------------------------------------------------
# _to_otel_attrs
# ---------------------------------------------------------------------------


def test_attr_mapping_known_keys():
    attrs = _to_otel_attrs({"persona": "support", "model": "gpt-4o"})
    assert attrs["persona_os.persona_name"] == "support"
    assert attrs["gen_ai.response.model"] == "gpt-4o"


def test_attr_mapping_unknown_key():
    attrs = _to_otel_attrs({"custom_key": "val"})
    assert attrs["persona_os.custom_key"] == "val"


def test_attr_mapping_list_value():
    attrs = _to_otel_attrs({"active_modes": ["calm", "expert"]})
    assert attrs["persona_os.active_modes"] == ["calm", "expert"]


def test_attr_mapping_non_primitive():
    attrs = _to_otel_attrs({"complex": {"nested": True}})
    assert isinstance(attrs["persona_os.complex"], str)


# ---------------------------------------------------------------------------
# OTelTracer
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True, scope="module")
def restore_real_otel():
    """Restore the real opentelemetry modules after this test module finishes."""
    yield
    import importlib
    if _saved_otel_pkg is not None:
        sys.modules["opentelemetry"] = _saved_otel_pkg
    else:
        sys.modules.pop("opentelemetry", None)
    if _saved_otel_trace is not None:
        sys.modules["opentelemetry.trace"] = _saved_otel_trace
    else:
        sys.modules.pop("opentelemetry.trace", None)
    # Reload the bridge so later tests see the real SDK again
    sys.modules.pop("persona_os.observability.otel_bridge", None)
    importlib.import_module("persona_os.observability.otel_bridge")


@pytest.fixture(autouse=True)
def reset_fake_tracer():
    """Clear recorded spans before each test."""
    _fake_tracer_instance.spans.clear()
    yield


def test_otel_tracer_opens_span():
    tracer = OTelTracer()
    with tracer.span("runtime.step", persona="test"):
        pass
    assert any(s.name == "runtime.step" for s in _fake_tracer_instance.spans)


def test_otel_tracer_forwards_attributes():
    tracer = OTelTracer()
    with tracer.span("compile", persona="support", persona_version="1.0"):
        pass
    span = next(s for s in _fake_tracer_instance.spans if s.name == "compile")
    assert span.attributes.get("persona_os.persona_name") == "support"
    assert span.attributes.get("persona_os.persona_version") == "1.0"


def test_otel_tracer_records_duration():
    tracer = OTelTracer()
    with tracer.span("generate"):
        pass
    span = next(s for s in _fake_tracer_instance.spans if s.name == "generate")
    assert "persona_os.duration_ms" in span.attributes
    assert span.attributes["persona_os.duration_ms"] >= 0.0


def test_otel_tracer_nested_spans():
    tracer = OTelTracer()
    with tracer.span("root"):
        with tracer.span("child"):
            pass

    names = [s.name for s in _fake_tracer_instance.spans]
    assert "root" in names
    assert "child" in names


def test_otel_tracer_records_exception():
    tracer = OTelTracer()
    with pytest.raises(ValueError):
        with tracer.span("failing_span"):
            raise ValueError("boom")

    span = next(s for s in _fake_tracer_instance.spans if s.name == "failing_span")
    assert any("boom" in e for e in span.events)
    assert span.status is not None


def test_otel_tracer_attributes_set_during_body():
    """Attributes added inside the span body are forwarded to OTel."""
    tracer = OTelTracer()
    with tracer.span("dynamic") as s:
        s.attributes["signals"] = ["angry_user"]

    otel_span = next(sp for sp in _fake_tracer_instance.spans if sp.name == "dynamic")
    assert "persona_os.signals" in otel_span.attributes


def test_otel_tracer_also_records_internal_spans():
    """Internal Tracer list is also populated (OTelTracer extends Tracer)."""
    tracer = OTelTracer()
    with tracer.span("step"):
        pass
    assert len(tracer.spans) == 1
    assert tracer.spans[0].name == "step"


def test_otel_tracer_import_error_without_sdk():
    """OTelTracer raises ImportError if opentelemetry is not installed.

    We set sys.modules entries to None, which causes Python to raise
    ImportError even when the real package is installed on the system
    (``import X halted; None in sys.modules``).
    """
    import importlib

    saved_otel  = sys.modules.get("opentelemetry")
    saved_trace = sys.modules.get("opentelemetry.trace")
    # Setting to None is the standard way to block an import in sys.modules
    sys.modules["opentelemetry"]       = None  # type: ignore[assignment]
    sys.modules["opentelemetry.trace"] = None  # type: ignore[assignment]
    sys.modules.pop("persona_os.observability.otel_bridge", None)
    try:
        with pytest.raises(ImportError, match="opentelemetry"):
            from persona_os.observability.otel_bridge import OTelTracer as _OT
            _OT()
    finally:
        # Restore our fake stubs (not the real package)
        sys.modules["opentelemetry"]       = saved_otel   # type: ignore[assignment]
        sys.modules["opentelemetry.trace"] = saved_trace  # type: ignore[assignment]
        # Reload the bridge so it picks up the stubs again
        sys.modules.pop("persona_os.observability.otel_bridge", None)
        importlib.import_module("persona_os.observability.otel_bridge")
