"""Unit tests for the observability primitives."""
from __future__ import annotations

import pytest

from persona_os.observability.cost import (
    DEFAULT_PRICING,
    CostCalculator,
    PricingEntry,
    calculate_cost,
)
from persona_os.observability.tracing import (
    NullTracer,
    Span,
    Tracer,
    new_trace_id,
)

# ---------------------------------------------------------------------------
# Tracing
# ---------------------------------------------------------------------------


def test_new_trace_id_is_short_and_unique() -> None:
    a = new_trace_id()
    b = new_trace_id()
    assert len(a) == 16
    assert a != b


def test_tracer_records_root_span() -> None:
    tracer = Tracer()
    with tracer.span("a", kind="root") as s:
        s.attributes["x"] = 1
    assert len(tracer.spans) == 1
    root = tracer.spans[0]
    assert root.name == "a"
    assert root.attributes == {"kind": "root", "x": 1}
    assert root.end_ms is not None
    assert root.duration_ms is not None
    assert root.duration_ms >= 0.0


def test_tracer_nests_child_spans() -> None:
    tracer = Tracer()
    with tracer.span("parent"):
        with tracer.span("child"):
            with tracer.span("grandchild"):
                pass
    assert len(tracer.spans) == 1
    parent = tracer.spans[0]
    assert len(parent.children) == 1
    child = parent.children[0]
    assert child.name == "child"
    assert len(child.children) == 1
    assert child.children[0].name == "grandchild"


def test_tracer_sibling_spans_are_independent() -> None:
    tracer = Tracer()
    with tracer.span("a"):
        pass
    with tracer.span("b"):
        pass
    assert [s.name for s in tracer.spans] == ["a", "b"]


def test_tracer_record_prebuilt_span() -> None:
    tracer = Tracer()
    span = tracer.record("precomputed", duration_ms=12.5, stage="x")
    assert span.duration_ms == 12.5
    assert tracer.spans == [span]


def test_tracer_reset_clears_stack_and_roots() -> None:
    tracer = Tracer()
    with tracer.span("a"):
        pass
    tracer.reset()
    assert tracer.spans == []
    assert tracer.current is None


def test_null_tracer_does_not_record() -> None:
    tracer = NullTracer()
    with tracer.span("a") as s:
        s.attributes["x"] = 1
    assert tracer.spans == []


def test_span_model_serialises() -> None:
    span = Span(name="x", start_ms=0.0)
    span.finalize(5.0)
    data = span.model_dump()
    assert data["duration_ms"] == 5.0
    assert data["children"] == []


# ---------------------------------------------------------------------------
# Cost
# ---------------------------------------------------------------------------


def test_default_pricing_has_known_models() -> None:
    assert ("openai", "gpt-4o-mini") in DEFAULT_PRICING
    assert ("anthropic", "claude-3-5-sonnet") in DEFAULT_PRICING


def test_calculate_cost_known_model() -> None:
    # gpt-4o-mini: 0.15 prompt, 0.60 completion per 1k tokens
    cost = calculate_cost("openai", "gpt-4o-mini", 1000, 1000)
    assert cost == pytest.approx(0.15 + 0.60)


def test_calculate_cost_unknown_returns_none() -> None:
    assert calculate_cost("nobody", "whatever", 100, 100) is None


def test_cost_calculator_defaults() -> None:
    calc = CostCalculator()
    assert calc.cost_for("openai", "gpt-4o-mini", 2000, 0) == pytest.approx(0.30)


def test_cost_calculator_override() -> None:
    base = CostCalculator()
    cheap = base.with_override(
        "openai",
        "gpt-4o-mini",
        prompt_usd_per_1k=0.01,
        completion_usd_per_1k=0.02,
    )
    assert cheap.cost_for("openai", "gpt-4o-mini", 1000, 1000) == pytest.approx(0.03)
    # original unchanged
    assert base.cost_for("openai", "gpt-4o-mini", 1000, 1000) == pytest.approx(0.75)


def test_cost_calculator_register_custom_entry() -> None:
    calc = CostCalculator()
    calc.register(
        PricingEntry(
            provider="selfhost",
            model="llama-8b",
            prompt_usd_per_1k=0.02,
            completion_usd_per_1k=0.04,
        )
    )
    assert calc.cost_for("selfhost", "llama-8b", 500, 500) == pytest.approx(0.03)
