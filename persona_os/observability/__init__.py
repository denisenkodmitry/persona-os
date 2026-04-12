"""Observability primitives — tracing, cost, telemetry.

The defaults are zero-dependency. An OpenTelemetry bridge is available
via the ``otel`` extra and is opt-in, never required.
"""
from persona_os.observability.cost import (
    DEFAULT_PRICING,
    CostCalculator,
    PricingTable,
    calculate_cost,
)
from persona_os.observability.tracing import (
    NullTracer,
    Span,
    Tracer,
    new_trace_id,
)

__all__ = [
    "DEFAULT_PRICING",
    "CostCalculator",
    "NullTracer",
    "PricingTable",
    "Span",
    "Tracer",
    "calculate_cost",
    "new_trace_id",
]
