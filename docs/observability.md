# Observability

Persona OS treats telemetry as a first-class concern. Every `RuntimeResult` carries enough information to answer four questions without re-running the turn:

1. **What happened?** — `compiled.activation_log`, `drift.findings`, `repair.advisory`
2. **How long did it take?** — `timings`, `latency_ms`
3. **What did it cost?** — `cost_usd`, `usage`
4. **How does it fit into a larger trace?** — `trace_id`, `spans`

The telemetry layer is **zero-dependency by default**. If you don't attach a tracer, you pay nothing — the runtime uses a `NullTracer` that discards spans. If you attach a real `Tracer`, every stage of the runtime pipeline is wrapped in a span and mirrored into `RuntimeResult.spans`.

---

## Mental model

```
Runtime.step(user_message)
└─ runtime.step  (root span)
   ├─ runtime.infer_signals
   ├─ runtime.compile
   ├─ runtime.generate            ← adapter call; populates latency_ms, cost_usd
   ├─ runtime.drift   (optional)
   └─ runtime.repair  (optional)
```

Every span is a `Span` Pydantic model with `name`, `start_ts`, `end_ts`, `duration_ms`, `attributes`, and `children`. Spans serialize cleanly into JSON, the artifact store, and any downstream logging system.

---

## Attaching a tracer

```python
from persona_os import Runtime, RuntimeConfig, Tracer, MockAdapter, load_persona

spec = load_persona("support_agent.yaml")
tracer = Tracer()  # in-process recorder

runtime = Runtime(
    spec,
    MockAdapter(default="ok"),
    RuntimeConfig(tracer=tracer),
)
result = runtime.step("hello")

print(result.trace_id)              # uuid4 hex
print(result.timings)               # {'signals_ms': ..., 'compile_ms': ..., ...}
print(len(result.spans))            # > 0
for span in result.spans:
    print(span.name, span.duration_ms)
```

Without a tracer:

```python
runtime = Runtime(spec, MockAdapter(default="ok"))
result = runtime.step("hello")
assert result.trace_id is None
assert result.spans == []
assert result.timings["total_ms"] >= 0   # timings are always populated
```

`timings` is populated unconditionally so dashboards always have something to chart, even when full traces are off.

---

## Cost calculation

`CostCalculator` is a small, pluggable USD-per-1k-tokens table:

```python
from persona_os import CostCalculator, PricingEntry, DEFAULT_PRICING

calc = CostCalculator(DEFAULT_PRICING).with_override(
    "openai", "gpt-4o-mini",
    PricingEntry(input_per_1k=0.00015, output_per_1k=0.00060),
)
```

Adapters call the calculator after each generation and put the result on `AdapterResponse.cost_usd`. The runtime forwards this onto `RuntimeResult.cost_usd` without inventing data — if an adapter doesn't know the cost, the result is `None`.

`DEFAULT_PRICING` ships with sensible OpenAI/Anthropic defaults plus a free `mock` model entry so tests are deterministic.

To add a new model:

```python
calc.register("openai", "my-finetune", PricingEntry(0.001, 0.003))
```

---

## Structured spans in `RuntimeResult`

```python
result = runtime.step("hello")

# spans is a tree
root = result.spans[0]
assert root.name == "runtime.step"
print(root.attributes["persona"])
print([child.name for child in root.children])
```

Span attributes commonly populated by the runtime:

| Span | Attributes |
| --- | --- |
| `runtime.step` | `persona`, `persona_version`, `total_ms`, `drift_findings` |
| `runtime.infer_signals` | `signals` |
| `runtime.compile` | `active_modes`, `active_state`, `active_rule_ids` |
| `runtime.generate` | `model`, `provider`, `adapter_latency_ms`, `cost_usd`, `usage` |
| `runtime.drift` | `findings`, `overall_score` |
| `runtime.repair` | `policy`, `replaced` |

---

## OpenTelemetry bridge (optional)

The default `Tracer` is in-process and zero-dependency. If you want to mirror spans into OpenTelemetry, install the optional extra:

```bash
pip install "persona-os[otel]"
```

Then wrap your tracer:

```python
from persona_os import Tracer

tracer = Tracer()
# in-process spans are still on result.spans
# Mirroring to OTel: subclass Tracer and forward span() into your OTel span context.
```

The bridge is intentionally thin — Persona OS does not couple itself to a specific OpenTelemetry version. If you don't install the extra, the in-process tracer works exactly the same.

---

## What the runtime guarantees

- `timings` is always populated (no-op tracer still measures stage durations).
- `trace_id` is set if and only if you attached a real `Tracer`.
- `cost_usd` and `latency_ms` come straight from the adapter — if the adapter doesn't know, the field is `None`.
- Adding a tracer never changes the *result* of a turn, only what is recorded about it.
