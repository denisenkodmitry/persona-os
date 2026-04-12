"""End-to-end runtime integration tests."""
from __future__ import annotations

from persona_os.adapters.mock import MockAdapter
from persona_os.observability.cost import CostCalculator
from persona_os.observability.tracing import Tracer
from persona_os.repair.repair import RepairPolicy
from persona_os.runtime.engine import Runtime, RuntimeConfig


def test_runtime_step_returns_compiled_and_drift(support_persona):
    adapter = MockAdapter(default="I'm sorry to hear that. I understand and want to help.")
    runtime = Runtime(support_persona, adapter)
    result = runtime.step("This is the THIRD time I've been billed wrongly!")
    assert result.text
    assert result.compiled is not None
    assert result.drift is not None
    # angry user signal should activate de_escalation mode
    assert "de_escalation" in result.compiled.active_mode_names


def test_runtime_drift_triggers_advisory_repair(support_persona):
    adapter = MockAdapter(default="that's not my problem")
    runtime = Runtime(
        support_persona,
        adapter,
        RuntimeConfig(repair=RepairPolicy.ADVISORY),
    )
    result = runtime.step("hey can you help")
    assert result.drift is not None
    assert result.drift.has_violations()
    assert result.repair is not None
    assert result.repair.advisory


def test_runtime_regenerate_repair(support_persona):
    responses = ["that's not my problem", "I'm sorry, let me help you with that."]
    adapter = MockAdapter(responses=responses)
    runtime = Runtime(
        support_persona,
        adapter,
        RuntimeConfig(repair=RepairPolicy.REGENERATE),
    )
    result = runtime.step("hi I need help")
    assert result.repair is not None
    assert result.repair.replaced_text is not None
    assert "sorry" in result.text.lower()


def test_history_persists_across_steps(support_persona):
    adapter = MockAdapter(responses=["First reply.", "Second reply."])
    runtime = Runtime(support_persona, adapter)
    runtime.step("hello")
    runtime.step("another question")
    # 2 user + 2 assistant messages
    assert len(runtime.history) == 4


def test_reset_clears_history_and_state(support_persona):
    adapter = MockAdapter(default="ok")
    runtime = Runtime(support_persona, adapter)
    runtime.step("hello")
    runtime.reset()
    assert runtime.history == []
    assert runtime.state == support_persona.state.initial


# ---------------------------------------------------------------------------
# Observability
# ---------------------------------------------------------------------------


def test_runtime_populates_timings_without_tracer(support_persona):
    adapter = MockAdapter(default="ok")
    runtime = Runtime(support_persona, adapter)
    result = runtime.step("hello")
    assert "total_ms" in result.timings
    assert result.timings["total_ms"] >= 0.0
    assert "compile_ms" in result.timings
    assert "generate_ms" in result.timings
    # No tracer means no spans recorded and no trace_id.
    assert result.spans == []
    assert result.trace_id is None


def test_runtime_emits_span_tree_with_tracer(support_persona):
    adapter = MockAdapter(default="ok")
    tracer = Tracer()
    runtime = Runtime(
        support_persona,
        adapter,
        RuntimeConfig(tracer=tracer),
    )
    result = runtime.step("hello")
    assert result.trace_id == tracer.trace_id
    assert len(result.spans) == 1
    root = result.spans[0]
    assert root.name == "runtime.step"
    child_names = {c.name for c in root.children}
    assert {"runtime.infer_signals", "runtime.compile", "runtime.generate"} <= child_names


def test_runtime_reports_adapter_cost_and_latency(support_persona):
    calc = CostCalculator().with_override(
        "mock", "mock", prompt_usd_per_1k=1.0, completion_usd_per_1k=2.0
    )
    adapter = MockAdapter(default="one two three four five", cost_calculator=calc)
    runtime = Runtime(support_persona, adapter)
    result = runtime.step("hello world")
    assert result.cost_usd is not None
    assert result.cost_usd > 0.0
    assert result.latency_ms is not None
    assert result.latency_ms >= 0.0


def test_runtime_passes_trace_id_to_adapter(support_persona):
    adapter = MockAdapter(default="ok")
    tracer = Tracer()
    runtime = Runtime(
        support_persona,
        adapter,
        RuntimeConfig(tracer=tracer),
    )
    runtime.step("hello")
    assert adapter.last_request is not None
    assert adapter.last_request.trace_id == tracer.trace_id
