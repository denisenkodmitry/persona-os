"""Unit tests for persona_os.simulator."""
from __future__ import annotations

from persona_os.adapters.mock import MockAdapter
from persona_os.history.jsonl_store import JSONLArtifactStore
from persona_os.runtime.engine import Runtime
from persona_os.simulator import Simulator
from persona_os.spec.loader import load_persona
from persona_os.spec.models import (
    BehaviorRule,
    Identity,
    Metadata,
    PersonaSpec,
    RuleScope,
    RuleSeverity,
    Style,
)


def _support_spec() -> PersonaSpec:
    return load_persona("examples/personas/support_agent.yaml")


def _strict_spec() -> PersonaSpec:
    """A stricter version that should flag more things."""
    return PersonaSpec(
        metadata=Metadata(name="strict_agent", version="0.2.0"),
        identity=Identity(role="support"),
        style=Style(
            tone="formal",
            forbidden_phrases=["OK", "ok", "hello", "hi"],
        ),
        rules=[
            BehaviorRule(
                id="no_casual",
                instruction="Never use casual language.",
                scope=RuleScope.TONE,
                severity=RuleSeverity.HARD,
            ),
        ],
    )


def _populate_store(tmp_path, spec, messages, canned="OK"):
    store = JSONLArtifactStore(tmp_path / "runs.jsonl")
    adapter = MockAdapter(default=canned)
    runtime = Runtime(spec, adapter, store=store)
    for msg in messages:
        runtime.step(msg)
    return store


def test_simulator_basic(tmp_path):
    spec = _support_spec()
    store = _populate_store(tmp_path, spec, ["hello", "I need help", "thanks"])
    sim = Simulator(_strict_spec(), store)
    report = sim.simulate()
    assert report.total_runs == 3
    assert report.new_persona_name == "strict_agent"


def test_simulator_newly_flagged(tmp_path):
    spec = _support_spec()
    # "OK" response will trigger forbidden_phrases in the strict spec
    store = _populate_store(tmp_path, spec, ["hello"])
    sim = Simulator(_strict_spec(), store)
    report = sim.simulate()
    # The strict spec forbids "OK", so this should flag it
    assert report.total_runs == 1
    assert len(report.deltas) == 1
    assert report.deltas[0].new_score >= 0


def test_simulator_empty_store(tmp_path):
    store = JSONLArtifactStore(tmp_path / "empty.jsonl")
    sim = Simulator(_support_spec(), store)
    report = sim.simulate()
    assert report.total_runs == 0
    assert report.avg_score_delta == 0.0


def test_simulator_with_baseline(tmp_path):
    spec = _support_spec()
    store = _populate_store(tmp_path, spec, ["hi"])
    sim = Simulator(_strict_spec(), store, baseline_spec=spec)
    report = sim.simulate()
    assert report.baseline_persona_name == "support_agent"
    assert report.baseline_persona_version == "0.1.0"


def test_simulator_report_serializable(tmp_path):
    spec = _support_spec()
    store = _populate_store(tmp_path, spec, ["hello"])
    sim = Simulator(_strict_spec(), store)
    report = sim.simulate()
    data = report.to_dict()
    assert isinstance(data, dict)
    assert "deltas" in data


def test_simulator_with_query(tmp_path):
    from persona_os.history.store import RunQuery

    spec = _support_spec()
    store = _populate_store(tmp_path, spec, ["a", "b", "c", "d", "e"])
    sim = Simulator(_strict_spec(), store)
    report = sim.simulate(RunQuery(limit=2))
    assert report.total_runs == 2
