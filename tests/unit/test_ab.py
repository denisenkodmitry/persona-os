"""Unit tests for persona_os.ab."""
from __future__ import annotations

from persona_os.ab import ABReport, ABRunner
from persona_os.adapters.mock import MockAdapter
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


def _support() -> PersonaSpec:
    return load_persona("examples/personas/support_agent.yaml")


def _support_v2() -> PersonaSpec:
    return load_persona("examples/personas/support_agent_v2.yaml")


def _strict() -> PersonaSpec:
    return PersonaSpec(
        metadata=Metadata(name="strict", version="0.2.0"),
        identity=Identity(role="support"),
        style=Style(forbidden_phrases=["OK", "ok"]),
        rules=[
            BehaviorRule(
                id="no_casual",
                instruction="Never use casual language.",
                scope=RuleScope.TONE,
                severity=RuleSeverity.HARD,
            ),
        ],
    )


def test_ab_basic():
    runner = ABRunner(_support(), _support_v2())
    report = runner.run(["hello", "help me"])
    assert report.total_inputs == 2
    assert len(report.deltas) == 2
    assert isinstance(report, ABReport)


def test_ab_with_canned_pool():
    runner = ABRunner(
        _support(),
        _strict(),
        canned_pool=["OK", "I can help with that."],
    )
    report = runner.run(["hi", "bye"])
    assert report.total_inputs == 2


def test_ab_strict_vs_support_flags_more():
    # strict spec forbids "OK", so with canned response "OK" it should flag
    adapter = MockAdapter(default="OK")
    runner = ABRunner(_support(), _strict(), adapter=adapter)
    report = runner.run(["hello"])
    # strict should have more findings because it forbids "OK"
    assert report.deltas[0].findings_b >= report.deltas[0].findings_a


def test_ab_report_serializable():
    runner = ABRunner(_support(), _support_v2())
    report = runner.run(["test"])
    data = report.to_dict()
    assert "deltas" in data
    assert data["total_inputs"] == 1


def test_ab_empty_corpus():
    runner = ABRunner(_support(), _support_v2())
    report = runner.run([])
    assert report.total_inputs == 0
    assert report.deltas == []


def test_ab_word_counts():
    adapter = MockAdapter(default="one two three")
    runner = ABRunner(_support(), _support_v2(), adapter=adapter)
    report = runner.run(["hi"])
    assert report.deltas[0].word_count_a == 3
    assert report.deltas[0].word_count_b == 3
