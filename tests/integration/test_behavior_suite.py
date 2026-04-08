"""Integration test: run the example behavior suite against the example persona."""
from __future__ import annotations

from pathlib import Path

from persona_os import load_persona
from persona_os.adapters.mock import MockAdapter
from persona_os.testing.framework import BehaviorTestRunner, load_suite

EX = Path(__file__).resolve().parents[2] / "examples" / "personas"


def test_behavior_suite_runs():
    spec = load_persona(EX / "support_agent.yaml")
    suite = load_suite(EX / "support_tests.yaml")
    adapter = MockAdapter(
        responder=lambda req: (
            "I'm so sorry you're going through this. I understand how frustrating this is and "
            "I appreciate your patience. Let me look into your account right now."
        )
    )
    runner = BehaviorTestRunner(spec, adapter)
    results = runner.run(suite)
    assert len(results) == len(suite.tests)
    # at least the empathy test should pass with the empathic canned response
    assert any(r.passed for r in results)
