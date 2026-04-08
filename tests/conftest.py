"""Shared fixtures."""
from __future__ import annotations

from pathlib import Path

import pytest

from persona_os import MockAdapter, load_persona
from persona_os.spec.models import (
    BehaviorRule,
    Identity,
    Metadata,
    Mode,
    PersonaSpec,
    Policy,
    RuleScope,
    RuleSeverity,
    StateMachine,
    StateTransition,
    Style,
)

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "personas"


@pytest.fixture
def support_persona_path() -> Path:
    return EXAMPLES / "support_agent.yaml"


@pytest.fixture
def support_persona() -> PersonaSpec:
    return load_persona(EXAMPLES / "support_agent.yaml")


@pytest.fixture
def expert_persona() -> PersonaSpec:
    return load_persona(EXAMPLES / "expert_dev.yaml")


@pytest.fixture
def mock_adapter() -> MockAdapter:
    return MockAdapter(default="OK")


@pytest.fixture
def minimal_spec() -> PersonaSpec:
    return PersonaSpec(
        metadata=Metadata(name="t", version="0.1.0"),
        identity=Identity(role="tester"),
        style=Style(forbidden_phrases=["lol"], verbosity="terse"),
        rules=[
            BehaviorRule(id="r1", instruction="be helpful", scope=RuleScope.GENERAL),
            BehaviorRule(
                id="r2",
                instruction="use bullets",
                scope=RuleScope.STRUCTURE,
                when=["expert_mode"],
            ),
        ],
        policies=[
            Policy(
                id="p1",
                description="no slurs",
                forbidden=["slur"],
                severity=RuleSeverity.CRITICAL,
            )
        ],
        modes=[
            Mode(
                name="calm",
                activate_when=["user_angry"],
                rules=[
                    BehaviorRule(
                        id="cm1",
                        instruction="acknowledge first",
                        scope=RuleScope.EMPATHY,
                    )
                ],
            )
        ],
        state=StateMachine(
            initial="triage",
            states=["triage", "resolved"],
            transitions=[StateTransition(from_state="triage", to_state="resolved", on="resolved")],
        ),
    )
