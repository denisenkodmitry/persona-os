"""Tests for the persona spec layer."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from persona_os.spec.loader import load_persona, load_persona_from_string
from persona_os.spec.models import (
    BehaviorRule,
    Identity,
    Metadata,
    PersonaSpec,
    RuleScope,
    RuleSeverity,
)


def test_load_yaml_persona(support_persona_path):
    spec = load_persona(support_persona_path)
    assert spec.metadata.name == "support_agent"
    assert spec.identity.role.startswith("customer support")
    assert any(r.id == "never_promise_refund" for r in spec.rules)
    assert spec.mode_by_name("de_escalation") is not None


def test_inheritance_merges_rules_by_id(tmp_path):
    parent = tmp_path / "parent.yaml"
    parent.write_text(
        """
metadata: {name: p, version: 0.1.0}
identity: {role: assistant}
rules:
  - {id: a, instruction: do A, scope: general, severity: soft}
  - {id: b, instruction: do B, scope: general, severity: soft}
"""
    )
    child = tmp_path / "child.yaml"
    child.write_text(
        """
extends: parent.yaml
metadata: {name: p, version: 0.2.0}
identity: {role: assistant}
rules:
  - {id: b, instruction: do B better, scope: general, severity: hard}
  - {id: c, instruction: do C, scope: general, severity: soft}
"""
    )
    spec = load_persona(child)
    by_id = {r.id: r for r in spec.rules}
    assert by_id["a"].instruction == "do A"
    assert by_id["b"].instruction == "do B better"
    assert by_id["b"].severity == RuleSeverity.HARD
    assert "c" in by_id


def test_duplicate_rule_ids_rejected():
    with pytest.raises(ValidationError):
        PersonaSpec(
            metadata=Metadata(name="t"),
            identity=Identity(role="x"),
            rules=[
                BehaviorRule(id="dup", instruction="a"),
                BehaviorRule(id="dup", instruction="b"),
            ],
        )


def test_load_from_string_rejects_extends():
    with pytest.raises(ValueError):
        load_persona_from_string("extends: foo.yaml\nmetadata: {name: x}\nidentity: {role: y}")


def test_extra_fields_forbidden():
    with pytest.raises(ValidationError):
        PersonaSpec(
            metadata=Metadata(name="t"),
            identity=Identity(role="x"),
            unknown_field="boom",  # type: ignore[arg-type]
        )


def test_rule_scope_enum_round_trip():
    r = BehaviorRule(id="x", instruction="i", scope=RuleScope.EMPATHY)
    assert r.scope is RuleScope.EMPATHY
