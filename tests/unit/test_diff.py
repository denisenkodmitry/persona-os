"""Tests for the semantic diff engine."""
from __future__ import annotations

from persona_os.diff.diff import DiffKind, diff_personas, summarize_diff
from persona_os.spec.models import (
    BehaviorRule,
    Identity,
    Metadata,
    PersonaSpec,
    RuleSeverity,
    Style,
)


def _make(rules):
    return PersonaSpec(
        metadata=Metadata(name="x", version="0.1.0"),
        identity=Identity(role="x"),
        style=Style(),
        rules=rules,
    )


def test_no_changes_returns_empty():
    a = _make([BehaviorRule(id="r1", instruction="a")])
    b = _make([BehaviorRule(id="r1", instruction="a")])
    diff = diff_personas(a, b)
    assert diff.entries == []


def test_added_rule():
    a = _make([BehaviorRule(id="r1", instruction="a")])
    b = _make([BehaviorRule(id="r1", instruction="a"), BehaviorRule(id="r2", instruction="b")])
    diff = diff_personas(a, b)
    assert len(diff.by_kind(DiffKind.ADDED)) == 1


def test_removed_rule():
    a = _make([BehaviorRule(id="r1", instruction="a"), BehaviorRule(id="r2", instruction="b")])
    b = _make([BehaviorRule(id="r1", instruction="a")])
    diff = diff_personas(a, b)
    assert len(diff.by_kind(DiffKind.REMOVED)) == 1


def test_changed_severity():
    a = _make([BehaviorRule(id="r1", instruction="a", severity=RuleSeverity.SOFT)])
    b = _make([BehaviorRule(id="r1", instruction="a", severity=RuleSeverity.HARD)])
    diff = diff_personas(a, b)
    changed = diff.by_kind(DiffKind.CHANGED)
    assert len(changed) == 1
    assert "severity" in changed[0].field_changes


def test_summary_renders():
    a = _make([BehaviorRule(id="r1", instruction="a")])
    b = _make([BehaviorRule(id="r1", instruction="b")])
    diff = diff_personas(a, b)
    text = summarize_diff(diff)
    assert "instruction" in text
