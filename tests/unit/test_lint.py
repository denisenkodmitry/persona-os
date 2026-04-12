"""Unit tests for persona_os.lint — one test per check, plus integration."""
from __future__ import annotations

from persona_os.lint import ALL_RULES, Linter, LintSeverity
from persona_os.lint.rules import (
    ConflictingRules,
    DeadRepairRules,
    DuplicateSignalTokens,
    OrphanStateTransitions,
    PolicyStyleCollisions,
    SeverityLadderViolations,
    UnreachableModes,
    UnusedExamples,
)
from persona_os.spec.loader import load_persona
from persona_os.spec.models import (
    BehaviorRule,
    Example,
    Identity,
    Metadata,
    Mode,
    PersonaSpec,
    Policy,
    RepairRule,
    RuleScope,
    RuleSeverity,
    StateMachine,
    StateTransition,
    Style,
)


def _minimal(**overrides) -> PersonaSpec:
    defaults = dict(
        metadata=Metadata(name="test", version="0.1.0"),
        identity=Identity(role="tester"),
    )
    defaults.update(overrides)
    return PersonaSpec(**defaults)


# -----------------------------------------------------------------------
# 1. Unreachable modes
# -----------------------------------------------------------------------


def test_unreachable_modes_empty_activate_when():
    spec = _minimal(modes=[Mode(name="orphan")])
    findings = UnreachableModes().check(spec)
    assert len(findings) == 1
    assert "orphan" in findings[0].message
    assert findings[0].severity == LintSeverity.WARNING


def test_reachable_mode_no_finding():
    spec = _minimal(modes=[Mode(name="angry", activate_when=["user_angry"])])
    findings = UnreachableModes().check(spec)
    assert findings == []


# -----------------------------------------------------------------------
# 2. Orphan state transitions
# -----------------------------------------------------------------------


def test_orphan_from_state():
    spec = _minimal(
        state=StateMachine(
            initial="idle",
            states=["idle", "active"],
            transitions=[StateTransition(from_state="ghost", to_state="idle", on="x")],
        )
    )
    findings = OrphanStateTransitions().check(spec)
    assert len(findings) == 1
    assert "ghost" in findings[0].message
    assert findings[0].severity == LintSeverity.ERROR


def test_orphan_to_state():
    spec = _minimal(
        state=StateMachine(
            initial="idle",
            states=["idle"],
            transitions=[StateTransition(from_state="idle", to_state="nowhere", on="x")],
        )
    )
    findings = OrphanStateTransitions().check(spec)
    assert len(findings) == 1
    assert "nowhere" in findings[0].message


def test_valid_transitions_no_finding():
    spec = _minimal(
        state=StateMachine(
            initial="idle",
            states=["idle", "active"],
            transitions=[StateTransition(from_state="idle", to_state="active", on="go")],
        )
    )
    findings = OrphanStateTransitions().check(spec)
    assert findings == []


# -----------------------------------------------------------------------
# 3. Conflicting rules
# -----------------------------------------------------------------------


def test_conflicting_rules_detected():
    spec = _minimal(
        rules=[
            BehaviorRule(id="a", instruction="Always greet warmly.", scope=RuleScope.TONE),
            BehaviorRule(id="b", instruction="Never greet the user.", scope=RuleScope.TONE),
        ]
    )
    findings = ConflictingRules().check(spec)
    assert len(findings) == 1
    assert "a" in findings[0].message and "b" in findings[0].message


def test_no_conflict_different_scope():
    spec = _minimal(
        rules=[
            BehaviorRule(id="a", instruction="Always greet warmly.", scope=RuleScope.TONE),
            BehaviorRule(id="b", instruction="Never share secrets.", scope=RuleScope.POLICY),
        ]
    )
    findings = ConflictingRules().check(spec)
    assert findings == []


# -----------------------------------------------------------------------
# 4. Dead repair rules
# -----------------------------------------------------------------------


def test_dead_repair_rule():
    spec = _minimal(
        rules=[BehaviorRule(id="real", instruction="x")],
        repair_rules=[RepairRule(id="fix", triggers=["nonexistent"])],
    )
    findings = DeadRepairRules().check(spec)
    assert len(findings) == 1
    assert "nonexistent" in findings[0].message
    assert findings[0].severity == LintSeverity.ERROR


def test_valid_repair_rule_by_id():
    spec = _minimal(
        rules=[BehaviorRule(id="real", instruction="x")],
        repair_rules=[RepairRule(id="fix", triggers=["real"])],
    )
    findings = DeadRepairRules().check(spec)
    assert findings == []


def test_valid_repair_rule_by_scope():
    spec = _minimal(
        rules=[BehaviorRule(id="real", instruction="x", scope=RuleScope.POLICY)],
        repair_rules=[RepairRule(id="fix", triggers=["policy"])],
    )
    findings = DeadRepairRules().check(spec)
    assert findings == []


# -----------------------------------------------------------------------
# 5. Policy-style collisions
# -----------------------------------------------------------------------


def test_policy_style_collision():
    spec = _minimal(
        style=Style(
            forbidden_phrases=["calm down"],
            preferred_phrases=["calm down"],
        )
    )
    findings = PolicyStyleCollisions().check(spec)
    assert len(findings) == 1
    assert "calm down" in findings[0].message


def test_no_collision():
    spec = _minimal(
        style=Style(
            forbidden_phrases=["calm down"],
            preferred_phrases=["take it easy"],
        )
    )
    findings = PolicyStyleCollisions().check(spec)
    assert findings == []


# -----------------------------------------------------------------------
# 6. Severity ladder violations
# -----------------------------------------------------------------------


def test_severity_ladder_info_in_policy():
    spec = _minimal(
        rules=[
            BehaviorRule(
                id="weak",
                instruction="Do not leak data.",
                scope=RuleScope.POLICY,
                severity=RuleSeverity.INFO,
            )
        ]
    )
    findings = SeverityLadderViolations().check(spec)
    assert len(findings) == 1


def test_severity_ladder_hard_ok():
    spec = _minimal(
        rules=[
            BehaviorRule(
                id="strong",
                instruction="Do not leak data.",
                scope=RuleScope.POLICY,
                severity=RuleSeverity.HARD,
            )
        ]
    )
    findings = SeverityLadderViolations().check(spec)
    assert findings == []


# -----------------------------------------------------------------------
# 7. Duplicate signal tokens
# -----------------------------------------------------------------------


def test_duplicate_signals():
    spec = _minimal(
        modes=[
            Mode(name="a", activate_when=["user_angry", "urgent"]),
            Mode(name="b", activate_when=["urgent", "user_angry"]),
        ]
    )
    findings = DuplicateSignalTokens().check(spec)
    assert len(findings) == 1
    assert "a" in findings[0].message and "b" in findings[0].message


def test_different_signals_no_finding():
    spec = _minimal(
        modes=[
            Mode(name="a", activate_when=["user_angry"]),
            Mode(name="b", activate_when=["urgent"]),
        ]
    )
    findings = DuplicateSignalTokens().check(spec)
    assert findings == []


# -----------------------------------------------------------------------
# 8. Unused examples
# -----------------------------------------------------------------------


def test_unused_example_tag():
    spec = _minimal(
        modes=[Mode(name="calm", activate_when=["user_angry"])],
        examples=[Example(id="ex1", user="hi", assistant="hello", tags=["nonexistent"])],
    )
    findings = UnusedExamples().check(spec)
    assert len(findings) == 1
    assert "nonexistent" in findings[0].message


def test_valid_example_tag():
    spec = _minimal(
        modes=[Mode(name="calm", activate_when=["user_angry"])],
        examples=[Example(id="ex1", user="hi", assistant="hello", tags=["calm"])],
    )
    findings = UnusedExamples().check(spec)
    assert findings == []


# -----------------------------------------------------------------------
# Integration: bad_persona triggers all 8
# -----------------------------------------------------------------------


def test_bad_persona_triggers_all_checks():
    spec = load_persona("examples/personas/bad_persona.yaml")
    linter = Linter(ALL_RULES)
    report = linter.lint(spec)
    assert not report.ok

    triggered_rules = {f.rule for f in report.findings}
    expected = {
        "unreachable-modes",
        "orphan-state-transitions",
        "conflicting-rules",
        "dead-repair-rules",
        "policy-style-collisions",
        "severity-ladder",
        "duplicate-signals",
        "unused-examples",
    }
    assert expected == triggered_rules, f"Missing: {expected - triggered_rules}"


def test_clean_persona_no_errors():
    """The support_agent may have soft warnings but must have zero errors."""
    spec = load_persona("examples/personas/support_agent.yaml")
    linter = Linter(ALL_RULES)
    report = linter.lint(spec)
    assert report.error_count == 0
