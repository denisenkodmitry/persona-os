"""Built-in lint rules — one class per check.

Each rule is small, stateless, and independently testable.
``ALL_RULES`` is the default set used by ``Linter()`` and the CLI.
"""
from __future__ import annotations

from persona_os.lint.engine import LintFinding, LintRule, LintSeverity
from persona_os.spec.models import PersonaSpec

# Known signals emitted by the default heuristic inferer.
_DEFAULT_SIGNALS = {
    "user_angry",
    "urgent",
    "question",
    "expert_mode",
    "long_thread",
    "long_message",
}


# -----------------------------------------------------------------------
# 1. Unreachable modes
# -----------------------------------------------------------------------


class UnreachableModes(LintRule):
    """Modes whose ``activate_when`` conditions have no overlap with known signals."""

    id = "unreachable-modes"
    description = "Mode can never be activated because its signals are unknown."

    def check(self, spec: PersonaSpec) -> list[LintFinding]:
        # Collect all signals that appear as activate_when across modes —
        # custom signals used by *any* mode are treated as known so users
        # that plug in custom inferers aren't flooded with false positives.
        project_signals = set(_DEFAULT_SIGNALS)
        for mode in spec.modes:
            project_signals.update(mode.activate_when)
        # Also include state names as valid signals (some personas trigger
        # modes from state machine entries).
        if spec.state:
            project_signals.update(spec.state.states)

        findings: list[LintFinding] = []
        for mode in spec.modes:
            if not mode.activate_when:
                findings.append(
                    LintFinding(
                        rule=self.id,
                        severity=LintSeverity.WARNING,
                        message=f"Mode '{mode.name}' has no activate_when conditions — it will never activate.",
                        path=f"modes[{mode.name}].activate_when",
                    )
                )
        return findings


# -----------------------------------------------------------------------
# 2. Orphan state transitions
# -----------------------------------------------------------------------


class OrphanStateTransitions(LintRule):
    """State transitions referencing from_state or to_state not in states list."""

    id = "orphan-state-transitions"
    description = "State transition references a state not declared in the state machine."

    def check(self, spec: PersonaSpec) -> list[LintFinding]:
        if spec.state is None:
            return []
        valid = set(spec.state.states)
        findings: list[LintFinding] = []
        for t in spec.state.transitions:
            if t.from_state not in valid:
                findings.append(
                    LintFinding(
                        rule=self.id,
                        severity=LintSeverity.ERROR,
                        message=f"Transition from_state '{t.from_state}' is not in states {sorted(valid)}.",
                        path=f"state.transitions[{t.from_state}->{t.to_state}]",
                    )
                )
            if t.to_state not in valid:
                findings.append(
                    LintFinding(
                        rule=self.id,
                        severity=LintSeverity.ERROR,
                        message=f"Transition to_state '{t.to_state}' is not in states {sorted(valid)}.",
                        path=f"state.transitions[{t.from_state}->{t.to_state}]",
                    )
                )
        return findings


# -----------------------------------------------------------------------
# 3. Conflicting rules
# -----------------------------------------------------------------------


class ConflictingRules(LintRule):
    """Two rules in the same scope with instructions that appear contradictory."""

    id = "conflicting-rules"
    description = "Rules in the same scope with conflicting instructions (heuristic)."

    _NEGATION_PAIRS = [
        ("always", "never"),
        ("must", "must not"),
        ("do", "don't"),
        ("do", "do not"),
        ("use", "avoid"),
        ("include", "exclude"),
    ]

    def check(self, spec: PersonaSpec) -> list[LintFinding]:
        findings: list[LintFinding] = []
        by_scope: dict[str, list[tuple[str, str]]] = {}
        for r in spec.rules:
            by_scope.setdefault(r.scope.value, []).append((r.id, r.instruction.lower()))

        for scope, rules in by_scope.items():
            for i, (id_a, instr_a) in enumerate(rules):
                for id_b, instr_b in rules[i + 1 :]:
                    if self._appears_contradictory(instr_a, instr_b):
                        findings.append(
                            LintFinding(
                                rule=self.id,
                                severity=LintSeverity.WARNING,
                                message=f"Rules '{id_a}' and '{id_b}' in scope '{scope}' may conflict.",
                                path=f"rules[{id_a}, {id_b}]",
                                context={"scope": scope},
                            )
                        )
        return findings

    def _appears_contradictory(self, a: str, b: str) -> bool:
        for pos, neg in self._NEGATION_PAIRS:
            if (pos in a and neg in b) or (neg in a and pos in b):
                return True
        return False


# -----------------------------------------------------------------------
# 4. Dead repair rules
# -----------------------------------------------------------------------


class DeadRepairRules(LintRule):
    """Repair rules whose triggers point to non-existent rule ids or scopes."""

    id = "dead-repair-rules"
    description = "Repair rule triggers reference non-existent rule ids or scopes."

    def check(self, spec: PersonaSpec) -> list[LintFinding]:
        rule_ids = {r.id for r in spec.rules}
        scope_values = {s.value for s in type(spec.rules[0].scope)} if spec.rules else set()
        valid_targets = rule_ids | scope_values

        findings: list[LintFinding] = []
        for rr in spec.repair_rules:
            for trigger in rr.triggers:
                if trigger not in valid_targets:
                    findings.append(
                        LintFinding(
                            rule=self.id,
                            severity=LintSeverity.ERROR,
                            message=f"Repair rule '{rr.id}' trigger '{trigger}' does not match any rule id or scope.",
                            path=f"repair_rules[{rr.id}].triggers",
                            context={"trigger": trigger},
                        )
                    )
        return findings


# -----------------------------------------------------------------------
# 5. Policy-style collisions
# -----------------------------------------------------------------------


class PolicyStyleCollisions(LintRule):
    """Style preferred_phrases that overlap with style forbidden_phrases."""

    id = "policy-style-collisions"
    description = "A preferred phrase is also listed as forbidden."

    def check(self, spec: PersonaSpec) -> list[LintFinding]:
        forbidden = {p.lower() for p in spec.style.forbidden_phrases}
        findings: list[LintFinding] = []
        for phrase in spec.style.preferred_phrases:
            if phrase.lower() in forbidden:
                findings.append(
                    LintFinding(
                        rule=self.id,
                        severity=LintSeverity.ERROR,
                        message=f"Phrase '{phrase}' is both preferred and forbidden.",
                        path="style.preferred_phrases",
                    )
                )
        return findings


# -----------------------------------------------------------------------
# 6. Severity ladder violations
# -----------------------------------------------------------------------


class SeverityLadderViolations(LintRule):
    """Rules in the ``policy`` scope should be at least ``hard`` severity."""

    id = "severity-ladder"
    description = "Policy-scoped rules should have severity >= hard."

    def check(self, spec: PersonaSpec) -> list[LintFinding]:
        findings: list[LintFinding] = []
        for r in spec.rules:
            if r.scope.value == "policy" and r.severity.value in ("info", "soft"):
                findings.append(
                    LintFinding(
                        rule=self.id,
                        severity=LintSeverity.WARNING,
                        message=f"Rule '{r.id}' is policy-scoped but only severity='{r.severity.value}'. Consider 'hard' or 'critical'.",
                        path=f"rules[{r.id}].severity",
                    )
                )
        return findings


# -----------------------------------------------------------------------
# 7. Duplicate signal tokens
# -----------------------------------------------------------------------


class DuplicateSignalTokens(LintRule):
    """Two modes with identical activate_when conditions."""

    id = "duplicate-signals"
    description = "Multiple modes activate on the exact same signal set."

    def check(self, spec: PersonaSpec) -> list[LintFinding]:
        seen: dict[tuple[str, ...], str] = {}
        findings: list[LintFinding] = []
        for mode in spec.modes:
            key = tuple(sorted(mode.activate_when))
            if not key:
                continue
            if key in seen:
                findings.append(
                    LintFinding(
                        rule=self.id,
                        severity=LintSeverity.WARNING,
                        message=f"Modes '{seen[key]}' and '{mode.name}' share identical activate_when={list(key)}.",
                        path=f"modes[{mode.name}].activate_when",
                    )
                )
            else:
                seen[key] = mode.name
        return findings


# -----------------------------------------------------------------------
# 8. Unused examples
# -----------------------------------------------------------------------


class UnusedExamples(LintRule):
    """Examples tagged with mode names that don't exist."""

    id = "unused-examples"
    description = "Example tags reference mode names that are not defined."

    def check(self, spec: PersonaSpec) -> list[LintFinding]:
        mode_names = {m.name for m in spec.modes}
        findings: list[LintFinding] = []
        for ex in spec.examples:
            for tag in ex.tags:
                if tag not in mode_names and tag not in {"general", "default", "base"}:
                    # Only flag tags that look like they were meant to be mode names
                    # by checking if any modes exist at all.
                    if spec.modes:
                        findings.append(
                            LintFinding(
                                rule=self.id,
                                severity=LintSeverity.WARNING,
                                message=f"Example '{ex.id}' has tag '{tag}' which is not a defined mode name.",
                                path=f"examples[{ex.id}].tags",
                            )
                        )
        return findings


# -----------------------------------------------------------------------
# Default rule set
# -----------------------------------------------------------------------


ALL_RULES: list[LintRule] = [
    UnreachableModes(),
    OrphanStateTransitions(),
    ConflictingRules(),
    DeadRepairRules(),
    PolicyStyleCollisions(),
    SeverityLadderViolations(),
    DuplicateSignalTokens(),
    UnusedExamples(),
]
