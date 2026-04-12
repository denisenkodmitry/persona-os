"""Pydantic domain models for the persona spec.

The persona spec is the source of truth for an agent's behavior. It is
designed to be human-readable in YAML, but strongly typed in Python.

Top-level concept:

    PersonaSpec
      ├── metadata        — name, version, description, tags
      ├── identity        — role, mission, audience
      ├── style           — tone, voice, formality, language
      ├── emotional       — empathy, calmness, assertiveness
      ├── rules           — behavior rules with scope and severity
      ├── policies        — hard constraints and forbidden topics
      ├── repair_rules    — what to do when a rule is violated
      ├── modes           — context-activated behavior overlays
      ├── state           — stateful behavior across turns
      ├── examples        — gold examples used by tests and judge
      ├── multi_agent     — role in a multi-agent system
      └── extends         — inheritance pointer (resolved by loader)
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class RuleSeverity(str, Enum):
    """How strongly a rule is enforced."""

    INFO = "info"
    SOFT = "soft"
    HARD = "hard"
    CRITICAL = "critical"


class RuleScope(str, Enum):
    """Which behavioral dimension a rule speaks to."""

    ROLE = "role"
    TONE = "tone"
    STYLE = "style"
    EMPATHY = "empathy"
    VERBOSITY = "verbosity"
    STRUCTURE = "structure"
    POLICY = "policy"
    KNOWLEDGE = "knowledge"
    SAFETY = "safety"
    GENERAL = "general"


class RepairStrategy(str, Enum):
    """What to do when a violation is detected."""

    NONE = "none"
    ADVISORY = "advisory"
    NEXT_TURN = "next_turn"
    REGENERATE = "regenerate"


# ---------------------------------------------------------------------------
# Sub-models
# ---------------------------------------------------------------------------


class _Frozen(BaseModel):
    """Base model with strict config used across the spec."""

    model_config = ConfigDict(extra="forbid", frozen=False, populate_by_name=True)


class Metadata(_Frozen):
    name: str
    version: str = "0.1.0"
    description: str | None = None
    tags: list[str] = Field(default_factory=list)


class Identity(_Frozen):
    role: str
    mission: str | None = None
    audience: str | None = None
    expertise: list[str] = Field(default_factory=list)


class Style(_Frozen):
    tone: str | None = None
    voice: str | None = None
    formality: Literal["casual", "neutral", "formal"] | None = None
    language: str | None = None
    verbosity: Literal["terse", "balanced", "detailed"] = "balanced"
    forbidden_phrases: list[str] = Field(default_factory=list)
    preferred_phrases: list[str] = Field(default_factory=list)


class EmotionalModel(_Frozen):
    empathy: float = Field(default=0.5, ge=0.0, le=1.0)
    calmness: float = Field(default=0.5, ge=0.0, le=1.0)
    assertiveness: float = Field(default=0.5, ge=0.0, le=1.0)
    warmth: float = Field(default=0.5, ge=0.0, le=1.0)


class BehaviorRule(_Frozen):
    """A single behavior rule.

    A rule has an id, a human-readable instruction, a scope (which dimension
    it speaks to), a severity, and optional activation conditions.
    """

    id: str
    instruction: str
    scope: RuleScope = RuleScope.GENERAL
    severity: RuleSeverity = RuleSeverity.SOFT
    when: list[str] = Field(default_factory=list, description="Activation conditions (mode names, state names, or 'always').")
    rationale: str | None = None


class Policy(_Frozen):
    """Hard constraints and forbidden topics."""

    id: str
    description: str
    forbidden: list[str] = Field(default_factory=list)
    required: list[str] = Field(default_factory=list)
    severity: RuleSeverity = RuleSeverity.HARD


class RepairRule(_Frozen):
    """What to do when a violation is detected."""

    id: str
    triggers: list[str] = Field(default_factory=list, description="Rule ids or scope names")
    strategy: RepairStrategy = RepairStrategy.ADVISORY
    instruction: str | None = None


class Mode(_Frozen):
    """A context-activated behavior overlay.

    Modes are activated by the runtime based on context signals (user
    sentiment, escalation, expertise, etc). When active, they layer
    additional rules and style overrides on top of the base spec.
    """

    name: str
    description: str | None = None
    activate_when: list[str] = Field(default_factory=list)
    rules: list[BehaviorRule] = Field(default_factory=list)
    style_overrides: Style | None = None


class StateTransition(_Frozen):
    from_state: str
    to_state: str
    on: str = Field(description="Trigger condition or signal name")
    instruction: str | None = None


class StateMachine(_Frozen):
    """Stateful behavior across turns."""

    initial: str
    states: list[str]
    transitions: list[StateTransition] = Field(default_factory=list)

    @field_validator("states")
    @classmethod
    def _states_nonempty(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("StateMachine.states must not be empty")
        return v


class Example(_Frozen):
    """A gold example used by tests and the judge."""

    id: str
    user: str
    assistant: str
    notes: str | None = None
    tags: list[str] = Field(default_factory=list)


class MultiAgentInfo(_Frozen):
    """How this persona participates in a multi-agent system."""

    role: str | None = None
    handoff_to: list[str] = Field(default_factory=list)
    handoff_from: list[str] = Field(default_factory=list)
    transition_instruction: str | None = None
    shared_brand_core: str | None = None


# ---------------------------------------------------------------------------
# Top-level PersonaSpec
# ---------------------------------------------------------------------------


class PersonaSpec(_Frozen):
    """Top-level persona specification.

    A `PersonaSpec` is the source of truth for an agent's behavior. The
    runtime compiles it into instructions at every turn based on context,
    history, and active mode/state.
    """

    metadata: Metadata
    extends: str | None = Field(default=None, description="Path or name of a parent spec to inherit from.")
    identity: Identity
    style: Style = Field(default_factory=Style)
    emotional: EmotionalModel = Field(default_factory=EmotionalModel)
    rules: list[BehaviorRule] = Field(default_factory=list)
    policies: list[Policy] = Field(default_factory=list)
    repair_rules: list[RepairRule] = Field(default_factory=list)
    modes: list[Mode] = Field(default_factory=list)
    state: StateMachine | None = None
    examples: list[Example] = Field(default_factory=list)
    multi_agent: MultiAgentInfo | None = None

    @field_validator("rules")
    @classmethod
    def _unique_rule_ids(cls, v: list[BehaviorRule]) -> list[BehaviorRule]:
        ids = [r.id for r in v]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate rule ids in PersonaSpec.rules")
        return v

    def rule_by_id(self, rule_id: str) -> BehaviorRule | None:
        for r in self.rules:
            if r.id == rule_id:
                return r
        return None

    def mode_by_name(self, name: str) -> Mode | None:
        for m in self.modes:
            if m.name == name:
                return m
        return None

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json", exclude_none=True)
