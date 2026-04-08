"""Persona spec layer — Pydantic domain models and YAML loader."""
from persona_os.spec.loader import dump_persona, load_persona, load_persona_from_string
from persona_os.spec.models import (
    BehaviorRule,
    EmotionalModel,
    Example,
    Identity,
    Mode,
    MultiAgentInfo,
    PersonaSpec,
    Policy,
    RepairRule,
    RuleScope,
    RuleSeverity,
    StateMachine,
    StateTransition,
    Style,
)

__all__ = [
    "BehaviorRule",
    "EmotionalModel",
    "Example",
    "Identity",
    "Mode",
    "MultiAgentInfo",
    "PersonaSpec",
    "Policy",
    "RepairRule",
    "RuleScope",
    "RuleSeverity",
    "StateMachine",
    "StateTransition",
    "Style",
    "dump_persona",
    "load_persona",
    "load_persona_from_string",
]
