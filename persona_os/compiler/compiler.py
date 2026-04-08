"""The Compiler turns a PersonaSpec + context into a CompiledPersona.

The pipeline is intentionally split into named stages so that each stage
can be reasoned about, swapped, and tested independently:

    1. resolve     — start from a validated PersonaSpec
    2. activate    — pick which modes apply for this turn
    3. transition  — advance the state machine if relevant
    4. select      — choose the rules that apply now
    5. render      — produce the final system instruction
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from persona_os.compiler.activation import activate_modes, evaluate_state
from persona_os.compiler.rendering import render_instructions
from persona_os.spec.models import (
    BehaviorRule,
    Mode,
    PersonaSpec,
    Style,
)


@dataclass
class CompileContext:
    """Inputs to the compiler beyond the spec itself.

    ``signals`` are arbitrary lowercase tokens describing the situation,
    e.g. ``["user_angry", "expert_mode", "long_thread"]``. Modes and state
    transitions match against these.
    """

    signals: list[str] = field(default_factory=list)
    state: str | None = None
    history_length: int = 0
    extras: dict[str, Any] = field(default_factory=dict)


class CompiledPersona(BaseModel):
    """The result of compiling a PersonaSpec for one turn.

    Includes the rendered system instruction, the active modes and rules,
    and a structured explanation of why each was active. This is the
    inspectable artifact that downstream tools (drift, repair, tests, diff)
    consume.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    persona_name: str
    persona_version: str
    system_instruction: str
    active_mode_names: list[str] = Field(default_factory=list)
    active_rule_ids: list[str] = Field(default_factory=list)
    active_state: str | None = None
    state_explanations: list[str] = Field(default_factory=list)
    activation_log: list[dict[str, Any]] = Field(default_factory=list)
    signals: list[str] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _merge_style(base: Style, override: Style | None) -> Style:
    if override is None:
        return base
    merged = base.model_dump()
    for k, v in override.model_dump(exclude_unset=True).items():
        if isinstance(v, list) and v:
            merged[k] = list(set(merged.get(k, []) + v))
        elif v is not None:
            merged[k] = v
    return Style.model_validate(merged)


def _select_rules(spec: PersonaSpec, active_modes: list[Mode], state_name: str | None) -> list[BehaviorRule]:
    """Select rules that apply for this turn.

    A rule applies if any of its ``when`` entries matches the current
    state, an active mode name, or 'always'. Rules with no ``when`` are
    always active. Rules from active modes are appended.
    """
    selected: list[BehaviorRule] = []
    active_mode_names = {m.name for m in active_modes}
    context_tokens = active_mode_names | ({state_name} if state_name else set())
    for r in spec.rules:
        if not r.when:
            selected.append(r)
            continue
        for w in r.when:
            wl = w.strip().lower()
            if wl in ("always", "*"):
                selected.append(r)
                break
            if wl in {t.lower() for t in context_tokens}:
                selected.append(r)
                break
    for m in active_modes:
        selected.extend(m.rules)
    return selected


class Compiler:
    """Stateless compiler. Reusable across turns and personas."""

    def compile(self, spec: PersonaSpec, ctx: CompileContext | None = None) -> CompiledPersona:
        ctx = ctx or CompileContext()

        # Stage 1: activate modes
        active_modes, decisions = activate_modes(spec, ctx.signals)

        # Stage 2: state transition
        new_state, state_explanations = evaluate_state(spec.state, ctx.state, ctx.signals)

        # Stage 3: select rules
        rules = _select_rules(spec, active_modes, new_state)

        # Stage 4: merge style overrides from active modes
        style = spec.style
        for m in active_modes:
            style = _merge_style(style, m.style_overrides)

        # Stage 5: render
        instruction = render_instructions(
            identity=spec.identity,
            style=style,
            emotional=spec.emotional,
            rules=rules,
            policies=spec.policies,
            active_modes=active_modes,
            state_name=new_state,
        )

        return CompiledPersona(
            persona_name=spec.metadata.name,
            persona_version=spec.metadata.version,
            system_instruction=instruction,
            active_mode_names=[m.name for m in active_modes],
            active_rule_ids=[r.id for r in rules],
            active_state=new_state,
            state_explanations=state_explanations,
            activation_log=[d.__dict__ for d in decisions],
            signals=list(ctx.signals),
        )
