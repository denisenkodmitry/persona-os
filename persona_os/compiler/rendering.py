"""Render a CompiledPersona's resolved state into a system instruction string.

Rendering is the only place that produces text. The compiler decides
*what* goes in; rendering decides *how* it appears.
"""
from __future__ import annotations

from persona_os.spec.models import (
    BehaviorRule,
    EmotionalModel,
    Identity,
    Mode,
    Policy,
    Style,
)


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {x}" for x in items)


def render_identity(identity: Identity) -> str:
    parts = [f"You are {identity.role}."]
    if identity.mission:
        parts.append(f"Mission: {identity.mission}")
    if identity.audience:
        parts.append(f"Audience: {identity.audience}")
    if identity.expertise:
        parts.append(f"Expertise: {', '.join(identity.expertise)}")
    return " ".join(parts)


def render_style(style: Style) -> str:
    lines: list[str] = []
    if style.tone:
        lines.append(f"Tone: {style.tone}")
    if style.voice:
        lines.append(f"Voice: {style.voice}")
    if style.formality:
        lines.append(f"Formality: {style.formality}")
    lines.append(f"Verbosity: {style.verbosity}")
    if style.preferred_phrases:
        lines.append(f"Prefer phrases: {', '.join(style.preferred_phrases)}")
    if style.forbidden_phrases:
        lines.append(f"Avoid phrases: {', '.join(style.forbidden_phrases)}")
    return "\n".join(lines)


def render_emotional(em: EmotionalModel) -> str:
    return (
        f"Emotional calibration — empathy={em.empathy:.2f}, calmness={em.calmness:.2f}, "
        f"assertiveness={em.assertiveness:.2f}, warmth={em.warmth:.2f}."
    )


def render_rules(rules: list[BehaviorRule]) -> str:
    if not rules:
        return ""
    lines = ["Behavior rules:"]
    for r in rules:
        marker = {"info": "·", "soft": "-", "hard": "*", "critical": "!"}.get(r.severity.value, "-")
        lines.append(f"  {marker} [{r.id}] ({r.scope.value}) {r.instruction}")
    return "\n".join(lines)


def render_policies(policies: list[Policy]) -> str:
    if not policies:
        return ""
    lines = ["Policies (must comply):"]
    for p in policies:
        lines.append(f"  * [{p.id}] {p.description}")
        if p.forbidden:
            lines.append(f"      forbidden: {', '.join(p.forbidden)}")
        if p.required:
            lines.append(f"      required: {', '.join(p.required)}")
    return "\n".join(lines)


def render_modes(active: list[Mode]) -> str:
    if not active:
        return ""
    lines = [f"Active modes: {', '.join(m.name for m in active)}"]
    for m in active:
        if m.description:
            lines.append(f"  {m.name}: {m.description}")
    return "\n".join(lines)


def render_instructions(
    identity: Identity,
    style: Style,
    emotional: EmotionalModel,
    rules: list[BehaviorRule],
    policies: list[Policy],
    active_modes: list[Mode],
    state_name: str | None,
) -> str:
    """Combine all rendered sections into the final system instruction."""
    sections: list[str] = []
    if style.language:
        sections.append(
            f"CRITICAL RULE — LANGUAGE: You MUST always respond in \"{style.language}\". "
            "This overrides everything else. Never use any other language."
        )
    else:
        sections.append(
            "CRITICAL RULE — LANGUAGE: Detect the language of the user's message and respond "
            "in THAT SAME language. This is mandatory and overrides all other instructions. "
            "If the user writes in Russian — reply in Russian. "
            "Если пользователь пишет по-русски — отвечай по-русски. "
            "Never default to English when the user writes in another language."
        )
    sections.append(render_identity(identity))
    sections.append(render_style(style))
    sections.append(render_emotional(emotional))
    if state_name:
        sections.append(f"Current behavioral state: {state_name}")
    if active_modes:
        sections.append(render_modes(active_modes))
    if rules:
        sections.append(render_rules(rules))
    if policies:
        sections.append(render_policies(policies))
    return "\n\n".join(s for s in sections if s)
