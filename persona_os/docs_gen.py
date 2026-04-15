"""Auto-generate a human-readable Markdown document from a PersonaSpec.

Produces a self-contained reference page describing the persona's identity,
style, rules, modes, state machine, policies, repair rules, and examples.
"""
from __future__ import annotations

from persona_os.spec.models import PersonaSpec


def _bar(value: float, width: int = 10) -> str:
    """Render a 0-1 float as a simple ASCII bar."""
    filled = round(value * width)
    return "█" * filled + "░" * (width - filled)


def _severity_badge(severity: str) -> str:
    return {"info": "[info]", "soft": "[soft]", "hard": "[hard]", "critical": "[critical]"}.get(severity, "·")


def generate_docs(spec: PersonaSpec) -> str:
    """Return a Markdown string documenting the given PersonaSpec."""
    lines: list[str] = []

    # -----------------------------------------------------------------
    # Header
    # -----------------------------------------------------------------
    lines.append(f"# {spec.metadata.name}")
    lines.append("")
    if spec.metadata.description:
        lines.append(f"> {spec.metadata.description}")
        lines.append("")
    lines.append(f"**Version:** {spec.metadata.version}")
    if spec.metadata.tags:
        lines.append(f"**Tags:** {', '.join(spec.metadata.tags)}")
    lines.append("")

    # -----------------------------------------------------------------
    # Identity
    # -----------------------------------------------------------------
    lines.append("## Identity")
    lines.append("")
    lines.append(f"**Role:** {spec.identity.role}")
    if spec.identity.mission:
        lines.append(f"**Mission:** {spec.identity.mission}")
    if spec.identity.audience:
        lines.append(f"**Audience:** {spec.identity.audience}")
    if spec.identity.expertise:
        lines.append(f"**Expertise:** {', '.join(spec.identity.expertise)}")
    lines.append("")

    # -----------------------------------------------------------------
    # Style
    # -----------------------------------------------------------------
    lines.append("## Style")
    lines.append("")
    s = spec.style
    if s.tone:
        lines.append(f"- **Tone:** {s.tone}")
    if s.voice:
        lines.append(f"- **Voice:** {s.voice}")
    if s.formality:
        lines.append(f"- **Formality:** {s.formality}")
    lines.append(f"- **Verbosity:** {s.verbosity}")
    if s.language:
        lines.append(f"- **Language:** {s.language}")
    if s.preferred_phrases:
        lines.append(f"- **Preferred phrases:** {', '.join(f'`{p}`' for p in s.preferred_phrases)}")
    if s.forbidden_phrases:
        lines.append(f"- **Forbidden phrases:** {', '.join(f'`{p}`' for p in s.forbidden_phrases)}")
    lines.append("")

    # -----------------------------------------------------------------
    # Emotional calibration
    # -----------------------------------------------------------------
    e = spec.emotional
    lines.append("## Emotional calibration")
    lines.append("")
    lines.append("| Dimension | Value | Bar |")
    lines.append("| --- | --- | --- |")
    lines.append(f"| Empathy | {e.empathy:.2f} | {_bar(e.empathy)} |")
    lines.append(f"| Calmness | {e.calmness:.2f} | {_bar(e.calmness)} |")
    lines.append(f"| Assertiveness | {e.assertiveness:.2f} | {_bar(e.assertiveness)} |")
    lines.append(f"| Warmth | {e.warmth:.2f} | {_bar(e.warmth)} |")
    lines.append("")

    # -----------------------------------------------------------------
    # Rules
    # -----------------------------------------------------------------
    if spec.rules:
        lines.append("## Behavior rules")
        lines.append("")
        lines.append("| ID | Scope | Severity | Instruction |")
        lines.append("| --- | --- | --- | --- |")
        for r in spec.rules:
            badge = _severity_badge(r.severity.value)
            when = f" *(when: {', '.join(r.when)})*" if r.when else ""
            lines.append(f"| `{r.id}` | {r.scope.value} | {badge} {r.severity.value} | {r.instruction}{when} |")
        lines.append("")

    # -----------------------------------------------------------------
    # Policies
    # -----------------------------------------------------------------
    if spec.policies:
        lines.append("## Policies")
        lines.append("")
        for p in spec.policies:
            badge = _severity_badge(p.severity.value)
            lines.append(f"### {badge} `{p.id}`")
            lines.append("")
            lines.append(p.description)
            if p.forbidden:
                lines.append(f"\n**Forbidden:** {', '.join(f'`{x}`' for x in p.forbidden)}")
            if p.required:
                lines.append(f"\n**Required:** {', '.join(f'`{x}`' for x in p.required)}")
            lines.append("")

    # -----------------------------------------------------------------
    # Modes
    # -----------------------------------------------------------------
    if spec.modes:
        lines.append("## Modes")
        lines.append("")
        for m in spec.modes:
            lines.append(f"### `{m.name}`")
            lines.append("")
            if m.description:
                lines.append(m.description)
                lines.append("")
            if m.activate_when:
                lines.append(f"**Activates on signals:** {', '.join(f'`{s}`' for s in m.activate_when)}")
                lines.append("")
            if m.style_overrides:
                overrides = m.style_overrides.model_dump(exclude_none=True)
                overrides.pop("forbidden_phrases", None)
                overrides.pop("preferred_phrases", None)
                if overrides:
                    lines.append("**Style overrides:**")
                    for k, v in overrides.items():
                        lines.append(f"- {k}: {v}")
                    lines.append("")
            if m.rules:
                lines.append("**Additional rules:**")
                lines.append("")
                lines.append("| ID | Severity | Instruction |")
                lines.append("| --- | --- | --- |")
                for r in m.rules:
                    badge = _severity_badge(r.severity.value)
                    lines.append(f"| `{r.id}` | {badge} {r.severity.value} | {r.instruction} |")
                lines.append("")

    # -----------------------------------------------------------------
    # State machine
    # -----------------------------------------------------------------
    if spec.state:
        st = spec.state
        lines.append("## State machine")
        lines.append("")
        lines.append(f"**Initial state:** `{st.initial}`")
        lines.append(f"**States:** {', '.join(f'`{s}`' for s in st.states)}")
        lines.append("")
        if st.transitions:
            lines.append("**Transitions:**")
            lines.append("")
            lines.append("| From | Signal | To |")
            lines.append("| --- | --- | --- |")
            for t in st.transitions:
                lines.append(f"| `{t.from_state}` | `{t.on}` | `{t.to_state}` |")
            lines.append("")

    # -----------------------------------------------------------------
    # Repair rules
    # -----------------------------------------------------------------
    if spec.repair_rules:
        lines.append("## Repair rules")
        lines.append("")
        for r in spec.repair_rules:
            lines.append(f"### `{r.id}`")
            lines.append("")
            lines.append(f"**Strategy:** {r.strategy.value}")
            if r.triggers:
                lines.append(f"**Triggers on:** {', '.join(f'`{t}`' for t in r.triggers)}")
            if r.instruction:
                lines.append(f"\n{r.instruction}")
            lines.append("")

    # -----------------------------------------------------------------
    # Examples
    # -----------------------------------------------------------------
    if spec.examples:
        lines.append("## Examples")
        lines.append("")
        for ex in spec.examples:
            tags = f" *(tags: {', '.join(ex.tags)})*" if ex.tags else ""
            lines.append(f"### `{ex.id}`{tags}")
            lines.append("")
            lines.append(f"**User:** {ex.user}")
            if ex.assistant:
                lines.append(f"\n**Assistant:** {ex.assistant}")
            lines.append("")

    return "\n".join(lines)
