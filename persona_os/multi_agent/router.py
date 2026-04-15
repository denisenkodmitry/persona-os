"""Multi-agent routing: pick which persona handles the next turn.

Extension point: subclass ``Router`` and implement ``route()`` to
plug in your own routing logic (keyword, classifier, or custom).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

from persona_os.adapters.base import AdapterRequest, Message, ModelAdapter, Role
from persona_os.multi_agent.governance import AgentRegistry


class Router(ABC):
    """Base class for persona routers."""

    @abstractmethod
    def route(
        self,
        message: str,
        history: list[Message],
        registry: AgentRegistry,
    ) -> str:
        """Return the persona name that should handle *message*."""
        ...


class KeywordRouter(Router):
    """Route based on ``handoff_to`` / ``handoff_from`` hints in persona metadata.

    For each persona, if the last assistant turn came from persona A and
    A's ``multi_agent.handoff_to`` includes B, and the user message matches
    any of B's ``multi_agent.handoff_from`` hints, route to B.

    Falls back to the first persona in the registry if no match.
    """

    def route(
        self,
        message: str,
        history: list[Message],
        registry: AgentRegistry,
    ) -> str:
        msg_lower = message.lower()
        names = list(registry.personas.keys())
        if not names:
            raise ValueError("No personas registered in the registry.")

        # Find the current persona (last assistant turn's persona)
        current_persona: str | None = None
        for m in reversed(history):
            if m.role == Role.ASSISTANT and m.name:
                current_persona = m.name
                break

        if current_persona and current_persona in registry.personas:
            spec = registry.personas[current_persona]
            if spec.multi_agent and spec.multi_agent.handoff_to:
                for target_name in spec.multi_agent.handoff_to:
                    target = registry.get(target_name)
                    if target and target.multi_agent:
                        # Check if user message hints at the target
                        keywords = target.multi_agent.handoff_from
                        if any(kw.lower() in msg_lower for kw in keywords):
                            return target_name

        # Check all personas for keyword match on role/handoff_from
        for name, spec in registry.personas.items():
            if spec.multi_agent and spec.multi_agent.handoff_from:
                if any(kw.lower() in msg_lower for kw in spec.multi_agent.handoff_from):
                    return name

        # Default: first persona
        return names[0]


class ClassifierRouter(Router):
    """Route by asking a model adapter to classify the message.

    Uses a cheap model call to decide which persona should handle the
    turn. The prompt lists available persona names and their roles.
    """

    def __init__(self, adapter: ModelAdapter) -> None:
        self._adapter = adapter

    def route(
        self,
        message: str,
        history: list[Message],
        registry: AgentRegistry,
    ) -> str:
        names = list(registry.personas.keys())
        if not names:
            raise ValueError("No personas registered.")
        if len(names) == 1:
            return names[0]

        # Build a classification prompt
        choices = "\n".join(
            f"- {name}: {registry.personas[name].identity.role}"
            for name in names
        )
        prompt = (
            f"Given the user message below, which agent should handle it?\n\n"
            f"Available agents:\n{choices}\n\n"
            f"User message: {message}\n\n"
            f"Respond with ONLY the agent name, nothing else."
        )

        request = AdapterRequest(
            system="You are a routing classifier. Respond with only the agent name.",
            messages=[Message(role=Role.USER, content=prompt)],
        )
        response = self._adapter.generate(request)
        chosen = response.text.strip()

        # Match against known names (fuzzy)
        for name in names:
            if name.lower() == chosen.lower():
                return name

        # Fallback: first name
        return names[0]


class RoundRobinRouter(Router):
    """Rotate through personas in registration order.

    Useful for testing or load-distributing scenarios where you want
    each turn to be handled by the next persona in the list.
    """

    def __init__(self) -> None:
        self._index = 0

    def route(
        self,
        message: str,
        history: list[Message],
        registry: AgentRegistry,
    ) -> str:
        names = list(registry.personas.keys())
        if not names:
            raise ValueError("No personas registered.")
        chosen = names[self._index % len(names)]
        self._index += 1
        return chosen


class StickyRouter(Router):
    """Keep the same persona until it explicitly signals a handoff.

    Stays on the current persona unless a ``[HANDOFF: <name>]`` marker
    appears in the assistant's last response. This is useful when you
    want the persona to control its own handoff via instruction rather
    than via keyword matching.
    """

    _MARKER = "[HANDOFF:"

    def __init__(self, default: str | None = None) -> None:
        self._current: str | None = default

    def route(
        self,
        message: str,
        history: list[Message],
        registry: AgentRegistry,
    ) -> str:
        names = list(registry.personas.keys())
        if not names:
            raise ValueError("No personas registered.")

        # Check last assistant message for handoff marker
        for m in reversed(history):
            if m.role == Role.ASSISTANT:
                if self._MARKER in m.content:
                    # Extract target name: "[HANDOFF: billing]" → "billing"
                    start = m.content.index(self._MARKER) + len(self._MARKER)
                    end = m.content.index("]", start) if "]" in m.content[start:] else len(m.content)
                    target = m.content[start:end].strip()
                    if target in registry.personas:
                        self._current = target
                break

        if self._current and self._current in registry.personas:
            return self._current

        # Default: first persona
        self._current = names[0]
        return self._current
