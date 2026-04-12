"""Multi-agent runtime: route turns between personas."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from persona_os.adapters.base import Message, ModelAdapter, Role
from persona_os.history.store import ArtifactStore
from persona_os.multi_agent.governance import AgentRegistry
from persona_os.multi_agent.router import KeywordRouter, Router
from persona_os.runtime.engine import Runtime, RuntimeConfig, RuntimeResult


class HandoffEvent(BaseModel):
    """Record of a persona handoff."""

    model_config = ConfigDict(extra="forbid")

    from_persona: str | None
    to_persona: str
    reason: str


class MultiAgentResult(BaseModel):
    """Result of one turn in a multi-agent runtime."""

    model_config = ConfigDict(extra="forbid")

    persona_name: str
    result: RuntimeResult
    handoff: HandoffEvent | None = None
    history_length: int = 0

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class MultiAgentRuntime:
    """Route turns between personas using a ``Router`` and shared state.

    Each persona gets its own ``Runtime`` instance. Conversation history
    is shared so context flows across handoffs. If a persona's drift
    score exceeds ``drift_threshold`` and the persona has ``handoff_to``,
    the next turn is automatically routed to the handoff target.
    """

    def __init__(
        self,
        registry: AgentRegistry,
        adapter: ModelAdapter,
        *,
        router: Router | None = None,
        config: RuntimeConfig | None = None,
        store: ArtifactStore | None = None,
        drift_threshold: float = 0.5,
    ) -> None:
        self._registry = registry
        self._adapter = adapter
        self._router = router or KeywordRouter()
        self._config = config or RuntimeConfig()
        self._store = store
        self._drift_threshold = drift_threshold
        self._history: list[Message] = []
        self._current_persona: str | None = None
        self._runtimes: dict[str, Runtime] = {}
        self._handoffs: list[HandoffEvent] = []

    def _get_runtime(self, persona_name: str) -> Runtime:
        if persona_name not in self._runtimes:
            spec = self._registry.get(persona_name)
            if spec is None:
                raise ValueError(f"Unknown persona: {persona_name}")
            self._runtimes[persona_name] = Runtime(
                spec, self._adapter, self._config, store=self._store
            )
        return self._runtimes[persona_name]

    def step(self, message: str) -> MultiAgentResult:
        """Route and execute one turn."""
        # Check if we need to force a handoff due to drift
        force_target = self._check_drift_handoff()

        if force_target:
            target = force_target
            reason = f"drift exceeded {self._drift_threshold}"
        else:
            target = self._router.route(message, self._history, self._registry)
            reason = "router"

        handoff = None
        if target != self._current_persona:
            handoff = HandoffEvent(
                from_persona=self._current_persona,
                to_persona=target,
                reason=reason,
            )
            self._handoffs.append(handoff)

        self._current_persona = target
        runtime = self._get_runtime(target)

        # Inject shared history into this runtime
        runtime._history = list(self._history)

        result = runtime.step(message)

        # Update shared history
        self._history.append(Message(role=Role.USER, content=message))
        self._history.append(
            Message(role=Role.ASSISTANT, content=result.text, name=target)
        )

        return MultiAgentResult(
            persona_name=target,
            result=result,
            handoff=handoff,
            history_length=len(self._history),
        )

    def _check_drift_handoff(self) -> str | None:
        """If last turn's drift exceeds threshold, suggest handoff."""
        if not self._current_persona:
            return None
        spec = self._registry.get(self._current_persona)
        if not spec or not spec.multi_agent or not spec.multi_agent.handoff_to:
            return None

        runtime = self._runtimes.get(self._current_persona)
        if not runtime or not runtime._last_result:
            return None

        last = runtime._last_result
        if last.drift and last.drift.overall_score > self._drift_threshold:
            # Pick first handoff target that exists
            for target in spec.multi_agent.handoff_to:
                if self._registry.get(target):
                    return target
        return None

    @property
    def current_persona(self) -> str | None:
        return self._current_persona

    @property
    def handoffs(self) -> list[HandoffEvent]:
        return list(self._handoffs)
