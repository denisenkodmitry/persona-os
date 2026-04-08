"""Runtime engine: spec + history + user message → assistant response.

The runtime is the orchestration layer. It owns the order of operations
but does as little work as possible itself — every meaningful step is
delegated to a specialized module.

    user_message → infer signals
                 → compile persona
                 → call adapter
                 → detect drift
                 → maybe repair
                 → return RuntimeResult
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from persona_os.adapters.base import AdapterRequest, Message, ModelAdapter, Role
from persona_os.compiler.compiler import CompileContext, CompiledPersona, Compiler
from persona_os.drift.detector import DriftDetector, DriftReport
from persona_os.repair.repair import RepairPolicy, RepairResult, apply_repair
from persona_os.spec.models import PersonaSpec
from persona_os.utils.signals import infer_signals


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str | None = None
    temperature: float | None = 0.7
    max_tokens: int | None = 1024
    detect_drift: bool = True
    repair: RepairPolicy = RepairPolicy.ADVISORY
    extra_signals: list[str] = Field(default_factory=list)


class RuntimeResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    compiled: CompiledPersona
    drift: DriftReport | None = None
    repair: RepairResult | None = None
    state_after: str | None = None
    usage: dict[str, int] = Field(default_factory=dict)
    model: str | None = None
    raw: dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Runtime:
    """High-level entry point. Holds a spec, an adapter, and config."""

    def __init__(
        self,
        spec: PersonaSpec,
        adapter: ModelAdapter,
        config: RuntimeConfig | None = None,
        compiler: Compiler | None = None,
        drift_detector: DriftDetector | None = None,
    ) -> None:
        self.spec = spec
        self.adapter = adapter
        self.config = config or RuntimeConfig()
        self.compiler = compiler or Compiler()
        self.drift_detector = drift_detector or DriftDetector()
        self._state: str | None = spec.state.initial if spec.state else None
        self._history: list[Message] = []

    # ------------------------------------------------------------------
    # public api
    # ------------------------------------------------------------------

    @property
    def state(self) -> str | None:
        return self._state

    @property
    def history(self) -> list[Message]:
        return list(self._history)

    def reset(self) -> None:
        self._state = self.spec.state.initial if self.spec.state else None
        self._history = []

    def step(self, user_message: str) -> RuntimeResult:
        """Run one full turn: compile, generate, evaluate, repair."""
        signals = infer_signals(user_message, history_length=len(self._history))
        signals = sorted(set(signals + self.config.extra_signals))
        ctx = CompileContext(
            signals=signals,
            state=self._state,
            history_length=len(self._history),
        )
        compiled = self.compiler.compile(self.spec, ctx)
        self._state = compiled.active_state

        history_with_user = self._history + [Message(role=Role.USER, content=user_message)]
        request = AdapterRequest(
            system=compiled.system_instruction,
            messages=history_with_user,
            model=self.config.model,
            temperature=self.config.temperature,
            max_tokens=self.config.max_tokens,
        )
        response = self.adapter.generate(request)
        text = response.text

        drift_report: DriftReport | None = None
        repair_result: RepairResult | None = None
        if self.config.detect_drift:
            drift_report = self.drift_detector.evaluate(
                spec=self.spec,
                compiled=compiled,
                user_message=user_message,
                assistant_message=text,
            )
            if self.config.repair != RepairPolicy.NONE and drift_report.has_violations():
                repair_result = apply_repair(
                    policy=self.config.repair,
                    spec=self.spec,
                    compiled=compiled,
                    drift=drift_report,
                    adapter=self.adapter,
                    request=request,
                    original_text=text,
                )
                if repair_result.replaced_text is not None:
                    text = repair_result.replaced_text

        self._history = history_with_user + [Message(role=Role.ASSISTANT, content=text)]

        return RuntimeResult(
            text=text,
            compiled=compiled,
            drift=drift_report,
            repair=repair_result,
            state_after=self._state,
            usage=response.usage,
            model=response.model,
            raw=response.raw,
        )
