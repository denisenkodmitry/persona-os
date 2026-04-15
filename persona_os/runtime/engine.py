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

Observability is threaded through as first-class data: every step is
wrapped in a span, timings are reported per stage, and the adapter's
latency/cost flows into the result.
"""
from __future__ import annotations

import time

# Imported lazily to avoid a hard cycle: history depends on runtime
# (it imports RuntimeResult), so the runtime can only see ArtifactStore
# at type-check / call time.
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from persona_os.adapters.base import AdapterRequest, Message, ModelAdapter, Role
from persona_os.compiler.compiler import CompileContext, CompiledPersona, Compiler
from persona_os.drift.detector import DriftDetector, DriftReport
from persona_os.memory import MemoryManager, NoMemory
from persona_os.observability.tracing import NullTracer, Span, Tracer, new_trace_id
from persona_os.repair.repair import RepairPolicy, RepairResult, apply_repair
from persona_os.spec.models import PersonaSpec
from persona_os.utils.signals import DefaultSignalInferer, SignalInferer

if TYPE_CHECKING:  # pragma: no cover
    from persona_os.history.store import ArtifactStore


class RuntimeConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    model: str | None = None
    temperature: float | None = 0.7
    max_tokens: int | None = 1024
    detect_drift: bool = True
    repair: RepairPolicy = RepairPolicy.ADVISORY
    extra_signals: list[str] = Field(default_factory=list)
    # Observability — default is a no-op tracer so zero overhead.
    tracer: Tracer | None = None
    # Pluggable signal classifier. Defaults to the regex-based
    # ``DefaultSignalInferer`` when ``None``. Pass any object that
    # implements the ``SignalInferer`` protocol to override.
    signal_inferer: SignalInferer | None = None
    # Conversation memory manager. Controls how history is compressed for
    # long sessions. Defaults to NoMemory (full history, current behaviour).
    memory: MemoryManager | None = None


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
    # Observability fields. Timings always populated (no-op tracer still
    # measures). ``trace_id`` is present when a real Tracer is attached.
    trace_id: str | None = None
    timings: dict[str, float] = Field(default_factory=dict)
    cost_usd: float | None = None
    latency_ms: float | None = None
    spans: list[Span] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


class Runtime:
    """High-level entry point. Holds a spec, an adapter, and config."""

    def __init__(
        self,
        spec: PersonaSpec,
        adapter: ModelAdapter,
        config: RuntimeConfig | None = None,
        compiler: Compiler | None = None,
        drift_detector: DriftDetector | None = None,
        store: ArtifactStore | None = None,
        session_id: str | None = None,
        tags: list[str] | None = None,
    ) -> None:
        self.spec = spec
        self.adapter = adapter
        self.config = config or RuntimeConfig()
        self.compiler = compiler or Compiler()
        self.drift_detector = drift_detector or DriftDetector()
        self.store = store
        self.session_id = session_id
        self.tags = list(tags or [])
        self._state: str | None = spec.state.initial if spec.state else None
        self._history: list[Message] = []
        self._last_result: RuntimeResult | None = None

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
        tracer = self.config.tracer
        # If no tracer is configured, use a NullTracer so the code path
        # is identical. The NullTracer does not accumulate spans, so we
        # also know to omit a trace_id from the result.
        recording = tracer is not None
        effective_tracer: Tracer = tracer if tracer is not None else NullTracer()

        timings: dict[str, float] = {}
        total_start = _now_ms()

        with effective_tracer.span(
            "runtime.step",
            persona=self.spec.metadata.name,
            persona_version=self.spec.metadata.version,
        ) as root_span:
            # ------------------------------------------------------ compile
            with effective_tracer.span("runtime.infer_signals") as sig_span:
                t0 = _now_ms()
                inferer = self.config.signal_inferer or DefaultSignalInferer()
                signals = inferer.infer(
                    user_message, history_length=len(self._history)
                )
                signals = sorted(set(signals + self.config.extra_signals))
                sig_span.attributes["signals"] = signals
                timings["signals_ms"] = _now_ms() - t0

            with effective_tracer.span("runtime.compile") as c_span:
                t0 = _now_ms()
                ctx = CompileContext(
                    signals=signals,
                    state=self._state,
                    history_length=len(self._history),
                )
                compiled = self.compiler.compile(self.spec, ctx)
                self._state = compiled.active_state
                c_span.attributes["active_modes"] = list(compiled.active_mode_names)
                c_span.attributes["active_state"] = compiled.active_state
                c_span.attributes["active_rule_ids"] = list(compiled.active_rule_ids)
                timings["compile_ms"] = _now_ms() - t0

            # ----------------------------------------------------- generate
            memory = self.config.memory or NoMemory()
            compressed_history = memory.compress(self._history)
            history_with_user = compressed_history + [
                Message(role=Role.USER, content=user_message)
            ]
            request = AdapterRequest(
                system=compiled.system_instruction,
                messages=history_with_user,
                model=self.config.model,
                temperature=self.config.temperature,
                max_tokens=self.config.max_tokens,
                trace_id=effective_tracer.trace_id if recording else None,
            )
            with effective_tracer.span("runtime.generate") as g_span:
                t0 = _now_ms()
                response = self.adapter.generate(request)
                timings["generate_ms"] = _now_ms() - t0
                g_span.attributes["model"] = response.model
                g_span.attributes["provider"] = response.provider
                if response.latency_ms is not None:
                    g_span.attributes["adapter_latency_ms"] = response.latency_ms
                if response.cost_usd is not None:
                    g_span.attributes["cost_usd"] = response.cost_usd
                if response.usage:
                    g_span.attributes["usage"] = dict(response.usage)
            text = response.text

            # -------------------------------------------------------- drift
            drift_report: DriftReport | None = None
            repair_result: RepairResult | None = None
            if self.config.detect_drift:
                with effective_tracer.span("runtime.drift") as d_span:
                    t0 = _now_ms()
                    drift_report = self.drift_detector.evaluate(
                        spec=self.spec,
                        compiled=compiled,
                        user_message=user_message,
                        assistant_message=text,
                    )
                    timings["drift_ms"] = _now_ms() - t0
                    d_span.attributes["findings"] = len(drift_report.findings)
                    d_span.attributes["overall_score"] = drift_report.overall_score

                if (
                    self.config.repair != RepairPolicy.NONE
                    and drift_report.has_violations()
                ):
                    with effective_tracer.span(
                        "runtime.repair",
                        policy=self.config.repair.value,
                    ) as r_span:
                        t0 = _now_ms()
                        repair_result = apply_repair(
                            policy=self.config.repair,
                            spec=self.spec,
                            compiled=compiled,
                            drift=drift_report,
                            adapter=self.adapter,
                            request=request,
                            original_text=text,
                        )
                        timings["repair_ms"] = _now_ms() - t0
                        r_span.attributes["replaced"] = (
                            repair_result.replaced_text is not None
                        )
                    if repair_result.replaced_text is not None:
                        text = repair_result.replaced_text

            timings["total_ms"] = _now_ms() - total_start
            root_span.attributes["total_ms"] = timings["total_ms"]
            root_span.attributes["drift_findings"] = (
                len(drift_report.findings) if drift_report else 0
            )

        self._history = history_with_user + [
            Message(role=Role.ASSISTANT, content=text)
        ]

        result = RuntimeResult(
            text=text,
            compiled=compiled,
            drift=drift_report,
            repair=repair_result,
            state_after=self._state,
            usage=response.usage,
            model=response.model,
            raw=response.raw,
            trace_id=effective_tracer.trace_id if recording else None,
            timings=timings,
            cost_usd=response.cost_usd,
            latency_ms=response.latency_ms,
            spans=effective_tracer.spans if recording else [],
        )

        if self.store is not None:
            # Lazy import to keep history out of the runtime import path
            # for users who don't need persistence.
            from persona_os.history.store import StoredRun

            self.store.save(
                StoredRun.from_result(
                    spec=self.spec,
                    user_message=user_message,
                    result=result,
                    session_id=self.session_id,
                    tags=self.tags,
                )
            )

        self._last_result = result
        return result


__all__ = ["Runtime", "RuntimeConfig", "RuntimeResult", "new_trace_id"]
