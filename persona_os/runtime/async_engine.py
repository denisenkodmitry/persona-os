"""Async runtime engine — mirrors ``Runtime`` but awaits the adapter.

Compile, drift, and repair are CPU-bound and stay synchronous. Only
the adapter call path is async. This keeps the public contract
(``RuntimeResult``) identical and avoids duplicating business logic.

The async runtime also supports streaming at the runtime level: callers
can iterate deltas before the full turn completes. When streaming is
used, drift detection and repair run *after* the stream is exhausted,
on the fully accumulated text — so a streamed response still gets the
same behavioral guarantees as a non-streamed one.
"""
from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING

from persona_os.adapters.base import (
    AdapterRequest,
    Message,
    ModelAdapter,
    Role,
    StreamChunk,
)
from persona_os.compiler.compiler import CompileContext, Compiler
from persona_os.drift.detector import DriftDetector, DriftReport
from persona_os.memory import NoMemory
from persona_os.observability.tracing import NullTracer, Tracer
from persona_os.repair.repair import RepairPolicy, RepairResult, apply_repair
from persona_os.runtime.engine import RuntimeConfig, RuntimeResult
from persona_os.spec.models import PersonaSpec
from persona_os.utils.signals import DefaultSignalInferer

if TYPE_CHECKING:  # pragma: no cover
    from persona_os.history.store import ArtifactStore


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


class AsyncRuntime:
    """Async mirror of :class:`persona_os.runtime.engine.Runtime`."""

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

    def _persist(self, user_message: str, result: RuntimeResult) -> None:
        if self.store is None:
            return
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

    # ------------------------------------------------------------------
    # non-streaming step
    # ------------------------------------------------------------------

    async def step(self, user_message: str) -> RuntimeResult:
        tracer = self.config.tracer
        recording = tracer is not None
        effective_tracer: Tracer = tracer if tracer is not None else NullTracer()

        timings: dict[str, float] = {}
        total_start = _now_ms()

        with effective_tracer.span(
            "runtime.astep",
            persona=self.spec.metadata.name,
            persona_version=self.spec.metadata.version,
        ) as root_span:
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
            with effective_tracer.span("runtime.agenerate") as g_span:
                t0 = _now_ms()
                response = await self.adapter.agenerate(request)
                timings["generate_ms"] = _now_ms() - t0
                g_span.attributes["model"] = response.model
                g_span.attributes["provider"] = response.provider
            text = response.text

            drift_report: DriftReport | None = None
            repair_result: RepairResult | None = None
            if self.config.detect_drift:
                with effective_tracer.span("runtime.drift"):
                    t0 = _now_ms()
                    drift_report = self.drift_detector.evaluate(
                        spec=self.spec,
                        compiled=compiled,
                        user_message=user_message,
                        assistant_message=text,
                    )
                    timings["drift_ms"] = _now_ms() - t0
                if (
                    self.config.repair != RepairPolicy.NONE
                    and drift_report.has_violations()
                ):
                    with effective_tracer.span("runtime.repair"):
                        t0 = _now_ms()
                        # Repair may call the sync adapter path. That's OK
                        # because apply_repair is a thin wrapper; if users
                        # need full async repair, they can provide an
                        # adapter whose sync path delegates to the event
                        # loop.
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
                    if repair_result.replaced_text is not None:
                        text = repair_result.replaced_text

            timings["total_ms"] = _now_ms() - total_start
            root_span.attributes["total_ms"] = timings["total_ms"]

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
        self._persist(user_message, result)
        return result

    # ------------------------------------------------------------------
    # streaming step
    # ------------------------------------------------------------------

    async def stream(
        self, user_message: str
    ) -> AsyncIterator[StreamChunk]:
        """Stream a single turn as chunks.

        Deltas are yielded live. The terminal chunk (``done=True``) is
        emitted only after drift detection and optional repair have
        finished, so its ``delta`` may contain replacement text if the
        repair policy replaced the response.
        """
        tracer = self.config.tracer
        recording = tracer is not None
        effective_tracer: Tracer = tracer if tracer is not None else NullTracer()
        timings: dict[str, float] = {}
        total_start = _now_ms()

        with effective_tracer.span("runtime.astream"):
            inferer = self.config.signal_inferer or DefaultSignalInferer()
            signals = sorted(
                set(
                    inferer.infer(user_message, history_length=len(self._history))
                    + self.config.extra_signals
                )
            )
            ctx = CompileContext(
                signals=signals,
                state=self._state,
                history_length=len(self._history),
            )
            t0 = _now_ms()
            compiled = self.compiler.compile(self.spec, ctx)
            self._state = compiled.active_state
            timings["compile_ms"] = _now_ms() - t0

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

            buffer: list[str] = []
            final_chunk: StreamChunk | None = None
            t0 = _now_ms()
            async for chunk in self.adapter.agenerate_stream(request):
                if chunk.done:
                    final_chunk = chunk
                    break
                buffer.append(chunk.delta)
                yield chunk
            timings["generate_ms"] = _now_ms() - t0

            text = "".join(buffer) + (final_chunk.delta if final_chunk else "")

            drift_report: DriftReport | None = None
            repair_result: RepairResult | None = None
            # Drift + repair run on the fully accumulated text.
            if self.config.detect_drift:
                t0 = _now_ms()
                drift_report = self.drift_detector.evaluate(
                    spec=self.spec,
                    compiled=compiled,
                    user_message=user_message,
                    assistant_message=text,
                )
                timings["drift_ms"] = _now_ms() - t0
                if (
                    self.config.repair != RepairPolicy.NONE
                    and drift_report.has_violations()
                ):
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
                    if repair_result.replaced_text is not None:
                        text = repair_result.replaced_text

            timings["total_ms"] = _now_ms() - total_start
            self._history = history_with_user + [
                Message(role=Role.ASSISTANT, content=text)
            ]

            # Emit the terminal chunk last — callers can detect end-of-
            # stream and pick up the finalized text/usage/cost here.
            terminal_delta = ""
            if final_chunk is not None and final_chunk.delta:
                # If repair replaced the text, surface the full
                # replacement here so streaming consumers can correct.
                if text != "".join(buffer) + final_chunk.delta:
                    terminal_delta = text[len("".join(buffer)) :]
                else:
                    terminal_delta = final_chunk.delta
            elif final_chunk is None and text:
                terminal_delta = text[len("".join(buffer)) :]

            yield StreamChunk(
                delta=terminal_delta,
                done=True,
                finish_reason=(final_chunk.finish_reason if final_chunk else "stop"),
                usage=(final_chunk.usage if final_chunk else None),
                cost_usd=(final_chunk.cost_usd if final_chunk else None),
                model=(final_chunk.model if final_chunk else None),
            )

            # Synthesize a RuntimeResult for persistence so streamed
            # turns end up in the same store as non-streamed ones.
            if self.store is not None:
                streamed_result = RuntimeResult(
                    text=text,
                    compiled=compiled,
                    drift=drift_report,
                    repair=repair_result,
                    state_after=self._state,
                    usage=final_chunk.usage if final_chunk and final_chunk.usage else {},
                    model=final_chunk.model if final_chunk else None,
                    raw={},
                    trace_id=effective_tracer.trace_id if recording else None,
                    timings=timings,
                    cost_usd=final_chunk.cost_usd if final_chunk else None,
                    latency_ms=None,
                    spans=effective_tracer.spans if recording else [],
                )
                self._persist(user_message, streamed_result)


__all__ = ["AsyncRuntime"]
