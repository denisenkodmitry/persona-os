"""Simulator engine: re-evaluate historical runs against new persona specs."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from persona_os.compiler.compiler import CompileContext, Compiler
from persona_os.drift.detector import DriftDetector, DriftReport
from persona_os.history.store import ArtifactStore, RunQuery, StoredRun
from persona_os.spec.models import PersonaSpec
from persona_os.utils.signals import DefaultSignalInferer, SignalInferer


class SimulationRunDelta(BaseModel):
    """Drift comparison for a single historical run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    user_message: str
    original_score: float
    new_score: float
    delta: float
    new_findings_count: int
    original_findings_count: int
    new_drift: DriftReport


class SimulationReport(BaseModel):
    """Aggregate simulation result."""

    model_config = ConfigDict(extra="forbid")

    new_persona_name: str
    new_persona_version: str
    baseline_persona_name: str | None = None
    baseline_persona_version: str | None = None
    total_runs: int = 0
    newly_flagged: int = 0
    no_longer_flagged: int = 0
    unchanged: int = 0
    avg_score_delta: float = 0.0
    deltas: list[SimulationRunDelta] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Simulator:
    """Re-run drift detection on stored runs against a new persona spec.

    No adapter/model calls are made — only compile + drift.
    """

    def __init__(
        self,
        new_spec: PersonaSpec,
        store: ArtifactStore,
        *,
        signal_inferer: SignalInferer | None = None,
        baseline_spec: PersonaSpec | None = None,
    ) -> None:
        self._new_spec = new_spec
        self._store = store
        self._inferer = signal_inferer or DefaultSignalInferer()
        self._baseline_spec = baseline_spec
        self._compiler = Compiler()
        self._detector = DriftDetector()

    def simulate(self, query: RunQuery | None = None) -> SimulationReport:
        """Run the simulation and return a report."""
        runs: list[StoredRun]
        if query:
            runs = self._store.query(query)
        else:
            runs = self._store.list()

        deltas: list[SimulationRunDelta] = []
        newly_flagged = 0
        no_longer_flagged = 0
        unchanged = 0
        total_delta = 0.0

        for run in runs:
            # Infer signals from the original user message
            signals = self._inferer.infer(run.user_message)

            # Compile the new spec for this turn
            ctx = CompileContext(signals=signals)
            compiled = self._compiler.compile(self._new_spec, ctx)

            # Run drift detection on the original assistant response
            new_drift = self._detector.evaluate(
                self._new_spec, compiled, run.user_message, run.result.text
            )

            # Compare against original drift
            original_score = run.result.drift.overall_score if run.result.drift else 0.0
            original_count = len(run.result.drift.findings) if run.result.drift else 0

            score_delta = new_drift.overall_score - original_score

            delta = SimulationRunDelta(
                run_id=run.id,
                user_message=run.user_message,
                original_score=original_score,
                new_score=new_drift.overall_score,
                delta=score_delta,
                new_findings_count=len(new_drift.findings),
                original_findings_count=original_count,
                new_drift=new_drift,
            )
            deltas.append(delta)
            total_delta += score_delta

            if new_drift.findings and not original_count:
                newly_flagged += 1
            elif not new_drift.findings and original_count:
                no_longer_flagged += 1
            else:
                unchanged += 1

        return SimulationReport(
            new_persona_name=self._new_spec.metadata.name,
            new_persona_version=self._new_spec.metadata.version,
            baseline_persona_name=self._baseline_spec.metadata.name if self._baseline_spec else None,
            baseline_persona_version=self._baseline_spec.metadata.version if self._baseline_spec else None,
            total_runs=len(runs),
            newly_flagged=newly_flagged,
            no_longer_flagged=no_longer_flagged,
            unchanged=unchanged,
            avg_score_delta=total_delta / len(runs) if runs else 0.0,
            deltas=deltas,
        )
