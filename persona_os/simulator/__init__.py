"""Policy simulator — replay historical runs against a new persona spec.

The simulator re-runs drift detection on stored runs without making any
model calls. It answers: "If I deploy this new persona version, how many
of my past runs would now be flagged differently?"

This is purely a re-evaluation tool — it recompiles the persona for each
historical user message, then runs drift detection on the original
assistant response. No adapter is involved.
"""

from persona_os.simulator.simulator import (
    SimulationReport,
    SimulationRunDelta,
    Simulator,
)

__all__ = [
    "SimulationReport",
    "SimulationRunDelta",
    "Simulator",
]
