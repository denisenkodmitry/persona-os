"""Behavior budget checker — define pass/fail thresholds for CI.

A budget YAML specifies one or more constraints:
  - min_bench_score: minimum overall score on a benchmark suite
  - max_drift_score: maximum allowed drift score on a test message
  - min_category_score: per-category minimums

If any constraint is violated, BudgetChecker.check() returns a BudgetReport
with ok=False. The CLI exits with code 1 so CI fails.
"""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from persona_os.adapters.base import ModelAdapter
from persona_os.runtime.engine import RuntimeConfig
from persona_os.spec.models import PersonaSpec

# ---------------------------------------------------------------------------
# Constraint models
# ---------------------------------------------------------------------------


class BenchBudget(BaseModel):
    """Constraint that checks benchmark suite scores."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["bench"] = "bench"
    suite: str
    min_overall_score: float = 0.0
    min_category_scores: dict[str, float] = Field(default_factory=dict)


class DriftBudget(BaseModel):
    """Constraint that checks drift score for a specific message."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["drift"] = "drift"
    message: str
    max_score: float = 1.0
    extra_signals: list[str] = Field(default_factory=list)


BudgetConstraint = Annotated[BenchBudget | DriftBudget, Field(discriminator="type")]


class BudgetSpec(BaseModel):
    """Parsed budget YAML file."""

    model_config = ConfigDict(extra="forbid")

    persona: str | None = None
    budgets: list[BudgetConstraint] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Result models
# ---------------------------------------------------------------------------


class BudgetViolation(BaseModel):
    """A single constraint that was violated."""

    model_config = ConfigDict(extra="forbid")

    constraint_type: str
    description: str
    actual: float
    threshold: float
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class BudgetReport(BaseModel):
    """Result of running all budget constraints."""

    model_config = ConfigDict(extra="forbid")

    ok: bool
    violations: list[BudgetViolation] = Field(default_factory=list)
    details: dict[str, Any] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Checker
# ---------------------------------------------------------------------------


class BudgetChecker:
    """Run all constraints in a BudgetSpec and return a BudgetReport.

    For each BenchBudget: runs BenchmarkRunner and checks overall + category scores.
    For each DriftBudget: runs Runtime.step() with the message and extra_signals,
    then checks the drift score.
    """

    def __init__(
        self,
        spec: PersonaSpec,
        adapter: ModelAdapter,
        config: RuntimeConfig | None = None,
    ) -> None:
        self._spec = spec
        self._adapter = adapter
        self._config = config or RuntimeConfig()

    def check(self, budget_spec: BudgetSpec) -> BudgetReport:
        """Run all budget constraints and return a consolidated report."""
        violations: list[BudgetViolation] = []
        details: dict[str, Any] = {}

        for constraint in budget_spec.budgets:
            if constraint.type == "bench":
                new_violations, bench_details = self._check_bench(constraint)
                violations.extend(new_violations)
                suite_key = f"bench:{constraint.suite}"
                details[suite_key] = bench_details
            elif constraint.type == "drift":
                new_violations, drift_details = self._check_drift(constraint)
                violations.extend(new_violations)
                msg_key = f"drift:{constraint.message[:40]}"
                details[msg_key] = drift_details

        return BudgetReport(ok=len(violations) == 0, violations=violations, details=details)

    def _check_bench(
        self, constraint: BenchBudget
    ) -> tuple[list[BudgetViolation], dict[str, Any]]:
        from persona_os.bench.runner import BenchmarkRunner

        runner = BenchmarkRunner(self._spec, self._adapter, self._config)
        report = runner.run(constraint.suite)

        violations: list[BudgetViolation] = []

        if report.overall_score < constraint.min_overall_score:
            violations.append(
                BudgetViolation(
                    constraint_type="bench",
                    description=f"Suite '{constraint.suite}' overall score below threshold",
                    actual=report.overall_score,
                    threshold=constraint.min_overall_score,
                    detail=f"suite={constraint.suite}",
                )
            )

        category_scores = {c.category: c.score for c in report.category_scores}
        for cat, min_score in constraint.min_category_scores.items():
            actual = category_scores.get(cat, 0.0)
            if actual < min_score:
                violations.append(
                    BudgetViolation(
                        constraint_type="bench",
                        description=f"Suite '{constraint.suite}' category '{cat}' below threshold",
                        actual=actual,
                        threshold=min_score,
                        detail=f"suite={constraint.suite} category={cat}",
                    )
                )

        bench_details: dict[str, Any] = {
            "suite": constraint.suite,
            "overall_score": report.overall_score,
            "category_scores": {c.category: c.score for c in report.category_scores},
        }
        return violations, bench_details

    def _check_drift(
        self, constraint: DriftBudget
    ) -> tuple[list[BudgetViolation], dict[str, Any]]:
        from persona_os.runtime.engine import Runtime, RuntimeConfig

        config = RuntimeConfig(
            model=self._config.model,
            temperature=self._config.temperature,
            max_tokens=self._config.max_tokens,
            detect_drift=True,
            repair=self._config.repair,
            extra_signals=list(constraint.extra_signals),
        )
        runtime = Runtime(self._spec, self._adapter, config=config)
        result = runtime.step(constraint.message)

        drift_score = result.drift.overall_score if result.drift else 0.0

        violations: list[BudgetViolation] = []
        if drift_score > constraint.max_score:
            violations.append(
                BudgetViolation(
                    constraint_type="drift",
                    description="Drift score exceeds maximum threshold",
                    actual=drift_score,
                    threshold=constraint.max_score,
                    detail=f"message={constraint.message[:60]}",
                )
            )

        drift_details: dict[str, Any] = {
            "message": constraint.message,
            "drift_score": drift_score,
            "findings": len(result.drift.findings) if result.drift else 0,
        }
        return violations, drift_details
