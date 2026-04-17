"""Benchmark runner: score a persona against a curated suite."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from persona_os.adapters.base import ModelAdapter
from persona_os.runtime.engine import RuntimeConfig
from persona_os.spec.models import PersonaSpec
from persona_os.testing.framework import (
    BehaviorTestResult,
    BehaviorTestRunner,
    BehaviorTestSuite,
)


class CategoryScore(BaseModel):
    """Score for one test category within a benchmark suite."""

    model_config = ConfigDict(extra="forbid")

    category: str
    total: int
    passed: int
    score: float  # passed / total


class BenchmarkReport(BaseModel):
    """Result of running a benchmark suite."""

    model_config = ConfigDict(extra="forbid")

    suite_name: str
    suite_version: str
    persona_name: str
    persona_version: str
    total_tests: int = 0
    total_passed: int = 0
    overall_score: float = 0.0
    category_scores: list[CategoryScore] = Field(default_factory=list)
    results: list[BehaviorTestResult] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


_SUITES_DIR = Path(__file__).parent / "suites"


def list_builtin_suites() -> list[str]:
    """Return names of built-in benchmark suites."""
    if not _SUITES_DIR.exists():
        return []
    return sorted(p.stem for p in _SUITES_DIR.glob("*.yaml"))


def load_benchmark_suite(name: str) -> tuple[BehaviorTestSuite, str]:
    """Load a built-in suite by name. Returns (suite, version)."""
    path = _SUITES_DIR / f"{name}.yaml"
    if not path.exists():
        # Try as an absolute/relative path
        path = Path(name)
    if not path.exists():
        raise FileNotFoundError(f"Benchmark suite not found: {name}")
    raw = yaml.safe_load(path.read_text())
    # Support both "suite_version" and legacy "version" keys; remove both before validation
    suite_ver = raw.pop("suite_version", None)
    legacy_ver = raw.pop("version", None)
    version = suite_ver or legacy_ver or "1.0"
    suite = BehaviorTestSuite.model_validate(raw)
    return suite, str(version)


class CategoryDelta(BaseModel):
    """Score delta for one category between two benchmark runs."""

    model_config = ConfigDict(extra="forbid")

    category: str
    score_a: float
    score_b: float
    delta: float  # score_b - score_a
    passed_a: int
    passed_b: int
    total: int


class BenchmarkDiff(BaseModel):
    """Comparison of two benchmark reports for the same suite."""

    model_config = ConfigDict(extra="forbid")

    suite_name: str
    suite_version: str
    persona_a: str
    persona_b: str
    overall_score_a: float
    overall_score_b: float
    overall_delta: float  # score_b - score_a
    category_deltas: list[CategoryDelta] = Field(default_factory=list)
    # tests where outcome flipped
    regressions: list[str] = Field(default_factory=list)   # passed in A, failed in B
    improvements: list[str] = Field(default_factory=list)  # failed in A, passed in B

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def diff_benchmarks(report_a: BenchmarkReport, report_b: BenchmarkReport) -> BenchmarkDiff:
    """Compare two benchmark reports for the same suite."""
    if report_a.suite_name != report_b.suite_name:
        raise ValueError(
            f"Suite mismatch: {report_a.suite_name!r} vs {report_b.suite_name!r}"
        )

    # Per-test outcome maps
    outcomes_a = {r.test_id: r.passed for r in report_a.results}
    outcomes_b = {r.test_id: r.passed for r in report_b.results}
    all_ids = set(outcomes_a) | set(outcomes_b)

    regressions = sorted(
        tid for tid in all_ids if outcomes_a.get(tid) and not outcomes_b.get(tid)
    )
    improvements = sorted(
        tid for tid in all_ids if not outcomes_a.get(tid) and outcomes_b.get(tid)
    )

    # Category deltas
    cats_a = {c.category: c for c in report_a.category_scores}
    cats_b = {c.category: c for c in report_b.category_scores}
    all_cats = sorted(set(cats_a) | set(cats_b))

    category_deltas: list[CategoryDelta] = []
    for cat in all_cats:
        ca = cats_a.get(cat)
        cb = cats_b.get(cat)
        score_a = ca.score if ca else 0.0
        score_b = cb.score if cb else 0.0
        total = max(ca.total if ca else 0, cb.total if cb else 0)
        category_deltas.append(
            CategoryDelta(
                category=cat,
                score_a=score_a,
                score_b=score_b,
                delta=score_b - score_a,
                passed_a=ca.passed if ca else 0,
                passed_b=cb.passed if cb else 0,
                total=total,
            )
        )

    return BenchmarkDiff(
        suite_name=report_a.suite_name,
        suite_version=report_a.suite_version,
        persona_a=f"{report_a.persona_name}@{report_a.persona_version}",
        persona_b=f"{report_b.persona_name}@{report_b.persona_version}",
        overall_score_a=report_a.overall_score,
        overall_score_b=report_b.overall_score,
        overall_delta=report_b.overall_score - report_a.overall_score,
        category_deltas=category_deltas,
        regressions=regressions,
        improvements=improvements,
    )


class BenchmarkRunner:
    """Run a benchmark suite against a persona and produce a scored report."""

    def __init__(
        self,
        spec: PersonaSpec,
        adapter: ModelAdapter,
        config: RuntimeConfig | None = None,
    ) -> None:
        self._spec = spec
        self._adapter = adapter
        self._config = config or RuntimeConfig()

    def run(self, suite_name: str) -> BenchmarkReport:
        """Run a named suite and score."""
        suite, version = load_benchmark_suite(suite_name)
        return self._run_suite(suite, version)

    def run_suite(self, suite: BehaviorTestSuite, version: str = "1.0") -> BenchmarkReport:
        """Run an already-loaded suite."""
        return self._run_suite(suite, version)

    def _run_suite(self, suite: BehaviorTestSuite, version: str) -> BenchmarkReport:
        runner = BehaviorTestRunner(self._spec, self._adapter, self._config)
        results = runner.run(suite)

        # Group by tag/category
        category_map: dict[str, list[BehaviorTestResult]] = {}
        test_by_id = {t.id: t for t in suite.tests}
        for r in results:
            test_def = test_by_id.get(r.test_id)
            cats = test_def.tags if test_def and test_def.tags else ["general"]
            for cat in cats:
                category_map.setdefault(cat, []).append(r)

        category_scores = []
        for cat, cat_results in sorted(category_map.items()):
            passed = sum(1 for r in cat_results if r.passed)
            category_scores.append(
                CategoryScore(
                    category=cat,
                    total=len(cat_results),
                    passed=passed,
                    score=passed / len(cat_results) if cat_results else 0.0,
                )
            )

        total = len(results)
        passed = sum(1 for r in results if r.passed)

        return BenchmarkReport(
            suite_name=suite.name,
            suite_version=version,
            persona_name=self._spec.metadata.name,
            persona_version=self._spec.metadata.version,
            total_tests=total,
            total_passed=passed,
            overall_score=passed / total if total else 0.0,
            category_scores=category_scores,
            results=results,
        )
