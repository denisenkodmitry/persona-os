"""Behavior benchmark corpus and scoring.

A benchmark suite is a named, versioned collection of behavior tests with
a scoring rubric. ``BenchmarkRunner`` runs a suite against a persona +
adapter pair and produces a ``BenchmarkReport`` with per-category scores
and an overall weighted score.

Built-in suites ship as YAML data files under ``persona_os/bench/suites/``.
"""

from persona_os.bench.runner import (
    BenchmarkReport,
    BenchmarkRunner,
    CategoryScore,
)

__all__ = [
    "BenchmarkReport",
    "BenchmarkRunner",
    "CategoryScore",
]
