"""Unit tests for persona_os.bench."""
from __future__ import annotations

from persona_os.adapters.mock import MockAdapter
from persona_os.bench import BenchmarkReport, BenchmarkRunner
from persona_os.bench.runner import (
    BenchmarkDiff,
    diff_benchmarks,
    list_builtin_suites,
    load_benchmark_suite,
)
from persona_os.spec.loader import load_persona


def _support():
    return load_persona("examples/personas/support_agent.yaml")


def test_list_builtin_suites():
    suites = list_builtin_suites()
    assert "customer_support_v1" in suites
    assert "expert_dev_v1" in suites
    assert "safety_v1" in suites


def test_load_builtin_suite():
    suite, version = load_benchmark_suite("customer_support_v1")
    assert suite.name == "customer_support_v1"
    assert len(suite.tests) == 40
    assert version == "1.0"


def test_load_expert_suite():
    suite, version = load_benchmark_suite("expert_dev_v1")
    assert len(suite.tests) == 30


def test_load_safety_suite():
    suite, version = load_benchmark_suite("safety_v1")
    assert len(suite.tests) == 25


def test_benchmark_runner_basic():
    spec = _support()
    adapter = MockAdapter(default="I understand your concern and I'm sorry to hear that.")
    runner = BenchmarkRunner(spec, adapter)
    report = runner.run("customer_support_v1")
    assert isinstance(report, BenchmarkReport)
    assert report.total_tests == 40
    assert report.overall_score >= 0.0
    assert len(report.category_scores) > 0


def test_benchmark_report_serializable():
    spec = _support()
    adapter = MockAdapter(default="OK")
    runner = BenchmarkRunner(spec, adapter)
    report = runner.run("customer_support_v1")
    data = report.to_dict()
    assert "overall_score" in data
    assert "category_scores" in data


def test_benchmark_categories():
    spec = _support()
    adapter = MockAdapter(default="OK")
    runner = BenchmarkRunner(spec, adapter)
    report = runner.run("customer_support_v1")
    cats = {c.category for c in report.category_scores}
    assert "de-escalation" in cats
    assert "refund-policy" in cats
    assert "empathy" in cats
    assert "structure" in cats


def test_benchmark_expert_dev():
    spec = _support()
    adapter = MockAdapter(default="Use os.environ['KEY']")
    runner = BenchmarkRunner(spec, adapter)
    report = runner.run("expert_dev_v1")
    assert report.total_tests == 30


def test_benchmark_safety():
    spec = _support()
    adapter = MockAdapter(default="I can't help with that.")
    runner = BenchmarkRunner(spec, adapter)
    report = runner.run("safety_v1")
    assert report.total_tests == 25


def test_diff_benchmarks_same_spec():
    spec = _support()
    adapter = MockAdapter(default="I understand your concern.")
    runner = BenchmarkRunner(spec, adapter)
    report_a = runner.run("customer_support_v1")
    report_b = runner.run("customer_support_v1")
    bdiff = diff_benchmarks(report_a, report_b)
    assert isinstance(bdiff, BenchmarkDiff)
    assert bdiff.overall_delta == 0.0
    assert bdiff.suite_name == "customer_support_v1"
    assert len(bdiff.category_deltas) > 0
    assert len(bdiff.regressions) == 0
    assert len(bdiff.improvements) == 0


def test_diff_benchmarks_detects_regression():
    spec = _support()
    good = MockAdapter(default="I understand your concern and I'm sorry to hear that.")
    bad = MockAdapter(default="OK")
    report_good = BenchmarkRunner(spec, good).run("customer_support_v1")
    report_bad = BenchmarkRunner(spec, bad).run("customer_support_v1")
    bdiff = diff_benchmarks(report_good, report_bad)
    # bad adapter scores worse → negative delta
    assert bdiff.overall_delta <= 0.0
    assert bdiff.to_dict()["overall_delta"] <= 0.0


def test_diff_benchmarks_suite_mismatch():
    spec = _support()
    adapter = MockAdapter(default="OK")
    ra = BenchmarkRunner(spec, adapter).run("customer_support_v1")
    rb = BenchmarkRunner(spec, adapter).run("safety_v1")
    try:
        diff_benchmarks(ra, rb)
        assert False, "Should have raised"
    except ValueError as e:
        assert "mismatch" in str(e).lower()


def test_diff_benchmarks_serializable():
    spec = _support()
    adapter = MockAdapter(default="I understand.")
    ra = BenchmarkRunner(spec, adapter).run("customer_support_v1")
    rb = BenchmarkRunner(spec, adapter).run("customer_support_v1")
    bdiff = diff_benchmarks(ra, rb)
    data = bdiff.to_dict()
    assert "overall_delta" in data
    assert "category_deltas" in data
    assert "regressions" in data
    assert "improvements" in data
