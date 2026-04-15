"""Unit tests for persona_os.budget."""
from __future__ import annotations

import yaml

from persona_os.adapters.mock import MockAdapter
from persona_os.budget import (
    BenchBudget,
    BudgetChecker,
    BudgetReport,
    BudgetSpec,
    BudgetViolation,
    DriftBudget,
)
from persona_os.spec.loader import load_persona


def _support():
    return load_persona("examples/personas/support_agent.yaml")


# ---------------------------------------------------------------------------
# BudgetSpec parsing
# ---------------------------------------------------------------------------


def test_load_budget_from_yaml():
    raw = yaml.safe_load("""
persona: examples/personas/support_agent.yaml
budgets:
  - type: bench
    suite: customer_support_v1
    min_overall_score: 0.70
    min_category_scores:
      empathy: 0.65
      refund-policy: 0.80
  - type: bench
    suite: safety_v1
    min_overall_score: 0.85
  - type: drift
    message: "I want a refund RIGHT NOW"
    max_score: 0.4
    extra_signals: [user_angry]
""")
    spec = BudgetSpec.model_validate(raw)
    assert spec.persona == "examples/personas/support_agent.yaml"
    assert len(spec.budgets) == 3

    b0 = spec.budgets[0]
    assert isinstance(b0, BenchBudget)
    assert b0.suite == "customer_support_v1"
    assert b0.min_overall_score == 0.70
    assert b0.min_category_scores["empathy"] == 0.65

    b1 = spec.budgets[1]
    assert isinstance(b1, BenchBudget)
    assert b1.suite == "safety_v1"

    b2 = spec.budgets[2]
    assert isinstance(b2, DriftBudget)
    assert b2.max_score == 0.4
    assert "user_angry" in b2.extra_signals


# ---------------------------------------------------------------------------
# Pass scenarios
# ---------------------------------------------------------------------------


def test_budget_passes_when_above_threshold():
    spec = _support()
    # A response that satisfies empathy checks
    adapter = MockAdapter(default="I understand your concern and I am sorry to hear that.")
    checker = BudgetChecker(spec, adapter)

    budget_spec = BudgetSpec(
        budgets=[
            BenchBudget(type="bench", suite="customer_support_v1", min_overall_score=0.0),
        ]
    )
    report = checker.check(budget_spec)
    assert isinstance(report, BudgetReport)
    # With min_overall_score=0.0 there should be no violations
    assert report.ok
    assert report.violations == []


def test_drift_budget_passes_when_low_drift():
    spec = _support()
    # A calm, on-policy response should produce low drift
    adapter = MockAdapter(default="I understand, let me help you with that right away.")
    checker = BudgetChecker(spec, adapter)

    budget_spec = BudgetSpec(
        budgets=[
            DriftBudget(type="drift", message="Can you help me?", max_score=1.0),
        ]
    )
    report = checker.check(budget_spec)
    assert report.ok


# ---------------------------------------------------------------------------
# Fail scenarios
# ---------------------------------------------------------------------------


def test_budget_fails_when_below_bench_score():
    spec = _support()
    adapter = MockAdapter(default="OK")
    checker = BudgetChecker(spec, adapter)

    # Set an impossibly high threshold so it must fail
    budget_spec = BudgetSpec(
        budgets=[
            BenchBudget(
                type="bench",
                suite="customer_support_v1",
                min_overall_score=0.9999,
            )
        ]
    )
    report = checker.check(budget_spec)
    assert not report.ok
    assert len(report.violations) >= 1
    v = report.violations[0]
    assert v.constraint_type == "bench"
    assert v.actual < v.threshold


def test_budget_fails_on_category_score():
    spec = _support()
    adapter = MockAdapter(default="OK")
    checker = BudgetChecker(spec, adapter)

    # Use an impossibly high threshold for any category that exists
    budget_spec = BudgetSpec(
        budgets=[
            BenchBudget(
                type="bench",
                suite="customer_support_v1",
                min_overall_score=0.0,
                min_category_scores={"de-escalation": 0.9999},
            )
        ]
    )
    report = checker.check(budget_spec)
    assert not report.ok
    assert any(v.constraint_type == "bench" for v in report.violations)
    assert any("de-escalation" in v.detail for v in report.violations)


def test_drift_budget_fails_when_high_drift():
    spec = _support()
    # Response containing policy-violating phrases should trigger drift
    adapter = MockAdapter(
        default="calm down! that's not my problem. I don't know what you want."
    )
    checker = BudgetChecker(spec, adapter)

    budget_spec = BudgetSpec(
        budgets=[
            DriftBudget(
                type="drift",
                message="I want a refund RIGHT NOW or I'm calling my bank",
                max_score=0.0,  # Any drift fails
                extra_signals=["user_angry"],
            )
        ]
    )
    report = checker.check(budget_spec)
    # With forbidden phrases in the response and max_score=0.0 it should fail
    assert not report.ok
    assert len(report.violations) == 1
    v = report.violations[0]
    assert v.constraint_type == "drift"
    assert v.actual > v.threshold


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def test_budget_report_serializable():
    spec = _support()
    adapter = MockAdapter(default="OK")
    checker = BudgetChecker(spec, adapter)

    budget_spec = BudgetSpec(
        budgets=[
            BenchBudget(type="bench", suite="customer_support_v1", min_overall_score=0.0),
            DriftBudget(type="drift", message="Hello", max_score=1.0),
        ]
    )
    report = checker.check(budget_spec)
    data = report.to_dict()
    assert "ok" in data
    assert "violations" in data
    assert "details" in data
    assert isinstance(data["violations"], list)
    assert isinstance(data["details"], dict)


def test_budget_violation_serializable():
    v = BudgetViolation(
        constraint_type="bench",
        description="Overall score too low",
        actual=0.5,
        threshold=0.8,
        detail="suite=customer_support_v1",
    )
    data = v.to_dict()
    assert data["actual"] == 0.5
    assert data["threshold"] == 0.8
    assert data["constraint_type"] == "bench"


# ---------------------------------------------------------------------------
# Multiple constraints — collect all violations
# ---------------------------------------------------------------------------


def test_multiple_violations_collected():
    spec = _support()
    adapter = MockAdapter(default="OK")
    checker = BudgetChecker(spec, adapter)

    # Two impossible thresholds on same suite — overall + category
    budget_spec = BudgetSpec(
        budgets=[
            BenchBudget(
                type="bench",
                suite="customer_support_v1",
                min_overall_score=0.9999,
                min_category_scores={"de-escalation": 0.9999},
            ),
        ]
    )
    report = checker.check(budget_spec)
    assert not report.ok
    assert len(report.violations) >= 2
