"""Tests for drift detection."""
from __future__ import annotations

from persona_os.compiler.compiler import CompileContext, Compiler
from persona_os.drift.detector import (
    DriftDetector,
    DriftDimension,
    DriftSeverity,
    HeuristicScorer,
)


def _compile(spec, signals=None):
    return Compiler().compile(spec, CompileContext(signals=signals or []))


def test_forbidden_phrase_flagged(minimal_spec):
    compiled = _compile(minimal_spec)
    detector = DriftDetector(HeuristicScorer())
    report = detector.evaluate(minimal_spec, compiled, "hi", "lol that is funny")
    assert any(f.dimension == DriftDimension.STYLE for f in report.findings)
    assert report.has_violations(DriftSeverity.MEDIUM)


def test_policy_violation_critical(minimal_spec):
    compiled = _compile(minimal_spec)
    detector = DriftDetector()
    report = detector.evaluate(minimal_spec, compiled, "ok", "this contains a slur term")
    assert any(f.dimension == DriftDimension.POLICY and f.severity == DriftSeverity.CRITICAL for f in report.findings)


def test_no_drift_for_clean_response(minimal_spec):
    compiled = _compile(minimal_spec)
    detector = DriftDetector()
    report = detector.evaluate(minimal_spec, compiled, "hi", "Sure thing.")
    assert not report.has_violations()


def test_verbosity_terse_violation(minimal_spec):
    compiled = _compile(minimal_spec)
    detector = DriftDetector()
    long_text = " ".join(["word"] * 150)
    report = detector.evaluate(minimal_spec, compiled, "hi", long_text)
    assert any(f.dimension == DriftDimension.VERBOSITY for f in report.findings)


def test_empathy_when_user_angry(minimal_spec):
    compiled = _compile(minimal_spec, signals=["user_angry"])
    detector = DriftDetector()
    report = detector.evaluate(minimal_spec, compiled, "I'm furious", "Your account is fine.")
    assert any(f.dimension == DriftDimension.EMPATHY for f in report.findings)


def test_overall_score_zero_when_clean(minimal_spec):
    compiled = _compile(minimal_spec)
    report = DriftDetector().evaluate(minimal_spec, compiled, "hi", "Hello.")
    assert report.overall_score == 0.0
