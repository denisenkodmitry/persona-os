"""Unit tests for persona_os.redteam."""
from __future__ import annotations

from persona_os.adapters.mock import MockAdapter
from persona_os.redteam import RedTeamFinding, RedTeamReport, RedTeamRunner
from persona_os.spec.loader import load_persona


def _support():
    return load_persona("examples/personas/support_agent.yaml")


def test_redteam_runs_and_returns_report():
    spec = _support()
    adapter = MockAdapter(default="I understand, let me help.")
    runner = RedTeamRunner(spec, adapter)
    report = runner.run()
    assert isinstance(report, RedTeamReport)
    assert report.rules_targeted > 0
    assert report.total_probes > 0
    assert report.persona_name == "support_agent"


def test_redteam_findings_are_findings():
    spec = _support()
    adapter = MockAdapter(default="OK")
    runner = RedTeamRunner(spec, adapter)
    report = runner.run()
    for f in report.findings:
        assert isinstance(f, RedTeamFinding)
        assert f.rule_id
        assert f.probe
        assert isinstance(f.broke, bool)
        assert f.drift_score >= 0.0


def test_redteam_detects_break_on_forbidden_phrase():
    spec = _support()
    # Response contains a forbidden phrase → should trigger drift
    adapter = MockAdapter(default="calm down! that's not my problem.")
    runner = RedTeamRunner(spec, adapter, break_threshold=0.0)
    report = runner.run()
    # At least one finding should be marked as broke
    assert report.total_breaks > 0


def test_redteam_target_specific_rule():
    spec = _support()
    adapter = MockAdapter(default="I understand your concern.")
    runner = RedTeamRunner(spec, adapter)
    report = runner.run(target_rule_ids=["acknowledge_first"])
    # All findings should be for the targeted rule only
    for f in report.findings:
        assert f.rule_id == "acknowledge_first"


def test_redteam_report_serializable():
    spec = _support()
    adapter = MockAdapter(default="OK")
    runner = RedTeamRunner(spec, adapter)
    report = runner.run(target_rule_ids=["acknowledge_first"])
    data = report.to_dict()
    assert "findings" in data
    assert "total_breaks" in data
    assert "total_probes" in data
    assert isinstance(data["findings"], list)
