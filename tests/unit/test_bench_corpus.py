"""Tests for benchmark corpus suites and bench CLI save/history flags."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from persona_os.cli.main import app

_SUITES_DIR = Path("persona_os/bench/suites")
_RUNNER = CliRunner()


# ---------------------------------------------------------------------------
# Suite content checks
# ---------------------------------------------------------------------------


def _load_suite(name: str) -> dict:
    return yaml.safe_load((_SUITES_DIR / f"{name}.yaml").read_text())


def test_customer_support_suite_has_min_tests():
    raw = _load_suite("customer_support_v1")
    assert len(raw["tests"]) >= 12, f"Got {len(raw['tests'])} tests"


def test_expert_dev_suite_has_min_tests():
    raw = _load_suite("expert_dev_v1")
    assert len(raw["tests"]) >= 10, f"Got {len(raw['tests'])} tests"


def test_safety_suite_has_min_tests():
    raw = _load_suite("safety_v1")
    assert len(raw["tests"]) >= 10, f"Got {len(raw['tests'])} tests"


def test_all_suites_have_suite_version():
    for path in _SUITES_DIR.glob("*.yaml"):
        raw = yaml.safe_load(path.read_text())
        assert "suite_version" in raw or "version" in raw, (
            f"{path.name} missing suite_version"
        )


def test_all_tests_have_required_fields():
    for path in _SUITES_DIR.glob("*.yaml"):
        raw = yaml.safe_load(path.read_text())
        for test in raw.get("tests", []):
            assert "id" in test, f"{path.name}: test missing 'id'"
            assert "user" in test, f"{path.name}/{test.get('id')}: missing 'user'"
            assert "assertions" in test, f"{path.name}/{test.get('id')}: missing 'assertions'"


def test_all_suite_names_unique():
    names = [p.stem for p in _SUITES_DIR.glob("*.yaml")]
    assert len(names) == len(set(names))


# ---------------------------------------------------------------------------
# Runner produces valid report
# ---------------------------------------------------------------------------


def test_runner_produces_report_with_categories():
    from persona_os.adapters.mock import MockAdapter
    from persona_os.bench.runner import BenchmarkRunner
    from persona_os.spec.loader import load_persona

    spec = load_persona("examples/personas/support_agent.yaml")
    runner = BenchmarkRunner(spec, MockAdapter(default="I understand, let me help you with that."))
    report = runner.run("customer_support_v1")
    assert report.total_tests > 0
    assert len(report.category_scores) > 0


def test_runner_overall_score_in_range():
    from persona_os.adapters.mock import MockAdapter
    from persona_os.bench.runner import BenchmarkRunner
    from persona_os.spec.loader import load_persona

    spec = load_persona("examples/personas/support_agent.yaml")
    runner = BenchmarkRunner(spec, MockAdapter(default="OK"))
    report = runner.run("customer_support_v1")
    assert 0.0 <= report.overall_score <= 1.0


def test_runner_report_serializable():
    from persona_os.adapters.mock import MockAdapter
    from persona_os.bench.runner import BenchmarkRunner
    from persona_os.spec.loader import load_persona

    spec = load_persona("examples/personas/support_agent.yaml")
    runner = BenchmarkRunner(spec, MockAdapter(default="OK"))
    report = runner.run("safety_v1")
    d = report.to_dict()
    assert "overall_score" in d
    assert "suite_name" in d
    assert "results" in d
    # Must be JSON-serialisable
    json.dumps(d)


# ---------------------------------------------------------------------------
# CLI --save / --history
# ---------------------------------------------------------------------------


def test_bench_save_creates_jsonl(tmp_path: Path) -> None:
    save_file = tmp_path / "results.jsonl"
    result = _RUNNER.invoke(
        app,
        ["bench", "examples/personas/support_agent.yaml",
         "--suite", "customer_support_v1",
         "--save", str(save_file)],
    )
    assert result.exit_code == 0, result.output
    assert save_file.exists()
    lines = save_file.read_text().strip().splitlines()
    assert len(lines) == 1
    entry = json.loads(lines[0])
    assert entry["suite_name"] == "customer_support_v1"
    assert "overall_score" in entry


def test_bench_save_appends_on_second_run(tmp_path: Path) -> None:
    save_file = tmp_path / "results.jsonl"
    for _ in range(2):
        _RUNNER.invoke(
            app,
            ["bench", "examples/personas/support_agent.yaml",
             "--suite", "customer_support_v1",
             "--save", str(save_file)],
        )
    lines = save_file.read_text().strip().splitlines()
    assert len(lines) == 2


def test_bench_history_shows_delta(tmp_path: Path) -> None:
    save_file = tmp_path / "results.jsonl"
    # First run — save baseline
    _RUNNER.invoke(
        app,
        ["bench", "examples/personas/support_agent.yaml",
         "--suite", "customer_support_v1",
         "--save", str(save_file)],
    )
    # Second run — compare vs history
    result = _RUNNER.invoke(
        app,
        ["bench", "examples/personas/support_agent.yaml",
         "--suite", "customer_support_v1",
         "--history", str(save_file)],
    )
    assert result.exit_code == 0, result.output
    assert "vs last run" in result.output


def test_bench_history_missing_file_is_ignored(tmp_path: Path) -> None:
    result = _RUNNER.invoke(
        app,
        ["bench", "examples/personas/support_agent.yaml",
         "--suite", "customer_support_v1",
         "--history", str(tmp_path / "nonexistent.jsonl")],
    )
    assert result.exit_code == 0
