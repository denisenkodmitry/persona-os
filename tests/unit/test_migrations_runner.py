"""Unit tests for persona_os.migrations runner API (runner.py).

Covers: _version_tuple, _detect_version, individual migrations, MigrationRunner.run(),
MigrationReport, and CLI `persona migrate` command.
"""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from persona_os.cli.main import app
from persona_os.migrations.builtin import ALL_MIGRATIONS, R_0_1_0_to_0_2_0, R_0_2_0_to_0_3_0
from persona_os.migrations.runner import (
    MigrationReport,
    MigrationRunner,
    MigrationStep,
    _detect_version,
    _version_tuple,
)

cli_runner = CliRunner()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _raw_v010() -> dict:
    return {
        "metadata": {"name": "agent", "version": "0.1.0"},
        "identity": {"role": "helper"},
        "style": {"tone": "Friendly"},
        "rules": [],
    }


def _raw_v020() -> dict:
    raw = _raw_v010()
    raw["schema_version"] = "0.2.0"
    return raw


def _raw_v030() -> dict:
    raw = _raw_v010()
    raw["schema_version"] = "0.3.0"
    raw["style"]["tone"] = "friendly"
    return raw


# ---------------------------------------------------------------------------
# _version_tuple
# ---------------------------------------------------------------------------


def test_version_tuple_parsing():
    assert _version_tuple("1.2.3") == (1, 2, 3)


def test_version_tuple_two_parts():
    assert _version_tuple("0.1") == (0, 1)


def test_version_tuple_invalid_returns_zeros():
    assert _version_tuple("abc") == (0, 0, 0)


# ---------------------------------------------------------------------------
# _detect_version
# ---------------------------------------------------------------------------


def test_detect_version_from_schema_version_field():
    raw = {"schema_version": "0.2.0", "metadata": {"version": "0.1.0"}}
    assert _detect_version(raw) == "0.2.0"


def test_detect_version_fallback_to_metadata_version():
    raw = {"metadata": {"version": "0.1.5"}}
    assert _detect_version(raw) == "0.1.5"


def test_detect_version_default():
    assert _detect_version({}) == "0.1.0"


# ---------------------------------------------------------------------------
# Individual migrations
# ---------------------------------------------------------------------------


def test_m_0_1_0_to_0_2_0_stamps_schema_version():
    m = R_0_1_0_to_0_2_0()
    result = m.up(_raw_v010())
    assert result["schema_version"] == "0.2.0"


def test_m_0_1_0_to_0_2_0_does_not_mutate_input():
    m = R_0_1_0_to_0_2_0()
    raw = _raw_v010()
    original = copy.deepcopy(raw)
    m.up(raw)
    assert raw == original


def test_m_0_2_0_to_0_3_0_normalises_tone():
    m = R_0_2_0_to_0_3_0()
    raw = _raw_v020()
    raw["style"]["tone"] = "PROFESSIONAL"
    result = m.up(raw)
    assert result["style"]["tone"] == "professional"


def test_m_0_2_0_to_0_3_0_no_change_when_tone_already_lowercase():
    m = R_0_2_0_to_0_3_0()
    raw = _raw_v020()
    raw["style"]["tone"] = "friendly"
    result = m.up(raw)
    assert result["style"]["tone"] == "friendly"
    assert result["schema_version"] == "0.3.0"


def test_m_0_2_0_to_0_3_0_stamps_schema_version():
    m = R_0_2_0_to_0_3_0()
    result = m.up(_raw_v020())
    assert result["schema_version"] == "0.3.0"


# ---------------------------------------------------------------------------
# MigrationRunner.run()
# ---------------------------------------------------------------------------


def test_runner_applies_migrations_in_order():
    runner = MigrationRunner(ALL_MIGRATIONS)
    raw = _raw_v010()
    report = runner.run(raw)
    assert report.final_raw["schema_version"] == "0.3.0"
    assert report.applied_count == 2


def test_runner_skips_already_applied():
    """raw with schema_version=0.2.0 — only the 0_3_0 migration is applied."""
    runner = MigrationRunner(ALL_MIGRATIONS)
    raw = _raw_v020()
    report = runner.run(raw)
    assert report.applied_count == 1
    assert report.final_raw["schema_version"] == "0.3.0"


def test_runner_stops_at_target_version():
    runner = MigrationRunner(ALL_MIGRATIONS)
    raw = _raw_v010()
    report = runner.run(raw, target_version="0.2.0")
    assert report.final_raw.get("schema_version") == "0.2.0"
    assert report.applied_count == 1


def test_runner_no_op_on_current_version():
    """raw already at 0.3.0 — applied_count should be 0."""
    runner = MigrationRunner(ALL_MIGRATIONS)
    raw = _raw_v030()
    report = runner.run(raw)
    assert report.applied_count == 0


def test_runner_does_not_mutate_input():
    runner = MigrationRunner(ALL_MIGRATIONS)
    raw = _raw_v010()
    original = copy.deepcopy(raw)
    runner.run(raw)
    assert raw == original


# ---------------------------------------------------------------------------
# MigrationReport
# ---------------------------------------------------------------------------


def test_migration_report_to_dict():
    runner = MigrationRunner(ALL_MIGRATIONS)
    raw = _raw_v010()
    report = runner.run(raw)
    d = report.to_dict()
    assert d["source_version"] == "0.1.0"
    assert d["target_version"] == "0.3.0"
    assert d["applied_count"] == 2
    assert isinstance(d["steps"], list)
    assert len(d["steps"]) == 2
    step = d["steps"][0]
    assert "from" in step
    assert "to" in step
    assert "applied" in step
    assert "changed" in step
    assert "description" in step


def test_migration_report_changed_count():
    runner = MigrationRunner(ALL_MIGRATIONS)
    raw = _raw_v010()
    report = runner.run(raw)
    # Both migrations stamp schema_version so both change the dict
    assert report.changed_count == 2


# ---------------------------------------------------------------------------
# CLI: persona migrate
# ---------------------------------------------------------------------------


@pytest.fixture()
def persona_yaml(tmp_path: Path) -> Path:
    """Write a minimal v0.1.0 persona YAML to a temp file."""
    content = {
        "metadata": {"name": "test_agent", "version": "0.1.0"},
        "identity": {"role": "tester"},
        "style": {"tone": "FORMAL"},
        "rules": [],
    }
    p = tmp_path / "agent.yaml"
    p.write_text(yaml.dump(content), encoding="utf-8")
    return p


def test_cli_migrate_dry_run(persona_yaml: Path):
    result = cli_runner.invoke(app, ["migrate", str(persona_yaml), "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "Dry run" in result.output


def test_cli_migrate_dry_run_shows_yaml(persona_yaml: Path):
    result = cli_runner.invoke(app, ["migrate", str(persona_yaml), "--dry-run"])
    assert result.exit_code == 0
    # Dry run should print the migrated YAML
    assert "schema_version" in result.output


def test_cli_migrate_to_file(persona_yaml: Path, tmp_path: Path):
    out = tmp_path / "migrated.yaml"
    result = cli_runner.invoke(app, ["migrate", str(persona_yaml), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert out.exists()
    migrated = yaml.safe_load(out.read_text())
    assert migrated["schema_version"] == "0.3.0"


def test_cli_migrate_overwrites_in_place(persona_yaml: Path):
    result = cli_runner.invoke(app, ["migrate", str(persona_yaml)])
    assert result.exit_code == 0, result.output
    migrated = yaml.safe_load(persona_yaml.read_text())
    assert migrated["schema_version"] == "0.3.0"


def test_cli_migrate_already_up_to_date(tmp_path: Path):
    content = {"schema_version": "0.3.0", "metadata": {"name": "x"}, "identity": {"role": "y"}}
    p = tmp_path / "current.yaml"
    p.write_text(yaml.dump(content), encoding="utf-8")
    result = cli_runner.invoke(app, ["migrate", str(p)])
    assert result.exit_code == 0
    assert "up to date" in result.output.lower()


def test_cli_migrate_json_output(persona_yaml: Path):
    result = cli_runner.invoke(app, ["migrate", str(persona_yaml), "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    import json

    data = json.loads(result.output)
    assert "source_version" in data
    assert "applied_count" in data


def test_cli_migrate_to_specific_version(persona_yaml: Path, tmp_path: Path):
    out = tmp_path / "partial.yaml"
    result = cli_runner.invoke(app, ["migrate", str(persona_yaml), "--to", "0.2.0", "--out", str(out)])
    assert result.exit_code == 0, result.output
    migrated = yaml.safe_load(out.read_text())
    assert migrated["schema_version"] == "0.2.0"
