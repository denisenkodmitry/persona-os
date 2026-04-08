"""CLI smoke tests using Typer's CliRunner."""
from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from persona_os.cli.main import app

runner = CliRunner()
EX = Path(__file__).resolve().parents[2] / "examples" / "personas"


def test_cli_validate_ok():
    result = runner.invoke(app, ["validate", str(EX / "support_agent.yaml")])
    assert result.exit_code == 0
    assert "OK" in result.stdout


def test_cli_inspect():
    result = runner.invoke(app, ["inspect", str(EX / "support_agent.yaml")])
    assert result.exit_code == 0
    assert "support_agent" in result.stdout


def test_cli_compile_json():
    result = runner.invoke(
        app,
        ["compile", str(EX / "support_agent.yaml"), "--signal", "user_angry", "--json"],
    )
    assert result.exit_code == 0
    assert "system_instruction" in result.stdout


def test_cli_diff():
    result = runner.invoke(
        app,
        ["diff", str(EX / "support_agent.yaml"), str(EX / "support_agent_v2.yaml")],
    )
    assert result.exit_code == 0
    assert "Persona diff" in result.stdout or "No semantic" in result.stdout


def test_cli_run_offline():
    result = runner.invoke(
        app,
        ["run", str(EX / "support_agent.yaml"), "hello there", "--canned", "Hi! How can I help?"],
    )
    assert result.exit_code == 0
    assert "Assistant" in result.stdout


def test_cli_init(tmp_path):
    p = tmp_path / "new.yaml"
    result = runner.invoke(app, ["init", str(p), "--name", "demo"])
    assert result.exit_code == 0
    assert p.exists()


def test_cli_drift_report():
    result = runner.invoke(
        app,
        [
            "drift-report",
            str(EX / "support_agent.yaml"),
            "--user",
            "I'm furious!",
            "--assistant",
            "calm down",
        ],
    )
    assert result.exit_code == 0
    assert "calm down" in result.stdout or "forbidden" in result.stdout.lower()
