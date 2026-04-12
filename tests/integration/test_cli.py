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


def test_cli_run_with_store(tmp_path):
    store = tmp_path / "runs.jsonl"
    result = runner.invoke(
        app,
        [
            "run",
            str(EX / "support_agent.yaml"),
            "hello",
            "--canned",
            "Hi there.",
            "--store",
            str(store),
            "--session",
            "s1",
            "--tag",
            "smoke",
        ],
    )
    assert result.exit_code == 0
    assert store.exists()
    # And the runs subcommand can read it back.
    listed = runner.invoke(app, ["runs", "list", str(store)])
    assert listed.exit_code == 0
    assert "support_agent" in listed.stdout


def test_cli_runs_query(tmp_path):
    store = tmp_path / "runs.jsonl"
    runner.invoke(
        app,
        [
            "run",
            str(EX / "support_agent.yaml"),
            "first",
            "--canned",
            "ok",
            "--store",
            str(store),
            "--session",
            "alpha",
        ],
    )
    runner.invoke(
        app,
        [
            "run",
            str(EX / "support_agent.yaml"),
            "second",
            "--canned",
            "ok",
            "--store",
            str(store),
            "--session",
            "beta",
        ],
    )
    result = runner.invoke(
        app, ["runs", "query", str(store), "--session", "alpha", "--json"]
    )
    assert result.exit_code == 0
    assert "first" in result.stdout
    assert "second" not in result.stdout


def test_cli_runs_export(tmp_path):
    store = tmp_path / "runs.jsonl"
    out = tmp_path / "out.jsonl"
    runner.invoke(
        app,
        [
            "run",
            str(EX / "support_agent.yaml"),
            "hello",
            "--canned",
            "ok",
            "--store",
            str(store),
        ],
    )
    result = runner.invoke(app, ["runs", "export", str(store), "--out", str(out)])
    assert result.exit_code == 0
    assert out.exists()
    assert out.read_text().strip()


def test_cli_migrate_dry_run(tmp_path):
    import shutil

    src = EX / "support_agent.yaml"
    target = tmp_path / "support_agent.yaml"
    shutil.copy(src, target)
    # The support_agent is 0.1.0, migrating to 0.3.0
    result = runner.invoke(app, ["migrate", str(target), "--to", "0.3.0", "--dry-run"])
    assert result.exit_code == 0
    # Should not have rewritten the file
    import yaml

    raw = yaml.safe_load(target.read_text())
    assert raw["metadata"]["version"] == "0.1.0"


def test_cli_migrate_write(tmp_path):
    import shutil

    src = EX / "support_agent.yaml"
    target = tmp_path / "support_agent.yaml"
    shutil.copy(src, target)
    out = tmp_path / "migrated.yaml"
    result = runner.invoke(app, ["migrate", str(target), "--to", "0.2.0", "--out", str(out)])
    assert result.exit_code == 0
    import yaml

    raw = yaml.safe_load(out.read_text())
    assert raw["metadata"]["version"] == "0.2.0"


def test_cli_lint_clean():
    result = runner.invoke(app, ["lint", str(EX / "support_agent.yaml")])
    assert result.exit_code == 0


def test_cli_lint_bad_strict():
    result = runner.invoke(
        app, ["lint", str(EX / "bad_persona.yaml"), "--strict"]
    )
    assert result.exit_code != 0


def test_cli_lint_json():
    result = runner.invoke(app, ["lint", str(EX / "bad_persona.yaml"), "--json"])
    import json

    data = json.loads(result.stdout)
    assert len(data["findings"]) >= 8


def test_cli_simulate(tmp_path):
    store = tmp_path / "runs.jsonl"
    # Populate some runs
    runner.invoke(
        app,
        ["run", str(EX / "support_agent.yaml"), "hello", "--canned", "OK", "--store", str(store)],
    )
    runner.invoke(
        app,
        ["run", str(EX / "support_agent.yaml"), "help me", "--canned", "OK", "--store", str(store)],
    )
    result = runner.invoke(
        app,
        ["simulate", str(EX / "support_agent_v2.yaml"), "--history", str(store), "--json"],
    )
    assert result.exit_code == 0
    import json

    data = json.loads(result.stdout)
    assert data["total_runs"] == 2


def test_cli_ab():
    result = runner.invoke(
        app,
        ["ab", str(EX / "support_agent.yaml"), str(EX / "support_agent_v2.yaml"), "--json"],
    )
    assert result.exit_code == 0
    import json

    data = json.loads(result.stdout)
    assert data["total_inputs"] == 3  # default corpus


def test_cli_replay(tmp_path):
    store = tmp_path / "runs.jsonl"
    runner.invoke(
        app,
        ["run", str(EX / "support_agent.yaml"), "hello", "--canned", "OK", "--store", str(store)],
    )
    # Get the run id
    import json

    list_result = runner.invoke(app, ["runs", "list", str(store), "--json"])
    runs = json.loads(list_result.stdout)
    run_id = runs[0]["id"][:8]

    result = runner.invoke(
        app,
        ["replay", str(store), run_id, "--persona", str(EX / "support_agent_v2.yaml")],
    )
    assert result.exit_code == 0
    assert "Replayed" in result.stdout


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
