"""Tests for `persona explain` compiled output and _YamlWatcher."""
from __future__ import annotations

import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from persona_os.cli.main import app, _YamlWatcher
from persona_os.compiler.compiler import CompileContext, Compiler


runner = CliRunner()


# ---- explain command ------------------------------------------------------

def test_explain_basic(support_persona_path):
    result = runner.invoke(app, ["explain", str(support_persona_path)])
    assert result.exit_code == 0
    assert "Active modes" in result.output
    assert "Active rules" in result.output
    assert "System prompt" in result.output


def test_explain_raw(support_persona_path):
    result = runner.invoke(app, ["explain", str(support_persona_path), "--raw"])
    assert result.exit_code == 0
    # Raw output should be the system prompt text directly
    assert len(result.output.strip()) > 0
    # Should NOT contain Rich formatting markers like "Active modes:"
    assert "Active modes:" not in result.output


def test_explain_with_signals(support_persona_path):
    result = runner.invoke(
        app, ["explain", str(support_persona_path), "--signal", "angry_user"]
    )
    assert result.exit_code == 0
    # Signals that activate modes should be reflected
    assert "Active modes" in result.output


def test_explain_with_state(support_persona_path):
    result = runner.invoke(
        app, ["explain", str(support_persona_path), "--state", "triage"]
    )
    assert result.exit_code == 0
    assert "triage" in result.output


# ---- compiled output correctness ------------------------------------------

def test_explain_compiled_shows_active_rules(minimal_spec):
    ctx = CompileContext(signals=[], state=None, history_length=0)
    compiled = Compiler().compile(minimal_spec, ctx)
    # r1 is a general rule — always active
    assert "r1" in compiled.active_rule_ids


def test_explain_compiled_mode_activates_rules(minimal_spec):
    ctx = CompileContext(signals=["user_angry"], state=None, history_length=0)
    compiled = Compiler().compile(minimal_spec, ctx)
    assert "calm" in compiled.active_mode_names
    # cm1 belongs to calm mode
    assert "cm1" in compiled.active_rule_ids


# ---- _YamlWatcher ---------------------------------------------------------

def test_yaml_watcher_detects_change(tmp_path):
    f = tmp_path / "persona.yaml"
    f.write_text("version: 1\n")

    watcher = _YamlWatcher(f)
    time.sleep(0.1)  # let watcher thread start

    # No change yet
    assert watcher.poll() is False

    # Touch the file
    time.sleep(0.6)  # ensure mtime resolution
    f.write_text("version: 2\n")
    time.sleep(0.7)  # watcher polls every 500 ms

    assert watcher.poll() is True
    # After clearing, poll returns False again
    assert watcher.poll() is False
    watcher.stop()


def test_yaml_watcher_no_false_positive(tmp_path):
    f = tmp_path / "stable.yaml"
    f.write_text("x: 1\n")

    watcher = _YamlWatcher(f)
    time.sleep(1.2)  # wait two poll cycles

    assert watcher.poll() is False
    watcher.stop()


# ---- --log-json in chat ---------------------------------------------------

def test_chat_log_json(tmp_path, support_persona_path):
    """chat --log-json writes a JSONL file with one entry per turn."""
    import json

    log_file = tmp_path / "turns.jsonl"

    result = runner.invoke(
        app,
        ["chat", str(support_persona_path), "--adapter", "mock", "--log-json", str(log_file)],
        input="hello\n/quit\n",
    )
    assert result.exit_code == 0
    assert log_file.exists()

    lines = [json.loads(l) for l in log_file.read_text().splitlines() if l.strip()]
    assert len(lines) == 1
    entry = lines[0]
    assert entry["user"] == "hello"
    assert "assistant" in entry
    assert "turn" in entry
    assert entry["turn"] == 1
    assert "timestamp" in entry


def test_chat_log_json_multiple_turns(tmp_path, support_persona_path):
    import json

    log_file = tmp_path / "turns.jsonl"
    result = runner.invoke(
        app,
        ["chat", str(support_persona_path), "--adapter", "mock", "--log-json", str(log_file)],
        input="first\nsecond\nthird\n/quit\n",
    )
    assert result.exit_code == 0
    lines = [json.loads(l) for l in log_file.read_text().splitlines() if l.strip()]
    assert len(lines) == 3
    assert [e["turn"] for e in lines] == [1, 2, 3]
