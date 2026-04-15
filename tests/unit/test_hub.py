"""Unit tests for persona_os.hub."""
from __future__ import annotations

import tempfile
from pathlib import Path

from persona_os.hub import HubClient, _parse_ref
from persona_os.spec.loader import load_persona


def test_parse_ref_with_version():
    org, name, ver = _parse_ref("acme/support@0.3.1")
    assert org == "acme"
    assert name == "support"
    assert ver == "0.3.1"


def test_parse_ref_without_version():
    org, name, ver = _parse_ref("acme/support")
    assert org == "acme"
    assert name == "support"
    assert ver == "latest"


def test_parse_ref_invalid():
    try:
        _parse_ref("not-a-valid-ref!!!")
        assert False, "Should have raised"
    except ValueError as e:
        assert "Invalid persona ref" in str(e)


def test_local_push_pull(tmp_path):
    registry = f"file://{tmp_path}"
    client = HubClient(registry=registry)
    spec = load_persona("examples/personas/support_agent.yaml")
    persona_path = Path("examples/personas/support_agent.yaml")

    ref = client.push(persona_path, spec)
    assert "support_agent" in ref

    out_dir = tmp_path / "pulled"
    pulled = client.pull(f"local/support_agent@{spec.metadata.version}", out_dir)
    assert pulled.exists()
    assert "support_agent" in pulled.read_text()


def test_local_pull_latest(tmp_path):
    registry = f"file://{tmp_path}"
    client = HubClient(registry=registry)
    spec = load_persona("examples/personas/support_agent.yaml")
    persona_path = Path("examples/personas/support_agent.yaml")

    client.push(persona_path, spec)

    out_dir = tmp_path / "latest"
    pulled = client.pull("local/support_agent", out_dir)
    assert pulled.exists()


def test_local_search(tmp_path):
    registry = f"file://{tmp_path}"
    client = HubClient(registry=registry)
    spec = load_persona("examples/personas/support_agent.yaml")
    persona_path = Path("examples/personas/support_agent.yaml")
    client.push(persona_path, spec)

    results = client.search("support")
    assert len(results) >= 1
    assert any("support_agent" in r["ref"] for r in results)


def test_local_search_no_match(tmp_path):
    registry = f"file://{tmp_path}"
    client = HubClient(registry=registry)
    results = client.search("nonexistent_xyz")
    assert results == []


def test_local_pull_not_found(tmp_path):
    registry = f"file://{tmp_path}"
    client = HubClient(registry=registry)
    try:
        client.pull("acme/nonexistent@1.0.0", tmp_path)
        assert False, "Should have raised"
    except FileNotFoundError:
        pass
