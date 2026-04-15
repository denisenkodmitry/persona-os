"""Tests for persona_os.versioning — VersionStore and CLI commands."""
from __future__ import annotations

import pytest
from pathlib import Path
from typer.testing import CliRunner

from persona_os.cli.main import app
from persona_os.spec.models import Identity, Metadata, PersonaSpec, Style
from persona_os.versioning import VersionStore, VersionTag


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _make_spec(name: str = "support-agent", version: str = "0.1.0") -> PersonaSpec:
    return PersonaSpec(
        metadata=Metadata(name=name, version=version),
        identity=Identity(role="customer support specialist"),
        style=Style(),
    )


@pytest.fixture
def store(tmp_path: Path) -> VersionStore:
    return VersionStore(tmp_path / "versions")


@pytest.fixture
def spec() -> PersonaSpec:
    return _make_spec()


# ---------------------------------------------------------------------------
# VersionStore.tag
# ---------------------------------------------------------------------------


def test_tag_creates_snapshot(store: VersionStore, spec: PersonaSpec, tmp_path: Path) -> None:
    vtag = store.tag(spec, "v1.0.0")
    assert vtag.tag == "v1.0.0"
    assert vtag.persona_name == "support-agent"
    assert vtag.persona_version == "0.1.0"
    snap = Path(vtag.path)
    assert snap.exists()
    assert "support" in snap.read_text(encoding="utf-8")


def test_tag_stores_message(store: VersionStore, spec: PersonaSpec) -> None:
    vtag = store.tag(spec, "v1.0.0", message="tuned empathy rules")
    assert vtag.message == "tuned empathy rules"


def test_tag_duplicate_raises(store: VersionStore, spec: PersonaSpec) -> None:
    store.tag(spec, "v1.0.0")
    with pytest.raises(ValueError, match="already exists"):
        store.tag(spec, "v1.0.0")


def test_tag_invalid_format_raises(store: VersionStore, spec: PersonaSpec) -> None:
    with pytest.raises(ValueError, match="Invalid tag"):
        store.tag(spec, "bad tag!")


def test_tag_valid_formats(store: VersionStore, spec: PersonaSpec) -> None:
    store.tag(spec, "v1.0.0")
    store.tag(spec, "stable")
    store.tag(spec, "release-2026.04.14")
    assert len(store.list(spec.metadata.name)) == 3


# ---------------------------------------------------------------------------
# VersionStore.list
# ---------------------------------------------------------------------------


def test_list_empty_returns_empty(store: VersionStore) -> None:
    assert store.list("nonexistent") == []


def test_list_returns_in_insertion_order(store: VersionStore, spec: PersonaSpec) -> None:
    store.tag(spec, "v0.1.0")
    store.tag(spec, "v0.2.0")
    store.tag(spec, "v1.0.0")
    tags = store.list(spec.metadata.name)
    assert [t.tag for t in tags] == ["v0.1.0", "v0.2.0", "v1.0.0"]


# ---------------------------------------------------------------------------
# VersionStore.checkout
# ---------------------------------------------------------------------------


def test_checkout_returns_spec(store: VersionStore, spec: PersonaSpec) -> None:
    store.tag(spec, "v1.0.0")
    restored = store.checkout(spec.metadata.name, "v1.0.0")
    assert restored.metadata.name == spec.metadata.name
    assert restored.identity.role == spec.identity.role


def test_checkout_missing_raises(store: VersionStore) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        store.checkout("support-agent", "v99.0.0")


# ---------------------------------------------------------------------------
# VersionStore.delete_tag
# ---------------------------------------------------------------------------


def test_delete_removes_tag(store: VersionStore, spec: PersonaSpec) -> None:
    store.tag(spec, "v1.0.0")
    store.delete_tag(spec.metadata.name, "v1.0.0")
    assert not store.exists(spec.metadata.name, "v1.0.0")
    assert store.list(spec.metadata.name) == []


def test_delete_missing_raises(store: VersionStore) -> None:
    with pytest.raises(FileNotFoundError):
        store.delete_tag("support-agent", "v99.0.0")


# ---------------------------------------------------------------------------
# VersionStore.exists
# ---------------------------------------------------------------------------


def test_exists_true_and_false(store: VersionStore, spec: PersonaSpec) -> None:
    assert not store.exists(spec.metadata.name, "v1.0.0")
    store.tag(spec, "v1.0.0")
    assert store.exists(spec.metadata.name, "v1.0.0")


# ---------------------------------------------------------------------------
# CLI: persona version tag
# ---------------------------------------------------------------------------

runner = CliRunner()


def test_cli_version_tag(tmp_path: Path) -> None:
    spec_file = tmp_path / "support.yaml"
    spec = _make_spec()
    from persona_os.spec.loader import dump_persona
    dump_persona(spec, spec_file)

    store_dir = tmp_path / "store"
    result = runner.invoke(
        app,
        ["version", "tag", str(spec_file), "v1.0.0", "--store", str(store_dir), "--message", "first release"],
    )
    assert result.exit_code == 0, result.output
    assert "Tagged" in result.output
    assert "v1.0.0" in result.output


def test_cli_version_tag_duplicate_fails(tmp_path: Path) -> None:
    spec_file = tmp_path / "support.yaml"
    spec = _make_spec()
    from persona_os.spec.loader import dump_persona
    dump_persona(spec, spec_file)

    store_dir = tmp_path / "store"
    runner.invoke(app, ["version", "tag", str(spec_file), "v1.0.0", "--store", str(store_dir)])
    result = runner.invoke(app, ["version", "tag", str(spec_file), "v1.0.0", "--store", str(store_dir)])
    assert result.exit_code == 1
    assert "already exists" in result.output


# ---------------------------------------------------------------------------
# CLI: persona version list
# ---------------------------------------------------------------------------


def test_cli_version_list(tmp_path: Path) -> None:
    spec = _make_spec()
    store = VersionStore(tmp_path / "store")
    store.tag(spec, "v0.1.0", message="initial")
    store.tag(spec, "v1.0.0", message="stable")

    result = runner.invoke(
        app,
        ["version", "list", spec.metadata.name, "--store", str(tmp_path / "store")],
    )
    assert result.exit_code == 0, result.output
    assert "v0.1.0" in result.output
    assert "v1.0.0" in result.output


def test_cli_version_list_json(tmp_path: Path) -> None:
    spec = _make_spec()
    store = VersionStore(tmp_path / "store")
    store.tag(spec, "v1.0.0")

    result = runner.invoke(
        app,
        ["version", "list", spec.metadata.name, "--store", str(tmp_path / "store"), "--json"],
    )
    assert result.exit_code == 0, result.output
    data = json_from_output(result.output)
    assert isinstance(data, list)
    assert data[0]["tag"] == "v1.0.0"


def json_from_output(output: str) -> object:
    import json
    # Rich may add extra whitespace; find the first '[' or '{'
    for i, ch in enumerate(output):
        if ch in ("{", "["):
            return json.loads(output[i:])
    raise ValueError("No JSON found in output")


def test_cli_version_list_empty(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["version", "list", "nobody", "--store", str(tmp_path / "store")],
    )
    assert result.exit_code == 0
    assert "No tags found" in result.output


# ---------------------------------------------------------------------------
# CLI: persona version checkout
# ---------------------------------------------------------------------------


def test_cli_version_checkout_to_file(tmp_path: Path) -> None:
    spec = _make_spec()
    store = VersionStore(tmp_path / "store")
    store.tag(spec, "v1.0.0")

    out_file = tmp_path / "restored.yaml"
    result = runner.invoke(
        app,
        [
            "version", "checkout", spec.metadata.name, "v1.0.0",
            "--store", str(tmp_path / "store"),
            "--out", str(out_file),
        ],
    )
    assert result.exit_code == 0, result.output
    assert out_file.exists()
    assert "support" in out_file.read_text()


def test_cli_version_checkout_missing_fails(tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["version", "checkout", "support-agent", "v99.0.0", "--store", str(tmp_path / "store")],
    )
    assert result.exit_code == 1
    assert "not found" in result.output.lower()


# ---------------------------------------------------------------------------
# CLI: persona version diff
# ---------------------------------------------------------------------------


def test_cli_version_diff(tmp_path: Path) -> None:
    spec_a = _make_spec(version="0.1.0")
    spec_b = _make_spec(version="0.2.0")
    store = VersionStore(tmp_path / "store")
    store.tag(spec_a, "v0.1.0")
    store.tag(spec_b, "v0.2.0")

    result = runner.invoke(
        app,
        ["version", "diff", spec_a.metadata.name, "v0.1.0", "v0.2.0",
         "--store", str(tmp_path / "store")],
    )
    assert result.exit_code == 0, result.output


def test_cli_version_diff_semantic(tmp_path: Path) -> None:
    spec_a = _make_spec(version="0.1.0")
    spec_b = _make_spec(version="0.2.0")
    store = VersionStore(tmp_path / "store")
    store.tag(spec_a, "v0.1.0")
    store.tag(spec_b, "v0.2.0")

    result = runner.invoke(
        app,
        ["version", "diff", spec_a.metadata.name, "v0.1.0", "v0.2.0",
         "--store", str(tmp_path / "store"), "--semantic"],
    )
    assert result.exit_code == 0, result.output
    # Semantic diff should mention similarity or sections
    assert result.output.strip()
