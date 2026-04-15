"""Behavior versioning for Persona OS.

Provides Git-style tagging and checkout of persona specs stored in a
directory. Each "version" is a snapshot YAML saved under
``<store_dir>/<persona_name>/<tag>.yaml``.

This is intentionally lightweight — it does not require a database,
not a real VCS, just a directory convention. For richer history use
an artifact store (see ``persona_os.history``).

CLI::

    persona version tag support.yaml v1.0.0
    persona version list support.yaml
    persona version checkout support.yaml v0.9.0 --out support_old.yaml
    persona version diff support.yaml v0.9.0 v1.0.0

Python::

    from persona_os.versioning import VersionStore

    store = VersionStore(".persona_versions")
    store.tag(spec, "v1.0.0", message="tuned empathy rules")
    tags = store.list("support-agent")
    old_spec = store.checkout("support-agent", "v0.9.0")
"""
from __future__ import annotations

import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from persona_os.spec.loader import load_persona
from persona_os.spec.models import PersonaSpec


class VersionTag(BaseModel):
    """Metadata record for one tagged version."""

    model_config = ConfigDict(extra="forbid")

    tag: str
    persona_name: str
    persona_version: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    message: str | None = None
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class VersionStore:
    """Directory-based version store for persona YAML snapshots.

    Layout::

        <root>/
          <persona_name>/
            <tag>.yaml          ← frozen spec snapshot
            .index.yaml         ← tag metadata list

    Args:
        root: Directory to store versions in. Created automatically.
    """

    _INDEX = ".index.yaml"

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------

    def tag(
        self,
        spec: PersonaSpec,
        tag: str,
        message: str | None = None,
    ) -> VersionTag:
        """Save a snapshot of *spec* under *tag*.

        Args:
            spec:    The persona spec to snapshot.
            tag:     Version tag string, e.g. ``"v1.0.0"`` or ``"stable"``.
            message: Optional human note (like a commit message).

        Returns:
            The created :class:`VersionTag`.

        Raises:
            ValueError: if *tag* already exists for this persona.
        """
        _validate_tag(tag)
        name = spec.metadata.name
        tag_dir = self._persona_dir(name)
        snap_path = tag_dir / f"{tag}.yaml"
        if snap_path.exists():
            raise ValueError(f"Tag {tag!r} already exists for persona {name!r}.")

        # Write snapshot
        snap_path.write_text(
            yaml.dump(spec.to_dict(), default_flow_style=False, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

        vtag = VersionTag(
            tag=tag,
            persona_name=name,
            persona_version=spec.metadata.version,
            message=message,
            path=str(snap_path),
        )
        self._append_index(name, vtag)
        return vtag

    def list(self, persona_name: str) -> list[VersionTag]:
        """Return all tags for *persona_name*, oldest first."""
        index = self._read_index(persona_name)
        return index

    def checkout(self, persona_name: str, tag: str) -> PersonaSpec:
        """Load the spec snapshot for *persona_name* at *tag*.

        Raises:
            FileNotFoundError: if the tag does not exist.
        """
        snap_path = self._persona_dir(persona_name) / f"{tag}.yaml"
        if not snap_path.exists():
            raise FileNotFoundError(
                f"Version {tag!r} not found for persona {persona_name!r}."
            )
        return load_persona(snap_path)

    def delete_tag(self, persona_name: str, tag: str) -> None:
        """Remove a tag snapshot.

        Raises:
            FileNotFoundError: if the tag does not exist.
        """
        snap_path = self._persona_dir(persona_name) / f"{tag}.yaml"
        if not snap_path.exists():
            raise FileNotFoundError(
                f"Version {tag!r} not found for persona {persona_name!r}."
            )
        snap_path.unlink()
        # Remove from index
        index = self._read_index(persona_name)
        index = [t for t in index if t.tag != tag]
        self._write_index(persona_name, index)

    def exists(self, persona_name: str, tag: str) -> bool:
        """Return True if *tag* exists for *persona_name*."""
        return (self._persona_dir(persona_name) / f"{tag}.yaml").exists()

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    def _persona_dir(self, name: str) -> Path:
        d = self._root / name
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _read_index(self, name: str) -> list[VersionTag]:
        index_path = self._persona_dir(name) / self._INDEX
        if not index_path.exists():
            return []
        raw = yaml.safe_load(index_path.read_text(encoding="utf-8")) or []
        return [VersionTag.model_validate(r) for r in raw]

    def _write_index(self, name: str, tags: list[VersionTag]) -> None:
        index_path = self._persona_dir(name) / self._INDEX
        data = [t.model_dump(mode="json") for t in tags]
        index_path.write_text(
            yaml.dump(data, default_flow_style=False, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    def _append_index(self, name: str, vtag: VersionTag) -> None:
        existing = self._read_index(name)
        existing.append(vtag)
        self._write_index(name, existing)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


_TAG_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._\-]{0,63}$")


def _validate_tag(tag: str) -> None:
    if not _TAG_RE.match(tag):
        raise ValueError(
            f"Invalid tag {tag!r}. Tags must start with alphanumeric, "
            "contain only a-z A-Z 0-9 . _ - and be at most 64 chars."
        )


__all__ = ["VersionStore", "VersionTag"]
