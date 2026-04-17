"""Schema migration infrastructure for Persona OS YAML specs."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class Migration(ABC):
    """A single schema migration step."""

    from_version: str  # e.g. "0.1.0"
    to_version: str  # e.g. "0.2.0"

    @abstractmethod
    def up(self, raw: dict[str, Any]) -> dict[str, Any]:
        """Transform raw YAML dict from from_version to to_version.

        Must return a NEW dict (don't mutate input).
        """
        ...

    def describe(self) -> str:
        return f"Migrate {self.from_version} → {self.to_version}"


@dataclass
class MigrationStep:
    migration: Migration
    applied: bool
    changed: bool
    description: str


@dataclass
class MigrationReport:
    source_version: str
    target_version: str
    steps: list[MigrationStep] = field(default_factory=list)
    final_raw: dict[str, Any] = field(default_factory=dict)

    @property
    def applied_count(self) -> int:
        return sum(1 for s in self.steps if s.applied)

    @property
    def changed_count(self) -> int:
        return sum(1 for s in self.steps if s.changed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_version": self.source_version,
            "target_version": self.target_version,
            "applied_count": self.applied_count,
            "changed_count": self.changed_count,
            "steps": [
                {
                    "from": s.migration.from_version,
                    "to": s.migration.to_version,
                    "applied": s.applied,
                    "changed": s.changed,
                    "description": s.description,
                }
                for s in self.steps
            ],
        }


class MigrationRunner:
    """Applies migrations in version order to a raw YAML dict.

    Only linear migrations are supported (A→B→C, no branches).
    Migrations whose from_version < current are skipped.
    """

    def __init__(self, migrations: list[Migration]) -> None:
        # Sort by from_version using simple tuple comparison
        self._migrations = sorted(migrations, key=lambda m: _version_tuple(m.from_version))

    def run(
        self,
        raw: dict[str, Any],
        target_version: str | None = None,
    ) -> MigrationReport:
        """Apply all applicable migrations to *raw*.

        Args:
            raw: Raw YAML dict (as loaded by yaml.safe_load).
            target_version: Stop after reaching this version. None = apply all.

        Returns:
            MigrationReport with the transformed dict in .final_raw.
        """
        current = _detect_version(raw)
        report = MigrationReport(source_version=current, target_version=target_version or "latest")
        result = dict(raw)

        for migration in self._migrations:
            # Skip migrations we've already passed
            if _version_tuple(migration.from_version) < _version_tuple(current):
                continue
            # Stop if we've reached target
            if target_version and _version_tuple(migration.to_version) > _version_tuple(target_version):
                break

            before = dict(result)
            result = migration.up(result)
            changed = result != before
            report.steps.append(
                MigrationStep(
                    migration=migration,
                    applied=True,
                    changed=changed,
                    description=migration.describe(),
                )
            )

        report.final_raw = result
        report.target_version = _detect_version(result)
        return report


def _detect_version(raw: dict[str, Any]) -> str:
    """Extract schema_version from raw dict, default to '0.1.0'."""
    return str(raw.get("schema_version") or raw.get("metadata", {}).get("version") or "0.1.0")


def _version_tuple(version: str) -> tuple[int, ...]:
    """Convert '1.2.3' to (1, 2, 3) for comparison."""
    try:
        return tuple(int(x) for x in str(version).split("."))
    except ValueError:
        return (0, 0, 0)
