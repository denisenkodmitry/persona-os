"""Migration engine: Migration ABC, MigrationRunner, MigrationReport."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class MigrationStep(BaseModel):
    """One atomic change made by a migration."""

    model_config = ConfigDict(extra="forbid")

    path: str
    action: str  # "add", "remove", "rename", "change"
    detail: str


class MigrationReport(BaseModel):
    """Aggregate result of running migrations on a raw spec dict."""

    model_config = ConfigDict(extra="forbid")

    from_version: str
    to_version: str
    steps: list[MigrationStep] = Field(default_factory=list)
    applied_migrations: list[str] = Field(default_factory=list)

    @property
    def changed(self) -> bool:
        return len(self.steps) > 0

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class Migration(ABC):
    """Base class for a single version-to-version migration."""

    from_version: str
    to_version: str

    @abstractmethod
    def up(self, raw: dict[str, Any]) -> tuple[dict[str, Any], list[MigrationStep]]:
        """Transform *raw* from ``from_version`` to ``to_version``.

        Returns the transformed dict and a list of steps describing
        what changed.
        """
        ...

    @abstractmethod
    def describe(self) -> str:
        """Human-readable one-liner of what this migration does."""
        ...


def _version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("."))


class MigrationRunner:
    """Chain migrations from a source version to a target version."""

    def __init__(self, migrations: list[Migration] | None = None) -> None:
        self._migrations: list[Migration] = sorted(
            migrations or [],
            key=lambda m: _version_tuple(m.from_version),
        )

    def register(self, migration: Migration) -> None:
        self._migrations.append(migration)
        self._migrations.sort(key=lambda m: _version_tuple(m.from_version))

    def available_versions(self) -> list[str]:
        versions: set[str] = set()
        for m in self._migrations:
            versions.add(m.from_version)
            versions.add(m.to_version)
        return sorted(versions, key=_version_tuple)

    def migrate(
        self,
        raw: dict[str, Any],
        *,
        target_version: str | None = None,
    ) -> tuple[dict[str, Any], MigrationReport]:
        """Migrate *raw* from its current version to *target_version*.

        The current version is read from ``raw["metadata"]["version"]``.
        If *target_version* is ``None``, migrates to the latest known.
        """
        import copy

        current = raw.get("metadata", {}).get("version", "0.1.0")
        if target_version is None and self._migrations:
            target_version = self._migrations[-1].to_version
        elif target_version is None:
            target_version = current

        result = copy.deepcopy(raw)
        all_steps: list[MigrationStep] = []
        applied: list[str] = []

        for m in self._migrations:
            if _version_tuple(m.from_version) < _version_tuple(current):
                continue
            if _version_tuple(m.from_version) >= _version_tuple(target_version):
                break
            result, steps = m.up(result)
            all_steps.extend(steps)
            applied.append(f"{m.from_version}->{m.to_version}")
            current = m.to_version

        # Update the version in the result
        if "metadata" in result:
            result["metadata"]["version"] = target_version

        return result, MigrationReport(
            from_version=raw.get("metadata", {}).get("version", "0.1.0"),
            to_version=target_version,
            steps=all_steps,
            applied_migrations=applied,
        )
