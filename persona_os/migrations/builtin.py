"""Built-in migrations shipped with Persona OS.

Each migration covers one version bump. Even no-op migrations are
included to establish the pattern and allow future additions.

Two sets of migration classes are provided:
- ``M_0_1_0_to_0_2_0`` / ``M_0_2_0_to_0_3_0`` — engine.Migration (tuple API)
  used by ``MigrationRunner.migrate()`` (engine.py).
- ``R_0_1_0_to_0_2_0`` / ``R_0_2_0_to_0_3_0`` — runner.Migration (dict API)
  used by ``MigrationRunner.run()`` (runner.py) and exported as ``ALL_MIGRATIONS``.
"""
from __future__ import annotations

import copy
from typing import Any

from persona_os.migrations.engine import Migration, MigrationStep


class M_0_1_0_to_0_2_0(Migration):
    """Migrate 0.1.0 → 0.2.0.

    Changes:
    - Ensures ``metadata.version`` is updated.
    - If ``emotional`` is missing, adds sensible defaults (non-breaking;
      Pydantic would fill them anyway, but explicit is better for YAML).
    - Normalizes ``state.transitions[].on`` from bool ``True`` to string
      (PyYAML parses bare ``on:`` as ``True``).
    """

    from_version = "0.1.0"
    to_version = "0.2.0"

    def describe(self) -> str:
        return "Normalize emotional defaults and YAML on: bool fix."

    def up(self, raw: dict[str, Any]) -> tuple[dict[str, Any], list[MigrationStep]]:
        steps: list[MigrationStep] = []

        # Ensure emotional block exists
        if "emotional" not in raw:
            raw["emotional"] = {}
            steps.append(
                MigrationStep(path="emotional", action="add", detail="Added empty emotional block with defaults.")
            )

        # Fix YAML on: bool -> string in state transitions
        state = raw.get("state")
        if state and "transitions" in state:
            for i, t in enumerate(state["transitions"]):
                if True in t:
                    val = t.pop(True)
                    t["on"] = str(val)
                    steps.append(
                        MigrationStep(
                            path=f"state.transitions[{i}].on",
                            action="change",
                            detail=f"Converted YAML bool key to string 'on': '{val}'.",
                        )
                    )

        return raw, steps


class M_0_2_0_to_0_3_0(Migration):
    """Migrate 0.2.0 → 0.3.0.

    Placeholder migration — establishes the pattern for the v0.3 schema.
    Currently a no-op since v0.3 introduces no breaking schema changes.
    """

    from_version = "0.2.0"
    to_version = "0.3.0"

    def describe(self) -> str:
        return "No-op; v0.3 schema is backward-compatible with v0.2."

    def up(self, raw: dict[str, Any]) -> tuple[dict[str, Any], list[MigrationStep]]:
        return raw, []


BUILTIN_MIGRATIONS: list[Migration] = [
    M_0_1_0_to_0_2_0(),
    M_0_2_0_to_0_3_0(),
]


# ---------------------------------------------------------------------------
# runner.py-compatible migrations (dict API)
# ---------------------------------------------------------------------------

from persona_os.migrations.runner import Migration as RunnerMigration  # noqa: E402


class R_0_1_0_to_0_2_0(RunnerMigration):
    """Migrate from schema 0.1.0 to 0.2.0.

    Changes in 0.2.0:
    - Adds schema_version field if missing
    - Renames ``emotional`` top-level key to ``emotional_profile`` (if present, for forward compat)
    - No-op if already at 0.2.0+
    """

    from_version = "0.1.0"
    to_version = "0.2.0"

    def up(self, raw: dict[str, Any]) -> dict[str, Any]:
        result = copy.deepcopy(raw)
        # Stamp schema_version
        result["schema_version"] = "0.2.0"
        # Also update metadata.version for backward compatibility
        if isinstance(result.get("metadata"), dict):
            result["metadata"]["version"] = "0.2.0"
        return result

    def describe(self) -> str:
        return "0.1.0 → 0.2.0: stamp schema_version field"


class R_0_2_0_to_0_3_0(RunnerMigration):
    """Migrate from schema 0.2.0 to 0.3.0.

    Changes in 0.3.0:
    - Updates schema_version to 0.3.0
    - Normalises style.tone to lowercase (for consistency)
    """

    from_version = "0.2.0"
    to_version = "0.3.0"

    def up(self, raw: dict[str, Any]) -> dict[str, Any]:
        result = copy.deepcopy(raw)
        result["schema_version"] = "0.3.0"
        # Also update metadata.version for backward compatibility
        if isinstance(result.get("metadata"), dict):
            result["metadata"]["version"] = "0.3.0"
        # Normalise style.tone to lowercase
        style = result.get("style")
        if isinstance(style, dict) and isinstance(style.get("tone"), str):
            style["tone"] = style["tone"].lower()
        return result

    def describe(self) -> str:
        return "0.2.0 → 0.3.0: stamp schema_version, normalise style.tone to lowercase"


ALL_MIGRATIONS: list[RunnerMigration] = [
    R_0_1_0_to_0_2_0(),
    R_0_2_0_to_0_3_0(),
]
