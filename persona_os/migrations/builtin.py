"""Built-in migrations shipped with Persona OS.

Each migration covers one version bump. Even no-op migrations are
included to establish the pattern and allow future additions.
"""
from __future__ import annotations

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
