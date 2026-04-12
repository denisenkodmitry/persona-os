"""Schema migration tooling for persona YAML specs.

As the persona YAML contract evolves, migrations transform old-format
specs to the current schema automatically. Each ``Migration`` is a
small, testable class that knows how to transform a raw dict from one
version to the next. ``MigrationRunner`` chains them in order and
produces a ``MigrationReport`` describing what changed.

Extension point: register custom migrations via ``MigrationRunner.register()``.
"""

from persona_os.migrations.builtin import BUILTIN_MIGRATIONS
from persona_os.migrations.engine import (
    Migration,
    MigrationReport,
    MigrationRunner,
    MigrationStep,
)

__all__ = [
    "BUILTIN_MIGRATIONS",
    "Migration",
    "MigrationReport",
    "MigrationRunner",
    "MigrationStep",
]
