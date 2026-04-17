"""Schema migration tooling for persona YAML specs.

As the persona YAML contract evolves, migrations transform old-format
specs to the current schema automatically. Each ``Migration`` is a
small, testable class that knows how to transform a raw dict from one
version to the next. ``MigrationRunner`` chains them in order and
produces a ``MigrationReport`` describing what changed.

Extension point: register custom migrations via ``MigrationRunner.register()``.

Two runner APIs are available:
- ``engine.MigrationRunner.migrate()`` — legacy tuple-return API
- ``runner.MigrationRunner.run()`` — new dict-return API (used by CLI)
"""

from persona_os.migrations.builtin import ALL_MIGRATIONS, BUILTIN_MIGRATIONS
from persona_os.migrations.engine import (
    Migration,
    MigrationReport,
    MigrationRunner,
    MigrationStep,
)
from persona_os.migrations.runner import (
    Migration as RunnerMigration,
)
from persona_os.migrations.runner import (
    MigrationReport as RunnerMigrationReport,
)
from persona_os.migrations.runner import (
    MigrationRunner as RunnerMigrationRunner,
)
from persona_os.migrations.runner import (
    MigrationStep as RunnerMigrationStep,
)

__all__ = [
    "ALL_MIGRATIONS",
    "BUILTIN_MIGRATIONS",
    "Migration",
    "MigrationReport",
    "MigrationRunner",
    "MigrationStep",
    "RunnerMigration",
    "RunnerMigrationReport",
    "RunnerMigrationRunner",
    "RunnerMigrationStep",
]
