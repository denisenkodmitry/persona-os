"""Static analysis for persona YAML specs.

The linter catches structural and semantic issues at author-time —
before any runtime call, model invocation, or behavior test.  Each
check is a ``LintRule`` subclass with a single ``check(spec)`` method
that returns zero or more ``LintFinding`` objects.

Extension point: register your own checks via ``Linter.add(rule)`` or
subclass ``LintRule`` and implement ``check``.
"""

from persona_os.lint.engine import (
    Linter,
    LintFinding,
    LintReport,
    LintRule,
    LintSeverity,
)
from persona_os.lint.rules import ALL_RULES

__all__ = [
    "ALL_RULES",
    "LintFinding",
    "LintReport",
    "LintRule",
    "LintSeverity",
    "Linter",
]
