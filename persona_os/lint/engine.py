"""Lint engine: LintRule ABC, LintFinding, LintReport, Linter."""
from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from persona_os.spec.models import PersonaSpec


class LintSeverity(str, Enum):
    """How serious a lint finding is."""

    WARNING = "warning"
    ERROR = "error"


class LintFinding(BaseModel):
    """A single issue found by a lint rule."""

    model_config = ConfigDict(extra="forbid")

    rule: str
    severity: LintSeverity
    message: str
    path: str = ""
    context: dict[str, Any] = Field(default_factory=dict)


class LintReport(BaseModel):
    """Aggregate result of running all lint rules on a persona."""

    model_config = ConfigDict(extra="forbid")

    persona_name: str
    persona_version: str
    findings: list[LintFinding] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return len(self.findings) == 0

    @property
    def error_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == LintSeverity.ERROR)

    @property
    def warning_count(self) -> int:
        return sum(1 for f in self.findings if f.severity == LintSeverity.WARNING)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class LintRule(ABC):
    """Base class for a single lint check."""

    id: str
    description: str

    @abstractmethod
    def check(self, spec: PersonaSpec) -> list[LintFinding]:
        ...


class Linter:
    """Run a set of ``LintRule`` instances against a ``PersonaSpec``."""

    def __init__(self, rules: list[LintRule] | None = None) -> None:
        self._rules: list[LintRule] = list(rules) if rules else []

    def add(self, rule: LintRule) -> None:
        self._rules.append(rule)

    def lint(self, spec: PersonaSpec) -> LintReport:
        findings: list[LintFinding] = []
        for rule in self._rules:
            findings.extend(rule.check(spec))
        return LintReport(
            persona_name=spec.metadata.name,
            persona_version=spec.metadata.version,
            findings=findings,
        )
