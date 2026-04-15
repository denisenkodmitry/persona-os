"""Behavior test framework.

A behavior test is a YAML or Python definition of:

  * a user message (or sequence)
  * optional context signals
  * a list of assertions over the response and the drift report

Tests run against any ModelAdapter; for fast deterministic tests, use the
MockAdapter with a stub responder.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from persona_os.adapters.base import ModelAdapter
from persona_os.runtime.engine import Runtime, RuntimeConfig, RuntimeResult
from persona_os.spec.models import PersonaSpec
from persona_os.utils.text import contains_any, word_count


class Assertion(BaseModel):
    """A single declarative assertion.

    All fields are optional; only the ones present are checked.
    """

    model_config = ConfigDict(extra="forbid")

    contains: list[str] | None = None
    not_contains: list[str] | None = None
    matches_regex: str | None = None
    max_words: int | None = None
    min_words: int | None = None
    drift_max_score: float | None = None
    no_drift_dimensions: list[str] | None = None
    requires_dimensions_clean: list[str] | None = None  # alias of no_drift_dimensions

    def evaluate(self, result: RuntimeResult) -> list[str]:
        errors: list[str] = []
        text = result.text or ""

        if self.contains:
            missing = [c for c in self.contains if c.lower() not in text.lower()]
            if missing:
                errors.append(f"contains: missing {missing}")

        if self.not_contains:
            hits = contains_any(text, self.not_contains)
            if hits:
                errors.append(f"not_contains: found {hits}")

        if self.matches_regex:
            if not re.search(self.matches_regex, text):
                errors.append(f"matches_regex: pattern not found '{self.matches_regex}'")

        wc = word_count(text)
        if self.max_words is not None and wc > self.max_words:
            errors.append(f"max_words: {wc} > {self.max_words}")
        if self.min_words is not None and wc < self.min_words:
            errors.append(f"min_words: {wc} < {self.min_words}")

        if result.drift is not None:
            if self.drift_max_score is not None and result.drift.overall_score > self.drift_max_score:
                errors.append(
                    f"drift_max_score: {result.drift.overall_score:.2f} > {self.drift_max_score:.2f}"
                )
            forbid_dims = (self.no_drift_dimensions or []) + (self.requires_dimensions_clean or [])
            if forbid_dims:
                by_dim = result.drift.by_dimension()
                for d in forbid_dims:
                    if by_dim.get(d):
                        errors.append(f"no_drift_dimensions: {d} has {len(by_dim[d])} finding(s)")

        return errors


class BehaviorTest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    description: str | None = None
    user: str
    extra_signals: list[str] = Field(default_factory=list)
    assertions: list[Assertion] = Field(default_factory=list)
    judge_assertions: list[str] = Field(
        default_factory=list,
        description="LLM-as-a-judge criteria — each string is a natural-language criterion.",
    )
    tags: list[str] = Field(default_factory=list)


class BehaviorTestSuite(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    persona: str | None = None  # optional path to persona YAML
    tests: list[BehaviorTest]


class BehaviorTestResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    test_id: str
    passed: bool
    errors: list[str] = Field(default_factory=list)
    response: str
    drift_score: float | None = None
    active_modes: list[str] = Field(default_factory=list)


class BehaviorTestRunner:
    """Run a behavior test suite against a persona and adapter."""

    def __init__(
        self,
        spec: PersonaSpec,
        adapter: ModelAdapter,
        config: RuntimeConfig | None = None,
        judge_scorer: Any | None = None,  # JudgeScorer | None
    ) -> None:
        self.spec = spec
        self.adapter = adapter
        self.config = config or RuntimeConfig()
        self.judge_scorer = judge_scorer

    def run(self, suite: BehaviorTestSuite | Iterable[BehaviorTest]) -> list[BehaviorTestResult]:
        tests: Iterable[BehaviorTest]
        if isinstance(suite, BehaviorTestSuite):
            tests = suite.tests
        else:
            tests = suite
        results: list[BehaviorTestResult] = []
        for test in tests:
            cfg = self.config.model_copy(update={"extra_signals": test.extra_signals})
            runtime = Runtime(self.spec, self.adapter, cfg)
            result = runtime.step(test.user)
            errors: list[str] = []
            for a in test.assertions:
                errors.extend(a.evaluate(result))
            # Judge assertions — only run if a scorer is provided
            if test.judge_assertions and self.judge_scorer is not None:
                for criterion in test.judge_assertions:
                    verdict = self.judge_scorer.score(test.user, result.text, criterion)
                    if not verdict.passed:
                        errors.append(
                            f"judge: [{verdict.score:.2f}] {criterion!r} — {verdict.reasoning}"
                        )
            elif test.judge_assertions and self.judge_scorer is None:
                # Warn but don't fail — judge assertions require explicit opt-in
                errors.append(
                    f"judge: {len(test.judge_assertions)} criterion(ia) skipped "
                    "(no judge_scorer provided — pass judge_scorer= to BehaviorTestRunner)"
                )
            results.append(
                BehaviorTestResult(
                    test_id=test.id,
                    passed=not errors,
                    errors=errors,
                    response=result.text,
                    drift_score=result.drift.overall_score if result.drift else None,
                    active_modes=result.compiled.active_mode_names,
                )
            )
        return results


def load_suite(path: str | Path) -> BehaviorTestSuite:
    raw = yaml.safe_load(Path(path).read_text())
    return BehaviorTestSuite.model_validate(raw)


def load_suite_from_string(yaml_text: str) -> BehaviorTestSuite:
    raw = yaml.safe_load(yaml_text)
    return BehaviorTestSuite.model_validate(raw)
