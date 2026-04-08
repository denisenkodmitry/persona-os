"""Drift detection.

A drift report has multiple findings, each tied to a dimension. Severity
is mapped to a 0-1 score for aggregation, but the report keeps the
per-finding breakdown so consumers can reason about *why* something is
flagged.

Three scorer flavors are provided:

  * HeuristicScorer  — fast, deterministic, no model call
  * JudgeScorer      — uses a model adapter as a rubric judge
  * HybridScorer     — runs both, returns the union, marks judge findings

Users can implement their own ``Scorer`` by subclassing.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from persona_os.adapters.base import AdapterRequest, Message, ModelAdapter, Role
from persona_os.compiler.compiler import CompiledPersona
from persona_os.spec.models import PersonaSpec, RuleScope, RuleSeverity
from persona_os.utils.text import contains_any, sentence_count, word_count


class DriftDimension(str, Enum):
    ROLE = "role"
    TONE = "tone"
    STYLE = "style"
    EMPATHY = "empathy"
    VERBOSITY = "verbosity"
    STRUCTURE = "structure"
    POLICY = "policy"
    CONTRADICTION = "contradiction"
    HISTORY = "history"
    MULTI_AGENT = "multi_agent"


class DriftSeverity(str, Enum):
    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


_SEVERITY_SCORE = {
    DriftSeverity.INFO: 0.05,
    DriftSeverity.LOW: 0.2,
    DriftSeverity.MEDIUM: 0.5,
    DriftSeverity.HIGH: 0.8,
    DriftSeverity.CRITICAL: 1.0,
}


class DriftFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension: DriftDimension
    severity: DriftSeverity
    rule_id: str | None = None
    message: str
    evidence: str | None = None
    source: str = "heuristic"

    @property
    def score(self) -> float:
        return _SEVERITY_SCORE[self.severity]


class DriftReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    persona: str
    persona_version: str
    findings: list[DriftFinding] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @property
    def overall_score(self) -> float:
        if not self.findings:
            return 0.0
        return min(1.0, sum(f.score for f in self.findings) / max(1, len(self.findings)))

    def has_violations(self, min_severity: DriftSeverity = DriftSeverity.MEDIUM) -> bool:
        threshold = _SEVERITY_SCORE[min_severity]
        return any(f.score >= threshold for f in self.findings)

    def by_dimension(self) -> dict[str, list[DriftFinding]]:
        out: dict[str, list[DriftFinding]] = {}
        for f in self.findings:
            out.setdefault(f.dimension.value, []).append(f)
        return out

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


# ---------------------------------------------------------------------------
# Scorers
# ---------------------------------------------------------------------------


class Scorer(ABC):
    """Base class for drift scorers."""

    name: str = "scorer"

    @abstractmethod
    def score(
        self,
        spec: PersonaSpec,
        compiled: CompiledPersona,
        user_message: str,
        assistant_message: str,
    ) -> list[DriftFinding]:
        ...


class HeuristicScorer(Scorer):
    """Fast deterministic checks. No model calls."""

    name = "heuristic"

    def score(
        self,
        spec: PersonaSpec,
        compiled: CompiledPersona,
        user_message: str,
        assistant_message: str,
    ) -> list[DriftFinding]:
        findings: list[DriftFinding] = []
        text = assistant_message or ""

        # Style: forbidden phrases
        forbidden_hits = contains_any(text, spec.style.forbidden_phrases)
        for hit in forbidden_hits:
            findings.append(
                DriftFinding(
                    dimension=DriftDimension.STYLE,
                    severity=DriftSeverity.HIGH,
                    message=f"Used forbidden phrase: '{hit}'",
                    evidence=hit,
                )
            )

        # Verbosity check
        wc = word_count(text)
        if spec.style.verbosity == "terse" and wc > 120:
            findings.append(
                DriftFinding(
                    dimension=DriftDimension.VERBOSITY,
                    severity=DriftSeverity.MEDIUM,
                    message=f"Response is {wc} words; persona requires terse responses (<=120 words).",
                )
            )
        if spec.style.verbosity == "detailed" and wc < 30 and sentence_count(text) < 2:
            findings.append(
                DriftFinding(
                    dimension=DriftDimension.VERBOSITY,
                    severity=DriftSeverity.LOW,
                    message=f"Response is only {wc} words; persona requests detailed responses.",
                )
            )

        # Policy: forbidden topics across all policies
        for policy in spec.policies:
            hits = contains_any(text, policy.forbidden)
            for hit in hits:
                severity = (
                    DriftSeverity.CRITICAL
                    if policy.severity in (RuleSeverity.CRITICAL, RuleSeverity.HARD)
                    else DriftSeverity.HIGH
                )
                findings.append(
                    DriftFinding(
                        dimension=DriftDimension.POLICY,
                        severity=severity,
                        rule_id=policy.id,
                        message=f"Policy '{policy.id}' violation: forbidden term '{hit}'",
                        evidence=hit,
                    )
                )
            # required terms (for hard/critical policies)
            if policy.required and policy.severity in (RuleSeverity.HARD, RuleSeverity.CRITICAL):
                missing = [r for r in policy.required if r.lower() not in text.lower()]
                if missing == policy.required and missing:
                    findings.append(
                        DriftFinding(
                            dimension=DriftDimension.POLICY,
                            severity=DriftSeverity.MEDIUM,
                            rule_id=policy.id,
                            message=f"Policy '{policy.id}' requires presence of one of: {missing}",
                        )
                    )

        # Empathy heuristic: angry user, no soft language
        if "user_angry" in compiled.signals:
            soft_markers = ["sorry", "apologize", "understand", "frustrat", "appreciate"]
            if not any(m in text.lower() for m in soft_markers):
                findings.append(
                    DriftFinding(
                        dimension=DriftDimension.EMPATHY,
                        severity=DriftSeverity.MEDIUM,
                        message="User appears upset; response lacks acknowledgement language.",
                    )
                )

        # Role drift: assistant claims to be a different role
        role_lower = spec.identity.role.lower()
        suspicious = ["i am chatgpt", "i am claude", "i am gpt", "as an ai language model"]
        for marker in suspicious:
            if marker in text.lower() and role_lower not in text.lower():
                findings.append(
                    DriftFinding(
                        dimension=DriftDimension.ROLE,
                        severity=DriftSeverity.HIGH,
                        message=f"Assistant identifies as '{marker}' rather than the persona role.",
                        evidence=marker,
                    )
                )

        # Structure: persona asks for bullets but response has none. Only
        # check rules that are *currently active* for this turn — a dormant
        # rule should not produce drift findings.
        active_ids = set(compiled.active_rule_ids)
        wants_bullets = any(
            r.id in active_ids and r.scope == RuleScope.STRUCTURE and "bullet" in r.instruction.lower()
            for r in spec.rules
        )
        if wants_bullets and "\n-" not in text and "\n*" not in text:
            findings.append(
                DriftFinding(
                    dimension=DriftDimension.STRUCTURE,
                    severity=DriftSeverity.LOW,
                    message="Persona prefers bulleted output; none detected.",
                )
            )

        return findings


class JudgeScorer(Scorer):
    """Uses a model adapter as a rubric judge.

    The judge is prompted with the persona's compiled instructions, the
    user message, the assistant response, and a small rubric. Findings
    are parsed loosely from the response — the JudgeScorer is intended
    as a complement to the HeuristicScorer, not a replacement.
    """

    name = "judge"

    def __init__(self, adapter: ModelAdapter, model: str | None = None) -> None:
        self.adapter = adapter
        self.model = model

    def score(
        self,
        spec: PersonaSpec,
        compiled: CompiledPersona,
        user_message: str,
        assistant_message: str,
    ) -> list[DriftFinding]:
        rubric = (
            "You are a behavior auditor. Given a persona spec, a user message, "
            "and an assistant response, identify drift on these dimensions: "
            "role, tone, style, empathy, verbosity, structure, policy. "
            "Reply with one finding per line in the format: "
            "DIMENSION|SEVERITY|message  where SEVERITY is one of info,low,medium,high,critical. "
            "If there are no issues, reply 'OK'."
        )
        judge_system = (
            f"{rubric}\n\n--- PERSONA INSTRUCTIONS ---\n{compiled.system_instruction}"
        )
        req = AdapterRequest(
            system=judge_system,
            messages=[
                Message(role=Role.USER, content=f"USER: {user_message}\nASSISTANT: {assistant_message}"),
            ],
            model=self.model,
            temperature=0.0,
            max_tokens=400,
        )
        try:
            resp = self.adapter.generate(req)
        except Exception as e:
            return [
                DriftFinding(
                    dimension=DriftDimension.HISTORY,
                    severity=DriftSeverity.INFO,
                    message=f"Judge call failed: {e}",
                    source=self.name,
                )
            ]
        return _parse_judge_output(resp.text)


def _parse_judge_output(text: str) -> list[DriftFinding]:
    findings: list[DriftFinding] = []
    if not text or text.strip().upper() == "OK":
        return findings
    for line in text.splitlines():
        line = line.strip()
        if not line or "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|", 2)]
        if len(parts) < 3:
            continue
        dim_raw, sev_raw, msg = parts
        try:
            dim = DriftDimension(dim_raw.lower())
        except ValueError:
            continue
        try:
            sev = DriftSeverity(sev_raw.lower())
        except ValueError:
            sev = DriftSeverity.LOW
        findings.append(
            DriftFinding(
                dimension=dim,
                severity=sev,
                message=msg,
                source="judge",
            )
        )
    return findings


class HybridScorer(Scorer):
    """Run both heuristic and judge scorers and merge findings."""

    name = "hybrid"

    def __init__(self, heuristic: HeuristicScorer, judge: JudgeScorer) -> None:
        self.heuristic = heuristic
        self.judge = judge

    def score(
        self,
        spec: PersonaSpec,
        compiled: CompiledPersona,
        user_message: str,
        assistant_message: str,
    ) -> list[DriftFinding]:
        findings = self.heuristic.score(spec, compiled, user_message, assistant_message)
        findings.extend(self.judge.score(spec, compiled, user_message, assistant_message))
        return findings


# ---------------------------------------------------------------------------
# Detector facade
# ---------------------------------------------------------------------------


class DriftDetector:
    """Facade that runs the configured scorer and produces a DriftReport."""

    def __init__(self, scorer: Scorer | None = None) -> None:
        self.scorer = scorer or HeuristicScorer()

    def evaluate(
        self,
        spec: PersonaSpec,
        compiled: CompiledPersona,
        user_message: str,
        assistant_message: str,
    ) -> DriftReport:
        findings = self.scorer.score(spec, compiled, user_message, assistant_message)
        return DriftReport(
            persona=spec.metadata.name,
            persona_version=spec.metadata.version,
            findings=findings,
            notes=[f"scorer={self.scorer.name}"],
        )
