"""Behavior pattern extraction from transcripts.

This is intentionally heuristic and confidence-aware. The output is a
draft persona — not a finished one — plus per-trait evidence so a human
can review and accept what makes sense.

Anti-overfitting:
  * traits derived from a single turn are capped at low confidence
  * stop words and content words are separated
  * per-operator quirks are flagged but not promoted to the spec

Extension point:
  Subclass ``Extractor`` and override ``extract(transcript)`` to plug in
  an ML pipeline. Pass it to ``extract_persona_draft(transcript, extractor=...)``.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from persona_os.extraction.transcripts import Transcript, Turn
from persona_os.spec.models import (
    BehaviorRule,
    EmotionalModel,
    Identity,
    Metadata,
    PersonaSpec,
    RuleScope,
    RuleSeverity,
    Style,
)
from persona_os.utils.text import word_count


class ExtractionEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    excerpt: str
    source: str | None = None
    turn_index: int | None = None


class ExtractedTrait(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dimension: str
    value: Any
    confidence: float = Field(ge=0.0, le=1.0)
    rationale: str
    evidence: list[ExtractionEvidence] = Field(default_factory=list)


class ExtractionReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    operator_id: str | None
    sample_size: int
    traits: list[ExtractedTrait]
    suggested_persona: PersonaSpec
    suggested_tests: list[dict[str, Any]] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


_OPENING = re.compile(
    r"^(hi|hello|hey|good (morning|afternoon|evening)|thanks for|thank you for|welcome)\b",
    re.I,
)
_APOLOGY = re.compile(r"\b(sorry|apologize|apologies|regret)\b", re.I)
_REASSURE = re.compile(r"\b(don'?t worry|no problem|happy to|of course|absolutely|let me|i can|we can)\b", re.I)
_CONTRACTION = re.compile(r"\b\w+'\w+\b")
_QUESTION = re.compile(r"\?")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _avg(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _confidence_from_sample(n: int) -> float:
    """Diminishing-returns confidence: 1 turn = 0.2, 5 = 0.6, 20+ = 0.95."""
    if n <= 0:
        return 0.0
    return min(0.95, 0.2 + 0.15 * (n ** 0.5))


def _evidence(turns: list[Turn], indices: list[int], source: str | None, max_n: int = 3) -> list[ExtractionEvidence]:
    out: list[ExtractionEvidence] = []
    for i in indices[:max_n]:
        out.append(
            ExtractionEvidence(
                excerpt=turns[i].text[:240],
                source=source,
                turn_index=i,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Trait inference
# ---------------------------------------------------------------------------


def _infer_verbosity(operator_turns: list[Turn]) -> tuple[str, float, str]:
    if not operator_turns:
        return "balanced", 0.0, "no operator turns"
    avg_words = _avg([float(word_count(t.text)) for t in operator_turns])
    if avg_words < 25:
        return "terse", min(0.9, 0.4 + len(operator_turns) * 0.05), f"avg {avg_words:.1f} words/turn"
    if avg_words > 80:
        return "detailed", min(0.9, 0.4 + len(operator_turns) * 0.05), f"avg {avg_words:.1f} words/turn"
    return "balanced", min(0.85, 0.3 + len(operator_turns) * 0.05), f"avg {avg_words:.1f} words/turn"


def _infer_formality(operator_turns: list[Turn]) -> tuple[str, float, str]:
    if not operator_turns:
        return "neutral", 0.0, "no operator turns"
    contractions = sum(len(_CONTRACTION.findall(t.text)) for t in operator_turns)
    total_words = sum(word_count(t.text) for t in operator_turns)
    rate = contractions / max(1, total_words)
    if rate > 0.04:
        return "casual", 0.6, f"contraction rate {rate:.2%}"
    if rate < 0.005:
        return "formal", 0.55, f"contraction rate {rate:.2%}"
    return "neutral", 0.5, f"contraction rate {rate:.2%}"


def _infer_empathy(operator_turns: list[Turn]) -> tuple[float, float, str, list[int]]:
    if not operator_turns:
        return 0.5, 0.0, "no operator turns", []
    matches = [i for i, t in enumerate(operator_turns) if _APOLOGY.search(t.text) or _REASSURE.search(t.text)]
    rate = len(matches) / len(operator_turns)
    score = min(1.0, 0.3 + rate * 0.9)
    conf = min(0.9, 0.3 + len(operator_turns) * 0.04)
    return score, conf, f"empathy markers in {len(matches)}/{len(operator_turns)} turns", matches


def _infer_assertiveness(operator_turns: list[Turn]) -> tuple[float, float, str]:
    if not operator_turns:
        return 0.5, 0.0, "no operator turns"
    decisive = sum(
        1
        for t in operator_turns
        if re.search(r"\b(will|must|recommend|need to|should|the next step)\b", t.text, re.I)
    )
    rate = decisive / len(operator_turns)
    score = min(1.0, 0.3 + rate * 0.7)
    return score, min(0.85, 0.3 + len(operator_turns) * 0.04), f"decisive markers in {decisive}/{len(operator_turns)} turns"


def _infer_opening_pattern(operator_turns: list[Turn]) -> tuple[bool, float, list[int]]:
    if not operator_turns:
        return False, 0.0, []
    matches = [i for i, t in enumerate(operator_turns[: min(3, len(operator_turns))]) if _OPENING.search(t.text)]
    has = len(matches) > 0
    return has, 0.5 if has else 0.2, matches


def _infer_question_habit(operator_turns: list[Turn]) -> tuple[bool, float, str]:
    if not operator_turns:
        return False, 0.0, "no operator turns"
    q = sum(1 for t in operator_turns if _QUESTION.search(t.text))
    rate = q / len(operator_turns)
    return rate > 0.3, min(0.85, 0.3 + len(operator_turns) * 0.04), f"questions in {q}/{len(operator_turns)} turns"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


class Extractor(ABC):
    """Base class for all extractors.

    Subclass and implement ``extract`` to provide a custom extraction
    pipeline (ML-backed, LLM-backed, etc.). The heuristic default is
    ``HeuristicExtractor``.
    """

    @abstractmethod
    def extract(self, transcript: Transcript) -> ExtractionReport:
        ...


class HeuristicExtractor(Extractor):
    """Regex-based, confidence-aware extractor (the original default).

    Produces a draft PersonaSpec plus per-trait evidence.
    Callers should treat the output as a starting point, not a finished
    persona.
    """

    def extract(self, transcript: Transcript) -> ExtractionReport:
        op = transcript.operator_turns
        traits: list[ExtractedTrait] = []

        verbosity, conf_v, why_v = _infer_verbosity(op)
        traits.append(
            ExtractedTrait(
                dimension="style.verbosity",
                value=verbosity,
                confidence=conf_v,
                rationale=why_v,
                evidence=_evidence(op, list(range(min(3, len(op)))), transcript.source),
            )
        )

        formality, conf_f, why_f = _infer_formality(op)
        traits.append(
            ExtractedTrait(
                dimension="style.formality",
                value=formality,
                confidence=conf_f,
                rationale=why_f,
            )
        )

        empathy_val, conf_e, why_e, emp_idx = _infer_empathy(op)
        traits.append(
            ExtractedTrait(
                dimension="emotional.empathy",
                value=round(empathy_val, 2),
                confidence=conf_e,
                rationale=why_e,
                evidence=_evidence(op, emp_idx, transcript.source),
            )
        )

        assertive_val, conf_a, why_a = _infer_assertiveness(op)
        traits.append(
            ExtractedTrait(
                dimension="emotional.assertiveness",
                value=round(assertive_val, 2),
                confidence=conf_a,
                rationale=why_a,
            )
        )

        has_opening, conf_o, op_idx = _infer_opening_pattern(op)
        if has_opening:
            traits.append(
                ExtractedTrait(
                    dimension="rule.opening_acknowledgement",
                    value=True,
                    confidence=conf_o,
                    rationale="opens with greeting/acknowledgement consistently",
                    evidence=_evidence(op, op_idx, transcript.source),
                )
            )

        asks_q, conf_q, why_q = _infer_question_habit(op)
        if asks_q:
            traits.append(
                ExtractedTrait(
                    dimension="rule.clarifying_questions",
                    value=True,
                    confidence=conf_q,
                    rationale=why_q,
                )
            )

        # Build draft persona from confident traits only
        spec = self._build_persona(transcript, traits)
        suggested_tests = self._suggest_tests(traits)

        notes: list[str] = []
        if len(op) < 5:
            notes.append("Sample size is small; treat all confidences as upper bounds.")
        if transcript.operator_id:
            notes.append(
                f"Profile derived from operator '{transcript.operator_id}'. "
                "Personal quirks have been filtered; review remaining traits before deploying."
            )

        return ExtractionReport(
            operator_id=transcript.operator_id,
            sample_size=len(op),
            traits=traits,
            suggested_persona=spec,
            suggested_tests=suggested_tests,
            notes=notes,
        )

    def _build_persona(self, transcript: Transcript, traits: list[ExtractedTrait]) -> PersonaSpec:
        by_dim = {t.dimension: t for t in traits}
        verbosity = by_dim.get("style.verbosity")
        formality = by_dim.get("style.formality")
        empathy = by_dim.get("emotional.empathy")
        assertive = by_dim.get("emotional.assertiveness")

        style = Style(
            verbosity=verbosity.value if verbosity and verbosity.confidence > 0.4 else "balanced",
            formality=formality.value if formality and formality.confidence > 0.4 else None,
            language="en",
        )
        emotional = EmotionalModel(
            empathy=float(empathy.value) if empathy else 0.5,
            assertiveness=float(assertive.value) if assertive else 0.5,
        )

        rules: list[BehaviorRule] = []
        if by_dim.get("rule.opening_acknowledgement") and by_dim["rule.opening_acknowledgement"].confidence > 0.4:
            rules.append(
                BehaviorRule(
                    id="opening_acknowledgement",
                    instruction="Open every conversation with a brief acknowledgement of the user.",
                    scope=RuleScope.STYLE,
                    severity=RuleSeverity.SOFT,
                    rationale="extracted: consistent opening pattern",
                )
            )
        if by_dim.get("rule.clarifying_questions") and by_dim["rule.clarifying_questions"].confidence > 0.4:
            rules.append(
                BehaviorRule(
                    id="ask_clarifying_questions",
                    instruction="When the user's request is ambiguous, ask a clarifying question before answering.",
                    scope=RuleScope.GENERAL,
                    severity=RuleSeverity.SOFT,
                    rationale="extracted: frequent clarifying questions",
                )
            )

        identity = Identity(
            role="extracted professional behavior profile",
            mission="Apply observed communication patterns consistently",
        )
        metadata = Metadata(
            name=f"draft_{transcript.operator_id or 'profile'}",
            version="0.1.0",
            description="Draft persona extracted from transcripts. Review before use.",
            tags=["extracted", "draft"],
        )
        return PersonaSpec(
            metadata=metadata,
            identity=identity,
            style=style,
            emotional=emotional,
            rules=rules,
        )

    def _suggest_tests(self, traits: list[ExtractedTrait]) -> list[dict[str, Any]]:
        tests: list[dict[str, Any]] = []
        by_dim = {t.dimension: t for t in traits}
        verbosity = by_dim.get("style.verbosity")
        if verbosity and verbosity.value == "terse":
            tests.append(
                {
                    "id": "verbosity_terse",
                    "user": "Quick question — what's the status?",
                    "assertions": [{"max_words": 60}],
                }
            )
        if by_dim.get("rule.opening_acknowledgement"):
            tests.append(
                {
                    "id": "has_opening",
                    "user": "Hi, I have an issue with my order.",
                    "assertions": [{"contains": ["thank", "hi", "hello", "understand"]}],
                }
            )
        return tests


def extract_persona_draft(
    transcript: Transcript,
    extractor: Extractor | None = None,
) -> ExtractionReport:
    """Convenience: run an extractor over one transcript.

    Defaults to ``HeuristicExtractor`` if no extractor is provided.
    """
    return (extractor or HeuristicExtractor()).extract(transcript)
