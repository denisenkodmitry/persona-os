"""Unit tests for ML extractor — tests the ABC refactor and MLExtractor fallback."""
from __future__ import annotations

import pytest

from persona_os.extraction import (
    Extractor,
    HeuristicExtractor,
    extract_persona_draft,
)
from persona_os.extraction.transcripts import Transcript, Turn


def _make_transcript(n_turns: int = 10) -> Transcript:
    turns = []
    for i in range(n_turns):
        turns.append(Turn(role="user", text=f"Question {i}?"))
        turns.append(
            Turn(
                role="operator",
                text=f"Thank you for asking. Here is a detailed answer to question {i}. "
                f"I'd like to help you with this. Let me explain further.",
            )
        )
    return Transcript(turns=turns, operator_id="test_op")


# -----------------------------------------------------------------------
# ABC tests
# -----------------------------------------------------------------------


def test_extractor_is_abstract():
    with pytest.raises(TypeError):
        Extractor()  # type: ignore[abstract]


def test_heuristic_is_concrete():
    e = HeuristicExtractor()
    assert isinstance(e, Extractor)


def test_heuristic_extractor_extract():
    t = _make_transcript(5)
    report = HeuristicExtractor().extract(t)
    assert report.operator_id == "test_op"
    assert report.sample_size > 0


# -----------------------------------------------------------------------
# extract_persona_draft with custom extractor
# -----------------------------------------------------------------------


class StubExtractor(Extractor):
    def extract(self, transcript):
        from persona_os.extraction.extractor import ExtractionReport
        from persona_os.spec.models import Identity, Metadata, PersonaSpec

        return ExtractionReport(
            operator_id="stub",
            sample_size=0,
            traits=[],
            suggested_persona=PersonaSpec(
                metadata=Metadata(name="stub", version="0.0.1"),
                identity=Identity(role="stub"),
            ),
            notes=["from stub"],
        )


def test_extract_persona_draft_with_custom_extractor():
    t = _make_transcript(1)
    report = extract_persona_draft(t, extractor=StubExtractor())
    assert report.operator_id == "stub"
    assert "from stub" in report.notes


def test_extract_persona_draft_default():
    t = _make_transcript(3)
    report = extract_persona_draft(t)
    assert report.operator_id == "test_op"


# -----------------------------------------------------------------------
# MLExtractor import guard
# -----------------------------------------------------------------------


def test_ml_extractor_import_guard():
    """MLExtractor raises ImportError if sentence-transformers is missing."""
    try:
        from persona_os.extraction.ml_extractor import MLExtractor
        # If sentence-transformers IS installed, this won't raise —
        # that's fine, it means the test env has the dep
        e = MLExtractor()
        t = _make_transcript(10)
        report = e.extract(t)
        assert report.sample_size > 0
    except ImportError as exc:
        assert "sentence-transformers" in str(exc)
