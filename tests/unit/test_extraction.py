"""Tests for the extraction pipeline."""
from __future__ import annotations

from pathlib import Path

from persona_os.extraction import extract_persona_draft, parse_transcript

FIXTURES = Path(__file__).resolve().parents[1].parent / "examples" / "transcripts"


def test_parse_plain_transcript():
    t = parse_transcript(FIXTURES / "support_session.txt", operator_id="op1")
    assert len(t.operator_turns) >= 4
    assert all(turn.text for turn in t.turns)


def test_parse_jsonl_transcript():
    t = parse_transcript(FIXTURES / "support_session.jsonl", operator_id="alex_j")
    assert t.operator_id == "alex_j"
    assert len(t.operator_turns) > 0


def test_extract_returns_traits_with_evidence():
    t = parse_transcript(FIXTURES / "support_session.txt", operator_id="op1")
    report = extract_persona_draft(t)
    assert report.sample_size == len(t.operator_turns)
    assert report.traits
    # every trait must have a confidence in [0, 1]
    for tr in report.traits:
        assert 0.0 <= tr.confidence <= 1.0
    # the suggested persona should be a valid PersonaSpec
    assert report.suggested_persona.metadata.name.startswith("draft_")


def test_small_sample_warning():
    t = parse_transcript("operator: hi\nuser: hey", operator_id="x")
    report = extract_persona_draft(t)
    assert any("small" in n.lower() or "review" in n.lower() for n in report.notes)


def test_empathy_extracted_from_apologetic_transcript():
    t = parse_transcript(FIXTURES / "support_session.jsonl", operator_id="alex_j")
    report = extract_persona_draft(t)
    empathy = next(tr for tr in report.traits if tr.dimension == "emotional.empathy")
    assert empathy.value > 0.4
