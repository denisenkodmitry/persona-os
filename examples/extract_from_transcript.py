"""Extract a draft persona from a sample transcript."""
from pathlib import Path

from persona_os.extraction import extract_persona_draft, parse_transcript

TRANSCRIPT = Path(__file__).parent / "transcripts" / "support_session.jsonl"


def main() -> None:
    transcript = parse_transcript(TRANSCRIPT, operator_id="alex_j")
    report = extract_persona_draft(transcript)

    print(f"Operator: {report.operator_id}")
    print(f"Sample size: {report.sample_size} operator turns")
    print("\nExtracted traits:")
    for t in report.traits:
        print(f"  - {t.dimension}: {t.value}  (confidence={t.confidence:.2f})")
        print(f"    why: {t.rationale}")
    print("\nSuggested persona name:", report.suggested_persona.metadata.name)
    print("Style verbosity:", report.suggested_persona.style.verbosity)
    print("Empathy:", report.suggested_persona.emotional.empathy)
    print("\nNotes:")
    for n in report.notes:
        print(f"  · {n}")


if __name__ == "__main__":
    main()
