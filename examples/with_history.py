"""Persistent history quickstart.

Runs a few turns against a persona, persists every result to a JSONL
artifact store, and then queries the store to inspect the records.

    PYTHONPATH=. .venv/bin/python examples/with_history.py
"""
from __future__ import annotations

from pathlib import Path

from persona_os import (
    JSONLArtifactStore,
    MockAdapter,
    Runtime,
    RunQuery,
    load_persona,
)

PERSONA = Path(__file__).parent / "personas" / "support_agent.yaml"
STORE_PATH = Path(__file__).parent / "_runs.jsonl"


def main() -> None:
    spec = load_persona(PERSONA)
    store = JSONLArtifactStore(STORE_PATH)

    adapter = MockAdapter(
        responses=[
            "I'm sorry to hear that — let me look into your account right away.",
            "Could you share the email on the account so I can check the charges?",
            "Got it, I see the issue. I'll process the refund within 24 hours.",
        ]
    )
    runtime = Runtime(
        spec, adapter, store=store, session_id="demo-session", tags=["demo"]
    )

    runtime.step("This is the THIRD time I've been billed wrongly!")
    runtime.step("My email is user@example.com.")
    runtime.step("Thanks. How long does the refund take?")

    print(f"Saved {len(store)} runs to {STORE_PATH}")
    print()

    # Query: just the runs in this session
    runs = store.query(RunQuery(session_id="demo-session"))
    print(f"Session runs: {len(runs)}")
    for r in runs:
        print(f"  - [{r.timestamp.isoformat(timespec='seconds')}] {r.user_message[:50]!r}")
        if r.result.drift and r.result.drift.findings:
            for f in r.result.drift.findings:
                print(f"      drift: {f.dimension.value}/{f.severity.value} {f.message}")

    print()
    print(f"Try: persona runs list {STORE_PATH}")


if __name__ == "__main__":
    main()
