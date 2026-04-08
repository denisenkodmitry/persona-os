"""Quickstart: load a persona, run one turn, inspect the artifacts."""
from pathlib import Path

from persona_os import MockAdapter, Runtime, load_persona

PERSONA = Path(__file__).parent / "personas" / "support_agent.yaml"


def main() -> None:
    spec = load_persona(PERSONA)

    adapter = MockAdapter(
        responder=lambda req: (
            "I'm really sorry you've been charged again — I understand how frustrating that is. "
            "Can you share the email on the account so I can review the charges with you?"
        )
    )
    runtime = Runtime(spec, adapter)

    result = runtime.step("This is the THIRD time I've been wrongly billed!")

    print("Assistant:", result.text)
    print("\nActive modes:", result.compiled.active_mode_names)
    print("Active rules:", result.compiled.active_rule_ids)
    print("State:", result.state_after)
    print("Drift score:", round(result.drift.overall_score, 3) if result.drift else "n/a")
    if result.drift:
        for f in result.drift.findings:
            print(f"  - [{f.dimension.value}/{f.severity.value}] {f.message}")


if __name__ == "__main__":
    main()
