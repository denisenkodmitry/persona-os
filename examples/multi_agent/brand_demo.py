"""Multi-agent governance demo: shared brand core + role overlays + consistency check."""
from persona_os import load_persona
from persona_os.multi_agent import (
    AgentRegistry,
    BrandCore,
    apply_brand_core,
    check_consistency,
)
from persona_os.spec.models import Policy, RuleSeverity, Style

from pathlib import Path


def main() -> None:
    base_dir = Path(__file__).parent.parent / "personas"
    support = load_persona(base_dir / "support_agent.yaml")
    expert = load_persona(base_dir / "expert_dev.yaml")

    brand = BrandCore(
        name="acme_brand",
        style=Style(verbosity="balanced"),
        forbidden_phrases=["calm down", "that's not my problem"],
        required_disclaimers=[],
        policies=[
            Policy(
                id="no_legal_advice",
                description="Never give legal advice on behalf of the company.",
                forbidden=["legally", "lawsuit"],
                severity=RuleSeverity.HARD,
            )
        ],
    )

    support = apply_brand_core(support, brand)
    expert = apply_brand_core(expert, brand)

    registry = AgentRegistry(brand_core=brand)
    registry.register("support", support)
    registry.register("expert", expert)

    report = check_consistency(registry)
    print(f"Brand: {report.brand}")
    print(f"OK: {report.ok}")
    for issue in report.issues:
        print(f"  - [{issue.persona}/{issue.kind}] {issue.message}")


if __name__ == "__main__":
    main()
