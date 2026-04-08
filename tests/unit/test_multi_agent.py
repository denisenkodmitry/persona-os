"""Tests for multi-agent governance."""
from __future__ import annotations

from persona_os.multi_agent import (
    AgentRegistry,
    BrandCore,
    apply_brand_core,
    check_consistency,
)
from persona_os.spec.models import (
    Identity,
    Metadata,
    PersonaSpec,
    Policy,
    RuleSeverity,
    Style,
)


def _persona(name: str, verbosity: str = "balanced", forbidden: list[str] | None = None) -> PersonaSpec:
    return PersonaSpec(
        metadata=Metadata(name=name),
        identity=Identity(role=name),
        style=Style(verbosity=verbosity, forbidden_phrases=forbidden or []),
    )


def test_apply_brand_core_merges_forbidden():
    p = _persona("a")
    core = BrandCore(name="b", forbidden_phrases=["bad"])
    merged = apply_brand_core(p, core)
    assert "bad" in merged.style.forbidden_phrases


def test_consistency_detects_weakened_policy():
    core = BrandCore(
        name="b",
        policies=[Policy(id="x", description="x", severity=RuleSeverity.CRITICAL)],
    )
    p = _persona("a")
    p_dict = p.model_dump()
    p_dict["policies"] = [{"id": "x", "description": "x", "severity": "soft"}]
    p2 = PersonaSpec.model_validate(p_dict)
    reg = AgentRegistry(brand_core=core)
    reg.register("a", p2)
    report = check_consistency(reg)
    assert any(i.kind == "weakened_policy" for i in report.issues)


def test_consistency_detects_verbosity_divergence():
    core = BrandCore(name="b")
    reg = AgentRegistry(brand_core=core)
    reg.register("a", _persona("a", verbosity="terse"))
    reg.register("b", _persona("b", verbosity="detailed"))
    report = check_consistency(reg)
    assert any(i.kind == "verbosity_divergence" for i in report.issues)
