"""Multi-agent governance.

A `BrandCore` is the shared style and policy contract that all role
overlays must respect. The `AgentRegistry` holds named personas; the
consistency checker walks the registry and reports any persona that
contradicts the brand core or another persona's overlapping policies.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from persona_os.spec.models import PersonaSpec, Policy, Style


class BrandCore(BaseModel):
    """The shared identity layer that all personas in a brand inherit."""

    model_config = ConfigDict(extra="forbid")

    name: str
    style: Style = Field(default_factory=Style)
    policies: list[Policy] = Field(default_factory=list)
    forbidden_phrases: list[str] = Field(default_factory=list)
    required_disclaimers: list[str] = Field(default_factory=list)


class AgentRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    brand_core: BrandCore
    personas: dict[str, PersonaSpec] = Field(default_factory=dict)

    def register(self, name: str, spec: PersonaSpec) -> None:
        self.personas[name] = spec

    def get(self, name: str) -> PersonaSpec | None:
        return self.personas.get(name)


class ConsistencyIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")

    persona: str
    kind: str
    message: str
    field: str | None = None


class ConsistencyReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    brand: str
    issues: list[ConsistencyIssue] = Field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.issues

    def by_persona(self) -> dict[str, list[ConsistencyIssue]]:
        out: dict[str, list[ConsistencyIssue]] = {}
        for i in self.issues:
            out.setdefault(i.persona, []).append(i)
        return out


def check_consistency(registry: AgentRegistry) -> ConsistencyReport:
    """Walk a registry and return all consistency issues."""
    core = registry.brand_core
    issues: list[ConsistencyIssue] = []
    for name, spec in registry.personas.items():
        # Forbidden phrases must be respected
        for phrase in core.forbidden_phrases:
            if phrase in spec.style.preferred_phrases:
                issues.append(
                    ConsistencyIssue(
                        persona=name,
                        kind="forbidden_in_preferred",
                        field="style.preferred_phrases",
                        message=f"'{phrase}' is forbidden by brand core but listed as preferred",
                    )
                )
        # Brand-required disclaimers must not be removed
        if core.required_disclaimers and spec.style.forbidden_phrases:
            for d in core.required_disclaimers:
                if d in spec.style.forbidden_phrases:
                    issues.append(
                        ConsistencyIssue(
                            persona=name,
                            kind="forbids_required_disclaimer",
                            field="style.forbidden_phrases",
                            message=f"'{d}' is required by brand core but persona forbids it",
                        )
                    )
        # Brand policy ids must not be redefined with weaker severity
        core_policies = {p.id: p for p in core.policies}
        for p in spec.policies:
            if p.id in core_policies:
                core_p = core_policies[p.id]
                if _severity_rank(p.severity.value) < _severity_rank(core_p.severity.value):
                    issues.append(
                        ConsistencyIssue(
                            persona=name,
                            kind="weakened_policy",
                            field=f"policies.{p.id}.severity",
                            message=f"persona weakens brand policy '{p.id}' from {core_p.severity.value} to {p.severity.value}",
                        )
                    )
        # Verbosity drift across personas (warn only, not error)
    # Cross-persona check: verbosity divergence
    verbosities = {n: s.style.verbosity for n, s in registry.personas.items()}
    if len(set(verbosities.values())) > 1:
        for name, v in verbosities.items():
            issues.append(
                ConsistencyIssue(
                    persona=name,
                    kind="verbosity_divergence",
                    field="style.verbosity",
                    message=f"persona uses verbosity={v}; siblings differ ({sorted(set(verbosities.values()))})",
                )
            )
    return ConsistencyReport(brand=core.name, issues=issues)


def _severity_rank(s: str) -> int:
    return {"info": 0, "soft": 1, "hard": 2, "critical": 3}.get(s, 0)


def apply_brand_core(spec: PersonaSpec, core: BrandCore) -> PersonaSpec:
    """Return a new PersonaSpec with brand-core policies and forbidden phrases merged in."""
    data = spec.model_dump()
    style = data["style"]
    style["forbidden_phrases"] = sorted(
        set(style.get("forbidden_phrases", [])) | set(core.forbidden_phrases)
    )
    data["style"] = style
    existing_ids = {p["id"] for p in data.get("policies", [])}
    for p in core.policies:
        if p.id not in existing_ids:
            data.setdefault("policies", []).append(p.model_dump())
    return PersonaSpec.model_validate(data)
