"""Semantic diff between two PersonaSpec versions.

The goal is *behavioral meaning*, not textual change. We compare
identity, style, rules, policies, and modes by id and report what
was added, removed, or changed.
"""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from persona_os.spec.models import PersonaSpec


class DiffKind(str, Enum):
    ADDED = "added"
    REMOVED = "removed"
    CHANGED = "changed"


class DiffEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    section: str
    item_id: str
    kind: DiffKind
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None
    field_changes: dict[str, dict[str, Any]] = Field(default_factory=dict)


class SpecDiff(BaseModel):
    model_config = ConfigDict(extra="forbid")

    left_name: str
    right_name: str
    left_version: str
    right_version: str
    entries: list[DiffEntry] = Field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.entries)

    def by_kind(self, kind: DiffKind) -> list[DiffEntry]:
        return [e for e in self.entries if e.kind == kind]


def _index(items: list[Any], key: str) -> dict[str, Any]:
    return {getattr(i, key): i for i in items}


def _diff_dicts(a: dict[str, Any], b: dict[str, Any]) -> dict[str, dict[str, Any]]:
    changes: dict[str, dict[str, Any]] = {}
    keys = set(a) | set(b)
    for k in sorted(keys):
        if a.get(k) != b.get(k):
            changes[k] = {"before": a.get(k), "after": b.get(k)}
    return changes


def _diff_collection(
    section: str,
    left: list[Any],
    right: list[Any],
    key: str,
) -> list[DiffEntry]:
    li = _index(left, key)
    ri = _index(right, key)
    out: list[DiffEntry] = []
    for k in sorted(set(li) | set(ri)):
        if k in li and k not in ri:
            out.append(
                DiffEntry(
                    section=section,
                    item_id=k,
                    kind=DiffKind.REMOVED,
                    before=li[k].model_dump(mode="json"),
                )
            )
        elif k in ri and k not in li:
            out.append(
                DiffEntry(
                    section=section,
                    item_id=k,
                    kind=DiffKind.ADDED,
                    after=ri[k].model_dump(mode="json"),
                )
            )
        else:
            a = li[k].model_dump(mode="json")
            b = ri[k].model_dump(mode="json")
            changes = _diff_dicts(a, b)
            if changes:
                out.append(
                    DiffEntry(
                        section=section,
                        item_id=k,
                        kind=DiffKind.CHANGED,
                        before=a,
                        after=b,
                        field_changes=changes,
                    )
                )
    return out


def diff_personas(left: PersonaSpec, right: PersonaSpec) -> SpecDiff:
    """Compare two persona specs and return a structured diff."""
    entries: list[DiffEntry] = []

    # Identity
    li = left.identity.model_dump(mode="json")
    ri = right.identity.model_dump(mode="json")
    id_changes = _diff_dicts(li, ri)
    if id_changes:
        entries.append(
            DiffEntry(
                section="identity",
                item_id="identity",
                kind=DiffKind.CHANGED,
                before=li,
                after=ri,
                field_changes=id_changes,
            )
        )

    # Style
    ls = left.style.model_dump(mode="json")
    rs = right.style.model_dump(mode="json")
    style_changes = _diff_dicts(ls, rs)
    if style_changes:
        entries.append(
            DiffEntry(
                section="style",
                item_id="style",
                kind=DiffKind.CHANGED,
                before=ls,
                after=rs,
                field_changes=style_changes,
            )
        )

    # Emotional
    le = left.emotional.model_dump(mode="json")
    re_ = right.emotional.model_dump(mode="json")
    em_changes = _diff_dicts(le, re_)
    if em_changes:
        entries.append(
            DiffEntry(
                section="emotional",
                item_id="emotional",
                kind=DiffKind.CHANGED,
                before=le,
                after=re_,
                field_changes=em_changes,
            )
        )

    entries.extend(_diff_collection("rules", left.rules, right.rules, "id"))
    entries.extend(_diff_collection("policies", left.policies, right.policies, "id"))
    entries.extend(_diff_collection("repair_rules", left.repair_rules, right.repair_rules, "id"))
    entries.extend(_diff_collection("modes", left.modes, right.modes, "name"))
    entries.extend(_diff_collection("examples", left.examples, right.examples, "id"))

    return SpecDiff(
        left_name=left.metadata.name,
        right_name=right.metadata.name,
        left_version=left.metadata.version,
        right_version=right.metadata.version,
        entries=entries,
    )


def summarize_diff(diff: SpecDiff) -> str:
    """Render a SpecDiff as a human-readable summary."""
    if not diff.entries:
        return f"No semantic changes between {diff.left_version} and {diff.right_version}."
    lines = [
        f"Persona diff: {diff.left_name}@{diff.left_version} → {diff.right_name}@{diff.right_version}",
        f"  added:   {len(diff.by_kind(DiffKind.ADDED))}",
        f"  removed: {len(diff.by_kind(DiffKind.REMOVED))}",
        f"  changed: {len(diff.by_kind(DiffKind.CHANGED))}",
        "",
    ]
    for e in diff.entries:
        prefix = {"added": "+", "removed": "-", "changed": "~"}[e.kind.value]
        lines.append(f"  {prefix} [{e.section}] {e.item_id}")
        for field, change in e.field_changes.items():
            lines.append(f"      {field}: {change['before']!r} → {change['after']!r}")
    return "\n".join(lines)
