"""Semantic diff of *compiled* persona instructions.

While :mod:`persona_os.diff.diff` compares specs at the YAML/model level,
this module diffs what the model actually *sees* — the compiled system
prompt. Two specs that look different in YAML can produce identical
instructions; two that look similar in YAML can produce very different
ones.

Usage::

    from persona_os.diff.compiled_diff import diff_compiled, summarize_compiled_diff
    from persona_os.compiler.compiler import Compiler, CompileContext

    compiled_a = Compiler().compile(spec_a)
    compiled_b = Compiler().compile(spec_b)
    report = diff_compiled(compiled_a, compiled_b)
    print(summarize_compiled_diff(report))
"""
from __future__ import annotations

import difflib
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class SectionChange(str, Enum):
    ADDED = "added"
    REMOVED = "removed"
    CHANGED = "changed"
    UNCHANGED = "unchanged"


class SectionDiff(BaseModel):
    """Diff of one system-prompt section between two compiled personas."""

    model_config = ConfigDict(extra="forbid")

    index: int              # section number (1-based) in the longer prompt
    change: SectionChange
    text_before: str | None = None
    text_after: str | None = None
    similarity: float | None = None   # 0.0 - 1.0 for CHANGED sections


class CompiledDiff(BaseModel):
    """Full diff between two compiled system prompts."""

    model_config = ConfigDict(extra="forbid")

    persona_a: str
    persona_b: str
    total_chars_a: int
    total_chars_b: int
    char_delta: int              # total_chars_b - total_chars_a
    sections_a: int
    sections_b: int
    section_diffs: list[SectionDiff] = Field(default_factory=list)
    modes_added: list[str] = Field(default_factory=list)
    modes_removed: list[str] = Field(default_factory=list)
    rules_added: list[str] = Field(default_factory=list)
    rules_removed: list[str] = Field(default_factory=list)
    overall_similarity: float = 1.0   # 0.0 = completely different, 1.0 = identical

    @property
    def identical(self) -> bool:
        return self.overall_similarity == 1.0

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


def diff_compiled(compiled_a: Any, compiled_b: Any) -> CompiledDiff:
    """Compare two :class:`~persona_os.compiler.compiler.CompiledPersona` objects.

    Args:
        compiled_a: Compiled persona A (baseline).
        compiled_b: Compiled persona B (candidate).

    Returns:
        A :class:`CompiledDiff` with section-level and metadata-level diffs.
    """
    name_a = getattr(compiled_a, "persona_name", "A") or "A"
    name_b = getattr(compiled_b, "persona_name", "B") or "B"

    instr_a: str = compiled_a.system_instruction
    instr_b: str = compiled_b.system_instruction

    # Overall character-level similarity
    overall_sim = difflib.SequenceMatcher(None, instr_a, instr_b).ratio()

    # Section-level diff — split by double newline
    secs_a = [s.strip() for s in instr_a.split("\n\n") if s.strip()]
    secs_b = [s.strip() for s in instr_b.split("\n\n") if s.strip()]

    section_diffs = _diff_sections(secs_a, secs_b)

    # Mode / rule set differences
    modes_a = set(compiled_a.active_mode_names)
    modes_b = set(compiled_b.active_mode_names)
    rules_a = set(compiled_a.active_rule_ids)
    rules_b = set(compiled_b.active_rule_ids)

    return CompiledDiff(
        persona_a=name_a,
        persona_b=name_b,
        total_chars_a=len(instr_a),
        total_chars_b=len(instr_b),
        char_delta=len(instr_b) - len(instr_a),
        sections_a=len(secs_a),
        sections_b=len(secs_b),
        section_diffs=section_diffs,
        modes_added=sorted(modes_b - modes_a),
        modes_removed=sorted(modes_a - modes_b),
        rules_added=sorted(rules_b - rules_a),
        rules_removed=sorted(rules_a - rules_b),
        overall_similarity=round(overall_sim, 4),
    )


def summarize_compiled_diff(report: CompiledDiff) -> str:
    """Return a human-readable summary of a compiled diff."""
    lines: list[str] = []

    if report.identical:
        lines.append(
            f"Compiled instructions identical: {report.persona_a} ≡ {report.persona_b} "
            f"({report.total_chars_a} chars)"
        )
        return "\n".join(lines)

    lines.append(
        f"Compiled diff: {report.persona_a} → {report.persona_b}  "
        f"similarity={report.overall_similarity:.0%}  "
        f"chars {report.total_chars_a:+} → {report.total_chars_b} "
        f"(Δ{report.char_delta:+d})"
    )

    if report.modes_added:
        lines.append(f"  Modes added:   {', '.join(report.modes_added)}")
    if report.modes_removed:
        lines.append(f"  Modes removed: {', '.join(report.modes_removed)}")
    if report.rules_added:
        lines.append(f"  Rules added:   {', '.join(report.rules_added)}")
    if report.rules_removed:
        lines.append(f"  Rules removed: {', '.join(report.rules_removed)}")

    changes = [d for d in report.section_diffs if d.change != SectionChange.UNCHANGED]
    if changes:
        lines.append(f"\n  Section changes ({len(changes)}):")
        for d in changes:
            marker = {"added": "+", "removed": "-", "changed": "~"}.get(d.change.value, "?")
            if d.change == SectionChange.CHANGED and d.similarity is not None:
                sim = f"  similarity={d.similarity:.0%}"
            else:
                sim = ""
            text = d.text_after or d.text_before or ""
            preview = text.splitlines()[0][:80] if text else ""
            lines.append(f"    [{marker}] §{d.index}  {preview}…{sim}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _diff_sections(secs_a: list[str], secs_b: list[str]) -> list[SectionDiff]:
    """Align sections between two prompts using difflib opcodes."""
    matcher = difflib.SequenceMatcher(None, secs_a, secs_b, autojunk=False)
    result: list[SectionDiff] = []
    idx = 1  # human-friendly 1-based index

    for opcode, a0, a1, b0, b1 in matcher.get_opcodes():
        if opcode == "equal":
            for i in range(a1 - a0):
                result.append(
                    SectionDiff(index=idx, change=SectionChange.UNCHANGED, text_after=secs_a[a0 + i])
                )
                idx += 1
        elif opcode == "replace":
            # Pair up changed sections; any leftovers become add/remove
            pairs = min(a1 - a0, b1 - b0)
            for i in range(pairs):
                sec_a = secs_a[a0 + i]
                sec_b = secs_b[b0 + i]
                sim = difflib.SequenceMatcher(None, sec_a, sec_b).ratio()
                result.append(
                    SectionDiff(
                        index=idx,
                        change=SectionChange.CHANGED,
                        text_before=sec_a,
                        text_after=sec_b,
                        similarity=round(sim, 4),
                    )
                )
                idx += 1
            # Extra removed sections
            for i in range(pairs, a1 - a0):
                result.append(
                    SectionDiff(index=idx, change=SectionChange.REMOVED, text_before=secs_a[a0 + i])
                )
                idx += 1
            # Extra added sections
            for i in range(pairs, b1 - b0):
                result.append(
                    SectionDiff(index=idx, change=SectionChange.ADDED, text_after=secs_b[b0 + i])
                )
                idx += 1
        elif opcode == "delete":
            for i in range(a1 - a0):
                result.append(
                    SectionDiff(index=idx, change=SectionChange.REMOVED, text_before=secs_a[a0 + i])
                )
                idx += 1
        elif opcode == "insert":
            for i in range(b1 - b0):
                result.append(
                    SectionDiff(index=idx, change=SectionChange.ADDED, text_after=secs_b[b0 + i])
                )
                idx += 1

    return result


__all__ = ["CompiledDiff", "SectionDiff", "diff_compiled", "summarize_compiled_diff"]
