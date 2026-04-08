"""Semantic diff between two PersonaSpec versions."""
from persona_os.diff.diff import (
    DiffEntry,
    DiffKind,
    SpecDiff,
    diff_personas,
    summarize_diff,
)

__all__ = ["DiffEntry", "DiffKind", "SpecDiff", "diff_personas", "summarize_diff"]
