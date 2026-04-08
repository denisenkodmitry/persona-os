"""Plain text helpers used across drift, extraction, and rendering."""
from __future__ import annotations

import re

_WS = re.compile(r"\s+")
_SENT = re.compile(r"[.!?]+")


def normalize_whitespace(text: str) -> str:
    return _WS.sub(" ", text).strip()


def word_count(text: str) -> int:
    return len(normalize_whitespace(text).split()) if text else 0


def sentence_count(text: str) -> int:
    return len([s for s in _SENT.split(text) if s.strip()])


def contains_any(text: str, needles: list[str], case_sensitive: bool = False) -> list[str]:
    """Return all needles found in text."""
    if not needles:
        return []
    hay = text if case_sensitive else text.lower()
    found: list[str] = []
    for n in needles:
        nn = n if case_sensitive else n.lower()
        if nn and nn in hay:
            found.append(n)
    return found
