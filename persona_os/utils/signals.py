"""Heuristic signal inference from a user message.

Signals are short lowercase tokens used by the compiler to activate
modes and state transitions. This module provides a small set of
default heuristics; users can replace it with their own classifier.
"""
from __future__ import annotations

import re

_ANGRY = re.compile(r"\b(angry|furious|pissed|outrageous|unacceptable|terrible|worst|hate|stupid)\b", re.I)
_URGENT = re.compile(r"\b(urgent|asap|immediately|now|right now|emergency)\b", re.I)
_QUESTION = re.compile(r"\?\s*$")
_EXPERT = re.compile(r"\b(api|sdk|stack trace|null pointer|kubernetes|regex|tensor|gradient)\b", re.I)
_SHOUT = re.compile(r"[A-Z]{4,}")


def infer_signals(user_text: str, history_length: int = 0) -> list[str]:
    """Infer activation signals from a single user message and history depth."""
    signals: set[str] = set()
    if not user_text:
        return []
    if _ANGRY.search(user_text) or (_SHOUT.search(user_text) and "!" in user_text):
        signals.add("user_angry")
    if _URGENT.search(user_text):
        signals.add("urgent")
    if _QUESTION.search(user_text):
        signals.add("question")
    if _EXPERT.search(user_text):
        signals.add("expert_mode")
    if history_length >= 6:
        signals.add("long_thread")
    if len(user_text.split()) > 80:
        signals.add("long_message")
    return sorted(signals)
