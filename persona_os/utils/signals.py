"""Signal inference: classify a user message into activation signals.

Signals are short lowercase tokens used by the compiler to activate
modes and state transitions. The default implementation is a tiny set
of regex heuristics — fast, deterministic, and good enough for the
common case. Production users can plug in their own classifier (regex,
keyword list, or full ML model) by passing any object that satisfies
the ``SignalInferer`` protocol to ``RuntimeConfig.signal_inferer``.

Design notes:
  * ``SignalInferer`` is a structural Protocol, not an ABC. Any object
    with an ``infer(user_text, history_length) -> list[str]`` method
    qualifies — no inheritance required.
  * The free function ``infer_signals`` remains as a backward-compatible
    shortcut that delegates to the default inferer. Existing imports
    continue to work unchanged.
  * Custom inferers must return a *sorted, deduplicated* list to keep
    compiler activation deterministic. ``CompositeSignalInferer`` is
    provided as a convenience for stacking multiple inferers.
"""
from __future__ import annotations

import re
from typing import Protocol, runtime_checkable

_ANGRY = re.compile(
    r"\b(angry|furious|pissed|outrageous|unacceptable|terrible|worst|hate|stupid)\b",
    re.I,
)
_URGENT = re.compile(r"\b(urgent|asap|immediately|now|right now|emergency)\b", re.I)
_QUESTION = re.compile(r"\?\s*$")
_EXPERT = re.compile(
    r"\b(api|sdk|stack trace|null pointer|kubernetes|regex|tensor|gradient)\b", re.I
)
_SHOUT = re.compile(r"[A-Z]{4,}")


# ---------------------------------------------------------------------------
# Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class SignalInferer(Protocol):
    """Anything that can map a user message to a sorted list of signals."""

    def infer(self, user_text: str, history_length: int = 0) -> list[str]: ...


# ---------------------------------------------------------------------------
# Default heuristic inferer
# ---------------------------------------------------------------------------


class DefaultSignalInferer:
    """Regex-based signal inferer used when no override is supplied.

    Recognizes: ``user_angry``, ``urgent``, ``question``, ``expert_mode``,
    ``long_thread`` (history >= 6), ``long_message`` (>80 words).
    """

    name = "default"

    def infer(self, user_text: str, history_length: int = 0) -> list[str]:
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


# ---------------------------------------------------------------------------
# Composition helpers
# ---------------------------------------------------------------------------


class CompositeSignalInferer:
    """Run multiple inferers and union their outputs.

    Useful for layering: keep the default heuristic inferer for the
    cheap baseline signals and add a domain-specific classifier for
    custom tokens. Order does not affect output.
    """

    name = "composite"

    def __init__(self, *inferers: SignalInferer) -> None:
        self._inferers: tuple[SignalInferer, ...] = inferers

    def infer(self, user_text: str, history_length: int = 0) -> list[str]:
        out: set[str] = set()
        for inf in self._inferers:
            out.update(inf.infer(user_text, history_length))
        return sorted(out)


class KeywordSignalInferer:
    """Trivial inferer: emit a signal whenever any keyword is present.

    Mostly useful as a building block for ``CompositeSignalInferer`` or
    for very simple domain-specific signals (e.g. ``billing`` whenever
    the user says "invoice" or "charge").
    """

    name = "keyword"

    def __init__(self, mapping: dict[str, list[str]]) -> None:
        self._mapping = {
            signal: [k.lower() for k in keywords]
            for signal, keywords in mapping.items()
        }

    def infer(self, user_text: str, history_length: int = 0) -> list[str]:
        text = user_text.lower()
        out: set[str] = set()
        for signal, keywords in self._mapping.items():
            if any(k in text for k in keywords):
                out.add(signal)
        return sorted(out)


# ---------------------------------------------------------------------------
# Module-level singleton + backward-compatible function
# ---------------------------------------------------------------------------


_DEFAULT_INFERER = DefaultSignalInferer()


def infer_signals(user_text: str, history_length: int = 0) -> list[str]:
    """Backward-compatible shortcut delegating to ``DefaultSignalInferer``.

    The function form is preserved so existing imports
    (``from persona_os.utils.signals import infer_signals``) continue
    to work unchanged.
    """
    return _DEFAULT_INFERER.infer(user_text, history_length)


__all__ = [
    "CompositeSignalInferer",
    "DefaultSignalInferer",
    "KeywordSignalInferer",
    "SignalInferer",
    "infer_signals",
]
