"""Mode activation and state evaluation.

Modes activate based on context signals. State machines transition based
on signal names matching transition triggers. Both are intentionally simple
and explainable: a mode either activates or it doesn't, and the reason is
recorded.
"""
from __future__ import annotations

from dataclasses import dataclass

from persona_os.spec.models import Mode, PersonaSpec, StateMachine


@dataclass
class ActivationDecision:
    """Why a mode was (or wasn't) activated."""

    mode_name: str
    active: bool
    matched_signals: list[str]
    reason: str


def _signal_matches(condition: str, signals: set[str]) -> bool:
    """A condition matches if it equals 'always' or any signal contains it.

    The match is intentionally lenient: signals like ``user_angry`` will
    match conditions ``angry``, ``user_angry``, or ``user_*``.
    """
    cond = condition.strip().lower()
    if cond in ("always", "*", "true"):
        return True
    if cond in signals:
        return True
    if cond.endswith("*"):
        prefix = cond[:-1]
        return any(s.startswith(prefix) for s in signals)
    return any(cond in s for s in signals)


def activate_modes(spec: PersonaSpec, signals: list[str]) -> tuple[list[Mode], list[ActivationDecision]]:
    """Return the list of active modes for a given set of context signals."""
    sigset = {s.lower() for s in signals}
    active: list[Mode] = []
    decisions: list[ActivationDecision] = []
    for mode in spec.modes:
        matched: list[str] = []
        for cond in mode.activate_when:
            if _signal_matches(cond, sigset):
                matched.append(cond)
        if matched:
            active.append(mode)
            decisions.append(
                ActivationDecision(
                    mode_name=mode.name,
                    active=True,
                    matched_signals=matched,
                    reason=f"matched {len(matched)} condition(s)",
                )
            )
        else:
            decisions.append(
                ActivationDecision(
                    mode_name=mode.name,
                    active=False,
                    matched_signals=[],
                    reason="no activation conditions matched",
                )
            )
    return active, decisions


def evaluate_state(
    state: StateMachine | None,
    current: str | None,
    signals: list[str],
) -> tuple[str | None, list[str]]:
    """Apply state transitions based on incoming signals.

    Returns the new state and a list of human-readable transition explanations.
    """
    if state is None:
        return None, []
    cur = current or state.initial
    if cur not in state.states:
        cur = state.initial
    sigset = {s.lower() for s in signals}
    explanations: list[str] = []
    # Apply at most one transition per call to keep behavior predictable.
    for t in state.transitions:
        if t.from_state != cur:
            continue
        if _signal_matches(t.on, sigset):
            explanations.append(f"{cur} -> {t.to_state} on '{t.on}'")
            cur = t.to_state
            break
    return cur, explanations
