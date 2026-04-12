"""A/B testing harness for persona specs.

Run two persona versions against the same input corpus and compare
drift deltas, word counts, cost, and rule-flagging differences. Uses
``MockAdapter`` with a seeded response pool so the diff is attributable
to the spec, not model randomness.
"""

from persona_os.ab.runner import ABReport, ABRunDelta, ABRunner

__all__ = [
    "ABReport",
    "ABRunDelta",
    "ABRunner",
]
