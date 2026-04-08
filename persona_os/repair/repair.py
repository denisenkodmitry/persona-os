"""Behavior repair.

When the drift detector flags a problem, the repair module decides what
to do about it. The choice is explicit and configurable, never silent.
"""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from persona_os.adapters.base import AdapterRequest, Message, ModelAdapter, Role
from persona_os.compiler.compiler import CompiledPersona
from persona_os.drift.detector import DriftReport
from persona_os.spec.models import PersonaSpec


class RepairPolicy(str, Enum):
    NONE = "none"
    ADVISORY = "advisory"
    NEXT_TURN = "next_turn"
    REGENERATE = "regenerate"


class RepairResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    policy: RepairPolicy
    triggered: bool
    advisory: str | None = None
    next_turn_instruction: str | None = None
    replaced_text: str | None = None
    repair_attempts: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


def _build_correction_instruction(drift: DriftReport) -> str:
    lines = ["Your previous draft had behavioral drift. Correct the following:"]
    for f in drift.findings:
        rule = f" (rule {f.rule_id})" if f.rule_id else ""
        lines.append(f"- [{f.dimension.value}/{f.severity.value}]{rule} {f.message}")
    lines.append("Rewrite your response so it complies with the persona instructions.")
    return "\n".join(lines)


def apply_repair(
    policy: RepairPolicy,
    spec: PersonaSpec,
    compiled: CompiledPersona,
    drift: DriftReport,
    adapter: ModelAdapter,
    request: AdapterRequest,
    original_text: str,
) -> RepairResult:
    """Apply the configured repair policy. Always returns a RepairResult."""
    if policy == RepairPolicy.NONE or not drift.has_violations():
        return RepairResult(policy=policy, triggered=False)

    advisory = _build_correction_instruction(drift)

    if policy == RepairPolicy.ADVISORY:
        return RepairResult(policy=policy, triggered=True, advisory=advisory)

    if policy == RepairPolicy.NEXT_TURN:
        return RepairResult(
            policy=policy,
            triggered=True,
            advisory=advisory,
            next_turn_instruction=advisory,
        )

    if policy == RepairPolicy.REGENERATE:
        repair_request = AdapterRequest(
            system=request.system + "\n\n" + advisory,
            messages=request.messages
            + [Message(role=Role.ASSISTANT, content=original_text)],
            model=request.model,
            temperature=request.temperature,
            max_tokens=request.max_tokens,
        )
        try:
            response = adapter.generate(repair_request)
            return RepairResult(
                policy=policy,
                triggered=True,
                advisory=advisory,
                replaced_text=response.text,
                repair_attempts=1,
                metadata={"model": response.model or ""},
            )
        except Exception as e:
            return RepairResult(
                policy=policy,
                triggered=True,
                advisory=advisory,
                metadata={"error": str(e)},
            )

    return RepairResult(policy=policy, triggered=False)
