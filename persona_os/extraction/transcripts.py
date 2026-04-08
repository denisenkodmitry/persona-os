"""Transcript ingestion and normalization.

Supported formats:
  * JSONL with one turn per line: {"role": "user|operator", "text": "..."}
  * Plain text with "USER:" / "OPERATOR:" prefixes (case insensitive)
  * Python list of dicts via parse_transcript()
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from persona_os.utils.text import normalize_whitespace


class Turn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str  # "user" | "operator"
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class Transcript(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str | None = None
    operator_id: str | None = None
    turns: list[Turn]

    @property
    def operator_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.role == "operator"]

    @property
    def user_turns(self) -> list[Turn]:
        return [t for t in self.turns if t.role == "user"]


_ROLE_ALIASES = {
    "user": "user",
    "customer": "user",
    "client": "user",
    "operator": "operator",
    "agent": "operator",
    "assistant": "operator",
    "support": "operator",
    "rep": "operator",
}


def _normalize_role(raw: str) -> str | None:
    return _ROLE_ALIASES.get(raw.strip().lower())


def parse_transcript(
    data: str | list[dict[str, Any]] | Path,
    source: str | None = None,
    operator_id: str | None = None,
) -> Transcript:
    """Parse a transcript from string, list of dicts, or file path."""
    if isinstance(data, Path):
        source = source or str(data)
        text = data.read_text()
        if data.suffix == ".jsonl":
            return _parse_jsonl(text, source, operator_id)
        return _parse_plain(text, source, operator_id)
    if isinstance(data, list):
        turns = [_dict_to_turn(d) for d in data]
        turns = [t for t in turns if t is not None]
        return Transcript(source=source, operator_id=operator_id, turns=turns)
    if isinstance(data, str):
        stripped = data.strip()
        if stripped.startswith("{"):
            return _parse_jsonl(stripped, source, operator_id)
        return _parse_plain(stripped, source, operator_id)
    raise TypeError(f"Unsupported transcript input type: {type(data)!r}")


def _dict_to_turn(d: dict[str, Any]) -> Turn | None:
    role = _normalize_role(str(d.get("role", "")))
    if role is None:
        return None
    text = normalize_whitespace(str(d.get("text", d.get("content", ""))))
    if not text:
        return None
    return Turn(role=role, text=text, metadata={k: v for k, v in d.items() if k not in {"role", "text", "content"}})


def _parse_jsonl(text: str, source: str | None, operator_id: str | None) -> Transcript:
    turns: list[Turn] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        turn = _dict_to_turn(d)
        if turn is not None:
            turns.append(turn)
    return Transcript(source=source, operator_id=operator_id, turns=turns)


def _parse_plain(text: str, source: str | None, operator_id: str | None) -> Transcript:
    turns: list[Turn] = []
    current_role: str | None = None
    buffer: list[str] = []
    for raw in text.splitlines():
        line = raw.rstrip()
        if ":" in line:
            head, _, rest = line.partition(":")
            role = _normalize_role(head)
            if role is not None:
                if current_role is not None and buffer:
                    turns.append(Turn(role=current_role, text=normalize_whitespace(" ".join(buffer))))
                current_role = role
                buffer = [rest.strip()]
                continue
        if current_role is not None:
            buffer.append(line.strip())
    if current_role is not None and buffer:
        turns.append(Turn(role=current_role, text=normalize_whitespace(" ".join(buffer))))
    return Transcript(source=source, operator_id=operator_id, turns=turns)
