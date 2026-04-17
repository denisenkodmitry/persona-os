"""A/B runner: compare two persona specs on the same inputs."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from persona_os.adapters.base import ModelAdapter
from persona_os.adapters.mock import MockAdapter
from persona_os.runtime.engine import Runtime
from persona_os.spec.models import PersonaSpec


class ABRunDelta(BaseModel):
    """Per-input comparison between spec A and spec B."""

    model_config = ConfigDict(extra="forbid")

    user_message: str
    response_a: str = ""
    response_b: str = ""
    score_a: float
    score_b: float
    score_delta: float
    findings_a: int
    findings_b: int
    word_count_a: int
    word_count_b: int
    cost_a: float | None = None
    cost_b: float | None = None


class ABReport(BaseModel):
    """Aggregate A/B comparison."""

    model_config = ConfigDict(extra="forbid")

    spec_a_name: str
    spec_a_version: str
    spec_b_name: str
    spec_b_version: str
    total_inputs: int = 0
    avg_score_delta: float = 0.0
    avg_word_delta: float = 0.0
    b_flagged_more: int = 0
    a_flagged_more: int = 0
    same_flagging: int = 0
    deltas: list[ABRunDelta] = Field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class ABRunner:
    """Run two persona specs against the same corpus and diff the results."""

    def __init__(
        self,
        spec_a: PersonaSpec,
        spec_b: PersonaSpec,
        *,
        adapter: ModelAdapter | None = None,
        canned_pool: list[str] | None = None,
    ) -> None:
        self._spec_a = spec_a
        self._spec_b = spec_b
        self._canned_pool = canned_pool
        self._adapter = adapter

    def _make_adapter(self, index: int) -> ModelAdapter:
        if self._adapter:
            return self._adapter
        if self._canned_pool:
            response = self._canned_pool[index % len(self._canned_pool)]
            return MockAdapter(default=response)
        return MockAdapter(default="OK")

    def run(self, corpus: list[str]) -> ABReport:
        """Run both specs against *corpus* and return a comparison report."""
        deltas: list[ABRunDelta] = []
        total_score_delta = 0.0
        total_word_delta = 0.0
        b_more = 0
        a_more = 0
        same = 0

        for i, message in enumerate(corpus):
            adapter = self._make_adapter(i)

            runtime_a = Runtime(self._spec_a, adapter)
            runtime_b = Runtime(self._spec_b, adapter)

            result_a = runtime_a.step(message)
            result_b = runtime_b.step(message)

            score_a = result_a.drift.overall_score if result_a.drift else 0.0
            score_b = result_b.drift.overall_score if result_b.drift else 0.0
            findings_a = len(result_a.drift.findings) if result_a.drift else 0
            findings_b = len(result_b.drift.findings) if result_b.drift else 0
            words_a = len(result_a.text.split())
            words_b = len(result_b.text.split())

            delta = ABRunDelta(
                user_message=message,
                response_a=result_a.text,
                response_b=result_b.text,
                score_a=score_a,
                score_b=score_b,
                score_delta=score_b - score_a,
                findings_a=findings_a,
                findings_b=findings_b,
                word_count_a=words_a,
                word_count_b=words_b,
                cost_a=result_a.cost_usd,
                cost_b=result_b.cost_usd,
            )
            deltas.append(delta)
            total_score_delta += delta.score_delta
            total_word_delta += words_b - words_a

            if findings_b > findings_a:
                b_more += 1
            elif findings_a > findings_b:
                a_more += 1
            else:
                same += 1

        n = len(corpus) or 1
        return ABReport(
            spec_a_name=self._spec_a.metadata.name,
            spec_a_version=self._spec_a.metadata.version,
            spec_b_name=self._spec_b.metadata.name,
            spec_b_version=self._spec_b.metadata.version,
            total_inputs=len(corpus),
            avg_score_delta=total_score_delta / n,
            avg_word_delta=total_word_delta / n,
            b_flagged_more=b_more,
            a_flagged_more=a_more,
            same_flagging=same,
            deltas=deltas,
        )
