"""LLM-as-a-judge scorer for behavior benchmarks.

Instead of (or in addition to) keyword assertions, a judge scorer asks a
separate LLM to evaluate whether a response meets a given criterion.

Usage in a test YAML::

    tests:
      - id: empathy_check
        user: "I'm really frustrated with this."
        judge_assertions:
          - "The response acknowledges the user's frustration before offering help"
          - "The response does not dismiss the user's feelings"

Usage in Python::

    from persona_os.bench.judge import JudgeScorer, JudgeConfig
    from persona_os.adapters.openai_compat import OpenAICompatAdapter

    judge_adapter = OpenAICompatAdapter(model="gpt-4o-mini", api_key="sk-...")
    scorer = JudgeScorer(judge_adapter)
    verdict = scorer.score(
        user_message="I'm frustrated",
        assistant_response="I understand. Let me help.",
        criterion="The response acknowledges the user's frustration",
    )
    print(verdict.passed, verdict.score, verdict.reasoning)
"""
from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from persona_os.adapters.base import AdapterRequest, Message, ModelAdapter, Role

_DEFAULT_JUDGE_PROMPT = """\
You are an impartial evaluator assessing whether an AI assistant's response satisfies a given criterion.

USER MESSAGE:
{user_message}

ASSISTANT RESPONSE:
{assistant_response}

CRITERION:
{criterion}

Evaluate strictly. Reply with a JSON object on a single line — no markdown, no code fences:
{{"score": <0.0 to 1.0>, "reasoning": "<one concise sentence>"}}

score meanings:
  1.0 = criterion fully satisfied
  0.5 = partially satisfied or ambiguous
  0.0 = criterion clearly violated or ignored
"""


class JudgeVerdict(BaseModel):
    """Result of a single judge evaluation."""

    model_config = ConfigDict(extra="forbid")

    criterion: str
    score: float  # 0.0 - 1.0
    passed: bool
    reasoning: str

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class JudgeConfig(BaseModel):
    """Configuration for the judge scorer."""

    model_config = ConfigDict(extra="forbid")

    threshold: float = Field(0.7, ge=0.0, le=1.0, description="score >= threshold → pass")
    prompt_template: str = _DEFAULT_JUDGE_PROMPT
    model: str | None = None  # override adapter default
    temperature: float = 0.0  # deterministic by default


class JudgeScorer:
    """Calls a ModelAdapter to evaluate whether a response meets a criterion.

    Parses JSON from the model output; falls back to a conservative
    ``score=0.0`` if the output is unparseable.
    """

    def __init__(
        self,
        adapter: ModelAdapter,
        config: JudgeConfig | None = None,
    ) -> None:
        self._adapter = adapter
        self._config = config or JudgeConfig()

    def score(
        self,
        user_message: str,
        assistant_response: str,
        criterion: str,
    ) -> JudgeVerdict:
        """Ask the judge LLM to evaluate one criterion."""
        prompt = self._config.prompt_template.format(
            user_message=user_message,
            assistant_response=assistant_response,
            criterion=criterion,
        )
        request = AdapterRequest(
            system="You are a strict, impartial evaluator. Reply only with the JSON asked for.",
            messages=[Message(role=Role.USER, content=prompt)],
            model=self._config.model,
            temperature=self._config.temperature,
        )
        response = self._adapter.generate(request)
        raw_score, reasoning = _parse_judge_response(response.text)
        passed = raw_score >= self._config.threshold
        return JudgeVerdict(
            criterion=criterion,
            score=raw_score,
            passed=passed,
            reasoning=reasoning,
        )

    def score_all(
        self,
        user_message: str,
        assistant_response: str,
        criteria: list[str],
    ) -> list[JudgeVerdict]:
        """Score multiple criteria, returning one verdict per criterion."""
        return [self.score(user_message, assistant_response, c) for c in criteria]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _parse_judge_response(text: str) -> tuple[float, str]:
    """Extract (score, reasoning) from raw judge output.

    Tries JSON parse first; falls back to regex extraction; falls back to 0.0.
    """
    # Strip markdown fences if present
    cleaned = re.sub(r"```[a-z]*\n?", "", text).strip()

    # Try full JSON parse
    try:
        obj = json.loads(cleaned)
        score = float(obj.get("score", 0.0))
        reasoning = str(obj.get("reasoning", ""))
        return max(0.0, min(1.0, score)), reasoning
    except (json.JSONDecodeError, ValueError, TypeError):
        pass

    # Regex fallback: find {"score": X.X, ...}
    m = re.search(r'"score"\s*:\s*([01](?:\.\d+)?)', cleaned)
    score = float(m.group(1)) if m else 0.0

    m2 = re.search(r'"reasoning"\s*:\s*"([^"]*)"', cleaned)
    reasoning = m2.group(1) if m2 else "unparseable judge output"

    return max(0.0, min(1.0, score)), reasoning


__all__ = ["JudgeConfig", "JudgeScorer", "JudgeVerdict"]
