"""Cost calculation for model calls.

Pricing is intentionally a plain in-memory table keyed on
``(provider, model)``. The default table ships a handful of OpenAI and
Anthropic entries so the common case "just works", but every entry is
overridable by users who want custom pricing — self-hosted models,
negotiated contracts, or providers we don't know about yet.

Design notes:
  * The core is provider-neutral, so nothing in here imports from any
    adapter. Cost is computed from prompt/completion token counts that
    adapters are responsible for reporting.
  * ``PricingEntry`` uses USD per 1k tokens to match vendor docs; the
    ``CostCalculator`` converts to absolute USD at call time.
  * ``calculate_cost`` returns ``None`` if pricing is unknown rather
    than guessing — unknown cost is more useful than a silent zero.
"""
from __future__ import annotations

from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field


class PricingEntry(BaseModel):
    """Pricing for a single (provider, model) pair, USD per 1k tokens."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    prompt_usd_per_1k: float = Field(ge=0.0)
    completion_usd_per_1k: float = Field(ge=0.0)


PricingTable = Mapping[tuple[str, str], PricingEntry]


def _entry(provider: str, model: str, prompt: float, completion: float) -> tuple[tuple[str, str], PricingEntry]:
    return (provider, model), PricingEntry(
        provider=provider,
        model=model,
        prompt_usd_per_1k=prompt,
        completion_usd_per_1k=completion,
    )


# Default pricing as of early 2026. Users should override for anything
# they care about — these are reasonable defaults, not ground truth.
DEFAULT_PRICING: PricingTable = dict(
    [
        _entry("openai", "gpt-4o", 2.5, 10.0),
        _entry("openai", "gpt-4o-mini", 0.15, 0.60),
        _entry("openai", "gpt-4-turbo", 10.0, 30.0),
        _entry("openai", "gpt-3.5-turbo", 0.50, 1.50),
        _entry("anthropic", "claude-3-5-sonnet", 3.0, 15.0),
        _entry("anthropic", "claude-3-5-haiku", 0.80, 4.0),
        _entry("anthropic", "claude-3-opus", 15.0, 75.0),
        _entry("mock", "mock", 0.0, 0.0),
    ]
)


def calculate_cost(
    provider: str,
    model: str,
    prompt_tokens: int,
    completion_tokens: int,
    pricing: PricingTable | None = None,
) -> float | None:
    """Compute USD cost for a single model call.

    Returns ``None`` when the ``(provider, model)`` pair is not in the
    pricing table. Callers that prefer zero-for-unknown should coalesce.
    """
    table = pricing if pricing is not None else DEFAULT_PRICING
    entry = table.get((provider, model))
    if entry is None:
        return None
    return (prompt_tokens / 1000.0) * entry.prompt_usd_per_1k + (
        completion_tokens / 1000.0
    ) * entry.completion_usd_per_1k


class CostCalculator:
    """Pluggable cost calculator backed by a pricing table.

    Usage::

        calc = CostCalculator()  # uses DEFAULT_PRICING
        usd = calc.cost_for("openai", "gpt-4o-mini", prompt=120, completion=80)

    To override a specific entry without copying the whole table::

        calc = CostCalculator().with_override(
            "openai", "gpt-4o-mini", prompt_usd_per_1k=0.10, completion_usd_per_1k=0.40,
        )
    """

    def __init__(self, pricing: PricingTable | None = None) -> None:
        self._pricing: dict[tuple[str, str], PricingEntry] = dict(
            pricing if pricing is not None else DEFAULT_PRICING
        )

    @property
    def pricing(self) -> PricingTable:
        return self._pricing

    def cost_for(
        self,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> float | None:
        return calculate_cost(provider, model, prompt_tokens, completion_tokens, self._pricing)

    def with_override(
        self,
        provider: str,
        model: str,
        prompt_usd_per_1k: float,
        completion_usd_per_1k: float,
    ) -> CostCalculator:
        new = CostCalculator(self._pricing)
        new._pricing[(provider, model)] = PricingEntry(
            provider=provider,
            model=model,
            prompt_usd_per_1k=prompt_usd_per_1k,
            completion_usd_per_1k=completion_usd_per_1k,
        )
        return new

    def register(self, entry: PricingEntry) -> None:
        """Add or replace a pricing entry in place."""
        self._pricing[(entry.provider, entry.model)] = entry
