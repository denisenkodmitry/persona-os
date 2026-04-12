"""Async quickstart: stream a persona response with observability.

Demonstrates:

  * ``AsyncRuntime`` — same contract as ``Runtime`` but awaits the adapter
  * Streaming via ``AsyncRuntime.stream()``
  * ``Tracer`` — span tree of every stage
  * ``CostCalculator`` — per-call cost flowing through the result

Run with::

    PYTHONPATH=. .venv/bin/python examples/async_quickstart.py
"""
from __future__ import annotations

import asyncio
from pathlib import Path

from persona_os import (
    AsyncRuntime,
    CostCalculator,
    MockAdapter,
    RuntimeConfig,
    Tracer,
    load_persona,
)

PERSONA = Path(__file__).parent / "personas" / "support_agent.yaml"


async def main() -> None:
    spec = load_persona(PERSONA)

    calc = CostCalculator().with_override(
        "mock", "mock", prompt_usd_per_1k=0.10, completion_usd_per_1k=0.40
    )
    adapter = MockAdapter(
        responder=lambda req: (
            "I'm really sorry about the repeated charges — that's incredibly "
            "frustrating. Can you share the email on the account so I can "
            "review the history and get this fixed today?"
        ),
        cost_calculator=calc,
    )
    tracer = Tracer()
    runtime = AsyncRuntime(spec, adapter, RuntimeConfig(tracer=tracer))

    # --- streaming step ----------------------------------------------------
    print("Assistant (streamed): ", end="", flush=True)
    async for chunk in runtime.stream(
        "This is the THIRD time I've been wrongly billed!"
    ):
        # Print every delta (terminal chunks may carry a final tail or
        # repair replacement text).
        if chunk.delta:
            print(chunk.delta, end="", flush=True)
        if chunk.done:
            print()
            if chunk.usage:
                print(f"Usage: {chunk.usage}")
            if chunk.cost_usd is not None:
                print(f"Cost:  ${chunk.cost_usd:.6f}")

    # --- non-streaming step (second turn) ---------------------------------
    result = await runtime.step("my email is user@example.com")
    print("\nAssistant:", result.text)
    print(f"trace_id:      {result.trace_id}")
    print(f"total_ms:      {result.timings.get('total_ms'):.2f}")
    print(f"compile_ms:    {result.timings.get('compile_ms'):.2f}")
    print(f"generate_ms:   {result.timings.get('generate_ms'):.2f}")
    print(f"drift_ms:      {result.timings.get('drift_ms', 0.0):.2f}")
    print(f"cost_usd:      {result.cost_usd}")
    print(f"latency_ms:    {result.latency_ms}")
    print(f"active_modes:  {list(result.compiled.active_mode_names)}")
    print(f"state_after:   {result.state_after}")
    if result.drift and result.drift.findings:
        print("drift:")
        for f in result.drift.findings:
            print(f"  - [{f.dimension.value}/{f.severity.value}] {f.message}")
    print(f"\nSpan tree roots: {len(tracer.spans)}")
    for root in tracer.spans:
        print(f"  {root.name} ({root.duration_ms:.2f} ms)")
        for child in root.children:
            print(f"    └─ {child.name} ({child.duration_ms:.2f} ms)")


if __name__ == "__main__":
    asyncio.run(main())
