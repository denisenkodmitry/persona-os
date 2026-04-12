"""AsyncRuntime integration tests."""
from __future__ import annotations

from persona_os.adapters.base import StreamChunk
from persona_os.adapters.mock import MockAdapter
from persona_os.repair.repair import RepairPolicy
from persona_os.runtime.async_engine import AsyncRuntime
from persona_os.runtime.engine import RuntimeConfig


async def test_async_runtime_step_returns_runtime_result(support_persona):
    adapter = MockAdapter(default="I understand, let me help you right away.")
    runtime = AsyncRuntime(support_persona, adapter)
    result = await runtime.step("hello, I'm angry about my bill")
    assert result.text.startswith("I understand")
    assert result.compiled is not None
    assert result.drift is not None
    assert "generate_ms" in result.timings


async def test_async_runtime_history_persists(support_persona):
    adapter = MockAdapter(responses=["First reply.", "Second reply."])
    runtime = AsyncRuntime(support_persona, adapter)
    await runtime.step("hi")
    await runtime.step("follow up")
    assert len(runtime.history) == 4


async def test_async_runtime_advisory_repair(support_persona):
    adapter = MockAdapter(default="that's not my problem")
    runtime = AsyncRuntime(
        support_persona,
        adapter,
        RuntimeConfig(repair=RepairPolicy.ADVISORY),
    )
    result = await runtime.step("hey can you help")
    assert result.drift is not None
    assert result.drift.has_violations()
    assert result.repair is not None
    assert result.repair.advisory


async def test_async_runtime_regenerate_repair(support_persona):
    adapter = MockAdapter(
        responses=["that's not my problem", "I'm sorry, let me help you with that."]
    )
    runtime = AsyncRuntime(
        support_persona,
        adapter,
        RuntimeConfig(repair=RepairPolicy.REGENERATE),
    )
    result = await runtime.step("hi I need help")
    assert result.repair is not None
    assert result.repair.replaced_text is not None
    assert "sorry" in result.text.lower()


async def test_async_runtime_streams_deltas(support_persona):
    adapter = MockAdapter(default="one two three four five")
    runtime = AsyncRuntime(support_persona, adapter)
    chunks: list[StreamChunk] = []
    async for chunk in runtime.stream("hello"):
        chunks.append(chunk)
    # At least one delta chunk before the terminal
    non_terminal = [c for c in chunks if not c.done]
    assert non_terminal, "expected progressive deltas"
    assert chunks[-1].done
    # Reconstructed text should match what the runtime committed.
    # (runtime.history last assistant message should equal the reconstructed)
    text = "".join(c.delta for c in chunks)
    assert text == "one two three four five"
    assert runtime.history[-1].content == text


async def test_async_runtime_stream_updates_state_and_history(support_persona):
    adapter = MockAdapter(default="done")
    runtime = AsyncRuntime(support_persona, adapter)
    async for _ in runtime.stream("hi"):
        pass
    assert len(runtime.history) == 2
    assert runtime.history[-1].role.value == "assistant"


def test_sync_runtime_still_works(support_persona):
    # Smoke: the sync Runtime should be unaffected by AsyncRuntime's
    # existence — this is our backward-compatibility guard.
    from persona_os.runtime.engine import Runtime

    adapter = MockAdapter(default="ok")
    runtime = Runtime(support_persona, adapter)
    result = runtime.step("hi")
    assert result.text == "ok"
