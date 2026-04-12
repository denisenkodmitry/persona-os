# Async & Streaming

Persona OS exposes a sync-first public API and an async mirror that adds awaiting and streaming. Both produce the **same** `RuntimeResult` shape — async is not a parallel universe with different semantics; it is the sync runtime with the adapter call awaited.

> Compile, drift detection, and repair are CPU-bound and stay synchronous. Only the adapter call path is async. This keeps business logic in one place and avoids duplicated drift/repair code.

---

## Sync vs async at a glance

| Feature | `Runtime` | `AsyncRuntime` |
| --- | --- | --- |
| One-shot turn | `runtime.step(msg)` | `await runtime.step(msg)` |
| Streaming | — | `async for chunk in runtime.stream(msg)` |
| Drift + repair | runs inline, sync | runs after generation, sync |
| Persistence | optional `store=` | optional `store=` |
| Result type | `RuntimeResult` | `RuntimeResult` |

---

## `AsyncRuntime.step` — non-streaming

```python
import asyncio
from persona_os import AsyncRuntime, MockAdapter, load_persona

async def main() -> None:
    spec = load_persona("support_agent.yaml")
    runtime = AsyncRuntime(spec, MockAdapter(default="ok"))
    result = await runtime.step("hello")
    print(result.text)
    print(result.compiled.active_mode_names)

asyncio.run(main())
```

`AsyncRuntime.step` is byte-for-byte equivalent to `Runtime.step` aside from awaiting the adapter. The same `RuntimeConfig`, the same compiler, the same drift detector, the same store hook.

---

## `AsyncRuntime.stream` — progressive deltas

```python
async def main() -> None:
    runtime = AsyncRuntime(spec, MockAdapter(default="Hello there friend"))
    async for chunk in runtime.stream("hi"):
        if chunk.delta:
            print(chunk.delta, end="", flush=True)
        if chunk.done:
            print()  # newline after stream ends
```

Each chunk is a `StreamChunk`:

| Field | Meaning |
| --- | --- |
| `delta` | the new text piece |
| `done` | `True` only on the terminal chunk |
| `finish_reason` | `"stop"`, `"length"`, etc. |
| `usage` | populated on the terminal chunk |
| `cost_usd` | populated on the terminal chunk |
| `model` | populated on the terminal chunk |

### Drift + repair semantics under streaming

Drift detection and repair are **deferred until the stream is exhausted**, then run on the fully accumulated assistant text. The terminal chunk is emitted *after* drift + repair complete.

This guarantees:

1. Streaming consumers see live deltas with no waiting.
2. The behavioral guarantees you get from `Runtime.step` (drift evaluation, optional repair) still apply to a streamed turn.
3. If repair replaced the response, the terminal chunk's `delta` carries the replacement text so consumers can correct what they showed the user.

If your front-end can't tolerate replacement, set `RuntimeConfig.repair = RepairPolicy.NONE` for streaming and let drift findings be advisory only.

---

## Adapter contract

`ModelAdapter` declares four optional methods:

```python
class ModelAdapter:
    supports_async: bool = False
    supports_streaming: bool = False

    def generate(self, request) -> AdapterResponse: ...
    async def agenerate(self, request) -> AdapterResponse: ...
    def generate_stream(self, request) -> Iterator[StreamChunk]: ...
    async def agenerate_stream(self, request) -> AsyncIterator[StreamChunk]: ...
```

Defaults are wired so any sync-only adapter works under `AsyncRuntime` without modification:

- `agenerate` falls back to `asyncio.to_thread(self.generate, request)`
- `generate_stream` falls back to a single-chunk generator wrapping `generate`
- `agenerate_stream` falls back via a queue + executor

Built-in adapters (`MockAdapter`, `OpenAICompatAdapter`, `AnthropicAdapter`, `LiteLLMAdapter`) implement all four natively and set `supports_async = supports_streaming = True`.

---

## Persistence under streaming

`AsyncRuntime.stream` still respects `store=`. After the stream is exhausted, it synthesizes a `RuntimeResult` from the accumulated text + the terminal chunk's usage/cost and persists it to the store. So a streamed turn ends up in the same artifact store as a non-streamed one — `persona runs list` won't show a gap.

---

## When to use which

- **`Runtime`** — scripts, tests, anything that's not behind an event loop. Simplest path.
- **`AsyncRuntime.step`** — async webservers, batch pipelines, anywhere `await` is natural.
- **`AsyncRuntime.stream`** — chat UIs, anything that needs progressive output.

Don't mix them per spec — instantiate the runtime that matches your call site.
