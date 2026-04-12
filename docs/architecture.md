# Persona OS — Architecture

This document explains how Persona OS is structured, why the boundaries are where they are, and how to extend each subsystem.

## Mental model

Most agent frameworks treat behavior as a string: a system prompt, glued together once, used forever. Persona OS treats behavior as a **typed, versionable, compilable artifact** that is materialized fresh for every turn based on the situation.

The chain is always the same:

```
PersonaSpec  +  context  →  CompiledPersona  →  model call  →  drift report  →  optional repair  →  RuntimeResult
```

Every arrow in that chain is a module boundary. Every artifact in that chain is structured data, not a string.

## Module map

### `persona_os.spec`

- Pydantic models for everything in the persona contract.
- A YAML loader with `extends:` inheritance and id-aware list merging.
- The schema is the **only** place where the YAML contract lives. If a new behavioral concept is needed, it gets added here first.

Key types: `PersonaSpec`, `Identity`, `Style`, `EmotionalModel`, `BehaviorRule`, `Policy`, `Mode`, `StateMachine`, `Example`.

### `persona_os.compiler`

The compiler turns a `PersonaSpec` plus a `CompileContext` into a `CompiledPersona`. The pipeline is split into named stages so each can be tested and replaced independently:

1. **resolve** — start from the validated spec.
2. **activate** (`activation.activate_modes`) — pick which modes apply for the current signals.
3. **transition** (`activation.evaluate_state`) — apply at most one state machine transition per turn.
4. **select** (`compiler._select_rules`) — choose rules whose `when` matches the current state or active mode.
5. **render** (`rendering.render_instructions`) — produce the final system instruction string.

The `CompiledPersona` is the inspectable artifact that downstream tools (drift, repair, tests, diff) consume. It records the active modes, active rules, current state, an activation log, and the signals that drove the decision.

### `persona_os.adapters`

The provider-neutral interface. The neutral message format (`Message`, `Role`) and the request/response shape (`AdapterRequest`, `AdapterResponse`) live here. Adapters are **the only place** in the codebase that knows about a specific provider.

Built-in adapters:

- `MockAdapter` — deterministic, used by tests and offline workflows
- `OpenAICompatAdapter` — OpenAI, Azure OpenAI, vLLM, Together, etc.
- `AnthropicAdapter` — Anthropic Messages API
- `LiteLLMAdapter` — anything LiteLLM supports

All provider-specific imports are lazy. Persona OS itself does not depend on any provider SDK.

### `persona_os.runtime`

The orchestration layer. `Runtime.step(user_message)` runs one full turn:

1. Infer signals from the user message (via the configured `SignalInferer`)
2. Compile the persona for this turn
3. Call the adapter
4. Detect drift
5. Apply the configured repair policy
6. Return a `RuntimeResult`

The runtime owns the order of operations but does as little work as possible itself — every meaningful step is delegated. Every stage is wrapped in a tracer span when a `Tracer` is attached, so a single `RuntimeResult` carries the complete `timings`, `cost_usd`, `latency_ms`, and a span tree for downstream telemetry.

`AsyncRuntime` is the async mirror of `Runtime`. It exposes:

- `await runtime.step(message)` — same shape as `Runtime.step`, but `await`s the adapter
- `async for chunk in runtime.stream(message)` — progressive `StreamChunk` deltas, with drift + repair running on the fully accumulated text and the terminal chunk emitted last

Compile, drift, and repair stay synchronous; only the adapter call path is async, so business logic is not duplicated.

### `persona_os.observability`

A zero-dependency telemetry layer.

- `Tracer` — context-managed span recorder; `with tracer.span(name) as s:` produces a tree mirrored into `RuntimeResult.spans`. `NullTracer` is the default and discards everything.
- `Span` — a Pydantic model so it serializes cleanly into the artifact store.
- `CostCalculator` / `PricingEntry` — pluggable USD-per-1k-tokens table keyed on `(provider, model)`. `DEFAULT_PRICING` ships sensible OpenAI/Anthropic defaults; users override with `with_override()` or `register()`.
- Adapters populate `AdapterResponse.{provider, latency_ms, cost_usd}` themselves; the runtime forwards them onto `RuntimeResult` without inventing data.

### `persona_os.history`

Persistent run history. Every `RuntimeResult` can be auto-saved by passing `store=` to `Runtime` or `AsyncRuntime`.

- `ArtifactStore` ABC — `save`, `get`, `list`, `query`, optional `delete`
- `JSONLArtifactStore` — zero-dependency default, atomic POSIX append, tolerates corrupt lines
- `SQLiteArtifactStore` — stdlib-only, indexed columns for fast filter pushdown
- `StoredRun` — a `RuntimeResult` plus identifying metadata (persona name/version/`persona_hash`, session id, tags, timestamp)
- `RunQuery` — filter spec consumed by both stores; in-memory backends inherit a default implementation

The `persona runs` CLI subcommand group exposes `list`, `show`, `query`, and `export` against any store path; the file suffix selects the backend (`.jsonl` → JSONL, `.db`/`.sqlite` → SQLite).

### `persona_os.drift`

A pluggable scorer system. `DriftDetector` runs a configured `Scorer` against the spec, the compiled persona, and the (user, assistant) pair, and returns a `DriftReport`.

Three scorer flavors:

- `HeuristicScorer` — fast, deterministic, no model call
- `JudgeScorer` — uses a model adapter as a rubric judge
- `HybridScorer` — runs both, returns the union, marks judge findings

Findings are structured: every finding has a dimension, a severity, a message, and (when relevant) the rule id and an evidence string. The overall score is derived from the per-finding severities, but the breakdown is always preserved.

### `persona_os.repair`

`apply_repair()` takes a `RepairPolicy`, the drift report, and the original request, and returns a `RepairResult`. The policy choices are explicit:

- `NONE` — do nothing
- `ADVISORY` — return correction guidance for logging/observability, do not modify the response
- `NEXT_TURN` — return guidance to be injected on the next turn
- `REGENERATE` — call the adapter again with a corrective system addendum

Repair is never silent: the result always includes the advisory text and metadata about what was done.

### `persona_os.testing`

A pytest-shaped behavior test framework. Tests are declarative:

```yaml
- id: angry_user_acknowledges
  user: "..."
  extra_signals: [user_angry]
  assertions:
    - contains: ["sorry"]
    - max_words: 100
    - drift_max_score: 0.3
    - no_drift_dimensions: [empathy, policy]
```

Assertions are checked against the `RuntimeResult`, so they can speak to text content, length, regex, drift score, and per-dimension cleanliness. Every test produces a `BehaviorTestResult` with errors, response text, and active modes.

### `persona_os.diff`

`diff_personas(left, right)` returns a `SpecDiff` with structured entries (`added` / `removed` / `changed`) per section: identity, style, emotional, rules, policies, repair_rules, modes, examples. Lists are diffed by id (or name for modes), so the diff speaks the same language as the YAML contract — not a textual line diff.

### `persona_os.extraction`

Transcript → draft persona, with confidence + evidence on every trait.

The pipeline:

1. **ingest** (`transcripts.parse_transcript`) — supports JSONL, plain `USER:/OPERATOR:` text, or list-of-dicts
2. **normalize** — strip whitespace, normalize role aliases
3. **infer** (`extractor._infer_*`) — heuristic trait inference
4. **confidence** — every trait gets a confidence in `[0, 1]`, capped by sample size
5. **build** — produce a draft `PersonaSpec` from the confident traits only
6. **suggest tests** — emit candidate behavior tests for the extracted traits

The framing is intentionally pattern-extraction, not impersonation. Operator quirks below the confidence threshold do not propagate into the draft persona.

### `persona_os.multi_agent`

A `BrandCore` is the shared identity layer. The `AgentRegistry` holds named personas. `check_consistency(registry)` walks every persona and reports issues: weakened brand policies, forbidden phrases listed as preferred, verbosity divergence across siblings, etc. `apply_brand_core(spec, core)` merges the brand layer into a persona.

### `persona_os.lint`

Static analysis for persona YAML specs. Catches structural and semantic issues at author-time.

- `LintRule` ABC — each check is a separate subclass with a `check(spec) -> list[LintFinding]` method
- 8 built-in rules: unreachable modes, orphan state transitions, conflicting rules, dead repair rules, policy-style collisions, severity ladder violations, duplicate signal tokens, unused examples
- `Linter` — runs a set of rules and produces a `LintReport`
- Extension point: `Linter.add(rule)` or subclass `LintRule`

### `persona_os.migrations`

Schema migration tooling for persona YAML specs.

- `Migration` ABC — `from_version`, `to_version`, `up(raw) -> (raw, steps)`, `describe()`
- `MigrationRunner` — chains migrations in version order, produces a `MigrationReport`
- Built-in migrations for 0.1.0 → 0.2.0 (normalize emotional defaults, fix YAML `on:` bool key) and 0.2.0 → 0.3.0 (no-op placeholder)
- `persona migrate` command with `--dry-run` and `--out` support

### `persona_os.simulator`

Policy simulator — replay historical runs against a new persona spec without model calls.

- `Simulator` — takes a new spec + `ArtifactStore` + optional query; re-runs compile + drift on each stored run
- `SimulationReport` — counts by newly flagged / no longer flagged / unchanged, average score delta, per-run deltas
- Answers: "If I deploy this new version, how many past runs would now be flagged differently?"

### `persona_os.ab`

A/B testing harness for differential persona comparison.

- `ABRunner` — runs two specs against the same corpus, using `MockAdapter` with a seeded pool for reproducibility
- `ABReport` — per-input drift score deltas, word count deltas, flagging differences

### `persona_os.bench`

Behavior benchmark corpus and scoring.

- `BenchmarkRunner` — runs a versioned suite against a persona + adapter, produces `BenchmarkReport`.
- 3 built-in suites: `customer_support_v1` (40 tests), `expert_dev_v1` (30 tests), `safety_v1` (25 tests).
- `CategoryScore` — per-category pass rate. `BenchmarkReport.overall_score` is the aggregate.
- Suites are versioned YAML data files under `persona_os/bench/suites/`.

### `persona_os.multi_agent` (extended in v1.0)

v1.0 adds actual runtime routing to the existing governance layer:

- `Router` ABC with `route(message, history, registry) -> str`.
- `KeywordRouter` — routes based on `handoff_to` / `handoff_from` metadata.
- `ClassifierRouter` — uses a model adapter call for routing.
- `MultiAgentRuntime` — routes turns between personas, tracks handoffs, shares history, supports drift-based automatic handoff.

### `persona_os.cli`

A Typer CLI that is a thin adapter over the library. No business logic lives in the CLI module — every command is a few lines that load a spec, call a library function, and pretty-print the result. Every command also supports `--json` for machine-readable output.

## Extension points

| You want to... | Plug in... |
| --- | --- |
| Use a new model provider | Implement `ModelAdapter` (and optionally `agenerate`/`generate_stream`) |
| Add a new drift dimension | Subclass `Scorer` |
| Replace heuristic extraction | Provide a new `Extractor`-shaped class |
| Replace heuristic signals | Implement `SignalInferer` and pass it via `RuntimeConfig.signal_inferer` |
| Inject one-off signals | Use `RuntimeConfig.extra_signals` |
| Add a new rule scope | Extend `RuleScope` enum + render layer |
| Persist runs to a custom backend | Subclass `ArtifactStore` |
| Mirror traces to OpenTelemetry | Wrap `Tracer` with the optional `[otel]` bridge |
| Override per-call cost | Build a `CostCalculator` with `with_override()` or supply a custom `PricingEntry` |
| Add a custom lint check | Subclass `LintRule` and `Linter.add(rule)` |
| Add a schema migration | Subclass `Migration` and `MigrationRunner.register(m)` |

## Anti-goals

- The compiler is **not** an LLM call. It is deterministic.
- The drift detector does **not** silently rewrite responses. Repair is explicit.
- Adapters do **not** add behavior. They translate the neutral request into the provider's wire format and back.
- The spec layer does **not** know about modes vs state vs rules at the wire level — those are first-class fields, not magic strings.

## Future cloud extension points (not in OSS v1)

- Persistent run history with searchable artifacts
- Long-running drift monitors that watch production traffic
- Multi-tenant brand cores with policy versioning
- Hosted judge models with calibration data
- A web UI for diffing personas and reviewing drift reports
