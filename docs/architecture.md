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

1. Infer signals from the user message (`utils.signals`)
2. Compile the persona for this turn
3. Call the adapter
4. Detect drift
5. Apply the configured repair policy
6. Return a `RuntimeResult`

The runtime owns the order of operations but does as little work as possible itself — every meaningful step is delegated.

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

### `persona_os.cli`

A Typer CLI that is a thin adapter over the library. No business logic lives in the CLI module — every command is a few lines that load a spec, call a library function, and pretty-print the result. Every command also supports `--json` for machine-readable output.

## Extension points

| You want to... | Plug in... |
| --- | --- |
| Use a new model provider | Implement `ModelAdapter` |
| Add a new drift dimension | Subclass `Scorer` |
| Replace heuristic extraction | Provide a new `Extractor`-shaped class |
| Inject custom signals | Override `RuntimeConfig.extra_signals` or replace `infer_signals` |
| Add a new rule scope | Extend `RuleScope` enum + render layer |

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
