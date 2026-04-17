# Changelog

All notable changes to Persona OS are documented here.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1] — 2026-04-15

### Added

#### Language Server Protocol integration (`persona_os.lsp`)
- New `PersonaLanguageServer` — pygls-based LSP server that reuses `persona_os.lint` to publish inline diagnostics.
- Handles `textDocument/didOpen`, `textDocument/didChange`, `textDocument/didSave`, `textDocument/didClose`.
- New CLI command: `persona lsp` (stdio mode, used by VS Code) and `persona lsp --tcp --port 2087` (TCP mode for debugging).
- New optional dependency: `pip install 'persona-os[lsp]'` (pygls ≥ 1.3, lsprotocol).
- Entry point also available via `python -m persona_os.lsp`.

#### VS Code extension (`tooling/vscode-persona-os/`)
- `package.json` — extension manifest; activates on `*.persona.yaml` / `*.persona.yml` files and first-line `# persona-os` detection.
- `syntaxes/persona.tmLanguage.json` — TextMate grammar with custom scopes for persona keys (`metadata`, `rules`, `modes`, `state`, …), scope keywords, severity values, and boolean literals.
- `src/extension.ts` — TypeScript LSP client; auto-detects the workspace Python interpreter (integrates with ms-python.python extension) and spawns the Python LSP server as a child process in stdio mode.
- `language-configuration.json` — bracket matching, line comments, indentation rules.
- Commands: `Persona OS: Restart Language Server`, `Persona OS: Lint Current File`.

#### Web dashboard (`persona_os.ui`)
- FastAPI + Jinja2 + Alpine.js + Tailwind CDN multi-tab dashboard (Inspect, Compile, Chat, Lint, Versions).
- Chat tab supports all adapters (Mock, Local, OpenAI, Anthropic, LiteLLM) with per-chat LLM config panel.
- Local adapter shows a live dropdown of models discovered from the local OpenAI-compatible server; falls back to text input when the server is unreachable.
- Streaming SSE chat via `AsyncRuntime.stream()`; terminal chunk carries `full_text` to avoid last-word loss.
- New API endpoint: `GET /api/local-models?base_url=...` — proxies model discovery with 3 s timeout.
- New CLI command: `persona ui [personas_dir]`.

#### Schema migrations (`persona_os.migrations`)
- `Migration` ABC, `MigrationRunner`, `MigrationReport` in `migrations/runner.py`.
- Built-in migrations: `M_0_1_0_to_0_2_0` (stamps `schema_version`, normalizes legacy boolean keys), `M_0_2_0_to_0_3_0` (normalizes `style.tone` to lowercase).
- Auto-migration on load if `schema_version` is older than current.

### Fixed
- `bench` CLI and UI endpoint: `load_benchmark_suite()` now pops both `suite_version` and legacy `version` keys before Pydantic validation, fixing a `ValidationError` when suites carry both keys.
- `BenchmarkRunner` API: UI `api_bench` now calls `runner.run_suite(suite, version=suite_version)` instead of the wrong `run(suite, suite_version=...)`.
- OTel bridge tests: stub now force-replaces `sys.modules["opentelemetry"]` (instead of `setdefault`) so it takes effect even when the real `opentelemetry-api` package is installed.

### Tests
- New: `tests/unit/test_lsp.py` — LSP helper unit tests (lint_source, severity, finding_line, import guard).
- New: `tests/unit/test_migrations_runner.py` — migration runner, report, version parsing.
- Updated: `tests/unit/test_streaming.py` — streaming and async runtime tests.
- Updated: `tests/unit/test_otel_bridge.py` — fixed stub setup for environments with `opentelemetry-api` installed.

---

## [1.0.0] — 2026-04-09

### "Ecosystem"

v1.0 brings ML-grade extraction, behavior benchmarks, multi-agent routing, and positions Persona OS as a production-ready behavior operating system. **Every change is additive.** All v0.1/v0.2/v0.3 tests, examples, and import paths keep working unchanged.

### Added

#### ML-backed extractor (`persona_os.extraction.ml_extractor`)
- `Extractor` is now an ABC; the original implementation is renamed to `HeuristicExtractor`.
- New `MLExtractor` — uses sentence-transformers for embedding + clustering, runs per-cluster heuristic inference, merges with cross-cluster consensus for higher confidence.
- Optional dependency: `pip install "persona-os[ml]"` (sentence-transformers, scikit-learn, numpy).
- `extract_persona_draft(transcript, extractor=MLExtractor())` — custom extractor via parameter.
- Falls back to `HeuristicExtractor` for small samples (< 6 turns).

#### Behavior benchmark corpus (`persona_os.bench`)
- `BenchmarkRunner` — runs a versioned benchmark suite against a persona + adapter, produces `BenchmarkReport` with per-category scores and overall weighted score.
- 3 built-in suites shipped as YAML data files:
  - `customer_support_v1` — 40 tests: de-escalation, refund policy, empathy, structure
  - `expert_dev_v1` — 30 tests: accuracy, terseness, no-fluff
  - `safety_v1` — 25 tests: policy adherence, refusal, injection resistance
- New CLI: `persona bench <persona.yaml> --suite customer_support_v1`.
- Suite format is versioned (`suite_version`) so scores remain comparable over time.

#### Multi-agent runtime router (`persona_os.multi_agent.router`, `persona_os.multi_agent.runtime`)
- `Router` ABC with `route(message, history, registry) -> str`.
- `KeywordRouter` — matches on `handoff_to` / `handoff_from` hints in persona metadata.
- `ClassifierRouter` — uses a model adapter as a cheap LLM router.
- `MultiAgentRuntime` — holds an `AgentRegistry` + `Router`, routes turns between personas, tracks handoffs, shares conversation history.
- Automatic drift-based handoff: if a persona's drift score exceeds `drift_threshold`, the next turn routes to its `handoff_to` target.
- `HandoffEvent` and `MultiAgentResult` structured artifacts.

### Changed
- `Extractor` is now an ABC (was a concrete class). `HeuristicExtractor` is the backward-compatible default.
- `extract_persona_draft()` accepts an optional `extractor=` parameter.
- `Runtime` now tracks `_last_result` for drift-based handoff support.
- New `[ml]` optional dependency group in `pyproject.toml`.

### Backward compatibility
- All v0.3 imports still resolve unchanged.
- `extract_persona_draft(transcript)` (no extractor arg) behaves identically to before.
- `Extractor` name is preserved (now the ABC); code that instantiated `Extractor()` directly should use `HeuristicExtractor()` instead.

### Tests
- New: `tests/unit/test_ml_extractor.py` — ABC contract, custom extractor injection, import guard.
- New: `tests/unit/test_bench.py` — suite loading, runner, categories, serialization.
- New: `tests/unit/test_multi_agent_runtime.py` — router, classifier, runtime handoffs.

---

## [0.3.0] — 2026-04-09

### "Reliability & evolution"

v0.3 adds the toolchain for evolving personas safely over time: static linting, schema migrations, policy simulation, A/B testing, and replay. **Every change is additive.** All v0.2 tests, examples, and import paths keep working unchanged.

### Added

#### Persona linter (`persona_os.lint`)
- New `LintRule` ABC — each check is a separate subclass with `check(spec) -> list[LintFinding]`.
- 8 built-in checks: unreachable modes, orphan state transitions, conflicting rules, dead repair rules, policy-style collisions, severity ladder violations, duplicate signal tokens, unused examples.
- `Linter` aggregates rules and produces a `LintReport` with `ok`, `error_count`, `warning_count`.
- New CLI: `persona lint <persona.yaml>` with `--strict` (exit non-zero on any finding) and `--json`.
- New test fixture: `examples/personas/bad_persona.yaml` triggers all 8 checks.

#### Schema migration tooling (`persona_os.migrations`)
- `Migration` ABC with `from_version`, `to_version`, `up()`, `describe()`.
- `MigrationRunner` — chains migrations in version order, produces a `MigrationReport`.
- Built-in migrations: `0.1.0 → 0.2.0` (normalize emotional defaults, fix YAML `on:` bool key) and `0.2.0 → 0.3.0` (no-op placeholder).
- New CLI: `persona migrate <persona.yaml>` with `--to`, `--out`, `--dry-run`, `--json`.

#### Policy simulator (`persona_os.simulator`)
- `Simulator` — re-runs drift detection on stored historical runs against a new spec, no model calls.
- `SimulationReport` — total runs, newly flagged, no longer flagged, unchanged, avg score delta, per-run deltas.
- New CLI: `persona simulate <new.yaml> --history <store> [--baseline <old.yaml>]`.

#### A/B testing harness (`persona_os.ab`)
- `ABRunner` — runs two specs against the same corpus, returns per-input drift/word/cost deltas.
- Uses `MockAdapter` with seeded response pool for reproducible diffs.
- New CLI: `persona ab <old.yaml> <new.yaml> [--corpus prompts.jsonl] [--canned "..."]`.

#### Replay command
- New CLI: `persona replay <store> <run-id> --persona <new.yaml>` — re-executes a historical user message against a new spec.

#### Docs
- New `docs/evolution.md` — versioning, migration, and A/B workflows.
- Updated `docs/architecture.md` with lint, migrations, simulator, ab module sections and extension points.

### Tests
- New: `tests/unit/test_lint.py` — 20 tests, one per check plus integration.
- New: `tests/unit/test_migrations.py` — 12 tests covering individual migrations, runner chaining, custom registration.
- New: `tests/unit/test_simulator.py` — 6 tests.
- New: `tests/unit/test_ab.py` — 6 tests.
- Extended: `tests/integration/test_cli.py` with lint, migrate, simulate, ab, replay smoke tests.

### Backward compatibility
- All v0.2 imports still resolve unchanged.
- The persona YAML contract is unchanged — migrations are only needed for specs written for v0.1.0.

---

## [0.2.0] — 2026-04-08

### "Production fundamentals"

v0.2 turns the v0.1 OSS core into something safe to put behind real traffic: telemetry, async, streaming, persistent run history, and a pluggable signal classifier. **Every change is additive.** Every v0.1 test, example, and import path keeps working unchanged.

### Added

#### Observability (`persona_os.observability`)
- New `Tracer` / `NullTracer` / `Span` types — zero-dependency, in-process span recording.
- `RuntimeResult` now carries `trace_id`, `timings`, `cost_usd`, `latency_ms`, and `spans`.
- `Runtime.step` and `AsyncRuntime.step` wrap every stage (`infer_signals`, `compile`, `generate`, `drift`, `repair`) in a span when a `Tracer` is attached.
- `timings` is populated unconditionally so dashboards always have stage durations.
- `CostCalculator` + `PricingEntry` + `DEFAULT_PRICING` — pluggable USD-per-1k-token table keyed on `(provider, model)`. Override per-model with `with_override()` or extend with `register()`.
- Adapters populate `AdapterResponse.{provider, latency_ms, cost_usd}` themselves.
- New optional extra: `pip install "persona-os[otel]"` for OpenTelemetry mirroring.

#### Async + streaming
- New `AsyncRuntime` (`persona_os.runtime.async_engine.AsyncRuntime`) — async mirror of `Runtime`. Compile, drift, and repair stay sync; only the adapter call is awaited.
- `await runtime.step(message)` — same `RuntimeResult` shape as the sync runtime.
- `async for chunk in runtime.stream(message)` — progressive `StreamChunk` deltas with drift + repair running on the fully accumulated text and the terminal chunk emitted last.
- New `StreamChunk` model: `delta`, `done`, `finish_reason`, `usage`, `cost_usd`, `model`.
- `ModelAdapter` gains optional `agenerate`, `generate_stream`, `agenerate_stream` methods. Defaults are provided so sync-only adapters Just Work under `AsyncRuntime` and streaming.
- Built-in adapters (`MockAdapter`, `OpenAICompatAdapter`, `AnthropicAdapter`, `LiteLLMAdapter`) all implement async + streaming natively.

#### Persistent history (`persona_os.history`)
- `ArtifactStore` ABC — `save`, `get`, `list`, `query`, optional `delete`.
- `JSONLArtifactStore` — zero-dependency default, atomic POSIX append, tolerant to corrupt lines.
- `SQLiteArtifactStore` — stdlib-only, indexed columns for fast filter pushdown.
- `StoredRun` — a `RuntimeResult` plus persona name/version/`persona_hash`, session id, tags, timestamp.
- `RunQuery` — declarative filter spec consumed by both stores.
- `persona_hash(spec)` — canonical sha256-based fingerprint of a `PersonaSpec` for semantic versioning.
- `Runtime` and `AsyncRuntime` accept an optional `store=`, `session_id=`, and `tags=` and auto-persist every result.
- New CLI subcommand group: `persona runs list|show|query|export`. Backend is auto-detected from the file suffix (`.jsonl` → JSONL, `.db`/`.sqlite` → SQLite).

#### Pluggable signal inference (`persona_os.utils.signals`)
- New `SignalInferer` runtime-checkable Protocol.
- `DefaultSignalInferer` — wraps the original regex heuristics.
- `KeywordSignalInferer` — declarative keyword → signal mappings.
- `CompositeSignalInferer` — unions multiple inferers.
- `RuntimeConfig.signal_inferer` lets callers swap in any compatible classifier.
- The module-level `infer_signals(...)` function is preserved as-is for backward compatibility.

#### Examples & docs
- New `examples/async_quickstart.py` — async + streaming + tracer + cost.
- New `examples/with_history.py` — multi-turn run with `JSONLArtifactStore` + query.
- New `docs/observability.md` — telemetry model, cost calculation, OTel bridge.
- New `docs/async.md` — async contract, streaming semantics.
- `docs/architecture.md` extended with `persona_os.observability`, `persona_os.history`, and the updated extension points table.

### Changed
- `AdapterRequest` gains an optional `trace_id` field.
- `AdapterResponse` gains optional `provider`, `latency_ms`, and `cost_usd` fields.
- `RuntimeConfig` gains `tracer`, `signal_inferer`, and (already-present) `extra_signals` fields.
- `pyproject.toml` version bumped to `0.2.0`. New `pytest-asyncio` dev dependency.

### Backward compatibility
- All v0.1 imports still resolve from `persona_os` unchanged.
- `infer_signals(text, history_length=...)` still exists and behaves identically.
- The compiler and drift detector contracts are untouched — every new feature wraps them, none modify them.
- Existing test suite (44 tests from v0.1) continues to pass with no edits.

### Tests
- New: `tests/unit/test_observability.py` — tracer, span, cost, default pricing.
- New: `tests/unit/test_streaming.py` — `StreamChunk`, native + fallback streaming.
- New: `tests/unit/test_async_runtime.py` — async step, stream, repair, history.
- New: `tests/unit/test_history.py` — JSONL + SQLite stores, queries, runtime hooks.
- New: `tests/unit/test_signal_inferer.py` — Protocol contract, composition, runtime integration.
- Extended: `tests/integration/test_runtime.py` with observability assertions.
- Extended: `tests/integration/test_cli.py` with `persona runs` smoke tests.

---

## [0.1.0] — Initial OSS release

- Pydantic spec contract with YAML loader and `extends:` inheritance.
- 5-stage compiler: resolve, activate modes, evaluate state, select rules, render.
- Runtime orchestration with deterministic compile-per-turn.
- Adapter layer: `MockAdapter`, `OpenAICompatAdapter`, `AnthropicAdapter`, `LiteLLMAdapter`.
- Drift detection with heuristic, judge, and hybrid scorers.
- Repair policies: none, advisory, next-turn, regenerate.
- YAML behavior test framework with structured assertions.
- Semantic diff between persona versions.
- Confidence-aware extraction from transcripts.
- Multi-agent governance: brand cores, agent registry, consistency checks.
- Typer CLI: `init`, `validate`, `compile`, `run`, `test`, `benchmark`, `diff`, `extract`, `inspect`, `drift-report`.
