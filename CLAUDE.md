# Persona OS — Project Instructions

## Project Overview

Persona OS is an open-source, model-agnostic behavior operating system for AI agents.

It is not a prompt toy, not a roleplay framework, and not a thin YAML-to-prompt wrapper.

Persona OS should help developers and teams:
- define agent behavior as code
- compile behavior dynamically at runtime
- test behavior like software
- detect behavioral drift
- repair or constrain behavior when it deviates
- extract reusable behavior profiles from real professional conversations
- manage consistency across multiple agents

Core positioning:
- "Behavior OS for AI Agents"
- "Git + CI/CD + observability for agent behavior"

## Mandatory Principles

### 1. Model-agnostic by default
The core must not be tied to any specific provider. All provider-specific integrations must go through adapters. Never hardcode OpenAI-specific assumptions into the core architecture.

### 2. Python-first and OSS-core-first
Optimize for: readability, maintainability, type safety, modularity, testability, contributor friendliness.

### 3. Clean architecture
Preserve clear module boundaries. Avoid circular dependencies. Prefer small, composable modules over giant files.

Top-level modules:
- `persona_os/spec` — Pydantic domain models for personas
- `persona_os/compiler` — resolve, activate, render
- `persona_os/runtime` — orchestration engine
- `persona_os/adapters` — model provider adapters
- `persona_os/drift` — drift detection
- `persona_os/repair` — behavior repair
- `persona_os/testing` — behavior test framework
- `persona_os/diff` — semantic diff
- `persona_os/extraction` — transcript-to-persona
- `persona_os/multi_agent` — governance
- `persona_os/cli` — Typer CLI
- `persona_os/utils` — small shared helpers

### 4. Explainability over magic
If a system makes a decision, it should explain: what happened, why, which rules were activated, which evidence supported it. Especially for: drift detection, extraction, repair suggestions, semantic diffing.

### 5. Production-minded defaults
Favor practical implementations. Prioritize: structured outputs, inspectable artifacts, stable APIs, sensible defaults, extensibility.

### 6. Safe framing for human-derived behavior
Never frame extraction as impersonating or cloning real people. Always frame as: extracting reusable communication patterns, identifying professional behavior traits, building behavior profiles from conversation traces. Never optimize for imitation of a real identifiable person.

## Implementation Priorities

1. Schema and validation
2. Compiler and runtime
3. Model adapter abstraction
4. Drift detection
5. Behavior tests / regression framework
6. Semantic diff
7. Extraction from transcripts
8. Multi-agent governance
9. CLI polish
10. Future cloud extension points

## Architectural Rules

- Public APIs: typed, minimal, readable, consistent
- Use Pydantic for schemas, configs, structured results, API-facing models
- YAML contract: human-readable, supports inheritance, overlays, modes, state, examples, policies, repair rules
- Compiler: modular — separate spec resolution, mode activation, state transitions, rule selection, instruction rendering
- Drift detection: pluggable (heuristic, judge, hybrid); structured + explainable results
- Extraction: ingest → normalize → infer → confidence-aware output; never claim certainty
- Diff: aim for semantic change summaries, not just textual
- Repair: explicit, configurable (none, advisory, next-turn, regenerate)

## Code Style

- Python 3.11+
- Type hints everywhere practical
- Explicit names, focused functions
- Composition over inheritance
- Small modules; split early
- Domain-specific code lives in domain module
- Public classes/functions have concise docstrings
- Comments only when they add value

Good names: `BehaviorState`, `CompiledPersona`, `DriftReport`, `ExtractionEvidence`
Bad names: `StuffManager`, `Helper2`, `DataThing`

## Testing Rules

Required:
- unit tests for schema validation, compiler, drift, diff
- extraction pipeline tests with fixtures
- integration tests for end-to-end runtime
- CLI smoke tests

Behavior tests should cover: angry-user de-escalation, policy adherence, concise expert-mode, no false promises, escalation triggers, structure preservation.

## Artifact Rules

Every major workflow should emit structured artifacts: compiled instruction bundle, active rules, active modes, active state, drift reports, repair reports, test result bundles, extraction reports, semantic diff reports.

## CLI Rules

Required commands: `persona init`, `validate`, `compile`, `run`, `test`, `benchmark`, `diff`, `extract`, `inspect`, `drift-report`.

## Docs Rules

Required: strong README, architecture docs, examples, sample persona YAML, transcript extraction examples, testing examples. Documentation should explain both how to use the system and how to think about it.

## Non-goals

Do not become: a roleplay generator, a chatbot personality gimmick, a provider-locked SDK, a thin prompt templating utility, a fake "AI clone" product.

## Preferred Outcome

The final OSS project should feel like:
- Pydantic for agent behavior
- pytest for behavior regression
- Git-style versionability for behavior
- observability for behavioral consistency
