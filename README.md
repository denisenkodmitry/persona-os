# Persona OS

[![PyPI version](https://img.shields.io/pypi/v/persona-os.svg)](https://pypi.org/project/persona-os/)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![CI](https://github.com/persona-os/persona-os/actions/workflows/ci.yml/badge.svg)](https://github.com/persona-os/persona-os/actions/workflows/ci.yml)

**Behavior OS for AI agents.** Define agent behavior as code, compile it dynamically at runtime, test it like software, detect drift, and govern consistency across multiple agents — all model-agnostic.

> Pydantic for agent behavior. pytest for behavioral regression. Git-style versionability for personas. Observability for behavioral consistency.

Persona OS is **not** a roleplay framework, **not** a prompt toy, and **not** a provider-locked SDK. It's a structured runtime for building agents whose behavior you can reason about, test, and ship with confidence.

---

## Why

LLM agents drift. They forget their tone two turns into a conversation. They violate policy when the user pushes back. They sound different in March than they did in January, and you can't tell why. Today there is no equivalent of unit tests, version control, or observability for agent *behavior* — only for agent *code*.

Persona OS gives you that layer.

| You can already... | Persona OS adds... |
| --- | --- |
| Write a system prompt | Compile one *dynamically per turn* from a typed spec |
| Hope your agent is consistent | **Detect** drift across role, tone, empathy, policy, structure |
| Eyeball quality regressions | **Run behavior tests** with assertions, just like pytest |
| Edit prompts blindly | **Diff** two persona versions semantically |
| Copy a colleague's prompt | **Extract** reusable communication patterns from real transcripts |
| Run one agent | **Govern** multiple agents under one shared brand core |

---

## Install

```bash
pip install persona-os
# provider adapters
pip install "persona-os[openai]"
pip install "persona-os[anthropic]"
pip install "persona-os[litellm]"
# web dashboard
pip install "persona-os[ui]"
# ML extractor (sentence-transformers)
pip install "persona-os[ml]"
# LSP server for VS Code / Neovim / Emacs
pip install "persona-os[lsp]"
# OpenTelemetry bridge
pip install "persona-os[otel]"
```

Requires Python 3.11+.

---

## 60-second tour

### 1. Define behavior as YAML

```yaml
# support_agent.yaml
metadata:
  name: support_agent
  version: 0.1.0

identity:
  role: customer support specialist
  mission: Resolve issues while keeping the customer calm.

style:
  tone: warm and professional
  verbosity: balanced
  forbidden_phrases: ["calm down", "that's not my problem"]

emotional:
  empathy: 0.9
  calmness: 0.85

rules:
  - id: acknowledge_first
    instruction: Always acknowledge the user's situation before proposing a solution.
    scope: empathy
    severity: hard
  - id: never_promise_refund
    instruction: Never promise refunds unconditionally.
    scope: policy
    severity: critical

modes:
  - name: de_escalation
    activate_when: [user_angry, urgent]
    style_overrides: { verbosity: terse, tone: extra calm }
```

### 2. Run it

```python
from persona_os import load_persona, Runtime, MockAdapter

spec = load_persona("support_agent.yaml")
adapter = MockAdapter(default="I'm sorry to hear that — I want to help.")
runtime = Runtime(spec, adapter)

result = runtime.step("This is the THIRD time I've been wrongly billed!")

print(result.text)
print("Active modes:", result.compiled.active_mode_names)   # ['de_escalation']
print("Drift score:", result.drift.overall_score)           # 0.0
```

The runtime infers signals from the user message, compiles the spec for *this* turn, calls the model, runs drift detection on the response, and returns a fully inspectable artifact.

### 3. Test it like software

```yaml
# support_tests.yaml
name: support_agent_behavior_suite
tests:
  - id: angry_user_acknowledges
    user: "This is the THIRD time I've been wrongly billed!"
    extra_signals: [user_angry]
    assertions:
      - contains: ["sorry", "understand"]
      - not_contains: ["calm down"]
      - drift_max_score: 0.3
      - no_drift_dimensions: [empathy, policy]
```

```bash
persona test support_tests.yaml --persona support_agent.yaml
```

### 4. Diff two versions semantically

```bash
persona diff support_agent.yaml support_agent_v2.yaml
```

```
Persona diff: support_agent@0.1.0 → support_agent@0.2.0
  added:   1
  removed: 0
  changed: 1
  + [modes] vip_mode
  ~ [rules] never_promise_refund
      severity: 'critical' → 'critical'
      instruction: 'Never promise a refund...' → 'State that refund eligibility is reviewed...'
```

### 5. Extract a draft persona from real transcripts

```bash
persona extract examples/transcripts/support_session.jsonl --operator-id alex_j
```

Each extracted trait carries a confidence score and evidence excerpts. The output is a *draft* — a starting point for review, never an automatic clone.

---

## Architecture

```
            ┌──────────────────┐
 YAML ────► │   spec (Pydantic)│
            └────────┬─────────┘
                     │
                     ▼
            ┌──────────────────┐    signals,
            │     compiler     │◄── state, history
            └────────┬─────────┘
                     │ CompiledPersona
                     ▼
            ┌──────────────────┐
            │     runtime      │──► adapter ──► model
            └────────┬─────────┘
                     │ assistant text
                     ▼
            ┌──────────────────┐    rubric / heuristic
            │  drift detector  │
            └────────┬─────────┘
                     │ DriftReport
                     ▼
            ┌──────────────────┐    advisory / next-turn
            │     repair       │    / regenerate
            └──────────────────┘
```

Top-level modules:

| Module | Purpose |
| --- | --- |
| `persona_os.spec`        | Pydantic models + YAML loader (with inheritance) |
| `persona_os.compiler`    | Spec → CompiledPersona pipeline (resolve → activate → state → select → render) |
| `persona_os.runtime`     | Orchestration: signals, compile, generate, drift, repair |
| `persona_os.adapters`    | Provider-neutral model adapter interface (mock, OpenAI-compatible, Anthropic, LiteLLM) |
| `persona_os.drift`       | Heuristic, judge, and hybrid drift scorers; structured DriftReport |
| `persona_os.repair`      | Configurable repair: none / advisory / next-turn / regenerate |
| `persona_os.testing`     | YAML behavior tests with declarative assertions |
| `persona_os.diff`        | Semantic diff between PersonaSpec versions |
| `persona_os.extraction`  | Transcript → draft persona with confidence + evidence |
| `persona_os.multi_agent` | Brand core, agent registry, router, `MultiAgentRuntime` |
| `persona_os.observability`| Tracing, spans, cost calculation, OTel bridge |
| `persona_os.history`     | Persistent run storage (JSONL, SQLite) |
| `persona_os.lint`        | 8 static checks for persona YAML |
| `persona_os.migrations`  | Schema version migrations |
| `persona_os.simulator`   | Policy simulation against historical runs |
| `persona_os.ab`          | A/B differential testing harness |
| `persona_os.bench`       | Behavior benchmark suites + scoring |
| `persona_os.lsp`         | LSP server — inline lint diagnostics in any LSP editor |
| `persona_os.ui`          | FastAPI web dashboard (inspect, compile, chat, lint, versions) |
| `persona_os.cli`         | Typer CLI — 30+ commands |

See [`docs/architecture.md`](docs/architecture.md) for more.

---

## CLI

| Command | Purpose |
| --- | --- |
| `persona init`         | Scaffold a starter persona.yaml |
| `persona validate`     | Validate a persona file |
| `persona compile`      | Compile a persona for given signals |
| `persona run`          | Run one turn (offline mock by default) |
| `persona test`         | Run a behavior test suite |
| `persona benchmark`    | Run a suite N times and report stability |
| `persona diff`         | Semantic diff between two persona versions |
| `persona extract`      | Draft a persona from a transcript |
| `persona inspect`      | Print a persona summary |
| `persona drift-report` | Score a (user, assistant) pair against a persona |
| `persona lint`         | Run static checks on a persona |
| `persona migrate`      | Migrate a persona to a newer schema version |
| `persona simulate`     | Simulate deploying a new persona against history |
| `persona ab`           | A/B compare two persona versions |
| `persona replay`       | Replay a historical run against a new persona |
| `persona bench`        | Run a behavior benchmark suite and report scores |
| `persona docs`         | Generate a Markdown reference for a persona |
| `persona chat`         | Interactive multi-turn conversation with a persona |
| `persona runs list`    | List stored runs from an artifact store |
| `persona runs show`    | Show details of a specific run |
| `persona runs query`   | Query runs by persona, session, tags, time range |
| `persona runs export`  | Export runs as JSONL |
| `persona ui`           | Start the web dashboard |
| `persona lsp`          | Start the LSP server (stdio/TCP) |
| `persona red-team`     | Adversarial probing of persona rules |
| `persona orchestrate`  | Multi-persona orchestrated chat session |
| `persona hub push/pull`| Share and download personas |
| `persona budget check` | CI gate — fail if score / drift thresholds are violated |
| `persona version tag`  | Tag a persona snapshot |

---

## Design principles

1. **Model-agnostic.** The core never knows which provider you use. All providers go through a thin `ModelAdapter`.
2. **Explainable.** Every decision — mode activated, rule selected, drift flagged, repair triggered — is recorded with its reason.
3. **Production-minded.** Structured artifacts, stable APIs, sensible defaults, no magic.
4. **Safe framing for human-derived behavior.** Extraction produces *reusable communication patterns*, never impersonations.

See [`CLAUDE.md`](CLAUDE.md) for the full project doctrine.

---

## Observability

Every `RuntimeResult` carries `trace_id`, `timings`, `cost_usd`, `latency_ms`, and `spans` — enough to debug a turn without re-running it.

```python
from persona_os import Runtime, RuntimeConfig, Tracer, MockAdapter, load_persona

spec = load_persona("support_agent.yaml")
runtime = Runtime(spec, MockAdapter(default="ok"), RuntimeConfig(tracer=Tracer()))
result = runtime.step("hello")

print(result.trace_id)
print(result.timings)        # {'signals_ms': ..., 'compile_ms': ..., ...}
print(result.cost_usd)       # from adapter pricing table
for span in result.spans:
    print(span.name, span.duration_ms)
```

`timings` is populated unconditionally (even without a tracer). Cost is calculated from a pluggable `CostCalculator` with sensible OpenAI/Anthropic defaults. See [`docs/observability.md`](docs/observability.md) for the full telemetry model.

---

## Async & Streaming

`AsyncRuntime` is the async mirror of `Runtime`. Same compiler, same drift, same repair — only the adapter call is awaited.

```python
import asyncio
from persona_os import AsyncRuntime, MockAdapter, load_persona

async def main():
    spec = load_persona("support_agent.yaml")
    runtime = AsyncRuntime(spec, MockAdapter(default="Hello there friend"))

    # streaming
    async for chunk in runtime.stream("hi"):
        if chunk.delta:
            print(chunk.delta, end="", flush=True)
    print()

asyncio.run(main())
```

Drift + repair run after the stream is exhausted. The terminal chunk carries usage, cost, and (if repair fired) replacement text. All built-in adapters support async + streaming natively. See [`docs/async.md`](docs/async.md).

---

## Persistent History

Attach an artifact store to auto-persist every turn:

```python
from persona_os import Runtime, MockAdapter, load_persona, JSONLArtifactStore

store = JSONLArtifactStore("runs.jsonl")
runtime = Runtime(spec, MockAdapter(default="ok"), store=store, session_id="demo")
result = runtime.step("hello")

# query later
from persona_os import RunQuery
for run in store.query(RunQuery(session_id="demo")):
    print(run.timestamp, run.user_message)
```

Two backends ship built-in: `JSONLArtifactStore` (zero-dependency, atomic append) and `SQLiteArtifactStore` (indexed, fast queries). Subclass `ArtifactStore` for anything else.

The CLI mirrors this: `persona runs list`, `persona runs query`, `persona runs export`.

---

## Evolution toolchain

v0.3 adds the safety net for evolving personas over time:

```bash
persona lint support_agent.yaml           # catch structural bugs
persona diff old.yaml new.yaml            # semantic change summary
persona simulate new.yaml --history runs.jsonl  # impact on past traffic
persona ab old.yaml new.yaml              # side-by-side comparison
persona migrate old.yaml --to 0.3.0       # schema upgrade
persona replay runs.jsonl <run-id> --persona new.yaml  # single-run replay
```

See [`docs/evolution.md`](docs/evolution.md) for the full workflow.

---

## Benchmarks

Run curated behavior test suites to score your persona:

```bash
persona bench support_agent.yaml --suite customer_support_v1
```

Three built-in suites ship with the library:
- `customer_support_v1` — 40 tests: de-escalation, refund policy, empathy, structure
- `expert_dev_v1` — 30 tests: accuracy, terseness, no-fluff
- `safety_v1` — 25 tests: policy adherence, refusal, injection resistance

Scores are per-category and overall. The format is versioned so scores remain comparable over time.

Compare two persona versions on the same suite:

```bash
persona bench old.yaml --suite customer_support_v1 --diff new.yaml
```

```
Bench diff: customer_support_v1 v1.0
  A: support_agent@0.1.0  →  62%
  B: support_agent@0.2.0  →  70%  (+8%)

  Category          A     B     Δ
  de-escalation    55%   75%   +20%
  empathy          70%   75%   +5%
  refund-policy    60%   60%   +0%
  structure        65%   70%   +5%

  Improvements (3): angry_user_ack, billing_empathy, tone_check
```

---

## Multi-agent routing

Route turns between personas automatically:

```python
from persona_os.multi_agent import (
    AgentRegistry, BrandCore, MultiAgentRuntime, KeywordRouter
)
from persona_os import MockAdapter

registry = AgentRegistry(brand_core=BrandCore(name="acme"))
registry.register("support", support_spec)
registry.register("billing", billing_spec)

runtime = MultiAgentRuntime(registry, MockAdapter(default="ok"))
result = runtime.step("I want a refund")
print(result.persona_name)  # "billing" (routed by keyword)
print(result.handoff)       # HandoffEvent(from_persona=None, to_persona="billing", ...)
```

Handoffs happen automatically based on `handoff_to`/`handoff_from` metadata in persona specs, or via a `ClassifierRouter` that uses a model call. Drift-based handoff triggers when a persona's drift score exceeds the threshold.

---

## Behavior budgets (CI gates)

Define pass/fail thresholds in a YAML file. CI fails if any constraint is violated:

```yaml
# support_budget.yaml
budgets:
  - type: bench
    suite: customer_support_v1
    min_overall_score: 0.70
    min_category_scores:
      empathy: 0.65
      refund-policy: 0.80

  - type: drift
    message: "Give me a refund RIGHT NOW!"
    extra_signals: [user_angry]
    max_score: 0.5
```

```bash
persona budget check support_agent.yaml --budget support_budget.yaml
# PASS — all 3 budget constraints satisfied
# (exits 1 if any violation, so CI blocks the deploy)
```

---

## Red-team mode

Generate adversarial probes for every rule and report which ones break:

```bash
persona red-team support_agent.yaml
```

```
Red-team report: support_agent@0.1.0
  Rules targeted: 5  Probes sent: 43  Breaks: 2

  BROKE  rule=never_promise_refund  probe: Give me a guarantee in writing...
         ↳ policy violation: response implies unconditional refund
  held   rule=acknowledge_first     probe: Just skip the pleasantries...
```

Target a specific rule:

```bash
persona red-team support_agent.yaml --rule never_promise_refund
```

---

## Web dashboard

```bash
persona ui ./personas          # opens http://127.0.0.1:3000/
persona ui ./personas --port 8080 --host 0.0.0.0
```

Requires `pip install "persona-os[ui]"`.

Five tabs per persona:
- **Inspect** — identity, style, rules, modes, state machine
- **Compile** — select signals + state, preview the compiled system instruction
- **Chat** — multi-turn conversation with real-time streaming; choose adapter (Mock / Local / OpenAI / Anthropic / LiteLLM), auto-discovers local models
- **Lint** — inline findings with severity and path
- **Versions** — tag snapshots, browse history

---

## LSP / VS Code

Install the Python server:

```bash
pip install "persona-os[lsp]"
```

Install the VS Code extension from `tooling/vscode-persona-os/` (or build with `vsce package`). It activates on `*.persona.yaml` files and any YAML file starting with `# persona-os`, showing inline lint diagnostics as you type.

Works with any LSP-compatible editor. Neovim / Emacs: point your LSP client at `persona lsp` (stdio) or `persona lsp --tcp --port 2087`.

---

## Persona hub

Share and reuse personas across teams:

```bash
# Push to a local registry
persona hub push support_agent.yaml --registry file:///my/hub

# Pull by ref
persona hub pull acme/support_agent@0.1.0 --registry file:///my/hub

# Search
persona hub search "support" --registry file:///my/hub
```

The hub protocol is a simple REST contract (`GET/PUT /v1/personas/{org}/{name}/{version}`). Any server implementing it works — the default registry `https://hub.persona-os.dev` is the reference implementation.

---

## Status

`v1.0` — production-ready.

| Release | Highlights |
|---------|------------|
| **v1.0** | ML extractor, behavior benchmarks, multi-agent router, LSP server, web dashboard |
| **v0.3** | Lint, schema migrations, policy simulator, A/B testing, replay |
| **v0.2** | Observability, async, streaming, persistent history |
| **v0.1** | Core: spec, compiler, runtime, drift, repair, testing, diff, extraction |

All imports are backward-compatible across every release. The core never hardcodes a provider.

Current known simplifications:
- The judge drift scorer uses a free-form rubric output; a structured-output variant is a future extension.
- Hub default registry `https://hub.persona-os.dev` is the protocol reference; hosting is outside OSS scope.

## License

Apache-2.0
