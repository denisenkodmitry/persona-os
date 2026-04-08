# Persona OS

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
# optional provider extras
pip install "persona-os[openai]"
pip install "persona-os[anthropic]"
pip install "persona-os[litellm]"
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
| `persona_os.multi_agent` | Brand core, agent registry, consistency checks |
| `persona_os.cli`         | Typer CLI |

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

---

## Design principles

1. **Model-agnostic.** The core never knows which provider you use. All providers go through a thin `ModelAdapter`.
2. **Explainable.** Every decision — mode activated, rule selected, drift flagged, repair triggered — is recorded with its reason.
3. **Production-minded.** Structured artifacts, stable APIs, sensible defaults, no magic.
4. **Safe framing for human-derived behavior.** Extraction produces *reusable communication patterns*, never impersonations.

See [`CLAUDE.md`](CLAUDE.md) for the full project doctrine.

---

## Status

`v0.1` — early alpha. Core surface is in place, the API will evolve based on real usage. Not yet ready for production, but ready to *try* on real personas.

Things intentionally simplified in OSS v1:
- The judge scorer expects a small free-form rubric output; a stricter structured-output variant is on the roadmap.
- Extraction uses linguistic heuristics; an ML-backed extractor is a pluggable replacement, not a built-in.
- No streaming yet; adapters are non-streaming for v1 to keep the surface small.
- No persistent state store; runtime state lives in memory.

## License

Apache-2.0
