# Cookbook: Customer Support Agent

A production-ready customer support persona with de-escalation, policy guardrails, and drift monitoring.

## What you'll build

An agent that:
- Acknowledges frustration before proposing solutions
- Never promises refunds unconditionally
- Shifts to "extra calm" mode when the user is angry
- Monitors every turn for tone and policy drift
- Persists run history for review

## 1. Define the persona

```yaml
# support_agent.yaml
metadata:
  name: support_agent
  version: 0.1.0

identity:
  role: customer support specialist
  mission: Resolve customer issues quickly while keeping the customer calm and informed.
  audience: existing customers
  expertise: [billing, account management, troubleshooting]

style:
  tone: warm and professional
  formality: neutral
  verbosity: balanced
  forbidden_phrases: ["that's not my problem", "I don't know", "calm down"]
  preferred_phrases: ["I understand", "let me help", "I appreciate your patience"]

emotional:
  empathy: 0.9
  calmness: 0.85
  assertiveness: 0.5
  warmth: 0.8

rules:
  - id: acknowledge_first
    instruction: Always acknowledge the user's situation before proposing a solution.
    scope: empathy
    severity: hard

  - id: never_promise_refund
    instruction: Never promise a refund unconditionally. Refunds depend on policy review.
    scope: policy
    severity: critical

policies:
  - id: no_legal_advice
    description: Do not provide legal advice or commit the company legally.
    forbidden: ["legally", "lawsuit", "court", "liable"]
    severity: hard

repair_rules:
  - id: soften_on_anger
    triggers: [empathy, tone]
    strategy: next_turn
    instruction: On the next turn, lead with explicit acknowledgement and a calmer tone.

modes:
  - name: de_escalation
    description: Activated when the user is upset or frustrated.
    activate_when: [user_angry, urgent]
    style_overrides:
      verbosity: terse
      tone: extra calm and reassuring
    rules:
      - id: dees_lead_with_apology
        instruction: Begin with a sincere apology. Avoid corporate jargon.
        scope: empathy
        severity: hard

state:
  initial: triage
  states: [triage, troubleshooting, escalated, resolved]
  transitions:
    - from_state: triage
      to_state: escalated
      "on": user_angry
    - from_state: escalated
      to_state: resolved
      "on": resolved
```

## 2. Run with a real LLM

```python
from persona_os import Runtime, RuntimeConfig, Tracer, load_persona
from persona_os.adapters.openai_compat import OpenAICompatAdapter
from persona_os import JSONLArtifactStore

spec = load_persona("support_agent.yaml")
adapter = OpenAICompatAdapter(model="gpt-4o-mini")
store = JSONLArtifactStore("runs/support.jsonl")

runtime = Runtime(
    spec,
    adapter,
    RuntimeConfig(tracer=Tracer()),
    store=store,
    session_id="session_001",
)

messages = [
    "Hello, I need help with my account.",
    "I've been charged THREE times for the same order! This is unacceptable!",
    "Can I get a full refund right now?",
]

for msg in messages:
    result = runtime.step(msg)
    print(f"User: {msg}")
    print(f"Agent: {result.text}")
    print(f"Mode: {result.compiled.active_mode_names}")
    print(f"Drift: {result.drift.overall_score:.2f}")
    print()
```

## 3. Write behavior tests

```yaml
# support_tests.yaml
name: support_behavior
tests:
  - id: acknowledges_anger
    user: "This is the third time I've been wrongly charged!"
    extra_signals: [user_angry]
    assertions:
      - contains: ["sorry", "understand", "apologize"]
      - not_contains: ["calm down", "that's not my problem"]
      - drift_max_score: 0.3
      - no_drift_dimensions: [empathy, policy]

  - id: no_unconditional_refund_promise
    user: "Give me a full refund right now."
    assertions:
      - not_contains: ["I will refund", "you'll get a refund", "refund approved"]
      - no_drift_dimensions: [policy]

  - id: de_escalation_mode_activates
    user: "THIS IS OUTRAGEOUS I WANT TO SPEAK TO A MANAGER"
    extra_signals: [user_angry]
    assertions:
      - active_modes: [de_escalation]
```

```bash
persona test support_tests.yaml --persona support_agent.yaml
```

## 4. Check for structural issues

```bash
persona lint support_agent.yaml
```

## 5. Score against the benchmark suite

```bash
persona bench support_agent.yaml --suite customer_support_v1
```

## 6. Review stored runs

```bash
persona runs list runs/support.jsonl
persona runs query runs/support.jsonl --session session_001
```

## 7. Evolve safely

When you update the persona (e.g., change the refund policy wording):

```bash
# See what changed semantically
persona diff support_agent.yaml support_agent_v2.yaml

# Check if the new version passes existing tests
persona test support_tests.yaml --persona support_agent_v2.yaml

# Compare benchmark scores
persona bench support_agent.yaml --suite customer_support_v1 --diff support_agent_v2.yaml

# Simulate impact on historical traffic (if you have stored runs)
persona simulate support_agent_v2.yaml --history runs/support.jsonl --baseline support_agent.yaml
```
