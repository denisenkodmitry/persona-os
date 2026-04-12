# Cookbook: Multi-Agent Team

Route user turns automatically across a team of specialized agents sharing a common brand.

## What you'll build

A two-agent team:
- `support_agent` — handles general inquiries
- `billing_agent` — handles billing disputes (auto-routed when triggered)

Both share a common brand core (tone, forbidden phrases). Handoffs are tracked in the artifact store.

## 1. Define the brand core

```yaml
# acme_brand.yaml
# Note: brand cores are defined in code (BrandCore), not as standalone YAML in v1.0.
# This is the conceptual description:
name: acme_brand
tone_guidelines: ["warm", "professional", "never dismissive"]
forbidden_phrases: ["that's not our problem", "I don't know", "calm down"]
required_phrases: []
```

## 2. Define the agents

```yaml
# support_agent.yaml
metadata:
  name: support_agent
  version: 0.1.0
identity:
  role: customer support specialist
  mission: Resolve general customer issues.
multi_agent:
  role: customer_support
  handoff_to: [billing_agent]
style:
  tone: warm and professional
  verbosity: balanced
rules:
  - id: acknowledge_first
    instruction: Acknowledge before proposing a solution.
    scope: empathy
    severity: hard
```

```yaml
# billing_agent.yaml
metadata:
  name: billing_agent
  version: 0.1.0
identity:
  role: billing specialist
  mission: Resolve billing disputes with accuracy and empathy.
multi_agent:
  role: billing
  handoff_from: [support_agent]
style:
  tone: calm and precise
  verbosity: balanced
rules:
  - id: never_promise_refund
    instruction: Never promise a refund unconditionally.
    scope: policy
    severity: critical
  - id: cite_policy
    instruction: Always reference the relevant billing policy.
    scope: structure
    severity: hard
```

## 3. Build the team

```python
from persona_os import load_persona, MockAdapter, JSONLArtifactStore
from persona_os.multi_agent import AgentRegistry, BrandCore
from persona_os.multi_agent.runtime import MultiAgentRuntime
from persona_os.multi_agent.router import KeywordRouter

# Load specs
support = load_persona("support_agent.yaml")
billing = load_persona("billing_agent.yaml")

# Build registry with shared brand
brand = BrandCore(
    name="acme",
    tone_guidelines=["warm", "professional"],
    forbidden_phrases=["calm down", "that's not our problem"],
)
registry = AgentRegistry(brand_core=brand)
registry.register("support_agent", support)
registry.register("billing_agent", billing)

# Route: start with support, hand off to billing on billing keywords
adapter = MockAdapter(default="I understand, let me help you with that.")
store = JSONLArtifactStore("runs/team.jsonl")
router = KeywordRouter(default_persona="support_agent")

runtime = MultiAgentRuntime(
    registry=registry,
    adapter=adapter,
    router=router,
    store=store,
)

# Run a conversation
messages = [
    "Hi, I need some help.",
    "I was charged twice for my subscription last month.",  # → billing handoff
    "Can I get a refund?",
]

for msg in messages:
    result = runtime.step(msg)
    print(f"User: {msg}")
    print(f"Agent: {result.persona_name}")
    if result.handoff:
        print(f"  ↳ Handoff: {result.handoff.from_persona} → {result.handoff.to_persona}")
    print(f"Response: {result.result.text}")
    print()
```

## 4. Inspect handoff history

```bash
persona runs list runs/team.jsonl
persona runs query runs/team.jsonl --tag handoff
```

## 5. Govern consistency

Check that both agents comply with the shared brand:

```python
from persona_os.multi_agent import ConsistencyChecker

checker = ConsistencyChecker(registry)
report = checker.check()
if not report.ok:
    for issue in report.issues:
        print(f"[{issue.severity}] {issue.agent}: {issue.message}")
```

## Tips

- `KeywordRouter` matches on words in `handoff_to` / `handoff_from` persona metadata. For smarter routing, use `ClassifierRouter` with a cheap model.
- Set `drift_threshold` on `MultiAgentRuntime` to trigger automatic handoff when drift exceeds a threshold.
- All handoffs are persisted as `HandoffEvent` in the artifact store — full audit trail.
