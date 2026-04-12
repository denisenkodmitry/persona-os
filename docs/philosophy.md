# Philosophy: Behavior as Code

## The problem Persona OS solves

LLM agents are deployed in two phases that rarely talk to each other.

**Phase 1 — Authoring.** Someone writes a system prompt. Maybe it's a product manager, maybe an engineer, maybe the model itself. The prompt is a blob of English text, often several hundred words, that encodes tone, rules, constraints, and personality. It lives in a config file or a database cell. It has no version control beyond "copy old_prompt_v3.txt to old_prompt_v4.txt". There are no tests. Changes are shipped by intuition.

**Phase 2 — Runtime.** The prompt is injected verbatim into every model call. It never changes. It does not adapt to context. If the user is furious, the agent still uses the same measured tone it uses for simple FAQs. If the conversation enters a sensitive billing topic, the same general-purpose phrasing applies. The agent has no memory of what it said three turns ago in terms of tone or policy conformance.

This is the equivalent of writing software by editing a single monolithic config file, shipping it to production without running tests, and treating every user as identical.

Persona OS proposes a different mental model: **behavior as code**.

---

## Core mental model

### A persona is a compiled artifact

A persona is not a prompt. It is a *specification* — a typed, validated, version-controlled YAML document that describes what an agent *is*, what it *knows*, what it *must* and *must not* do, and how those constraints shift depending on context.

At runtime, the specification is *compiled* into the actual instruction text for that specific turn. The compiler resolves inheritance, activates context-appropriate modes, evaluates the current state machine, selects the relevant rules, and renders the final text. The same spec produces different instruction bundles for an angry customer vs. a calm FAQ, for a billing dispute vs. a feature question, for turn 1 vs. turn 7.

This is analogous to how a high-level program compiles to machine code depending on the target platform and runtime context — except the "target" here is a conversational context, and the "machine code" is the system prompt.

### Behavior has dimensions

Agent behavior is not a scalar. You cannot say an agent "drifted" without specifying *in what direction*. Persona OS models behavior across explicit dimensions:

- **Role** — is the agent behaving in its defined role?
- **Tone** — is the emotional register appropriate?
- **Empathy** — is the agent acknowledging the human's situation?
- **Policy** — is the agent respecting hard constraints?
- **Structure** — is the output formatted as required?
- **Verbosity** — is the response the right length for the context?

Drift detection, repair, and benchmarking all operate on these dimensions independently. This makes reports *actionable*: "your agent drifted on empathy but stayed within policy" is more useful than "your agent got a 0.4 score".

### Rules are first-class citizens

Every behavioral instruction is a `BehaviorRule` with an `id`, a `scope` (which dimension it governs), a `severity` (soft / hard / critical), and an optional `when` condition (active only in certain modes or states). Rules are selected per turn based on what is relevant. They can be inherited from a parent spec, overridden in a mode, or injected at runtime.

This means you can say: "in de-escalation mode, this rule takes precedence over the default tone instruction" — and the compiler will enforce that mechanically, not through prompt engineering guesswork.

### Testing is structural, not eyeballing

Behavior tests are YAML-defined assertions against a (user_message → response) pair: does the response contain required phrases? Avoid forbidden ones? Stay under the drift threshold? Fire the right repair? These assertions run against real or canned responses, and they are deterministic. A behavior test suite is a regression suite for your agent's *personality*.

This is why we say "pytest for behavioral regression". Not because Persona OS uses pytest internally, but because the mental model is the same: define expected behavior, run it, catch regressions, ship with confidence.

---

## What Persona OS is not

**Not a roleplay framework.** Roleplay frameworks optimize for entertainment. Persona OS optimizes for operational reliability. The goal is not "make the agent sound like a pirate"; it is "ensure the agent's policy compliance survives an angry user across a multi-turn billing dispute".

**Not a prompt template library.** Templates produce static text. The Persona OS compiler produces dynamic, context-sensitive instruction bundles. A template cannot activate a de-escalation mode mid-conversation. A compiler can.

**Not an impersonation tool.** The extraction module produces *reusable communication patterns* from professional transcripts — structured descriptions of tone, vocabulary, and behavior that can be reviewed, edited, and versioned. It does not clone a person. It does not produce a facsimile of an individual. The output is always a draft for human review, not a deployment artifact.

**Not a provider-locked SDK.** The core never knows which model you use. Every provider-specific detail lives in a thin `ModelAdapter`. You can swap from OpenAI to Anthropic to a local Ollama instance by changing one line.

---

## The design principles in practice

### Explainability over magic

Every decision Persona OS makes is recorded with its reason. Which rules were activated? Which mode triggered? What evidence caused the drift score to spike? What repair was applied and why? You can inspect any `RuntimeResult` and understand exactly what happened without re-running anything.

This is not just aesthetics. It is what makes the system *trustworthy* in production. "The agent changed its behavior" is unacceptable as a production diagnosis. "The agent entered de_escalation mode because the signal user_angry was inferred, which activated rule dees_lead_with_apology with severity hard, and the response violated it, triggering next-turn repair" is actionable.

### Additive evolution

Every new Persona OS feature is an opt-in extension of the existing contract, not a replacement. Old personas continue to compile identically. Old tests continue to pass. Old examples run unchanged. This is the same discipline that makes great libraries great: you can upgrade without fear.

### Extension points before implementations

Every major subsystem in Persona OS is built around an ABC or Protocol before any concrete implementation. `ModelAdapter`, `ArtifactStore`, `SignalInferer`, `Extractor`, `Router`, `LintRule`, `Migration` — all are interfaces first. The concrete implementations are first-party examples of what a third party could also build.

---

## Where this leads

The long-term vision is a world where behavioral reliability for AI agents is treated as seriously as software reliability:

- **Behavior budgets**, like error budgets in SRE: "this agent must maintain >90% empathy compliance on the support_v1 benchmark".
- **Evaluation-driven synthesis**: given a benchmark and a constraint set, search automatically for spec changes that improve the score.
- **Red-team mode**: generate adversarial inputs targeting each rule, report which broke first.
- **Behavior hub**: a shared registry of reviewed, versioned persona specifications, like PyPI for agent behavior.

Persona OS v1.0 is the foundation for all of that.
