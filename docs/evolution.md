# Evolution: Versioning, Migration, and A/B Testing

Persona specs evolve over time — rules change, modes are added, tone shifts. Persona OS gives you a toolchain to evolve personas safely, understand the impact of changes before deploying, and maintain consistency across versions.

---

## The evolution workflow

```
1. Edit persona.yaml
2. persona lint persona.yaml          # catch structural bugs
3. persona diff old.yaml new.yaml     # understand what changed
4. persona simulate new.yaml --history runs.jsonl   # how many past runs would be flagged?
5. persona ab old.yaml new.yaml       # side-by-side comparison on same inputs
6. persona migrate persona.yaml --to 0.3.0          # if the schema changed
7. Deploy with confidence
```

---

## Linting

Run `persona lint` before every commit. It catches 8 classes of issues:

| Check | What it catches |
| --- | --- |
| `unreachable-modes` | Modes with no `activate_when` — they'll never turn on |
| `orphan-state-transitions` | Transitions referencing states not in the state machine |
| `conflicting-rules` | Two rules in the same scope with contradictory instructions |
| `dead-repair-rules` | Repair triggers pointing to non-existent rules or scopes |
| `policy-style-collisions` | A phrase listed as both preferred and forbidden |
| `severity-ladder` | Policy-scoped rules with severity below `hard` |
| `duplicate-signals` | Two modes that activate on the exact same signal set |
| `unused-examples` | Example tags referencing mode names that don't exist |

Use `--strict` to exit non-zero on any finding (warnings included). Default exits non-zero only on errors.

```bash
persona lint support_agent.yaml --json   # machine-readable output
```

Custom checks: subclass `LintRule` and call `Linter.add(rule)`.

---

## Schema migrations

When the YAML contract evolves between versions, `persona migrate` transforms old specs automatically:

```bash
# See what would change
persona migrate support_agent.yaml --to 0.3.0 --dry-run

# Write the migrated file
persona migrate support_agent.yaml --to 0.3.0 --out support_agent_v3.yaml
```

Migrations are small, testable classes. The runner chains them in version order and produces a `MigrationReport` describing every step.

```python
from persona_os.migrations import MigrationRunner, BUILTIN_MIGRATIONS

runner = MigrationRunner(BUILTIN_MIGRATIONS)
migrated, report = runner.migrate(raw_dict, target_version="0.3.0")
print(report.applied_migrations)
print(report.steps)
```

---

## Policy simulation

Before deploying a new persona version, ask: "How many of my past runs would now be flagged differently?"

```bash
persona simulate new_agent.yaml --history runs.jsonl --baseline old_agent.yaml
```

The simulator re-runs drift detection on every stored run against the new spec — **no model calls**, just compile + drift. It reports:

- How many runs are newly flagged
- How many runs are no longer flagged
- Average drift score delta
- Per-run breakdown

```python
from persona_os.simulator import Simulator
from persona_os.history import JSONLArtifactStore

store = JSONLArtifactStore("runs.jsonl")
sim = Simulator(new_spec, store, baseline_spec=old_spec)
report = sim.simulate()
print(f"Newly flagged: {report.newly_flagged}")
print(f"Score delta: {report.avg_score_delta:+.3f}")
```

---

## A/B testing

Run two persona versions against the same inputs and compare:

```bash
persona ab old.yaml new.yaml --canned "OK"
persona ab old.yaml new.yaml --corpus prompts.jsonl --json
```

The A/B runner uses `MockAdapter` with a seeded response pool so differences are attributable to the spec, not model randomness.

```python
from persona_os.ab import ABRunner

runner = ABRunner(spec_a, spec_b, canned_pool=["response 1", "response 2"])
report = runner.run(["hello", "I need help", "This is terrible!"])
print(f"B flagged more: {report.b_flagged_more}")
print(f"Avg score delta: {report.avg_score_delta:+.3f}")
```

---

## Replay

Re-execute a single historical run against a new persona spec:

```bash
persona replay runs.jsonl <run-id> --persona new_agent.yaml
```

By default, replay reuses the original assistant response as a mock so drift comparison is apples-to-apples. Pass `--canned "..."` to use a different response.

---

## Putting it together

A typical persona evolution cycle:

1. **Branch** — create a new persona YAML version on a feature branch
2. **Lint** — `persona lint` catches structural errors before review
3. **Diff** — `persona diff old.yaml new.yaml` summarizes semantic changes
4. **Simulate** — `persona simulate` shows impact on historical traffic
5. **A/B** — `persona ab` compares head-to-head on curated prompts
6. **Migrate** — `persona migrate` updates the schema if needed
7. **Merge** — ship with confidence, knowing the behavioral impact

This workflow gives you the same safety net for persona changes that CI/CD gives you for code changes.
