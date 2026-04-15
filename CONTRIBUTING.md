# Contributing to Persona OS

Thank you for your interest in contributing. This document covers how to get started, how to submit changes, and how to keep code quality high.

## Setup

```bash
git clone https://github.com/persona-os/persona-os.git
cd persona-os
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

## Running tests

```bash
pytest                        # full suite
pytest tests/unit/            # unit only
pytest -k test_bench          # single file
```

All 184 tests must pass before submitting a PR.

## Code quality

```bash
ruff check persona_os/        # linter (must be clean)
mypy persona_os/              # type checker
```

## Project structure

```
persona_os/
  spec/          Pydantic models + YAML loader
  compiler/      5-stage compile pipeline
  runtime/       Sync + async orchestration engine
  adapters/      Provider-neutral model adapters
  drift/         Drift detection (heuristic, judge, hybrid)
  repair/        Behavior repair strategies
  testing/       YAML behavior test framework
  diff/          Semantic diff
  extraction/    Transcript → draft persona
  multi_agent/   Router + multi-agent runtime
  observability/ Tracing, spans, cost calculation
  history/       Persistent run storage
  lint/          Static checks for persona YAML
  migrations/    Schema version migrations
  simulator/     Policy simulation against history
  ab/            A/B testing harness
  bench/         Behavior benchmark suites
  cli/           Typer CLI
  utils/         Shared helpers
```

## Guiding principles

1. **Additive only** — new features are new optional fields, new classes, or new modules. Existing tests and examples must continue to pass unchanged.
2. **Provider-neutral core** — no provider-specific code in `runtime/` or `compiler/`. Everything provider-specific belongs in an adapter.
3. **Extension points before implementations** — every subsystem has an ABC or Protocol so third parties can plug in their own implementations.
4. **Explainable outputs** — features that make decisions must return structured, inspectable artifacts, never opaque scores.
5. **Tests pair with code** — every new module ships with unit tests.

## Adding a new adapter

1. Subclass `ModelAdapter` in `persona_os/adapters/your_adapter.py`
2. Implement `generate(request) -> AdapterResponse`
3. Optionally implement `agenerate`, `generate_stream`, `agenerate_stream`
4. Add a lazy import guard so the package installs without the provider SDK
5. Add `pip install "persona-os[your_extra]"` to `pyproject.toml`

## Adding a lint rule

1. Subclass `LintRule` in `persona_os/lint/rules.py`
2. Implement `id`, `description`, `severity`, and `check(spec) -> list[LintFinding]`
3. Add it to `ALL_RULES` in `persona_os/lint/__init__.py`
4. Add a test in `tests/unit/test_lint.py` and a fixture in `examples/personas/bad_persona.yaml`

## Submitting a PR

- Keep PRs focused: one feature or fix per PR
- Update `CHANGELOG.md` under `[Unreleased]`
- Ensure `ruff check`, `mypy`, and `pytest` all pass
- Add or update tests for any changed behaviour

## License

By contributing, you agree that your contributions will be licensed under the Apache 2.0 license.
