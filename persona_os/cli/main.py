"""Typer CLI entry point.

Every command is also accessible programmatically. The CLI is a thin
adapter over the library — no business logic lives here.
"""
import json
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from persona_os.adapters.mock import MockAdapter
from persona_os.compiler.compiler import CompileContext, Compiler
from persona_os.diff.diff import diff_personas, summarize_diff
from persona_os.drift.detector import DriftDetector
from persona_os.extraction.extractor import extract_persona_draft
from persona_os.extraction.transcripts import parse_transcript
from persona_os.runtime.engine import Runtime
from persona_os.spec.loader import dump_persona, load_persona
from persona_os.spec.models import (
    Identity,
    Metadata,
    PersonaSpec,
    Style,
)
from persona_os.testing.framework import BehaviorTestRunner, load_suite

app = typer.Typer(
    name="persona",
    help="Persona OS — define, compile, test, and govern AI agent behavior.",
    no_args_is_help=True,
)
console = Console()


def _print_json(data: dict | list) -> None:
    console.print_json(data=data)


def _load(path: Path) -> PersonaSpec:
    return load_persona(path)


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------


@app.command()
def init(
    path: Path = typer.Argument(Path("persona.yaml"), help="Where to write the new persona file"),
    name: str = typer.Option("my_agent", "--name", "-n"),
    role: str = typer.Option("helpful assistant", "--role", "-r"),
) -> None:
    """Create a starter persona.yaml in the current directory."""
    spec = PersonaSpec(
        metadata=Metadata(name=name, version="0.1.0", description="Starter persona"),
        identity=Identity(role=role, mission="Help users accomplish their goals."),
        style=Style(tone="friendly", formality="neutral", verbosity="balanced"),
    )
    if path.exists():
        typer.confirm(f"{path} exists. Overwrite?", abort=True)
    dump_persona(spec, path)
    console.print(f"[green]Created[/green] {path}")


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


@app.command()
def validate(
    persona: Path = typer.Argument(..., exists=True, readable=True),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON instead of human output"),
) -> None:
    """Validate a persona YAML file."""
    try:
        spec = _load(persona)
    except Exception as e:
        if json_out:
            _print_json({"ok": False, "error": str(e)})
        else:
            console.print(f"[red]Invalid:[/red] {e}")
        raise typer.Exit(1) from e
    if json_out:
        _print_json({"ok": True, "name": spec.metadata.name, "version": spec.metadata.version})
    else:
        console.print(f"[green]OK[/green] {spec.metadata.name}@{spec.metadata.version}")


# ---------------------------------------------------------------------------
# compile
# ---------------------------------------------------------------------------


@app.command()
def compile(
    persona: Path = typer.Argument(..., exists=True),
    signals: list[str] = typer.Option([], "--signal", "-s", help="Activation signals (repeatable)"),
    state: str | None = typer.Option(None, "--state"),
    out: Path | None = typer.Option(None, "--out", "-o", help="Write the compiled artifact JSON"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Compile a persona for given signals and print the result."""
    spec = _load(persona)
    compiled = Compiler().compile(spec, CompileContext(signals=list(signals), state=state))
    data = compiled.to_dict()
    if out:
        out.write_text(json.dumps(data, indent=2))
        console.print(f"[green]Wrote[/green] {out}")
    if json_out:
        _print_json(data)
    else:
        console.print(f"[bold]System instruction[/bold]\n{compiled.system_instruction}")
        console.print(f"\n[bold]Active modes:[/bold] {compiled.active_mode_names}")
        console.print(f"[bold]Active rules:[/bold] {compiled.active_rule_ids}")
        console.print(f"[bold]State:[/bold] {compiled.active_state}")


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def _build_adapter(
    adapter_name: str,
    model: str | None,
    api_key: str | None,
    base_url: str | None,
    canned: str | None,
):
    """Build a ModelAdapter from CLI flags."""
    if adapter_name == "mock" or canned is not None:
        return MockAdapter(default=canned or "OK")
    if adapter_name in ("openai", "local"):
        from persona_os.adapters.openai_compat import OpenAICompatAdapter

        return OpenAICompatAdapter(
            model=model or "gpt-4o-mini",
            api_key=api_key,
            base_url=base_url,
        )
    if adapter_name == "anthropic":
        from persona_os.adapters.anthropic import AnthropicAdapter

        return AnthropicAdapter(
            model=model or "claude-sonnet-4-20250514",
            api_key=api_key,
        )
    if adapter_name == "litellm":
        from persona_os.adapters.litellm import LiteLLMAdapter

        return LiteLLMAdapter(model=model or "gpt-4o-mini")
    console.print(f"[red]Unknown adapter: {adapter_name}[/red]")
    raise typer.Exit(1)


@app.command()
def run(
    persona: Path = typer.Argument(..., exists=True),
    message: str = typer.Argument(..., help="The user message to send"),
    adapter: str = typer.Option(
        "mock", "--adapter", "-a", help="Adapter: mock, local, openai, anthropic, litellm"
    ),
    model: str | None = typer.Option(
        None, "--model", "-m", help="Model name (e.g. gpt-4o-mini, claude-sonnet-4-20250514)"
    ),
    api_key: str | None = typer.Option(
        None, "--api-key", help="API key (or set OPENAI_API_KEY / ANTHROPIC_API_KEY env var)"
    ),
    base_url: str | None = typer.Option(
        None, "--base-url", help="Custom base URL (OpenAI-compatible endpoints)"
    ),
    language: str | None = typer.Option(
        None, "--language", "-l", help="Force response language, e.g. ru, en, de"
    ),
    canned: str | None = typer.Option(
        None, "--canned", help="Mock adapter response (forces mock adapter)"
    ),
    store: Path | None = typer.Option(
        None, "--store", help="Append the run to this JSONL artifact store"
    ),
    session: str | None = typer.Option(
        None, "--session", help="Session id to tag the persisted run"
    ),
    tag: list[str] = typer.Option(
        [], "--tag", help="Tag to attach to the persisted run (repeatable)"
    ),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Run one turn against a persona. Default: offline mock. Use --adapter for real LLMs."""
    spec = _load(persona)
    if language is not None:
        spec = spec.model_copy(update={"style": spec.style.model_copy(update={"language": language})})
    llm_adapter = _build_adapter(adapter, model, api_key, base_url, canned)
    artifact_store = None
    if store is not None:
        from persona_os.history.jsonl_store import JSONLArtifactStore

        artifact_store = JSONLArtifactStore(store)
    runtime = Runtime(
        spec, llm_adapter, store=artifact_store, session_id=session, tags=list(tag)
    )
    result = runtime.step(message)
    if json_out:
        _print_json(result.to_dict())
    else:
        console.print(f"[bold]Assistant:[/bold] {result.text}")
        if result.compiled:
            modes = result.compiled.active_mode_names
            if modes:
                console.print(f"[dim]Active modes: {modes}[/dim]")
        if result.drift and result.drift.findings:
            console.print(f"[yellow]Drift findings:[/yellow] {len(result.drift.findings)}")
            for f in result.drift.findings:
                console.print(f"  - [{f.dimension.value}/{f.severity.value}] {f.message}")
        if result.cost_usd is not None:
            console.print(f"[dim]Cost: ${result.cost_usd:.6f}[/dim]")
        if result.latency_ms is not None:
            console.print(f"[dim]Latency: {result.latency_ms:.0f}ms[/dim]")
        if artifact_store is not None:
            console.print(f"[dim]Saved run to {store}[/dim]")


# ---------------------------------------------------------------------------
# chat
# ---------------------------------------------------------------------------


@app.command()
def chat(
    persona: Path = typer.Argument(..., exists=True),
    adapter: str = typer.Option(
        "mock", "--adapter", "-a", help="Adapter: mock, local, openai, anthropic, litellm"
    ),
    model: str | None = typer.Option(None, "--model", "-m"),
    api_key: str | None = typer.Option(None, "--api-key"),
    base_url: str | None = typer.Option(None, "--base-url"),
    language: str | None = typer.Option(None, "--language", "-l", help="Force response language"),
    store: Path | None = typer.Option(None, "--store", help="Persist turns to JSONL store"),
    session: str | None = typer.Option(None, "--session", help="Session id for stored runs"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show drift/mode after each turn"),
) -> None:
    """Start an interactive multi-turn conversation with a persona.

    Type your messages and press Enter. Commands:
      /quit or /exit — end the session
      /reset         — clear conversation history
      /info          — show active modes, state, drift for last turn
    """
    spec = _load(persona)
    if language is not None:
        spec = spec.model_copy(update={"style": spec.style.model_copy(update={"language": language})})

    llm_adapter = _build_adapter(adapter, model, api_key, base_url, None)
    artifact_store = None
    if store is not None:
        from persona_os.history.jsonl_store import JSONLArtifactStore
        artifact_store = JSONLArtifactStore(store)

    runtime = Runtime(spec, llm_adapter, store=artifact_store, session_id=session)

    console.print(
        f"[bold green]Persona OS[/bold green] — chatting with "
        f"[cyan]{spec.metadata.name}[/cyan] v{spec.metadata.version}"
    )
    console.print("[dim]Commands: /quit  /reset  /info[/dim]\n")

    last_result = None

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session ended.[/dim]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit"):
            console.print("[dim]Session ended.[/dim]")
            break

        if user_input.lower() == "/reset":
            runtime.reset()
            last_result = None
            console.print("[dim]History cleared.[/dim]")
            continue

        if user_input.lower() == "/info":
            if last_result is None:
                console.print("[dim]No turn yet.[/dim]")
            else:
                console.print(f"  Modes:  {last_result.compiled.active_mode_names or '—'}")
                console.print(f"  State:  {last_result.compiled.active_state or '—'}")
                console.print(f"  Drift:  {last_result.drift.overall_score:.2f}")
                if last_result.drift.findings:
                    for f in last_result.drift.findings:
                        console.print(f"  [yellow]  {f.dimension.value}/{f.severity.value}: {f.message}[/yellow]")
            continue

        try:
            last_result = runtime.step(user_input)
        except Exception as exc:
            console.print(f"[red]Error: {exc}[/red]")
            continue

        console.print(f"\n[bold cyan]{spec.metadata.name}:[/bold cyan] {last_result.text}\n")

        if verbose:
            parts = []
            if last_result.compiled.active_mode_names:
                parts.append(f"modes={last_result.compiled.active_mode_names}")
            parts.append(f"drift={last_result.drift.overall_score:.2f}")
            if last_result.latency_ms:
                parts.append(f"{last_result.latency_ms:.0f}ms")
            console.print(f"[dim]  {' · '.join(parts)}[/dim]\n")


# ---------------------------------------------------------------------------
# test
# ---------------------------------------------------------------------------


@app.command()
def test(
    suite: Path = typer.Argument(..., exists=True),
    persona: Path = typer.Option(..., "--persona", "-p", exists=True),
    canned: str | None = typer.Option(None, "--canned"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Run a behavior test suite against a persona."""
    spec = _load(persona)
    adapter = MockAdapter(default=canned or "OK")
    runner = BehaviorTestRunner(spec, adapter)
    test_suite = load_suite(suite)
    results = runner.run(test_suite)
    passed = sum(1 for r in results if r.passed)
    if json_out:
        _print_json([r.model_dump(mode="json") for r in results])
    else:
        table = Table(title=f"Behavior tests — {test_suite.name}")
        table.add_column("id")
        table.add_column("status")
        table.add_column("errors")
        for r in results:
            table.add_row(
                r.test_id,
                "[green]pass[/green]" if r.passed else "[red]fail[/red]",
                "; ".join(r.errors) if r.errors else "",
            )
        console.print(table)
        console.print(f"{passed}/{len(results)} passed")
    if passed != len(results):
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# benchmark
# ---------------------------------------------------------------------------


@app.command()
def benchmark(
    suite: Path = typer.Argument(..., exists=True),
    persona: Path = typer.Option(..., "--persona", "-p", exists=True),
    repeats: int = typer.Option(3, "--repeats", "-r"),
) -> None:
    """Run a test suite N times and report stability."""
    spec = _load(persona)
    adapter = MockAdapter(default="OK")
    runner = BehaviorTestRunner(spec, adapter)
    test_suite = load_suite(suite)
    counts: dict[str, int] = {}
    for _ in range(repeats):
        results = runner.run(test_suite)
        for r in results:
            counts.setdefault(r.test_id, 0)
            if r.passed:
                counts[r.test_id] += 1
    table = Table(title=f"Stability over {repeats} runs")
    table.add_column("test")
    table.add_column("pass rate")
    for tid, c in counts.items():
        table.add_row(tid, f"{c}/{repeats}")
    console.print(table)


# ---------------------------------------------------------------------------
# bench
# ---------------------------------------------------------------------------


@app.command()
def bench(
    persona: Path = typer.Argument(..., exists=True),
    suite: str = typer.Option("", "--suite", "-s", help="Built-in suite name or path to YAML"),
    diff_persona: Path | None = typer.Option(
        None, "--diff", help="Compare against a second persona YAML"
    ),
    canned: str | None = typer.Option(None, "--canned", help="Fixed mock response"),
    list_suites: bool = typer.Option(False, "--list", help="List available built-in suites"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Run a behavior benchmark suite and report scores. Use --diff to compare two personas."""
    from persona_os.bench.runner import (
        BenchmarkRunner,
        diff_benchmarks,
        list_builtin_suites,
    )

    if list_suites:
        for s in list_builtin_suites():
            console.print(s)
        return

    if not suite:
        console.print("[red]--suite is required[/red]")
        raise typer.Exit(1)

    adapter = MockAdapter(default=canned or "OK")

    spec_a = _load(persona)
    runner_a = BenchmarkRunner(spec_a, adapter)
    report_a = runner_a.run(suite)

    if diff_persona is not None:
        spec_b = _load(diff_persona)
        runner_b = BenchmarkRunner(spec_b, adapter)
        report_b = runner_b.run(suite)
        bdiff = diff_benchmarks(report_a, report_b)

        if json_out:
            _print_json(bdiff.to_dict())
            return

        delta_str = f"{bdiff.overall_delta:+.0%}"
        color = "green" if bdiff.overall_delta >= 0 else "red"
        console.print(
            f"[bold]Bench diff:[/bold] {bdiff.suite_name} v{bdiff.suite_version}\n"
            f"  A: {bdiff.persona_a}  →  {bdiff.overall_score_a:.0%}\n"
            f"  B: {bdiff.persona_b}  →  {bdiff.overall_score_b:.0%}  "
            f"([{color}]{delta_str}[/{color}])"
        )
        table = Table("Category", "A", "B", "Δ")
        for cd in bdiff.category_deltas:
            d = f"{cd.delta:+.0%}"
            clr = "green" if cd.delta > 0 else ("red" if cd.delta < 0 else "white")
            table.add_row(cd.category, f"{cd.score_a:.0%}", f"{cd.score_b:.0%}", f"[{clr}]{d}[/{clr}]")
        console.print(table)
        if bdiff.regressions:
            console.print(f"[red]Regressions ({len(bdiff.regressions)}):[/red] {', '.join(bdiff.regressions[:10])}")
        if bdiff.improvements:
            console.print(f"[green]Improvements ({len(bdiff.improvements)}):[/green] {', '.join(bdiff.improvements[:10])}")
        return

    if json_out:
        _print_json(report_a.to_dict())
        return

    console.print(
        f"[bold]Benchmark:[/bold] {report_a.suite_name} v{report_a.suite_version} "
        f"against {report_a.persona_name}@{report_a.persona_version}"
    )
    console.print(f"  Overall: {report_a.total_passed}/{report_a.total_tests} ({report_a.overall_score:.0%})")
    for cat in report_a.category_scores:
        console.print(f"  {cat.category}: {cat.passed}/{cat.total} ({cat.score:.0%})")

    failed = [r for r in report_a.results if not r.passed]
    if failed:
        console.print(f"\n[yellow]Failed ({len(failed)}):[/yellow]")
        for r in failed[:10]:
            console.print(f"  {r.test_id}: {'; '.join(r.errors[:2])}")


# ---------------------------------------------------------------------------
# diff
# ---------------------------------------------------------------------------


@app.command()
def diff(
    left: Path = typer.Argument(..., exists=True),
    right: Path = typer.Argument(..., exists=True),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Compare two persona versions semantically."""
    a = _load(left)
    b = _load(right)
    d = diff_personas(a, b)
    if json_out:
        _print_json(d.model_dump(mode="json"))
    else:
        console.print(summarize_diff(d))


# ---------------------------------------------------------------------------
# extract
# ---------------------------------------------------------------------------


@app.command()
def extract(
    transcript: Path = typer.Argument(..., exists=True),
    operator_id: str | None = typer.Option(None, "--operator-id"),
    out: Path | None = typer.Option(None, "--out", "-o"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Extract a draft persona from a transcript file."""
    parsed = parse_transcript(transcript, operator_id=operator_id)
    report = extract_persona_draft(parsed)
    data = report.model_dump(mode="json")
    if out:
        out.write_text(json.dumps(data, indent=2))
        console.print(f"[green]Wrote[/green] {out}")
    if json_out:
        _print_json(data)
    else:
        console.print(f"[bold]Operator:[/bold] {report.operator_id or 'anonymous'}")
        console.print(f"[bold]Sample size:[/bold] {report.sample_size} operator turns")
        console.print("[bold]Traits:[/bold]")
        for t in report.traits:
            console.print(f"  - {t.dimension}: {t.value}  (confidence={t.confidence:.2f}) — {t.rationale}")
        console.print("\n[bold]Notes:[/bold]")
        for n in report.notes:
            console.print(f"  · {n}")


# ---------------------------------------------------------------------------
# inspect
# ---------------------------------------------------------------------------


@app.command()
def inspect(
    persona: Path = typer.Argument(..., exists=True),
) -> None:
    """Print a summary of the persona's contents."""
    spec = _load(persona)
    console.print(f"[bold]{spec.metadata.name}[/bold] v{spec.metadata.version}")
    if spec.metadata.description:
        console.print(spec.metadata.description)
    console.print(f"\n[bold]Identity:[/bold] {spec.identity.role}")
    console.print(f"[bold]Style:[/bold] verbosity={spec.style.verbosity} formality={spec.style.formality}")
    console.print(f"[bold]Rules:[/bold] {len(spec.rules)}")
    console.print(f"[bold]Policies:[/bold] {len(spec.policies)}")
    console.print(f"[bold]Modes:[/bold] {[m.name for m in spec.modes]}")
    console.print(f"[bold]States:[/bold] {spec.state.states if spec.state else None}")


# ---------------------------------------------------------------------------
# lint
# ---------------------------------------------------------------------------


@app.command()
def lint(
    persona: Path = typer.Argument(..., exists=True),
    strict: bool = typer.Option(False, "--strict", help="Exit non-zero on any finding"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Run static checks on a persona YAML file."""
    from persona_os.lint import ALL_RULES, Linter

    spec = _load(persona)
    linter = Linter(ALL_RULES)
    report = linter.lint(spec)
    if json_out:
        _print_json(report.to_dict())
    else:
        if report.ok:
            console.print(f"[green]No findings[/green] for {spec.metadata.name}@{spec.metadata.version}")
        else:
            console.print(
                f"[bold]{spec.metadata.name}@{spec.metadata.version}[/bold]: "
                f"{report.error_count} errors, {report.warning_count} warnings"
            )
            for f in report.findings:
                color = "red" if f.severity.value == "error" else "yellow"
                console.print(f"  [{color}]{f.severity.value}[/{color}] [{f.rule}] {f.message}")
                if f.path:
                    console.print(f"    at {f.path}")
    if strict and not report.ok:
        raise typer.Exit(1)
    if report.error_count > 0:
        raise typer.Exit(1)


# ---------------------------------------------------------------------------
# migrate
# ---------------------------------------------------------------------------


@app.command()
def migrate(
    persona: Path = typer.Argument(..., exists=True),
    to: str | None = typer.Option(None, "--to", help="Target version (default: latest)"),
    out: Path | None = typer.Option(None, "--out", "-o", help="Write migrated YAML to this path"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would change without writing"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Migrate a persona YAML to a newer schema version."""
    import yaml

    from persona_os.migrations import BUILTIN_MIGRATIONS, MigrationRunner

    raw = yaml.safe_load(persona.read_text(encoding="utf-8"))
    runner_m = MigrationRunner(BUILTIN_MIGRATIONS)
    migrated, report = runner_m.migrate(raw, target_version=to)

    if json_out:
        _print_json(report.to_dict())
        return

    if not report.applied_migrations:
        console.print(f"[green]Already at {report.to_version}[/green] — no migrations needed.")
        return

    console.print(
        f"[bold]Migrated[/bold] {report.from_version} → {report.to_version} "
        f"({len(report.steps)} steps, {len(report.applied_migrations)} migrations)"
    )
    for step in report.steps:
        console.print(f"  [{step.action}] {step.path}: {step.detail}")

    if dry_run:
        console.print("[dim]Dry run — no files written.[/dim]")
        return

    target = out or persona
    target.write_text(yaml.dump(migrated, default_flow_style=False, sort_keys=False), encoding="utf-8")
    console.print(f"[green]Wrote[/green] {target}")


# ---------------------------------------------------------------------------
# simulate
# ---------------------------------------------------------------------------


@app.command()
def simulate(
    persona: Path = typer.Argument(..., exists=True, help="New persona spec to evaluate"),
    history: Path = typer.Option(..., "--history", exists=True, help="Artifact store file"),
    baseline: Path | None = typer.Option(None, "--baseline", exists=True, help="Original persona for context"),
    limit: int = typer.Option(100, "--limit", "-n"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Simulate deploying a new persona against historical runs."""
    from persona_os.history.store import RunQuery
    from persona_os.simulator import Simulator

    spec = _load(persona)
    baseline_spec = _load(baseline) if baseline else None
    store = _open_store(history)
    sim = Simulator(spec, store, baseline_spec=baseline_spec)
    report = sim.simulate(RunQuery(limit=limit))

    if json_out:
        _print_json(report.to_dict())
        return

    console.print(f"[bold]Simulation:[/bold] {report.new_persona_name}@{report.new_persona_version}")
    console.print(f"  Runs evaluated:    {report.total_runs}")
    console.print(f"  Newly flagged:     {report.newly_flagged}")
    console.print(f"  No longer flagged: {report.no_longer_flagged}")
    console.print(f"  Unchanged:         {report.unchanged}")
    console.print(f"  Avg score delta:   {report.avg_score_delta:+.3f}")
    if report.newly_flagged > 0:
        console.print("\n[yellow]Newly flagged runs:[/yellow]")
        for d in report.deltas:
            if d.new_findings_count > 0 and d.original_findings_count == 0:
                console.print(
                    f"  {d.run_id[:8]}  score {d.original_score:.2f}→{d.new_score:.2f}  "
                    f"{d.user_message[:50]}"
                )


# ---------------------------------------------------------------------------
# ab
# ---------------------------------------------------------------------------


@app.command()
def ab(
    old: Path = typer.Argument(..., exists=True, help="Spec A (baseline)"),
    new: Path = typer.Argument(..., exists=True, help="Spec B (candidate)"),
    corpus: Path | None = typer.Option(
        None, "--corpus", exists=True, help="JSONL file with one user message per line"
    ),
    canned: str | None = typer.Option(None, "--canned", help="Fixed mock response for both runs"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Run A/B comparison of two persona specs on the same inputs."""
    from persona_os.ab import ABRunner

    spec_a = _load(old)
    spec_b = _load(new)

    # Build corpus
    messages: list[str] = []
    if corpus:
        for line in corpus.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                # Try JSON first ({"message": "..."})
                try:
                    import json as _json

                    obj = _json.loads(line)
                    messages.append(obj.get("message", obj.get("user", line)))
                except Exception:
                    messages.append(line)
    else:
        messages = ["Hello", "I need help", "This is unacceptable!"]

    adapter = MockAdapter(default=canned or "OK") if canned else None
    runner_ab = ABRunner(spec_a, spec_b, adapter=adapter)
    report = runner_ab.run(messages)

    if json_out:
        _print_json(report.to_dict())
        return

    console.print(
        f"[bold]A/B:[/bold] {report.spec_a_name}@{report.spec_a_version} vs "
        f"{report.spec_b_name}@{report.spec_b_version}"
    )
    console.print(f"  Inputs:          {report.total_inputs}")
    console.print(f"  Avg score delta: {report.avg_score_delta:+.3f}")
    console.print(f"  Avg word delta:  {report.avg_word_delta:+.1f}")
    console.print(f"  B flagged more:  {report.b_flagged_more}")
    console.print(f"  A flagged more:  {report.a_flagged_more}")
    console.print(f"  Same flagging:   {report.same_flagging}")


# ---------------------------------------------------------------------------
# replay
# ---------------------------------------------------------------------------


@app.command()
def replay(
    store: Path = typer.Argument(..., exists=True, help="Artifact store file"),
    run_id: str = typer.Argument(..., help="Run id (or prefix) to replay"),
    persona: Path | None = typer.Option(
        None, "--persona", exists=True, help="New persona spec (default: original)"
    ),
    canned: str | None = typer.Option(
        None, "--canned", help="Mock response (default: reuse original response)"
    ),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Replay a historical run against a new persona spec."""
    s = _open_store(store)

    # Find the run by id or prefix
    run = s.get(run_id)
    if run is None:
        for candidate in s.list():
            if candidate.id.startswith(run_id):
                run = candidate
                break
    if run is None:
        console.print(f"[red]No run with id {run_id!r}[/red]")
        raise typer.Exit(1)

    # Load persona
    if persona:
        spec = _load(persona)
    else:
        # Use original persona from the stored run metadata
        console.print("[dim]No --persona given; using original persona from the stored run.[/dim]")
        console.print("[red]Cannot replay without a persona spec.[/red]")
        raise typer.Exit(1)

    # Replay with mock adapter
    mock_response = canned or run.result.text
    adapter = MockAdapter(default=mock_response)
    runtime = Runtime(spec, adapter)
    result = runtime.step(run.user_message)

    if json_out:
        _print_json(result.to_dict())
        return

    console.print(f"[bold]Replayed[/bold] run {run.id[:8]} with {spec.metadata.name}@{spec.metadata.version}")
    console.print(f"  User:      {run.user_message}")
    console.print(f"  Assistant: {result.text}")
    if result.drift and result.drift.findings:
        console.print(f"  [yellow]Drift findings ({len(result.drift.findings)}):[/yellow]")
        for f in result.drift.findings:
            console.print(f"    - [{f.dimension.value}/{f.severity.value}] {f.message}")
    else:
        console.print("  [green]No drift findings.[/green]")

    # Compare with original
    orig_score = run.result.drift.overall_score if run.result.drift else 0.0
    new_score = result.drift.overall_score if result.drift else 0.0
    if abs(new_score - orig_score) > 0.01:
        console.print(f"  Score delta: {orig_score:.2f} → {new_score:.2f} ({new_score - orig_score:+.2f})")


# ---------------------------------------------------------------------------
# drift-report
# ---------------------------------------------------------------------------


@app.command(name="drift-report")
def drift_report(
    persona: Path = typer.Argument(..., exists=True),
    user: str = typer.Option(..., "--user", help="The user message"),
    assistant: str = typer.Option(..., "--assistant", help="The assistant response to evaluate"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Run drift detection on a (user, assistant) pair against a persona."""
    spec = _load(persona)
    compiled = Compiler().compile(spec)
    detector = DriftDetector()
    report = detector.evaluate(spec, compiled, user, assistant)
    if json_out:
        _print_json(report.to_dict())
    else:
        console.print(f"[bold]Persona:[/bold] {report.persona}@{report.persona_version}")
        console.print(f"[bold]Overall drift score:[/bold] {report.overall_score:.2f}")
        if not report.findings:
            console.print("[green]No findings.[/green]")
        for f in report.findings:
            console.print(f"  - [{f.dimension.value}/{f.severity.value}] {f.message}")


# ---------------------------------------------------------------------------
# runs — query persisted run history
# ---------------------------------------------------------------------------


runs_app = typer.Typer(
    name="runs",
    help="Inspect and query persisted run history.",
    no_args_is_help=True,
)
app.add_typer(runs_app, name="runs")


def _open_store(path: Path):
    from persona_os.history.jsonl_store import JSONLArtifactStore
    from persona_os.history.sqlite_store import SQLiteArtifactStore

    if path.suffix in {".db", ".sqlite", ".sqlite3"}:
        return SQLiteArtifactStore(path)
    return JSONLArtifactStore(path)


@runs_app.command("list")
def runs_list(
    store: Path = typer.Argument(..., help="Path to a JSONL or SQLite store"),
    limit: int = typer.Option(20, "--limit", "-n"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """List recent runs from a store, newest first."""
    s = _open_store(store)
    runs = s.list(limit=limit)
    if json_out:
        _print_json([r.to_dict() for r in runs])
        return
    table = Table(title=f"Runs in {store}")
    table.add_column("id")
    table.add_column("persona")
    table.add_column("ver")
    table.add_column("hash")
    table.add_column("when")
    table.add_column("user message")
    for r in runs:
        table.add_row(
            r.id[:8],
            r.persona_name,
            r.persona_version,
            r.persona_hash[:8],
            r.timestamp.isoformat(timespec="seconds"),
            (r.user_message[:60] + ("…" if len(r.user_message) > 60 else "")),
        )
    console.print(table)


@runs_app.command("show")
def runs_show(
    store: Path = typer.Argument(..., help="Path to a store"),
    run_id: str = typer.Argument(..., help="Run id (or short prefix)"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Show one run by id (prefix match supported)."""
    s = _open_store(store)
    run = s.get(run_id)
    if run is None:
        # Allow prefix lookup
        for candidate in s.list():
            if candidate.id.startswith(run_id):
                run = candidate
                break
    if run is None:
        console.print(f"[red]No run with id {run_id!r} in {store}[/red]")
        raise typer.Exit(code=1)
    if json_out:
        _print_json(run.to_dict())
        return
    console.print(f"[bold]Run[/bold] {run.id}")
    console.print(f"  persona:    {run.persona_name}@{run.persona_version}")
    console.print(f"  hash:       {run.persona_hash}")
    console.print(f"  timestamp:  {run.timestamp.isoformat()}")
    console.print(f"  session:    {run.session_id or '-'}")
    console.print(f"  tags:       {', '.join(run.tags) or '-'}")
    console.print(f"  user:       {run.user_message}")
    console.print(f"  assistant:  {run.result.text}")
    if run.result.drift and run.result.drift.findings:
        console.print(f"  drift findings: {len(run.result.drift.findings)}")
        for f in run.result.drift.findings:
            console.print(f"    - [{f.dimension.value}/{f.severity.value}] {f.message}")
    if run.result.cost_usd is not None:
        console.print(f"  cost_usd:   {run.result.cost_usd}")


@runs_app.command("query")
def runs_query(
    store: Path = typer.Argument(..., help="Path to a store"),
    persona_name: str | None = typer.Option(None, "--persona"),
    persona_version: str | None = typer.Option(None, "--version"),
    session: str | None = typer.Option(None, "--session"),
    tag: str | None = typer.Option(None, "--tag"),
    limit: int = typer.Option(50, "--limit", "-n"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Filter runs by persona, version, session, or tag."""
    from persona_os.history.store import RunQuery

    s = _open_store(store)
    q = RunQuery(
        persona_name=persona_name,
        persona_version=persona_version,
        session_id=session,
        tag=tag,
        limit=limit,
    )
    runs = s.query(q)
    if json_out:
        _print_json([r.to_dict() for r in runs])
        return
    console.print(f"[bold]{len(runs)}[/bold] runs match.")
    for r in runs:
        console.print(
            f"  {r.id[:8]}  {r.persona_name}@{r.persona_version}  "
            f"{r.timestamp.isoformat(timespec='seconds')}  {r.user_message[:60]}"
        )


@runs_app.command("export")
def runs_export(
    store: Path = typer.Argument(..., help="Path to a store"),
    out: Path = typer.Option(..., "--out", help="Output JSONL file"),
) -> None:
    """Export every run from the store as JSONL."""
    s = _open_store(store)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for run in s.list():
            f.write(json.dumps(run.to_dict(), separators=(",", ":")))
            f.write("\n")
            n += 1
    console.print(f"Exported {n} runs to {out}")


if __name__ == "__main__":  # pragma: no cover
    app()
