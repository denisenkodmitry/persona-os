"""Typer CLI entry point.

Every command is also accessible programmatically. The CLI is a thin
adapter over the library — no business logic lives here.
"""
from __future__ import annotations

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


@app.command()
def run(
    persona: Path = typer.Argument(..., exists=True),
    message: str = typer.Argument(..., help="The user message to send"),
    canned: str | None = typer.Option(
        None, "--canned", help="Mock adapter response (for offline testing)"
    ),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Run one turn against a persona using the mock adapter (offline)."""
    spec = _load(persona)
    adapter = MockAdapter(default=canned or "OK")
    runtime = Runtime(spec, adapter)
    result = runtime.step(message)
    if json_out:
        _print_json(result.to_dict())
    else:
        console.print(f"[bold]Assistant:[/bold] {result.text}")
        if result.drift and result.drift.findings:
            console.print(f"[yellow]Drift findings:[/yellow] {len(result.drift.findings)}")
            for f in result.drift.findings:
                console.print(f"  - [{f.dimension.value}/{f.severity.value}] {f.message}")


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


if __name__ == "__main__":  # pragma: no cover
    app()
