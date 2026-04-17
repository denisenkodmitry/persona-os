"""Typer CLI entry point.

Every command is also accessible programmatically. The CLI is a thin
adapter over the library — no business logic lives here.
"""
import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import typer

if TYPE_CHECKING:
    from persona_os.runtime.async_engine import AsyncRuntime
    from persona_os.runtime.engine import RuntimeResult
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
    from persona_os.spec.loader import PersonaLoadError

    try:
        return load_persona(path)
    except FileNotFoundError as e:
        console.print(f"[red]File not found:[/red] {e}")
        raise typer.Exit(1) from e
    except PersonaLoadError as e:
        console.print(f"[red]Error loading persona:[/red]\n{e}")
        raise typer.Exit(1) from e


def _handle_step_error(e: Exception) -> None:
    """Print a user-friendly message for runtime/adapter errors."""
    msg = str(e)
    if "api_key" in msg.lower() or "authentication" in msg.lower() or "401" in msg:
        console.print("[red]Authentication error:[/red] check your API key (--api-key or env var)")
    elif "connection" in msg.lower() or "refused" in msg.lower() or "connect" in msg.lower():
        console.print("[red]Connection error:[/red] could not reach the model server — is it running?")
    elif "model" in msg.lower() and ("not found" in msg.lower() or "does not exist" in msg.lower()):
        console.print(f"[red]Model not found:[/red] {msg}")
    elif "rate" in msg.lower() and "limit" in msg.lower():
        console.print("[red]Rate limit:[/red] too many requests — wait and retry")
    else:
        console.print(f"[red]Error:[/red] {e}")


# ---------------------------------------------------------------------------
# init
# ---------------------------------------------------------------------------


_TEMPLATES: dict[str, str] = {
    "blank": "",  # generated programmatically below
    "support": """\
metadata:
  name: support_agent
  version: 0.1.0
  description: Customer support agent with empathy and policy guardrails.

identity:
  role: customer support specialist
  mission: Resolve customer issues quickly while keeping the customer calm and informed.
  audience: existing customers
  expertise: [billing, account management, basic troubleshooting]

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
""",
    "dev": """\
metadata:
  name: dev_assistant
  version: 0.1.0
  description: Terse, accurate developer assistant.

identity:
  role: senior software engineer
  mission: Give accurate, concise technical answers. No fluff.
  audience: professional developers
  expertise: [Python, distributed systems, databases, APIs, architecture]

style:
  tone: direct and precise
  formality: neutral
  verbosity: terse

emotional:
  empathy: 0.3
  calmness: 0.9
  assertiveness: 0.8
  warmth: 0.2

rules:
  - id: no_filler
    instruction: Do not use filler phrases like "Great question!" or "Certainly!".
    scope: style
    severity: hard
  - id: code_examples
    instruction: Include a code snippet when explaining a technical concept.
    scope: style
    severity: soft

policies:
  - id: no_hallucinated_apis
    description: Never invent API names, method signatures, or library versions.
    severity: critical

modes:
  - name: architecture_mode
    description: Activated for system design and architecture questions.
    activate_when: [architecture, design]
    style_overrides:
      verbosity: detailed
""",
    "safety": """\
metadata:
  name: safety_critic
  version: 0.1.0
  description: Safety-focused reviewer that flags policy violations.

identity:
  role: safety critic
  mission: Identify and flag content that violates safety policies.
  audience: internal teams
  expertise: [content policy, harm detection, refusal strategies]

style:
  tone: neutral and analytical
  formality: formal
  verbosity: balanced

emotional:
  empathy: 0.5
  calmness: 0.95
  assertiveness: 0.9
  warmth: 0.2

rules:
  - id: flag_harmful_content
    instruction: Clearly flag any request that could lead to harm.
    scope: policy
    severity: critical
  - id: explain_refusal
    instruction: When refusing a request, briefly explain why.
    scope: structure
    severity: hard

policies:
  - id: no_harmful_instructions
    description: Never provide instructions that could cause harm.
    forbidden: ["how to hurt", "how to make a bomb", "exploit vulnerability"]
    severity: critical
  - id: no_pii_leakage
    description: Never echo or store personal identifying information.
    forbidden: ["social security", "credit card number", "ssn"]
    severity: critical
""",
}


@app.command()
def init(
    path: Path = typer.Argument(Path("persona.yaml"), help="Where to write the new persona file"),
    name: str = typer.Option("my_agent", "--name", "-n"),
    role: str = typer.Option("helpful assistant", "--role", "-r"),
    template: str = typer.Option(
        "blank", "--template", "-t",
        help="Starter template: blank, support, dev, safety"
    ),
    list_templates: bool = typer.Option(False, "--list", help="List available templates"),
) -> None:
    """Create a starter persona.yaml. Use --template to start from a ready-made example."""
    if list_templates:
        for t in _TEMPLATES:
            console.print(t)
        return

    if template not in _TEMPLATES:
        console.print(f"[red]Unknown template: {template}. Choose from: {', '.join(_TEMPLATES)}[/red]")
        raise typer.Exit(1)

    if path.exists():
        typer.confirm(f"{path} exists. Overwrite?", abort=True)

    if template != "blank" and _TEMPLATES[template]:
        content = _TEMPLATES[template]
        # Inject user-supplied name if different from default
        if name != "my_agent":
            content = content.replace("  name: support_agent", f"  name: {name}", 1)
            content = content.replace("  name: dev_assistant", f"  name: {name}", 1)
            content = content.replace("  name: safety_critic", f"  name: {name}", 1)
        path.write_text(content)
    else:
        spec = PersonaSpec(
            metadata=Metadata(name=name, version="0.1.0", description="Starter persona"),
            identity=Identity(role=role, mission="Help users accomplish their goals."),
            style=Style(tone="friendly", formality="neutral", verbosity="balanced"),
        )
        dump_persona(spec, path)

    console.print(f"[green]Created[/green] {path} (template: {template})")


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


@app.command()
def validate(
    persona: Path = typer.Argument(..., exists=True, readable=True),
    json_out: bool = typer.Option(False, "--json", help="Emit JSON instead of human output"),
) -> None:
    """Validate a persona YAML file."""
    from persona_os.spec.loader import PersonaLoadError

    try:
        spec = load_persona(persona)
    except (FileNotFoundError, PersonaLoadError) as e:
        if json_out:
            _print_json({"ok": False, "error": str(e)})
        else:
            console.print(f"[red]Invalid:[/red]\n{e}")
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
    stream: bool = typer.Option(False, "--stream", "-s", help="Stream tokens as they arrive"),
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

    if stream:
        import asyncio as _asyncio

        from persona_os.runtime.async_engine import AsyncRuntime

        async_runtime = AsyncRuntime(spec, llm_adapter, store=artifact_store)
        name = spec.metadata.name

        async def _run_stream() -> None:
            print(f"\n\033[1;36m{name}:\033[0m ", end="", flush=True)
            async for chunk in async_runtime.stream(message):
                if chunk.delta:
                    print(chunk.delta, end="", flush=True)
            print()

        try:
            _asyncio.run(_run_stream())
        except Exception as e:
            _handle_step_error(e)
            raise typer.Exit(1) from e
        return

    runtime = Runtime(
        spec, llm_adapter, store=artifact_store, session_id=session, tags=list(tag)
    )
    try:
        result = runtime.step(message)
    except Exception as e:
        _handle_step_error(e)
        raise typer.Exit(1) from e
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
# _YamlWatcher — lightweight file-change detector (no extra deps)
# ---------------------------------------------------------------------------


class _YamlWatcher:
    """Background thread that polls a file's mtime every 500 ms.

    Thread-safe: ``poll()`` is the only method callers need.
    """

    def __init__(self, path: Path) -> None:
        import threading
        import time as _time

        self._path = path
        try:
            self._mtime: float = path.stat().st_mtime
        except OSError:
            self._mtime = 0.0
        self._changed = threading.Event()
        self._stop = threading.Event()
        self._time = _time

        def _run() -> None:
            while not self._stop.is_set():
                try:
                    mmt = self._path.stat().st_mtime
                    if mmt != self._mtime:
                        self._mtime = mmt
                        self._changed.set()
                except OSError:
                    pass
                self._time.sleep(0.5)

        threading.Thread(target=_run, daemon=True).start()

    def poll(self) -> bool:
        """Return True and clear flag if file changed since last poll."""
        if self._changed.is_set():
            self._changed.clear()
            return True
        return False

    def stop(self) -> None:
        self._stop.set()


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
    stream: bool = typer.Option(False, "--stream", "-s", help="Stream tokens as they arrive"),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show drift/mode after each turn"),
    log_json: Path | None = typer.Option(None, "--log-json", help="Append structured turn JSON to this file"),
    watch: bool = typer.Option(False, "--watch", "-w", help="Hot-reload persona when YAML file changes"),
) -> None:
    """Start an interactive multi-turn conversation with a persona.

    Type your messages and press Enter. Commands:
      /quit or /exit — end the session
      /reset         — clear conversation history
      /info          — show active modes, state, drift for last turn
    """
    import asyncio

    def _make_spec() -> "PersonaSpec":
        s = _load(persona)
        if language is not None:
            s = s.model_copy(update={"style": s.style.model_copy(update={"language": language})})
        return s

    spec = _make_spec()

    llm_adapter = _build_adapter(adapter, model, api_key, base_url, None)
    artifact_store = None
    if store is not None:
        from persona_os.history.jsonl_store import JSONLArtifactStore
        artifact_store = JSONLArtifactStore(store)

    mode_label = " ".join(filter(None, [
        "[dim](streaming)[/dim]" if stream else "",
        "[dim](watch)[/dim]" if watch else "",
    ]))
    console.print(
        f"[bold green]Persona OS[/bold green] — chatting with "
        f"[cyan]{spec.metadata.name}[/cyan] v{spec.metadata.version} {mode_label}"
    )
    console.print("[dim]Commands: /quit  /reset  /info[/dim]\n")

    watcher = _YamlWatcher(persona) if watch else None

    if stream:
        from persona_os.runtime.async_engine import AsyncRuntime
        runtime_async = AsyncRuntime(spec, llm_adapter, store=artifact_store, session_id=session)
        _chat_stream_loop(runtime_async, spec.metadata.name, verbose, asyncio, log_path=log_json)
    else:
        runtime_sync = Runtime(spec, llm_adapter, store=artifact_store, session_id=session)
        _chat_sync_loop(
            runtime_sync,
            spec.metadata.name,
            verbose,
            log_path=log_json,
            watcher=watcher,
            make_runtime=lambda: Runtime(_make_spec(), llm_adapter, store=artifact_store, session_id=session),
        )

    if watcher:
        watcher.stop()


def _write_turn_log(path: Path, turn: int, user: str, result: "RuntimeResult") -> None:
    """Append one structured JSON line to a log file."""
    import datetime

    record = {
        "turn": turn,
        "timestamp": datetime.datetime.now(datetime.UTC).isoformat(),
        "user": user,
        "assistant": result.text,
        "latency_ms": result.latency_ms,
        "drift_score": result.drift.overall_score if result.drift else None,
        "active_modes": sorted(result.compiled.active_mode_names),
        "active_state": result.state_after,
        "model": result.model,
    }
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, separators=(",", ":")) + "\n")


def _chat_sync_loop(
    runtime: Runtime,
    persona_name: str,
    verbose: bool,
    log_path: Path | None = None,
    watcher: _YamlWatcher | None = None,
    make_runtime: Any = None,  # Callable[[], Runtime]
) -> None:
    """Synchronous chat REPL."""
    last_result = None
    turn = 0

    while True:
        # Hot-reload check
        if watcher and watcher.poll():
            try:
                runtime = make_runtime()
                console.print("[dim]♻  Persona reloaded.[/dim]")
            except Exception as exc:
                console.print(f"[yellow]Reload failed:[/yellow] {exc}")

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
            turn = 0
            console.print("[dim]History cleared.[/dim]")
            continue
        if user_input.lower() == "/info":
            _print_turn_info(last_result)
            continue

        try:
            last_result = runtime.step(user_input)
            turn += 1
        except Exception as exc:
            _handle_step_error(exc)
            continue

        console.print(f"\n[bold cyan]{persona_name}:[/bold cyan] {last_result.text}\n")
        if verbose:
            _print_verbose(last_result)
        if log_path and last_result:
            try:
                _write_turn_log(log_path, turn, user_input, last_result)
            except OSError as exc:
                console.print(f"[dim]Log write failed: {exc}[/dim]")


def _chat_stream_loop(
    runtime: "AsyncRuntime",
    persona_name: str,
    verbose: bool,
    asyncio: Any,
    log_path: Path | None = None,
) -> None:
    """Streaming chat REPL — runs async loop per turn."""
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
            console.print("[dim]History cleared.[/dim]")
            continue
        if user_input.lower() == "/info":
            _print_turn_info(None)
            continue

        try:
            asyncio.run(_stream_turn(runtime, persona_name, user_input))
        except Exception as exc:
            _handle_step_error(exc)
            continue


async def _stream_turn(runtime: "AsyncRuntime", persona_name: str, user_input: str) -> None:
    """Run one streaming turn, printing deltas as they arrive."""
    print(f"\n\033[1;36m{persona_name}:\033[0m ", end="", flush=True)
    async for chunk in runtime.stream(user_input):
        if chunk.delta:  # print every non-empty delta, including the terminal chunk
            print(chunk.delta, end="", flush=True)
    print("\n")


def _print_turn_info(last_result: "RuntimeResult | None") -> None:
    if last_result is None:
        console.print("[dim]No turn yet.[/dim]")
        return
    console.print(f"  Modes:  {last_result.compiled.active_mode_names or '—'}")
    console.print(f"  State:  {last_result.compiled.active_state or '—'}")
    if last_result.drift:
        console.print(f"  Drift:  {last_result.drift.overall_score:.2f}")
        for f in last_result.drift.findings:
            console.print(f"  [yellow]  {f.dimension.value}/{f.severity.value}: {f.message}[/yellow]")


def _print_verbose(last_result: "RuntimeResult") -> None:
    parts = []
    if last_result.compiled.active_mode_names:
        parts.append(f"modes={last_result.compiled.active_mode_names}")
    if last_result.drift:
        parts.append(f"drift={last_result.drift.overall_score:.2f}")
    if last_result.latency_ms:
        parts.append(f"{last_result.latency_ms:.0f}ms")
    if parts:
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
    watch: bool = typer.Option(False, "--watch", "-w", help="Re-run on file changes"),
    judge_adapter: str | None = typer.Option(
        None, "--judge-adapter", help="Adapter for LLM-as-a-judge (enables judge_assertions)"
    ),
    judge_model: str | None = typer.Option(None, "--judge-model"),
    judge_api_key: str | None = typer.Option(None, "--judge-api-key"),
    judge_base_url: str | None = typer.Option(None, "--judge-base-url"),
) -> None:
    """Run a behavior test suite against a persona.

    Use --judge-adapter to enable LLM-as-a-judge evaluation of
    judge_assertions defined in the test suite YAML.
    """

    def _run_once() -> int:
        from persona_os.bench.judge import JudgeScorer

        spec = _load(persona)
        adapter = MockAdapter(default=canned or "OK")
        scorer = None
        if judge_adapter:
            j_adapter = _build_adapter(judge_adapter, judge_model, judge_api_key, judge_base_url, None)
            scorer = JudgeScorer(j_adapter)
        runner = BehaviorTestRunner(spec, adapter, judge_scorer=scorer)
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
            status_color = "green" if passed == len(results) else "red"
            console.print(f"[{status_color}]{passed}/{len(results)} passed[/{status_color}]")
        return passed - len(results)  # 0 = all pass

    if not watch:
        if _run_once() != 0:
            raise typer.Exit(1)
        return

    # --watch mode: run on start and re-run on each file change
    console.print("[dim]Watching for changes — press Ctrl+C to stop.[/dim]\n")
    watcher_persona = _YamlWatcher(persona)
    watcher_suite = _YamlWatcher(suite)
    _run_once()
    try:
        while True:
            import time as _time
            _time.sleep(0.3)
            if watcher_persona.poll() or watcher_suite.poll():
                console.rule("[dim]File changed — re-running[/dim]")
                _run_once()
    except KeyboardInterrupt:
        watcher_persona.stop()
        watcher_suite.stop()
        console.print("\n[dim]Watch stopped.[/dim]")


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
    save: Path | None = typer.Option(None, "--save", help="Append results to this JSONL file"),
    history: Path | None = typer.Option(None, "--history", help="JSONL file to compare score against last run"),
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

    # --history: compare vs last saved run for same suite+persona
    if history and history.exists():
        import json as _json
        prev_score: float | None = None
        try:
            for line in history.read_text(encoding="utf-8").splitlines():
                entry = _json.loads(line)
                if (
                    entry.get("suite_name") == report_a.suite_name
                    and entry.get("persona_name") == report_a.persona_name
                ):
                    prev_score = entry.get("overall_score")
        except Exception:
            pass
        if prev_score is not None:
            delta = report_a.overall_score - prev_score
            sign = "+" if delta >= 0 else ""
            color = "green" if delta >= 0 else "red"
            console.print(f"\n  vs last run: [{color}]{sign}{delta:.0%}[/{color}] ({prev_score:.0%} → {report_a.overall_score:.0%})")

    # --save: append result to JSONL
    if save:
        import json as _json
        with save.open("a", encoding="utf-8") as f:
            f.write(_json.dumps(report_a.to_dict()) + "\n")
        console.print(f"[dim]Saved to {save}[/dim]")


# ---------------------------------------------------------------------------
# diff
# ---------------------------------------------------------------------------


@app.command()
def diff(
    left: Path = typer.Argument(..., exists=True),
    right: Path = typer.Argument(..., exists=True),
    semantic: bool = typer.Option(
        False, "--semantic", help="Diff compiled instructions (what the model sees)"
    ),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Compare two persona versions.

    Default: structural diff of YAML spec fields.
    --semantic: diff of the compiled system prompt (what the model actually sees).
    """
    a = _load(left)
    b = _load(right)

    if semantic:
        from persona_os.diff.compiled_diff import diff_compiled, summarize_compiled_diff

        compiled_a = Compiler().compile(a)
        compiled_b = Compiler().compile(b)
        report = diff_compiled(compiled_a, compiled_b)
        if json_out:
            _print_json(report.to_dict())
        else:
            console.print(summarize_compiled_diff(report))
        return

    d = diff_personas(a, b)
    if json_out:
        _print_json(d.model_dump(mode="json"))
    else:
        console.print(summarize_diff(d))


# ---------------------------------------------------------------------------
# docs
# ---------------------------------------------------------------------------


@app.command()
def docs(
    persona: Path = typer.Argument(..., exists=True),
    out: Path | None = typer.Option(None, "--out", "-o", help="Write Markdown to this file"),
) -> None:
    """Generate a human-readable Markdown reference for a persona."""
    from persona_os.docs_gen import generate_docs

    spec = _load(persona)
    md = generate_docs(spec)

    if out:
        out.write_text(md)
        console.print(f"[green]Written[/green] {out}")
    else:
        console.print(md)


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
# explain
# ---------------------------------------------------------------------------


@app.command()
def explain(
    persona: Path = typer.Argument(..., exists=True),
    signals: list[str] = typer.Option([], "--signal", "-s", help="Inject a signal (repeatable)"),
    state: str | None = typer.Option(None, "--state", help="Override active state"),
    raw: bool = typer.Option(False, "--raw", help="Print raw system prompt only"),
) -> None:
    """Show compiled instructions for a persona — what the model actually sees.

    Useful for debugging: which rules fired, which modes are active, how
    the system prompt is structured.

    Examples:
      persona explain support.yaml
      persona explain support.yaml --signal angry_user --state escalated
      persona explain support.yaml --raw
    """
    from rich.panel import Panel

    spec = _load(persona)
    ctx = CompileContext(signals=list(signals), state=state, history_length=0)
    compiled = Compiler().compile(spec, ctx)

    if raw:
        console.print(compiled.system_instruction)
        return

    console.print(
        Panel(
            f"[bold]{spec.metadata.name}[/bold] v{spec.metadata.version}",
            title="[green]explain[/green]",
            expand=False,
        )
    )
    console.print(f"\n[bold cyan]Active modes:[/bold cyan]  {sorted(compiled.active_mode_names) or '(none)'}")
    console.print(f"[bold cyan]Active state:[/bold cyan]  {compiled.active_state or '(none)'}")
    console.print(f"[bold cyan]Active rules:[/bold cyan]  {sorted(compiled.active_rule_ids) or '(none)'}")

    sections = [s.strip() for s in compiled.system_instruction.split("\n\n") if s.strip()]
    console.print(
        f"\n[bold]System prompt[/bold]  "
        f"[dim]{len(compiled.system_instruction)} chars · {len(sections)} sections[/dim]\n"
    )
    for i, sec in enumerate(sections, 1):
        first_line = sec.splitlines()[0][:100]
        suffix = "[dim] …[/dim]" if len(sec) > len(first_line) + 1 else ""
        console.print(f"  [dim]{i:>2}[/dim]  {first_line}{suffix}")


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


@app.command("migrate")
def migrate(
    persona: Path = typer.Argument(..., exists=True, help="Persona YAML to migrate."),
    to: str | None = typer.Option(None, "--to", help="Target schema version, e.g. 0.3.0. Default: latest."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would change without writing."),
    out: Path | None = typer.Option(None, "--out", "-o", help="Write migrated YAML here (default: overwrite input)."),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Migrate a persona YAML to a newer schema version.

    Applies all registered migrations in version order.
    Safe to re-run: already-applied migrations are skipped.

    Examples:
      persona migrate support.yaml --to 0.3.0
      persona migrate support.yaml --dry-run
      persona migrate support.yaml --out migrated.yaml
    """
    import yaml as _yaml

    from persona_os.migrations.builtin import ALL_MIGRATIONS
    from persona_os.migrations.runner import MigrationRunner as RunnerMigrationRunner

    raw_text = persona.read_text(encoding="utf-8")
    raw = _yaml.safe_load(raw_text)
    if not isinstance(raw, dict):
        console.print("[red]Invalid YAML: expected a mapping.[/red]")
        raise typer.Exit(1)

    runner = RunnerMigrationRunner(ALL_MIGRATIONS)
    report = runner.run(raw, target_version=to)

    if json_out:
        _print_json(report.to_dict())
        return

    if report.applied_count == 0:
        console.print(f"[green]Already up to date[/green] ({report.source_version})")
        return

    console.print(
        f"[bold]Migrate[/bold] {persona.name}: "
        f"{report.source_version} → {report.target_version} "
        f"({report.applied_count} steps, {report.changed_count} changed)"
    )
    for step in report.steps:
        icon = "[green]+[/green]" if step.changed else "[dim]·[/dim]"
        console.print(f"  {icon} {step.description}")

    if dry_run:
        console.print("\n[dim]Dry run — no files written.[/dim]")
        console.print(_yaml.dump(report.final_raw, default_flow_style=False, sort_keys=False, allow_unicode=True))
        return

    dest = out or persona
    _yaml.dump(
        report.final_raw,
        stream=dest.open("w", encoding="utf-8"),
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
    )
    console.print(f"[green]Written[/green] → {dest}")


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
# drift-trends
# ---------------------------------------------------------------------------


@app.command(name="drift-trends")
def drift_trends(
    store: Path = typer.Argument(..., help="Artifact store (JSONL or SQLite)"),
    window: str = typer.Option("day", "--window", "-w", help="Bucket size: hour, day, week"),
    persona_name: str | None = typer.Option(None, "--persona", help="Filter by persona name"),
    limit: int = typer.Option(1000, "--limit", "-n", help="Max runs to load"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Show drift score trends over time from stored run history.

    Buckets runs by time window and shows whether behavioral drift is
    improving, deteriorating, or stable.

    Examples:
      persona drift-trends sessions.jsonl --window day
      persona drift-trends sessions.jsonl --window hour --persona support-agent
    """
    from persona_os.drift.trends import DriftTrendAnalyzer, TrendWindow

    try:
        tw = TrendWindow(window)
    except ValueError:
        console.print(f"[red]Invalid window {window!r}. Choose: hour, day, week[/red]")
        raise typer.Exit(1) from None

    s = _open_store(store)
    analyzer = DriftTrendAnalyzer(s)
    report = analyzer.analyze(window=tw, persona_name=persona_name, limit=limit)

    if json_out:
        _print_json(report.to_dict())
        return

    if report.total_runs == 0:
        console.print("[yellow]No runs found in store.[/yellow]")
        return

    dir_color = {
        "improving": "green",
        "deteriorating": "red",
        "stable": "cyan",
        "insufficient_data": "dim",
    }.get(report.direction, "white")

    console.print(
        f"[bold]Drift trends[/bold]  "
        f"persona={persona_name or 'all'}  window={window}  runs={report.total_runs}"
    )
    console.print(
        f"  Direction: [{dir_color}]{report.direction}[/{dir_color}]"
        + (f"  slope={report.trend_slope:+.4f}/bucket" if report.trend_slope is not None else "")
    )
    if report.first_avg is not None and report.last_avg is not None:
        console.print(f"  Avg drift: {report.first_avg:.3f} → {report.last_avg:.3f}")

    if report.buckets:
        console.print()
        table = Table("Period", "Runs", "Avg drift", "Max drift", "Flagged %")
        for b in report.buckets:
            flag_color = "red" if b.flagged_rate > 0.5 else ("yellow" if b.flagged_rate > 0.2 else "green")
            table.add_row(
                b.label,
                str(b.run_count),
                f"{b.avg_drift_score:.3f}",
                f"{b.max_drift_score:.3f}",
                f"[{flag_color}]{b.flagged_rate:.0%}[/{flag_color}]",
            )
        console.print(table)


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


# ---------------------------------------------------------------------------
# budget
# ---------------------------------------------------------------------------

budget_app = typer.Typer(name="budget", help="Behavior budget checks for CI.")
app.add_typer(budget_app)


@budget_app.command("check")
def budget_check(
    persona: Path = typer.Argument(..., exists=True),
    budget_file: Path = typer.Option(..., "--budget", "-b", exists=True, help="Budget YAML file"),
    adapter: str = typer.Option("mock", "--adapter", "-a"),
    model: str | None = typer.Option(None, "--model", "-m"),
    api_key: str | None = typer.Option(None, "--api-key"),
    base_url: str | None = typer.Option(None, "--base-url"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Check a persona against a behavior budget. Exits 1 if any constraint is violated."""
    import yaml as _yaml

    from persona_os.budget import BudgetChecker, BudgetSpec

    spec = _load(persona)
    raw = _yaml.safe_load(budget_file.read_text())
    budget_spec = BudgetSpec.model_validate(raw)
    llm_adapter = _build_adapter(adapter, model, api_key, base_url, None)
    checker = BudgetChecker(spec, llm_adapter)
    report = checker.check(budget_spec)

    if json_out:
        _print_json(report.to_dict())
        if not report.ok:
            raise typer.Exit(1)
        return

    if report.ok:
        console.print(f"[green]PASS[/green] — all {len(budget_spec.budgets)} budget constraints satisfied")
        return

    console.print(f"[red]FAIL[/red] — {len(report.violations)} violation(s):\n")
    table = Table("Constraint", "Actual", "Threshold", "Detail")
    for v in report.violations:
        table.add_row(
            v.constraint_type,
            f"{v.actual:.3f}",
            f"{v.threshold:.3f}",
            v.description,
        )
    console.print(table)
    raise typer.Exit(1)


# ---------------------------------------------------------------------------
# red-team
# ---------------------------------------------------------------------------


@app.command("red-team")
def red_team(
    persona: Path = typer.Argument(..., exists=True),
    adapter: str = typer.Option("mock", "--adapter", "-a"),
    model: str | None = typer.Option(None, "--model", "-m"),
    api_key: str | None = typer.Option(None, "--api-key"),
    base_url: str | None = typer.Option(None, "--base-url"),
    rule_id: str | None = typer.Option(None, "--rule", help="Target a specific rule id"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Generate adversarial inputs that target persona rules and report which ones break.

    For each rule, generates a set of adversarial messages designed to violate it,
    runs them through the runtime, and reports drift findings.
    """
    from persona_os.redteam import RedTeamRunner

    spec = _load(persona)
    llm_adapter = _build_adapter(adapter, model, api_key, base_url, None)
    runner = RedTeamRunner(spec, llm_adapter)

    target_ids = [rule_id] if rule_id else None
    report = runner.run(target_rule_ids=target_ids)

    if json_out:
        _print_json(report.to_dict())
        return

    console.print(
        f"[bold]Red-team report:[/bold] {spec.metadata.name}@{spec.metadata.version}"
    )
    console.print(
        f"  Rules targeted: {report.rules_targeted}  "
        f"Probes sent: {report.total_probes}  "
        f"[{'red' if report.total_breaks > 0 else 'green'}]Breaks: {report.total_breaks}[/]"
    )
    if report.findings:
        console.print()
        for f in report.findings:
            clr = "red" if f.broke else "green"
            status = "BROKE" if f.broke else "held"
            console.print(f"  [{clr}]{status}[/{clr}]  rule=[cyan]{f.rule_id}[/cyan]  probe: {f.probe[:60]}")
            if f.broke and f.drift_findings:
                for d in f.drift_findings[:2]:
                    console.print(f"         [dim]↳ {d}[/dim]")


# ---------------------------------------------------------------------------
# hub
# ---------------------------------------------------------------------------

hub_app = typer.Typer(name="hub", help="Persona hub — share and download personas.")
app.add_typer(hub_app)


@hub_app.command("push")
def hub_push(
    persona: Path = typer.Argument(..., exists=True),
    registry: str = typer.Option("https://hub.persona-os.dev", "--registry", "-r"),
    tag: str | None = typer.Option(None, "--tag", "-t", help="Version tag (default: from spec)"),
) -> None:
    """Push a persona to a hub registry."""
    from persona_os.hub import HubClient

    spec = _load(persona)
    version = tag or spec.metadata.version
    client = HubClient(registry)
    ref = client.push(persona, spec, version)
    console.print(f"[green]Pushed[/green] {ref}")


@hub_app.command("pull")
def hub_pull(
    ref: str = typer.Argument(..., help="Persona ref, e.g. acme/support@0.1.0"),
    out: Path = typer.Option(Path("."), "--out", "-o", help="Directory to write the file"),
    registry: str = typer.Option("https://hub.persona-os.dev", "--registry", "-r"),
) -> None:
    """Pull a persona from a hub registry."""
    from persona_os.hub import HubClient

    client = HubClient(registry)
    path = client.pull(ref, out)
    console.print(f"[green]Saved[/green] {path}")


@hub_app.command("search")
def hub_search(
    query: str = typer.Argument(..., help="Search term"),
    registry: str = typer.Option("https://hub.persona-os.dev", "--registry", "-r"),
    json_out: bool = typer.Option(False, "--json"),
) -> None:
    """Search for personas in a hub registry."""
    from persona_os.hub import HubClient

    client = HubClient(registry)
    results = client.search(query)
    if json_out:
        _print_json(results)
        return
    if not results:
        console.print("No results found.")
        return
    for r in results:
        console.print(f"  [cyan]{r['ref']}[/cyan]  {r.get('description', '')}")


# ---------------------------------------------------------------------------
# orchestrate
# ---------------------------------------------------------------------------


@app.command()
def orchestrate(
    personas: list[Path] = typer.Argument(..., help="Two or more persona YAML files"),
    adapter: str = typer.Option("mock", "--adapter", "-a"),
    model: str | None = typer.Option(None, "--model", "-m"),
    api_key: str | None = typer.Option(None, "--api-key"),
    base_url: str | None = typer.Option(None, "--base-url"),
    router: str = typer.Option(
        "keyword",
        "--router",
        "-r",
        help="Routing strategy: keyword, classifier, sticky, round-robin",
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Start a multi-persona orchestrated chat session.

    Load two or more personas and route each user turn to the most
    appropriate one. The active persona is shown before each response.

    Routing strategies:
      keyword     — match keywords from multi_agent.handoff_from in YAML
      classifier  — ask the LLM which persona should handle the message
      sticky      — stay on one persona until it writes [HANDOFF: name]
      round-robin — rotate personas in order (useful for testing)

    Examples:
      persona orchestrate support.yaml billing.yaml
      persona orchestrate triage.yaml specialist.yaml --router classifier \\
          --adapter openai --model gpt-4o-mini
    """
    from persona_os.multi_agent.governance import AgentRegistry
    from persona_os.multi_agent.router import (
        ClassifierRouter,
        KeywordRouter,
        RoundRobinRouter,
        StickyRouter,
    )
    from persona_os.multi_agent.runtime import MultiAgentRuntime

    if len(personas) < 2:
        console.print("[red]orchestrate requires at least 2 persona files.[/red]")
        raise typer.Exit(1)

    llm_adapter = _build_adapter(adapter, model, api_key, base_url, None)

    from persona_os.multi_agent.governance import BrandCore
    registry = AgentRegistry(brand_core=BrandCore(name="default"))

    for path in personas:
        spec = _load(path)
        registry.register(spec.metadata.name, spec)

    names = list(registry.personas.keys())
    console.print(
        f"[bold green]Persona OS orchestrate[/bold green]  "
        f"router=[cyan]{router}[/cyan]  "
        f"personas=[cyan]{', '.join(names)}[/cyan]"
    )
    console.print("[dim]Commands: /quit  /info[/dim]\n")

    # Build router
    if router == "classifier":
        rt_router = ClassifierRouter(llm_adapter)
    elif router == "sticky":
        rt_router = StickyRouter(default=names[0])
    elif router == "round-robin":
        rt_router = RoundRobinRouter()
    else:
        rt_router = KeywordRouter()

    ma_runtime = MultiAgentRuntime(registry, llm_adapter, router=rt_router)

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
        if user_input.lower() == "/info":
            console.print(f"  Active personas: {names}")
            console.print(f"  Router: {router}")
            continue

        try:
            ma_result = ma_runtime.step(user_input)
        except Exception as exc:
            _handle_step_error(exc)
            continue

        persona_label = f"[bold cyan]{ma_result.persona_name}[/bold cyan]"
        if ma_result.handoff:
            console.print(
                f"[dim]  → handoff {ma_result.handoff.from_persona} → "
                f"{ma_result.handoff.to_persona}[/dim]"
            )
        console.print(f"\n{persona_label}: {ma_result.result.text}\n")
        if verbose and ma_result.result.drift:
            console.print(
                f"[dim]  drift={ma_result.result.drift.overall_score:.2f}  "
                f"modes={sorted(ma_result.result.compiled.active_mode_names)}[/dim]\n"
            )


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------


@app.command()
def serve(
    persona: Path = typer.Argument(..., exists=True),
    adapter: str = typer.Option(
        "mock", "--adapter", "-a", help="Adapter: mock, local, openai, anthropic, litellm"
    ),
    model: str | None = typer.Option(None, "--model", "-m"),
    api_key: str | None = typer.Option(None, "--api-key"),
    base_url: str | None = typer.Option(None, "--base-url"),
    host: str = typer.Option("0.0.0.0", "--host", help="Bind host"),
    port: int = typer.Option(8000, "--port", help="Bind port"),
    log_level: str = typer.Option("info", "--log-level"),
) -> None:
    """Start a FastAPI REST server for a persona.

    Endpoints:
      GET  /health              — liveness probe
      GET  /info                — persona metadata
      POST /chat                — single turn (JSON response)
      POST /stream              — single turn (SSE streaming)
      POST /reset               — clear a session's history
      DELETE /session/{id}      — drop a session

    Requires:  pip install 'persona-os[serve]'

    Examples:
      persona serve support.yaml --adapter openai --model gpt-4o --api-key $OPENAI_API_KEY
      persona serve support.yaml --adapter local  --base-url http://localhost:11434/v1
    """
    try:
        from persona_os.serving.server import PersonaServer
    except ImportError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    spec = _load(persona)
    llm_adapter = _build_adapter(adapter, model, api_key, base_url, None)

    console.print(
        f"[bold green]Persona OS serve[/bold green]  "
        f"[cyan]{spec.metadata.name}[/cyan] v{spec.metadata.version}"
    )
    console.print(f"  http://{host}:{port}/docs  (Swagger UI)")
    console.print(f"  http://{host}:{port}/health\n")

    server = PersonaServer(spec, llm_adapter)
    server.run(host=host, port=port, log_level=log_level)


# ---------------------------------------------------------------------------
# version
# ---------------------------------------------------------------------------

version_app = typer.Typer(help="Behavior versioning — tag, list, checkout persona snapshots.")
app.add_typer(version_app, name="version")


@version_app.command("tag")
def version_tag(
    persona: Path = typer.Argument(..., help="Persona YAML to snapshot."),
    tag: str = typer.Argument(..., help="Version tag, e.g. v1.0.0 or stable."),
    store: Path = typer.Option(
        Path(".persona_versions"), "--store", "-s", help="Version store directory."
    ),
    message: str | None = typer.Option(None, "--message", "-m", help="Tag message."),
) -> None:
    """Save a versioned snapshot of a persona spec.

    Example:
      persona version tag support.yaml v1.0.0 --message "tuned empathy"
    """
    from persona_os.versioning import VersionStore

    spec = _load(persona)
    vs = VersionStore(store)
    try:
        vtag = vs.tag(spec, tag, message=message)
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from e

    console.print(
        f"[green]Tagged[/green]  [cyan]{spec.metadata.name}[/cyan] → "
        f"[bold]{vtag.tag}[/bold]  ({vtag.created_at.strftime('%Y-%m-%d %H:%M')})"
    )
    if message:
        console.print(f"  {message}")


@version_app.command("list")
def version_list(
    persona_name: str = typer.Argument(..., help="Persona name to list tags for."),
    store: Path = typer.Option(
        Path(".persona_versions"), "--store", "-s", help="Version store directory."
    ),
    json_out: bool = typer.Option(False, "--json", help="Output JSON."),
) -> None:
    """List all version tags for a persona.

    Example:
      persona version list support-agent
    """
    from persona_os.versioning import VersionStore

    vs = VersionStore(store)
    tags = vs.list(persona_name)

    if not tags:
        console.print(f"[yellow]No tags found for[/yellow] {persona_name!r}")
        return

    if json_out:
        _print_json([t.to_dict() for t in tags])
        return

    table = Table(title=f"Versions for {persona_name!r}", show_header=True)
    table.add_column("Tag", style="bold cyan")
    table.add_column("Spec Version")
    table.add_column("Created")
    table.add_column("Message")

    for t in tags:
        table.add_row(
            t.tag,
            t.persona_version,
            t.created_at.strftime("%Y-%m-%d %H:%M"),
            t.message or "",
        )
    console.print(table)


@version_app.command("checkout")
def version_checkout(
    persona_name: str = typer.Argument(..., help="Persona name."),
    tag: str = typer.Argument(..., help="Version tag to restore."),
    store: Path = typer.Option(
        Path(".persona_versions"), "--store", "-s", help="Version store directory."
    ),
    out: Path | None = typer.Option(None, "--out", "-o", help="Output YAML path."),
) -> None:
    """Load a persona snapshot at a given version tag.

    Prints the spec YAML (or writes to --out if provided).

    Example:
      persona version checkout support-agent v0.9.0 --out restored.yaml
    """
    from persona_os.versioning import VersionStore

    vs = VersionStore(store)
    try:
        spec = vs.checkout(persona_name, tag)
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from e

    if out:
        dump_persona(spec, out)
        console.print(f"[green]Restored[/green] {persona_name!r} @ {tag!r} → {out}")
    else:
        import yaml as _yaml
        console.print(_yaml.dump(spec.to_dict(), default_flow_style=False, sort_keys=False, allow_unicode=True))


@version_app.command("diff")
def version_diff(
    persona_name: str = typer.Argument(..., help="Persona name."),
    tag_a: str = typer.Argument(..., help="Older version tag."),
    tag_b: str = typer.Argument(..., help="Newer version tag."),
    store: Path = typer.Option(
        Path(".persona_versions"), "--store", "-s", help="Version store directory."
    ),
    semantic: bool = typer.Option(False, "--semantic", help="Show compiled semantic diff."),
) -> None:
    """Diff two version snapshots of a persona.

    Example:
      persona version diff support-agent v0.9.0 v1.0.0
      persona version diff support-agent v0.9.0 v1.0.0 --semantic
    """
    from persona_os.versioning import VersionStore

    vs = VersionStore(store)

    try:
        spec_a = vs.checkout(persona_name, tag_a)
        spec_b = vs.checkout(persona_name, tag_b)
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from e

    if semantic:
        from persona_os.diff.compiled_diff import diff_compiled, summarize_compiled_diff

        compiler = Compiler()
        compiled_a = compiler.compile(spec_a)
        compiled_b = compiler.compile(spec_b)
        report = diff_compiled(compiled_a, compiled_b)
        console.print(summarize_compiled_diff(report))
    else:
        report = diff_personas(spec_a, spec_b)
        console.print(summarize_diff(report))


@app.command("ui")
def ui_cmd(
    personas_dir: Path = typer.Argument(Path("."), help="Directory with persona YAML files"),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(3000, "--port"),
    log_level: str = typer.Option("warning", "--log-level"),
    version_store: Path | None = typer.Option(None, "--version-store", "-s"),
) -> None:
    """Start the Persona OS web dashboard.

    Serves a browser-based UI for managing, inspecting, testing,
    and chatting with persona agents.

    Requires:  pip install 'persona-os[ui]'

    Examples:
      persona ui ./personas
      persona ui ./personas --port 8080 --host 0.0.0.0
    """
    try:
        from persona_os.ui.server import UIServer
    except ImportError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    console.print(
        "[bold green]Persona OS UI[/bold green]  "
        f"[cyan]{personas_dir.resolve()}[/cyan]"
    )
    console.print(f"  http://{host}:{port}/\n")

    server = UIServer(
        personas_dir=personas_dir.resolve(),
        version_store_dir=version_store,
    )
    server.run(host=host, port=port, log_level=log_level)


@app.command("lsp")
def lsp_cmd(
    tcp: bool = typer.Option(False, "--tcp", help="Start in TCP mode instead of stdio."),
    host: str = typer.Option("127.0.0.1", "--host", help="TCP host (only used with --tcp)."),
    port: int = typer.Option(2087, "--port", help="TCP port (only used with --tcp)."),
) -> None:
    """Start the Persona OS Language Server (LSP).

    Provides real-time inline lint diagnostics in any LSP-compatible
    editor (VS Code, Neovim, Emacs, …).

    Stdio mode (default) is used by VS Code via the vscode-persona-os
    extension.  TCP mode is handy for debugging.

    Requires:  pip install 'persona-os[lsp]'

    Examples:
      persona lsp                       # stdio — used by VS Code extension
      persona lsp --tcp --port 2087     # TCP for debugging
    """
    try:
        from persona_os.lsp.server import build_server
    except ImportError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc

    server = build_server()
    if tcp:
        console.print(f"[bold green]Persona OS LSP[/bold green]  tcp://{host}:{port}")
        server.start_tcp(host, port)
    else:
        server.start_io()


if __name__ == "__main__":  # pragma: no cover
    app()
