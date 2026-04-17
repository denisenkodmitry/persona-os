"""Persona OS Web Dashboard — UIServer.

Serves a multi-persona management dashboard via FastAPI + Jinja2 templates.
Provides both HTML pages and JSON API routes consumed by Alpine.js.

Requires extras:  pip install 'persona-os[ui]'
"""
from __future__ import annotations

import json
import uuid
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

from persona_os.adapters.base import ModelAdapter
from persona_os.adapters.mock import MockAdapter
from persona_os.runtime.async_engine import AsyncRuntime
from persona_os.runtime.engine import RuntimeConfig
from persona_os.spec.loader import load_persona
from persona_os.spec.models import PersonaSpec

# Imported at module level so FastAPI can resolve "Request" string annotations
# inside build() closures when `from __future__ import annotations` is active.
try:
    from starlette.requests import Request
except ImportError:
    pass

_MISSING_MSG = (
    "persona ui requires extra dependencies.\n"
    "Install with:  pip install 'persona-os[ui]'"
)


def _require_deps() -> None:
    try:
        import fastapi  # noqa: F401
        import jinja2  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError as exc:
        raise ImportError(_MISSING_MSG) from exc


# ---------------------------------------------------------------------------
# Request/response helpers (defined at module level for FastAPI introspection)
# ---------------------------------------------------------------------------

try:
    from pydantic import BaseModel as _Base

    class _CompileRequest(_Base):
        signals: list[str] = []
        state: str | None = None

    class _ChatRequest(_Base):
        message: str
        session_id: str | None = None
        # LLM config — optional, overrides the server-level adapter
        adapter: str | None = None       # "mock" | "local" | "openai" | "anthropic" | "litellm"
        model: str | None = None
        api_key: str | None = None
        base_url: str | None = None

    class _DiffRequest(_Base):
        persona_a: str
        persona_b: str
        semantic: bool = False

    class _TagRequest(_Base):
        tag: str
        message: str | None = None

    class _LLMConfig(_Base):
        adapter: str | None = None    # "mock" | "local" | "openai" | "anthropic" | "litellm"
        model: str | None = None
        api_key: str | None = None
        base_url: str | None = None

    class _RedTeamRequest(_LLMConfig):
        break_threshold: float = 0.1

    class _ExtractRequest(_Base):
        transcript: str

    class _ABRequest(_LLMConfig):
        persona_a: str
        persona_b: str
        corpus: list[str]
        canned_responses: list[str] = []

    class _BenchRequest(_Base):
        persona_name: str
        suite: str
        adapter: str | None = None
        model: str | None = None
        api_key: str | None = None
        base_url: str | None = None

    class _CreatePersonaRequest(_Base):
        yaml_content: str

    class _CreateSuiteRequest(_Base):
        yaml_content: str
        suite_name: str  # filename (without .yaml)

except ImportError:
    pass  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# UIServer
# ---------------------------------------------------------------------------


class UIServer:
    """Web dashboard for Persona OS.

    Scans ``personas_dir`` for ``*.yaml`` files and serves a management UI.

    Args:
        personas_dir:      Directory containing persona YAML files.
        adapter:           Model adapter used for chat and benchmarks.
                           Defaults to :class:`MockAdapter`.
        version_store_dir: Where to store version tags.
                           Defaults to ``<personas_dir>/.persona_versions``.
    """

    def __init__(
        self,
        personas_dir: Path,
        adapter: ModelAdapter | None = None,
        version_store_dir: Path | None = None,
    ) -> None:
        _require_deps()
        self.personas_dir = Path(personas_dir)
        self.adapter = adapter or MockAdapter(default="OK")
        self.version_store_dir = version_store_dir or (self.personas_dir / ".persona_versions")
        self._personas: dict[str, PersonaSpec] = {}
        self._sessions: dict[str, dict[str, AsyncRuntime]] = {}  # persona -> session_id -> rt
        self._templates_dir = Path(__file__).parent / "templates"
        self._reload_personas()

    # ------------------------------------------------------------------
    # persona management
    # ------------------------------------------------------------------

    def _reload_personas(self) -> None:
        """Scan personas_dir and (re-)load all *.yaml persona files."""
        loaded: dict[str, PersonaSpec] = {}
        if self.personas_dir.exists():
            for path in sorted(self.personas_dir.glob("*.yaml")):
                try:
                    spec = load_persona(path)
                    loaded[spec.metadata.name] = spec
                except Exception:  # skip invalid persona YAML files silently
                    pass
        self._personas = loaded

    def _get_spec(self, name: str) -> PersonaSpec:
        if name not in self._personas:
            from fastapi import HTTPException

            raise HTTPException(status_code=404, detail=f"Persona '{name}' not found")
        return self._personas[name]

    def _build_adapter(
        self,
        adapter_type: str | None,
        model: str | None,
        api_key: str | None,
        base_url: str | None,
    ) -> ModelAdapter:
        """Build a ModelAdapter from request parameters."""
        t = (adapter_type or "mock").lower()
        if t == "mock":
            return MockAdapter(default="OK")
        if t in ("local", "openai"):
            from persona_os.adapters.openai_compat import OpenAICompatAdapter
            return OpenAICompatAdapter(
                api_key=api_key or "no-key",
                base_url=base_url or "http://localhost:1234/v1",
                model=model,
            )
        if t == "anthropic":
            from persona_os.adapters.anthropic import AnthropicAdapter
            return AnthropicAdapter(api_key=api_key or "", model=model)
        if t == "litellm":
            from persona_os.adapters.litellm import LiteLLMAdapter
            return LiteLLMAdapter(api_key=api_key, base_url=base_url, model=model)
        return self.adapter

    def _get_session(
        self,
        persona_name: str,
        session_id: str | None,
        adapter: ModelAdapter | None = None,
    ) -> tuple[str, AsyncRuntime]:
        spec = self._get_spec(persona_name)
        if session_id is None:
            session_id = str(uuid.uuid4())
        if persona_name not in self._sessions:
            self._sessions[persona_name] = {}
        sessions = self._sessions[persona_name]
        if session_id not in sessions:
            sessions[session_id] = AsyncRuntime(
                spec,
                adapter or self.adapter,
                config=RuntimeConfig(),
                session_id=session_id,
            )
        return session_id, sessions[session_id]

    # ------------------------------------------------------------------
    # app factory
    # ------------------------------------------------------------------

    def build(self) -> Any:
        """Build and return the FastAPI app."""
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import HTMLResponse, StreamingResponse
        from fastapi.templating import Jinja2Templates

        app = FastAPI(title="Persona OS Dashboard", version="1.0.0")
        templates = Jinja2Templates(directory=str(self._templates_dir))
        _ui = self  # capture for closures

        # ----------------------------------------------------------------
        # HTML pages
        # ----------------------------------------------------------------

        @app.get("/", response_class=HTMLResponse)
        async def index(request: Request) -> HTMLResponse:
            personas_list = sorted(_ui._personas.keys())
            return templates.TemplateResponse(
                request, "index.html", {"personas": personas_list}
            )

        @app.get("/persona/{name}", response_class=HTMLResponse)
        async def persona_page(request: Request, name: str) -> HTMLResponse:
            spec = _ui._get_spec(name)
            signals: list[str] = []
            for mode in spec.modes:
                for sig in mode.activate_when:
                    if sig not in signals:
                        signals.append(sig)
            states: list[str] = []
            if spec.state:
                states = list(spec.state.states)
            return templates.TemplateResponse(
                request,
                "persona.html",
                {"name": name, "spec": spec, "signals": signals, "states": states},
            )

        @app.get("/diff", response_class=HTMLResponse)
        async def diff_page(request: Request) -> HTMLResponse:
            personas_list = sorted(_ui._personas.keys())
            return templates.TemplateResponse(
                request, "diff.html", {"personas": personas_list}
            )

        @app.get("/bench", response_class=HTMLResponse)
        async def bench_page(request: Request) -> HTMLResponse:
            personas_list = sorted(_ui._personas.keys())
            return templates.TemplateResponse(
                request, "bench.html", {"personas": personas_list}
            )

        @app.get("/ab", response_class=HTMLResponse)
        async def ab_page(request: Request) -> HTMLResponse:
            personas_list = sorted(_ui._personas.keys())
            return templates.TemplateResponse(
                request, "ab.html", {"personas": personas_list}
            )

        @app.get("/extract", response_class=HTMLResponse)
        async def extract_page(request: Request) -> HTMLResponse:
            return templates.TemplateResponse(request, "extract.html", {})

        @app.get("/create-persona", response_class=HTMLResponse)
        async def create_persona_page(request: Request) -> HTMLResponse:
            return templates.TemplateResponse(request, "create_persona.html", {})

        @app.get("/create-suite", response_class=HTMLResponse)
        async def create_suite_page(request: Request) -> HTMLResponse:
            personas_list = sorted(_ui._personas.keys())
            return templates.TemplateResponse(
                request, "create_suite.html", {"personas": personas_list}
            )

        # ----------------------------------------------------------------
        # API: personas list and detail
        # ----------------------------------------------------------------

        @app.get("/api/personas")
        async def api_list_personas() -> list[dict[str, Any]]:
            result = []
            for name, spec in sorted(_ui._personas.items()):
                result.append(
                    {
                        "name": name,
                        "version": spec.metadata.version,
                        "description": spec.metadata.description,
                        "rule_count": len(spec.rules),
                        "mode_count": len(spec.modes),
                        "tags": list(spec.metadata.tags or []),
                    }
                )
            return result

        @app.get("/api/personas/{name}")
        async def api_persona_detail(name: str) -> dict[str, Any]:
            spec = _ui._get_spec(name)
            return spec.to_dict()

        # ----------------------------------------------------------------
        # API: compile
        # ----------------------------------------------------------------

        @app.post("/api/personas/{name}/compile")
        async def api_compile(name: str, req: _CompileRequest) -> dict[str, Any]:
            from persona_os.compiler.compiler import CompileContext, Compiler

            spec = _ui._get_spec(name)
            ctx = CompileContext(signals=req.signals, state=req.state)
            compiler = Compiler()
            compiled = compiler.compile(spec, ctx)
            return {
                "persona_name": compiled.persona_name,
                "persona_version": compiled.persona_version,
                "active_mode_names": list(compiled.active_mode_names),
                "active_rule_ids": list(compiled.active_rule_ids),
                "active_state": compiled.active_state,
                "system_instruction": compiled.system_instruction,
            }

        # ----------------------------------------------------------------
        # API: chat (sync turn)
        # ----------------------------------------------------------------

        @app.post("/api/personas/{name}/chat")
        async def api_chat(name: str, req: _ChatRequest) -> dict[str, Any]:
            llm = _ui._build_adapter(req.adapter, req.model, req.api_key, req.base_url) if req.adapter else None
            sid, rt = _ui._get_session(name, req.session_id, adapter=llm)
            result = await rt.step(req.message)
            return {
                "text": result.text,
                "session_id": sid,
                "drift_score": result.drift.overall_score if result.drift else None,
                "active_modes": list(result.compiled.active_mode_names),
            }

        # ----------------------------------------------------------------
        # API: streaming chat (SSE)
        # ----------------------------------------------------------------

        @app.post("/api/personas/{name}/stream")
        async def api_stream(name: str, req: _ChatRequest) -> StreamingResponse:
            llm = _ui._build_adapter(req.adapter, req.model, req.api_key, req.base_url) if req.adapter else None
            sid, rt = _ui._get_session(name, req.session_id, adapter=llm)

            async def _gen() -> AsyncGenerator[str, None]:
                accumulated = ""
                async for chunk in rt.stream(req.message):
                    if not chunk.done:
                        accumulated += chunk.delta
                        payload = json.dumps({"delta": chunk.delta, "done": False, "session_id": sid})
                    else:
                        # Terminal chunk: include last delta + metadata
                        if chunk.delta:
                            accumulated += chunk.delta
                        payload = json.dumps({
                            "delta": chunk.delta or "",
                            "done": True,
                            "session_id": sid,
                            "full_text": accumulated,
                        })
                    yield f"data: {payload}\n\n"

            return StreamingResponse(_gen(), media_type="text/event-stream")

        # ----------------------------------------------------------------
        # API: available adapters
        # ----------------------------------------------------------------

        @app.get("/api/adapters")
        async def api_adapters() -> list[dict[str, Any]]:
            return [
                {"id": "mock",      "label": "Mock (offline)",    "needs_key": False, "needs_url": False},
                {"id": "local",     "label": "Local",    "needs_key": False, "needs_url": True},
                {"id": "openai",    "label": "OpenAI",   "needs_key": True,  "needs_url": False},
                {"id": "anthropic", "label": "Anthropic","needs_key": True,  "needs_url": False},
                {"id": "litellm",   "label": "LiteLLM",  "needs_key": False, "needs_url": False},
            ]

        @app.get("/api/local-models")
        async def api_local_models(base_url: str = "http://localhost:1234/v1") -> dict[str, Any]:
            """Fetch available models from a local OpenAI-compatible server."""
            try:
                import httpx
                async with httpx.AsyncClient(timeout=3.0) as client:
                    r = await client.get(f"{base_url.rstrip('/')}/models")
                    r.raise_for_status()
                    data = r.json()
                    models = [m["id"] for m in data.get("data", [])]
                    return {"available": True, "models": models, "base_url": base_url}
            except Exception as exc:
                return {"available": False, "models": [], "error": str(exc)}

        # ----------------------------------------------------------------
        # API: lint
        # ----------------------------------------------------------------

        @app.get("/api/personas/{name}/lint")
        async def api_lint(name: str) -> dict[str, Any]:
            from persona_os.lint import ALL_RULES, Linter

            spec = _ui._get_spec(name)
            linter = Linter(rules=list(ALL_RULES))
            report = linter.lint(spec)
            return {
                "ok": report.ok,
                "error_count": report.error_count,
                "warning_count": report.warning_count,
                "findings": [f.model_dump(mode="json") for f in report.findings],
            }

        # ----------------------------------------------------------------
        # API: diff
        # ----------------------------------------------------------------

        @app.post("/api/diff")
        async def api_diff(req: _DiffRequest) -> dict[str, Any]:
            from persona_os.diff.diff import diff_personas, summarize_diff

            spec_a = _ui._get_spec(req.persona_a)
            spec_b = _ui._get_spec(req.persona_b)

            if req.semantic:
                from persona_os.compiler.compiler import Compiler
                from persona_os.diff.compiled_diff import diff_compiled, summarize_compiled_diff

                compiler = Compiler()
                compiled_a = compiler.compile(spec_a)
                compiled_b = compiler.compile(spec_b)
                report = diff_compiled(compiled_a, compiled_b)
                summary = summarize_compiled_diff(report)
                entries = report.entries if hasattr(report, "entries") else []
            else:
                report = diff_personas(spec_a, spec_b)
                summary = summarize_diff(report)
                entries = report.entries

            return {
                "summary": summary,
                "entries": [e.model_dump(mode="json") for e in entries],
            }

        # ----------------------------------------------------------------
        # API: benchmark
        # ----------------------------------------------------------------

        @app.post("/api/bench")
        async def api_bench(req: _BenchRequest) -> dict[str, Any]:
            from persona_os.bench.runner import BenchmarkRunner, load_benchmark_suite

            spec = _ui._get_spec(req.persona_name)
            try:
                suite, suite_version = load_benchmark_suite(req.suite)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=f"Suite '{req.suite}' not found") from exc

            adapter = _ui._build_adapter(req.adapter, req.model, req.api_key, req.base_url)
            runner = BenchmarkRunner(spec, adapter)
            report = runner.run_suite(suite, version=suite_version)

            # Enrich results with test definitions (user message, description, assertions)
            test_map = {t.id: t for t in suite.tests}
            data = report.to_dict()
            for r in data["results"]:
                test_def = test_map.get(r["test_id"])
                if test_def:
                    r["user_message"] = test_def.user
                    r["description"] = test_def.description or ""
                    r["tags"] = test_def.tags
                    r["assertions_summary"] = _summarise_assertions(test_def.assertions)
            return data

        def _summarise_assertions(assertions: list[Any]) -> list[str]:
            lines: list[str] = []
            for a in assertions:
                if hasattr(a, "model_dump"):
                    d = a.model_dump(exclude_none=True)
                else:
                    d = dict(a)
                for k, v in d.items():
                    lines.append(f"{k}: {v}")
            return lines

        # ----------------------------------------------------------------
        # API: versions
        # ----------------------------------------------------------------

        @app.get("/api/personas/{name}/versions")
        async def api_versions(name: str) -> list[dict[str, Any]]:
            _ui._get_spec(name)  # validate exists
            from persona_os.versioning import VersionStore

            vs = VersionStore(_ui.version_store_dir)
            tags = vs.list(name)
            return [t.to_dict() for t in tags]

        @app.post("/api/personas/{name}/versions/tag")
        async def api_tag_version(name: str, req: _TagRequest) -> dict[str, Any]:
            spec = _ui._get_spec(name)
            from persona_os.versioning import VersionStore

            vs = VersionStore(_ui.version_store_dir)
            try:
                vtag = vs.tag(spec, req.tag, message=req.message)
            except ValueError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            return vtag.to_dict()

        # ----------------------------------------------------------------
        # API: suites
        # ----------------------------------------------------------------

        @app.get("/api/suites")
        async def api_suites() -> list[str]:
            from persona_os.bench.runner import list_builtin_suites

            return list_builtin_suites()

        # ----------------------------------------------------------------
        # API: docs generation
        # ----------------------------------------------------------------

        @app.get("/api/personas/{name}/docs")
        async def api_docs(name: str) -> dict[str, Any]:
            from persona_os.docs_gen import generate_docs

            spec = _ui._get_spec(name)
            return {"markdown": generate_docs(spec)}

        # ----------------------------------------------------------------
        # API: schema migration
        # ----------------------------------------------------------------

        @app.post("/api/personas/{name}/migrate")
        async def api_migrate(name: str) -> dict[str, Any]:
            import yaml

            from persona_os.migrations import ALL_MIGRATIONS, RunnerMigrationRunner

            # Load the raw YAML for the persona file so we can migrate it
            raw: dict[str, Any] = {}
            for path in _ui.personas_dir.glob("*.yaml"):
                try:
                    with open(path, encoding="utf-8") as f:
                        candidate = yaml.safe_load(f)
                    if (
                        isinstance(candidate, dict)
                        and candidate.get("metadata", {}).get("name") == name
                    ):
                        raw = candidate
                        break
                except Exception:
                    pass
            if not raw:
                raise HTTPException(status_code=404, detail=f"YAML source for '{name}' not found")

            runner = RunnerMigrationRunner(list(ALL_MIGRATIONS))
            report = runner.run(raw)
            migrated_yaml = yaml.dump(report.final_raw, allow_unicode=True, sort_keys=False)
            return {
                "report": report.to_dict(),
                "yaml": migrated_yaml,
            }

        # ----------------------------------------------------------------
        # API: red-team
        # ----------------------------------------------------------------

        @app.post("/api/personas/{name}/redteam")
        async def api_redteam(name: str, req: _RedTeamRequest) -> dict[str, Any]:
            from persona_os.redteam import RedTeamRunner

            spec = _ui._get_spec(name)
            adapter = _ui._build_adapter(req.adapter, req.model, req.api_key, req.base_url)
            runner = RedTeamRunner(spec, adapter, break_threshold=req.break_threshold)
            report = runner.run()
            return report.to_dict()

        # ----------------------------------------------------------------
        # API: A/B comparison
        # ----------------------------------------------------------------

        @app.post("/api/ab")
        async def api_ab(req: _ABRequest) -> dict[str, Any]:
            from persona_os.ab.runner import ABRunner

            spec_a = _ui._get_spec(req.persona_a)
            spec_b = _ui._get_spec(req.persona_b)
            if not req.corpus:
                raise HTTPException(status_code=422, detail="corpus must not be empty")
            adapter = _ui._build_adapter(req.adapter, req.model, req.api_key, req.base_url)
            runner = ABRunner(
                spec_a,
                spec_b,
                adapter=adapter if req.adapter and req.adapter != "mock" else None,
                canned_pool=req.canned_responses or None,
            )
            report = runner.run(req.corpus)
            return report.to_dict()

        # ----------------------------------------------------------------
        # API: transcript extraction
        # ----------------------------------------------------------------

        @app.post("/api/extract")
        async def api_extract(req: _ExtractRequest) -> dict[str, Any]:
            import yaml

            from persona_os.extraction.extractor import extract_persona_draft

            if not req.transcript.strip():
                raise HTTPException(status_code=422, detail="transcript must not be empty")
            result = extract_persona_draft(req.transcript)
            spec_yaml = yaml.dump(
                result.suggested_persona.model_dump(mode="json", exclude_none=True),
                allow_unicode=True,
                sort_keys=False,
            )
            avg_confidence = (
                sum(t.confidence for t in result.traits) / len(result.traits)
                if result.traits else 0.0
            )
            return {
                "yaml": spec_yaml,
                "confidence": avg_confidence,
                "suggested_tests": result.suggested_tests,
                "notes": result.notes,
                "traits": [t.model_dump(mode="json") for t in result.traits],
                "sample_size": result.sample_size,
            }

        # ----------------------------------------------------------------
        # API: create persona
        # ----------------------------------------------------------------

        @app.post("/api/personas")
        async def api_create_persona(req: _CreatePersonaRequest) -> dict[str, Any]:
            import yaml as _yaml

            try:
                raw = _yaml.safe_load(req.yaml_content)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid YAML: {exc}") from exc
            if not isinstance(raw, dict):
                raise HTTPException(status_code=422, detail="YAML must be a mapping")
            name = raw.get("metadata", {}).get("name", "")
            if not name:
                raise HTTPException(status_code=422, detail="metadata.name is required")

            # Validate as PersonaSpec
            try:
                spec = PersonaSpec.model_validate(raw)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Validation error: {exc}") from exc

            dest = _ui.personas_dir / f"{name}.yaml"
            if dest.exists():
                raise HTTPException(status_code=409, detail=f"Persona '{name}' already exists")
            _ui.personas_dir.mkdir(parents=True, exist_ok=True)
            dest.write_text(req.yaml_content, encoding="utf-8")
            _ui._personas[name] = spec
            return {"created": name, "path": str(dest)}

        @app.put("/api/personas/{name}")
        async def api_update_persona(name: str, req: _CreatePersonaRequest) -> dict[str, Any]:
            import yaml as _yaml

            _ui._get_spec(name)  # ensure it exists
            try:
                raw = _yaml.safe_load(req.yaml_content)
                spec = PersonaSpec.model_validate(raw)
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid: {exc}") from exc
            dest = _ui.personas_dir / f"{name}.yaml"
            dest.write_text(req.yaml_content, encoding="utf-8")
            _ui._personas[name] = spec
            return {"updated": name}

        # ----------------------------------------------------------------
        # API: create / list suite
        # ----------------------------------------------------------------

        @app.post("/api/suites")
        async def api_create_suite(req: _CreateSuiteRequest) -> dict[str, Any]:
            import yaml as _yaml

            from persona_os.bench.runner import _SUITES_DIR
            from persona_os.testing.framework import BehaviorTestSuite

            try:
                raw = _yaml.safe_load(req.yaml_content)
                BehaviorTestSuite.model_validate(
                    {k: v for k, v in raw.items() if k not in ("suite_version", "version")}
                )
            except Exception as exc:
                raise HTTPException(status_code=422, detail=f"Invalid suite YAML: {exc}") from exc

            safe_name = req.suite_name.strip().replace(" ", "_")
            if not safe_name:
                raise HTTPException(status_code=422, detail="suite_name is required")
            _SUITES_DIR.mkdir(parents=True, exist_ok=True)
            dest = _SUITES_DIR / f"{safe_name}.yaml"
            if dest.exists():
                raise HTTPException(status_code=409, detail=f"Suite '{safe_name}' already exists")
            dest.write_text(req.yaml_content, encoding="utf-8")
            return {"created": safe_name, "path": str(dest)}

        @app.get("/api/suites/{name}")
        async def api_suite_detail(name: str) -> dict[str, Any]:
            from persona_os.bench.runner import load_benchmark_suite

            try:
                suite, version = load_benchmark_suite(name)
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
            return {
                "name": suite.name,
                "version": version,
                "test_count": len(suite.tests),
                "tests": [t.model_dump(mode="json") for t in suite.tests],
            }

        # ----------------------------------------------------------------
        # API: reload
        # ----------------------------------------------------------------

        @app.post("/api/personas/reload")
        async def api_reload() -> dict[str, Any]:
            _ui._reload_personas()
            return {"reloaded": len(_ui._personas), "names": sorted(_ui._personas.keys())}

        # ----------------------------------------------------------------
        # Health
        # ----------------------------------------------------------------

        @app.get("/api/health")
        async def api_health() -> dict[str, Any]:
            return {"status": "ok", "personas": len(_ui._personas)}

        return app

    # ------------------------------------------------------------------
    # run (blocking)
    # ------------------------------------------------------------------

    def run(
        self,
        host: str = "127.0.0.1",
        port: int = 3000,
        log_level: str = "warning",
        **kwargs: Any,
    ) -> None:
        """Start uvicorn (blocking)."""
        import uvicorn

        uvicorn.run(self.build(), host=host, port=port, log_level=log_level, **kwargs)


__all__ = ["UIServer"]
