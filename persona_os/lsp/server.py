"""Persona OS LSP server.

Bridges ``persona_os.lint`` findings into LSP ``PublishDiagnostics``
notifications so editors show inline warnings and errors while authoring
persona YAML files.

Protocol features implemented:
- ``initialize`` / ``initialized``
- ``textDocument/didOpen``   → full lint on open
- ``textDocument/didChange`` → full lint on every change
- ``textDocument/didSave``   → full lint on save
- ``textDocument/didClose``  → clear diagnostics

All lint work happens synchronously inside the pygls event loop (each
lint pass takes < 5 ms for typical persona files).

Requires:  pip install 'persona-os[lsp]'
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_MISSING = (
    "persona_os[lsp] extras required.\n"
    "Install with:  pip install 'persona-os[lsp]'"
)


def _require_pygls() -> None:
    try:
        import pygls  # noqa: F401
    except ImportError as exc:
        raise ImportError(_MISSING) from exc


# ---------------------------------------------------------------------------
# Severity mapping
# ---------------------------------------------------------------------------

def _severity(sev: str) -> int:
    """Map LintSeverity string to LSP DiagnosticSeverity integer.

    LSP: 1=Error, 2=Warning, 3=Information, 4=Hint
    """
    return 1 if sev == "error" else 2


# ---------------------------------------------------------------------------
# Lint helper
# ---------------------------------------------------------------------------

def _lint_source(source: str, uri: str) -> list[dict[str, Any]]:
    """Parse *source* as a persona YAML and return LSP Diagnostic dicts.

    Returns an empty list if the file cannot be parsed or isn't a persona.
    """
    try:
        import yaml
        raw = yaml.safe_load(source)
        if not isinstance(raw, dict) or "metadata" not in raw:
            return []  # not a persona file — leave alone

        import os
        import tempfile

        from persona_os.lint import ALL_RULES, Linter
        from persona_os.spec.loader import load_persona
        suffix = Path(uri.replace("file://", "")).suffix or ".yaml"
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=suffix, delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(source)
            tmp_path = tmp.name

        try:
            spec = load_persona(tmp_path)
        finally:
            os.unlink(tmp_path)

        linter = Linter(rules=list(ALL_RULES))
        report = linter.lint(spec)

        diagnostics: list[dict[str, Any]] = []
        for finding in report.findings:
            # Map finding.path (e.g. "rules[0].instruction") to a line number
            line = _finding_line(source, finding.path)
            diagnostics.append({
                "range": {
                    "start": {"line": line, "character": 0},
                    "end":   {"line": line, "character": 999},
                },
                "severity": _severity(finding.severity),
                "source": "persona-os",
                "code": finding.rule,
                "message": finding.message,
            })
        return diagnostics

    except Exception as exc:
        logger.debug("lint error for %s: %s", uri, exc)
        return []


def _finding_line(source: str, path: str) -> int:
    """Heuristic: find the 0-based line number for a finding path.

    Walks the YAML source lines looking for the first key mentioned in
    the dotted ``path`` string (e.g. ``"rules[0].instruction"``).
    Falls back to line 0 if nothing matches.
    """
    if not path:
        return 0
    # Extract first segment of the path
    segment = path.split(".")[0].split("[")[0]
    for i, line in enumerate(source.splitlines()):
        if segment and segment + ":" in line:
            return i
    return 0


# ---------------------------------------------------------------------------
# Server factory
# ---------------------------------------------------------------------------

class PersonaLanguageServer:
    """Thin wrapper that builds and holds the pygls LanguageServer."""

    def __init__(self) -> None:
        _require_pygls()
        self._ls = self._build()

    def _build(self) -> Any:
        from lsprotocol.types import (
            TEXT_DOCUMENT_DID_CHANGE,
            TEXT_DOCUMENT_DID_CLOSE,
            TEXT_DOCUMENT_DID_OPEN,
            TEXT_DOCUMENT_DID_SAVE,
            Diagnostic,
            DiagnosticSeverity,
            DidChangeTextDocumentParams,
            DidCloseTextDocumentParams,
            DidOpenTextDocumentParams,
            DidSaveTextDocumentParams,
            Position,
            Range,
        )
        from pygls.server import LanguageServer

        ls = LanguageServer("persona-os-lsp", "v1.0")

        def _publish(uri: str, source: str) -> None:
            raw_diags = _lint_source(source, uri)
            diags = []
            for d in raw_diags:
                sev = DiagnosticSeverity(d["severity"])
                start = Position(
                    line=d["range"]["start"]["line"],
                    character=d["range"]["start"]["character"],
                )
                end = Position(
                    line=d["range"]["end"]["line"],
                    character=d["range"]["end"]["character"],
                )
                diags.append(
                    Diagnostic(
                        range=Range(start=start, end=end),
                        message=d["message"],
                        severity=sev,
                        source=d["source"],
                        code=d["code"],
                    )
                )
            ls.publish_diagnostics(uri, diags)

        @ls.feature(TEXT_DOCUMENT_DID_OPEN)
        def did_open(params: DidOpenTextDocumentParams) -> None:
            _publish(params.text_document.uri, params.text_document.text)

        @ls.feature(TEXT_DOCUMENT_DID_CHANGE)
        def did_change(params: DidChangeTextDocumentParams) -> None:
            # Use the last content change (incremental or full)
            changes = params.content_changes
            if changes:
                source = changes[-1].text
                _publish(params.text_document.uri, source)

        @ls.feature(TEXT_DOCUMENT_DID_SAVE)
        def did_save(params: DidSaveTextDocumentParams) -> None:
            if params.text is not None:
                _publish(params.text_document.uri, params.text)

        @ls.feature(TEXT_DOCUMENT_DID_CLOSE)
        def did_close(params: DidCloseTextDocumentParams) -> None:
            # Clear diagnostics when the file is closed
            ls.publish_diagnostics(params.text_document.uri, [])

        return ls

    def start_io(self) -> None:
        """Start in stdio mode (used by VS Code and most editors)."""
        self._ls.start_io()

    def start_tcp(self, host: str = "127.0.0.1", port: int = 2087) -> None:
        """Start in TCP mode (useful for debugging)."""
        self._ls.start_tcp(host, port)


def build_server() -> PersonaLanguageServer:
    """Build and return a :class:`PersonaLanguageServer`."""
    return PersonaLanguageServer()
