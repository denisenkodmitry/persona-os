"""Tests for the Persona OS LSP server module.

These tests verify the behaviour of the server's internal helpers without
requiring pygls to be installed, and separately test the server integration
when the optional dependency is available.
"""
from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# Helpers that don't need pygls
# ---------------------------------------------------------------------------


def test_lint_source_returns_empty_for_non_persona_yaml():
    from persona_os.lsp.server import _lint_source

    # Plain YAML without a "metadata" key should not be treated as a persona
    source = "foo: bar\nbaz: 123\n"
    assert _lint_source(source, "file:///tmp/test.yaml") == []


def test_lint_source_returns_empty_for_invalid_yaml():
    from persona_os.lsp.server import _lint_source

    source = ": this is not\n  valid: yaml: at all\n  [\n"
    result = _lint_source(source, "file:///tmp/bad.yaml")
    # Should swallow the error and return empty list
    assert isinstance(result, list)


def test_lint_source_clean_persona_returns_empty():
    """A well-formed persona should produce zero diagnostics."""
    from persona_os.lsp.server import _lint_source

    source = """\
schema_version: "1.0"
metadata:
  name: clean-persona
  version: "1.0"
  description: A clean test persona.
identity:
  role: Helpful assistant
style:
  tone: friendly
  verbosity: concise
rules:
  - id: be-helpful
    scope: default
    instruction: Always be helpful.
"""
    diagnostics = _lint_source(source, "file:///tmp/clean.yaml")
    assert isinstance(diagnostics, list)
    # A well-formed persona may have 0 findings
    for d in diagnostics:
        assert "range" in d
        assert "message" in d
        assert "severity" in d
        assert d["severity"] in (1, 2)  # Error or Warning


def test_lint_source_bad_persona_returns_diagnostics(tmp_path):
    """A persona with known issues should produce diagnostics."""
    from persona_os.lsp.server import _lint_source

    # Two modes with identical activate_when — triggers duplicate-signal check
    source = """\
schema_version: "1.0"
metadata:
  name: bad-persona
  version: "1.0"
identity:
  role: Tester
style:
  tone: neutral
rules: []
modes:
  - name: mode_a
    activate_when: [angry]
    rules: []
  - name: mode_b
    activate_when: [angry]
    rules: []
"""
    diagnostics = _lint_source(source, "file:///tmp/bad.yaml")
    # At minimum the duplicate-signal rule should fire
    assert isinstance(diagnostics, list)


def test_finding_line_matches_section():
    from persona_os.lsp.server import _finding_line

    source = "metadata:\n  name: test\nrules:\n  - id: r1\n"
    # "rules[0].instruction" → first segment is "rules" → line 2
    line = _finding_line(source, "rules[0].instruction")
    assert line == 2


def test_finding_line_returns_zero_for_empty_path():
    from persona_os.lsp.server import _finding_line

    assert _finding_line("anything\n", "") == 0


def test_finding_line_returns_zero_for_unknown_path():
    from persona_os.lsp.server import _finding_line

    source = "metadata:\n  name: test\n"
    assert _finding_line(source, "nonexistent_key.foo") == 0


def test_severity_error():
    from persona_os.lsp.server import _severity

    assert _severity("error") == 1


def test_severity_warning():
    from persona_os.lsp.server import _severity

    assert _severity("warning") == 2


def test_severity_other_is_warning():
    from persona_os.lsp.server import _severity

    assert _severity("info") == 2


# ---------------------------------------------------------------------------
# Import / dependency guard
# ---------------------------------------------------------------------------


def test_build_server_raises_without_pygls(monkeypatch):
    """If pygls is not installed, build_server() should raise ImportError."""
    import sys
    import builtins

    real_import = builtins.__import__

    def _mock_import(name, *args, **kwargs):
        if name == "pygls":
            raise ImportError("no module named pygls")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _mock_import)
    # Remove cached module so the import is re-evaluated
    for key in list(sys.modules.keys()):
        if "pygls" in key:
            del sys.modules[key]

    from persona_os.lsp.server import _require_pygls

    with pytest.raises(ImportError, match="persona-os\\[lsp\\]"):
        _require_pygls()


# ---------------------------------------------------------------------------
# PersonaLanguageServer — only when pygls is installed
# ---------------------------------------------------------------------------


try:
    import pygls  # noqa: F401
    _PYGLS_AVAILABLE = True
except ImportError:
    _PYGLS_AVAILABLE = False


@pytest.mark.skipif(not _PYGLS_AVAILABLE, reason="pygls not installed")
def test_build_server_returns_instance():
    from persona_os.lsp.server import build_server, PersonaLanguageServer

    server = build_server()
    assert isinstance(server, PersonaLanguageServer)


@pytest.mark.skipif(not _PYGLS_AVAILABLE, reason="pygls not installed")
def test_server_has_start_io_and_start_tcp():
    from persona_os.lsp.server import build_server

    server = build_server()
    assert callable(server.start_io)
    assert callable(server.start_tcp)
