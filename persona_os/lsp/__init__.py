"""Persona OS Language Server Protocol (LSP) server.

Provides real-time lint diagnostics for persona YAML files inside any
LSP-compatible editor (VS Code, Neovim, Emacs, etc.).

The server reuses the existing ``persona_os.lint`` module — no new
business logic, just an LSP protocol bridge.

Usage (standalone):
    python -m persona_os.lsp.server          # stdio mode (default)
    python -m persona_os.lsp.server --tcp    # TCP mode, port 2087

CLI shorthand:
    persona lsp                              # stdio
    persona lsp --tcp                        # TCP, port 2087

Requires extras:
    pip install 'persona-os[lsp]'
"""
from __future__ import annotations

from persona_os.lsp.server import PersonaLanguageServer, build_server

__all__ = ["PersonaLanguageServer", "build_server"]
