"""Entry point: python -m persona_os.lsp [--tcp] [--host HOST] [--port PORT]"""
from __future__ import annotations

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="persona-os-lsp",
        description="Persona OS Language Server (LSP)",
    )
    parser.add_argument("--tcp", action="store_true", help="Start in TCP mode instead of stdio")
    parser.add_argument("--host", default="127.0.0.1", help="TCP host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=2087, help="TCP port (default: 2087)")
    args = parser.parse_args()

    from persona_os.lsp.server import build_server

    server = build_server()
    if args.tcp:
        server.start_tcp(args.host, args.port)
    else:
        server.start_io()


if __name__ == "__main__":
    main()
