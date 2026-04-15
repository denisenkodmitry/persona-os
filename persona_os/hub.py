"""Persona hub client — push, pull, and search personas in a registry.

The hub protocol is intentionally minimal:
  - GET  /v1/personas/{org}/{name}/{version}  → YAML text
  - PUT  /v1/personas/{org}/{name}/{version}  → upload YAML (requires token)
  - GET  /v1/search?q=...                     → JSON list of refs

The client works against any server implementing this protocol. The default
registry is https://hub.persona-os.dev (not yet live — host your own with the
reference server in docs/hub_server.md).

Offline / air-gapped usage: use a local directory as a registry by passing
``registry="file:///path/to/dir"``. The client will read/write YAML files
directly without any HTTP requests.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_REF_RE = re.compile(
    r"^(?P<org>[a-z0-9_-]+)/(?P<name>[a-z0-9_-]+)(?:@(?P<version>[^\s]+))?$"
)


def _parse_ref(ref: str) -> tuple[str, str, str]:
    """Parse 'org/name@version' → (org, name, version). Version defaults to 'latest'."""
    m = _REF_RE.match(ref.strip())
    if not m:
        raise ValueError(
            f"Invalid persona ref: {ref!r}. Expected format: org/name or org/name@version"
        )
    return m.group("org"), m.group("name"), m.group("version") or "latest"


class HubClient:
    """Client for the Persona OS hub protocol.

    Supports HTTP registries and local ``file://`` registries.
    """

    def __init__(self, registry: str = "https://hub.persona-os.dev", token: str | None = None) -> None:
        self.registry = registry.rstrip("/")
        self._token = token
        self._is_local = registry.startswith("file://")

    # ------------------------------------------------------------------
    # push
    # ------------------------------------------------------------------

    def push(self, path: Path | str, spec: Any, version: str | None = None) -> str:
        """Push a persona YAML to the registry. Returns the canonical ref."""
        from persona_os.spec.models import PersonaSpec

        path = Path(path)
        if not isinstance(spec, PersonaSpec):
            from persona_os.spec.loader import load_persona
            spec = load_persona(path)

        org = "local"
        name = spec.metadata.name
        ver = version or spec.metadata.version
        ref = f"{org}/{name}@{ver}"
        content = path.read_text()

        if self._is_local:
            self._local_push(org, name, ver, content)
        else:
            self._http_push(org, name, ver, content)

        return ref

    # ------------------------------------------------------------------
    # pull
    # ------------------------------------------------------------------

    def pull(self, ref: str, out_dir: Path | str = ".") -> Path:
        """Pull a persona YAML from the registry. Returns the saved file path."""
        org, name, version = _parse_ref(ref)
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{name}.yaml"

        if self._is_local:
            content = self._local_pull(org, name, version)
        else:
            content = self._http_pull(org, name, version)

        out_path.write_text(content)
        return out_path

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------

    def search(self, query: str) -> list[dict[str, Any]]:
        """Search for personas. Returns a list of {ref, description} dicts."""
        if self._is_local:
            return self._local_search(query)
        return self._http_search(query)

    # ------------------------------------------------------------------
    # local (file://) backend
    # ------------------------------------------------------------------

    def _local_root(self) -> Path:
        parsed = urlparse(self.registry)
        return Path(parsed.path)

    def _local_push(self, org: str, name: str, version: str, content: str) -> None:
        dest = self._local_root() / org / name / version / "persona.yaml"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(content)

    def _local_pull(self, org: str, name: str, version: str) -> str:
        root = self._local_root()
        if version == "latest":
            # Find newest version directory
            base = root / org / name
            if not base.exists():
                raise FileNotFoundError(f"Persona not found: {org}/{name}")
            versions = sorted(base.iterdir(), reverse=True)
            if not versions:
                raise FileNotFoundError(f"No versions for: {org}/{name}")
            path = versions[0] / "persona.yaml"
        else:
            path = root / org / name / version / "persona.yaml"
        if not path.exists():
            raise FileNotFoundError(f"Persona not found: {org}/{name}@{version}")
        return path.read_text()

    def _local_search(self, query: str) -> list[dict[str, Any]]:
        root = self._local_root()
        if not root.exists():
            return []
        results = []
        for yaml_file in root.rglob("persona.yaml"):
            parts = yaml_file.parts
            # …/org/name/version/persona.yaml
            if len(parts) >= 4:
                org, name, ver = parts[-4], parts[-3], parts[-2]
                ref = f"{org}/{name}@{ver}"
                if query.lower() in ref.lower():
                    results.append({"ref": ref, "description": ""})
        return results

    # ------------------------------------------------------------------
    # HTTP backend
    # ------------------------------------------------------------------

    def _headers(self) -> dict[str, str]:
        h = {"Accept": "text/yaml", "User-Agent": "persona-os-cli/1.0.0"}
        if self._token:
            h["Authorization"] = f"Bearer {self._token}"
        return h

    def _http_push(self, org: str, name: str, version: str, content: str) -> None:
        try:
            import urllib.request
            url = f"{self.registry}/v1/personas/{org}/{name}/{version}"
            req = urllib.request.Request(
                url,
                data=content.encode(),
                headers={**self._headers(), "Content-Type": "text/yaml"},
                method="PUT",
            )
            with urllib.request.urlopen(req, timeout=30):
                pass
        except Exception as e:
            raise RuntimeError(f"Hub push failed: {e}") from e

    def _http_pull(self, org: str, name: str, version: str) -> str:
        try:
            import urllib.request
            url = f"{self.registry}/v1/personas/{org}/{name}/{version}"
            req = urllib.request.Request(url, headers=self._headers())
            with urllib.request.urlopen(req, timeout=30) as resp:
                return resp.read().decode()
        except Exception as e:
            raise RuntimeError(f"Hub pull failed: {e}") from e

    def _http_search(self, query: str) -> list[dict[str, Any]]:
        try:
            import json
            import urllib.parse
            import urllib.request
            q = urllib.parse.urlencode({"q": query})
            url = f"{self.registry}/v1/search?{q}"
            req = urllib.request.Request(
                url, headers={**self._headers(), "Accept": "application/json"}
            )
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode())
        except Exception as e:
            raise RuntimeError(f"Hub search failed: {e}") from e
