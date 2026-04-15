"""YAML loader for PersonaSpec.

Supports `extends:` for single-parent inheritance. Child specs override
parent fields and merge list fields by id.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from persona_os.spec.models import PersonaSpec


class PersonaLoadError(ValueError):
    """Raised when a persona YAML file cannot be loaded or validated."""


def _merge_lists_by_id(parent: list[dict[str, Any]], child: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge two lists of dicts by 'id' or 'name'.

    Items in the child list override matching items in the parent list.
    Items present only in parent are kept; items present only in child are appended.
    """
    key = "id"
    if parent and "id" not in parent[0]:
        key = "name"
    if child and "id" not in child[0] and key == "id":
        key = "name"

    by_key: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for item in parent:
        k = str(item.get(key, ""))
        by_key[k] = dict(item)
        order.append(k)
    for item in child:
        k = str(item.get(key, ""))
        if k in by_key:
            by_key[k].update(item)
        else:
            by_key[k] = dict(item)
            order.append(k)
    return [by_key[k] for k in order]


_LIST_MERGE_FIELDS = {"rules", "policies", "repair_rules", "modes", "examples"}


def _merge(parent: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    """Merge child onto parent. Lists with ids are merged; other lists are replaced; dicts are recursed."""
    out: dict[str, Any] = dict(parent)
    for k, v in child.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v)
        elif k in _LIST_MERGE_FIELDS and isinstance(out.get(k), list) and isinstance(v, list):
            out[k] = _merge_lists_by_id(out[k], v)
        else:
            out[k] = v
    return out


def _resolve_extends(data: dict[str, Any], base_dir: Path) -> dict[str, Any]:
    extends = data.get("extends")
    if not extends:
        return data
    parent_path = (base_dir / extends).resolve()
    if not parent_path.exists():
        raise FileNotFoundError(f"Parent persona not found: {parent_path}")
    parent_raw = yaml.safe_load(parent_path.read_text())
    parent = _resolve_extends(parent_raw, parent_path.parent)
    merged = _merge(parent, data)
    merged.pop("extends", None)
    return merged


def _fmt_validation_error(e: ValidationError, source: str) -> str:
    """Format a Pydantic ValidationError into a readable multi-line string."""
    lines = [f"Invalid persona spec in {source}:"]
    for err in e.errors():
        loc = " → ".join(str(x) for x in err["loc"]) if err["loc"] else "(root)"
        lines.append(f"  • {loc}: {err['msg']}")
    return "\n".join(lines)


def load_persona(path: str | Path) -> PersonaSpec:
    """Load a persona spec from a YAML file, resolving inheritance."""
    p = Path(path).resolve()
    if not p.exists():
        raise FileNotFoundError(f"Persona file not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text())
    except yaml.YAMLError as e:
        raise PersonaLoadError(f"YAML syntax error in {p}:\n  {e}") from e
    if not isinstance(raw, dict):
        raise PersonaLoadError(f"Persona file must contain a YAML mapping, got {type(raw).__name__}: {p}")
    try:
        resolved = _resolve_extends(raw, p.parent)
    except FileNotFoundError as e:
        raise PersonaLoadError(str(e)) from e
    try:
        return PersonaSpec.model_validate(resolved)
    except ValidationError as e:
        raise PersonaLoadError(_fmt_validation_error(e, str(p))) from e


def load_persona_from_string(yaml_text: str) -> PersonaSpec:
    """Load a persona spec from a YAML string. Inheritance is not supported in this mode."""
    try:
        raw = yaml.safe_load(yaml_text)
    except yaml.YAMLError as e:
        raise PersonaLoadError(f"YAML syntax error:\n  {e}") from e
    if not isinstance(raw, dict):
        raise PersonaLoadError(f"Persona YAML must be a mapping, got {type(raw).__name__}")
    if "extends" in raw:
        raise PersonaLoadError(
            "'extends' is not supported in load_persona_from_string; use load_persona() with a file path"
        )
    try:
        return PersonaSpec.model_validate(raw)
    except ValidationError as e:
        raise PersonaLoadError(_fmt_validation_error(e, "<string>")) from e


def dump_persona(spec: PersonaSpec, path: str | Path) -> None:
    """Write a persona spec to a YAML file."""
    Path(path).write_text(yaml.safe_dump(spec.to_dict(), sort_keys=False))
