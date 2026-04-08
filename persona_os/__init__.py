"""Persona OS — behavior operating system for AI agents.

Public surface intentionally re-exports the most common entry points.
"""
from persona_os.adapters.base import Message, ModelAdapter, Role
from persona_os.adapters.mock import MockAdapter
from persona_os.compiler.compiler import CompiledPersona, Compiler
from persona_os.drift.detector import DriftDetector, DriftReport
from persona_os.repair.repair import RepairPolicy, RepairResult
from persona_os.runtime.engine import Runtime, RuntimeResult
from persona_os.spec.loader import load_persona, load_persona_from_string
from persona_os.spec.models import BehaviorRule, Mode, PersonaSpec, Policy

__version__ = "0.1.0"

__all__ = [
    "BehaviorRule",
    "CompiledPersona",
    "Compiler",
    "DriftDetector",
    "DriftReport",
    "Message",
    "MockAdapter",
    "Mode",
    "ModelAdapter",
    "PersonaSpec",
    "Policy",
    "RepairPolicy",
    "RepairResult",
    "Role",
    "Runtime",
    "RuntimeResult",
    "__version__",
    "load_persona",
    "load_persona_from_string",
]
