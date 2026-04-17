"""Persona OS — behavior operating system for AI agents.

Public surface intentionally re-exports the most common entry points.
"""
from persona_os.adapters.base import (
    AdapterRequest,
    AdapterResponse,
    Message,
    ModelAdapter,
    Role,
    StreamChunk,
)
from persona_os.adapters.mock import MockAdapter
from persona_os.compiler.compiler import CompiledPersona, Compiler
from persona_os.drift.detector import DriftDetector, DriftReport
from persona_os.history import (
    ArtifactStore,
    JSONLArtifactStore,
    RunQuery,
    SQLiteArtifactStore,
    StoredRun,
    persona_hash,
)
from persona_os.lint import (
    ALL_RULES,
    Linter,
    LintFinding,
    LintReport,
    LintRule,
    LintSeverity,
)
from persona_os.memory import MemoryManager, NoMemory, SlidingWindowMemory, SummaryMemory
from persona_os.observability.cost import (
    DEFAULT_PRICING,
    CostCalculator,
    PricingEntry,
    calculate_cost,
)
from persona_os.observability.tracing import NullTracer, Span, Tracer, new_trace_id
from persona_os.repair.repair import RepairPolicy, RepairResult
from persona_os.runtime.async_engine import AsyncRuntime
from persona_os.runtime.engine import Runtime, RuntimeConfig, RuntimeResult
from persona_os.spec.loader import PersonaLoadError, load_persona, load_persona_from_string
from persona_os.spec.models import BehaviorRule, Mode, PersonaSpec, Policy
from persona_os.utils.signals import (
    CompositeSignalInferer,
    DefaultSignalInferer,
    KeywordSignalInferer,
    SignalInferer,
    infer_signals,
)

__version__ = "1.0.1"

__all__ = [
    "ALL_RULES",
    "DEFAULT_PRICING",
    "AdapterRequest",
    "AdapterResponse",
    "ArtifactStore",
    "AsyncRuntime",
    "BehaviorRule",
    "CompiledPersona",
    "Compiler",
    "CompositeSignalInferer",
    "CostCalculator",
    "DefaultSignalInferer",
    "DriftDetector",
    "DriftReport",
    "JSONLArtifactStore",
    "KeywordSignalInferer",
    "LintFinding",
    "LintReport",
    "LintRule",
    "LintSeverity",
    "Linter",
    "MemoryManager",
    "Message",
    "MockAdapter",
    "Mode",
    "ModelAdapter",
    "NoMemory",
    "NullTracer",
    "PersonaLoadError",
    "PersonaSpec",
    "Policy",
    "PricingEntry",
    "RepairPolicy",
    "RepairResult",
    "Role",
    "RunQuery",
    "Runtime",
    "RuntimeConfig",
    "RuntimeResult",
    "SQLiteArtifactStore",
    "SignalInferer",
    "SlidingWindowMemory",
    "Span",
    "StoredRun",
    "StreamChunk",
    "SummaryMemory",
    "Tracer",
    "__version__",
    "calculate_cost",
    "infer_signals",
    "load_persona",
    "load_persona_from_string",
    "new_trace_id",
    "persona_hash",
]
