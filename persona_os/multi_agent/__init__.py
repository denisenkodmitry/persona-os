"""Multi-agent governance and runtime routing.

Coordinate multiple personas under a brand core, route turns between
them, and track handoffs.
"""
from persona_os.multi_agent.governance import (
    AgentRegistry,
    BrandCore,
    ConsistencyIssue,
    ConsistencyReport,
    apply_brand_core,
    check_consistency,
)
from persona_os.multi_agent.router import ClassifierRouter, KeywordRouter, Router
from persona_os.multi_agent.runtime import (
    HandoffEvent,
    MultiAgentResult,
    MultiAgentRuntime,
)

__all__ = [
    "AgentRegistry",
    "BrandCore",
    "ClassifierRouter",
    "ConsistencyIssue",
    "ConsistencyReport",
    "HandoffEvent",
    "KeywordRouter",
    "MultiAgentResult",
    "MultiAgentRuntime",
    "Router",
    "apply_brand_core",
    "check_consistency",
]
