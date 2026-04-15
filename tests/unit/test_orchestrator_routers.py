"""Tests for new multi-agent routers: RoundRobinRouter, StickyRouter."""
from __future__ import annotations

import pytest

from persona_os.adapters.base import Message, Role
from persona_os.adapters.mock import MockAdapter
from persona_os.multi_agent.governance import AgentRegistry, BrandCore
from persona_os.multi_agent.router import (
    ClassifierRouter,
    KeywordRouter,
    RoundRobinRouter,
    StickyRouter,
)
from persona_os.spec.models import Identity, Metadata, MultiAgentInfo, PersonaSpec, Style


def _make_registry(*specs: PersonaSpec) -> AgentRegistry:
    r = AgentRegistry(brand_core=BrandCore(name="test"))
    for spec in specs:
        r.register(spec.metadata.name, spec)
    return r


def _make_spec(name: str, role: str, handoff_from: list[str] | None = None) -> PersonaSpec:
    return PersonaSpec(
        metadata=Metadata(name=name, version="0.1.0"),
        identity=Identity(role=role),
        style=Style(),
        multi_agent=MultiAgentInfo(
            handoff_from=handoff_from or [],
            handoff_to=[],
        ),
    )


@pytest.fixture
def registry():
    return _make_registry(
        _make_spec("support", "customer support", handoff_from=["help", "support"]),
        _make_spec("billing", "billing specialist", handoff_from=["invoice", "payment"]),
        _make_spec("tech", "technical expert", handoff_from=["bug", "error"]),
    )


# ---- RoundRobinRouter ---------------------------------------------------

def test_round_robin_cycles(registry):
    router = RoundRobinRouter()
    names = list(registry.personas.keys())
    results = [router.route("any message", [], registry) for _ in range(len(names) * 2)]
    # Should cycle through all names twice
    assert results[:len(names)] == names
    assert results[len(names):] == names


def test_round_robin_single_persona():
    r = _make_registry(_make_spec("only", "helper"))
    router = RoundRobinRouter()
    assert router.route("msg", [], r) == "only"
    assert router.route("msg", [], r) == "only"


def test_round_robin_no_personas():
    router = RoundRobinRouter()
    empty = AgentRegistry(brand_core=BrandCore(name="empty"))
    with pytest.raises(ValueError, match="No personas"):
        router.route("msg", [], empty)


# ---- StickyRouter -------------------------------------------------------

def test_sticky_stays_on_default(registry):
    router = StickyRouter(default="support")
    # No history, no handoff → stays on support
    assert router.route("hello", [], registry) == "support"
    assert router.route("hello again", [], registry) == "support"


def test_sticky_handoff_marker(registry):
    router = StickyRouter(default="support")

    history = [
        Message(role=Role.USER, content="I have a payment question"),
        Message(role=Role.ASSISTANT, content="I'll transfer you. [HANDOFF: billing]"),
    ]
    result = router.route("how much do I owe?", history, registry)
    assert result == "billing"


def test_sticky_handoff_persists(registry):
    router = StickyRouter(default="support")

    history = [
        Message(role=Role.ASSISTANT, content="[HANDOFF: tech]"),
    ]
    router.route("I have a bug", history, registry)
    # Next turn without new handoff marker → stays on tech
    assert router.route("still broken", [], registry) == "tech"


def test_sticky_invalid_handoff_target_ignored(registry):
    router = StickyRouter(default="support")
    history = [
        Message(role=Role.ASSISTANT, content="[HANDOFF: nonexistent_agent]"),
    ]
    # Invalid target → fall back to current / default
    result = router.route("any", history, registry)
    assert result in registry.personas


def test_sticky_no_default_uses_first(registry):
    router = StickyRouter()
    names = list(registry.personas.keys())
    result = router.route("hello", [], registry)
    assert result == names[0]


# ---- ClassifierRouter ---------------------------------------------------

def test_classifier_router_exact_match(registry):
    adapter = MockAdapter(default="billing")
    router = ClassifierRouter(adapter)
    result = router.route("I need an invoice", [], registry)
    assert result == "billing"


def test_classifier_router_case_insensitive(registry):
    adapter = MockAdapter(default="SUPPORT")
    router = ClassifierRouter(adapter)
    result = router.route("help me", [], registry)
    assert result == "support"


def test_classifier_router_unknown_falls_back(registry):
    adapter = MockAdapter(default="unknown_agent_xyz")
    router = ClassifierRouter(adapter)
    result = router.route("something", [], registry)
    names = list(registry.personas.keys())
    assert result == names[0]


# ---- KeywordRouter (existing, regression) --------------------------------

def test_keyword_router_matches(registry):
    router = KeywordRouter()
    result = router.route("I have a bug in my app", [], registry)
    assert result == "tech"


def test_keyword_router_default_fallback(registry):
    router = KeywordRouter()
    result = router.route("just a general message", [], registry)
    names = list(registry.personas.keys())
    assert result == names[0]
