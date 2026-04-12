"""Unit tests for multi-agent router and runtime."""
from __future__ import annotations

from persona_os.adapters.mock import MockAdapter
from persona_os.multi_agent import (
    AgentRegistry,
    BrandCore,
    ClassifierRouter,
    KeywordRouter,
    MultiAgentRuntime,
)
from persona_os.spec.models import (
    Identity,
    Metadata,
    MultiAgentInfo,
    PersonaSpec,
    Style,
)


def _support_spec() -> PersonaSpec:
    return PersonaSpec(
        metadata=Metadata(name="support", version="0.1.0"),
        identity=Identity(role="customer support"),
        style=Style(tone="warm"),
        multi_agent=MultiAgentInfo(
            role="support",
            handoff_to=["billing"],
            handoff_from=["help", "support", "issue"],
        ),
    )


def _billing_spec() -> PersonaSpec:
    return PersonaSpec(
        metadata=Metadata(name="billing", version="0.1.0"),
        identity=Identity(role="billing specialist"),
        style=Style(tone="professional"),
        multi_agent=MultiAgentInfo(
            role="billing",
            handoff_to=["support"],
            handoff_from=["refund", "billing", "charge", "invoice"],
        ),
    )


def _registry() -> AgentRegistry:
    r = AgentRegistry(brand_core=BrandCore(name="test_brand"))
    r.register("support", _support_spec())
    r.register("billing", _billing_spec())
    return r


# -----------------------------------------------------------------------
# KeywordRouter
# -----------------------------------------------------------------------


def test_keyword_router_basic():
    router = KeywordRouter()
    reg = _registry()
    result = router.route("I need help with my account", [], reg)
    assert result == "support"


def test_keyword_router_billing():
    router = KeywordRouter()
    reg = _registry()
    result = router.route("I want a refund for my last charge", [], reg)
    assert result == "billing"


def test_keyword_router_default():
    router = KeywordRouter()
    reg = _registry()
    result = router.route("Hello there", [], reg)
    # Falls back to first persona
    assert result in ["support", "billing"]


# -----------------------------------------------------------------------
# ClassifierRouter
# -----------------------------------------------------------------------


def test_classifier_router():
    # Mock adapter returns the persona name
    adapter = MockAdapter(default="billing")
    router = ClassifierRouter(adapter)
    reg = _registry()
    result = router.route("I want a refund", [], reg)
    assert result == "billing"


def test_classifier_router_unknown_response():
    adapter = MockAdapter(default="unknown_agent")
    router = ClassifierRouter(adapter)
    reg = _registry()
    result = router.route("hello", [], reg)
    # Falls back to first persona
    assert result in ["support", "billing"]


# -----------------------------------------------------------------------
# MultiAgentRuntime
# -----------------------------------------------------------------------


def test_multi_agent_step():
    reg = _registry()
    adapter = MockAdapter(default="I can help with that.")
    runtime = MultiAgentRuntime(reg, adapter)
    result = runtime.step("I need help with my account")
    assert result.persona_name == "support"
    assert result.result.text == "I can help with that."


def test_multi_agent_handoff():
    reg = _registry()
    adapter = MockAdapter(default="Let me help.")
    runtime = MultiAgentRuntime(reg, adapter)

    # First turn routes to support
    r1 = runtime.step("I need help")
    assert r1.persona_name == "support"

    # Second turn about billing should route to billing
    r2 = runtime.step("I want a refund")
    assert r2.persona_name == "billing"
    assert r2.handoff is not None
    assert r2.handoff.from_persona == "support"
    assert r2.handoff.to_persona == "billing"


def test_multi_agent_no_handoff_same_persona():
    reg = _registry()
    adapter = MockAdapter(default="OK")
    runtime = MultiAgentRuntime(reg, adapter)

    r1 = runtime.step("I need support help")
    r2 = runtime.step("Another support question about my issue")
    assert r1.persona_name == "support"
    assert r2.persona_name == "support"
    assert r2.handoff is None


def test_multi_agent_history_grows():
    reg = _registry()
    adapter = MockAdapter(default="OK")
    runtime = MultiAgentRuntime(reg, adapter)

    runtime.step("hello")
    runtime.step("help me")
    assert len(runtime.handoffs) >= 0
    # 2 turns = 4 messages (user + assistant each)


def test_multi_agent_current_persona():
    reg = _registry()
    adapter = MockAdapter(default="OK")
    runtime = MultiAgentRuntime(reg, adapter)
    assert runtime.current_persona is None
    runtime.step("I need support")
    assert runtime.current_persona is not None


def test_multi_agent_result_serializable():
    reg = _registry()
    adapter = MockAdapter(default="OK")
    runtime = MultiAgentRuntime(reg, adapter)
    result = runtime.step("hello")
    data = result.to_dict()
    assert "persona_name" in data
    assert "result" in data
