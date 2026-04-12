"""Tests for the pluggable SignalInferer protocol."""
from __future__ import annotations

from persona_os.adapters.mock import MockAdapter
from persona_os.runtime.engine import Runtime, RuntimeConfig
from persona_os.utils.signals import (
    CompositeSignalInferer,
    DefaultSignalInferer,
    KeywordSignalInferer,
    SignalInferer,
    infer_signals,
)


# ---------------------------------------------------------------------------
# Backward-compat surface
# ---------------------------------------------------------------------------


def test_module_function_still_works() -> None:
    # The old import path must keep working unchanged.
    assert "user_angry" in infer_signals("I'm furious!", history_length=0)


def test_default_inferer_satisfies_protocol() -> None:
    inferer = DefaultSignalInferer()
    # runtime_checkable Protocol — isinstance must succeed
    assert isinstance(inferer, SignalInferer)
    assert "question" in inferer.infer("Is this on?", 0)


# ---------------------------------------------------------------------------
# Composition primitives
# ---------------------------------------------------------------------------


class _StaticInferer:
    """Tiny custom inferer used to verify the protocol contract."""

    def infer(self, user_text: str, history_length: int = 0) -> list[str]:
        return ["custom"]


def test_static_inferer_is_protocol_compatible() -> None:
    inferer = _StaticInferer()
    assert isinstance(inferer, SignalInferer)


def test_keyword_inferer_emits_on_match() -> None:
    inferer = KeywordSignalInferer({"billing": ["invoice", "charge"]})
    assert inferer.infer("about my invoice today", 0) == ["billing"]
    assert inferer.infer("nothing relevant", 0) == []


def test_composite_inferer_unions_outputs() -> None:
    composite = CompositeSignalInferer(
        DefaultSignalInferer(),
        KeywordSignalInferer({"billing": ["charge"]}),
    )
    out = composite.infer("I'm furious about the charge!", 0)
    assert "user_angry" in out
    assert "billing" in out
    # output is sorted+deduped
    assert out == sorted(set(out))


# ---------------------------------------------------------------------------
# Runtime integration
# ---------------------------------------------------------------------------


def test_runtime_uses_default_inferer_when_unset(support_persona) -> None:
    adapter = MockAdapter(default="ok")
    runtime = Runtime(support_persona, adapter)
    result = runtime.step("This is the WORST experience EVER!")
    # The default inferer flags angry users via _SHOUT
    assert "user_angry" in result.compiled.signals


def test_runtime_uses_custom_inferer(support_persona) -> None:
    adapter = MockAdapter(default="ok")
    runtime = Runtime(
        support_persona,
        adapter,
        RuntimeConfig(signal_inferer=_StaticInferer()),
    )
    result = runtime.step("anything goes")
    assert "custom" in result.compiled.signals
    # And the default heuristics did NOT run, so 'user_angry' shouldn't
    # appear from a calm message.
    assert "user_angry" not in result.compiled.signals


def test_runtime_combines_custom_inferer_with_extra_signals(support_persona) -> None:
    adapter = MockAdapter(default="ok")
    runtime = Runtime(
        support_persona,
        adapter,
        RuntimeConfig(
            signal_inferer=KeywordSignalInferer({"billing": ["invoice"]}),
            extra_signals=["forced_signal"],
        ),
    )
    result = runtime.step("question about my invoice")
    assert "billing" in result.compiled.signals
    assert "forced_signal" in result.compiled.signals


async def test_async_runtime_respects_custom_inferer(support_persona) -> None:
    from persona_os.runtime.async_engine import AsyncRuntime

    runtime = AsyncRuntime(
        support_persona,
        MockAdapter(default="ok"),
        RuntimeConfig(signal_inferer=_StaticInferer()),
    )
    result = await runtime.step("hi")
    assert "custom" in result.compiled.signals
