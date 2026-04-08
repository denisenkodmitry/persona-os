"""Tests for the compiler pipeline."""
from __future__ import annotations

from persona_os.compiler.compiler import CompileContext, Compiler


def test_compile_minimal_no_signals(minimal_spec):
    compiled = Compiler().compile(minimal_spec)
    assert compiled.persona_name == "t"
    # r1 has no `when` -> always active
    assert "r1" in compiled.active_rule_ids
    # r2 requires expert_mode -> not active
    assert "r2" not in compiled.active_rule_ids
    assert compiled.active_state == "triage"
    assert compiled.active_mode_names == []


def test_compile_with_mode_activation(minimal_spec):
    compiled = Compiler().compile(minimal_spec, CompileContext(signals=["user_angry"]))
    assert "calm" in compiled.active_mode_names
    # mode rule is appended
    assert "cm1" in compiled.active_rule_ids


def test_compile_state_transition(minimal_spec):
    compiled = Compiler().compile(
        minimal_spec, CompileContext(state="triage", signals=["resolved"])
    )
    assert compiled.active_state == "resolved"
    assert any("triage -> resolved" in e for e in compiled.state_explanations)


def test_compile_renders_instructions(minimal_spec):
    compiled = Compiler().compile(minimal_spec)
    instr = compiled.system_instruction
    assert "tester" in instr.lower()
    assert "r1" in instr  # rule id rendered


def test_rule_when_expert_mode(minimal_spec):
    compiled = Compiler().compile(minimal_spec, CompileContext(signals=["expert_mode"]))
    # `expert_mode` is not a mode in this spec, so r2 with when=[expert_mode]
    # is selected only if any active mode or state matches. We need to also
    # treat the signal as a context token; for the minimal spec, r2 should
    # NOT activate because we use mode names + state, not raw signals. This
    # asserts the documented behavior.
    assert "r2" not in compiled.active_rule_ids


def test_signals_recorded(minimal_spec):
    compiled = Compiler().compile(minimal_spec, CompileContext(signals=["user_angry", "urgent"]))
    assert set(compiled.signals) == {"user_angry", "urgent"}
