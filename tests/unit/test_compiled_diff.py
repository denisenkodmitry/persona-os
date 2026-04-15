"""Tests for compiled instruction diff (persona_os/diff/compiled_diff.py)."""
from __future__ import annotations

import pytest
from typer.testing import CliRunner

from persona_os.cli.main import app
from persona_os.compiler.compiler import CompileContext, Compiler
from persona_os.diff.compiled_diff import (
    CompiledDiff,
    SectionChange,
    diff_compiled,
    summarize_compiled_diff,
)
from persona_os.spec.models import (
    BehaviorRule,
    Identity,
    Metadata,
    PersonaSpec,
    RuleScope,
    Style,
)

runner_cli = CliRunner()


# ---- helpers -------------------------------------------------------------

def _make_spec(name: str, rule_text: str = "be helpful") -> PersonaSpec:
    return PersonaSpec(
        metadata=Metadata(name=name, version="0.1.0"),
        identity=Identity(role="assistant"),
        style=Style(),
        rules=[BehaviorRule(id="r1", instruction=rule_text, scope=RuleScope.GENERAL)],
    )


def _compile(spec: PersonaSpec):
    return Compiler().compile(spec, CompileContext(signals=[], state=None, history_length=0))


# ---- diff_compiled -------------------------------------------------------

def test_identical_specs_produce_identical_diff():
    spec = _make_spec("same")
    ca = _compile(spec)
    cb = _compile(spec)
    report = diff_compiled(ca, cb)
    assert report.identical is True
    assert report.overall_similarity == pytest.approx(1.0)
    assert report.char_delta == 0


def test_different_rule_text_produces_diff():
    spec_a = _make_spec("A", "always be concise")
    spec_b = _make_spec("B", "always be extremely verbose and detailed")
    ca = _compile(spec_a)
    cb = _compile(spec_b)
    report = diff_compiled(ca, cb)
    assert report.identical is False
    assert report.overall_similarity < 1.0


def test_char_delta_sign():
    spec_short = _make_spec("short", "ok")
    spec_long = _make_spec("long", "be very thorough, detailed, and comprehensive in every response")
    ca = _compile(spec_short)
    cb = _compile(spec_long)
    report = diff_compiled(ca, cb)
    assert report.char_delta > 0   # longer instruction → positive delta
    assert report.total_chars_b > report.total_chars_a


def test_section_diffs_present():
    spec_a = _make_spec("A", "rule one")
    spec_b = _make_spec("B", "completely different rule text here")
    ca = _compile(spec_a)
    cb = _compile(spec_b)
    report = diff_compiled(ca, cb)
    changed = [d for d in report.section_diffs if d.change == SectionChange.CHANGED]
    assert len(changed) > 0
    for c in changed:
        assert c.similarity is not None
        assert 0.0 <= c.similarity <= 1.0


def test_mode_delta_tracked(support_persona):
    """Adding a mode should show up in modes_added."""
    from persona_os.spec.models import BehaviorRule, Mode, RuleScope

    spec_with_mode = support_persona.model_copy(
        update={
            "modes": list(support_persona.modes) + [
                Mode(
                    name="extra_mode",
                    activate_when=["always_on"],
                    rules=[BehaviorRule(id="em1", instruction="extra", scope=RuleScope.GENERAL)],
                )
            ]
        }
    )
    ca = _compile(support_persona)
    # Compile with extra_mode active by providing its signal
    ctx_b = CompileContext(signals=["always_on"], state=None, history_length=0)
    cb = Compiler().compile(spec_with_mode, ctx_b)
    report = diff_compiled(ca, cb)
    assert "extra_mode" in report.modes_added


# ---- summarize_compiled_diff ---------------------------------------------

def test_summarize_identical():
    spec = _make_spec("x")
    ca = _compile(spec)
    summary = summarize_compiled_diff(diff_compiled(ca, ca))
    assert "identical" in summary.lower()


def test_summarize_different():
    spec_a = _make_spec("A", "short rule")
    spec_b = _make_spec("B", "a completely different and much longer rule instruction text here")
    report = diff_compiled(_compile(spec_a), _compile(spec_b))
    summary = summarize_compiled_diff(report)
    assert "similarity" in summary.lower() or "%" in summary


# ---- CLI integration -----------------------------------------------------

def test_diff_semantic_cli(support_persona_path):
    result = runner_cli.invoke(
        app, ["diff", str(support_persona_path), str(support_persona_path), "--semantic"]
    )
    assert result.exit_code == 0
    assert "identical" in result.output.lower()


def test_diff_semantic_cli_json(support_persona_path):
    result = runner_cli.invoke(
        app, ["diff", str(support_persona_path), str(support_persona_path), "--semantic", "--json"]
    )
    assert result.exit_code == 0
    import json
    data = json.loads(result.output)
    assert "overall_similarity" in data
    assert data["overall_similarity"] == pytest.approx(1.0)
