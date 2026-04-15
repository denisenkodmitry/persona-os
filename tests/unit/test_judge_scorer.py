"""Tests for LLM-as-a-judge scorer (persona_os/bench/judge.py)."""
from __future__ import annotations

import pytest

from persona_os.adapters.mock import MockAdapter
from persona_os.bench.judge import JudgeConfig, JudgeScorer, JudgeVerdict, _parse_judge_response
from persona_os.testing.framework import BehaviorTest, BehaviorTestRunner, BehaviorTestSuite
from persona_os.spec.models import Identity, Metadata, PersonaSpec, Style


# ---- _parse_judge_response -----------------------------------------------

def test_parse_clean_json():
    score, reasoning = _parse_judge_response('{"score": 0.9, "reasoning": "looks great"}')
    assert score == pytest.approx(0.9)
    assert reasoning == "looks great"


def test_parse_json_with_fences():
    text = '```json\n{"score": 0.3, "reasoning": "partially met"}\n```'
    score, reasoning = _parse_judge_response(text)
    assert score == pytest.approx(0.3)
    assert "partially" in reasoning


def test_parse_clamps_score():
    score, _ = _parse_judge_response('{"score": 1.5, "reasoning": "?"}')
    assert score == pytest.approx(1.0)
    score2, _ = _parse_judge_response('{"score": -0.5, "reasoning": "?"}')
    assert score2 == pytest.approx(0.0)


def test_parse_fallback_regex():
    score, reasoning = _parse_judge_response('score is "score": 0.7 and some text')
    assert score == pytest.approx(0.7)


def test_parse_unparseable_returns_zero():
    score, reasoning = _parse_judge_response("gibberish no json here")
    assert score == 0.0
    assert "unparseable" in reasoning


# ---- JudgeScorer ---------------------------------------------------------

def test_judge_scorer_pass(support_persona):
    """Score=1.0 mock → verdict is passed."""
    adapter = MockAdapter(default='{"score": 1.0, "reasoning": "criterion fully met"}')
    scorer = JudgeScorer(adapter)
    verdict = scorer.score("hello", "I am happy to help you!", "The response is helpful")
    assert isinstance(verdict, JudgeVerdict)
    assert verdict.passed is True
    assert verdict.score == pytest.approx(1.0)
    assert verdict.criterion == "The response is helpful"


def test_judge_scorer_fail():
    """Score=0.1 mock → verdict is failed."""
    adapter = MockAdapter(default='{"score": 0.1, "reasoning": "criterion not met"}')
    scorer = JudgeScorer(adapter, config=JudgeConfig(threshold=0.7))
    verdict = scorer.score("I am angry", "Here is information.", "The response acknowledges frustration")
    assert verdict.passed is False
    assert verdict.score == pytest.approx(0.1)


def test_judge_scorer_threshold():
    """Custom threshold changes pass/fail boundary."""
    adapter = MockAdapter(default='{"score": 0.6, "reasoning": "ok"}')
    # threshold=0.5 → passes
    scorer_low = JudgeScorer(adapter, config=JudgeConfig(threshold=0.5))
    assert scorer_low.score("u", "a", "c").passed is True
    # threshold=0.8 → fails
    scorer_high = JudgeScorer(adapter, config=JudgeConfig(threshold=0.8))
    assert scorer_high.score("u", "a", "c").passed is False


def test_judge_scorer_score_all():
    adapter = MockAdapter(default='{"score": 0.9, "reasoning": "good"}')
    scorer = JudgeScorer(adapter)
    verdicts = scorer.score_all("user msg", "assistant msg", ["c1", "c2", "c3"])
    assert len(verdicts) == 3
    assert all(v.passed for v in verdicts)


# ---- Integration with BehaviorTestRunner ---------------------------------

@pytest.fixture
def tiny_spec():
    return PersonaSpec(
        metadata=Metadata(name="tiny", version="0.1.0"),
        identity=Identity(role="helper"),
        style=Style(),
    )


def test_runner_judge_assertions_pass(tiny_spec):
    """judge_assertions are evaluated when scorer is provided and pass."""
    adapter = MockAdapter(default="I'm happy to help you today!")
    judge_adapter = MockAdapter(default='{"score": 1.0, "reasoning": "criterion met"}')
    scorer = JudgeScorer(judge_adapter)

    suite = BehaviorTestSuite(
        name="s",
        tests=[
            BehaviorTest(
                id="j1",
                user="hello",
                judge_assertions=["The response is friendly"],
            )
        ],
    )
    runner = BehaviorTestRunner(tiny_spec, adapter, judge_scorer=scorer)
    results = runner.run(suite)
    assert results[0].passed is True


def test_runner_judge_assertions_fail(tiny_spec):
    """judge_assertions fail when scorer returns low score."""
    adapter = MockAdapter(default="Here is some data.")
    judge_adapter = MockAdapter(default='{"score": 0.1, "reasoning": "not empathetic"}')
    scorer = JudgeScorer(judge_adapter)

    suite = BehaviorTestSuite(
        name="s",
        tests=[
            BehaviorTest(
                id="j2",
                user="I'm frustrated",
                judge_assertions=["The response acknowledges user frustration"],
            )
        ],
    )
    runner = BehaviorTestRunner(tiny_spec, adapter, judge_scorer=scorer)
    results = runner.run(suite)
    assert results[0].passed is False
    assert any("judge:" in e for e in results[0].errors)


def test_runner_judge_assertions_skipped_without_scorer(tiny_spec):
    """judge_assertions without scorer add a warning error, not a pass."""
    adapter = MockAdapter(default="OK")
    suite = BehaviorTestSuite(
        name="s",
        tests=[
            BehaviorTest(
                id="j3",
                user="test",
                judge_assertions=["Some criterion"],
            )
        ],
    )
    runner = BehaviorTestRunner(tiny_spec, adapter)  # no judge_scorer
    results = runner.run(suite)
    assert results[0].passed is False
    assert any("skipped" in e for e in results[0].errors)


def test_runner_no_judge_assertions_unaffected(tiny_spec):
    """Tests without judge_assertions are unaffected by scorer presence."""
    from persona_os.testing.framework import Assertion

    adapter = MockAdapter(default="hello world")
    suite = BehaviorTestSuite(
        name="s",
        tests=[
            BehaviorTest(
                id="plain",
                user="hi",
                assertions=[Assertion(contains=["hello"])],
            )
        ],
    )
    runner = BehaviorTestRunner(tiny_spec, adapter)
    results = runner.run(suite)
    assert results[0].passed is True
