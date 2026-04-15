"""Tests for drift trend analysis (persona_os/drift/trends.py)."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from persona_os.drift.trends import (
    DriftTrendAnalyzer,
    TrendDirection,
    TrendWindow,
    _bucket_key,
    _compute_direction,
    _bucket_points,
)


# ---- _bucket_key --------------------------------------------------------

def test_bucket_key_hour():
    ts = datetime(2024, 3, 15, 14, 37, 55, tzinfo=UTC)
    key = _bucket_key(ts, TrendWindow.HOUR)
    assert key.hour == 14
    assert key.minute == 0
    assert key.second == 0


def test_bucket_key_day():
    ts = datetime(2024, 3, 15, 14, 37, 55, tzinfo=UTC)
    key = _bucket_key(ts, TrendWindow.DAY)
    assert key.day == 15
    assert key.hour == 0


def test_bucket_key_week():
    # 2024-03-15 is a Friday → week bucket starts on Monday 2024-03-11
    ts = datetime(2024, 3, 15, tzinfo=UTC)
    key = _bucket_key(ts, TrendWindow.WEEK)
    assert key.weekday() == 0  # Monday
    assert key.day == 11


# ---- _bucket_points ------------------------------------------------------

def _make_points(scores_by_day: dict[int, list[float]]) -> list[tuple[datetime, float]]:
    """day_offset → [scores]"""
    base = datetime(2024, 1, 1, tzinfo=UTC)
    pts = []
    for day, scores in scores_by_day.items():
        for s in scores:
            pts.append((base + timedelta(days=day), s))
    return pts


def test_bucket_points_groups_by_day():
    points = _make_points({0: [0.1, 0.2], 1: [0.3], 2: [0.0]})
    buckets = _bucket_points(points, TrendWindow.DAY)
    assert len(buckets) == 3
    assert buckets[0].run_count == 2
    assert buckets[1].run_count == 1


def test_bucket_points_statistics():
    points = _make_points({0: [0.0, 0.4, 0.2]})
    buckets = _bucket_points(points, TrendWindow.DAY)
    assert len(buckets) == 1
    b = buckets[0]
    assert b.avg_drift_score == pytest.approx(0.2, abs=0.001)
    assert b.max_drift_score == pytest.approx(0.4, abs=0.001)
    assert b.flagged_count == 2   # scores > 0.0
    assert b.flagged_rate == pytest.approx(2 / 3, abs=0.01)


# ---- _compute_direction --------------------------------------------------

def _make_buckets(avg_scores: list[float]):
    from persona_os.drift.trends import TrendBucket
    base = datetime(2024, 1, 1, tzinfo=UTC)
    return [
        TrendBucket(
            label=str(i),
            start=base + timedelta(days=i),
            end=base + timedelta(days=i + 1),
            run_count=1,
            avg_drift_score=s,
            max_drift_score=s,
            flagged_count=0,
            flagged_rate=0.0,
        )
        for i, s in enumerate(avg_scores)
    ]


def test_direction_improving():
    buckets = _make_buckets([0.5, 0.4, 0.3, 0.2])
    direction, slope = _compute_direction(buckets)
    assert direction == TrendDirection.IMPROVING
    assert slope is not None and slope < 0


def test_direction_deteriorating():
    buckets = _make_buckets([0.1, 0.2, 0.3, 0.4])
    direction, slope = _compute_direction(buckets)
    assert direction == TrendDirection.DETERIORATING
    assert slope is not None and slope > 0


def test_direction_stable():
    buckets = _make_buckets([0.2, 0.21, 0.19, 0.20])
    direction, _ = _compute_direction(buckets)
    assert direction == TrendDirection.STABLE


def test_direction_insufficient_data():
    direction, slope = _compute_direction(_make_buckets([0.3]))
    assert direction == TrendDirection.INSUFFICIENT_DATA
    assert slope is None

    direction2, _ = _compute_direction([])
    assert direction2 == TrendDirection.INSUFFICIENT_DATA


# ---- DriftTrendAnalyzer (with mock store) --------------------------------

class _FakeRun:
    def __init__(self, ts, score):
        self.timestamp = ts
        self.result = type("R", (), {"drift": type("D", (), {"overall_score": score})()})()


class _FakeStore:
    def __init__(self, runs):
        self._runs = runs

    def query(self, q):
        return self._runs


def test_analyzer_no_runs():
    store = _FakeStore([])
    analyzer = DriftTrendAnalyzer(store)
    report = analyzer.analyze()
    assert report.total_runs == 0
    assert report.direction == TrendDirection.INSUFFICIENT_DATA.value


def test_analyzer_basic():
    base = datetime(2024, 1, 1, tzinfo=UTC)
    runs = [
        _FakeRun(base + timedelta(days=0), 0.5),
        _FakeRun(base + timedelta(days=0), 0.3),
        _FakeRun(base + timedelta(days=1), 0.1),
        _FakeRun(base + timedelta(days=1), 0.05),
    ]
    store = _FakeStore(runs)
    analyzer = DriftTrendAnalyzer(store)
    report = analyzer.analyze(window=TrendWindow.DAY)
    assert report.total_runs == 4
    assert len(report.buckets) == 2
    assert report.direction == TrendDirection.IMPROVING.value


def test_analyzer_report_to_dict():
    store = _FakeStore([_FakeRun(datetime(2024, 1, 1, tzinfo=UTC), 0.2)])
    analyzer = DriftTrendAnalyzer(store)
    report = analyzer.analyze()
    d = report.to_dict()
    assert "direction" in d
    assert "buckets" in d
    assert "total_runs" in d
