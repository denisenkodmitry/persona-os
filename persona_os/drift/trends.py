"""Drift trend analysis over stored run history.

Reads persisted :class:`StoredRun` records from an artifact store, buckets
them by time window, and computes drift score statistics per bucket to show
whether behavioral consistency is improving, deteriorating, or stable.

CLI::

    persona drift-trends store.jsonl
    persona drift-trends store.jsonl --window hour --persona support-agent

Python::

    from persona_os.drift.trends import DriftTrendAnalyzer, TrendWindow
    from persona_os.history.jsonl_store import JSONLArtifactStore

    store = JSONLArtifactStore("sessions.jsonl")
    analyzer = DriftTrendAnalyzer(store)
    report = analyzer.analyze(window=TrendWindow.DAY)
    print(report.direction)   # "improving" | "deteriorating" | "stable" | "insufficient_data"
"""
from __future__ import annotations

import statistics
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class TrendWindow(str, Enum):
    HOUR = "hour"
    DAY = "day"
    WEEK = "week"


class TrendBucket(BaseModel):
    """Statistics for one time bucket."""

    model_config = ConfigDict(extra="forbid")

    label: str          # human-readable bucket label, e.g. "2024-01-15"
    start: datetime
    end: datetime
    run_count: int
    avg_drift_score: float
    max_drift_score: float
    flagged_count: int  # runs with drift_score > 0.0
    flagged_rate: float  # flagged_count / run_count


class TrendDirection(str, Enum):
    IMPROVING = "improving"
    DETERIORATING = "deteriorating"
    STABLE = "stable"
    INSUFFICIENT_DATA = "insufficient_data"


class DriftTrendReport(BaseModel):
    """Drift trend over a time range, broken into buckets."""

    model_config = ConfigDict(extra="forbid")

    persona_name: str | None = None
    window: str
    total_runs: int
    buckets: list[TrendBucket] = Field(default_factory=list)
    direction: str  # TrendDirection value
    trend_slope: float | None = None   # avg_drift delta per bucket (positive = worsening)
    first_avg: float | None = None
    last_avg: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


class DriftTrendAnalyzer:
    """Compute drift trends from an artifact store."""

    # Minimum buckets needed to compute a meaningful trend
    _MIN_BUCKETS = 2

    def __init__(self, store: Any) -> None:  # store: ArtifactStore
        self._store = store

    def analyze(
        self,
        window: TrendWindow = TrendWindow.DAY,
        persona_name: str | None = None,
        persona_version: str | None = None,
        limit: int = 1000,
    ) -> DriftTrendReport:
        """Load runs from the store and compute drift trend buckets.

        Args:
            window:           Bucket size (hour, day, week).
            persona_name:     Filter to a specific persona name.
            persona_version:  Filter to a specific version.
            limit:            Max runs to load (newest first).
        """
        from persona_os.history.store import RunQuery

        q = RunQuery(
            persona_name=persona_name,
            persona_version=persona_version,
            limit=limit,
        )
        runs = self._store.query(q)

        # Collect (timestamp, drift_score) pairs; skip runs without drift
        points: list[tuple[datetime, float]] = []
        for run in runs:
            score = run.result.drift.overall_score if run.result.drift else 0.0
            ts = run.timestamp.replace(tzinfo=UTC) if run.timestamp.tzinfo is None else run.timestamp
            points.append((ts, score))

        if not points:
            return DriftTrendReport(
                persona_name=persona_name,
                window=window.value,
                total_runs=0,
                direction=TrendDirection.INSUFFICIENT_DATA.value,
            )

        buckets = _bucket_points(points, window)
        direction, slope = _compute_direction(buckets)

        first_avg = buckets[0].avg_drift_score if buckets else None
        last_avg = buckets[-1].avg_drift_score if buckets else None

        return DriftTrendReport(
            persona_name=persona_name,
            window=window.value,
            total_runs=len(points),
            buckets=buckets,
            direction=direction.value,
            trend_slope=slope,
            first_avg=first_avg,
            last_avg=last_avg,
        )


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _bucket_key(ts: datetime, window: TrendWindow) -> datetime:
    """Truncate a timestamp to the start of its bucket."""
    if window == TrendWindow.HOUR:
        return ts.replace(minute=0, second=0, microsecond=0)
    if window == TrendWindow.DAY:
        return ts.replace(hour=0, minute=0, second=0, microsecond=0)
    # week — truncate to Monday
    days_since_monday = ts.weekday()
    monday = ts - timedelta(days=days_since_monday)
    return monday.replace(hour=0, minute=0, second=0, microsecond=0)


def _bucket_label(start: datetime, window: TrendWindow) -> str:
    if window == TrendWindow.HOUR:
        return start.strftime("%Y-%m-%d %H:00")
    if window == TrendWindow.DAY:
        return start.strftime("%Y-%m-%d")
    return f"week of {start.strftime('%Y-%m-%d')}"


def _bucket_end(start: datetime, window: TrendWindow) -> datetime:
    if window == TrendWindow.HOUR:
        return start + timedelta(hours=1)
    if window == TrendWindow.DAY:
        return start + timedelta(days=1)
    return start + timedelta(weeks=1)


def _bucket_points(
    points: list[tuple[datetime, float]],
    window: TrendWindow,
) -> list[TrendBucket]:
    """Group (timestamp, score) pairs into sorted time buckets."""
    grouped: dict[datetime, list[float]] = defaultdict(list)
    for ts, score in points:
        key = _bucket_key(ts, window)
        grouped[key].append(score)

    buckets: list[TrendBucket] = []
    for start_ts in sorted(grouped):
        scores = grouped[start_ts]
        avg = statistics.mean(scores)
        max_score = max(scores)
        flagged = sum(1 for s in scores if s > 0.0)
        buckets.append(
            TrendBucket(
                label=_bucket_label(start_ts, window),
                start=start_ts,
                end=_bucket_end(start_ts, window),
                run_count=len(scores),
                avg_drift_score=round(avg, 4),
                max_drift_score=round(max_score, 4),
                flagged_count=flagged,
                flagged_rate=round(flagged / len(scores), 4),
            )
        )
    return buckets


def _compute_direction(
    buckets: list[TrendBucket],
) -> tuple[TrendDirection, float | None]:
    """Compute trend direction and slope from bucket averages."""
    if len(buckets) < 2:
        return TrendDirection.INSUFFICIENT_DATA, None

    avgs = [b.avg_drift_score for b in buckets]
    # Simple linear slope: average delta between consecutive buckets
    deltas = [avgs[i + 1] - avgs[i] for i in range(len(avgs) - 1)]
    slope = statistics.mean(deltas)

    # Thresholds: ±0.02 per bucket = meaningful trend
    if slope > 0.02:
        return TrendDirection.DETERIORATING, round(slope, 4)
    if slope < -0.02:
        return TrendDirection.IMPROVING, round(slope, 4)
    return TrendDirection.STABLE, round(slope, 4)


__all__ = ["DriftTrendAnalyzer", "DriftTrendReport", "TrendBucket", "TrendWindow"]
