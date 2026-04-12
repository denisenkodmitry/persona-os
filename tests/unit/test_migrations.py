"""Unit tests for persona_os.migrations."""
from __future__ import annotations

import copy

from persona_os.migrations import (
    BUILTIN_MIGRATIONS,
    MigrationRunner,
)
from persona_os.migrations.builtin import M_0_1_0_to_0_2_0, M_0_2_0_to_0_3_0


def _raw_v010() -> dict:
    return {
        "metadata": {"name": "test", "version": "0.1.0"},
        "identity": {"role": "tester"},
        "style": {"tone": "friendly"},
        "rules": [],
    }


def _raw_v010_with_state() -> dict:
    raw = _raw_v010()
    raw["state"] = {
        "initial": "idle",
        "states": ["idle", "active"],
        "transitions": [
            {"from_state": "idle", "to_state": "active", True: "trigger"},
        ],
    }
    return raw


# -----------------------------------------------------------------------
# Individual migration tests
# -----------------------------------------------------------------------


def test_m010_to_020_adds_emotional():
    m = M_0_1_0_to_0_2_0()
    raw = _raw_v010()
    result, steps = m.up(raw)
    assert "emotional" in result
    assert any(s.path == "emotional" for s in steps)


def test_m010_to_020_emotional_already_present():
    raw = _raw_v010()
    raw["emotional"] = {"empathy": 0.9}
    result, steps = M_0_1_0_to_0_2_0().up(raw)
    assert result["emotional"]["empathy"] == 0.9
    assert not any(s.path == "emotional" for s in steps)


def test_m010_to_020_fixes_bool_on_key():
    raw = _raw_v010_with_state()
    result, steps = M_0_1_0_to_0_2_0().up(raw)
    t = result["state"]["transitions"][0]
    assert "on" in t
    assert True not in t
    assert any("on" in s.path for s in steps)


def test_m020_to_030_noop():
    raw = {"metadata": {"name": "test", "version": "0.2.0"}, "identity": {"role": "x"}}
    result, steps = M_0_2_0_to_0_3_0().up(raw)
    assert steps == []
    assert result == raw


def test_describe():
    assert M_0_1_0_to_0_2_0().describe()
    assert M_0_2_0_to_0_3_0().describe()


# -----------------------------------------------------------------------
# Runner tests
# -----------------------------------------------------------------------


def test_runner_full_chain():
    runner = MigrationRunner(BUILTIN_MIGRATIONS)
    raw = _raw_v010()
    result, report = runner.migrate(raw, target_version="0.3.0")
    assert result["metadata"]["version"] == "0.3.0"
    assert len(report.applied_migrations) == 2
    assert report.from_version == "0.1.0"
    assert report.to_version == "0.3.0"


def test_runner_partial_to_020():
    runner = MigrationRunner(BUILTIN_MIGRATIONS)
    raw = _raw_v010()
    result, report = runner.migrate(raw, target_version="0.2.0")
    assert result["metadata"]["version"] == "0.2.0"
    assert len(report.applied_migrations) == 1


def test_runner_already_at_target():
    runner = MigrationRunner(BUILTIN_MIGRATIONS)
    raw = {"metadata": {"name": "t", "version": "0.3.0"}, "identity": {"role": "x"}}
    result, report = runner.migrate(raw, target_version="0.3.0")
    assert not report.changed
    assert report.applied_migrations == []


def test_runner_default_target_is_latest():
    runner = MigrationRunner(BUILTIN_MIGRATIONS)
    raw = _raw_v010()
    _, report = runner.migrate(raw)
    assert report.to_version == "0.3.0"


def test_runner_does_not_mutate_input():
    runner = MigrationRunner(BUILTIN_MIGRATIONS)
    raw = _raw_v010()
    original = copy.deepcopy(raw)
    runner.migrate(raw, target_version="0.3.0")
    assert raw == original


def test_runner_register_custom():
    from persona_os.migrations.engine import Migration, MigrationStep

    class Custom(Migration):
        from_version = "0.3.0"
        to_version = "0.4.0"

        def describe(self) -> str:
            return "test"

        def up(self, raw):
            raw["custom"] = True
            return raw, [MigrationStep(path="custom", action="add", detail="added")]

    runner = MigrationRunner(BUILTIN_MIGRATIONS)
    runner.register(Custom())
    raw = _raw_v010()
    result, report = runner.migrate(raw, target_version="0.4.0")
    assert result.get("custom") is True
    assert len(report.applied_migrations) == 3


def test_available_versions():
    runner = MigrationRunner(BUILTIN_MIGRATIONS)
    versions = runner.available_versions()
    assert "0.1.0" in versions
    assert "0.2.0" in versions
    assert "0.3.0" in versions
