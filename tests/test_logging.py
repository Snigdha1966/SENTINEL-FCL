"""Tests for the run-logging convention helpers (Section 5)."""
import re

import pytest

from sentinel.utils.logging import MODULE_TAGS, RunPaths, iso_timestamp, run_timestamp


def test_run_timestamp_format():
    assert re.fullmatch(r"\d{8}-\d{6}", run_timestamp())


def test_iso_timestamp_has_timezone():
    # ISO 8601 with offset, e.g. 2026-07-03T14:30:05+05:30
    assert re.search(r"[+-]\d{2}:\d{2}$", iso_timestamp())


def test_runpaths_layout(tmp_path):
    rp = RunPaths(module="M2_online_learner", run_id="20260703-143005", root=tmp_path)
    assert rp.checkpoints == tmp_path / "checkpoints" / "M2_online_learner" / "20260703-143005"
    assert rp.results == tmp_path / "results" / "M2_online_learner" / "20260703-143005"


def test_runpaths_rejects_bad_module(tmp_path):
    with pytest.raises(ValueError):
        RunPaths(module="not_a_module", root=tmp_path)


def test_all_expected_module_tags_present():
    assert {"M0_infra", "M1_drift_sentinel", "M2_online_learner", "M3_prototype_memory",
            "M4_aggregation", "M5_explainability", "M6_anomaly_head", "eval"} == MODULE_TAGS
