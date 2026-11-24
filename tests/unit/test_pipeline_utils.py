"""Unit tests: drift statistics, config access and stage tracking."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from farecast import tracking
from farecast.config import load_params, require
from farecast.exceptions import ConfigError
from farecast.monitoring.drift import psi_continuous, psi_discrete


def test_u13_psi_identical_is_zero():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=5000))
    assert psi_continuous(a, a, bins=10) == pytest.approx(0.0, abs=1e-6)
    cats = pd.Series(rng.integers(0, 24, 5000))
    assert psi_discrete(cats, cats) == pytest.approx(0.0, abs=1e-6)


def test_u14_psi_detects_shift():
    """A one-standard-deviation shift gives PSI well above the 0.2 alert threshold."""
    rng = np.random.default_rng(1)
    a, b = pd.Series(rng.normal(size=5000)), pd.Series(rng.normal(loc=1.0, size=5000))
    assert psi_continuous(a, b, bins=10) > 0.2
    night = pd.Series(rng.choice([0, 1, 2, 3], 5000))
    day = pd.Series(rng.choice([12, 13, 14, 15], 5000))
    assert psi_discrete(night, day) > 1.0


def test_u18_missing_param_has_clear_error(tmp_path):
    p = tmp_path / "params.yaml"
    p.write_text("data: {}\n")
    with pytest.raises(ConfigError, match="data.train_months"):
        require(load_params(p), "data.train_months")
    with pytest.raises(ConfigError):
        load_params(tmp_path / "missing.yaml")


def test_u19_track_stage_records_success_and_failure(tmp_path, monkeypatch):
    runs = tmp_path / "runs.jsonl"
    monkeypatch.setattr(tracking, "RUNS_FILE", runs)
    with tracking.track_stage("demo") as run:
        run.set_rows(rows_in=1000, rows_out=900)
    with pytest.raises(ValueError), tracking.track_stage("broken"):
        raise ValueError("bad input\nwith a long second line")
    ok, failed = (json.loads(line) for line in runs.read_text().splitlines())
    assert ok["status"] == "success" and ok["rows_in"] == 1000 and ok["throughput_rows_per_s"] > 0
    assert failed["status"] == "failed" and failed["error"] == "ValueError: bad input"


def test_u20_drift_baseline_follows_recency_weights():
    """The drift baseline is resampled with the training recency weights (recent rows dominate)."""
    from farecast.monitoring.drift import baseline_sample

    df = pd.DataFrame(
        {"age_days": [0] * 100 + [300] * 900, "fare_target": [50.0] * 100 + [20.0] * 900}
    )
    sample = baseline_sample(df, half_life=30)
    assert (sample["fare_target"] == 50.0).mean() > 0.95
    assert len(baseline_sample(df, half_life=0)) == len(df)
