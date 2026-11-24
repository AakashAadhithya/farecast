"""Unit tests: request transform, candidate predictors, pyfunc output, metrics."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from farecast.exceptions import FeatureError, TrainingError
from farecast.features.transform import FEATURES, build_model_input, group_contributions
from farecast.models.metrics import interval_coverage, regression_metrics
from farecast.models.predictors import PairMedianPredictor, RidgePredictor, make_predictor
from farecast.models.pyfunc_model import PREDICTION_COLUMNS, predict_frame


def test_u01_feature_columns_in_order(request_frame, artifacts):
    """Model input has exactly the FEATURES columns, in order, one row per request."""
    X = build_model_input(request_frame, artifacts)
    assert list(X.columns) == FEATURES
    assert len(X) == len(request_frame)
    assert not X.isna().any().any()


def test_u02_time_and_airport_features(request_frame, artifacts):
    """Hour, weekday, holiday and airport flags are derived correctly."""
    X = build_model_input(request_frame, artifacts)
    assert X.loc[0, "pickup_hour"] == 17
    assert X.loc[0, "pickup_dow"] == 4  # 14 March 2025 is a Friday
    assert X.loc[1, "is_holiday"] == 1  # 1 January
    assert X.loc[0, "do_is_airport"] == 1 and X.loc[1, "pu_is_airport"] == 1


def test_u03_unseen_pair_falls_back(request_frame, artifacts):
    """A zone pair missing from the pair table uses borough or global medians, never NaN."""
    X = build_model_input(request_frame, artifacts)
    assert X.loc[2, "pair_log_count"] == 0.0
    assert X.loc[2, "pair_median_fare"] > 0


def test_u04_timezone_aware_input_converted(artifacts):
    """A UTC timestamp is converted to New York local time before features are computed."""
    df = pd.DataFrame(
        {
            "pickup_zone_id": [161],
            "dropoff_zone_id": [230],
            "pickup_datetime": ["2025-03-14T21:30:00+00:00"],
            "passenger_count": [1],
        }
    )
    assert build_model_input(df, artifacts).loc[0, "pickup_hour"] == 17


def test_u05_missing_request_column_rejected(artifacts):
    """A request without a required field raises FeatureError."""
    with pytest.raises(FeatureError):
        build_model_input(pd.DataFrame({"pickup_zone_id": [1]}), artifacts)


@pytest.mark.parametrize("cls", [PairMedianPredictor, RidgePredictor])
def test_u06_contributions_sum_to_prediction(cls, trips, artifacts):
    """For every predictor, base + sum of contributions equals the prediction."""
    X = build_model_input(trips, artifacts)
    p = cls("fare").fit(X, trips["fare_target"])
    base, contribs = p.contributions(X.head(50))
    np.testing.assert_allclose(base + contribs.sum(axis=1), p.predict(X.head(50)), atol=1e-6)


def test_u07_lightgbm_shap_additive(trained):
    """LightGBM SHAP contributions add up to its predictions."""
    p, X = trained["predictors"]["fare"], trained["X_valid"].head(50)
    base, contribs = p.contributions(X)
    np.testing.assert_allclose(base + contribs.sum(axis=1), p.predict(X), atol=1e-4)
    assert set(group_contributions(contribs).columns) >= {"Route and distance", "Time of day"}


def test_u08_lightgbm_beats_baseline(trained, artifacts):
    """The trained model is more accurate than the zone-pair median baseline."""
    valid, X = trained["valid"], trained["X_valid"]
    base = PairMedianPredictor("fare").fit(X, valid["fare_target"])
    mae_model = regression_metrics(valid["fare_target"], trained["predictors"]["fare"].predict(X))[
        "mae"
    ]
    mae_base = regression_metrics(valid["fare_target"], base.predict(X))["mae"]
    assert mae_model < mae_base


def test_u09_unknown_candidate_rejected():
    with pytest.raises(TrainingError):
        make_predictor("xgboost", "fare", {})
    with pytest.raises(TrainingError):
        PairMedianPredictor("tip")


def test_u10_output_contract(trained):
    """The model output has every documented column, ranges contain the estimate, valid JSON."""
    out = predict_frame(trained["X_valid"].head(20), trained["predictors"], trained["intervals"])
    assert list(out.columns) == PREDICTION_COLUMNS
    assert (out["fare_low"] <= out["fare_estimate"]).all() and (
        out["fare_estimate"] <= out["fare_high"]
    ).all()
    assert (out["fare_estimate"] >= 3.0).all() and (out["duration_estimate"] >= 1.0).all()
    factors = json.loads(out["explanation"].iloc[0])
    assert 1 <= len(factors) <= 4 and {"factor", "impact"} <= set(factors[0])


def test_u11_explanations_can_be_skipped(trained):
    """Batch scoring with explain=False gives the same estimates without explanations."""
    X = trained["X_valid"].head(20)
    a = predict_frame(X, trained["predictors"], trained["intervals"], explain=True)
    b = predict_frame(X, trained["predictors"], trained["intervals"], explain=False)
    pd.testing.assert_series_equal(a["fare_estimate"], b["fare_estimate"])
    assert (b["explanation"] == "[]").all()


def test_u12_regression_metrics():
    m = regression_metrics([10, 20, 30], [12, 18, 30])
    assert m["mae"] == pytest.approx(4 / 3, abs=1e-3)
    assert m["rmse"] == pytest.approx(np.sqrt(8 / 3), abs=1e-3)
    assert interval_coverage([1, 5, 10], [0, 6, 9], [2, 7, 11]) == pytest.approx(2 / 3)
