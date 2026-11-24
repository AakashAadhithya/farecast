"""The deployable FareCast model: an MLflow pyfunc that takes raw trip requests.

MLflow serves this class behind ``mlflow models serve``. Because the feature transform
lives inside the model, a client sends only the four request fields; the model handles
feature lookup, prediction, the fare/duration range and the explanation.

Input columns:  pickup_zone_id, dropoff_zone_id, pickup_datetime (ISO string), passenger_count
Output columns: fare_estimate, fare_low, fare_high,
                duration_estimate, duration_low, duration_high,
                fare_baseline, explanation (JSON list of {"factor", "impact"}),
                model_run_id (the MLflow training run, so every served answer is traceable)
"""

from __future__ import annotations

import json
from typing import Any

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd

from farecast.features.transform import FeatureArtifacts, build_model_input, group_contributions

MIN_FARE = 3.0
MIN_DURATION = 1.0
TOP_FACTORS = 4

PREDICTION_COLUMNS = [
    "fare_estimate",
    "fare_low",
    "fare_high",
    "duration_estimate",
    "duration_low",
    "duration_high",
    "fare_baseline",
    "explanation",
]
OUTPUT_COLUMNS = PREDICTION_COLUMNS + ["model_run_id"]


class FareCastModel(mlflow.pyfunc.PythonModel):
    """MLflow pyfunc wrapper around the selected fare and duration predictors."""

    def load_context(self, context: Any) -> None:
        """Called once when the model is loaded: read the predictors and lookup tables."""
        bundle = joblib.load(context.artifacts["bundle"])
        self.predictors = bundle["predictors"]
        self.intervals = bundle["intervals"]
        self.meta = bundle["meta"]
        self.features = FeatureArtifacts.load(context.artifacts["feature_artifacts"])

    def predict(
        self, context: Any, model_input: pd.DataFrame, params: dict | None = None
    ) -> pd.DataFrame:
        """Predict fare and duration for each request row.

        ``params={"explain": False}`` skips the explanations. Exact SHAP values cost far more
        than the prediction itself, so batch scoring (evaluation, drift) turns them off;
        interactive requests from the app keep them on (the default).
        """
        explain_flag = True if not params else bool(params.get("explain", True))
        X = build_model_input(model_input.reset_index(drop=True), self.features)
        out = predict_frame(X, self.predictors, self.intervals, explain=explain_flag)
        out["model_run_id"] = str(getattr(self, "meta", {}).get("run_id", ""))
        return out[OUTPUT_COLUMNS]


def predict_frame(
    X: pd.DataFrame, predictors: dict, intervals: dict, explain: bool = True
) -> pd.DataFrame:
    """Shared by the pyfunc model, evaluation and drift: features -> prediction columns."""
    out = pd.DataFrame(index=X.index)
    for target, minimum in (("fare", MIN_FARE), ("duration", MIN_DURATION)):
        point = np.maximum(predictors[target].predict(X), minimum)
        lo, hi = intervals[target]
        out[f"{target}_estimate"] = np.round(point, 2)
        out[f"{target}_low"] = np.round(np.maximum(point + lo, minimum), 2)
        out[f"{target}_high"] = np.round(np.maximum(point + hi, point), 2)

    if explain:
        base, contribs = predictors["fare"].contributions(X)
        out["fare_baseline"] = np.round(base, 2)
        out["explanation"] = explain_groups(group_contributions(contribs))
    else:
        out["fare_baseline"] = 0.0
        out["explanation"] = "[]"
    return out[PREDICTION_COLUMNS]


def explain_groups(grouped: pd.DataFrame) -> list[str]:
    """The largest factors behind each fare, as JSON strings (MLflow outputs are scalars).

    For every row, factor groups are ranked by the size of their impact in dollars and the
    top ``TOP_FACTORS`` are kept, e.g. [{"factor": "Route and distance", "impact": 12.4}, ...].
    """
    names = list(grouped.columns)
    values = grouped.to_numpy(dtype=float)
    order = np.argsort(-np.abs(values), axis=1)[:, :TOP_FACTORS]
    explanations = []
    for row_values, row_order in zip(values, order, strict=True):
        factors = [
            {"factor": names[j], "impact": round(float(row_values[j]), 2)}
            for j in row_order
            if abs(row_values[j]) >= 0.01
        ]
        explanations.append(json.dumps(factors))
    return explanations
