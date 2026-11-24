"""Integration test: package the model as an MLflow pyfunc, reload it, and predict from raw
requests, the same path the model server uses."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow.pyfunc
import pandas as pd
import pytest
from mlflow.models import infer_signature

from farecast.models.pyfunc_model import OUTPUT_COLUMNS, FareCastModel

pytestmark = pytest.mark.integration
SRC = Path(__file__).resolve().parents[2] / "src" / "farecast"
RUN_ID = "0123456789abcdef0123456789abcdef"


@pytest.fixture(scope="module")
def saved_model(trained, artifacts, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("model")
    joblib.dump(
        {
            "predictors": trained["predictors"],
            "intervals": trained["intervals"],
            "meta": {"run_id": RUN_ID},
        },
        tmp / "bundle.joblib",
    )
    artifacts.save(tmp / "feature_artifacts")
    example = pd.DataFrame(
        {
            "pickup_zone_id": [161],
            "dropoff_zone_id": [132],
            "pickup_datetime": ["2025-03-14T17:30:00"],
            "passenger_count": [1],
        }
    )
    model = FareCastModel()
    model.predictors, model.intervals, model.features = (
        trained["predictors"],
        trained["intervals"],
        artifacts,
    )
    model.meta = {"run_id": RUN_ID}
    signature = infer_signature(example, model.predict(None, example), params={"explain": True})
    path = tmp / "farecast_model"
    mlflow.pyfunc.save_model(
        path=str(path),
        python_model=FareCastModel(),
        code_paths=[str(SRC)],
        signature=signature,
        artifacts={
            "bundle": str(tmp / "bundle.joblib"),
            "feature_artifacts": str(tmp / "feature_artifacts"),
        },
    )
    return mlflow.pyfunc.load_model(str(path))


def test_i05_pyfunc_round_trip(saved_model, request_frame):
    """A reloaded model predicts raw requests and returns the documented columns."""
    out = saved_model.predict(request_frame)
    assert list(out.columns) == OUTPUT_COLUMNS
    assert len(out) == len(request_frame)
    assert json.loads(out.loc[0, "explanation"])
    assert (out["model_run_id"] == RUN_ID).all()  # every answer names its training run


def test_i06_signature_rejects_bad_columns(saved_model):
    """MLflow's signature check rejects requests with wrong column names."""
    bad = pd.DataFrame(
        {"pickup": [161], "dropoff": [132], "when": ["2025-03-14T17:30:00"], "pax": [1]}
    )
    with pytest.raises(Exception):  # noqa: B017 (MLflow raises MlflowException)
        saved_model.predict(bad)


def test_i07_explain_param_respected(saved_model, request_frame):
    out = saved_model.predict(request_frame, params={"explain": False})
    assert (out["explanation"] == "[]").all()
