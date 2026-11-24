"""Unit tests: champion/challenger promotion in the evaluate stage (registry faked)."""

from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest
from mlflow.exceptions import MlflowException

from farecast.exceptions import RegistryError
from farecast.models import evaluate

RULES = {
    "max_fare_mae": 3.5,
    "max_duration_mae": 5.0,
    "min_interval_coverage": 0.75,
    "champion_alias": "champion",
    "previous_alias": "previous",
}


class FakeClient:
    """Just enough of MlflowClient: aliases and version tags."""

    def __init__(self, aliases):
        self.aliases = {k: str(v) for k, v in aliases.items()}
        self.tags = {}

    def get_model_version_by_alias(self, name, alias):
        if alias not in self.aliases:
            raise MlflowException(f"alias {alias} not found")
        return SimpleNamespace(version=self.aliases[alias])

    def set_registered_model_alias(self, name, alias, version):
        self.aliases[alias] = str(version)

    def delete_registered_model_alias(self, name, alias):
        self.aliases.pop(alias, None)

    def set_model_version_tag(self, name, version, key, value):
        self.tags[(str(version), key)] = value


def metrics(fare_mae):
    return {
        "fare": {"mae": fare_mae, "interval_coverage": 0.8},
        "duration": {"mae": 4.0, "interval_coverage": 0.8},
    }


@pytest.fixture
def champion_scores(monkeypatch):
    """The champion scores a fare MAE of 3.0 on the test week."""
    test_df = pd.DataFrame({"fare_target": [10.0, 20.0]})
    monkeypatch.setattr(evaluate.mlflow.pyfunc, "load_model", lambda uri: object())
    monkeypatch.setattr(
        evaluate, "predict", lambda model, df: pd.DataFrame({"fare_estimate": [13.0, 23.0]})
    )
    return test_df


def test_u21_challenger_alias_must_match_trained_version():
    client = FakeClient({"challenger": 4})
    info = {"registered_model_name": "farecast", "model_version": "5"}
    with pytest.raises(RegistryError, match="@challenger points to 4"):
        evaluate.load_challenger(client, info, "challenger")


def test_u22_better_challenger_is_promoted(champion_scores):
    """Promotion: old champion -> @previous, challenger -> @champion, @challenger removed."""
    client = FakeClient({"champion": 3, "challenger": 5})
    info = {"registered_model_name": "farecast", "model_version": "5"}
    result = evaluate.decide_and_promote(
        client, info, metrics(2.9), champion_scores, RULES, "challenger"
    )
    assert result["decision"] == "promoted" and result["champion_fare_mae"] == 3.0
    assert client.aliases == {"champion": "5", "previous": "3"}
    assert client.tags[("5", "validation_status")] == "approved"
    assert client.tags[("5", "test_fare_mae")] == "2.9"  # read back by the drift stage
    assert client.tags[("5", "test_duration_mae")] == "4.0"


def test_u23_worse_challenger_keeps_its_alias(champion_scores):
    """Rejection leaves @champion alone and keeps @challenger on the rejected version."""
    client = FakeClient({"champion": 3, "challenger": 5})
    info = {"registered_model_name": "farecast", "model_version": "5"}
    result = evaluate.decide_and_promote(
        client, info, metrics(3.2), champion_scores, RULES, "challenger"
    )
    assert result["decision"] == "rejected" and "> champion" in result["reason"]
    assert client.aliases == {"champion": "3", "challenger": "5"}
