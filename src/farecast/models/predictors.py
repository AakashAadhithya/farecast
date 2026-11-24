"""Candidate predictors compared during training.

All candidates share one small interface (the Strategy pattern), so training, model
selection, serving and explanations treat them identically:

    fit(X, y, sample_weight, X_valid, y_valid)   train on the feature matrix
    predict(X) -> np.ndarray                      point predictions
    contributions(X) -> (base, DataFrame)         how much each feature moved each prediction

``contributions`` always satisfies: base + row sum of contributions == prediction.
That property is what lets the app say "an average trip costs $X; your route adds $Y".

Candidates:
- PairMedianPredictor   baseline: the historical median for the zone pair
- RidgePredictor        linear model on the numeric features
- LightGBMPredictor     gradient-boosted trees; contributions are exact SHAP values
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from farecast.exceptions import TrainingError
from farecast.features.transform import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES

TARGETS = {"fare": "fare_target", "duration": "duration_min"}
PAIR_COLUMN_FOR_TARGET = {"fare": "pair_median_fare", "duration": "pair_median_duration"}


def weighted_median(values: np.ndarray, weights: np.ndarray | None) -> float:
    """Median of ``values`` where each value counts ``weight`` times."""
    if weights is None:
        return float(np.median(values))
    order = np.argsort(values)
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, cum[-1] / 2)])


class Predictor(ABC):
    """Common interface of every candidate model."""

    name: str = "base"

    def __init__(self, target: str) -> None:
        if target not in TARGETS:
            raise TrainingError(f"Unknown target '{target}', expected one of {list(TARGETS)}")
        self.target = target

    @abstractmethod
    def fit(self, X, y, sample_weight=None, X_valid=None, y_valid=None) -> Predictor:
        """Train the model and return self."""

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Return one prediction per row of X."""

    @abstractmethod
    def contributions(self, X: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
        """Return (base value per row, contribution per row and feature)."""

    def params(self) -> dict:
        """Hyperparameters to log to MLflow."""
        return {}


class PairMedianPredictor(Predictor):
    """Baseline: predict the historical median for the pickup/drop-off zone pair."""

    name = "pair_median"

    def fit(self, X, y, sample_weight=None, X_valid=None, y_valid=None):
        self.column = PAIR_COLUMN_FOR_TARGET[self.target]
        self.base_ = weighted_median(np.asarray(y, dtype=float), sample_weight)
        return self

    def predict(self, X):
        return X[self.column].to_numpy(dtype=float)

    def contributions(self, X):
        base = np.full(len(X), self.base_)
        contribs = pd.DataFrame(0.0, index=X.index, columns=FEATURES)
        contribs[self.column] = self.predict(X) - base
        return base, contribs


class RidgePredictor(Predictor):
    """Ridge regression on standardised numeric features (zone IDs are left out)."""

    name = "ridge"

    def __init__(self, target: str, alpha: float = 1.0) -> None:
        super().__init__(target)
        self.alpha = alpha

    def fit(self, X, y, sample_weight=None, X_valid=None, y_valid=None):
        self.model_ = make_pipeline(StandardScaler(), Ridge(alpha=self.alpha))
        self.model_.fit(X[NUMERIC_FEATURES], y, ridge__sample_weight=sample_weight)
        return self

    def predict(self, X):
        return self.model_.predict(X[NUMERIC_FEATURES])

    def contributions(self, X):
        scaler, ridge = self.model_.named_steps["standardscaler"], self.model_.named_steps["ridge"]
        z = scaler.transform(X[NUMERIC_FEATURES])
        contribs = pd.DataFrame(0.0, index=X.index, columns=FEATURES)
        contribs[NUMERIC_FEATURES] = z * ridge.coef_
        return np.full(len(X), float(ridge.intercept_)), contribs

    def params(self):
        return {"alpha": self.alpha}


class LightGBMPredictor(Predictor):
    """Gradient-boosted trees with zone IDs and boroughs as categorical features."""

    name = "lightgbm"

    def __init__(self, target: str, **hyperparams) -> None:
        super().__init__(target)
        self.early_stopping_rounds = hyperparams.pop("early_stopping_rounds", 30)
        self.hyperparams = hyperparams

    def fit(self, X, y, sample_weight=None, X_valid=None, y_valid=None):
        self.model_ = lgb.LGBMRegressor(random_state=42, verbose=-1, **self.hyperparams)
        fit_kwargs = {"sample_weight": sample_weight, "categorical_feature": CATEGORICAL_FEATURES}
        if X_valid is not None and y_valid is not None:
            fit_kwargs["eval_X"] = X_valid[FEATURES]
            fit_kwargs["eval_y"] = y_valid
            fit_kwargs["callbacks"] = [
                lgb.early_stopping(self.early_stopping_rounds, verbose=False)
            ]
        self.model_.fit(X[FEATURES], y, **fit_kwargs)
        return self

    def predict(self, X):
        return self.model_.predict(X[FEATURES])

    def contributions(self, X):
        raw = self.model_.predict(X[FEATURES], pred_contrib=True)
        contribs = pd.DataFrame(raw[:, :-1], index=X.index, columns=FEATURES)
        return raw[:, -1], contribs

    def feature_importance(self) -> pd.Series:
        """Total gain per feature (how much each feature reduced the loss)."""
        booster = self.model_.booster_
        gains = booster.feature_importance(importance_type="gain")
        return pd.Series(gains, index=booster.feature_name()).sort_values(ascending=False)

    def params(self):
        return {
            **self.hyperparams,
            "early_stopping_rounds": self.early_stopping_rounds,
            "best_iteration": getattr(self.model_, "best_iteration_", None),
        }


def make_predictor(name: str, target: str, train_params: dict) -> Predictor:
    """Factory: build a candidate by the name used in params.yaml ``train.candidates``."""
    if name == "pair_median":
        return PairMedianPredictor(target)
    if name == "ridge":
        return RidgePredictor(target, **train_params.get("ridge", {}))
    if name == "lightgbm":
        return LightGBMPredictor(target, **dict(train_params.get("lightgbm", {})))
    raise TrainingError(f"Unknown candidate model '{name}'")
