"""Regression metrics shared by training, evaluation and drift detection."""

from __future__ import annotations

import numpy as np


def regression_metrics(y_true, y_pred, prefix: str = "") -> dict[str, float]:
    """MAE, RMSE and R² for one target, keys optionally prefixed (e.g. "valid_")."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1 - float(np.sum(err**2)) / ss_tot if ss_tot > 0 else 0.0
    return {
        f"{prefix}mae": round(mae, 4),
        f"{prefix}rmse": round(rmse, 4),
        f"{prefix}r2": round(r2, 4),
    }


def interval_coverage(y_true, low, high) -> float:
    """Share of actual values that fall inside the predicted [low, high] range."""
    y = np.asarray(y_true, dtype=float)
    return float(np.mean((y >= np.asarray(low)) & (y <= np.asarray(high))))
