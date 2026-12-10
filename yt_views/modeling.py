"""Modelling helpers shared by the notebook and the app."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
    root_mean_squared_error,
)

from .schema import VIEW_TIER_LABELS


class LogTargetRegressor(BaseEstimator, RegressorMixin):
    """Fit an estimator on log1p(target) and predict in the original scale.

    Wrapping the estimator keeps the training target stable while every
    caller (evaluation helpers, the app, and the notebook) sees raw view
    counts.
    """

    def __init__(self, estimator: Any = None) -> None:
        self.estimator = estimator

    def fit(self, X: Any, y: Any) -> LogTargetRegressor:
        if self.estimator is None:
            raise ValueError("LogTargetRegressor needs an estimator.")
        self.estimator_ = clone(self.estimator)
        self.estimator_.fit(X, np.log1p(np.asarray(y, dtype=float)))
        return self

    def predict_log(self, X: Any) -> np.ndarray:
        return np.asarray(self.estimator_.predict(X), dtype=float)

    def predict(self, X: Any) -> np.ndarray:
        return np.clip(np.expm1(self.predict_log(X)), 0.0, None)

    @property
    def feature_importances_(self) -> np.ndarray:
        estimator = self.estimator_
        if hasattr(estimator, "feature_importances_"):
            return np.asarray(estimator.feature_importances_)
        named_steps = getattr(estimator, "named_steps", None)
        if named_steps:
            final_step = list(named_steps.values())[-1]
            if hasattr(final_step, "feature_importances_"):
                return np.asarray(final_step.feature_importances_)
        raise AttributeError(
            "The wrapped estimator does not expose feature importances."
        )


def evaluate_predictions(
    y_true: Any, y_pred: Any
) -> dict[str, float]:
    """Compute raw-scale and log-scale regression metrics."""
    actual = np.asarray(y_true, dtype=float)
    predicted = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    valid = actual > 0
    relative_error = np.abs(predicted[valid] - actual[valid]) / actual[valid]

    return {
        "mae": float(mean_absolute_error(actual, predicted)),
        "rmse": float(root_mean_squared_error(actual, predicted)),
        "mape": float(mean_absolute_percentage_error(actual, predicted)),
        "r2": float(r2_score(actual, predicted)),
        "r2_log": float(
            r2_score(np.log1p(actual), np.log1p(predicted))
        ),
        "median_ae": float(median_absolute_error(actual, predicted)),
        "within_50pct": float(np.mean(relative_error <= 0.5)),
    }


def summarize_eval_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Flatten the single-run test metrics returned by ``eval_regression``."""
    summary = {
        name: float(metrics[name]["test"])
        for name in ("mae", "rmse", "mape", "r2")
        if name in metrics
    }
    if "mse" in metrics:
        summary["mse"] = float(metrics["mse"]["test"])
    return summary


def tier_from_views(
    views: Any, low_max: float, high_min: float
) -> Any:
    """Map a view count (scalar or series) to Low/Medium/High."""
    if isinstance(views, pd.Series):
        return pd.cut(
            views,
            bins=[-np.inf, low_max, high_min, np.inf],
            labels=list(VIEW_TIER_LABELS),
            right=False,
        ).astype(str)
    value = float(views)
    if value < low_max:
        return VIEW_TIER_LABELS[0]
    if value < high_min:
        return VIEW_TIER_LABELS[1]
    return VIEW_TIER_LABELS[2]


def log_residual_quantiles(
    actual: Any, predicted_log: np.ndarray
) -> dict[str, float]:
    """Empirical 10th/90th percentiles of log residuals."""
    residuals = np.log1p(np.asarray(actual, dtype=float)) - predicted_log
    return {
        "q10": float(np.quantile(residuals, 0.10)),
        "q90": float(np.quantile(residuals, 0.90)),
    }


def mse(y_true: Any, y_pred: Any) -> float:
    """Small helper for custom metric dictionaries."""
    return float(mean_squared_error(y_true, y_pred))
