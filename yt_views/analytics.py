"""Analytics helpers used by the Streamlit views."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .schema import FEATURE_DISPLAY_NAMES, VIEW_TIER_LABELS


def tier_metrics(test_predictions: pd.DataFrame) -> pd.DataFrame:
    """Summarize error and volume by predicted view tier."""
    frame = test_predictions.copy()
    frame["abs_error"] = (frame["actual"] - frame["predicted"]).abs()
    frame["abs_pct_error"] = frame["abs_error"] / frame["actual"].clip(lower=1)

    table = (
        frame.groupby("tier", observed=True)
        .agg(
            videos=("actual", "size"),
            median_actual=("actual", "median"),
            median_predicted=("predicted", "median"),
            mae=("abs_error", "mean"),
            mape=("abs_pct_error", "mean"),
        )
        .reindex(list(VIEW_TIER_LABELS))
        .reset_index()
    )
    return table


def history_metrics(test_predictions: pd.DataFrame) -> pd.DataFrame:
    """Compare established channels with first-video channels."""
    frame = test_predictions.copy()
    frame["abs_error"] = (frame["actual"] - frame["predicted"]).abs()
    frame["abs_pct_error"] = frame["abs_error"] / frame["actual"].clip(lower=1)
    frame["segment"] = np.where(
        frame["has_history"].astype(bool),
        "Established channel",
        "First video",
    )

    return (
        frame.groupby("segment", observed=True)
        .agg(
            videos=("actual", "size"),
            mae=("abs_error", "mean"),
            mape=("abs_pct_error", "mean"),
            within_50pct=("within_50pct", "mean"),
        )
        .reset_index()
    )


def feature_labels(table: pd.DataFrame) -> pd.DataFrame:
    """Add readable labels to a feature table."""
    frame = table.copy()
    frame["display"] = frame["feature"].map(
        lambda feature: FEATURE_DISPLAY_NAMES.get(
            feature, feature.removeprefix("category_name_")
        )
    )
    frame.loc[
        frame["feature"].str.startswith("category_name_"),
        "display",
    ] = frame.loc[
        frame["feature"].str.startswith("category_name_"), "feature"
    ].map(lambda feature: f"Category · {feature.removeprefix('category_name_')}")
    return frame


def importance_table(
    feature_importance: pd.DataFrame,
    top_n: int = 12,
    sort_by: str = "gini",
) -> pd.DataFrame:
    """Return the most important features by Gini or permutation importance."""
    table = feature_importance.copy()
    if sort_by not in table.columns:
        sort_by = "permutation" if "permutation" in table.columns else table.columns[0]
    table = table.sort_values(sort_by, ascending=False)
    return feature_labels(table).head(top_n).reset_index(drop=True)


def percentile_rank(reference: pd.Series, value: float) -> float:
    """Share of reference values at or below a value."""
    clean = pd.to_numeric(reference, errors="coerce").dropna()
    if clean.empty:
        return 0.0
    return float((clean <= value).mean())


def metric_snapshot(metrics: dict[str, Any]) -> dict[str, float]:
    """Pull the headline metrics the UI shows."""
    return {
        "mae": float(metrics.get("mae", 0.0)),
        "mape": float(metrics.get("mape", 0.0)),
        "r2": float(metrics.get("r2", 0.0)),
        "r2_log": float(metrics.get("r2_log", 0.0)),
        "median_ae": float(metrics.get("median_ae", 0.0)),
        "within_50pct": float(metrics.get("within_50pct", 0.0)),
    }
