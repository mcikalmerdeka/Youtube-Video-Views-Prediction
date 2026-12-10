"""Artifact contract and scoring pipeline for the YouTube views app."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .features import (
    raw_to_inference_frame,
    transform_feature_pipeline,
)
from .modeling import tier_from_views
from .schema import FEATURE_DISPLAY_NAMES, NUMERIC_FEATURES

REQUIRED_BUNDLE_KEYS = {
    "model",
    "model_name",
    "feature_columns",
    "encoders",
    "scalers",
    "metrics",
    "residual_quantiles",
    "view_tiers",
    "training_reference",
    "reference_medians",
    "baseline_category",
    "channel_profiles",
    "test_predictions",
    "feature_importance",
    "category_counts",
    "training_summary",
}


@dataclass
class ViewsModel:
    """Thin wrapper around the persisted bundle."""

    bundle: dict[str, Any]

    def __post_init__(self) -> None:
        missing = sorted(REQUIRED_BUNDLE_KEYS - set(self.bundle))
        if missing:
            raise ValueError(
                "Artifact is missing required keys: " + ", ".join(missing)
            )

    @classmethod
    def load(cls, path: str | Path) -> ViewsModel:
        return cls(joblib.load(Path(path)))

    @classmethod
    def from_bundle(cls, bundle: dict[str, Any]) -> ViewsModel:
        return cls(bundle)

    def save(self, path: str | Path, compress: int = 3) -> None:
        """Persist the bundle; compression keeps the tree ensemble deployable."""
        joblib.dump(self.bundle, Path(path), compress=compress)

    @property
    def model(self) -> Any:
        return self.bundle["model"]

    @property
    def model_name(self) -> str:
        return str(self.bundle["model_name"])

    @property
    def feature_columns(self) -> list[str]:
        return list(self.bundle["feature_columns"])

    @property
    def metrics(self) -> dict[str, Any]:
        return self.bundle["metrics"]

    @property
    def channel_profiles(self) -> pd.DataFrame:
        return self.bundle["channel_profiles"]

    @property
    def test_predictions(self) -> pd.DataFrame:
        return self.bundle["test_predictions"]

    @property
    def training_reference(self) -> pd.DataFrame:
        return self.bundle["training_reference"]

    @property
    def feature_importance(self) -> pd.DataFrame:
        return self.bundle["feature_importance"]

    @property
    def category_counts(self) -> pd.DataFrame:
        return self.bundle["category_counts"]

    @property
    def training_summary(self) -> dict[str, Any]:
        return self.bundle["training_summary"]

    def _channel_defaults(self) -> dict[str, float]:
        """Raw-scale channel medians used to fill first-video history."""
        reference = self.bundle["training_reference"]
        defaults = {}
        for feature in ("channel_avg_views", "channel_median_views"):
            try:
                defaults[feature] = float(reference.loc[feature, "p50"])
            except (KeyError, TypeError):
                defaults[feature] = 0.0
        return defaults

    def _impute_channel_history(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Apply the notebook's first-video fallback before scoring.

        Training fills a first video's channel average/median with the training
        medians. Serving must do the same; filling with zero instead silently
        removes the model's strongest signal.
        """
        data = raw.copy()
        if "channel_video_count" not in data.columns:
            raise ValueError("Input needs channel_video_count.")

        counts = pd.to_numeric(
            data["channel_video_count"], errors="coerce"
        ).fillna(0)
        is_new = counts <= 0
        for feature, default in self._channel_defaults().items():
            values = (
                pd.to_numeric(data[feature], errors="coerce")
                if feature in data.columns
                else pd.Series(np.nan, index=data.index)
            )
            data[feature] = values.mask(
                is_new | values.isna() | (values <= 0), default
            )
        data["channel_video_count"] = counts
        return data

    def prepare(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Turn raw rows into the exact matrix the model expects."""
        if raw is None or len(raw) == 0:
            raise ValueError("No rows to score.")
        frame = raw_to_inference_frame(self._impute_channel_history(raw))
        return transform_feature_pipeline(
            frame,
            self.bundle["encoders"],
            self.bundle["scalers"],
            self.feature_columns,
        )

    def _score_matrix(self, matrix: pd.DataFrame):
        predicted_log = self.model.predict_log(matrix)
        predicted = np.clip(np.expm1(predicted_log), 0.0, None)
        quantiles = self.bundle["residual_quantiles"]
        lower = np.clip(np.expm1(predicted_log + quantiles["q10"]), 0.0, None)
        upper = np.clip(np.expm1(predicted_log + quantiles["q90"]), 0.0, None)
        return predicted, lower, upper

    def predict_frame(self, raw: pd.DataFrame) -> pd.DataFrame:
        """Score a batch and append predictions, ranges, tiers, and flags."""
        matrix = self.prepare(raw)
        predicted, lower, upper = self._score_matrix(matrix)
        tiers = self.bundle["view_tiers"]

        result = raw.reset_index(drop=True).copy()
        result["predicted_views"] = predicted
        result["lower_views"] = lower
        result["upper_views"] = upper
        result["tier"] = [
            tier_from_views(value, tiers["low_max"], tiers["high_min"])
            for value in predicted
        ]
        result["is_new_channel"] = (
            pd.to_numeric(
                result.get("channel_video_count", 0), errors="coerce"
            )
            .fillna(0)
            .to_numpy()
            == 0
        )
        return result

    def predict_one(self, raw: pd.DataFrame) -> dict[str, Any]:
        """Score one row and return a session-state-friendly result dict."""
        prepared = self._impute_channel_history(raw)
        matrix = self.prepare(prepared)
        predicted, lower, upper = self._score_matrix(matrix)
        tiers = self.bundle["view_tiers"]
        value = float(predicted[0])
        inputs = prepared.iloc[0].to_dict()

        return {
            "predicted_views": value,
            "lower_views": float(lower[0]),
            "upper_views": float(upper[0]),
            "tier": tier_from_views(value, tiers["low_max"], tiers["high_min"]),
            "is_new_channel": bool(
                float(pd.to_numeric(inputs.get("channel_video_count", 0))) == 0
            ),
            "inputs": inputs,
            "model_input": matrix,
        }

    def _category_columns(self) -> list[str]:
        return [
            column
            for column in self.feature_columns
            if column.startswith("category_name_")
        ]

    def _category_delta(self, model_input: pd.DataFrame, actual_log: float):
        columns = self._category_columns()
        if not columns:
            return None

        counterfactuals = []
        baseline = model_input.copy()
        for column in columns:
            baseline[column] = 0.0
        counterfactuals.append(baseline)

        for active in columns:
            counterfactual = model_input.copy()
            for column in columns:
                counterfactual[column] = 0.0
            counterfactual[active] = 1.0
            counterfactuals.append(counterfactual)

        predictions = [
            float(self.model.predict_log(frame)[0])
            for frame in counterfactuals
        ]
        selected = "category_name"
        for column in columns:
            if float(model_input.iloc[0][column]) > 0.5:
                selected = column.removeprefix("category_name_")
                break
        else:
            selected = str(self.bundle["baseline_category"])

        return {
            "feature": "category_name",
            "display": f"Category · {selected}",
            "delta_log": actual_log - float(np.mean(predictions)),
        }

    def explain(self, model_input: pd.DataFrame, top_n: int = 6) -> pd.DataFrame:
        """Counterfactual sensitivity of one prediction versus typical inputs."""
        if len(model_input) != 1:
            raise ValueError("explain expects exactly one model-input row.")

        actual_log = float(self.model.predict_log(model_input)[0])
        reference = self.bundle["reference_medians"]
        rows = []

        for feature in NUMERIC_FEATURES:
            if feature not in model_input.columns:
                continue
            counterfactual = model_input.copy()
            counterfactual[feature] = float(reference[feature])
            counterfactual_log = float(
                self.model.predict_log(counterfactual)[0]
            )
            rows.append(
                {
                    "feature": feature,
                    "display": FEATURE_DISPLAY_NAMES.get(feature, feature),
                    "delta_log": actual_log - counterfactual_log,
                }
            )

        category = self._category_delta(model_input, actual_log)
        if category is not None:
            rows.append(category)

        table = pd.DataFrame(rows)
        table["abs_delta"] = table["delta_log"].abs()
        table["direction"] = np.where(
            table["delta_log"] >= 0,
            "Raises prediction",
            "Lowers prediction",
        )
        return (
            table.sort_values("abs_delta", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
