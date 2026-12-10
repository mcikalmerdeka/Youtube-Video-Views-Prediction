"""Artifact and prediction pipeline tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from yt_views.modeling import LogTargetRegressor, tier_from_views
from yt_views.pipeline import ViewsModel


def _valid_raw_row() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "title": ["A practical data science project"],
            "description": ["How I built an end-to-end portfolio project."],
            "tags": ["data science|python|portfolio"],
            "category_name": ["Education"],
            "channel_avg_views": [250_000.0],
            "channel_median_views": [200_000.0],
            "channel_video_count": [10],
            "publish_time": [pd.Timestamp("2024-03-15 18:30:00")],
        }
    )


def test_artifact_loads_and_scores(sample_artifact_path):
    model = ViewsModel.load(sample_artifact_path)

    result = model.predict_one(_valid_raw_row())

    assert result["predicted_views"] > 0
    assert (
        result["lower_views"]
        <= result["predicted_views"]
        <= result["upper_views"]
    )
    assert result["tier"] in {"Low", "Medium", "High"}
    assert "model_input" in result
    assert len(result["model_input"].columns) == len(model.feature_columns)


def test_batch_prediction_returns_one_row_per_input(sample_artifact_path):
    model = ViewsModel.load(sample_artifact_path)
    raw = pd.concat([_valid_raw_row(), _valid_raw_row()], ignore_index=True)

    out = model.predict_frame(raw)

    assert len(out) == 2
    assert {
        "predicted_views",
        "lower_views",
        "upper_views",
        "tier",
        "is_new_channel",
    } <= set(out.columns)


def test_bundle_save_round_trip(sample_artifact_path, tmp_path):
    model = ViewsModel.load(sample_artifact_path)
    target = tmp_path / "bundle.joblib"

    model.save(target)
    loaded = ViewsModel.load(target)

    assert loaded.feature_columns == model.feature_columns
    assert loaded.model_name == model.model_name


def test_new_channel_is_flagged(sample_artifact_path):
    model = ViewsModel.load(sample_artifact_path)
    raw = _valid_raw_row()
    raw["channel_video_count"] = 0

    result = model.predict_one(raw)

    assert result["is_new_channel"] is True or result["is_new_channel"]


def test_explanation_is_finite(sample_artifact_path):
    model = ViewsModel.load(sample_artifact_path)
    features = model.prepare(_valid_raw_row())

    out = model.explain(features, top_n=5)

    assert len(out) == 5
    assert np.isfinite(out["delta_log"]).all()
    assert set(out["direction"]) <= {"Raises prediction", "Lowers prediction"}


def test_log_target_regressor_reads_pipeline_importance():
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.pipeline import Pipeline

    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]})
    y = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 60.0])
    pipeline = Pipeline(
        [("rf", RandomForestRegressor(n_estimators=5, random_state=42))]
    )

    model = LogTargetRegressor(pipeline).fit(X, y)

    assert len(model.feature_importances_) == 1


def test_tier_from_views_uses_thresholds():
    assert tier_from_views(50_000, 100_000, 500_000) == "Low"
    assert tier_from_views(250_000, 100_000, 500_000) == "Medium"
    assert tier_from_views(900_000, 100_000, 500_000) == "High"


def test_log_target_regressor_round_trip():
    from sklearn.linear_model import LinearRegression

    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    y = np.expm1(np.array([1.0, 2.0, 3.0, 4.0]))

    model = LogTargetRegressor(LinearRegression()).fit(X, y)
    predictions = model.predict(X)

    assert np.all(predictions > 0)
    assert model.predict_log(X).shape == (4,)
    assert np.allclose(predictions, y, rtol=0.01)
