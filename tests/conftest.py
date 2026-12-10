"""Shared pytest fixtures for the YouTube views project."""

from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from yt_views.features import fit_feature_pipeline, transform_feature_pipeline
from yt_views.modeling import LogTargetRegressor
from yt_views.schema import CATEGORY_NAMES, NUMERIC_FEATURES


def build_sample_artifact(path: Path) -> Path:
    """Fit a tiny model on synthetic rows and write a contract-complete bundle."""
    rng = np.random.default_rng(42)
    rows = []
    for index in range(80):
        rows.append(
            {
                "channel_avg_views": float(80_000 + rng.integers(0, 900_000)),
                "channel_median_views": float(70_000 + rng.integers(0, 800_000)),
                "channel_video_count": int(rng.integers(0, 50)),
                "len_title": int(rng.integers(10, 90)),
                "desc_len": int(rng.integers(20, 1_500)),
                "No_tags": int(rng.integers(0, 25)),
                "title_sentiment": float(rng.uniform(-1, 1)),
                "description_sentiment": float(rng.uniform(-1, 1)),
                "tags_sentiment": float(rng.uniform(-1, 1)),
                "publish_hour": int(rng.integers(0, 24)),
                "category_name": CATEGORY_NAMES[index % len(CATEGORY_NAMES)],
            }
        )
    frame = pd.DataFrame(rows)
    frame["views"] = (
        frame["channel_avg_views"] * rng.uniform(0.4, 2.2, len(frame))
    ).round().clip(lower=1)

    encoders, scalers, feature_columns = fit_feature_pipeline(frame)
    matrix = transform_feature_pipeline(frame, encoders, scalers, feature_columns)
    model = LogTargetRegressor(
        RandomForestRegressor(n_estimators=15, max_depth=4, random_state=42)
    ).fit(matrix, frame["views"])
    predicted = model.predict(matrix)

    residuals = np.log1p(frame["views"].to_numpy()) - model.predict_log(matrix)
    baseline = encoders["onehot_category_name"].categories_[0][0]
    low_max = float(frame["views"].quantile(0.33))
    high_min = float(frame["views"].quantile(0.66))

    test_predictions = pd.DataFrame(
        {
            "channel_title": [f"Channel {i % 5}" for i in range(len(frame))],
            "category_name": frame["category_name"].to_numpy(),
            "actual": frame["views"].to_numpy(),
            "predicted": predicted,
            "has_history": frame["channel_video_count"].to_numpy() > 0,
            "tier": np.where(
                predicted < low_max,
                "Low",
                np.where(predicted < high_min, "Medium", "High"),
            ),
        }
    )
    test_predictions["error"] = (
        test_predictions["actual"] - test_predictions["predicted"]
    )
    test_predictions["abs_pct_error"] = (
        test_predictions["error"].abs()
        / test_predictions["actual"].clip(lower=1)
    )
    test_predictions["within_50pct"] = (
        test_predictions["abs_pct_error"] <= 0.5
    )

    feature_importance = pd.DataFrame(
        {
            "feature": feature_columns,
            "gini": np.linspace(1, 0, len(feature_columns)),
        }
    )
    feature_importance["permutation"] = feature_importance["gini"] / 10

    channel_profiles = pd.DataFrame(
        {
            "channel_title": [f"Channel {i}" for i in range(5)],
            "channel_video_count": range(5),
            "channel_avg_views": frame.groupby(
                frame.index % 5
            )["channel_avg_views"].mean().to_numpy(),
            "channel_median_views": frame.groupby(
                frame.index % 5
            )["channel_median_views"].median().to_numpy(),
            "last_publish": pd.Timestamp("2024-01-01"),
            "top_category": [
                CATEGORY_NAMES[i % len(CATEGORY_NAMES)] for i in range(5)
            ],
        }
    )

    bundle = {
        "model": model,
        "model_name": "Random Forest",
        "target_transform": "log1p",
        "feature_columns": feature_columns,
        "encoders": encoders,
        "scalers": scalers,
        "metrics": {
            "validation": {
                "mae": 1.0,
                "mape": 0.5,
                "r2": 0.0,
                "r2_log": 0.4,
                "median_ae": 0.8,
                "within_50pct": 0.5,
            },
            "test": {
                "mae": 1.0,
                "mape": 0.5,
                "r2": 0.0,
                "r2_log": 0.4,
                "median_ae": 0.8,
                "within_50pct": 0.5,
            },
            "cv": {},
        },
        "residual_quantiles": {
            "q10": float(np.quantile(residuals, 0.10)),
            "q90": float(np.quantile(residuals, 0.90)),
        },
        "view_tiers": {"low_max": low_max, "high_min": high_min},
        "training_reference": pd.DataFrame(
            {
                feature: [
                    float(frame[feature].quantile(0.1)),
                    float(frame[feature].quantile(0.5)),
                    float(frame[feature].quantile(0.9)),
                ]
                for feature in NUMERIC_FEATURES
            },
            index=["p10", "p50", "p90"],
        ).T,
        "reference_medians": {
            feature: float(matrix[feature].median())
            for feature in NUMERIC_FEATURES
        },
        "baseline_category": baseline,
        "channel_profiles": channel_profiles,
        "test_predictions": test_predictions,
        "feature_importance": feature_importance,
        "category_counts": (
            frame["category_name"]
            .value_counts()
            .rename("videos")
            .reset_index()
        ),
        "training_summary": {
            "unique_videos": len(frame),
            "channels": 5,
            "train_rows": 60,
            "val_rows": 10,
            "test_rows": 10,
            "feature_count": len(feature_columns),
            "split": "channel-group 75/15/10",
            "date_min": "2024-01-01",
            "date_max": "2024-12-31",
            "target": "log1p(views)",
        },
        "library_versions": {"python": "test"},
    }

    joblib.dump(bundle, path, compress=3)
    return path


@pytest.fixture(scope="session")
def sample_artifact_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("artifacts") / "sample_artifact.joblib"
    return build_sample_artifact(path)
