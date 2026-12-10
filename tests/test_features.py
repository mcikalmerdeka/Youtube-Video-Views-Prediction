"""Feature contract tests for the YouTube views project."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from yt_views.features import (
    add_category_name,
    add_channel_history,
    add_datetime_features,
    add_text_features,
    assign_channel_splits,
    clean_text_columns,
    fit_feature_pipeline,
    raw_to_inference_frame,
    transform_feature_pipeline,
)
from yt_views.schema import CATEGORY_NAMES, NUMERIC_FEATURES


def _with_channel_stats(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the channel-history fields the inference frame requires."""
    frame = frame.copy()
    frame["channel_title"] = "Test Channel"
    frame["channel_avg_views"] = 250_000.0
    frame["channel_median_views"] = 200_000.0
    frame["channel_video_count"] = 10
    frame["publish_time"] = pd.Timestamp("2024-03-15 18:30:00")
    return frame


def _valid_raw_row() -> pd.DataFrame:
    return _with_channel_stats(
        pd.DataFrame(
            {
                "title": ["Hello world"],
                "description": ["abc"],
                "tags": ["a|b|c"],
                "category_id": ["24"],
            }
        )
    )


def test_rare_category_becomes_other() -> None:
    df = pd.DataFrame({"category_id": ["1", "2", "30", "43", "15", "19"]})

    out = add_category_name(df)

    assert out["category_name"].tolist() == [
        "Film & Animation",
        "Other",
        "Other",
        "Other",
        "Other",
        "Other",
    ]


def test_existing_category_name_is_normalised() -> None:
    df = pd.DataFrame({"category_name": ["Music", "Not a real category", None]})

    out = add_category_name(df)

    assert out["category_name"].tolist() == ["Music", "Other", "Other"]


def test_clean_text_columns_removes_urls_and_lowercases() -> None:
    df = pd.DataFrame(
        {
            "title": ["Check out this AMAZING video! http://youtube.com/watch @user"],
            "description": ["Visit https://example.com now"],
            "tags": ["Music|Viral"],
        }
    )

    out = clean_text_columns(df)

    assert "http" not in out.loc[0, "title"]
    assert out.loc[0, "title"] == out.loc[0, "title"].lower()
    assert "https" not in out.loc[0, "description"]


def test_raw_lengths_and_tag_count_use_raw_text() -> None:
    out = raw_to_inference_frame(_valid_raw_row())

    assert out.loc[0, "len_title"] == 11
    assert out.loc[0, "desc_len"] == 3
    assert out.loc[0, "No_tags"] == 3
    assert out.loc[0, "publish_hour"] == 18
    assert out.loc[0, "category_name"] == "Entertainment"


def test_sentiments_are_bounded() -> None:
    out = raw_to_inference_frame(_valid_raw_row())

    for column in (
        "title_sentiment",
        "description_sentiment",
        "tags_sentiment",
    ):
        assert -1.0 <= out.loc[0, column] <= 1.0


def test_channel_history_is_causal() -> None:
    df = pd.DataFrame(
        {
            "channel_title": ["A", "A", "A"],
            "publish_time_fixed": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-03"]
            ),
            "views": [100, 300, 500],
        }
    )

    out = add_channel_history(df)

    assert out["channel_video_count"].tolist() == [0, 1, 2]
    assert np.isnan(out.loc[0, "channel_avg_views"])
    assert out.loc[1, "channel_avg_views"] == 100
    assert out.loc[2, "channel_avg_views"] == 200
    assert out.loc[2, "channel_median_views"] == 200


def test_channel_history_preserves_input_order() -> None:
    df = pd.DataFrame(
        {
            "channel_title": ["B", "A", "B", "A"],
            "publish_time_fixed": pd.to_datetime(
                ["2024-01-02", "2024-01-02", "2024-01-01", "2024-01-01"]
            ),
            "views": [200, 20, 100, 10],
        },
        index=[10, 11, 12, 13],
    )

    out = add_channel_history(df)

    assert out.index.tolist() == [10, 11, 12, 13]
    assert out.loc[10, "channel_video_count"] == 1
    assert out.loc[12, "channel_video_count"] == 0


def test_inference_frame_has_no_nan_and_expected_columns() -> None:
    frame = raw_to_inference_frame(_valid_raw_row())

    for column in NUMERIC_FEATURES + ["category_name"]:
        assert column in frame.columns
    assert frame[NUMERIC_FEATURES].isna().sum().sum() == 0
    assert frame.loc[0, "category_name"] in CATEGORY_NAMES


def test_inference_frame_requires_publish_time() -> None:
    raw = _valid_raw_row().drop(columns=["publish_time"])

    with pytest.raises(ValueError, match="publish"):
        raw_to_inference_frame(raw)


def test_datetime_features_cover_known_values() -> None:
    df = pd.DataFrame(
        {
            "publish_time_fixed": pd.to_datetime(
                ["2024-03-15 18:30:00", "2024-06-01 03:00:00"]
            )
        }
    )

    out = add_datetime_features(df)

    assert out.loc[0, "publish_hour_category"] == "Evening"
    assert out.loc[1, "publish_hour_category"] == "Night"
    assert out.loc[0, "publish_season"] == "Spring"
    assert out.loc[1, "publish_season"] == "Summer"


def test_encode_scale_round_trip() -> None:
    rows = []
    for index in range(12):
        rows.append(
            {
                "channel_avg_views": 100_000.0 + index * 10_000,
                "channel_median_views": 90_000.0 + index * 9_000,
                "channel_video_count": index,
                "len_title": 20 + index,
                "desc_len": 100 + index * 10,
                "No_tags": 3 + index % 4,
                "title_sentiment": 0.1 * (index % 3),
                "description_sentiment": 0.05 * (index % 4),
                "tags_sentiment": 0.02 * (index % 5),
                "publish_hour": index % 24,
                "category_name": CATEGORY_NAMES[index % len(CATEGORY_NAMES)],
            }
        )
    train = pd.DataFrame(rows)

    encoders, scalers, feature_columns = fit_feature_pipeline(train)
    matrix = transform_feature_pipeline(
        train, encoders, scalers, feature_columns
    )

    assert list(matrix.columns) == feature_columns
    assert matrix.shape[0] == len(train)
    assert matrix.isna().sum().sum() == 0


def test_channel_splits_keep_channels_together() -> None:
    rows = []
    for channel in range(20):
        for video in range(2):
            rows.append(
                {
                    "channel_title": f"channel-{channel}",
                    "video": video,
                }
            )
    df = pd.DataFrame(rows)

    out = assign_channel_splits(df)

    assert set(out["split"]) == {"train", "validation", "test"}
    split_counts = out.groupby("channel_title")["split"].nunique()
    assert split_counts.max() == 1
