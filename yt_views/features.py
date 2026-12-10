"""Feature engineering shared by the training notebook and the Streamlit app.

The notebook trains on the output of these functions and the app scores raw
rows through the same code, so the feature contract cannot drift between the
two.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from textblob import TextBlob

from utils import TextPreprocessor, feature_encoding, feature_scaling

from .schema import (
    CATEGORY_ID_TO_NAME,
    CATEGORY_NAMES,
    CHANNEL_COLUMN,
    NUMERIC_FEATURES,
    PUBLISH_DATETIME_COLUMN,
    SCALING_CONFIG,
    TEXT_CLEAN_OPTIONS,
    TEXT_COLUMNS,
)


@lru_cache(maxsize=1)
def _get_preprocessor() -> TextPreprocessor:
    """Build the NLTK-backed preprocessor once per process."""
    return TextPreprocessor(
        language="english",
        custom_stopwords={"youtube", "video", "watch", "channel", "subscribe"},
    )


def clean_text_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with title, description, and tags cleaned for sentiment."""
    cleaned = data.copy()
    preprocessor = _get_preprocessor()

    for column in TEXT_COLUMNS:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].map(
                lambda value: preprocessor.process_text(value, TEXT_CLEAN_OPTIONS)
            )

    return cleaned


def add_category_name(data: pd.DataFrame) -> pd.DataFrame:
    """Add a grouped category name from ``category_name`` or ``category_id``."""
    result = data.copy()

    if "category_name" in result.columns:
        names = result["category_name"]
    elif "category_id" in result.columns:
        ids = pd.to_numeric(result["category_id"], errors="coerce")
        names = ids.map(CATEGORY_ID_TO_NAME)
    else:
        raise ValueError("Input needs a category_name or category_id column.")

    names = names.fillna("Other")
    result["category_name"] = names.where(names.isin(CATEGORY_NAMES), "Other")
    return result


def _count_tags(series: pd.Series) -> pd.Series:
    """Count pipe-separated tags, treating empty strings and 'none' as zero."""

    def count(value: object) -> int:
        text = str(value).strip()
        if not text or text.lower() in {"none", "nan", "null"}:
            return 0
        return len([part for part in text.split("|") if part.strip()])

    return series.map(count).astype(int)


def add_text_features(
    data: pd.DataFrame, texts_are_clean: bool = False
) -> pd.DataFrame:
    """Add lengths, tag count, and TextBlob sentiment features.

    Lengths and tag counts come from the raw text. Sentiment comes from the
    cleaned text; pass ``texts_are_clean=True`` when the frame already holds
    output from :func:`clean_text_columns`.
    """
    result = data.copy()
    preprocessor = _get_preprocessor()
    raw_text: dict[str, pd.Series] = {}

    for column in TEXT_COLUMNS:
        if column not in result.columns:
            result[column] = ""
        raw = (
            result[f"{column}_original"]
            if f"{column}_original" in result.columns
            else result[column]
        )
        raw_text[column] = raw.fillna("").astype(str)
        if not texts_are_clean:
            result[column] = result[column].map(
                lambda value: preprocessor.process_text(value, TEXT_CLEAN_OPTIONS)
            )

    result["len_title"] = raw_text["title"].str.len()
    result["desc_len"] = raw_text["description"].str.len()
    result["No_tags"] = _count_tags(raw_text["tags"])
    result["has_tags"] = (result["No_tags"] > 0).astype(int)

    for column in TEXT_COLUMNS:
        result[f"{column}_sentiment"] = result[column].map(
            lambda value: TextBlob(str(value)).sentiment.polarity
        )

    return result


def _ensure_publish_datetime(data: pd.DataFrame) -> pd.Series:
    """Return a parsed publish datetime series or raise a clear error."""
    if PUBLISH_DATETIME_COLUMN in data.columns:
        values = data[PUBLISH_DATETIME_COLUMN]
    elif "publish_time" in data.columns and "publish_date" in data.columns:
        values = (
            data["publish_date"].astype(str)
            + " "
            + data["publish_time"].astype(str)
        )
    elif "publish_time" in data.columns:
        values = data["publish_time"]
    else:
        raise ValueError(
            "Input needs publish_time (or publish_date + publish_time)."
        )

    parsed = pd.to_datetime(values, errors="coerce")
    if parsed.isna().any():
        raise ValueError("Could not parse one or more publish timestamps.")
    return parsed


def add_datetime_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add publish hour/day/month/season/hour-category features."""
    result = data.copy()
    result[PUBLISH_DATETIME_COLUMN] = _ensure_publish_datetime(result)
    published = result[PUBLISH_DATETIME_COLUMN]

    result["publish_hour"] = published.dt.hour
    result["publish_day"] = published.dt.day_name()
    result["publish_month"] = published.dt.month_name()
    result["is_weekend_publish_day"] = (published.dt.day_of_week >= 5).astype(int)

    month = published.dt.month
    result["publish_season"] = month.map(
        {
            12: "Winter",
            1: "Winter",
            2: "Winter",
            3: "Spring",
            4: "Spring",
            5: "Spring",
            6: "Summer",
            7: "Summer",
            8: "Summer",
            9: "Fall",
            10: "Fall",
            11: "Fall",
        }
    )
    result["publish_hour_category"] = pd.cut(
        result["publish_hour"],
        bins=[-1, 5, 11, 17, 23],
        labels=["Night", "Morning", "Afternoon", "Evening"],
    ).astype(str)
    return result


def add_channel_history(data: pd.DataFrame) -> pd.DataFrame:
    """Add causal channel history: prior count, mean, and median views.

    Rows are sorted by channel and publish time internally; the returned frame
    keeps the caller's index order. First videos have NaN mean/median because
    no earlier video exists.
    """
    required = {CHANNEL_COLUMN, PUBLISH_DATETIME_COLUMN, "views"}
    missing = sorted(required - set(data.columns))
    if missing:
        raise ValueError("Missing channel-history columns: " + ", ".join(missing))

    original_index = data.index
    work = data.sort_values([CHANNEL_COLUMN, PUBLISH_DATETIME_COLUMN]).copy()
    grouped = work.groupby(CHANNEL_COLUMN, sort=False)["views"]

    work["channel_video_count"] = grouped.cumcount()
    shifted = grouped.shift(1)
    expanding = shifted.groupby(work[CHANNEL_COLUMN], sort=False).expanding()
    work["channel_avg_views"] = expanding.mean().reset_index(
        level=0, drop=True
    )
    work["channel_median_views"] = expanding.median().reset_index(
        level=0, drop=True
    )
    return work.reindex(original_index)


def _require_columns(data: pd.DataFrame, columns: Iterable[str]) -> None:
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))


def raw_to_inference_frame(data: pd.DataFrame) -> pd.DataFrame:
    """Turn raw video rows into the feature frame used at scoring time."""
    result = data.copy()
    result = add_category_name(result)
    result = add_text_features(result, texts_are_clean=False)
    result = add_datetime_features(result)

    _require_columns(
        result,
        ["channel_avg_views", "channel_median_views", "channel_video_count"],
    )
    for column in NUMERIC_FEATURES:
        result[column] = pd.to_numeric(result[column], errors="coerce").fillna(0.0)

    return result


def fit_feature_pipeline(
    train: pd.DataFrame,
) -> tuple[dict, dict, list[str]]:
    """Fit the one-hot encoder and scalers on the training split."""
    _require_columns(train, NUMERIC_FEATURES + ["category_name"])

    model_frame = train[NUMERIC_FEATURES + ["category_name"]].copy()
    encoded, encoders = feature_encoding(
        model_frame,
        nominal_columns=["category_name"],
        drop_first=True,
        handle_unknown="ignore",
    )
    scaled, scalers = feature_scaling(encoded, scaling_config=SCALING_CONFIG)
    return encoders, scalers, list(scaled.columns)


def transform_feature_pipeline(
    data: pd.DataFrame,
    encoders: dict,
    scalers: dict,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Encode and scale a feature frame using fitted training artifacts."""
    _require_columns(data, NUMERIC_FEATURES + ["category_name"])

    model_frame = data[NUMERIC_FEATURES + ["category_name"]].copy()
    encoded, _ = feature_encoding(
        model_frame,
        nominal_columns=["category_name"],
        drop_first=True,
        handle_unknown="ignore",
        encoders=encoders,
    )
    scaled, _ = feature_scaling(encoded, scaling_config=SCALING_CONFIG, scaler=scalers)
    return scaled.reindex(columns=feature_columns, fill_value=0).astype(float)


def assign_channel_splits(
    data: pd.DataFrame,
    train_size: float = 0.75,
    val_size: float = 0.15,
    test_size: float = 0.10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Assign whole channels to train/validation/test splits."""
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("Split sizes must add up to 1.0.")

    channels = np.asarray(
        data[CHANNEL_COLUMN].dropna().unique(), dtype=object
    )
    if len(channels) < 3:
        raise ValueError("Need at least three channels to split.")

    train_channels, temp_channels = train_test_split(
        channels,
        test_size=val_size + test_size,
        random_state=random_state,
    )
    val_share = val_size / (val_size + test_size)
    val_channels, test_channels = train_test_split(
        temp_channels,
        test_size=1.0 - val_share,
        random_state=random_state,
    )

    assignment = {
        **{channel: "train" for channel in train_channels},
        **{channel: "validation" for channel in val_channels},
        **{channel: "test" for channel in test_channels},
    }
    result = data.copy()
    result["split"] = result[CHANNEL_COLUMN].map(assignment).fillna("train")
    return result
