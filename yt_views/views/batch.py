"""Batch scoring tab."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from yt_views.config import BATCH_EXAMPLE_PATH
from yt_views.pipeline import ViewsModel
from yt_views.ui import fmt_count, fmt_views

RESULT_COUNT_KEY = "batch_result_count"

REQUIRED_COLUMNS = [
    "channel_avg_views",
    "channel_median_views",
    "channel_video_count",
    "title",
    "description",
    "tags",
]

EXPECTED_COLUMNS = """
| Column | Required | Notes |
|---|---|---|
| `channel_avg_views` | Yes | Average views of the channel's earlier videos |
| `channel_median_views` | Yes | Median views of the channel's earlier videos |
| `channel_video_count` | Yes | Number of earlier videos; 0 for a new channel |
| `title` | Yes | Video title |
| `description` | Yes | Video description |
| `tags` | Yes | Pipe-separated tags |
| `category_name` | One of these | Final category name, e.g. `Education` |
| `category_id` | One of these | Raw YouTube category id |
| `publish_time` | Yes | Full timestamp, e.g. `2024-03-15 18:30:00` |
| `channel_title` | No | Display only |
"""


def _template_bytes() -> bytes | None:
    if BATCH_EXAMPLE_PATH.exists():
        return BATCH_EXAMPLE_PATH.read_bytes()
    return None


def _validate(raw: pd.DataFrame) -> list[str]:
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if "category_name" not in raw.columns and "category_id" not in raw.columns:
        missing.append("category_name or category_id")
    if (
        "publish_time" not in raw.columns
        and "publish_time_fixed" not in raw.columns
        and not {"publish_date", "publish_time"}.issubset(raw.columns)
    ):
        missing.append("publish_time")
    return missing


def _render_results(results: pd.DataFrame) -> None:
    st.session_state[RESULT_COUNT_KEY] = len(results)

    with st.container(horizontal=True):
        st.metric("Rows scored", f"{len(results):,}", border=True)
        st.metric(
            "Median predicted views",
            fmt_views(results["predicted_views"].median()),
            border=True,
        )
        st.metric(
            "High tier",
            f"{(results['tier'] == 'High').mean():.1%}",
            border=True,
        )
        width = (results["upper_views"] - results["lower_views"]).median()
        st.metric("Median range width", fmt_views(width), border=True)

    display_columns = [
        column
        for column in [
            "title",
            "channel_title",
            "category_name",
            "predicted_views",
            "lower_views",
            "upper_views",
            "tier",
        ]
        if column in results.columns
    ]
    st.dataframe(
        results[display_columns],
        hide_index=True,
        column_config={
            "title": st.column_config.TextColumn("Title", width="large"),
            "channel_title": st.column_config.TextColumn("Channel"),
            "category_name": st.column_config.TextColumn("Category"),
            "predicted_views": st.column_config.NumberColumn(
                "Predicted views", format="localized"
            ),
            "lower_views": st.column_config.NumberColumn(
                "Low", format="localized"
            ),
            "upper_views": st.column_config.NumberColumn(
                "High", format="localized"
            ),
            "tier": st.column_config.TextColumn("Tier"),
        },
    )

    new_channels = int(results["is_new_channel"].sum())
    if new_channels:
        st.caption(
            f"{new_channels:,} row(s) belong to channels with no prior videos; "
            "their forecasts are less reliable."
        )

    st.download_button(
        "Download predictions as CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="youtube_views_predictions.csv",
        mime="text/csv",
        icon=":material/download:",
    )


def render_batch_tab(model: ViewsModel) -> None:
    st.markdown(
        "Upload a CSV of planned videos and score every row in one pass. "
        "The output includes a predicted view count, an 80% range, and a tier."
    )

    source = st.segmented_control(
        "Data source",
        ["Upload CSV", "Example data"],
        default="Upload CSV",
        key="batch_source",
    )

    raw = None
    if source == "Upload CSV":
        uploaded = st.file_uploader(
            "Video CSV",
            type="csv",
            key="batch_upload",
            help="Use the expected columns listed below.",
        )
        if uploaded is not None:
            try:
                raw = pd.read_csv(uploaded).reset_index(drop=True)
            except Exception as exc:  # noqa: BLE001 - surface the parser error
                st.error(f"Could not read the CSV: {exc}")
                return
    elif source == "Example data":
        if not BATCH_EXAMPLE_PATH.exists():
            st.error("The example file is missing. Run the notebook first.")
            return
        raw = pd.read_csv(BATCH_EXAMPLE_PATH).reset_index(drop=True)
        st.caption(f"Using the {len(raw)}-row example from `data/batch_example.csv`.")

    template = _template_bytes()
    if template is not None:
        st.download_button(
            "Download CSV template",
            data=template,
            file_name="youtube_views_template.csv",
            mime="text/csv",
            icon=":material/description:",
        )

    if raw is None:
        with st.expander("Expected columns"):
            st.markdown(EXPECTED_COLUMNS)
        return

    if raw.empty:
        st.error("The file has no rows.")
        return

    missing = _validate(raw)
    if missing:
        st.error("Missing required columns: " + ", ".join(missing))
        with st.expander("Expected columns"):
            st.markdown(EXPECTED_COLUMNS)
        return

    if len(raw) > 5_000:
        st.warning(
            "This file has more than 5,000 rows. Scoring may take a moment.",
            icon=":material/hourglass:",
        )

    try:
        results = model.predict_frame(raw)
    except Exception as exc:  # noqa: BLE001 - user-supplied rows can fail in many ways
        st.error(f"Could not score the batch: {exc}")
        return

    _render_results(results)

    with st.expander("Input preview"):
        st.dataframe(raw.head(20), hide_index=True)

    st.caption(
        f"Scored {fmt_count(len(results))} rows. The 80% range comes from the "
        "validation error distribution and is not a guarantee."
    )
