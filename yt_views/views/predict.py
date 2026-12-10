"""Single-video prediction tab."""

from __future__ import annotations

from datetime import date, time

import pandas as pd
import streamlit as st

from yt_views.pipeline import ViewsModel
from yt_views.schema import CATEGORY_NAMES
from yt_views.ui import (
    fmt_count,
    fmt_percent,
    fmt_range,
    fmt_views,
    sensitivity_chart,
    views_position_chart,
)

PRESET_KEY = "predict_channel_preset"
AVG_KEY = "predict_channel_avg"
MEDIAN_KEY = "predict_channel_median"
COUNT_KEY = "predict_channel_count"
TITLE_KEY = "predict_title"
DESC_KEY = "predict_description"
TAGS_KEY = "predict_tags"
CATEGORY_KEY = "predict_category"
DATE_KEY = "predict_publish_date"
TIME_KEY = "predict_publish_time"
RESULT_KEY = "predict_result"

DEFAULT_TITLE = "How I built an end-to-end data science portfolio project"
DEFAULT_DESC = (
    "A practical walkthrough of the data, the model, and the decisions that "
    "made the project reproducible."
)
DEFAULT_TAGS = "data science|python|portfolio|machine learning"


def _reference_value(model: ViewsModel, feature: str, column: str) -> float:
    reference = model.training_reference
    if feature in reference.index and column in reference.columns:
        return float(reference.loc[feature, column])
    return 0.0


def _init_state(model: ViewsModel) -> None:
    avg_default = _reference_value(model, "channel_avg_views", "p50")
    median_default = _reference_value(model, "channel_median_views", "p50")
    category_default = "Education" if "Education" in CATEGORY_NAMES else CATEGORY_NAMES[0]

    st.session_state.setdefault(PRESET_KEY, "Custom channel")
    st.session_state.setdefault(AVG_KEY, avg_default)
    st.session_state.setdefault(MEDIAN_KEY, median_default)
    st.session_state.setdefault(COUNT_KEY, 10)
    st.session_state.setdefault(TITLE_KEY, DEFAULT_TITLE)
    st.session_state.setdefault(DESC_KEY, DEFAULT_DESC)
    st.session_state.setdefault(TAGS_KEY, DEFAULT_TAGS)
    st.session_state.setdefault(CATEGORY_KEY, category_default)
    st.session_state.setdefault(DATE_KEY, date.today())
    st.session_state.setdefault(TIME_KEY, time(18, 0))


def _apply_preset(model: ViewsModel) -> None:
    selected = st.session_state.get(PRESET_KEY, "Custom channel")
    if selected == "Custom channel":
        return
    profiles = model.channel_profiles
    match = profiles.loc[profiles["channel_title"].astype(str) == selected]
    if match.empty:
        return
    row = match.iloc[0]
    st.session_state[AVG_KEY] = float(row["channel_avg_views"])
    st.session_state[MEDIAN_KEY] = float(row["channel_median_views"])
    st.session_state[COUNT_KEY] = int(row["channel_video_count"])
    if "top_category" in row and row["top_category"] in CATEGORY_NAMES:
        st.session_state[CATEGORY_KEY] = str(row["top_category"])
    st.session_state.pop(RESULT_KEY, None)


def _load_example(model: ViewsModel, high: bool) -> None:
    profiles = model.channel_profiles.copy()
    profiles = profiles[profiles["channel_median_views"] > 0]
    if high:
        candidates = profiles.sort_values(
            "channel_median_views", ascending=False
        ).head(20)
        row = candidates.iloc[0]
        title = "The making of a viral documentary"
        description = (
            "A behind-the-scenes look at how a 40-minute documentary was "
            "researched, filmed, and edited for a new audience."
        )
        tags = "documentary|film|behind the scenes|creator"
        category = "Entertainment"
    else:
        candidates = profiles.sort_values(
            "channel_median_views", ascending=True
        ).head(50)
        row = candidates.iloc[0]
        title = "A quiet weekly studio update"
        description = (
            "A short update on the projects I am working on and what I learned "
            "this week."
        )
        tags = "studio|update|learning"
        category = "Education"

    st.session_state[PRESET_KEY] = "Custom channel"
    st.session_state[AVG_KEY] = float(row["channel_avg_views"])
    st.session_state[MEDIAN_KEY] = float(row["channel_median_views"])
    st.session_state[COUNT_KEY] = int(row["channel_video_count"])
    st.session_state[TITLE_KEY] = title
    st.session_state[DESC_KEY] = description
    st.session_state[TAGS_KEY] = tags
    st.session_state[CATEGORY_KEY] = category
    st.session_state.pop(RESULT_KEY, None)


def _render_result(model: ViewsModel, result: dict) -> None:
    st.markdown("### Forecast")

    with st.container(horizontal=True):
        st.metric("Predicted views", fmt_views(result["predicted_views"]), border=True)
        st.metric(
            "Likely range",
            fmt_range(result["lower_views"], result["upper_views"]),
            border=True,
        )
        st.metric("Tier", result["tier"], border=True)
        st.metric(
            "Channel history",
            "First video"
            if result["is_new_channel"]
            else f"{fmt_count(result['inputs'].get('channel_video_count', 0))} prior",
            border=True,
        )

    if result["is_new_channel"]:
        st.warning(
            "This channel has no prior videos in the training data. Treat the "
            "forecast as a rough baseline, not a reliable estimate.",
            icon=":material/info:",
        )

    within_50 = model.metrics["test"]["within_50pct"]
    st.caption(
        "The range is the 10th–90th percentile of validation errors, not a "
        f"guarantee. On the test set, {fmt_percent(within_50)} of predictions "
        "landed within ±50% of the actual view count."
    )

    reference = model.test_predictions["actual"]
    st.altair_chart(
        views_position_chart(
            predicted=result["predicted_views"],
            lower=result["lower_views"],
            upper=result["upper_views"],
            reference=reference,
            tier=result["tier"],
        ),
        width="stretch",
    )

    with st.container(border=True):
        st.markdown("**What moves this forecast**")
        explanations = model.explain(result["model_input"], top_n=6)
        st.altair_chart(
            sensitivity_chart(explanations), width="stretch"
        )
        st.caption(
            "Each bar is a counterfactual sensitivity: how much the prediction "
            "changes when that input is replaced with a typical value. "
            "Correlated inputs share credit, so the bars are a diagnostic, not "
            "an additive explanation."
        )

    with st.expander(f"Model input ({len(model.feature_columns)} features)"):
        st.dataframe(result["model_input"], hide_index=True)


def render_predict_tab(model: ViewsModel) -> None:
    _init_state(model)

    st.markdown(
        "Score one video from its channel history, metadata, and publish "
        "timing. The model uses only information available **before** upload."
    )

    profiles = model.channel_profiles.sort_values("channel_title")
    channels = ["Custom channel"] + profiles["channel_title"].astype(str).tolist()
    st.selectbox(
        "Start from a channel profile",
        channels,
        key=PRESET_KEY,
        on_change=_apply_preset,
        args=(model,),
        help=(
            "Fills the channel fields with the historical average, median, and "
            "video count for that channel. Choose Custom channel to enter your "
            "own numbers."
        ),
    )

    with st.container(horizontal=True):
        st.button(
            "Load high-view example",
            icon=":material/travel_explore:",
            type="tertiary",
            on_click=_load_example,
            args=(model, True),
        )
        st.button(
            "Load low-view example",
            icon=":material/trending_down:",
            type="tertiary",
            on_click=_load_example,
            args=(model, False),
        )

    with st.form("predict_form", border=True):
        st.markdown("**Channel history**")
        st.caption(
            "Use the channel's videos published before this one. Set the "
            "count to 0 for a brand-new channel."
        )
        left, right = st.columns(2, gap="large")

        with left:
            st.number_input(
                "Average views of earlier videos",
                min_value=0.0,
                step=10_000.0,
                format="%.0f",
                key=AVG_KEY,
                help="Mean views across the channel's earlier videos.",
            )
            st.number_input(
                "Median views of earlier videos",
                min_value=0.0,
                step=10_000.0,
                format="%.0f",
                key=MEDIAN_KEY,
                help="Median views across the channel's earlier videos.",
            )
            st.number_input(
                "Number of earlier videos",
                min_value=0,
                max_value=10_000,
                step=1,
                key=COUNT_KEY,
                help="How many earlier videos the channel has. Zero means new.",
            )

        with right:
            st.text_input(
                "Video title",
                key=TITLE_KEY,
                max_chars=120,
                help="The title is cleaned and scored for sentiment.",
            )
            st.text_area(
                "Description",
                key=DESC_KEY,
                height=110,
                help="The description is cleaned and scored for sentiment.",
            )
            st.text_input(
                "Tags",
                key=TAGS_KEY,
                help="Pipe-separated tags, for example: music|live|performance.",
            )
            st.selectbox(
                "Category",
                CATEGORY_NAMES,
                key=CATEGORY_KEY,
            )

        st.markdown("**Publishing**")
        date_col, time_col = st.columns(2, gap="large")
        with date_col:
            st.date_input("Publish date", key=DATE_KEY)
        with time_col:
            st.time_input("Publish time", key=TIME_KEY, step=1800)

        submitted = st.form_submit_button(
            "Predict views",
            type="primary",
            icon=":material/bolt:",
            key="predict_submit",
        )

    if submitted:
        try:
            publish_time = pd.Timestamp.combine(
                st.session_state[DATE_KEY], st.session_state[TIME_KEY]
            )
            raw = pd.DataFrame(
                [
                    {
                        "channel_title": st.session_state.get(PRESET_KEY, "Custom channel"),
                        "channel_avg_views": float(st.session_state[AVG_KEY]),
                        "channel_median_views": float(st.session_state[MEDIAN_KEY]),
                        "channel_video_count": int(st.session_state[COUNT_KEY]),
                        "title": st.session_state[TITLE_KEY],
                        "description": st.session_state[DESC_KEY],
                        "tags": st.session_state[TAGS_KEY],
                        "category_name": st.session_state[CATEGORY_KEY],
                        "publish_time": publish_time,
                    }
                ]
            )
            result = model.predict_one(raw)
        except Exception as exc:  # noqa: BLE001 - show the real scoring failure
            st.error(f"Could not score this video: {exc}")
        else:
            st.session_state[RESULT_KEY] = result

    result = st.session_state.get(RESULT_KEY)
    if result is None:
        st.caption("Submit the form to score a video.")
        return

    _render_result(model, result)
