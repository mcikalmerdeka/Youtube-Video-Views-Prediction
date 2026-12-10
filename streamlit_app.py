"""YouTube Views Studio — Streamlit entry point."""

from __future__ import annotations

import streamlit as st

from yt_views.config import MODEL_PATH
from yt_views.pipeline import ViewsModel
from yt_views.views import (
    render_about_tab,
    render_batch_tab,
    render_insights_tab,
    render_predict_tab,
)

st.set_page_config(
    page_title="YouTube Views Studio",
    page_icon=":material/smart_display:",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading the trained model…")
def load_model() -> ViewsModel:
    return ViewsModel.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.error(
        f"Model artifact not found at `{MODEL_PATH}`. Run the notebook first "
        "to create it.",
        icon=":material/error:",
    )
    st.stop()

try:
    model = load_model()
except Exception as exc:  # noqa: BLE001 - show the real artifact failure
    st.error(
        f"Could not load the model artifact: {exc}",
        icon=":material/error:",
    )
    st.stop()

summary = model.training_summary
test_metrics = model.metrics["test"]

st.title("YouTube Views Studio")
st.caption(
    "Forecast a video's view count before upload using channel history, "
    "metadata, and publish timing — then compare ideas on equal footing."
)

with st.container(horizontal=True):
    st.badge(
        model.model_name,
        icon=":material/model_training:",
        color="red",
    )
    st.badge(
        f"{summary['unique_videos']:,} videos",
        icon=":material/video_library:",
        color="gray",
    )
    st.badge(
        f"{summary['channels']:,} channels",
        icon=":material/groups:",
        color="gray",
    )
    st.badge(
        f"Test MAPE {test_metrics['mape']:.2f}",
        icon=":material/query_stats:",
        color="orange",
    )

tab_predict, tab_batch, tab_insights, tab_about = st.tabs(
    ["Predict", "Batch", "Insights", "About"]
)

with tab_predict:
    render_predict_tab(model)

with tab_batch:
    render_batch_tab(model)

with tab_insights:
    render_insights_tab(model)

with tab_about:
    render_about_tab(model)

st.caption(
    "A planning aid, not a guarantee. The model is trained on historical "
    "trending videos and should be retrained before operational use."
)
