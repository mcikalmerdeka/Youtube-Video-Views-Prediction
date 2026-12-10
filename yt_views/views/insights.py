"""Model and dataset insights tab."""

from __future__ import annotations

import streamlit as st

from yt_views.analytics import history_metrics, importance_table, tier_metrics
from yt_views.pipeline import ViewsModel
from yt_views.ui import (
    category_chart,
    channel_history_chart,
    fmt_percent,
    fmt_views,
    importance_chart,
    predicted_vs_actual_chart,
    tier_error_chart,
    views_histogram,
)


def _headline_metrics(model: ViewsModel) -> None:
    test = model.metrics["test"]
    validation = model.metrics["validation"]

    with st.container(horizontal=True):
        st.metric("Test MAE", fmt_views(test["mae"]), border=True)
        st.metric("Test MAPE", fmt_percent(test["mape"]), border=True)
        st.metric("R² (log)", f"{test['r2_log']:.3f}", border=True)
        st.metric("Within ±50%", fmt_percent(test["within_50pct"]), border=True)

    test_channels = model.test_predictions["channel_title"].nunique()
    st.caption(
        f"Held-out test set: {len(model.test_predictions):,} videos from "
        f"{test_channels:,} channels the model never saw. Validation MAPE: "
        f"{validation['mape']:.3f}. Target: `log1p(views)`."
    )


def _performance_section(model: ViewsModel) -> None:
    tiers = tier_metrics(model.test_predictions)
    left, right = st.columns([1.35, 1], gap="large")

    with left, st.container(border=True):
        st.markdown("**Predicted vs actual**")
        st.altair_chart(
            predicted_vs_actual_chart(model.test_predictions),
            width="stretch",
        )
        st.caption(
            "Log–log scale. Points on the dashed line are perfect "
            "predictions; the vertical spread is the irreducible noise."
        )

    with right, st.container(border=True):
        st.markdown("**Error by predicted tier**")
        st.altair_chart(tier_error_chart(tiers), width="stretch")
        st.caption(
            "High-view videos are rarer and more variable, so their error "
            "is larger even when the ranking is useful."
        )

    with st.container(border=True):
        st.markdown("**Established vs first video**")
        st.dataframe(
            history_metrics(model.test_predictions).style.format(
                {
                    "mae": "{:,.0f}",
                    "mape": "{:.3f}",
                    "within_50pct": "{:.1%}",
                }
            ),
            hide_index=True,
        )
        st.caption(
            "A channel with no prior videos falls back to the training "
            "median. The app flags those forecasts instead of hiding them."
        )


def _importance_section(model: ViewsModel) -> None:
    gini_table = importance_table(model.feature_importance, top_n=12, sort_by="gini")
    permutation_table = importance_table(
        model.feature_importance, top_n=12, sort_by="permutation"
    )

    with st.container(border=True):
        st.markdown("**Gini importance**")
        st.altair_chart(
            importance_chart(gini_table, metric="gini"), width="stretch"
        )
        st.caption(
            "Average impurity reduction across the forest. Channel history is "
            "the dominant signal; category and text features are secondary."
        )

    with st.expander("Permutation importance (log-error)"):
        st.dataframe(
            permutation_table[["display", "permutation", "gini"]].rename(
                columns={
                    "display": "Feature",
                    "permutation": "Permutation",
                    "gini": "Gini",
                }
            ),
            hide_index=True,
            column_config={
                "Permutation": st.column_config.NumberColumn(format="+.4f"),
                "Gini": st.column_config.NumberColumn(format=".4f"),
            },
        )
        st.caption(
            "Measured as the increase in log-scale MAE when a feature is "
            "shuffled. Correlated features share credit, which is why channel "
            "average and median can both look smaller here."
        )


def _dataset_section(model: ViewsModel) -> None:
    left, right = st.columns(2, gap="large")

    with left, st.container(border=True):
        st.markdown("**Actual views in the test set**")
        st.altair_chart(
            views_histogram(model.test_predictions), width="stretch"
        )
        st.caption(
            "A few videos reach tens of millions while the median is "
            "around 200K; this is why the target is modelled in log space."
        )

    with right, st.container(border=True):
        st.markdown("**Videos by category**")
        st.altair_chart(
            category_chart(model.category_counts), width="stretch"
        )
        st.caption(
            "Low-volume categories are grouped as Other so every one-hot "
            "column has enough rows to learn from."
        )

    with st.container(border=True):
        st.markdown("**Channel average views**")
        st.altair_chart(
            channel_history_chart(model.channel_profiles), width="stretch"
        )
        st.caption(
            f"The full dataset contains {model.training_summary['channels']:,} "
            "channels with very different audience sizes. Channel history is "
            "the model's strongest input."
        )


def render_insights_tab(model: ViewsModel) -> None:
    st.markdown(
        "How the model performs, what drives its decisions, and what the "
        "training data looks like — evaluated on channels it has never seen."
    )

    _headline_metrics(model)
    st.subheader("How the model performs")
    _performance_section(model)

    st.subheader("What drives predictions")
    _importance_section(model)

    st.subheader("Dataset overview")
    _dataset_section(model)

    st.caption(
        "The model is a planning aid, not a guarantee. Use the tier and range "
        "to compare ideas, and retrain on recent data before operational use."
    )
