"""About and model card tab."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from yt_views.config import MODEL_PATH
from yt_views.pipeline import ViewsModel
from yt_views.schema import CATEGORY_NAMES, DATA_DICTIONARY
from yt_views.ui import fmt_count, fmt_views


def _data_dictionary() -> pd.DataFrame:
    frame = pd.DataFrame(DATA_DICTIONARY)
    return frame.rename(
        columns={
            "feature": "Feature",
            "description": "Description",
            "type": "Type",
            "used": "Used by model",
        }
    )


def _business_metrics(model: ViewsModel) -> None:
    test = model.test_predictions.copy()
    test["rank"] = test["predicted"].rank(pct=True, method="first")
    top = test[test["rank"] > 0.8]
    captured = top["actual"].sum() / test["actual"].sum()
    lift = captured / 0.2

    with st.container(horizontal=True):
        st.metric(
            "Top-20% view capture",
            f"{captured:.1%}",
            f"{lift:.2f}× vs random",
            border=True,
        )
        st.metric(
            "Median absolute error",
            fmt_views(model.metrics["test"]["median_ae"]),
            border=True,
        )
        st.metric(
            "Channels in training",
            fmt_count(model.training_summary["channels"]),
            border=True,
        )


def render_about_tab(model: ViewsModel) -> None:
    st.markdown(
        "A creator wants to know whether a planned video is worth the "
        "production effort. This tool scores a video before upload using only "
        "signals the creator controls: channel history, metadata, and publish "
        "timing."
    )

    st.markdown(
        "The project started as a notebook that leaked post-upload engagement "
        "metrics into the model. The revamp removes that leakage: one row per "
        "video, causal channel history, a channel-group split, and a log-scale "
        "target. The numbers in this app are therefore lower than the original "
        "headline — and honest."
    )

    _business_metrics(model)

    st.subheader("Model card")
    test = model.metrics["test"]
    summary = model.training_summary
    model_card = pd.DataFrame(
        [
            ("Algorithm", model.model_name),
            ("Target", "Views at the latest trending snapshot, modelled as log1p"),
            ("Training videos", f"{summary['train_rows']:,}"),
            ("Validation videos", f"{summary['val_rows']:,}"),
            ("Test videos", f"{summary['test_rows']:,}"),
            ("Channels", f"{summary['channels']:,}"),
            ("Features", f"{summary['feature_count']}"),
            ("Split", summary["split"]),
            ("Test MAE", f"{test['mae']:,.0f}"),
            ("Test MAPE", f"{test['mape']:.3f}"),
            ("Test R² (log)", f"{test['r2_log']:.3f}"),
            ("Test within ±50%", f"{test['within_50pct']:.1%}"),
            ("Artifact", f"`{MODEL_PATH.name}`"),
        ],
        columns=["Item", "Value"],
    )
    st.dataframe(model_card, hide_index=True)

    with st.expander("Library versions"):
        versions = model.bundle.get("library_versions", {})
        st.dataframe(
            pd.DataFrame(
                [(name, value) for name, value in versions.items()],
                columns=["Library", "Version"],
            ),
            hide_index=True,
        )

    st.subheader("How it works")
    st.markdown(
        "1. **Clean the text.** Titles, descriptions, and tags are translated "
        "once, cleaned with NLTK, and scored with TextBlob.\n"
        "2. **Build causal history.** For each video, channel average and "
        "median views come only from earlier videos by the same channel.\n"
        "3. **Split by channel.** Whole channels go to train, validation, or "
        "test, so the evaluation measures performance on new channels.\n"
        "4. **Predict log views.** A Random Forest fits `log1p(views)`; the app "
        "converts the output back to raw views and adds an empirical range."
    )

    st.subheader("Data dictionary")
    st.dataframe(
        _data_dictionary(),
        hide_index=True,
        column_config={
            "Description": st.column_config.TextColumn(width="large"),
            "Type": st.column_config.TextColumn(width="small"),
            "Used by model": st.column_config.TextColumn(width="small"),
        },
    )

    st.subheader("Categories")
    st.markdown(" ".join(f":gray-badge[{name}]" for name in CATEGORY_NAMES))

    st.subheader("Final feature set")
    st.markdown(
        "- **10 numeric inputs:** channel average/median/count, title length, "
        "description length, tag count, three sentiment scores, publish hour.\n"
        "- **10 one-hot category columns** (11 categories, first dropped).\n"
        "- **Stack:** Python, pandas, scikit-learn, XGBoost, TextBlob/NLTK, "
        "Altair, Streamlit, and a shared `yt_views` feature contract."
    )

    test_mape = model.metrics["test"]["mape"]
    test_median_ae = model.metrics["test"]["median_ae"]
    st.subheader("Limitations")
    st.markdown(
        "- The data covers Indian YouTube trending videos from 2017–2018. "
        "Audience behavior and recommendation systems have changed since "
        "then; retrain before operational use.\n"
        "- Only channels present in the training data have reliable history. "
        "New channels fall back to the training median and are flagged.\n"
        f"- View counts are heavy-tailed. Test MAPE is {test_mape:.2f}; the "
        f"median error ({test_median_ae:,.0f} views) and top-20% ranking lift "
        "are more useful than a single average.\n"
        "- Correlation is not causation. Feature importance describes what the "
        "model uses, not what a creator should change to guarantee views.\n"
        "- The target is views at the latest trending snapshot, not lifetime "
        "views. Videos that never trend are outside the training distribution."
    )

    st.subheader("Author")
    st.markdown(
        "**Muhammad Cikal Merdeka** — Data Analyst / Data Scientist\n\n"
        "[GitHub](https://github.com/mcikalmerdeka) · "
        "[LinkedIn](https://www.linkedin.com/in/mcikalmerdeka) · "
        "[Email](mailto:mcikalmerdeka@gmail.com)"
    )
    st.caption(
        "Built with Python, scikit-learn, XGBoost, pandas, Altair, and "
        "Streamlit. The notebook and the app share the same feature contract."
    )
