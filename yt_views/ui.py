"""Presentation helpers: formatting and Altair charts."""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd

from .schema import VIEW_TIER_LABELS

ACCENT = "#C1121F"
INK = "#1A1A1A"
MUTED = "#6B7280"
TEAL = "#2A9D8F"
GOLD = "#E9C46A"
BLUE = "#1D3557"
POSITIVE = "#2A9D8F"
NEGATIVE = "#C1121F"

TIER_COLORS = {
    "Low": "#457B9D",
    "Medium": "#E9C46A",
    "High": "#C1121F",
}


def fmt_views(value: float) -> str:
    """Compact, human-readable view count."""
    value = float(max(value, 0))
    if value < 1_000:
        return f"{value:,.0f}"
    if value < 1_000_000:
        return f"{value / 1_000:.1f}K"
    if value < 1_000_000_000:
        return f"{value / 1_000_000:.1f}M"
    return f"{value / 1_000_000_000:.1f}B"


def fmt_count(value: float) -> str:
    return f"{float(value):,.0f}"


def fmt_percent(value: float) -> str:
    return f"{float(value):.1%}"


def fmt_range(lower: float, upper: float) -> str:
    return f"{fmt_views(lower)} – {fmt_views(upper)}"


def _log_domain(values: pd.Series) -> tuple[float, float]:
    clean = pd.to_numeric(values, errors="coerce").dropna()
    clean = clean[clean > 0]
    if clean.empty:
        return 1.0, 1_000_000.0
    return float(clean.min() * 0.75), float(clean.max() * 1.35)


def views_position_chart(
    predicted: float,
    lower: float,
    upper: float,
    reference: pd.Series,
    tier: str,
) -> alt.Chart:
    """Show where a prediction sits in the held-out view distribution."""
    low, high = _log_domain(reference)
    p10, p50, p90 = (
        float(reference.quantile(0.10)),
        float(reference.quantile(0.50)),
        float(reference.quantile(0.90)),
    )
    ticks = pd.DataFrame(
        {
            "value": [p10, p50, p90],
            "label": ["p10", "median", "p90"],
        }
    )
    band = (
        alt.Chart(pd.DataFrame({"start": [p10], "end": [p90]}))
        .mark_rect(color="#E7E0D5", opacity=0.8, height=24)
        .encode(x="start:Q", x2="end:Q")
    )
    rules = (
        alt.Chart(ticks)
        .mark_rule(color=MUTED, strokeDash=[4, 4])
        .encode(x=alt.X("value:Q", scale=alt.Scale(type="log", domain=[low, high])))
    )
    labels = (
        alt.Chart(ticks)
        .mark_text(dy=-26, fontSize=11, color=MUTED)
        .encode(x="value:Q", text="label:N")
    )
    point = (
        alt.Chart(
            pd.DataFrame(
                {
                    "predicted": [predicted],
                    "lower": [lower],
                    "upper": [upper],
                    "tier": [tier],
                }
            )
        )
        .mark_circle(size=180, stroke="white", strokeWidth=2)
        .encode(
            x=alt.X(
                "predicted:Q",
                scale=alt.Scale(type="log", domain=[low, high]),
                title="Predicted views (log scale)",
            ),
            y=alt.value(12),
            color=alt.Color(
                "tier:N",
                scale=alt.Scale(
                    domain=list(TIER_COLORS),
                    range=list(TIER_COLORS.values()),
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("predicted:Q", title="Predicted", format=",.0f"),
                alt.Tooltip("lower:Q", title="Low", format=",.0f"),
                alt.Tooltip("upper:Q", title="High", format=",.0f"),
            ],
        )
    )
    interval = (
        alt.Chart(
            pd.DataFrame({"lower": [lower], "upper": [upper]})
        )
        .mark_rule(color=ACCENT, strokeWidth=3)
        .encode(x="lower:Q", x2="upper:Q", y=alt.value(12))
    )
    return (
        alt.layer(band, rules, labels, interval, point)
        .properties(height=110)
        .configure_view(stroke=None)
    )


def sensitivity_chart(table: pd.DataFrame) -> alt.Chart:
    """Horizontal bars for counterfactual sensitivity."""
    order = table["display"].tolist()
    return (
        alt.Chart(table)
        .mark_bar(cornerRadius=4)
        .encode(
            x=alt.X("delta_log:Q", title="Effect on log predicted views"),
            y=alt.Y("display:N", title=None, sort=order),
            color=alt.Color(
                "direction:N",
                scale=alt.Scale(
                    domain=["Raises prediction", "Lowers prediction"],
                    range=[POSITIVE, NEGATIVE],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("display:N", title="Input"),
                alt.Tooltip("delta_log:Q", title="Effect", format="+.3f"),
            ],
        )
        .properties(height=alt.Step(30))
    )


def predicted_vs_actual_chart(test_predictions: pd.DataFrame) -> alt.Chart:
    """Log-log scatter of held-out predictions against actual views."""
    frame = test_predictions.copy()
    low, high = _log_domain(pd.concat([frame["actual"], frame["predicted"]]))
    points = (
        alt.Chart(frame)
        .mark_circle(size=30, opacity=0.45)
        .encode(
            x=alt.X(
                "actual:Q",
                scale=alt.Scale(type="log", domain=[low, high]),
                title="Actual views",
            ),
            y=alt.Y(
                "predicted:Q",
                scale=alt.Scale(type="log", domain=[low, high]),
                title="Predicted views",
            ),
            color=alt.Color(
                "tier:N",
                scale=alt.Scale(
                    domain=list(TIER_COLORS),
                    range=list(TIER_COLORS.values()),
                ),
                title="Tier",
            ),
            tooltip=[
                alt.Tooltip("channel_title:N", title="Channel"),
                alt.Tooltip("category_name:N", title="Category"),
                alt.Tooltip("actual:Q", title="Actual", format=",.0f"),
                alt.Tooltip("predicted:Q", title="Predicted", format=",.0f"),
            ],
        )
    )
    diagonal = (
        alt.Chart(pd.DataFrame({"x": [low, high]}))
        .mark_line(strokeDash=[6, 4], color=INK, strokeWidth=1.2)
        .encode(x="x:Q", y="x:Q")
    )
    return (points + diagonal).properties(height=320)


def tier_error_chart(tier_table: pd.DataFrame) -> alt.Chart:
    """MAPE by predicted tier."""
    return (
        alt.Chart(tier_table)
        .mark_bar(cornerRadius=4)
        .encode(
            x=alt.X("tier:N", sort=list(VIEW_TIER_LABELS), title=None),
            y=alt.Y("mape:Q", axis=alt.Axis(format="%"), title="MAPE"),
            color=alt.Color(
                "tier:N",
                scale=alt.Scale(
                    domain=list(TIER_COLORS),
                    range=list(TIER_COLORS.values()),
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("tier:N", title="Tier"),
                alt.Tooltip("videos:Q", title="Videos", format=","),
                alt.Tooltip("mape:Q", title="MAPE", format=".1%"),
                alt.Tooltip("mae:Q", title="MAE", format=",.0f"),
            ],
        )
        .properties(height=260)
    )


def importance_chart(
    table: pd.DataFrame, metric: str = "gini"
) -> alt.Chart:
    """Feature importance bars, defaulting to the model's Gini importance."""
    if metric not in table.columns:
        metric = "permutation" if "permutation" in table.columns else table.columns[0]
    order = table["display"].tolist()
    titles = {
        "gini": "Gini importance",
        "permutation": "Increase in log-scale MAE when shuffled",
    }
    tooltips = [
        alt.Tooltip("display:N", title="Feature"),
        alt.Tooltip("gini:Q", title="Gini", format=".4f")
        if "gini" in table.columns
        else alt.Tooltip("display:N", title="Feature"),
        alt.Tooltip("permutation:Q", title="Permutation", format="+.4f")
        if "permutation" in table.columns
        else alt.Tooltip("display:N", title="Feature"),
    ]
    return (
        alt.Chart(table)
        .mark_bar(cornerRadius=4, color=ACCENT)
        .encode(
            x=alt.X(f"{metric}:Q", title=titles.get(metric, metric)),
            y=alt.Y("display:N", title=None, sort=order),
            tooltip=tooltips,
        )
        .properties(height=alt.Step(25))
    )


def views_histogram(test_predictions: pd.DataFrame) -> alt.Chart:
    """Distribution of held-out actual views on a log scale."""
    frame = test_predictions.copy()
    frame["log_views"] = np.log10(frame["actual"].clip(lower=1))
    return (
        alt.Chart(frame)
        .mark_bar(color=BLUE, opacity=0.8, cornerRadius=2)
        .encode(
            x=alt.X(
                "log_views:Q",
                bin=alt.Bin(maxbins=28),
                title="Actual views (log10)",
            ),
            y=alt.Y("count():Q", title="Videos"),
            tooltip=[alt.Tooltip("count():Q", title="Videos")],
        )
        .properties(height=260)
    )


def category_chart(category_counts: pd.DataFrame) -> alt.Chart:
    """Video counts by category."""
    return (
        alt.Chart(category_counts)
        .mark_bar(cornerRadius=4, color=TEAL, opacity=0.9)
        .encode(
            x=alt.X("videos:Q", title="Videos"),
            y=alt.Y("category_name:N", title=None, sort="-x"),
            tooltip=[
                alt.Tooltip("category_name:N", title="Category"),
                alt.Tooltip("videos:Q", title="Videos", format=","),
            ],
        )
        .properties(height=300)
    )


def channel_history_chart(channel_profiles: pd.DataFrame) -> alt.Chart:
    """Distribution of channel average views."""
    frame = channel_profiles.copy()
    frame["log_avg"] = np.log10(frame["channel_avg_views"].clip(lower=1))
    return (
        alt.Chart(frame)
        .mark_bar(color=GOLD, opacity=0.85, cornerRadius=2)
        .encode(
            x=alt.X(
                "log_avg:Q",
                bin=alt.Bin(maxbins=26),
                title="Channel average views (log10)",
            ),
            y=alt.Y("count():Q", title="Channels"),
            tooltip=[alt.Tooltip("count():Q", title="Channels")],
        )
        .properties(height=260)
    )
