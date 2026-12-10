"""Streamlit app smoke tests using AppTest."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


@pytest.fixture(autouse=True)
def _use_sample_artifact(sample_artifact_path: Path):
    previous = os.environ.get("YT_VIEWS_MODEL_PATH")
    os.environ["YT_VIEWS_MODEL_PATH"] = str(sample_artifact_path)
    yield
    if previous is None:
        os.environ.pop("YT_VIEWS_MODEL_PATH", None)
    else:
        os.environ["YT_VIEWS_MODEL_PATH"] = previous


def _app() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=240).run()


def test_all_tabs_render() -> None:
    app = _app()

    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Predict",
        "Batch",
        "Insights",
        "About",
    ]


def test_predict_form_submits() -> None:
    app = _app()
    app.number_input(key="predict_channel_avg").set_value(250_000.0)
    app.number_input(key="predict_channel_median").set_value(200_000.0)
    app.number_input(key="predict_channel_count").set_value(10)
    app.text_input(key="predict_title").set_value("A test video title")
    app.text_area(key="predict_description").set_value("A test description.")
    app.text_input(key="predict_tags").set_value("a|b|c")
    app.selectbox(key="predict_category").set_value("Education")
    app.button(key="predict_submit").click()

    app.run()

    assert not app.exception
    result = app.session_state["predict_result"]
    assert result["predicted_views"] > 0
    assert result["lower_views"] <= result["predicted_views"]
    assert result["predicted_views"] <= result["upper_views"]


def test_channel_preset_fills_history() -> None:
    app = _app()
    selector = app.selectbox(key="predict_channel_preset")
    preset = next(
        option
        for option in selector.options
        if option not in {"Custom channel", "Channel 0"}
    )

    selector.set_value(preset)
    app.run()

    assert not app.exception
    assert app.session_state["predict_channel_count"] > 0


def test_example_button_fills_form() -> None:
    app = _app()
    button = next(
        item for item in app.button if item.label == "Load high-view example"
    )

    button.click()
    app.run()

    assert not app.exception
    assert (
        app.session_state["predict_title"]
        == "The making of a viral documentary"
    )


def test_batch_example_scores() -> None:
    app = _app()
    app.segmented_control(key="batch_source").set_value("Example data")

    app.run()

    assert not app.exception
    assert app.session_state["batch_result_count"] > 0
    assert any(
        "predicted_views" in frame.value.columns for frame in app.dataframe
    )
