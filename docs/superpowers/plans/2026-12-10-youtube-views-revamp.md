# YouTube Views Revamp Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the notebook around a reproducible `utils/`-based pipeline, produce a fresh model bundle, and ship a polished Streamlit app that replaces the Gradio/Hugging Face deployment.

**Architecture:** A `yt_views/` package owns the schema, feature engineering, artifact contract, and UI. The notebook imports the same feature and pipeline code it trains, eliminating training/serving drift. The artifact is one joblib bundle containing the model, fitted encoders/scalers, metrics, thresholds, reference distributions, and channel profiles.

**Tech Stack:** Python 3.14, uv, pandas 3, scikit-learn 1.10, XGBoost 3.4, Utils (vendored `data-science-utils`), TextBlob/NLTK, Streamlit 1.68, Altair 6, pytest, nbconvert/nbclient.

**Spec:** `docs/superpowers/specs/2026-12-10-youtube-views-revamp-design.md`

## Global Constraints

- Work only on branch `feat/yt-view-predict`; never touch `reference_revamp_v2/` contents.
- `utils/` is vendored and must not be edited.
- No `as any`-style suppressions, no bare `except:`, no empty except blocks.
- Every function ≤ 60 lines, ≤ 4 parameters; split otherwise.
- Model artifact must reload under the project's current scikit-learn/XGBoost.
- Notebook must execute from a clean kernel with `nbconvert --execute`; no placeholder outputs.
- Tests use pytest; app tests use `streamlit.testing.v1.AppTest`.
- No new runtime dependency unless already required by the app; dev deps (`pytest`, `nbconvert`, `nbclient`) are allowed.
- Owner commits are delegated for this branch, so commit at each checkpoint.

---

### Task 1: Project hygiene and dependencies

**Files:**
- Modify: `pyproject.toml`
- Modify: `requirements.txt`
- Modify: `.gitignore`
- Test: none (configuration)

**Interfaces:**
- Produces: `uv run pytest` and `uv run jupyter nbconvert` work; reference folders stay untracked.

- [x] **Step 1: Add dev tools**

Run:
```powershell
uv add --dev pytest nbconvert nbclient
uv add altair nltk
```
Expected: `pyproject.toml` and `uv.lock` update.

- [x] **Step 2: Update `requirements.txt`**

Add `altair`, `nltk`, and keep the existing runtime list. Do not add dev tools to the deployment requirements.

- [x] **Step 3: Ignore reference work**

Append to `.gitignore`:
```gitignore
# Local reference implementations
reference/
reference_revamp/
reference_revamp_v2/
```

- [x] **Step 4: Verify imports**

Run: `uv run python -c "import pytest, nbconvert, nbclient, altair, nltk; print('ok')"`
Expected: `ok`.

- [x] **Step 5: Commit**

```powershell
git add pyproject.toml uv.lock requirements.txt .gitignore
git commit -m "chore: add notebook and app dev tooling"
```

---

### Task 2: Shared schema and feature engineering

**Files:**
- Create: `yt_views/__init__.py`
- Create: `yt_views/config.py`
- Create: `yt_views/schema.py`
- Create: `yt_views/features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Produces:
  - `PROJECT_ROOT`, `MODEL_PATH`, `BATCH_EXAMPLE_PATH` in `config.py`.
  - `TARGET_COLUMN`, `CATEGORY_ID_TO_NAME`, `CATEGORY_NAMES`, `NUMERIC_FEATURES`, `CATEGORICAL_FEATURES`, `TEXT_CLEAN_OPTIONS`, `SCALING_CONFIG`, `VIEW_TIER_LABELS`, `FEATURE_DISPLAY_NAMES`, `DATA_DICTIONARY`.
  - `add_category_name(df) -> pd.DataFrame`
  - `add_text_features(df) -> pd.DataFrame`
  - `add_datetime_features(df) -> pd.DataFrame`
  - `add_channel_history(df) -> pd.DataFrame`
  - `raw_to_inference_frame(raw: pd.DataFrame) -> pd.DataFrame`
  - `fit_feature_pipeline(train: pd.DataFrame) -> tuple[dict, dict, list[str]]`
  - `transform_feature_pipeline(df, encoders, scalers, feature_columns) -> pd.DataFrame`
  - `assign_channel_splits(df, train_size=0.75, val_size=0.15, test_size=0.10, random_state=42) -> pd.DataFrame`

- [x] **Step 1: Write failing tests**

`tests/test_features.py` must pin:
```python
def test_rare_category_becomes_other():
    df = pd.DataFrame({"category_id": ["1", "2", "30", "43", "15", "19"]})
    out = add_category_name(df)
    assert out["category_name"].tolist() == [
        "Film & Animation", "Other", "Other", "Other", "Other", "Other"
    ]

def test_raw_lengths_and_tag_count_use_raw_text():
    df = pd.DataFrame({
        "title": ["Hello world"], "description": ["abc"], "tags": ["a|b|c"],
        "category_id": ["24"],
    })
    out = raw_to_inference_frame(_with_channel_stats(df))
    assert out.loc[0, "len_title"] == 11
    assert out.loc[0, "desc_len"] == 3
    assert out.loc[0, "No_tags"] == 3
    assert out.loc[0, "publish_hour"] == 18

def test_channel_history_is_causal():
    df = pd.DataFrame({
        "channel_title": ["A", "A", "A"],
        "publish_time_fixed": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        "views": [100, 300, 500],
    })
    out = add_channel_history(df)
    assert out["channel_video_count"].tolist() == [0, 1, 2]
    assert out.loc[0, "channel_avg_views"] != out.loc[0, "channel_avg_views"] or pd.isna(out.loc[0, "channel_avg_views"])
    assert out.loc[1, "channel_avg_views"] == 100
    assert out.loc[2, "channel_avg_views"] == 200
    assert out.loc[2, "channel_median_views"] == 200

def test_inference_frame_has_no_nan_and_expected_columns():
    row = _inference_row()
    frame = raw_to_inference_frame(row)
    for column in NUMERIC_FEATURES + ["category_name"]:
        assert column in frame.columns
    assert frame[NUMERIC_FEATURES].isna().sum().sum() == 0
```

- [x] **Step 2: Run tests and verify failure**

Run: `uv run pytest tests/test_features.py -v`
Expected: collection fails / `ModuleNotFoundError` for `yt_views`.

- [x] **Step 3: Implement schema**

Pin exact values from the spec:
- 10 numeric features.
- 11 final categories; ids 1, 10, 17, 22, 23, 24, 25, 26, 27, 28 keep names; ids 2, 15, 19, 20, 29, 30, 43 map to `Other`.
- `TEXT_CLEAN_OPTIONS` exactly as used in the old notebook (lemmatize, stopwords, min token length 2, no spell correction).
- `SCALING_CONFIG`: robust for channel/length/tag features; minmax for sentiment/length/hour.
- Data dictionary for the About tab.

- [x] **Step 4: Implement features**

`raw_to_inference_frame` accepts either `category_name` or `category_id`, either
`publish_time` or `publish_date` + `publish_time`, and requires the three channel
stats. It computes cleaned text with `TextPreprocessor` and TextBlob sentiments.
`add_channel_history` leaves first-video averages as `NaN`; the notebook fills them
with the training median after splitting.

- [x] **Step 5: Run tests and verify pass**

Run: `uv run pytest tests/test_features.py -v`
Expected: all pass.

- [x] **Step 6: Commit**

```powershell
git add yt_views tests/test_features.py
git commit -m "feat: add shared youtube feature contract"
```

---

### Task 3: Modeling wrapper and artifact pipeline

**Files:**
- Create: `yt_views/modeling.py`
- Create: `yt_views/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces:
  - `LogTargetRegressor(estimator)` with `fit`, `predict`, `predict_log`, `feature_importances_`.
  - `evaluate_predictions(y_true, y_pred) -> dict`
  - `tier_from_views(views, low_max, high_min) -> str`
  - `ViewsModel.load(path)`, `.predict_frame(raw) -> pd.DataFrame`, `.predict_one(raw) -> dict`, `.explain(model_input, top_n=6) -> pd.DataFrame`, `.save(path)`.
- Consumes: Task 2 functions and constants.

- [x] **Step 1: Write failing tests**

`tests/test_pipeline.py` must pin:
```python
def test_artifact_loads_and_scores(sample_artifact_path):
    model = ViewsModel.load(sample_artifact_path)
    result = model.predict_one(_valid_raw_row())
    assert result["predicted_views"] > 0
    assert result["lower_views"] <= result["predicted_views"] <= result["upper_views"]
    assert result["tier"] in {"Low", "Medium", "High"}

def test_batch_prediction_returns_one_row_per_input(sample_artifact_path):
    model = ViewsModel.load(sample_artifact_path)
    raw = pd.concat([_valid_raw_row(), _valid_raw_row()], ignore_index=True)
    out = model.predict_frame(raw)
    assert len(out) == 2
    assert {"predicted_views", "lower_views", "upper_views", "tier"} <= set(out.columns)

def test_explanation_is_finite(sample_artifact_path):
    model = ViewsModel.load(sample_artifact_path)
    frame = model.prepare(_valid_raw_row())
    out = model.explain(frame, top_n=5)
    assert len(out) == 5
    assert np.isfinite(out["delta_log"]).all()
```

- [x] **Step 2: Run tests and verify failure**

Run: `uv run pytest tests/test_pipeline.py -v`
Expected: `ModuleNotFoundError` or missing artifact fixture.

- [x] **Step 3: Implement `LogTargetRegressor`**

Subclass `BaseEstimator, RegressorMixin`; clone the inner estimator in `fit`; fit on
`np.log1p(y)`; `predict` returns `np.expm1(...)` clipped at 0; expose
`predict_log` and `feature_importances_`.

- [x] **Step 4: Implement `ViewsModel`**

`from_bundle`/`load` accepts the dict contract in the spec. `prepare` runs
`raw_to_inference_frame` + `transform_feature_pipeline`. `predict_frame` adds
`predicted_views`, `lower_views`, `upper_views`, `tier`, `is_new_channel`.
`explain` computes counterfactual sensitivity using the training medians stored in the
bundle; category effect is measured against the mean category prediction.

- [x] **Step 5: Add a fixture artifact**

Create `tests/fixtures/build_sample_artifact.py` that trains a tiny
`RandomForestRegressor` on 60 synthetic rows using Task 2's pipeline and writes
`tests/fixtures/sample_artifact.joblib`. The fixture is a test aid, not a deliverable.
Add `sample_artifact_path` in `tests/conftest.py`.

- [x] **Step 6: Run tests and verify pass**

Run: `uv run pytest tests/test_pipeline.py -v`
Expected: all pass.

- [x] **Step 7: Commit**

```powershell
git add yt_views/modeling.py yt_views/pipeline.py tests
git commit -m "feat: add model bundle and prediction pipeline"
```

---

### Task 4: Revamped notebook

**Files:**
- Create (temp, outside repo): `C:\Users\Cikal Merdeka\AppData\Local\Temp\opencode\build_notebook.py`
- Replace: `notebook.ipynb`
- Produce: `models/youtube_views_model.joblib`, `data/batch_example.csv`, `output/*.png`

**Interfaces:**
- Consumes: Task 2 and Task 3.
- Produces: the exact artifact contract in the spec; executed notebook outputs.

- [x] **Step 1: Build the notebook programmatically**

Use `nbformat.v4` in the temp builder. Sections:
1. Title, problem, goals, objectives, business metrics (MAPE main, within-±50% secondary).
2. Stage 1 EDA: load raw Excel; `check_data_information`; transform datetime/category;
   load translated CSV; exact dedupe; numerical, categorical, date, bivariate and
   multivariate analysis with `utils` plotting helpers; text preprocessing with
   `TextPreprocessor`, `TextVisualizer`, `get_text_stats`.
3. Stage 2 preprocessing: video-level dedupe; causal channel history; category
   grouping; split by channel 75/15/10; leakage-safe fill; outlier detection (document
   why target rows are not removed); encoding with `feature_encoding`; scaling with
   `feature_scaling`; feature selection tables.
4. Stage 3 modelling: baselines on log target with `eval_regression`; random-search
   tuning for RandomForest and XGBoost; validation MAPE selection; permutation and
   Gini importance; final test evaluation once; error-by-tier and business simulation.
5. Stage 4 deployment: build and save the bundle; reload; score a raw sample through
   `yt_views`; model card and limitations.

Every code cell must run in order; no commented-out dead code, no Colab block, no
hard-coded preprocessed input.

- [x] **Step 2: Execute headlessly**

Run:
```powershell
uv run jupyter nbconvert --to notebook --execute --inplace notebook.ipynb --ExecutePreprocessor.timeout=3600
```
Expected: `Writing ... bytes to notebook.ipynb` and no traceback.

- [x] **Step 3: Verify artifact**

Run a temp script that loads `models/youtube_views_model.joblib`, checks every contract
key, scores `data/batch_example.csv` through `ViewsModel`, and prints metrics.
Expected: all keys present, all rows scored, metrics match the notebook's final test
markdown.

- [x] **Step 4: Update markdown findings in place**

Use `nbformat.read`/`write` to replace any placeholder findings with the actual metric
values from the executed run. Re-run only if code changed.

- [x] **Step 5: Commit**

```powershell
git add notebook.ipynb models/youtube_views_model.joblib data/batch_example.csv output
git commit -m "feat: rebuild notebook with causal channel features and honest evaluation"
```

---

### Task 5: Streamlit app shell, theme, and Predict tab

**Files:**
- Create: `streamlit_app.py`
- Create: `yt_views/analytics.py`
- Create: `yt_views/ui.py`
- Create: `yt_views/views/__init__.py`
- Create: `yt_views/views/predict.py`
- Create: `.streamlit/config.toml`
- Test: `tests/test_app.py` (render + submit)

**Interfaces:**
- Consumes: `ViewsModel`, `config.py`, `schema.py`.
- Produces: `render_predict_tab(model: ViewsModel) -> None`; `main()` entry behavior.

- [x] **Step 1: Write the failing app test**

```python
def test_predict_form_submits(app):
    app.run()
    assert not app.exception
    app.number_input(key="predict_channel_avg").set_value(250_000)
    app.number_input(key="predict_channel_median").set_value(200_000)
    app.number_input(key="predict_channel_count").set_value(10)
    app.text_input(key="predict_title").set_value("A test video title")
    app.text_area(key="predict_description").set_value("A test description")
    app.text_input(key="predict_tags").set_value("a|b|c")
    app.selectbox(key="predict_category").set_value("Education")
    app.button(key="predict_submit").click()
    app.run()
    assert not app.exception
    assert app.session_state["predict_result"]["predicted_views"] > 0
```

- [x] **Step 2: Run and verify failure**

Run: `uv run pytest tests/test_app.py -v`
Expected: `FileNotFoundError` for `streamlit_app.py`.

- [x] **Step 3: Implement shell and theme**

`streamlit_app.py` sets page config, loads the bundle with `@st.cache_resource`, errors
cleanly if missing, renders header badges, and delegates tabs. `.streamlit/config.toml`
defines light/dark themes, Space Grotesk/DM Sans fonts, red accent, 10px radius, chart
colors.

- [x] **Step 4: Implement Predict tab**

Channel preset selectbox outside the form with an `on_change` callback that fills
session-state keys; form with channel inputs, title/description/tags, category, date
and time. Submit stores a result dict in `st.session_state`. Render metrics, log-scale
view gauge, sensitivity chart, input summary. Include high/low example buttons and
new-channel warning.

- [x] **Step 5: Run test and verify pass**

Run: `uv run pytest tests/test_app.py::test_predict_form_submits -v`
Expected: pass.

- [x] **Step 6: Commit**

```powershell
git add streamlit_app.py yt_views .streamlit tests/test_app.py
git commit -m "feat: add streamlit app shell and prediction tab"
```

---

### Task 6: Batch tab

**Files:**
- Create: `yt_views/views/batch.py`
- Test: extend `tests/test_app.py`

**Interfaces:**
- Produces: `render_batch_tab(model: ViewsModel) -> None`.
- Consumes: `BATCH_EXAMPLE_PATH`, `ViewsModel.predict_frame`.

- [ ] **Step 1: Write failing test**

```python
def test_batch_example_scores(app):
    app.run()
    app.segmented_control(key="batch_source").set_value("Example data")
    app.run()
    assert not app.exception
    assert app.session_state["batch_result_count"] > 0
```

- [ ] **Step 2: Run and verify failure**

Run: `uv run pytest tests/test_app.py::test_batch_example_scores -v`
Expected: missing widget / no batch tab.

- [ ] **Step 3: Implement batch scoring**

Segmented control for upload/example; CSV read with `pd.read_csv`; required-column
validation with clear errors; `model.predict_frame`; metrics row; dataframe with
NumberColumn/ProgressColumn; download button; expected-columns expander; template
download.

- [ ] **Step 4: Run test and verify pass**

Run: `uv run pytest tests/test_app.py::test_batch_example_scores -v`
Expected: pass.

- [ ] **Step 5: Commit**

```powershell
git add yt_views/views/batch.py tests/test_app.py
git commit -m "feat: add batch scoring tab"
```

---

### Task 7: Insights and About tabs

**Files:**
- Create: `yt_views/views/insights.py`
- Create: `yt_views/views/about.py`
- Test: extend `tests/test_app.py` render check.

**Interfaces:**
- Produces: `render_insights_tab(model) -> None`, `render_about_tab(model) -> None`.
- Consumes: bundle metrics, test predictions, feature importance, channel profiles, data dictionary.

- [ ] **Step 1: Implement insight helpers**

`analytics.py`: `tier_metrics(test_predictions)`, `percentile_rank`, `summary_stats`.
`ui.py`: Altair charts for gauge, sensitivity, predicted-vs-actual, error-by-tier,
importance, view distribution, category counts, channel history distribution.

- [ ] **Step 2: Implement Insights tab**

Headline metrics (MAE, MAPE, R², within ±50%); captions explaining the channel-group
split and log target; charts in bordered cards; dataset overview; limitations caption.

- [ ] **Step 3: Implement About tab**

Problem, approach, model card, data dictionary table, feature list, category list,
limitations, author links, stack. No emoji-heavy copy; Material icons only.

- [ ] **Step 4: Add render assertions**

```python
def test_all_tabs_render(app):
    app.run()
    assert not app.exception
    assert any("Insights" in tab.label for tab in app.tabs)
    assert any("About" in tab.label for tab in app.tabs)
```

- [ ] **Step 5: Run all app tests**

Run: `uv run pytest tests/test_app.py -v`
Expected: pass.

- [ ] **Step 6: Commit**

```powershell
git add yt_views/analytics.py yt_views/ui.py yt_views/views tests/test_app.py
git commit -m "feat: add insights and about tabs"
```

---

### Task 8: README, cleanup, and final verification

**Files:**
- Modify: `README.md`
- Delete: `app.py`, `models/random_forest_model.joblib`, `models/encoders.joblib`,
  `models/scalers.joblib`, `other/workflows/deploy.yml`
- Modify: `pyproject.toml` if test config needed
- Test: full suite + app smoke run

**Interfaces:** none new.

- [ ] **Step 1: Rewrite README**

Include: project overview, actual key results from the executed notebook, project
structure, quick start (`uv sync`, `streamlit run streamlit_app.py`, `uv run pytest`),
features, model methodology (video dedupe, causal channel history, group split, log
target), data dictionary, honest limitations, author links. Remove Gradio and Hugging
Face references.

- [ ] **Step 2: Remove dead code and artifacts**

Delete the old Gradio app, old model artifacts, and the Hugging Face workflow. Confirm
no imports of `gradio` remain with `rg -n "gradio|huggingface|hf_space"`.

- [ ] **Step 3: Run full tests**

Run: `uv run pytest -v`
Expected: all pass.

- [ ] **Step 4: Run the app**

Run: `uv run streamlit run streamlit_app.py --server.headless true --server.port 8501`
for a smoke check, then stop it. Confirm the process starts and serves the app.

- [ ] **Step 5: Verify notebook and artifact one more time**

Confirm `models/youtube_views_model.joblib` loads, the test metrics in the bundle are
the README metrics, and `data/batch_example.csv` scores end-to-end.

- [ ] **Step 6: Commit and push**

```powershell
git add README.md pyproject.toml
git add -A
git commit -m "docs: document revamped notebook and streamlit app"
git push origin feat/yt-view-predict
```

If LFS credentials block the push, report the exact failure and leave the branch
committed locally.
