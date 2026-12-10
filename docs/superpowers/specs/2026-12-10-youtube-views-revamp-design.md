# YouTube Video Views Prediction — Revamp Design

**Date:** 2026-12-10
**Branch:** `feat/yt-view-predict`
**Status:** Approved for implementation (owner delegated spec/plan approval)

## 1. Purpose

Rebuild the project around one reproducible contract shared by the notebook and the
deployed app:

1. A revamped `notebook.ipynb` that runs top-to-bottom, uses the vendored
   `utils/` package the same way `reference_revamp_v2/notebook.ipynb` does, and
   writes a fresh model artifact.
2. A new Streamlit application that replaces the Gradio app and the Hugging Face
   Space deployment, using the reference app's package structure and the
   `developing-with-streamlit` skill for UI quality.

Success means: a clean-kernel notebook execution produces `models/youtube_views_model.joblib`;
that artifact reloads and scores raw rows; the Streamlit app starts, scores a single
video, scores a batch, and shows honest model insights.

## 2. Current-State Findings (evidence)

- `notebook.ipynb` loads `data/youtube_data_preprocessed.csv`, produced by a
  `run_preprocessing()` helper that no longer exists in `utils/`. The notebook
  cannot reproduce its own input.
- The translated data has 36,791 rows, 4,229 exact duplicates, and 20,301 duplicate
  rows per video (trending snapshots). Only 16,490 unique videos exist. The old
  random row split leaks the same video and channel across train/test.
- `channel_avg_views`, `channel_median_views`, and `channel_video_count` in the old
  preprocessed file are full-dataset group aggregates: the target row and future
  videos contribute to its own feature. `channel_historical_avg` is the only causal
  channel feature.
- The old notebook's "Final Test Set Evaluation" passes `X_val_scaled`/`y_val_clean`,
  so the reported final metrics are validation metrics, not test metrics.
- `models/random_forest_model.joblib` raises a scikit-learn incompatibility error when
  loaded under the current 1.10.0 environment.
- `app.py` is Gradio-only, duplicates preprocessing, has bare `except:` blocks, and has
  no tests. It will be removed.

These findings justify a clean rebuild rather than incremental edits.

## 3. Goals and Non-Goals

### Goals

- One definition of the feature contract, imported by both the notebook and the app.
- Honest evaluation: video-level deduplication, causal channel history, channel-group
  splits, final test evaluated once.
- A deployable artifact bundle that contains the model, fitted encoders/scalers,
  feature order, metrics, decision thresholds, reference distributions, and channel
  profiles.
- A polished four-tab Streamlit app: Predict, Batch, Insights, About.
- Automated tests for the pipeline and the app's primary form.
- No dead Gradio/Hugging Face code, no stale artifacts, no unused imports.

### Non-Goals

- Re-running machine translation of 36,791 rows at notebook runtime. Translation calls
  an external service and takes hours; the checked-in `youtube_data_translated.csv` is
  the reproducible starting point. The notebook documents how it was produced.
- Chasing a headline R². The honest channel-group evaluation is expected to be much
  lower than the old leaky numbers; the app reports it plainly.
- Adding SHAP/LIME. A dependency-free counterfactual sensitivity chart provides local
  explanations for the tree model.
- Multi-page navigation or authentication. The app is a single-page, four-tab tool.

## 4. Data Design

### 4.1 Source and cleaning

1. Start from `data/youtube_data_translated.csv` (36,791 rows).
2. Drop exact duplicates → ~32,562 rows.
3. Clean `title`, `description`, `tags` with `utils.TextPreprocessor` using the saved
   options; keep `*_original` columns. The cleaned file keeps 32,562 rows because
   normalization does not create new full-row duplicates.
4. Deduplicate to one row per video using
   `(title_original, channel_title, publish_time_fixed)`, keeping the row with the
   highest `views` (the latest trending snapshot) → 16,490 rows, 1,390 channels.
5. Drop post-upload leakage columns from modeling: `likes`, `dislikes`,
   `comment_count`, `comments_disabled`, `ratings_disabled`,
   `video_error_or_removed`, `trending_date`.

### 4.2 Categories

Raw `category_id` maps to names via a fixed dictionary. Categories with fewer than
100 videos are grouped into `Other` (`Autos & Vehicles`, `Gaming`,
`Nonprofits & Activism`, and the raw unknown ids 30/43). Final categories (11):
Entertainment, News & Politics, Music, People & Blogs, Comedy, Education,
Film & Animation, Howto & Style, Sports, Science & Technology, Other.

### 4.3 Channel history (causal)

Sort by `channel_title`, `publish_time_fixed`. For each row, compute:
- `channel_video_count`: number of earlier videos from the same channel (`cumcount`).
- `channel_avg_views`: expanding mean of earlier videos' views.
- `channel_median_views`: expanding median of earlier videos' views.

First videos have no history; their avg/median are filled with the **training split's**
median after the split, and `channel_video_count = 0`. This removes the old
self/future leakage and gives the app a meaningful "new channel" state.

### 4.4 Splitting

Split by channel, not by row, so no channel appears in two splits:
`75% train / 15% validation / 10% test`, `random_state=42`, splitting the unique
channel list twice. Expected sizes: ~12,249 / ~2,471 / ~1,647 videos.
The validation split drives model selection and tuning; the test split is scored once
at the end.

### 4.5 Target

Predict `log1p(views)` for training stability and relative-error performance.
Deployment wraps the estimator in `LogTargetRegressor`, so callers always pass raw view
counts and receive raw view counts. All reported metrics are on the raw view scale.

### 4.6 Final model features (20)

Numeric (10):
`channel_avg_views`, `channel_median_views`, `channel_video_count`, `len_title`,
`desc_len`, `No_tags`, `title_sentiment`, `description_sentiment`, `tags_sentiment`,
`publish_hour`.

Categorical (one-hot, `drop_first=True` → 10 dummies):
`category_name`.

Derived at inference:
- `len_title` / `desc_len` from the raw input strings (same definition as training).
- `No_tags` from pipe-separated tags (`0` when empty/`none`).
- Sentiments from the cleaned text using TextBlob, matching training.
- `publish_hour` from the supplied publish datetime.
- Category name from `category_name` or `category_id`.

`channel_historical_avg` is dropped: it duplicates `channel_avg_views`, contributes no
new information, and forced an extra input in the old app.

## 5. Modeling Design

### 5.1 Evaluation

Use `utils.regression_evals_and_tuning.eval_regression` on validation and test, with
plots disabled and `display=False`. Report:
- MAE, RMSE, MAPE, R² (raw views)
- R² on `log1p(views)`
- Median absolute error
- Share of predictions within ±50% of actual views

Primary selection metric: validation MAPE (business metric). Guardrails: R² and MAE.

### 5.2 Baselines and tuning

Baselines on log target: LinearRegression, Ridge, KNN, DecisionTree, RandomForest,
GradientBoosting, XGBoost. Tune RandomForest and XGBoost with
`tune_single_model(..., scoring="neg_mean_absolute_error", search_method="random",
n_iter=20, n_splits=3, n_repeats=1)`. Select the tuned model with the best validation
MAPE. Expected honest performance: validation MAPE around 0.95, test MAPE around 1.10;
R² on raw views is low (around 0.20 on test) while R² on log views is around 0.48. The
notebook and README quote the actual numbers.

### 5.3 Interpretability

- Global: model `feature_importances_` and permutation importance on validation.
- Local (app): counterfactual sensitivity. For each numeric feature, replace the input
  with its training median, predict, and report `actual_log_prediction −
  counterfactual_log_prediction`. Category effect is measured against the average
  prediction across all categories. The chart is labelled as sensitivity, not an
  additive attribution.

### 5.4 Decision support

- View tiers: training tertiles (Low < p33, Medium < p66, High ≥ p66), stored in the
  artifact. Expected p33 ≈ 118K, p66 ≈ 357K.
- Prediction range: 10th–90th percentile of validation log residuals, stored as
  `(q10, q90)`; the app shows `expm1(log_pred + q)`.
- Business simulation: rank the test set by predicted views; measure the share of total
  actual views captured by the top 20% of predictions versus a random 20% baseline.

## 6. Artifact Contract

A single joblib file: `models/youtube_views_model.joblib`.

```python
{
    "model": LogTargetRegressor,          # predicts raw views
    "model_name": str,                    # e.g. "XGBoost (tuned)"
    "target_transform": "log1p",
    "feature_columns": list[str],         # exact order
    "encoders": dict,                     # utils.feature_encoding output
    "scalers": dict,                      # utils.feature_scaling output
    "metrics": {"validation": dict, "test": dict, "cv": dict},
    "residual_quantiles": {"q10": float, "q90": float},
    "view_tiers": {"low_max": float, "high_min": float},
    "training_reference": DataFrame,      # percentiles per numeric feature
    "channel_profiles": DataFrame,        # count/avg/median/last publish/top category
    "test_predictions": DataFrame,        # actual, predicted, error, tier, channel
    "feature_importance": DataFrame,      # permutation + gini
    "category_counts": DataFrame,
    "training_summary": dict,             # rows, channels, split sizes, dates
    "library_versions": dict,
}
```

The app loads this bundle once with `@st.cache_resource`.

## 7. Application Design

### 7.1 Structure

```
streamlit_app.py             # entry point
yt_views/
  config.py                  # paths
  schema.py                  # constants, categories, data dictionary
  features.py                # shared feature engineering + inference frame
  modeling.py                # LogTargetRegressor, metrics helpers, tiers
  pipeline.py                # artifact load, predict, explain
  analytics.py               # insight tables and summaries
  ui.py                      # Altair charts, formatters
  views/
    predict.py               # single-video form + result
    batch.py                 # CSV scoring
    insights.py              # metrics, errors, importance, dataset
    about.py                 # model card, data dictionary, limitations
tests/
  test_features.py
  test_pipeline.py
  test_app.py
.streamlit/config.toml       # light/dark theme
```

### 7.2 Tabs

- **Predict**: channel preset or custom stats, video metadata, category, publish
  datetime. Result shows predicted views, 80% range, tier badge, gauge on a log scale,
  counterfactual sensitivity chart, and input summary. High-value and low-value example
  buttons fill the form. New-channel warning when history count is 0.
- **Batch**: upload CSV or use `data/batch_example.csv`; validate required columns;
  show predictions, ranges, tiers; download results.
- **Insights**: headline test metrics, predicted-vs-actual scatter, error by tier,
  permutation importance, view distribution, category counts, channel history
  distribution, model card summary.
- **About**: problem statement, method, data dictionary, limitations, author links.

### 7.3 UI direction

Distinct from the reference but built on the same principles: native theme via
`.streamlit/config.toml`, Material icons, sentence casing, bordered cards, horizontal
metric rows, no decorative dividers, no custom CSS. Palette: creator-studio warm paper
with a deep red accent; `Space Grotesk` headings and `DM Sans` body; light and dark
modes. Altair for all charts, consistent categorical colors. Forms batch reruns; heavy
result objects live in `st.session_state`; no widget-driven recomputation.

## 8. Testing

- `test_features.py`: category mapping/rare grouping; raw lengths and tag counts;
  sentiment range; causal channel history (first row count 0, second uses first view,
  third uses mean of first two); inference frame has exactly the model columns and no
  NaN.
- `test_pipeline.py`: artifact loads; `predict` returns ordered lower ≤ predicted ≤
  upper; tiers valid; batch scoring works; explanation returns finite top-N deltas.
- `test_app.py`: `AppTest` renders the entry point with no exception; submit the predict
  form and assert a result appears; load the batch example and assert a table/download.
- Notebook verification: clean-kernel `nbconvert --execute` succeeds; bundle reloads;
  a raw sample row scores through `yt_views.features` + `ViewsModel`; README metrics
  match the executed outputs.

## 9. Deliverables

- `notebook.ipynb` — revamped, executed, with real outputs and findings.
- `models/youtube_views_model.joblib` — new bundle.
- `models/channel_profiles.csv`? No: profiles live inside the bundle; the batch example
  lives at `data/batch_example.csv`.
- `streamlit_app.py`, `yt_views/`, `.streamlit/config.toml`, `tests/`.
- Updated `README.md`, `pyproject.toml`, `requirements.txt`, `.gitignore`.
- Removed: `app.py` (Gradio), old model artifacts, old Hugging Face workflow.

## 10. Acceptance Criteria

1. Notebook executes top-to-bottom from a clean kernel with no errors and no placeholder
   findings.
2. `models/youtube_views_model.joblib` reloads and scores raw rows; validation/test
   metrics in the bundle match the notebook's final markdown.
3. `pytest` passes, including the submitted predict form through `AppTest`.
4. `streamlit run streamlit_app.py` starts; Predict, Batch, Insights, and About render;
   a batch example produces a downloadable result.
5. No Gradio/Hugging Face imports or references remain in the active app; no unused
   imports in the new code.
6. The README quotes the actual model metrics and the honest group-split evaluation.
