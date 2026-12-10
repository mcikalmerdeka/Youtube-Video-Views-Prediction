# YouTube Video Views Prediction

![Project Header](./assets/Project%20Header.jpg)

A machine learning system that forecasts a YouTube video's view count **before it is
uploaded**, using only information a creator controls: channel history, video metadata,
and publish timing.

The project has two halves that share one feature contract:

- `notebook.ipynb` — reproducible EDA, leakage-safe preprocessing, model comparison and
  tuning, test evaluation, and artifact creation.
- `streamlit_app.py` — an interactive Streamlit studio for single-video scoring, batch
  scoring, model insights, and a model card.

## Key Results

The numbers below come from the revamped notebook and the artifact it writes. They are
**honest channel-group metrics**, not the inflated row-split numbers from the original
version of this project.

| Metric | Validation | Held-out test |
|---|---|---|
| MAE | 398,012 views | 531,950 views |
| MAPE | 0.951 | 1.104 |
| Median absolute error | 100,772 views | 116,194 views |
| R² (raw views) | 0.055 | 0.197 |
| R² (log views) | 0.542 | 0.477 |
| Within ±50% of actual | 51.1% | 48.4% |

- **Ranking lift:** the top 20% of predicted videos captured **62.0%** of total actual
  views on the test set, a **3.10×** lift over random selection.
- **Dataset:** 36,791 trending snapshots → 32,562 after exact dedupe → **16,490 unique
  videos** from **1,390 channels**.
- **Model:** tuned Random Forest (200 trees, max depth 16, `min_samples_leaf=4`) on
  `log1p(views)` with 20 features.
- **Artifact:** `models/youtube_views_model.joblib`, 18.7 MB compressed.

## Project Structure

```
├── notebook.ipynb              # EDA, preprocessing, modelling, evaluation, artifact
├── streamlit_app.py            # Streamlit entry point
├── yt_views/                   # Shared application package
│   ├── config.py               # Filesystem paths
│   ├── schema.py               # Feature contract, categories, data dictionary
│   ├── features.py             # Cleaning, causal channel history, encoding/scaling
│   ├── modeling.py             # LogTargetRegressor and metric helpers
│   ├── pipeline.py             # Artifact contract, scoring, local sensitivity
│   ├── analytics.py            # Insight tables
│   ├── ui.py                   # Altair charts and formatters
│   └── views/                  # Predict, batch, insights, about tabs
├── tests/                      # Feature, pipeline, and AppTest smoke tests
├── data/                       # Raw, translated, and cleaned datasets
├── models/                     # Persisted model bundle
├── utils/                      # Vendored data-science-utils package (do not edit)
├── output/                     # Word clouds and notebook figures
├── .streamlit/config.toml      # Light/dark theme
├── pyproject.toml              # Dependencies and pytest config
└── requirements.txt            # Pip-compatible runtime dependencies
```

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/mcikalmerdeka/Youtube-Video-Views-Prediction.git
cd Youtube-Video-Views-Prediction

# Install dependencies (uv is recommended)
uv sync

# Or with pip
pip install -r requirements.txt
```

### One-Time Text Corpora

The text cleaning and lemmatization steps use NLTK corpora. Download them once after
installing dependencies:

```bash
uv run python -c "import nltk; [nltk.download(p) for p in ('stopwords', 'punkt', 'wordnet', 'omw-1.4')]"
```

### Rebuild the Notebook and Artifact

```bash
uv run jupyter nbconvert --to notebook --execute --inplace notebook.ipynb --ExecutePreprocessor.timeout=3600
```

The notebook writes `models/youtube_views_model.joblib` and
`data/batch_example.csv`. It takes roughly 5–10 minutes on a modern laptop; most of that
is text cleaning and model tuning.

### Run the App

```bash
uv run streamlit run streamlit_app.py
```

Open `http://localhost:8501`.

### Run the Tests

```bash
uv run pytest
```

The suite covers the feature contract, causal channel history, encoding/scaling,
artifact loading, single and batch scoring, and the Streamlit predict/batch flows
through `AppTest`.

## Features

- **Single-video forecast** — channel history, title, description, tags, category, and
  publish datetime. Returns a predicted view count, an 80% empirical range, a view
  tier, and a counterfactual sensitivity chart.
- **Batch scoring** — upload a CSV or use the checked-in 12-row example; download the
  scored results.
- **Model insights** — held-out metrics, predicted-vs-actual scatter, error by tier,
  established-vs-first-video comparison, Gini and permutation importance, and dataset
  overview.
- **Model card** — data dictionary, provenance, limitations, and author links.
- **One feature contract** — the notebook and app call the same `yt_views.features`
  code, so training and serving cannot drift.

## Methodology

### 1. Data cleaning

1. Start from 36,791 trending snapshots.
2. Remove 4,229 exact duplicates → 32,562 rows.
3. Translate mixed Indian-language text to English once with
   `utils.run_translation_pipeline` (saved as `data/youtube_data_translated.csv`).
4. Clean the text with NLTK and TextBlob. The persisted text file has 32,562 rows;
   cleaning does not create new full-row duplicates.
5. Collapse repeated trending snapshots to **one row per video**, keeping the latest
   (highest-view) snapshot → 16,490 videos.
6. Group low-volume categories (`Autos & Vehicles`, `Gaming`, `Nonprofits & Activism`,
   and raw unknown ids) into `Other`.

### 2. Causal channel history

For each video, channel features use **only earlier videos from the same channel**:

- `channel_video_count` — number of earlier videos.
- `channel_avg_views` — expanding mean of earlier views.
- `channel_median_views` — expanding median of earlier views.

First videos have no history; they keep a count of 0 and fall back to the training
median. The app applies the same fallback when a batch row has blank or zero channel
stats, so a new channel is not silently scored as having zero audience. The old
project's `channel_avg_views`, `channel_median_views`, and `channel_video_count` were
full-dataset group aggregates that included the target row and future videos. That
leakage is removed.

### 3. Channel-group split

Whole channels are assigned to **75% train / 15% validation / 10% test** with
`random_state=42`. No channel appears in more than one split. The test set is scored
once, after model selection and tuning.

### 4. Target and features

The target is `log1p(views)`. The model is wrapped in `LogTargetRegressor`, so every
caller sees raw view counts. The final 20 features are:

- 10 numeric: channel average/median/count, title length, description length, tag
  count, three TextBlob sentiment scores, and publish hour.
- 10 one-hot category dummies (11 categories, first dropped).

`channel_historical_avg` from the old project is intentionally absent: it was the same
expanding mean as `channel_avg_views`.

### 5. Model selection

Baselines: Linear Regression, Ridge, KNN, Decision Tree, Random Forest, Gradient
Boosting, and XGBoost. Random Forest and XGBoost are tuned with random search on
log-scale MAE. The tuned Random Forest wins on validation MAPE (0.951) and is packaged.

## Why the Metrics Are Lower Than the Original Project

The original notebook used `likes`, `dislikes`, and `comment_count` to predict views.
Those values only exist after upload. It also split rows randomly, so the same video or
channel could appear in both train and test, and its channel aggregates included the
target row. Those choices produced an impressive but unusable score.

This revamp removes all three leaks. The resulting MAPE above 1.0 is the honest cost of
predicting a heavy-tailed target from pre-upload signals. The model is still useful for
ranking ideas: the top-20% lift of 3.10× shows that it concentrates real views better
than random selection.

## Data Dictionary

| Feature | Description | Type | Used by model |
|---|---|---|---|
| `channel_avg_views` | Average views of the channel's earlier videos | Numerical | Yes |
| `channel_median_views` | Median views of the channel's earlier videos | Numerical | Yes |
| `channel_video_count` | Number of earlier videos observed | Numerical | Yes |
| `title` | Video title; cleaned text feeds sentiment | Text | Indirect |
| `description` | Video description; cleaned text feeds sentiment | Text | Indirect |
| `tags` | Pipe-separated tags; count and sentiment | Text | Indirect |
| `len_title` | Character length of the raw title | Numerical | Yes |
| `desc_len` | Character length of the raw description | Numerical | Yes |
| `No_tags` | Number of tags | Numerical | Yes |
| `title_sentiment` | TextBlob polarity of the cleaned title | Numerical | Yes |
| `description_sentiment` | TextBlob polarity of the cleaned description | Numerical | Yes |
| `tags_sentiment` | TextBlob polarity of the cleaned tags | Numerical | Yes |
| `publish_hour` | Hour of day the video was published | Numerical | Yes |
| `category_name` | Video category, with low-volume categories grouped | Categorical | Yes (one-hot) |
| `views` | View count at the latest trending snapshot | Numerical | Target |

## Key Insights

1. **Channel history is the strongest pre-upload signal.** Channel average and median
   views dominate Gini importance.
2. **Category matters, but mostly as a proxy for channel type.** Entertainment and
   Music have the highest median views; Education and Howto & Style are lower.
3. **Text features are weak but non-zero.** Sentiment and length add a little signal;
   they are not a substitute for audience history.
4. **New channels are much harder to predict.** Test MAPE is 1.049 for videos with
   prior channel history and 1.674 for first videos. The app flags new channels.
5. **Ranking is more useful than exact point estimates.** The top-20% shortlist
   captures 62% of actual views, a 3.10× lift over random.

## Limitations

- The data covers Indian YouTube trending videos from 2017–2018. Audience behavior and
  recommendation systems have changed; retrain on recent data before operational use.
- The target is views at the latest trending snapshot, not lifetime views. Videos that
  never trend are outside the training distribution.
- Channel history uses each earlier video's final (highest) snapshot. For a historical
  target, that snapshot can postdate the target's trending date. For genuinely new
  uploads — the tool's use case — it is information the creator already has. A stricter
  backtest would recompute history as of each target's trending date.
- MAPE is above 1.0; the median error (116K views) and top-20% ranking lift are more
  useful than a single average-error headline.
- Correlation is not causation. Feature importance describes what the model uses, not
  what a creator should change to guarantee views.
- Probabilities and ranges are estimates. Revisit calibration as new data arrives.

## Technical Stack

- Python 3.14+
- pandas 3, NumPy 2
- scikit-learn 1.10, XGBoost 3.4, statsmodels 0.14+ (VIF diagnostics)
- TextBlob, NLTK, deep-translator, langid
- Streamlit 1.68, Altair 6
- uv for dependency management
- pytest and Streamlit `AppTest` for verification

## Files Managed by Git LFS

- `data/*.csv` — datasets and examples
- `models/*.joblib` — model artifacts
- `assets/*` and `output/*.png` — images

## Author

**Muhammad Cikal Merdeka** — Data Analyst / Data Scientist

- [GitHub](https://github.com/mcikalmerdeka)
- [LinkedIn](https://www.linkedin.com/in/mcikalmerdeka)
- [Email](mailto:mcikalmerdeka@gmail.com)
