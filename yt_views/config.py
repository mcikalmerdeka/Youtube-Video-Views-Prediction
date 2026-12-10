"""Filesystem paths used by the YouTube views app."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "output"

MODEL_PATH = MODELS_DIR / "youtube_views_model.joblib"
BATCH_EXAMPLE_PATH = DATA_DIR / "batch_example.csv"
TRAINING_DATA_PATH = DATA_DIR / "youtube_statistics.xlsx"
TRANSLATED_DATA_PATH = DATA_DIR / "youtube_data_translated.csv"
