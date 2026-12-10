"""Shared schema for the YouTube video views project.

This module is the single source of truth for column names, category mapping,
feature order, and the data dictionary. It has no modelling or Streamlit
dependencies so the notebook, the pipeline, and the app can import it freely.
"""

from __future__ import annotations

from typing import Dict, List

TARGET_COLUMN = "views"
PUBLISH_DATETIME_COLUMN = "publish_time_fixed"
CHANNEL_COLUMN = "channel_title"

# Raw category ids -> display names. Low-volume categories are folded into
# "Other" so one-hot columns always have enough rows to learn from.
CATEGORY_ID_TO_NAME: Dict[int, str] = {
    1: "Film & Animation",
    2: "Other",
    10: "Music",
    15: "Other",
    17: "Sports",
    19: "Other",
    20: "Other",
    22: "People & Blogs",
    23: "Comedy",
    24: "Entertainment",
    25: "News & Politics",
    26: "Howto & Style",
    27: "Education",
    28: "Science & Technology",
    29: "Other",
    30: "Other",
    43: "Other",
}

CATEGORY_NAMES: List[str] = [
    "Comedy",
    "Education",
    "Entertainment",
    "Film & Animation",
    "Howto & Style",
    "Music",
    "News & Politics",
    "Other",
    "People & Blogs",
    "Science & Technology",
    "Sports",
]

TEXT_COLUMNS = ["title", "description", "tags"]

NUMERIC_FEATURES = [
    "channel_avg_views",
    "channel_median_views",
    "channel_video_count",
    "len_title",
    "desc_len",
    "No_tags",
    "title_sentiment",
    "description_sentiment",
    "tags_sentiment",
    "publish_hour",
]

CATEGORICAL_FEATURES = ["category_name"]

TEXT_CLEAN_OPTIONS = {
    "replace_newlines": True,
    "remove_html": True,
    "remove_urls": True,
    "remove_emails": True,
    "remove_social": True,
    "expand_contractions": True,
    "remove_accents": True,
    "lowercase": True,
    "remove_special_chars": True,
    "keep_punctuation": False,
    "spell_correction": False,
    "remove_stopwords": True,
    "lemmatize": True,
    "stem": False,
    "min_token_length": 2,
}

SCALING_CONFIG = {
    "robust": {
        "columns": [
            "channel_median_views",
            "channel_avg_views",
            "channel_video_count",
            "desc_len",
            "No_tags",
        ]
    },
    "minmax": {
        "columns": [
            "title_sentiment",
            "description_sentiment",
            "tags_sentiment",
            "len_title",
            "publish_hour",
        ]
    },
}

VIEW_TIER_LABELS = ("Low", "Medium", "High")

FEATURE_DISPLAY_NAMES = {
    "channel_avg_views": "Channel average views",
    "channel_median_views": "Channel median views",
    "channel_video_count": "Prior channel videos",
    "len_title": "Title length",
    "desc_len": "Description length",
    "No_tags": "Number of tags",
    "title_sentiment": "Title sentiment",
    "description_sentiment": "Description sentiment",
    "tags_sentiment": "Tags sentiment",
    "publish_hour": "Publish hour",
}

DATA_DICTIONARY = [
    {
        "feature": "channel_avg_views",
        "description": "Average views of the channel's earlier videos",
        "type": "Numerical",
        "used": "Yes",
    },
    {
        "feature": "channel_median_views",
        "description": "Median views of the channel's earlier videos",
        "type": "Numerical",
        "used": "Yes",
    },
    {
        "feature": "channel_video_count",
        "description": "Number of earlier videos observed for the channel",
        "type": "Numerical",
        "used": "Yes",
    },
    {
        "feature": "title",
        "description": "Video title; cleaned text feeds sentiment",
        "type": "Text",
        "used": "Indirect",
    },
    {
        "feature": "description",
        "description": "Video description; cleaned text feeds sentiment",
        "type": "Text",
        "used": "Indirect",
    },
    {
        "feature": "tags",
        "description": "Pipe-separated tags; count and sentiment",
        "type": "Text",
        "used": "Indirect",
    },
    {
        "feature": "len_title",
        "description": "Character length of the raw title",
        "type": "Numerical",
        "used": "Yes",
    },
    {
        "feature": "desc_len",
        "description": "Character length of the raw description",
        "type": "Numerical",
        "used": "Yes",
    },
    {
        "feature": "No_tags",
        "description": "Number of pipe-separated tags",
        "type": "Numerical",
        "used": "Yes",
    },
    {
        "feature": "title_sentiment",
        "description": "TextBlob polarity of the cleaned title (-1 to 1)",
        "type": "Numerical",
        "used": "Yes",
    },
    {
        "feature": "description_sentiment",
        "description": "TextBlob polarity of the cleaned description",
        "type": "Numerical",
        "used": "Yes",
    },
    {
        "feature": "tags_sentiment",
        "description": "TextBlob polarity of the cleaned tags",
        "type": "Numerical",
        "used": "Yes",
    },
    {
        "feature": "publish_hour",
        "description": "Hour of day the video was published (0-23)",
        "type": "Numerical",
        "used": "Yes",
    },
    {
        "feature": "category_name",
        "description": "Video category with low-volume categories grouped as Other",
        "type": "Categorical",
        "used": "Yes (one-hot)",
    },
    {
        "feature": "views",
        "description": "Video view count at its latest trending snapshot (target)",
        "type": "Numerical",
        "used": "Target",
    },
]
