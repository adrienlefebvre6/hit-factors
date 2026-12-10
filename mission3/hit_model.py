"""Mission 3 - shared preparation and models for hit prediction.

Missions 4 (model per era) and 5 (regression on hits) import this module so that
everyone uses exactly the same input variables and the same preprocessing.

    from hit_model import load_base, select_features, build_pipeline
    df = load_base("base_clean.csv")
    X, y = select_features(df), df[TARGET]
    pipe = build_pipeline("xgboost", y=y)
    pipe.fit(X, y)

To add variables from missions 6-8 later, append their names to NUMERIC_EXTRA /
CATEGORICAL_EXTRA (or pass `extra_num=` / `extra_cat=`): the pipeline adapts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
TARGET = "is_hit"

# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------
# Continuous audio features (Spotify)
AUDIO_NUMERIC = [
    "danceability", "energy", "loudness", "speechiness", "acousticness",
    "instrumentalness", "liveness", "valence", "tempo", "duration_min",
]
# Binary features (already 0/1)
BINARY = ["mode", "explicit"]
# Categorical features (one-hot encoded)
AUDIO_CATEGORICAL = ["key", "time_signature"]
GENRE = ["genre"]  # genre family (base_clean.csv column `genre`)

# Slots for missions 6-8 (lyrics sentiment, themes, featured artists, artist history...)
NUMERIC_EXTRA: list[str] = []
CATEGORICAL_EXTRA: list[str] = []

# NEVER use as inputs: they are consequences of success (or identifiers / text)
LEAKAGE = [
    "peak_position", "peak_rank", "wks_on_chart", "weeks_on_chart", "first_chart_week",
    "last_chart_week", "days_to_chart", "still_charting", "charted_before_2000",
    "popularity", "views", "relabeled_hit",
]
# Not reliable yet (release dates missing for many hits) or not features
# Lyrics / release-date columns are missing far more often for non-hits (or hits): their
# *missingness* alone would reveal the class, so they stay out until missions 6-8 build
# proper features on the subset that has them.
EXCLUDED = ["release_date", "release_precision", "release_month", "release_weekday", "id", "song",
            "artist", "genres", "spotify_genres", "lyrics", "lyr_id", "lyr_n_matches", "language_ft",
            "year"]

FEATURE_SETS = {
    "audio": dict(num=AUDIO_NUMERIC, cat=AUDIO_CATEGORICAL, binary=BINARY),
    "audio+genre": dict(num=AUDIO_NUMERIC, cat=AUDIO_CATEGORICAL + GENRE, binary=BINARY),
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_base(path: str = "base_clean.csv") -> pd.DataFrame:
    """Read base_clean.csv and add derived columns (read-only: the file is never modified)."""
    df = pd.read_csv(path, low_memory=False)
    if TARGET not in df.columns and "hit" in df.columns:
        df = df.rename(columns={"hit": TARGET})
    if "genre" not in df.columns and "genre_family" in df.columns:
        df = df.rename(columns={"genre_family": "genre"})
    if "duration_min" not in df.columns and "duration_ms" in df.columns:
        df["duration_min"] = df["duration_ms"] / 60_000
    if "explicit" in df.columns:
        df["explicit"] = df["explicit"].astype(str).str.lower().isin(["true", "1", "1.0"]).astype(int)
    for c in ["key", "time_signature"]:
        if c in df.columns:
            df[c] = df[c].astype("Int64").astype(str)  # categories, not numbers
    if "year" in df.columns:
        df["era"] = np.where(df["year"] <= 2011, "2000-2011", "2012-2020")
    return df


def feature_lists(feature_set: str = "audio", df: pd.DataFrame | None = None,
                  extra_num=(), extra_cat=()) -> tuple[list[str], list[str], list[str]]:
    """Return (numeric, categorical, binary) columns. Missing columns are dropped with a warning."""
    fs = FEATURE_SETS[feature_set]
    num = list(fs["num"]) + NUMERIC_EXTRA + list(extra_num)
    cat = list(fs["cat"]) + CATEGORICAL_EXTRA + list(extra_cat)
    binary = list(fs["binary"])
    bad = set(num + cat + binary) & set(LEAKAGE + EXCLUDED)
    if bad:
        raise ValueError(f"Leakage / excluded variables requested as inputs: {sorted(bad)}")
    if df is not None:
        missing = [c for c in num + cat + binary if c not in df.columns]
        if missing:
            print(f"[hit_model] columns not found, ignored: {missing}")
        num, cat, binary = ([c for c in l if c in df.columns] for l in (num, cat, binary))
    return num, cat, binary


def select_features(df: pd.DataFrame, feature_set: str = "audio", **kw) -> pd.DataFrame:
    num, cat, binary = feature_lists(feature_set, df, **kw)
    return df[num + cat + binary].copy()


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def _to_str(X):
    return X.astype(str)


def build_preprocessor(num, cat, binary, scale: bool = True) -> ColumnTransformer:
    """Imputation + scaling for numeric, one-hot for categorical, passthrough for binaries."""
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_pipe = Pipeline([
        ("to_str", FunctionTransformer(_to_str, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", cat_pipe, cat),
        ("bin", SimpleImputer(strategy="most_frequent"), binary),
    ], verbose_feature_names_out=False)


def make_model(name: str, pos_weight: float = 1.0, **params):
    """Classifiers with class-imbalance handling (class weights / scale_pos_weight)."""
    if name == "baseline_prior":
        return DummyClassifier(strategy="prior")
    if name == "baseline_stratified":
        return DummyClassifier(strategy="stratified", random_state=RANDOM_STATE)
    if name == "logreg":
        p = dict(class_weight="balanced", max_iter=2000, C=1.0)
        return LogisticRegression(**{**p, **params})
    if name == "random_forest":
        p = dict(n_estimators=300, min_samples_leaf=20, max_features="sqrt",
                 class_weight="balanced_subsample", n_jobs=-1, random_state=RANDOM_STATE)
        return RandomForestClassifier(**{**p, **params})
    if name == "xgboost":
        from xgboost import XGBClassifier
        p = dict(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                 colsample_bytree=0.8, min_child_weight=5, scale_pos_weight=pos_weight,
                 eval_metric="auc", tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE)
        return XGBClassifier(**{**p, **params})
    raise ValueError(name)


def build_pipeline(model: str = "xgboost", feature_set: str = "audio", y=None,
                   df: pd.DataFrame | None = None, extra_num=(), extra_cat=(), **params) -> Pipeline:
    """Full pipeline: column selection -> preprocessing -> classifier.

    `y` is only used to compute scale_pos_weight (n_neg / n_pos) for XGBoost.
    """
    num, cat, binary = feature_lists(feature_set, df, extra_num, extra_cat)
    pos_weight = 1.0
    if y is not None:
        y = np.asarray(y)
        pos_weight = float((y == 0).sum() / max((y == 1).sum(), 1))
    scale = model == "logreg"  # trees do not need scaling
    return Pipeline([
        ("prep", build_preprocessor(num, cat, binary, scale=scale)),
        ("model", make_model(model, pos_weight=pos_weight, **params)),
    ])


def feature_names(pipe: Pipeline) -> list[str]:
    return list(pipe.named_steps["prep"].get_feature_names_out())
