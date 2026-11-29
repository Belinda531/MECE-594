"""Helpers for teammates: load the processed data in one line.

Example::

    from olist_pipeline.loader import load_split

    X_train, y_train, meta_train = load_split("train", view="model_ready")
    X_val, y_val, _ = load_split("val", view="model_ready")

Two views exist:

* ``"features"``: unscaled, readable, categoricals as strings (trees, CatBoost).
* ``"model_ready"``: imputed, scaled, one-hot (linear models, MLP, kNN).

``y`` is the 3-class target (0 Dissatisfied, 1 Neutral, 2 Satisfied).
``meta`` holds hashed keys and the purchase date; it is **not** for model input.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import REPO_ROOT, resolve
from .registry import META_COLUMNS, TARGET_COLUMNS

VALID_SPLITS = ("train", "val", "test")
VALID_VIEWS = ("features", "model_ready")


def _processed_dir(processed_dir: str | Path | None) -> Path:
    return resolve(str(processed_dir), REPO_ROOT) if processed_dir else REPO_ROOT / "data" / "processed"


def load_split(
    split: str,
    view: str = "model_ready",
    processed_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load one split as ``(X, y, meta)``.

    Args:
        split: ``"train"``, ``"val"`` or ``"test"``. Use ``"test"`` only for the
            final evaluation, never for tuning.
        view: ``"features"`` or ``"model_ready"``.
        processed_dir: Folder with the parquet files (default ``data/processed``).

    Returns:
        ``X`` (inputs), ``y`` (class 0/1/2) and ``meta`` (keys, date, split,
        label text, raw 1-5 score).

    Raises:
        ValueError: for an unknown split or view.
        FileNotFoundError: if the pipeline has not been run yet.
    """
    if split not in VALID_SPLITS:
        raise ValueError(f"split must be one of {VALID_SPLITS}, got {split!r}")
    if view not in VALID_VIEWS:
        raise ValueError(f"view must be one of {VALID_VIEWS}, got {view!r}")
    path = _processed_dir(processed_dir) / f"{view}_{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m olist_pipeline` first.")
    df = pd.read_parquet(path)
    non_features = [c for c in META_COLUMNS + TARGET_COLUMNS if c in df.columns]
    X = df.drop(columns=non_features)  # noqa: N806
    y = df["y_class"].astype("int64")
    meta = df[[c for c in non_features if c != "y_class"]]
    return X, y, meta


def load_feature_info(artifacts_dir: str | Path | None = None) -> dict:
    """Return ``artifacts/feature_columns.json`` (groups, types, class names)."""
    base = resolve(str(artifacts_dir), REPO_ROOT) if artifacts_dir else REPO_ROOT / "artifacts"
    return json.loads((base / "feature_columns.json").read_text(encoding="utf-8"))


def load_preprocessor(artifacts_dir: str | Path | None = None):
    """Load the fitted (train-only) preprocessor for scoring new orders."""
    import joblib

    base = resolve(str(artifacts_dir), REPO_ROOT) if artifacts_dir else REPO_ROOT / "artifacts"
    return joblib.load(base / "preprocessor.joblib")
