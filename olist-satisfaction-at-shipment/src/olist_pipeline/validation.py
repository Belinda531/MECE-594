"""Automated integrity and leakage checks, run at the end of every pipeline run.

Each check raises ``AssertionError`` (so the run fails loudly) and returns a
small dict that is written to the data-quality report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .history import add_history_features
from .privacy import assert_no_pii
from .registry import (
    FEATURE_NAMES,
    HISTORY_COLUMNS,
    LEAKY_SOURCE_COLUMNS,
    META_COLUMNS,
    TARGET_COLUMNS,
)


def check_history_causality(
    base: pd.DataFrame, labels: pd.DataFrame, cfg: Config, cutoff: pd.Timestamp
) -> dict:
    """Prove that historical features never use information from the future.

    Recomputes the history features with every event at or after ``cutoff``
    removed, then compares them with the normal computation for all orders
    handed off before ``cutoff``. If any feature changes, a future event leaked.

    Args:
        base: Order-level base frame.
        labels: One review per order.
        cfg: Pipeline configuration.
        cutoff: Time at which the "future" starts (the test-period start).

    Returns:
        Dict with the number of rows and features compared.
    """
    full = add_history_features(base, labels, cfg)
    truncated = add_history_features(base, labels, cfg, events_cutoff=cutoff)
    carrier = base.set_index("order_id")["carrier_ts"]
    before = carrier.reindex(full["order_id"]).to_numpy() < np.datetime64(cutoff)
    a = full.loc[before, HISTORY_COLUMNS].to_numpy(dtype=float)
    b = truncated.loc[before, HISTORY_COLUMNS].to_numpy(dtype=float)
    same = np.isclose(a, b, equal_nan=True)
    assert same.all(), (
        "Future leakage in history features: "
        f"{(~same).any(axis=0).sum()} feature(s) changed when future events were removed."
    )
    return {"rows_compared": int(before.sum()), "features_compared": len(HISTORY_COLUMNS), "passed": True}


def check_split_integrity(frames: dict[str, pd.DataFrame], cfg: Config) -> dict:
    """Verify the chronological split: disjoint, ordered and inside the config windows."""
    keys = {n: set(df["meta_order_key"]) for n, df in frames.items()}
    names = list(frames)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert keys[a].isdisjoint(keys[b]), f"Orders appear in both {a} and {b}"
    dates = {n: pd.to_datetime(df["meta_purchase_date"]) for n, df in frames.items()}
    assert dates["train"].max() < dates["val"].min(), "Train overlaps validation in time"
    assert dates["val"].max() < dates["test"].min(), "Validation overlaps test in time"
    assert dates["train"].min() >= pd.Timestamp(cfg.split.train_start)
    assert dates["test"].max() <= pd.Timestamp(cfg.split.test_end)
    return {
        "train_range": [str(dates["train"].min().date()), str(dates["train"].max().date())],
        "val_range": [str(dates["val"].min().date()), str(dates["val"].max().date())],
        "test_range": [str(dates["test"].min().date()), str(dates["test"].max().date())],
        "passed": True,
    }


def check_output_schema(frames: dict[str, pd.DataFrame]) -> dict:
    """Check columns, banned leakage sources, PII and class validity of every split."""
    expected = FEATURE_NAMES + META_COLUMNS + TARGET_COLUMNS
    for name, df in frames.items():
        assert list(df.columns) == expected, f"{name}: unexpected column set/order"
        leaky = set(FEATURE_NAMES) & set(LEAKY_SOURCE_COLUMNS)
        assert not leaky, f"Leaky source columns used as features: {leaky}"
        assert_no_pii(df)
        assert set(df["y_class"].unique()) <= {0, 1, 2}, f"{name}: invalid class labels"
        assert df["meta_order_key"].is_unique, f"{name}: duplicate orders"
        assert df["y_class"].notna().all()
    return {"columns": len(expected), "passed": True}


def check_preprocessor_train_only(model_ready: dict[str, pd.DataFrame], scaled_columns: list[str]) -> dict:
    """Check the scaler used train statistics and that no NaN survives.

    On the training split every scaled, non-constant column must have mean 0 and
    standard deviation 1 (it was fitted there). Validation and test are *not*
    re-centred, which is what correct train-only fitting looks like.

    Args:
        model_ready: Model-ready frames keyed by split.
        scaled_columns: Names of the columns that went through StandardScaler.
    """
    train = model_ready["train"][scaled_columns].astype("float64")
    varying = train.columns[train.std(ddof=0) > 1e-6]
    assert np.allclose(train[varying].mean(), 0, atol=1e-3), "Train means not ~0: scaler not fitted on train"
    assert np.allclose(train[varying].std(ddof=0), 1, atol=1e-2), (
        "Train std not ~1: scaler not fitted on train"
    )
    for name, frame in model_ready.items():
        assert not frame.isna().any().any(), f"NaN left in model-ready {name}"
    return {"scaled_columns_checked": int(len(varying)), "passed": True}
