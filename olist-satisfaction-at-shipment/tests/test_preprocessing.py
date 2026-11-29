"""Preprocessing statistics must come from the training split only."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from olist_pipeline.config import Config
from olist_pipeline.preprocessing import Winsorizer, build_preprocessor, fit_transform_splits
from olist_pipeline.registry import (
    BINARY_COLUMNS,
    CATEGORICAL_COLUMNS,
    FEATURE_NAMES,
    NUMERIC_COLUMNS,
)


def _frame(n: int, seed: int, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(index=range(n))
    for c in NUMERIC_COLUMNS:
        df[c] = rng.gamma(2.0, 3.0, n) + shift
    for c in BINARY_COLUMNS:
        df[c] = rng.integers(0, 2, n)
    for c in CATEGORICAL_COLUMNS:
        df[c] = rng.choice(["a", "b", "c"], n)
    df.loc[::17, "distance_km"] = np.nan
    return df[FEATURE_NAMES]


def test_winsorizer_uses_training_quantiles_only():
    train = pd.DataFrame({"x": np.arange(1000, dtype=float)})
    test = pd.DataFrame({"x": [-500.0, 5000.0]})
    w = Winsorizer(0.01, 0.99).fit(train)
    out = w.transform(test)
    assert out[0, 0] == np.quantile(train["x"], 0.01)
    assert out[1, 0] == np.quantile(train["x"], 0.99)


def test_scaler_is_fitted_on_train_not_on_test():
    cfg = Config()
    train, val, test = _frame(600, 0), _frame(200, 1), _frame(200, 2, shift=50.0)  # test drifts
    ready, _ = fit_transform_splits({"train": train, "val": val, "test": test}, cfg)
    assert abs(ready["train"]["total_price"].mean()) < 1e-3  # train is centred
    # The drifted test column is NOT re-centred, and is clipped at the *training*
    # upper bound: every value equals the largest scaled training value.
    assert ready["test"]["total_price"].mean() > 1
    assert ready["test"]["total_price"].max() == pytest.approx(ready["train"]["total_price"].max(), rel=1e-5)


def test_changing_test_data_does_not_change_fitted_parameters():
    cfg = Config()
    train = _frame(600, 0)
    _, p1 = fit_transform_splits({"train": train, "test": _frame(100, 5)}, cfg)
    _, p2 = fit_transform_splits({"train": train, "test": _frame(100, 6, shift=999.0)}, cfg)
    s1 = p1.named_transformers_["num"].named_steps["scale"]
    s2 = p2.named_transformers_["num"].named_steps["scale"]
    assert np.allclose(s1.mean_, s2.mean_) and np.allclose(s1.scale_, s2.scale_)


def test_output_has_no_nan_and_handles_unseen_categories():
    cfg = Config()
    train = _frame(600, 0)
    test = _frame(100, 3)
    test["customer_state"] = "never_seen_in_train"
    test.loc[0, "product_category"] = np.nan
    ready, _ = fit_transform_splits({"train": train, "test": test}, cfg)
    assert not ready["test"].isna().any().any()
    assert ready["test"].dtypes.eq(np.float32).all()


def test_drop_sensitive_proxies_removes_location_columns():
    cfg = Config()
    train = _frame(300, 0)
    full = build_preprocessor(cfg).fit(train).get_feature_names_out()
    reduced = build_preprocessor(cfg, drop_sensitive_proxies=True).fit(train).get_feature_names_out()
    assert any(c.startswith("customer_state") for c in full)
    assert not any(
        c.startswith(("customer_state", "seller_state", "customer_region", "seller_region")) for c in reduced
    )
    assert "distance_km" not in reduced
