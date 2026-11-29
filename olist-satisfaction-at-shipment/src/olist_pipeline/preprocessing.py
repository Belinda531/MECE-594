"""Model-ready preprocessing: impute, transform, clip, scale and encode.

Everything in this module *learns from data* (medians, quantiles, means,
category lists), so it is fitted on the **training split only** and then
applied unchanged to validation and test. :func:`fit_transform_splits` is the
only entry point the pipeline uses, which keeps that rule in one place.

Two feature views are written for teammates:

* ``features_*``: human-readable, unscaled, categoricals as strings. Use with
  tree models that handle NaN and categoricals natively (LightGBM, CatBoost).
* ``model_ready_*``: imputed, log-transformed, winsorised, standardised and
  one-hot encoded float32 matrix. Use with linear models, SVMs, MLPs, kNN.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted, validate_data

from .config import Config
from .registry import BINARY_COLUMNS, CATEGORICAL_COLUMNS, LOG_COLUMNS, NUMERIC_COLUMNS


class Winsorizer(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Clip each column to quantiles learned on the training data.

    Limits outliers (very expensive or heavy orders) without deleting rows.

    Args:
        lower: Lower quantile (e.g. 0.005).
        upper: Upper quantile (e.g. 0.995).
    """

    def __init__(self, lower: float = 0.005, upper: float = 0.995) -> None:
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):  # noqa: N803 (sklearn convention)
        """Learn per-column clipping bounds from ``X`` (training data only)."""
        X = validate_data(self, X, reset=True, ensure_all_finite="allow-nan")  # noqa: N806
        self.lower_ = np.nanquantile(X, self.lower, axis=0)
        self.upper_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):  # noqa: N803
        """Clip ``X`` to the bounds learned in :meth:`fit`."""
        check_is_fitted(self, ["lower_", "upper_"])
        X = validate_data(self, X, reset=False, ensure_all_finite="allow-nan")  # noqa: N806
        return np.clip(X, self.lower_, self.upper_)


def _safe_log1p(X):  # noqa: N803
    """log1p that tolerates tiny negatives from rounding and keeps NaN."""
    return np.log1p(np.clip(X, 0, None))


def build_preprocessor(cfg: Config, drop_sensitive_proxies: bool = False) -> ColumnTransformer:
    """Create the (unfitted) ColumnTransformer.

    Numeric columns: (log1p if skewed) -> median impute (+ missing indicator)
    -> winsorise -> standardise. Categorical columns: fill ``"unknown"`` ->
    one-hot with rare levels grouped. Binary columns pass through.

    Args:
        cfg: Pipeline configuration.
        drop_sensitive_proxies: Exclude location-proxy columns from the matrix.

    Returns:
        An unfitted ``ColumnTransformer`` that outputs a pandas DataFrame.
    """
    sensitive = set(cfg.privacy.sensitive_proxy_columns) if drop_sensitive_proxies else set()

    def keep(cols: list[str]) -> list[str]:
        return [c for c in cols if c not in sensitive]

    log_cols = keep([c for c in NUMERIC_COLUMNS if c in LOG_COLUMNS])
    plain_cols = keep([c for c in NUMERIC_COLUMNS if c not in LOG_COLUMNS])

    def numeric_pipeline(apply_log: bool) -> Pipeline:
        steps: list[tuple] = []
        if apply_log:
            steps.append(("log1p", FunctionTransformer(_safe_log1p, feature_names_out="one-to-one")))
        steps += [
            ("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
            ("winsor", Winsorizer(cfg.preprocessing.winsor_lower, cfg.preprocessing.winsor_upper)),
            ("scale", StandardScaler()),
        ]
        return Pipeline(steps)

    categorical = Pipeline(
        [
            ("fill", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=cfg.preprocessing.rare_category_min_frequency,
                    sparse_output=False,
                    dtype=np.float32,
                ),
            ),
        ]
    )
    transformer = ColumnTransformer(
        [
            ("num_log", numeric_pipeline(True), log_cols),
            ("num", numeric_pipeline(False), plain_cols),
            ("cat", categorical, keep(CATEGORICAL_COLUMNS)),
            ("bin", "passthrough", keep(BINARY_COLUMNS)),
        ],
        verbose_feature_names_out=False,
    )
    transformer.set_output(transform="pandas")
    return transformer


def fit_transform_splits(
    features: dict[str, pd.DataFrame],
    cfg: Config,
    drop_sensitive_proxies: bool = False,
) -> tuple[dict[str, pd.DataFrame], ColumnTransformer]:
    """Fit the preprocessor on TRAIN only and transform every split.

    Args:
        features: Mapping ``{"train": df, "val": df, "test": df}`` of raw
            (unscaled) feature frames.
        cfg: Pipeline configuration.
        drop_sensitive_proxies: See :func:`build_preprocessor`.

    Returns:
        ``(model_ready, fitted_preprocessor)``; ``model_ready`` has the same
        keys as ``features`` and float32 columns.

    Raises:
        KeyError: if there is no ``"train"`` split to fit on.
    """
    if "train" not in features:
        raise KeyError("A 'train' split is required to fit the preprocessor.")
    preprocessor = build_preprocessor(cfg, drop_sensitive_proxies)
    preprocessor.fit(features["train"])  # <- the ONLY fit call; train data only
    model_ready = {name: preprocessor.transform(df).astype(np.float32) for name, df in features.items()}
    return model_ready, preprocessor
