"""Target construction, cohort selection and the chronological split."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CLASS_NAMES, Config


def make_target(review_score: pd.Series, cfg: Config) -> pd.Series:
    """Map a 1-5 review score to the 3-class target.

    0 = Dissatisfied (score <= ``dissatisfied_max``), 1 = Neutral
    (score == ``neutral_score``), 2 = Satisfied (otherwise).
    """
    score = review_score.to_numpy()
    cls = np.where(score <= cfg.labels.dissatisfied_max, 0, np.where(score == cfg.labels.neutral_score, 1, 2))
    return pd.Series(cls, index=review_score.index, dtype="int8")


def select_cohort(base: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Keep orders that can be predicted at shipment *and* have an observed label.

    Eligible = a carrier handoff timestamp exists, the order has a review, and
    the (first) review was answered **no earlier than** the handoff. Reviews
    answered before handoff are excluded because the label would already be
    known at the prediction checkpoint. This reproduces the team EDA cohort.

    Args:
        base: Order-level frame with ``carrier_ts``.
        labels: One review per order with ``review_answer_ts``.

    Returns:
        Merged frame restricted to eligible orders.
    """
    merged = base.merge(labels, on="order_id", how="inner")
    keep = merged["carrier_ts"].notna() & (merged["carrier_ts"] <= merged["review_answer_ts"])
    return merged[keep].reset_index(drop=True)


def assign_split(purchase_ts: pd.Series, cfg: Config) -> pd.Series:
    """Label each order ``train`` / ``val`` / ``test`` / ``excluded`` by purchase date.

    The split is chronological (the model predicts the future from the past)
    and uses inclusive calendar-day bounds from the config. Orders outside all
    windows (e.g. 2016) are ``excluded`` from the modelling tables; they still
    contribute to historical features as past events.
    """
    s = cfg.split
    bounds = {
        "train": (s.train_start, s.train_end),
        "val": (s.val_start, s.val_end),
        "test": (s.test_start, s.test_end),
    }
    out = pd.Series("excluded", index=purchase_ts.index, dtype="object")
    for name, (start, end) in bounds.items():
        mask = (purchase_ts >= pd.Timestamp(start)) & (purchase_ts < pd.Timestamp(end) + pd.Timedelta(days=1))
        out[mask] = name
    return out


def class_distribution(df: pd.DataFrame) -> dict:
    """Class counts and shares per split, for the data-quality report."""
    out: dict = {}
    for split, part in df.groupby("meta_split"):
        counts = part["y_class"].value_counts().sort_index()
        out[split] = {
            "n": int(len(part)),
            **{CLASS_NAMES[int(c)]: int(n) for c, n in counts.items()},
            **{f"{CLASS_NAMES[int(c)]}_share": round(float(n / len(part)), 4) for c, n in counts.items()},
        }
    return out
