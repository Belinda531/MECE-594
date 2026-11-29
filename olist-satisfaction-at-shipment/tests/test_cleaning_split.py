"""Cleaning rules, target definition, cohort and chronological split."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from olist_pipeline import cleaning, split
from olist_pipeline.config import Config


def test_clean_reviews_keeps_earliest_answer_per_order():
    r = pd.DataFrame(
        {
            "order_id": ["o1", "o1", "o2"],
            "review_score": [5, 1, 3],
            "review_creation_date": pd.to_datetime(["2018-01-01"] * 3),
            "review_answer_timestamp": pd.to_datetime(["2018-01-09", "2018-01-02", "2018-01-03"]),
        }
    )
    out = cleaning.clean_reviews(r).set_index("order_id")
    assert out.loc["o1", "review_score"] == 1  # the earlier answer wins
    assert len(out) == 2


def test_clean_products_nulls_impossible_values_and_translates(raw_tables):
    report: dict = {}
    p = cleaning.clean_products(raw_tables["products"], raw_tables["translation"], report)
    assert p["product_weight_g"].isna().sum() >= 1  # the injected zero weight
    assert "product_name_length" in p.columns and "product_name_lenght" not in p.columns
    assert "pc_gamer" in set(p["product_category"])  # untranslated name mapped manually
    assert p["product_category"].notna().all()
    assert "product_category_name" not in p.columns


def test_clean_geolocation_drops_outside_brazil_and_duplicates(raw_tables):
    cfg = Config()
    geo = cleaning.clean_geolocation(raw_tables["geolocation"], cfg, report := {})
    assert report["geolocation"]["points_outside_brazil_removed"] == 1
    assert geo["zip_prefix"].is_unique
    assert geo["lat"].between(-34, 6).all() and geo["lng"].between(-74, -34).all()


def test_clean_payments_fixes_types_and_installments(raw_tables):
    pay = cleaning.clean_payments(raw_tables["payments"])
    assert "not_defined" not in set(pay["payment_type"])
    assert (pay["payment_installments"] >= 1).all()


def test_make_target_mapping():
    cfg = Config()
    out = split.make_target(pd.Series([1, 2, 3, 4, 5]), cfg)
    assert out.tolist() == [0, 0, 1, 2, 2]


def test_select_cohort_requires_handoff_not_after_review():
    t = pd.Timestamp("2018-01-10")
    base = pd.DataFrame({"order_id": ["a", "b", "c", "d"], "carrier_ts": [t, t, pd.NaT, t]})
    labels = pd.DataFrame(
        {
            "order_id": ["a", "b", "c", "d"],
            "review_score": [5, 5, 5, 5],
            "review_answer_ts": [t + pd.Timedelta(days=1), t - pd.Timedelta(days=1), t, t],
        }
    )
    kept = split.select_cohort(base, labels)["order_id"].tolist()
    # a: answered after handoff (keep); b: answered before (drop); c: no handoff (drop);
    # d: same instant (keep, matches team EDA).
    assert kept == ["a", "d"]


def test_assign_split_boundaries_are_inclusive_and_chronological():
    cfg = Config()
    ts = pd.Series(
        pd.to_datetime(
            [
                "2016-10-05",
                "2017-01-01 00:00",
                "2018-05-31 23:59:59",
                "2018-06-01 00:00",
                "2018-06-30 23:00",
                "2018-07-01",
                "2018-08-31 23:59",
                "2018-09-01",
            ],
            format="mixed",
        )
    )
    assert split.assign_split(ts, cfg).tolist() == [
        "excluded",
        "train",
        "train",
        "val",
        "val",
        "test",
        "test",
        "excluded",
    ]


def test_orders_flag_inconsistent_timestamps(raw_tables):
    out = cleaning.clean_orders(raw_tables["orders"])
    assert out["flag_handoff_before_purchase"].sum() >= 1
    assert len(out) == len(raw_tables["orders"])  # flagged, never dropped


@pytest.mark.parametrize("bad", [np.nan])
def test_make_target_keeps_index(bad):
    s = pd.Series([4, 1], index=[10, 20])
    assert split.make_target(s, Config()).index.tolist() == [10, 20]
