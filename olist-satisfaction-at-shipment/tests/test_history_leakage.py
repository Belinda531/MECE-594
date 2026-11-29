"""The most important tests: historical features must never see the future."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from olist_pipeline import cleaning, features, history, validation
from olist_pipeline.history import asof_aggregate


def _events(times, values, key="k"):
    return pd.DataFrame({"key": key, "t": pd.to_datetime(times, format="mixed"), "v": values})


def _queries(times, key="k"):
    return pd.DataFrame({"key": key, "q": pd.to_datetime(times, format="mixed")})


def test_asof_is_strictly_before_query_time():
    ev = _events(["2020-01-01", "2020-01-02", "2020-01-03"], [1.0, 1.0, 1.0])
    q = _queries(["2020-01-02", "2020-01-03 00:00:01", "2019-12-31"])
    out = asof_aggregate(q, ev, key="key", q_time="q", e_time="t", values=["v"])
    # Event at exactly the query time must NOT count (strict inequality).
    assert out["n"].tolist() == [1, 3, 0]
    assert out["sum_v"].tolist() == [1.0, 3.0, 0.0]


def test_asof_window_only_counts_recent_events():
    ev = _events(["2020-01-01", "2020-03-01"], [1.0, 1.0])
    q = _queries(["2020-03-15"])
    out = asof_aggregate(q, ev, key="key", q_time="q", e_time="t", values=["v"], window_days=30)
    assert out["n"].iloc[0] == 1  # only the March event is inside 30 days


def test_asof_ignores_other_keys_and_missing_times():
    ev = pd.concat([_events(["2020-01-01"], [1.0], "a"), _events(["2020-01-01"], [5.0], "b")])
    q = pd.concat([_queries(["2020-02-01"], "a"), pd.DataFrame({"key": ["a"], "q": [pd.NaT]})])
    out = asof_aggregate(q, ev, key="key", q_time="q", e_time="t", values=["v"])
    assert out["sum_v"].tolist() == [1.0, 0.0]


def test_asof_rejects_nan_event_values():
    ev = _events(["2020-01-01"], [np.nan])
    with pytest.raises(ValueError):
        asof_aggregate(_queries(["2020-02-01"]), ev, key="key", q_time="q", e_time="t", values=["v"])


def _synthetic_base(raw_tables, cfg):
    orders = cleaning.clean_orders(raw_tables["orders"])
    labels = cleaning.clean_reviews(raw_tables["reviews"])
    items = cleaning.clean_items(raw_tables["items"])
    products = cleaning.clean_products(raw_tables["products"], raw_tables["translation"])
    payments = cleaning.clean_payments(raw_tables["payments"])
    geo = cleaning.clean_geolocation(raw_tables["geolocation"], cfg)
    base = features.build_order_base(
        orders,
        items,
        products,
        payments,
        raw_tables["customers"],
        raw_tables["sellers"],
        geo,
    )
    return base, labels


def test_label_only_counts_after_it_is_answered():
    """A past order's review must not count before the customer answered it."""
    cfg_ = __import__("olist_pipeline.config", fromlist=["Config"]).Config()
    t0 = pd.Timestamp("2018-01-10")
    base = pd.DataFrame(
        {
            "order_id": ["past", "now"],
            "primary_seller_id": ["s", "s"],
            "product_category": ["c", "c"],
            "customer_state": ["SP", "SP"],
            "customer_unique_id": ["u1", "u2"],
            "purchase_ts": [t0 - pd.Timedelta(days=9), t0 - pd.Timedelta(days=1)],
            # "past" is handed off long before; "now" is the order we predict.
            "carrier_ts": [t0 - pd.Timedelta(days=8), t0],
            "delivered_ts": [pd.NaT, pd.NaT],
            "est_ts": [pd.NaT, pd.NaT],
            "handoff_days": [1.0, 1.0],
            "seller_late_handoff": [0, 0],
        }
    )
    # "past" was purchased earlier, but its (bad) review is answered AFTER "now" is handed off.
    labels = pd.DataFrame(
        {"order_id": ["past"], "review_score": [1], "review_answer_ts": [t0 + pd.Timedelta(days=2)]}
    )
    out = history.add_history_features(base, labels, cfg_).set_index("order_id")
    assert out.loc["now", "seller_hist_n_labeled"] == 0, "label from the future leaked in"
    # Once the answer time has passed, the same label becomes visible.
    labels["review_answer_ts"] = t0 - pd.Timedelta(days=1)
    out = history.add_history_features(base, labels, cfg_).set_index("order_id")
    assert out.loc["now", "seller_hist_n_labeled"] == 1


def test_scrambling_future_labels_does_not_change_past_features(raw_tables, cfg):
    """Perturbation test: randomise every label answered after the cutoff."""
    base, labels = _synthetic_base(raw_tables, cfg)
    cutoff = pd.Timestamp("2018-01-01")
    original = history.add_history_features(base, labels, cfg)

    rng = np.random.default_rng(0)
    scrambled = labels.copy()
    future = scrambled["review_answer_ts"] >= cutoff
    scrambled.loc[future, "review_score"] = rng.integers(1, 6, future.sum())
    changed = history.add_history_features(base, scrambled, cfg)

    handed_off_before = base.set_index("order_id")["carrier_ts"].reindex(
        original["order_id"]
    ).to_numpy() < np.datetime64(cutoff)
    cols = [c for c in original.columns if c != "order_id"]
    a = original.loc[handed_off_before, cols].to_numpy(dtype=float)
    b = changed.loc[handed_off_before, cols].to_numpy(dtype=float)
    # Only rows handed off before the cutoff are comparable, and only label-based
    # columns can differ for rows whose events straddle the cutoff; none should.
    assert np.allclose(a, b, equal_nan=True)


def test_causality_check_passes_on_clean_implementation(raw_tables, cfg):
    base, labels = _synthetic_base(raw_tables, cfg)
    result = validation.check_history_causality(base, labels, cfg, pd.Timestamp("2018-01-01"))
    assert result["passed"] and result["rows_compared"] > 0


def test_causality_check_detects_a_leaky_implementation(raw_tables, cfg, monkeypatch):
    """The safety net itself must be able to fail: inject a look-ahead bug."""
    base, labels = _synthetic_base(raw_tables, cfg)
    real = history.asof_aggregate

    def leaky(queries, events, **kwargs):
        shifted = queries.copy()
        shifted[kwargs["q_time"]] = shifted[kwargs["q_time"]] + pd.Timedelta(days=60)  # peek 60 days ahead
        return real(shifted, events, **kwargs)

    monkeypatch.setattr(history, "asof_aggregate", leaky)
    with pytest.raises(AssertionError, match="Future leakage"):
        validation.check_history_causality(base, labels, cfg, pd.Timestamp("2018-01-01"))
