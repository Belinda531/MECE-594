"""Leakage-safe historical (as-of) features.

The rule: a feature for order *i* may only use events that had **already
happened strictly before the moment order *i* is handed to the carrier**.

That is stricter than "earlier purchase date". A past order's review score is
only *known* once the customer answered it, so a label event is stamped with
``review_answer_ts`` (not the purchase time). A past delivery is known at
``order_delivered_customer_date``; a past handoff at ``order_delivered_carrier_date``.

All features are produced by one primitive, :func:`asof_aggregate`, which for
every query row returns the count and sums of events of the same key with
``event_time < query_time`` (optionally inside a trailing window). Because
every query sees only strictly earlier events, an order can never see its own
label, and test-period labels can never reach earlier (train) rows.

Small groups are noisy, so rates are *shrunk* toward the platform rate:
``(sum + m * prior) / (n + m)`` with pseudo-count ``m`` from the config.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config

PLATFORM_KEY = "platform"
_NS_PER_DAY = 86_400 * 10**9


def _to_ns(series: pd.Series) -> np.ndarray:
    """Datetime series -> int64 nanoseconds (NaT becomes the int64 minimum)."""
    return series.to_numpy(dtype="datetime64[ns]").astype("int64")


def asof_aggregate(
    queries: pd.DataFrame,
    events: pd.DataFrame,
    *,
    key: str,
    q_time: str,
    e_time: str,
    values: list[str],
    window_days: float | None = None,
) -> pd.DataFrame:
    """Aggregate past events for every query row (strictly before its time).

    Args:
        queries: Rows to compute features for.
        events: Past events carrying the same ``key`` column plus ``e_time``
            and the numeric ``values`` columns (no NaN allowed in ``values``).
        key: Grouping column present in both frames (e.g. seller id).
        q_time: Query timestamp column in ``queries``.
        e_time: Event timestamp column in ``events``.
        values: Numeric event columns to sum.
        window_days: If given, only events in ``[q_time - window, q_time)`` count.

    Returns:
        DataFrame indexed like ``queries`` with column ``n`` (event count) and
        ``sum_<value>`` for each value. Rows with a missing key or time get zeros.
    """
    n_q = len(queries)
    counts = np.zeros(n_q)
    sums = np.zeros((n_q, len(values)))

    ev = events.dropna(subset=[key, e_time]).sort_values(e_time, kind="stable").reset_index(drop=True)
    ev_values = ev[values].to_numpy(dtype=float) if values else np.zeros((len(ev), 0))
    if np.isnan(ev_values).any():
        raise ValueError("Event values must not contain NaN; filter events first.")
    ev_times = _to_ns(ev[e_time])
    ev_groups = ev.groupby(key, sort=False).indices  # positions, ascending in time

    q = queries.reset_index(drop=True)
    q_times = _to_ns(q[q_time])
    valid = q[q_time].notna().to_numpy()
    window_ns = int(window_days * _NS_PER_DAY) if window_days else None

    for group_key, q_pos in q.groupby(key, sort=False).indices.items():
        e_pos = ev_groups.get(group_key)
        if e_pos is None:
            continue
        q_pos = q_pos[valid[q_pos]]
        if len(q_pos) == 0:
            continue
        times = ev_times[e_pos]
        cumulative = np.vstack([np.zeros((1, ev_values.shape[1])), np.cumsum(ev_values[e_pos], axis=0)])
        qt = q_times[q_pos]
        hi = np.searchsorted(times, qt, side="left")  # events strictly before qt
        lo = np.searchsorted(times, qt - window_ns, side="left") if window_ns else np.zeros_like(hi)
        counts[q_pos] = hi - lo
        sums[q_pos] = cumulative[hi] - cumulative[lo]

    out = pd.DataFrame(sums, columns=[f"sum_{v}" for v in values])
    out.insert(0, "n", counts)
    out.index = queries.index
    return out


def _shrunk_rate(total: np.ndarray, n: np.ndarray, prior: np.ndarray | float, m: float) -> np.ndarray:
    """Bayesian-style shrinkage ``(sum + m*prior) / (n + m)``.

    Falls back to the raw mean if the prior is missing, and to NaN if there is
    no information at all (n = 0 and no prior).
    """
    prior = np.broadcast_to(np.asarray(prior, dtype=float), total.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        raw = np.where(n > 0, total / np.where(n > 0, n, 1), np.nan)
        shrunk = (total + m * prior) / (n + m) if m > 0 else raw
    return np.where(np.isnan(shrunk), raw, shrunk)


def _rate(total: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Plain mean, NaN where no events."""
    return _shrunk_rate(total, n, np.nan, 0.0)


def add_history_features(
    base: pd.DataFrame,
    labels: pd.DataFrame,
    cfg: Config,
    events_cutoff: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Compute every historical feature as of each order's carrier handoff.

    Args:
        base: Order-level frame from :func:`features.build_order_base` with
            ``order_id``, ``primary_seller_id``, ``product_category``,
            ``customer_state``, ``customer_unique_id``, ``purchase_ts``,
            ``carrier_ts``, ``delivered_ts``, ``est_ts``, ``handoff_days``,
            ``seller_late_handoff``.
        labels: One row per reviewed order (``order_id``, ``review_score``,
            ``review_answer_ts``).
        cfg: Pipeline configuration.
        events_cutoff: **Testing hook.** If set, every event at or after this
            time is discarded. Features of queries handed off before the cutoff
            must be identical with or without it; ``validation.py`` uses this
            to prove no future information leaks.

    Returns:
        DataFrame with ``order_id`` and the historical feature columns, for
        every order that has a carrier handoff timestamp.
    """
    h = cfg.history
    m = h.shrinkage

    def cut(df: pd.DataFrame, col: str) -> pd.DataFrame:
        return df[df[col] < events_cutoff] if events_cutoff is not None else df

    q = base.loc[
        base["carrier_ts"].notna(),
        [
            "order_id",
            "primary_seller_id",
            "product_category",
            "customer_state",
            "customer_unique_id",
            "carrier_ts",
            "purchase_ts",
        ],
    ].copy()
    q[PLATFORM_KEY] = PLATFORM_KEY
    # Customer history is known from purchase time; guard the rare handoff-before-purchase rows.
    q["customer_asof_ts"] = q[["carrier_ts", "purchase_ts"]].min(axis=1)

    key_cols = ["order_id", "primary_seller_id", "product_category", "customer_state"]

    # ---- Event table 1: answered reviews (label known at answer time) -------
    lab = base[key_cols].merge(labels[["order_id", "review_score", "review_answer_ts"]], on="order_id")
    lab[PLATFORM_KEY] = PLATFORM_KEY
    lab["dissat"] = (lab["review_score"] <= cfg.labels.dissatisfied_max).astype(float)
    lab["score"] = lab["review_score"].astype(float)
    lab = cut(lab, "review_answer_ts")

    # ---- Event table 2: deliveries (late flag known at delivery time) -------
    dlv = base.loc[
        base["delivered_ts"].notna() & base["est_ts"].notna(), key_cols + ["delivered_ts", "est_ts"]
    ].copy()
    dlv[PLATFORM_KEY] = PLATFORM_KEY
    dlv["late"] = (dlv["delivered_ts"] > dlv["est_ts"]).astype(float)
    dlv = cut(dlv, "delivered_ts")

    # ---- Event table 3: handoffs (timing known at handoff time) -------------
    hnd = base.loc[
        base["carrier_ts"].notna() & base["handoff_days"].notna(),
        key_cols + ["carrier_ts", "handoff_days", "seller_late_handoff"],
    ].copy()
    hnd[PLATFORM_KEY] = PLATFORM_KEY
    hnd["late_handoff"] = hnd["seller_late_handoff"].astype(float)
    hnd = cut(hnd, "carrier_ts")

    # ---- Event table 4: customer purchases ---------------------------------
    cus = base.loc[
        base["purchase_ts"].notna() & base["customer_unique_id"].notna(),
        ["customer_unique_id", "purchase_ts"],
    ].copy()
    cus = cut(cus, "purchase_ts")

    def agg(
        events: pd.DataFrame,
        key: str,
        e_time: str,
        values: list[str],
        window: float | None = None,
        q_time: str = "carrier_ts",
    ) -> pd.DataFrame:
        return asof_aggregate(
            q, events, key=key, q_time=q_time, e_time=e_time, values=values, window_days=window
        )

    out = pd.DataFrame({"order_id": q["order_id"].to_numpy()}, index=q.index)

    # Platform-wide priors (all-time) and 30-day rates.
    p_lab = agg(lab, PLATFORM_KEY, "review_answer_ts", ["dissat", "score"])
    p_lab_30 = agg(lab, PLATFORM_KEY, "review_answer_ts", ["dissat"], h.platform_window_days)
    p_dlv = agg(dlv, PLATFORM_KEY, "delivered_ts", ["late"])
    p_dlv_30 = agg(dlv, PLATFORM_KEY, "delivered_ts", ["late"], h.platform_window_days)
    p_hnd = agg(hnd, PLATFORM_KEY, "carrier_ts", ["late_handoff", "handoff_days"])

    prior_dissat = _rate(p_lab["sum_dissat"].to_numpy(), p_lab["n"].to_numpy())
    prior_score = _rate(p_lab["sum_score"].to_numpy(), p_lab["n"].to_numpy())
    prior_late = _rate(p_dlv["sum_late"].to_numpy(), p_dlv["n"].to_numpy())
    prior_late_handoff = _rate(p_hnd["sum_late_handoff"].to_numpy(), p_hnd["n"].to_numpy())
    prior_handoff_days = _rate(p_hnd["sum_handoff_days"].to_numpy(), p_hnd["n"].to_numpy())

    out["platform_hist_dissat_rate"] = prior_dissat
    out["platform_hist_dissat_rate_30d"] = _rate(p_lab_30["sum_dissat"].to_numpy(), p_lab_30["n"].to_numpy())
    out["platform_hist_late_delivery_rate_30d"] = _rate(
        p_dlv_30["sum_late"].to_numpy(), p_dlv_30["n"].to_numpy()
    )

    w = h.window_days

    # Seller (main seller of the order).
    s_lab = agg(lab, "primary_seller_id", "review_answer_ts", ["dissat", "score"])
    s_lab_w = agg(lab, "primary_seller_id", "review_answer_ts", ["dissat"], w)
    out["seller_hist_n_labeled"] = s_lab["n"].to_numpy()
    out["seller_hist_dissat_rate"] = _shrunk_rate(
        s_lab["sum_dissat"].to_numpy(), s_lab["n"].to_numpy(), prior_dissat, m
    )
    out["seller_hist_mean_score"] = _shrunk_rate(
        s_lab["sum_score"].to_numpy(), s_lab["n"].to_numpy(), prior_score, m
    )
    out["seller_hist_n_labeled_90d"] = s_lab_w["n"].to_numpy()
    out["seller_hist_dissat_rate_90d"] = _shrunk_rate(
        s_lab_w["sum_dissat"].to_numpy(), s_lab_w["n"].to_numpy(), prior_dissat, m
    )

    s_dlv = agg(dlv, "primary_seller_id", "delivered_ts", ["late"])
    s_dlv_w = agg(dlv, "primary_seller_id", "delivered_ts", ["late"], w)
    out["seller_hist_n_delivered"] = s_dlv["n"].to_numpy()
    out["seller_hist_late_delivery_rate"] = _shrunk_rate(
        s_dlv["sum_late"].to_numpy(), s_dlv["n"].to_numpy(), prior_late, m
    )
    out["seller_hist_late_delivery_rate_90d"] = _shrunk_rate(
        s_dlv_w["sum_late"].to_numpy(), s_dlv_w["n"].to_numpy(), prior_late, m
    )

    s_hnd = agg(hnd, "primary_seller_id", "carrier_ts", ["late_handoff", "handoff_days"])
    out["seller_hist_n_handoffs"] = s_hnd["n"].to_numpy()
    out["seller_hist_late_handoff_rate"] = _shrunk_rate(
        s_hnd["sum_late_handoff"].to_numpy(), s_hnd["n"].to_numpy(), prior_late_handoff, m
    )
    out["seller_hist_mean_handoff_days"] = _shrunk_rate(
        s_hnd["sum_handoff_days"].to_numpy(), s_hnd["n"].to_numpy(), prior_handoff_days, m
    )

    # Product category.
    c_lab = agg(lab, "product_category", "review_answer_ts", ["dissat"])
    c_lab_w = agg(lab, "product_category", "review_answer_ts", ["dissat"], w)
    out["category_hist_n_labeled"] = c_lab["n"].to_numpy()
    out["category_hist_dissat_rate"] = _shrunk_rate(
        c_lab["sum_dissat"].to_numpy(), c_lab["n"].to_numpy(), prior_dissat, m
    )
    out["category_hist_dissat_rate_90d"] = _shrunk_rate(
        c_lab_w["sum_dissat"].to_numpy(), c_lab_w["n"].to_numpy(), prior_dissat, m
    )

    # Destination state.
    st_lab = agg(lab, "customer_state", "review_answer_ts", ["dissat"])
    st_lab_w = agg(lab, "customer_state", "review_answer_ts", ["dissat"], w)
    st_dlv_w = agg(dlv, "customer_state", "delivered_ts", ["late"], w)
    out["state_hist_dissat_rate"] = _shrunk_rate(
        st_lab["sum_dissat"].to_numpy(), st_lab["n"].to_numpy(), prior_dissat, m
    )
    out["state_hist_dissat_rate_90d"] = _shrunk_rate(
        st_lab_w["sum_dissat"].to_numpy(), st_lab_w["n"].to_numpy(), prior_dissat, m
    )
    out["state_hist_late_delivery_rate_90d"] = _shrunk_rate(
        st_dlv_w["sum_late"].to_numpy(), st_dlv_w["n"].to_numpy(), prior_late, m
    )

    # Customer: number of earlier orders (known from purchase time).
    c_prior = asof_aggregate(
        q,
        cus.rename(columns={"purchase_ts": "e_ts"}),
        key="customer_unique_id",
        q_time="customer_asof_ts",
        e_time="e_ts",
        values=[],
    )
    out["customer_prior_orders"] = c_prior["n"].to_numpy()

    return out.reset_index(drop=True)
