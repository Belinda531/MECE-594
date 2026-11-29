"""Order-level feature engineering (static features known at carrier handoff).

``build_order_base`` returns **one row per order** holding:

* internal helper columns (raw ids, timestamps) used for joins, history and the
  split. These are removed or pseudonymised before anything is saved, and
* the static model features declared in :mod:`olist_pipeline.registry`.

Nothing here looks at delivery outcomes or reviews, and nothing is learned from
the data, so this step cannot leak across splits. Historical features that need
other orders live in :mod:`olist_pipeline.history`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REGION_BY_STATE = {
    **dict.fromkeys(["AC", "AP", "AM", "PA", "RO", "RR", "TO"], "North"),
    **dict.fromkeys(["AL", "BA", "CE", "MA", "PB", "PE", "PI", "RN", "SE"], "Northeast"),
    **dict.fromkeys(["DF", "GO", "MT", "MS"], "Central-West"),
    **dict.fromkeys(["ES", "MG", "RJ", "SP"], "Southeast"),
    **dict.fromkeys(["PR", "RS", "SC"], "South"),
}

# Black Friday week (inclusive) per year in the data range.
BLACK_FRIDAY_WEEKS = {
    2016: ("2016-11-21", "2016-11-28"),
    2017: ("2017-11-20", "2017-11-27"),
    2018: ("2018-11-19", "2018-11-26"),
}

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1: pd.Series, lng1: pd.Series, lat2: pd.Series, lng2: pd.Series) -> np.ndarray:
    """Great-circle distance in kilometres (vectorised; NaN in -> NaN out)."""
    p1, p2 = np.radians(lat1.to_numpy(float)), np.radians(lat2.to_numpy(float))
    dphi = p2 - p1
    dlmb = np.radians(lng2.to_numpy(float)) - np.radians(lng1.to_numpy(float))
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))


def _days(delta: pd.Series) -> pd.Series:
    """Timedelta series -> float days."""
    return delta.dt.total_seconds() / 86_400.0


def _item_features(items: pd.DataFrame, products: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aggregate item and product information to one row per order.

    Returns:
        ``(aggregates, primary)`` where ``primary`` holds the main seller and
        category per order (the most expensive item; ties broken by item number).
    """
    cols = [
        "product_id",
        "product_category",
        "product_weight_g",
        "product_length_cm",
        "product_height_cm",
        "product_width_cm",
        "product_photos_qty",
        "product_name_length",
        "product_description_length",
    ]
    it = items.merge(products[cols], on="product_id", how="left")
    it["product_category"] = it["product_category"].fillna("unknown")
    it["volume_cm3"] = it["product_length_cm"] * it["product_height_cm"] * it["product_width_cm"]
    it["product_info_missing"] = it["product_photos_qty"].isna().astype(int)

    agg = it.groupby("order_id").agg(
        n_items=("order_item_id", "count"),
        n_distinct_products=("product_id", "nunique"),
        n_sellers=("seller_id", "nunique"),
        total_price=("price", "sum"),
        total_freight=("freight_value", "sum"),
        max_item_price=("price", "max"),
        mean_item_price=("price", "mean"),
        latest_shipping_limit=("shipping_limit_date", "max"),
        n_categories=("product_category", "nunique"),
        weight_sum=("product_weight_g", "sum"),
        weight_known=("product_weight_g", "count"),
        volume_sum=("volume_cm3", "sum"),
        volume_known=("volume_cm3", "count"),
        photos_mean=("product_photos_qty", "mean"),
        name_length_mean=("product_name_length", "mean"),
        description_length_mean=("product_description_length", "mean"),
        product_info_missing=("product_info_missing", "max"),
    )
    # sum() treats all-NaN as 0; restore NaN when no item had a measurement.
    agg["total_weight_g"] = agg["weight_sum"].where(agg["weight_known"] > 0)
    agg["total_volume_cm3"] = agg["volume_sum"].where(agg["volume_known"] > 0)
    agg = agg.drop(columns=["weight_sum", "weight_known", "volume_sum", "volume_known"])

    primary = (
        it.sort_values(["order_id", "price", "order_item_id"], ascending=[True, False, True])
        .drop_duplicates("order_id", keep="first")[["order_id", "seller_id", "product_category"]]
        .rename(columns={"seller_id": "primary_seller_id"})
    )
    return agg.reset_index(), primary


def _payment_features(payments: pd.DataFrame) -> pd.DataFrame:
    """Aggregate payment records to one row per order."""
    grouped = payments.groupby("order_id")
    agg = grouped.agg(
        payment_total=("payment_value", "sum"),
        n_payment_records=("payment_sequential", "count"),
        max_installments=("payment_installments", "max"),
        n_payment_types=("payment_type", "nunique"),
    )
    agg["uses_voucher"] = (
        payments.assign(v=payments["payment_type"].eq("voucher")).groupby("order_id")["v"].max().astype(int)
    )
    agg["uses_multiple_payment_types"] = (agg["n_payment_types"] > 1).astype(int)
    main = (
        payments.sort_values(["order_id", "payment_value"], ascending=[True, False])
        .drop_duplicates("order_id")[["order_id", "payment_type"]]
        .rename(columns={"payment_type": "payment_type_main"})
    )
    return agg.drop(columns="n_payment_types").reset_index().merge(main, on="order_id", how="left")


def build_order_base(
    orders: pd.DataFrame,
    items: pd.DataFrame,
    products: pd.DataFrame,
    payments: pd.DataFrame,
    customers: pd.DataFrame,
    sellers: pd.DataFrame,
    geo_centroids: pd.DataFrame,
) -> pd.DataFrame:
    """Build the one-row-per-order table with all static features.

    Args:
        orders: Cleaned orders (with ``flag_*`` columns).
        items: Cleaned order items.
        products: Cleaned products (English ``product_category``).
        payments: Cleaned payments.
        customers: Customers (id, unique id, zip prefix, state).
        sellers: Sellers (id, zip prefix, state).
        geo_centroids: One ``lat``/``lng`` per ``zip_prefix``.

    Returns:
        DataFrame with helper columns (``*_ts``, raw ids, ``order_status``) and
        every static feature in the registry.
    """
    item_agg, primary = _item_features(items, products)
    pay_agg = _payment_features(payments)

    df = orders.rename(
        columns={
            "order_purchase_timestamp": "purchase_ts",
            "order_approved_at": "approved_ts",
            "order_delivered_carrier_date": "carrier_ts",
            "order_delivered_customer_date": "delivered_ts",
            "order_estimated_delivery_date": "est_ts",
        }
    )
    df = (
        df.merge(customers, on="customer_id", how="left")
        .merge(item_agg, on="order_id", how="left")
        .merge(primary, on="order_id", how="left")
        .merge(pay_agg, on="order_id", how="left")
        .merge(sellers.rename(columns={"seller_id": "primary_seller_id"}), on="primary_seller_id", how="left")
    )
    geo = geo_centroids.set_index("zip_prefix")
    df["customer_lat"] = df["customer_zip_code_prefix"].map(geo["lat"])
    df["customer_lng"] = df["customer_zip_code_prefix"].map(geo["lng"])
    df["seller_lat"] = df["seller_zip_code_prefix"].map(geo["lat"])
    df["seller_lng"] = df["seller_zip_code_prefix"].map(geo["lng"])

    # ---- Time and logistics (all timestamps are known at handoff) ----------
    purchase, carrier = df["purchase_ts"], df["carrier_ts"]
    df["purchase_hour"] = purchase.dt.hour
    df["purchase_dow"] = purchase.dt.dayofweek
    df["purchase_month"] = purchase.dt.month
    df["is_weekend"] = (df["purchase_dow"] >= 5).astype(int)
    bf = pd.Series(0, index=df.index)
    for start, end in BLACK_FRIDAY_WEEKS.values():
        bf |= purchase.between(pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1)).astype(int)
    df["is_black_friday_week"] = bf

    df["promised_days"] = _days(df["est_ts"] - purchase)
    df["shipping_limit_slack_days"] = _days(df["latest_shipping_limit"] - purchase)
    approval_known = df["approved_ts"].notna() & (df["approved_ts"] <= carrier)
    df["approval_known_at_handoff"] = approval_known.astype(int)
    df["approval_lag_hours"] = ((df["approved_ts"] - purchase).dt.total_seconds() / 3600.0).where(
        approval_known
    )
    df["handoff_before_purchase"] = (carrier < purchase).astype(int)
    df["handoff_days"] = _days(carrier - purchase).clip(lower=0)
    df["days_left_after_handoff"] = _days(df["est_ts"] - carrier)
    df["handoff_vs_limit_days"] = _days(carrier - df["latest_shipping_limit"])
    df["seller_late_handoff"] = (df["handoff_vs_limit_days"] > 0).astype(int)

    # ---- Geography ---------------------------------------------------------
    df["distance_km"] = haversine_km(
        df["seller_lat"], df["seller_lng"], df["customer_lat"], df["customer_lng"]
    )
    df["customer_region"] = df["customer_state"].map(REGION_BY_STATE)
    df["seller_region"] = df["seller_state"].map(REGION_BY_STATE)
    df["same_state"] = (df["customer_state"] == df["seller_state"]).astype(int)
    df["same_region"] = (df["customer_region"] == df["seller_region"]).astype(int)

    # ---- Price and payment -------------------------------------------------
    df["multi_seller"] = (df["n_sellers"] > 1).astype(int)
    df["freight_ratio"] = (df["total_freight"] / df["total_price"]).where(df["total_price"] > 0)
    df["payment_gap"] = df["payment_total"] - (df["total_price"] + df["total_freight"])

    # Binary flags: a missing source (e.g. order without payments) means "no".
    for col in ("uses_voucher", "uses_multiple_payment_types", "product_info_missing"):
        df[col] = df[col].fillna(0).astype(int)
    return df
