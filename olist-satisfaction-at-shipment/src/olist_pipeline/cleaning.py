"""Data cleaning: duplicates, impossible values, formatting and outliers.

Every ``clean_*`` function takes a raw table and returns a cleaned copy. Counts
of what was changed are written into the ``report`` dict so the numbers appear
in ``reports/data_quality_report.md`` instead of being lost.

Cleaning is *row-wise and rule-based* (no statistics are learned from the
data), so it cannot leak information between train and test. Anything that
learns from the data (imputation medians, scalers, clipping quantiles) lives in
``preprocessing.py`` and is fitted on the training split only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config

# Two category names are missing from product_category_name_translation.csv.
EXTRA_CATEGORY_TRANSLATIONS = {
    "pc_gamer": "pc_gamer",
    "portateis_cozinha_e_preparadores_de_alimentos": "portable_kitchen_food_preparers",
}

PRODUCT_NUMERIC_POSITIVE = [
    "product_weight_g",
    "product_length_cm",
    "product_height_cm",
    "product_width_cm",
]


def _log(report: dict | None, section: str, key: str, value: int | float) -> None:
    if report is not None:
        report.setdefault(section, {})[key] = value


def clean_orders(orders: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
    """Deduplicate orders and flag logically inconsistent timestamps.

    Inconsistent rows are *flagged, not dropped*, so the cohort stays identical
    to the team's EDA. Downstream feature code clips or nulls affected values.

    Args:
        orders: Raw ``olist_orders_dataset`` with parsed timestamps.
        report: Optional dict collecting cleaning counts.

    Returns:
        Orders with extra boolean ``flag_*`` columns.
    """
    df = orders.drop_duplicates("order_id", keep="first").copy()
    _log(report, "orders", "rows_raw", len(orders))
    _log(report, "orders", "duplicate_order_ids_removed", len(orders) - len(df))

    carrier = df["order_delivered_carrier_date"]
    df["flag_handoff_before_purchase"] = carrier < df["order_purchase_timestamp"]
    df["flag_approval_after_handoff"] = df["order_approved_at"] > carrier
    df["flag_delivered_before_handoff"] = df["order_delivered_customer_date"] < carrier
    for col in (
        "flag_handoff_before_purchase",
        "flag_approval_after_handoff",
        "flag_delivered_before_handoff",
    ):
        _log(report, "orders", col, int(df[col].sum()))
    _log(report, "orders", "missing_carrier_date", int(carrier.isna().sum()))
    _log(report, "orders", "missing_approved_at", int(df["order_approved_at"].isna().sum()))
    return df


def clean_reviews(reviews: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
    """Keep exactly one review per order: the *first* one answered.

    The first answer is the earliest label the business could have observed.
    This matches the team cohort definition (96,702 eligible orders).

    Args:
        reviews: Raw reviews (text columns already excluded at load time).
        report: Optional dict collecting cleaning counts.

    Returns:
        One row per ``order_id`` with ``review_score`` (1-5) and the answer time.
    """
    df = reviews.drop_duplicates().copy()
    _log(report, "reviews", "rows_raw", len(reviews))
    _log(report, "reviews", "exact_duplicates_removed", len(reviews) - len(df))
    invalid = ~df["review_score"].between(1, 5)
    _log(report, "reviews", "invalid_scores_removed", int(invalid.sum()))
    df = df[~invalid]
    df = df.dropna(subset=["review_answer_timestamp"])

    before = len(df)
    df = df.sort_values(["order_id", "review_answer_timestamp"], kind="stable")
    df = df.drop_duplicates("order_id", keep="first")
    _log(report, "reviews", "extra_reviews_dropped_keep_first", before - len(df))
    df = df.rename(columns={"review_answer_timestamp": "review_answer_ts"})
    df["review_score"] = df["review_score"].astype(int)
    return df[["order_id", "review_score", "review_answer_ts"]].reset_index(drop=True)


def clean_items(items: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
    """Drop duplicate item rows and impossible prices/freight."""
    df = items.drop_duplicates(["order_id", "order_item_id"]).copy()
    _log(report, "items", "duplicate_rows_removed", len(items) - len(df))
    bad_price = df["price"] <= 0
    _log(report, "items", "non_positive_price_removed", int(bad_price.sum()))
    df = df[~bad_price]
    negative_freight = df["freight_value"] < 0
    _log(report, "items", "negative_freight_set_to_zero", int(negative_freight.sum()))
    df.loc[negative_freight, "freight_value"] = 0.0
    return df.reset_index(drop=True)


def clean_products(
    products: pd.DataFrame, translation: pd.DataFrame, report: dict | None = None
) -> pd.DataFrame:
    """Fix column typos, null impossible measurements and translate categories.

    * ``product_name_lenght`` / ``product_description_lenght`` (source typos) are renamed.
    * Zero or negative weight/dimensions are physically impossible -> NaN.
    * Category names are translated to English; categories absent from the
      translation file are mapped manually; missing ones become ``"unknown"``.
    """
    df = products.drop_duplicates("product_id").copy()
    df = df.rename(
        columns={
            "product_name_lenght": "product_name_length",
            "product_description_lenght": "product_description_length",
        }
    )
    for col in PRODUCT_NUMERIC_POSITIVE:
        bad = df[col] <= 0
        _log(report, "products", f"{col}_non_positive_to_nan", int(bad.sum()))
        df.loc[bad, col] = np.nan

    mapping = dict(
        zip(
            translation["product_category_name"],
            translation["product_category_name_english"],
            strict=True,
        )
    )
    mapping.update(EXTRA_CATEGORY_TRANSLATIONS)
    translated = df["product_category_name"].map(mapping)
    untranslated = translated.isna() & df["product_category_name"].notna()
    _log(report, "products", "categories_untranslated_kept_original", int(untranslated.sum()))
    translated = translated.fillna(df["product_category_name"])
    df["product_category"] = translated.fillna("unknown")
    _log(report, "products", "missing_category", int(df["product_category_name"].isna().sum()))
    return df.drop(columns=["product_category_name"]).reset_index(drop=True)


def clean_payments(payments: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
    """Normalise payment types, installments and negative values."""
    df = payments.drop_duplicates().copy()
    _log(report, "payments", "duplicate_rows_removed", len(payments) - len(df))
    df["payment_type"] = df["payment_type"].replace({"not_defined": "other"})
    _log(report, "payments", "not_defined_to_other", int((payments["payment_type"] == "not_defined").sum()))
    zero_inst = df["payment_installments"] < 1
    _log(report, "payments", "installments_below_1_set_to_1", int(zero_inst.sum()))
    df.loc[zero_inst, "payment_installments"] = 1
    negative = df["payment_value"] < 0
    _log(report, "payments", "negative_value_set_to_zero", int(negative.sum()))
    df.loc[negative, "payment_value"] = 0.0
    return df.reset_index(drop=True)


def clean_geolocation(geo: pd.DataFrame, cfg: Config, report: dict | None = None) -> pd.DataFrame:
    """Collapse ~1M raw coordinates into one robust centroid per zip prefix.

    The raw file has ~262k exact duplicates and points outside Brazil
    (latitude up to +45, longitude from -101 to +121), which would corrupt
    distance features. Points outside the Brazil bounding box are dropped, then
    the *median* latitude/longitude per 5-digit prefix is kept.
    """
    g = geo.drop_duplicates().copy()
    _log(report, "geolocation", "rows_raw", len(geo))
    _log(report, "geolocation", "exact_duplicates_removed", len(geo) - len(g))
    box = cfg.geo
    inside = g["geolocation_lat"].between(box.lat_min, box.lat_max) & g["geolocation_lng"].between(
        box.lng_min, box.lng_max
    )
    _log(report, "geolocation", "points_outside_brazil_removed", int((~inside).sum()))
    g = g[inside]
    g["zip_prefix"] = g["geolocation_zip_code_prefix"].str.zfill(5)
    out = g.groupby("zip_prefix", as_index=False).agg(
        lat=("geolocation_lat", "median"), lng=("geolocation_lng", "median")
    )
    _log(report, "geolocation", "zip_prefixes_with_centroid", len(out))
    return out
