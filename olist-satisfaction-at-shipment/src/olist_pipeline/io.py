"""Raw data loading.

Privacy by design: free-text review columns (``review_comment_title``,
``review_comment_message``), customer and seller *city names* and the
``review_id`` are never read into memory, because they are not needed and
free text can contain personal information.
"""

from __future__ import annotations

import gzip
import logging
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)

RAW_FILES = {
    "orders": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "products": "olist_products_dataset.csv",
    "translation": "product_category_name_translation.csv",
}

GEO_CANDIDATES = (
    "olist_geolocation_dataset.csv",
    "olist_geolocation_dataset.csv.gz",
)
GEO_HEADER_PREFIX = "geolocation_zip_code_prefix"

ORDER_DATE_COLUMNS = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date",
]


def find_geolocation_file(raw_dir: Path) -> Path:
    """Locate the geolocation file.

    Looks for the standard Kaggle names first, then for any ``*.csv`` or
    ``*.csv.gz`` in ``raw_dir`` whose header starts with
    ``geolocation_zip_code_prefix`` (e.g. a renamed ``compressed_data.csv.gz``).

    Raises:
        FileNotFoundError: if no geolocation file can be identified.
    """
    for name in GEO_CANDIDATES:
        if (raw_dir / name).exists():
            return raw_dir / name
    for candidate in sorted(list(raw_dir.glob("*.csv.gz")) + list(raw_dir.glob("*.csv"))):
        opener = gzip.open if candidate.suffix == ".gz" else open
        with opener(candidate, "rt", encoding="utf-8-sig") as handle:
            header = handle.readline().replace('"', "")
        if header.startswith(GEO_HEADER_PREFIX):
            return candidate
    raise FileNotFoundError(
        f"No geolocation file found in {raw_dir}. Expected one of {GEO_CANDIDATES} "
        "or a CSV whose header starts with 'geolocation_zip_code_prefix'."
    )


def load_raw_tables(raw_dir: str | Path) -> dict[str, pd.DataFrame]:
    """Read every raw Olist table with explicit dtypes and minimal columns.

    Args:
        raw_dir: Folder holding the Olist CSV files.

    Returns:
        Dict keyed by table name (``orders``, ``items``, ``payments``,
        ``reviews``, ``customers``, ``sellers``, ``products``, ``translation``,
        ``geolocation``).
    """
    raw = Path(raw_dir)
    missing = [f for f in RAW_FILES.values() if not (raw / f).exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw files in {raw}: {missing}")

    tables: dict[str, pd.DataFrame] = {}
    tables["orders"] = pd.read_csv(raw / RAW_FILES["orders"], parse_dates=ORDER_DATE_COLUMNS)
    tables["items"] = pd.read_csv(raw / RAW_FILES["items"], parse_dates=["shipping_limit_date"])
    tables["payments"] = pd.read_csv(raw / RAW_FILES["payments"])
    # Free-text columns and review_id are deliberately NOT loaded (privacy).
    tables["reviews"] = pd.read_csv(
        raw / RAW_FILES["reviews"],
        usecols=[
            "order_id",
            "review_score",
            "review_creation_date",
            "review_answer_timestamp",
        ],
        parse_dates=["review_creation_date", "review_answer_timestamp"],
    )
    # City names are deliberately NOT loaded (quasi-identifiers, not needed).
    tables["customers"] = pd.read_csv(
        raw / RAW_FILES["customers"],
        usecols=[
            "customer_id",
            "customer_unique_id",
            "customer_zip_code_prefix",
            "customer_state",
        ],
        dtype={"customer_zip_code_prefix": str},
    )
    tables["sellers"] = pd.read_csv(
        raw / RAW_FILES["sellers"],
        usecols=["seller_id", "seller_zip_code_prefix", "seller_state"],
        dtype={"seller_zip_code_prefix": str},
    )
    tables["products"] = pd.read_csv(raw / RAW_FILES["products"])
    # utf-8-sig strips the byte-order mark that corrupts the first column name.
    tables["translation"] = pd.read_csv(raw / RAW_FILES["translation"], encoding="utf-8-sig")

    geo_path = find_geolocation_file(raw)
    LOGGER.info("Using geolocation file: %s", geo_path.name)
    tables["geolocation"] = pd.read_csv(
        geo_path,
        usecols=["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"],
        dtype={"geolocation_zip_code_prefix": str},
    )
    for name, df in tables.items():
        LOGGER.info("Loaded %-12s %9d rows x %2d cols", name, *df.shape)
    return tables
