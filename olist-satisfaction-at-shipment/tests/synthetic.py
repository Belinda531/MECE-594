"""Tiny synthetic dataset shaped like Olist, so tests run without the real data."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ZIPS = {  # zip prefix -> (lat, lng, state)
    "01000": (-23.55, -46.63, "SP"),
    "20000": (-22.90, -43.20, "RJ"),
    "30000": (-19.92, -43.94, "MG"),
    "80000": (-25.43, -49.27, "PR"),
    "40000": (-12.97, -38.50, "BA"),
    "69000": (-3.10, -60.02, "AM"),
}
CATEGORIES_PT = ["beleza_saude", "informatica_acessorios", "esporte_lazer", "brinquedos", "pc_gamer"]


def make_raw_tables(n_orders: int = 1500, seed: int = 0) -> dict[str, pd.DataFrame]:
    """Generate raw tables with Olist's schema, including the quirks we clean."""
    rng = np.random.default_rng(seed)
    zip_keys = list(ZIPS)

    sellers = pd.DataFrame(
        {
            "seller_id": [f"RAW_SELLER_{i}" for i in range(12)],
            "seller_zip_code_prefix": [zip_keys[i % len(zip_keys)] for i in range(12)],
            "seller_city": "secret city",
            "seller_state": [ZIPS[zip_keys[i % len(zip_keys)]][2] for i in range(12)],
        }
    )
    products = pd.DataFrame(
        {
            "product_id": [f"RAW_PRODUCT_{i}" for i in range(40)],
            "product_category_name": rng.choice(CATEGORIES_PT + [None], 40),
            "product_name_lenght": rng.integers(10, 70, 40),
            "product_description_lenght": rng.integers(50, 2000, 40),
            "product_photos_qty": rng.integers(1, 8, 40),
            "product_weight_g": rng.integers(100, 5000, 40).astype(float),
            "product_length_cm": rng.integers(10, 60, 40).astype(float),
            "product_height_cm": rng.integers(5, 40, 40).astype(float),
            "product_width_cm": rng.integers(10, 50, 40).astype(float),
        }
    )
    products.loc[0, "product_weight_g"] = 0.0  # impossible value

    customer_zip = rng.choice(zip_keys, n_orders)
    unique_ids = rng.integers(0, int(n_orders * 0.9), n_orders)
    purchase = pd.Series(
        pd.Timestamp("2017-01-02") + pd.to_timedelta(rng.uniform(0, 600, n_orders), unit="D")
    )
    approved = purchase + pd.to_timedelta(rng.uniform(0.1, 3, n_orders), unit="h")
    carrier = purchase + pd.to_timedelta(rng.uniform(0.5, 5, n_orders), unit="D")
    delivered = carrier + pd.to_timedelta(rng.uniform(2, 20, n_orders), unit="D")
    estimated = purchase + pd.to_timedelta(rng.uniform(15, 30, n_orders), unit="D")
    orders = pd.DataFrame(
        {
            "order_id": [f"RAW_ORDER_{i}" for i in range(n_orders)],
            "customer_id": [f"RAW_CUSTOMER_{i}" for i in range(n_orders)],
            "order_status": "delivered",
            "order_purchase_timestamp": purchase,
            "order_approved_at": approved,
            "order_delivered_carrier_date": carrier,
            "order_delivered_customer_date": delivered,
            "order_estimated_delivery_date": estimated,
        }
    )
    canceled = rng.random(n_orders) < 0.03
    orders.loc[canceled, ["order_delivered_carrier_date", "order_delivered_customer_date"]] = pd.NaT
    orders.loc[canceled, "order_status"] = "canceled"
    orders.loc[5, "order_delivered_carrier_date"] = purchase[5] - pd.Timedelta(days=1)  # impossible

    customers = pd.DataFrame(
        {
            "customer_id": orders["customer_id"],
            "customer_unique_id": [f"RAW_UNIQUE_{u}" for u in unique_ids],
            "customer_zip_code_prefix": customer_zip,
            "customer_city": "secret city",
            "customer_state": [ZIPS[z][2] for z in customer_zip],
        }
    )

    rows = []
    for i, oid in enumerate(orders["order_id"]):
        for k in range(int(rng.integers(1, 4))):
            rows.append(
                {
                    "order_id": oid,
                    "order_item_id": k + 1,
                    "product_id": f"RAW_PRODUCT_{rng.integers(0, 40)}",
                    "seller_id": f"RAW_SELLER_{rng.integers(0, 12)}",
                    "shipping_limit_date": purchase[i] + pd.Timedelta(days=float(rng.uniform(3, 7))),
                    "price": float(np.round(rng.lognormal(4, 0.8), 2)),
                    "freight_value": float(np.round(rng.uniform(5, 40), 2)),
                }
            )
    items = pd.DataFrame(rows)

    payments = pd.DataFrame(
        {
            "order_id": orders["order_id"],
            "payment_sequential": 1,
            "payment_type": rng.choice(
                ["credit_card", "boleto", "voucher", "not_defined"], n_orders, p=[0.7, 0.2, 0.08, 0.02]
            ),
            "payment_installments": rng.integers(0, 8, n_orders),
            "payment_value": np.round(rng.uniform(20, 400, n_orders), 2),
        }
    )

    # Reviews: score depends mildly on lateness so models could learn something.
    late = (delivered > estimated).to_numpy()
    score = np.where(
        late,
        rng.choice([1, 2, 3, 4, 5], n_orders, p=[0.3, 0.15, 0.15, 0.2, 0.2]),
        rng.choice([1, 2, 3, 4, 5], n_orders, p=[0.05, 0.05, 0.1, 0.25, 0.55]),
    )
    answer = delivered + pd.to_timedelta(rng.uniform(0, 8, n_orders), unit="D")
    answer = answer.where(~canceled, purchase + pd.Timedelta(days=10))
    reviews = pd.DataFrame(
        {
            "review_id": [f"RAW_REVIEW_{i}" for i in range(n_orders)],
            "order_id": orders["order_id"],
            "review_score": score,
            "review_comment_title": "secret title",
            "review_comment_message": "secret message with phone 555-1234",
            "review_creation_date": answer.dt.floor("D"),
            "review_answer_timestamp": answer,
        }
    )
    reviews = reviews.drop(index=rng.choice(n_orders, 60, replace=False))  # unreviewed orders
    early = reviews.sample(20, random_state=1).index  # reviewed before handoff -> not in cohort
    reviews.loc[early, "review_answer_timestamp"] = orders.loc[early, "order_purchase_timestamp"]
    second = reviews.sample(15, random_state=2).copy()  # a later, second review of the same order
    second["review_id"] = "RAW_REVIEW_DUP_" + second["review_id"]
    second["review_answer_timestamp"] = second["review_answer_timestamp"] + pd.Timedelta(days=5)
    second["review_score"] = 1
    reviews = pd.concat([reviews, second], ignore_index=True)

    geo_rows = []
    for z, (lat, lng, _) in ZIPS.items():
        for j in range(3):
            geo_rows.append(
                {
                    "geolocation_zip_code_prefix": z,
                    "geolocation_lat": lat + 0.01 * j,
                    "geolocation_lng": lng,
                    "geolocation_city": "c",
                    "geolocation_state": "s",
                }
            )
    geo_rows.append(
        {
            "geolocation_zip_code_prefix": "01000",
            "geolocation_lat": 45.0,
            "geolocation_lng": 100.0,
            "geolocation_city": "c",
            "geolocation_state": "s",
        }
    )  # outside Brazil
    geo_rows.append(dict(geo_rows[0]))  # exact duplicate
    geolocation = pd.DataFrame(geo_rows)

    translation = pd.DataFrame(
        {
            "product_category_name": CATEGORIES_PT[:-1],
            "product_category_name_english": [
                "health_beauty",
                "computers_accessories",
                "sports_leisure",
                "toys",
            ],
        }
    )
    return {
        "orders": orders,
        "items": items,
        "payments": payments,
        "reviews": reviews,
        "customers": customers,
        "sellers": sellers,
        "products": products,
        "translation": translation,
        "geolocation": geolocation,
    }


def write_raw_csvs(tables: dict[str, pd.DataFrame], directory: Path) -> None:
    """Write the synthetic tables using Olist's file names (translation gets a BOM, like the real file)."""
    directory.mkdir(parents=True, exist_ok=True)
    names = {
        "orders": "olist_orders_dataset.csv",
        "items": "olist_order_items_dataset.csv",
        "payments": "olist_order_payments_dataset.csv",
        "reviews": "olist_order_reviews_dataset.csv",
        "customers": "olist_customers_dataset.csv",
        "sellers": "olist_sellers_dataset.csv",
        "products": "olist_products_dataset.csv",
        "geolocation": "olist_geolocation_dataset.csv",
    }
    for key, fname in names.items():
        tables[key].to_csv(directory / fname, index=False)
    tables["translation"].to_csv(
        directory / "product_category_name_translation.csv", index=False, encoding="utf-8-sig"
    )
