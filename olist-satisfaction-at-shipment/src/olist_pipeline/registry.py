"""Single source of truth for every model feature.

Each feature is declared once with its group, type and plain-English
description. The registry drives:

* the column order of ``features_*.parquet``,
* the preprocessing pipeline (numeric / binary / categorical / log-transformed),
* the auto-generated ``docs/data_dictionary.md``,
* a unit test that fails if a feature is created without being documented.

Every feature is available **at carrier handoff** (the prediction checkpoint).
"""

from __future__ import annotations

from dataclasses import dataclass

NUMERIC = "numeric"
BINARY = "binary"
CATEGORICAL = "categorical"


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata for one model feature."""

    name: str
    group: str
    kind: str  # numeric | binary | categorical
    description: str
    log: bool = False  # apply log1p in the model-ready pipeline (skewed, >= 0)


def _f(name: str, group: str, kind: str, description: str, log: bool = False) -> FeatureSpec:
    return FeatureSpec(name, group, kind, description, log)


TIME = "Time and logistics"
GEO = "Geography"
PRICE = "Price and payment"
PRODUCT = "Product"
HIST = "Historical (as-of) behaviour"

FEATURES: list[FeatureSpec] = [
    # --- Time and logistics -------------------------------------------------
    _f("purchase_hour", TIME, NUMERIC, "Hour of day of the purchase (0-23)."),
    _f("purchase_dow", TIME, NUMERIC, "Day of week of the purchase (Monday = 0)."),
    _f("purchase_month", TIME, NUMERIC, "Calendar month of the purchase (1-12), for seasonality."),
    _f("is_weekend", TIME, BINARY, "Purchased on a Saturday or Sunday."),
    _f("is_black_friday_week", TIME, BINARY, "Purchased in the Black Friday week (20-27 Nov)."),
    _f(
        "promised_days",
        TIME,
        NUMERIC,
        "Days between purchase and the estimated delivery date shown to the customer.",
    ),
    _f(
        "shipping_limit_slack_days",
        TIME,
        NUMERIC,
        "Days the seller has between purchase and the shipping limit date.",
    ),
    _f(
        "approval_lag_hours",
        TIME,
        NUMERIC,
        "Hours from purchase to payment approval. NaN if approval is missing or recorded after handoff.",
        log=True,
    ),
    _f(
        "approval_known_at_handoff",
        TIME,
        BINARY,
        "Approval timestamp exists and is not later than the carrier handoff.",
    ),
    _f("handoff_days", TIME, NUMERIC, "Days from purchase to carrier handoff (clipped at 0).", log=True),
    _f(
        "handoff_before_purchase",
        TIME,
        BINARY,
        "Data-quality flag: handoff timestamp precedes purchase (impossible; value clipped).",
    ),
    _f(
        "days_left_after_handoff",
        TIME,
        NUMERIC,
        "Days between carrier handoff and the promised date (negative = already overdue).",
    ),
    _f(
        "handoff_vs_limit_days",
        TIME,
        NUMERIC,
        "Handoff minus the latest item shipping limit, in days (positive = seller late).",
    ),
    _f("seller_late_handoff", TIME, BINARY, "Carrier handoff happened after the shipping limit date."),
    # --- Geography ----------------------------------------------------------
    _f(
        "distance_km",
        GEO,
        NUMERIC,
        "Great-circle distance between seller and customer zip-prefix centroids.",
        log=True,
    ),
    _f("same_state", GEO, BINARY, "Seller and customer are in the same state."),
    _f("same_region", GEO, BINARY, "Seller and customer are in the same macro-region."),
    _f("customer_state", GEO, CATEGORICAL, "Customer state (UF). Sensitive proxy: audit before use."),
    _f("seller_state", GEO, CATEGORICAL, "State of the main seller. Sensitive proxy: audit before use."),
    _f("customer_region", GEO, CATEGORICAL, "Customer macro-region. Sensitive proxy."),
    _f("seller_region", GEO, CATEGORICAL, "Seller macro-region. Sensitive proxy."),
    # --- Price and payment --------------------------------------------------
    _f("n_items", PRICE, NUMERIC, "Number of items in the order.", log=True),
    _f("n_distinct_products", PRICE, NUMERIC, "Number of distinct products in the order.", log=True),
    _f("n_sellers", PRICE, NUMERIC, "Number of distinct sellers in the order."),
    _f("multi_seller", PRICE, BINARY, "Order fulfilled by more than one seller."),
    _f("total_price", PRICE, NUMERIC, "Sum of item prices (BRL).", log=True),
    _f("total_freight", PRICE, NUMERIC, "Sum of freight charges (BRL).", log=True),
    _f("freight_ratio", PRICE, NUMERIC, "Total freight divided by total item price."),
    _f("max_item_price", PRICE, NUMERIC, "Highest single item price (BRL).", log=True),
    _f("mean_item_price", PRICE, NUMERIC, "Average item price (BRL).", log=True),
    _f("payment_total", PRICE, NUMERIC, "Sum of all payment records (BRL).", log=True),
    _f(
        "payment_gap",
        PRICE,
        NUMERIC,
        "Payment total minus (items + freight): vouchers/discounts show as negative.",
    ),
    _f("max_installments", PRICE, NUMERIC, "Largest number of installments used."),
    _f("n_payment_records", PRICE, NUMERIC, "Number of payment records for the order."),
    _f("uses_voucher", PRICE, BINARY, "At least one voucher payment."),
    _f("uses_multiple_payment_types", PRICE, BINARY, "More than one payment type used."),
    _f("payment_type_main", PRICE, CATEGORICAL, "Payment type with the largest value."),
    # --- Product ------------------------------------------------------------
    _f("product_category", PRODUCT, CATEGORICAL, "English category of the most expensive item."),
    _f("n_categories", PRODUCT, NUMERIC, "Number of distinct categories in the order."),
    _f("total_weight_g", PRODUCT, NUMERIC, "Sum of product weights (grams).", log=True),
    _f("total_volume_cm3", PRODUCT, NUMERIC, "Sum of product volumes (cm3).", log=True),
    _f("photos_mean", PRODUCT, NUMERIC, "Average number of product photos."),
    _f("name_length_mean", PRODUCT, NUMERIC, "Average product-name length (characters)."),
    _f("description_length_mean", PRODUCT, NUMERIC, "Average product-description length (characters)."),
    _f("product_info_missing", PRODUCT, BINARY, "Any item lacks catalogue information."),
    # --- Historical features (all computed strictly as-of the handoff time) --
    _f(
        "platform_hist_dissat_rate",
        HIST,
        NUMERIC,
        "Platform-wide share of Dissatisfied among reviews answered before this handoff.",
    ),
    _f(
        "platform_hist_dissat_rate_30d",
        HIST,
        NUMERIC,
        "Same, restricted to reviews answered in the 30 days before this handoff.",
    ),
    _f(
        "platform_hist_late_delivery_rate_30d",
        HIST,
        NUMERIC,
        "Share of orders delivered late among deliveries in the previous 30 days.",
    ),
    _f(
        "seller_hist_n_labeled",
        HIST,
        NUMERIC,
        "Reviews of the seller's earlier orders already answered at handoff.",
        log=True,
    ),
    _f(
        "seller_hist_dissat_rate",
        HIST,
        NUMERIC,
        "Seller's Dissatisfied rate on those reviews (shrunk toward the platform rate).",
    ),
    _f("seller_hist_mean_score", HIST, NUMERIC, "Seller's mean review score on those reviews (shrunk)."),
    _f("seller_hist_n_labeled_90d", HIST, NUMERIC, "Same count, last 90 days only.", log=True),
    _f(
        "seller_hist_dissat_rate_90d",
        HIST,
        NUMERIC,
        "Seller's Dissatisfied rate over the last 90 days (shrunk).",
    ),
    _f("seller_hist_n_delivered", HIST, NUMERIC, "Seller's orders already delivered at handoff.", log=True),
    _f(
        "seller_hist_late_delivery_rate",
        HIST,
        NUMERIC,
        "Share of the seller's delivered orders that arrived late (shrunk).",
    ),
    _f("seller_hist_late_delivery_rate_90d", HIST, NUMERIC, "Same, last 90 days (shrunk)."),
    _f(
        "seller_hist_n_handoffs",
        HIST,
        NUMERIC,
        "Seller's earlier carrier handoffs observed at this time.",
        log=True,
    ),
    _f(
        "seller_hist_late_handoff_rate",
        HIST,
        NUMERIC,
        "Share of the seller's handoffs after the shipping limit (shrunk).",
    ),
    _f(
        "seller_hist_mean_handoff_days",
        HIST,
        NUMERIC,
        "Seller's mean days from purchase to handoff (shrunk).",
    ),
    _f(
        "category_hist_n_labeled",
        HIST,
        NUMERIC,
        "Answered reviews for this product category before handoff.",
        log=True,
    ),
    _f("category_hist_dissat_rate", HIST, NUMERIC, "Category Dissatisfied rate (shrunk)."),
    _f("category_hist_dissat_rate_90d", HIST, NUMERIC, "Category Dissatisfied rate, last 90 days (shrunk)."),
    _f("state_hist_dissat_rate", HIST, NUMERIC, "Destination-state Dissatisfied rate (shrunk)."),
    _f(
        "state_hist_dissat_rate_90d",
        HIST,
        NUMERIC,
        "Destination-state Dissatisfied rate, last 90 days (shrunk).",
    ),
    _f(
        "state_hist_late_delivery_rate_90d",
        HIST,
        NUMERIC,
        "Destination-state late-delivery rate, last 90 days (shrunk).",
    ),
    _f(
        "customer_prior_orders",
        HIST,
        NUMERIC,
        "Earlier orders by the same customer (customer_unique_id).",
        log=True,
    ),
]

FEATURE_NAMES: list[str] = [f.name for f in FEATURES]
_BY_NAME = {f.name: f for f in FEATURES}

NUMERIC_COLUMNS = [f.name for f in FEATURES if f.kind == NUMERIC]
BINARY_COLUMNS = [f.name for f in FEATURES if f.kind == BINARY]
CATEGORICAL_COLUMNS = [f.name for f in FEATURES if f.kind == CATEGORICAL]
LOG_COLUMNS = [f.name for f in FEATURES if f.log]
HISTORY_COLUMNS = [f.name for f in FEATURES if f.group == HIST]

META_COLUMNS = [
    "meta_order_key",
    "meta_customer_key",
    "meta_seller_key",
    "meta_purchase_date",
    "meta_label_date",
    "meta_split",
]
TARGET_COLUMNS = ["y_class", "y_label", "y_review_score"]

# Columns that must NEVER be used as model inputs (known only after handoff).
LEAKY_SOURCE_COLUMNS = [
    "order_delivered_customer_date",
    "order_status",
    "review_score",
    "review_creation_date",
    "review_answer_timestamp",
    "review_comment_title",
    "review_comment_message",
]


def get_spec(name: str) -> FeatureSpec:
    """Return the :class:`FeatureSpec` for ``name`` (KeyError if undocumented)."""
    return _BY_NAME[name]


def data_dictionary_markdown() -> str:
    """Render the feature registry as a Markdown data dictionary."""
    lines = [
        "# Data dictionary",
        "",
        "_Auto-generated from `src/olist_pipeline/registry.py`. Do not edit by hand._",
        "",
        "All features are available at **carrier handoff**. `meta_*` and `y_*` columns are never features.",
        "",
    ]
    groups: dict[str, list[FeatureSpec]] = {}
    for spec in FEATURES:
        groups.setdefault(spec.group, []).append(spec)
    for group, specs in groups.items():
        lines += [
            f"## {group}",
            "",
            "| Feature | Type | Log1p in model-ready | Description |",
            "|---|---|---|---|",
        ]
        for s in specs:
            lines.append(f"| `{s.name}` | {s.kind} | {'yes' if s.log else 'no'} | {s.description} |")
        lines.append("")
    lines += [
        "## Identifiers and targets (not features)",
        "",
        "| Column | Description |",
        "|---|---|",
        "| `meta_order_key` | Keyed-hash pseudonym of the order id. |",
        "| `meta_customer_key` | Keyed-hash pseudonym of `customer_unique_id` (use for grouped CV). |",
        "| `meta_seller_key` | Keyed-hash pseudonym of the main (highest-priced item) seller. |",
        "| `meta_purchase_date` | Purchase date (day resolution). |",
        "| `meta_label_date` | Day the review (label) was answered. Use it for an embargo: a model "
        "trained at date D may only use labels with `meta_label_date` < D. **Never a feature.** |",
        "| `meta_split` | `train`, `val` or `test` (chronological split on purchase date). |",
        "| `y_class` | Target: 0 = Dissatisfied (score 1-2), 1 = Neutral (3), 2 = Satisfied (4-5). |",
        "| `y_label` | Text version of `y_class`. |",
        "| `y_review_score` | Raw 1-5 review score, for ordinal/regression experiments. "
        "**Never a feature.** |",
        "",
    ]
    return "\n".join(lines)
