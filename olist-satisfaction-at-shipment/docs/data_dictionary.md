# Data dictionary

_Auto-generated from `src/olist_pipeline/registry.py`. Do not edit by hand._

All features are available at **carrier handoff**. `meta_*` and `y_*` columns are never features.

## Time and logistics

| Feature | Type | Log1p in model-ready | Description |
|---|---|---|---|
| `purchase_hour` | numeric | no | Hour of day of the purchase (0-23). |
| `purchase_dow` | numeric | no | Day of week of the purchase (Monday = 0). |
| `purchase_month` | numeric | no | Calendar month of the purchase (1-12), for seasonality. |
| `is_weekend` | binary | no | Purchased on a Saturday or Sunday. |
| `is_black_friday_week` | binary | no | Purchased in the Black Friday week (20-27 Nov). |
| `promised_days` | numeric | no | Days between purchase and the estimated delivery date shown to the customer. |
| `shipping_limit_slack_days` | numeric | no | Days the seller has between purchase and the shipping limit date. |
| `approval_lag_hours` | numeric | yes | Hours from purchase to payment approval. NaN if approval is missing or recorded after handoff. |
| `approval_known_at_handoff` | binary | no | Approval timestamp exists and is not later than the carrier handoff. |
| `handoff_days` | numeric | yes | Days from purchase to carrier handoff (clipped at 0). |
| `handoff_before_purchase` | binary | no | Data-quality flag: handoff timestamp precedes purchase (impossible; value clipped). |
| `days_left_after_handoff` | numeric | no | Days between carrier handoff and the promised date (negative = already overdue). |
| `handoff_vs_limit_days` | numeric | no | Handoff minus the latest item shipping limit, in days (positive = seller late). |
| `seller_late_handoff` | binary | no | Carrier handoff happened after the shipping limit date. |

## Geography

| Feature | Type | Log1p in model-ready | Description |
|---|---|---|---|
| `distance_km` | numeric | yes | Great-circle distance between seller and customer zip-prefix centroids. |
| `same_state` | binary | no | Seller and customer are in the same state. |
| `same_region` | binary | no | Seller and customer are in the same macro-region. |
| `customer_state` | categorical | no | Customer state (UF). Sensitive proxy: audit before use. |
| `seller_state` | categorical | no | State of the main seller. Sensitive proxy: audit before use. |
| `customer_region` | categorical | no | Customer macro-region. Sensitive proxy. |
| `seller_region` | categorical | no | Seller macro-region. Sensitive proxy. |

## Price and payment

| Feature | Type | Log1p in model-ready | Description |
|---|---|---|---|
| `n_items` | numeric | yes | Number of items in the order. |
| `n_distinct_products` | numeric | yes | Number of distinct products in the order. |
| `n_sellers` | numeric | no | Number of distinct sellers in the order. |
| `multi_seller` | binary | no | Order fulfilled by more than one seller. |
| `total_price` | numeric | yes | Sum of item prices (BRL). |
| `total_freight` | numeric | yes | Sum of freight charges (BRL). |
| `freight_ratio` | numeric | no | Total freight divided by total item price. |
| `max_item_price` | numeric | yes | Highest single item price (BRL). |
| `mean_item_price` | numeric | yes | Average item price (BRL). |
| `payment_total` | numeric | yes | Sum of all payment records (BRL). |
| `payment_gap` | numeric | no | Payment total minus (items + freight): vouchers/discounts show as negative. |
| `max_installments` | numeric | no | Largest number of installments used. |
| `n_payment_records` | numeric | no | Number of payment records for the order. |
| `uses_voucher` | binary | no | At least one voucher payment. |
| `uses_multiple_payment_types` | binary | no | More than one payment type used. |
| `payment_type_main` | categorical | no | Payment type with the largest value. |

## Product

| Feature | Type | Log1p in model-ready | Description |
|---|---|---|---|
| `product_category` | categorical | no | English category of the most expensive item. |
| `n_categories` | numeric | no | Number of distinct categories in the order. |
| `total_weight_g` | numeric | yes | Sum of product weights (grams). |
| `total_volume_cm3` | numeric | yes | Sum of product volumes (cm3). |
| `photos_mean` | numeric | no | Average number of product photos. |
| `name_length_mean` | numeric | no | Average product-name length (characters). |
| `description_length_mean` | numeric | no | Average product-description length (characters). |
| `product_info_missing` | binary | no | Any item lacks catalogue information. |

## Historical (as-of) behaviour

| Feature | Type | Log1p in model-ready | Description |
|---|---|---|---|
| `platform_hist_dissat_rate` | numeric | no | Platform-wide share of Dissatisfied among reviews answered before this handoff. |
| `platform_hist_dissat_rate_30d` | numeric | no | Same, restricted to reviews answered in the 30 days before this handoff. |
| `platform_hist_late_delivery_rate_30d` | numeric | no | Share of orders delivered late among deliveries in the previous 30 days. |
| `seller_hist_n_labeled` | numeric | yes | Reviews of the seller's earlier orders already answered at handoff. |
| `seller_hist_dissat_rate` | numeric | no | Seller's Dissatisfied rate on those reviews (shrunk toward the platform rate). |
| `seller_hist_mean_score` | numeric | no | Seller's mean review score on those reviews (shrunk). |
| `seller_hist_n_labeled_90d` | numeric | yes | Same count, last 90 days only. |
| `seller_hist_dissat_rate_90d` | numeric | no | Seller's Dissatisfied rate over the last 90 days (shrunk). |
| `seller_hist_n_delivered` | numeric | yes | Seller's orders already delivered at handoff. |
| `seller_hist_late_delivery_rate` | numeric | no | Share of the seller's delivered orders that arrived late (shrunk). |
| `seller_hist_late_delivery_rate_90d` | numeric | no | Same, last 90 days (shrunk). |
| `seller_hist_n_handoffs` | numeric | yes | Seller's earlier carrier handoffs observed at this time. |
| `seller_hist_late_handoff_rate` | numeric | no | Share of the seller's handoffs after the shipping limit (shrunk). |
| `seller_hist_mean_handoff_days` | numeric | no | Seller's mean days from purchase to handoff (shrunk). |
| `category_hist_n_labeled` | numeric | yes | Answered reviews for this product category before handoff. |
| `category_hist_dissat_rate` | numeric | no | Category Dissatisfied rate (shrunk). |
| `category_hist_dissat_rate_90d` | numeric | no | Category Dissatisfied rate, last 90 days (shrunk). |
| `state_hist_dissat_rate` | numeric | no | Destination-state Dissatisfied rate (shrunk). |
| `state_hist_dissat_rate_90d` | numeric | no | Destination-state Dissatisfied rate, last 90 days (shrunk). |
| `state_hist_late_delivery_rate_90d` | numeric | no | Destination-state late-delivery rate, last 90 days (shrunk). |
| `customer_prior_orders` | numeric | yes | Earlier orders by the same customer (customer_unique_id). |

## Identifiers and targets (not features)

| Column | Description |
|---|---|
| `meta_order_key` | Keyed-hash pseudonym of the order id. |
| `meta_customer_key` | Keyed-hash pseudonym of `customer_unique_id` (use for grouped CV). |
| `meta_seller_key` | Keyed-hash pseudonym of the main (highest-priced item) seller. |
| `meta_purchase_date` | Purchase date (day resolution). |
| `meta_label_date` | Day the review (label) was answered. Use it for an embargo: a model trained at date D may only use labels with `meta_label_date` < D. **Never a feature.** |
| `meta_split` | `train`, `val` or `test` (chronological split on purchase date). |
| `y_class` | Target: 0 = Dissatisfied (score 1-2), 1 = Neutral (3), 2 = Satisfied (4-5). |
| `y_label` | Text version of `y_class`. |
| `y_review_score` | Raw 1-5 review score, for ordinal/regression experiments. **Never a feature.** |
