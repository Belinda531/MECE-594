# Privacy and Responsible AI

This document records what the pipeline does to protect people in the data, what it deliberately does not
claim, and what the modelling team should do next.

## 1. What personal data is in the source?

The Olist dataset is already anonymised by the publisher (hashed ids, no names or addresses). It still
contains data that can matter:

| Source field | Risk | Handling |
|---|---|---|
| `review_comment_title`, `review_comment_message` | Free text; customers sometimes write names, phone numbers, order details | **Never loaded** (`io.py`). They also happen to be post-purchase information, so they are unusable as features anyway. |
| `customer_city`, `seller_city`, `geolocation_city` | Quasi-identifier | **Never loaded.** |
| `customer_zip_code_prefix`, `seller_zip_code_prefix`, coordinates | Quasi-identifier (5-digit prefix) | Used **only inside the pipeline** to compute `distance_km`; dropped before saving. |
| `order_id`, `customer_id`, `customer_unique_id`, `seller_id`, `product_id`, `review_id` | Linkable identifiers | Replaced by keyed hashes (order, customer, seller) or dropped (rest). |
| Exact timestamps | Linkable with outside knowledge | Reduced to dates (`meta_purchase_date`, `meta_label_date`) plus derived hour/day-of-week. |

## 2. Pseudonymisation

`privacy.pseudonymize` uses **HMAC-SHA256** with a secret salt from the environment variable
`OLIST_PIPELINE_SALT`, a per-column namespace and 16 hex characters of output.

- Deterministic: the same id gives the same key, so joins, grouped cross-validation and seller-level
  analysis still work.
- Keyed: without the salt the mapping cannot be recomputed, so a leaked output file cannot be linked back to
  the original ids by hashing guesses.
- Namespaced: an order id and a customer id with the same text do not produce the same key.
- If the salt is missing, the pipeline logs a warning and uses an **insecure development salt**. Never share
  data produced that way.
- Salt rotation: re-run the pipeline with a new salt. Old and new keys will not match.

## 3. Guards that fail the run

- `assert_no_pii` rejects any output column whose name matches an identifier, zip, city, comment or
  coordinate pattern.
- `check_output_schema` requires the exact published column set and valid class labels.
- Unit tests assert that planted markers (`RAW_ORDER`, `secret message`, a phone number) never appear in any
  output file.

## 4. Re-identification risk audit (k-anonymity)

Every run reports how many rows sit in small groups of quasi-identifiers:

| Quasi-identifiers | Smallest group | Rows in groups smaller than 5 |
|---|---:|---:|
| customer state, product category, purchase week | 1 | 35.6% |
| customer region, product category, purchase month | 1 | 4.0% |

**Interpretation.** An attacker who already knows a person's state, the product category and the purchase
week could single out a third of the rows. The risk is limited (the ids are hashed, no text or exact address
is kept, and the source is a public, already anonymised dataset), but it is not zero.
**Therefore the processed files are for internal team use only and must not be published or committed.**
If the data ever needs to be shared more widely, coarsen `meta_purchase_date` to month and `customer_state`
to region first. The audit is a warning signal, not a certification.

## 5. Sensitive attributes and fairness

The dataset has no protected attributes (no gender, age, ethnicity). But **location can be a proxy for
socio-economic status**, and delivery performance differs strongly by region. The columns
`customer_state`, `customer_region`, `seller_state`, `seller_region` and `distance_km` are therefore listed as
sensitive proxies in `config/config.yaml`.

Recommendations for the modelling team:

1. Train once with and once without these columns (`--drop-sensitive-proxies`) and report the difference.
2. Report recall for Dissatisfied, false-positive rate and calibration **by customer region**.
3. Consider what the intervention would be. A model that flags remote regions more often must not lead to
   those customers receiving worse service, only to better-targeted help.
4. Treat `seller_hist_*` features with care: they score sellers on past outcomes, which can penalise small
   sellers with few orders. Rates are shrunk toward the platform average to reduce that effect.

## 6. Data leakage controls (summary)

Leakage is both a validity problem and a responsible-AI problem: a model that looks better than it is
misleads decision-makers. See the README for the full table. The key mechanisms:

1. **Checkpoint discipline.** Only information available at carrier handoff is used; banned sources are
   listed in code and asserted.
2. **As-of history.** Each historical feature uses events strictly before the order's handoff time, stamped
   by *when they became known* (review answer time, delivery time, handoff time).
3. **Train-only fitting.** Every learned statistic is fitted on the training split.
4. **Chronological split** with asserted ordering and disjointness.
5. **Proof by test.** A causality check removes all future events and requires identical features; another
   test injects a look-ahead bug and confirms the check fails.

## 7. Known residual risks

- **Label maturity:** a small share of training labels arrive after the training window ends
  (`meta_label_date` lets you apply an embargo).
- **Drift:** the unhappy-customer share declines over time (14.1% to 9.8%). Monitor before any deployment.
- **Cohort bias:** only customers who left a review are in the data. Non-responders may differ.
- **Review score as ground truth:** a low score may reflect the product or the platform, not shipping.
- **Single-seller attribution** for multi-seller orders (1.2% of orders).
