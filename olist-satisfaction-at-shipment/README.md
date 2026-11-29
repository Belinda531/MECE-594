# Predicting Customer Satisfaction at Shipment: Data Pipeline (Olist)

A leakage-safe, privacy-aware data pipeline that turns the raw Olist Brazilian e-commerce tables into
model-ready datasets for predicting, **at the moment an order is handed to the carrier**, whether the customer
will end up **Dissatisfied**, **Neutral** or **Satisfied**.

This repository is the **Person 1** deliverable (data preparation and feature engineering). Teammates build
the baseline models, the advanced models and the business risk/ROI analysis on top of the files it produces.

---

## 1. Project overview

| | |
|---|---|
| **Business question** | Which orders are likely to end in an unhappy review, early enough for Olist to intervene (message the customer, revise the promise date, prioritise handling)? |
| **Prediction checkpoint** | Carrier handoff (`order_delivered_carrier_date`). Only information known at that moment may be used. |
| **Target** | 3 classes from the first review score: `0` Dissatisfied (1-2), `1` Neutral (3), `2` Satisfied (4-5). |
| **Cohort** | 96,702 orders that have a carrier handoff and a first review answered no earlier than the handoff. Matches the team EDA exactly. |
| **Split** | Chronological on purchase date: train 2017-01 to 2018-05, validation 2018-06, test 2018-07 to 2018-08. |
| **Output** | 66 documented features per order, in two views (readable and model-ready), plus fitted preprocessor and reports. |

### Results at a glance

| Split | Orders | Dissatisfied | Neutral | Satisfied |
|---|---:|---:|---:|---:|
| Train | 77,815 | 10,955 (14.08%) | 6,697 (8.61%) | 60,163 (77.32%) |
| Validation | 6,113 | 638 (10.44%) | 412 (6.74%) | 5,063 (82.82%) |
| Test | 12,503 | 1,220 (9.76%) | 875 (7.00%) | 10,408 (83.24%) |

> **Heads-up for modellers:** the Dissatisfied share *falls* over time (14.1% train, 9.8% test), so expect
> distribution shift. Always compare against the majority-class baseline (about 83% accuracy on test) and
> report macro-F1 and per-class recall, not accuracy alone.

---

## 2. Repository structure

```
olist-satisfaction-at-shipment/
├── README.md                     <- you are here
├── pyproject.toml                <- package metadata, ruff + pytest config
├── requirements.txt              <- pinned-minimum dependencies
├── Makefile                      <- shortcuts: make setup | pipeline | test | check
├── config/
│   └── config.yaml               <- split dates, label cut-offs, privacy, preprocessing settings
├── src/olist_pipeline/
│   ├── config.py                 <- typed configuration (dataclasses + YAML overrides)
│   ├── io.py                     <- raw loading (never reads review text or city names)
│   ├── cleaning.py               <- duplicates, impossible values, geography, formatting
│   ├── features.py               <- static order-level features (known at handoff)
│   ├── history.py                <- as-of historical features (the leakage-critical module)
│   ├── registry.py               <- single source of truth: every feature, type, description
│   ├── split.py                  <- target, cohort selection, chronological split
│   ├── privacy.py                <- pseudonymisation, PII guards, k-anonymity audit
│   ├── preprocessing.py          <- impute / log / winsorise / scale / one-hot (train-only fit)
│   ├── validation.py             <- automated leakage, split, schema and PII checks
│   ├── pipeline.py               <- orchestration, writes data + reports
│   ├── loader.py                 <- one-line loaders for teammates
│   └── __main__.py               <- CLI: python -m olist_pipeline
├── tests/                        <- 44 tests on synthetic data (no raw files needed)
├── data/
│   ├── raw/                      <- put the Olist CSVs here (git-ignored)
│   └── processed/                <- pipeline output (git-ignored)
├── artifacts/                    <- fitted preprocessor + feature_columns.json
├── reports/                      <- data_quality_report.md (auto-generated)
├── docs/
│   ├── data_dictionary.md        <- auto-generated from the registry
│   ├── privacy_and_responsible_ai.md
│   ├── presentation_data_methodology.md
│   └── github_quality_review.md
└── .github/workflows/ci.yml      <- lint + format + tests on every push
```

---

## 3. Setup

**Requirements:** Python 3.10 or newer. Developed on Python 3.13 (pandas 3.0, scikit-learn 1.9) and verified
on pandas 2.3 with scikit-learn 1.6: the pipeline produces numerically identical output on both. CI also runs
Python 3.10 and 3.12.

```bash
git clone <your-repo-url> olist-satisfaction-at-shipment
cd olist-satisfaction-at-shipment

python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### Get the data

Download the [Olist Brazilian E-Commerce dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
and place these files in `data/raw/` (original names):

```
olist_orders_dataset.csv            olist_order_items_dataset.csv
olist_order_payments_dataset.csv    olist_order_reviews_dataset.csv
olist_customers_dataset.csv         olist_sellers_dataset.csv
olist_products_dataset.csv          product_category_name_translation.csv
olist_geolocation_dataset.csv       (or the same file gzipped, e.g. compressed_data.csv.gz)
```

The geolocation file is detected automatically by its header, so a renamed or gzipped copy works.
**Never commit raw or processed data** (`.gitignore` already excludes it).

### Set the hashing secret

Identifiers are replaced by keyed hashes. Choose a long random secret and keep it out of Git:

```bash
export OLIST_PIPELINE_SALT="$(python -c 'import secrets; print(secrets.token_hex(32))')"
```

Every teammate must use the **same** salt to get matching keys. Share it privately (not in the repo).
Without it the pipeline still runs but prints a warning and uses an insecure development salt.

---

## 4. Run the pipeline

```bash
python -m olist_pipeline                      # about 15 seconds on a laptop
python -m olist_pipeline --drop-sensitive-proxies   # model-ready matrices without location columns
python -m olist_pipeline --config my_config.yaml --raw-dir /path/to/csvs --out-dir /path/to/output
```

Run the checks any time:

```bash
make check        # ruff lint + format check + 44 tests (synthetic data, runs in seconds)
```

---

## 5. Data pipeline steps

```
raw CSVs ─► 1 load ─► 2 clean ─► 3 static features ─► 4 historical features ─► 5 cohort + target + split
                                                                                       │
 reports + artifacts ◄─ 8 checks ◄─ 7 preprocess (fit on TRAIN) ◄─ 6 privacy ◄────────┘
```

1. **Load** (`io.py`): explicit dtypes; zip prefixes kept as text; translation file read with `utf-8-sig`
   (it starts with a byte-order mark). Review text, `review_id` and city names are **never read**.
2. **Clean** (`cleaning.py`): rule-based only, nothing learned from the data. Actions are counted in
   `reports/data_quality_report.md`:

   | Table | Issue found | Treatment |
   |---|---|---|
   | reviews | 551 orders have more than one review | keep the earliest answer |
   | orders | 1,783 without a carrier date; 160 without approval | not eligible / missing flag |
   | orders | 166 handoffs before purchase; 1,359 approvals after handoff; 23 deliveries before handoff | flagged, not dropped (keeps the team cohort); values clipped or nulled in features |
   | products | 4 zero weights; 610 without category | set to NaN; category `unknown` |
   | payments | 3 `not_defined` types; 2 zero installments | `other`; set to 1 |
   | geolocation | 1,000,163 rows, many exact duplicates, 33 points outside Brazil | dedupe, bounding-box filter, **median centroid per zip prefix** (19,010 prefixes) |
3. **Static features** (`features.py`): one row per order from items, products, payments, customers,
   sellers and geography: promised days, handoff timing, seller/customer distance, freight ratio, etc.
4. **Historical features** (`history.py`): seller, category, destination-state and customer behaviour
   **as of the handoff time** (see section 7).
5. **Cohort, target and split** (`split.py`): eligible orders, 3-class target, chronological split.
   2016 orders (271) are excluded from the modelling tables but still count as past events for history.
6. **Privacy** (`privacy.py`): keyed-hash pseudonyms; raw ids, zip prefixes, coordinates and exact timestamps
   removed; PII guard and k-anonymity audit.
7. **Preprocess** (`preprocessing.py`): median imputation (+ missing indicators), `log1p` for skewed columns,
   winsorising at the 0.5% / 99.5% **training** quantiles, standardisation, one-hot with rare levels grouped.
   The only `fit` call is on the training split.
8. **Checks** (`validation.py`): schema, PII, split integrity, scaler fitted on train, history causality.
   The run fails loudly if any check fails.

---

## 6. How teammates load the data

After running the pipeline (or receiving `data/processed/` from Person 1):

```python
from olist_pipeline.loader import load_split

# Linear models, MLPs, SVMs, kNN: imputed + scaled + one-hot (153 numeric columns)
X_train, y_train, meta_train = load_split("train", view="model_ready")
X_val, y_val, meta_val = load_split("val", view="model_ready")

# Tree models (LightGBM, CatBoost, XGBoost): readable, unscaled, NaN allowed, categoricals as strings
X_train, y_train, meta_train = load_split("train", view="features")
```

Or read the Parquet files directly: `data/processed/{features,model_ready}_{train,val,test}.parquet`.

| Returned | Contents |
|---|---|
| `X` | Model inputs only. Never contains `meta_*` or `y_*` columns. |
| `y` | `0` Dissatisfied, `1` Neutral, `2` Satisfied. |
| `meta` | `meta_order_key`, `meta_customer_key`, `meta_seller_key`, `meta_purchase_date`, `meta_label_date`, `meta_split`, `y_label`, `y_review_score`. **Not for model input.** |

Other helpers: `load_feature_info()` (feature groups and types, class names) and `load_preprocessor()`
(the train-fitted `ColumnTransformer`, for scoring new orders).

Full column documentation: [`docs/data_dictionary.md`](docs/data_dictionary.md).

### Rules for downstream work

- **Use `val` for tuning and model selection. Touch `test` once, at the end.**
- For cross-validation inside train, use **time-ordered folds** (expanding window on `meta_purchase_date`);
  random K-fold mixes future and past. Use `meta_customer_key` to group repeat customers.
- **Never** use `y_review_score`, `meta_*` or `y_*` as features.
- Handle class imbalance with class weights or threshold tuning, fitted on train/val only. Do not resample
  before splitting.
- Don't refit the preprocessor on validation or test data. Use `load_preprocessor()` for new data.
- For a strict "train at date D" experiment, drop training rows with `meta_label_date >= D`
  (see Known limitations).

---

## 7. Responsible AI

### Data leakage prevention

| Risk | Safeguard |
|---|---|
| Using information from after the handoff | Features are limited to timestamps and attributes known at handoff. `order_delivered_customer_date`, review fields and final order status are excluded by design (`registry.LEAKY_SOURCE_COLUMNS`) and checked in every run. |
| Historical features peeking at the future | Each feature for order *i* uses only events **strictly before its handoff time**. A past review counts only from the moment it was *answered* (not when the order was bought), a past delivery only from its delivery time. An order can never see its own label. |
| Test labels reaching earlier rows | `check_history_causality` recomputes all 21 historical features with every event after 2018-07-01 deleted and requires identical values for 84,542 earlier orders. A unit test injects a look-ahead bug and confirms the check catches it. |
| Scalers, imputers, quantiles, category lists learned on all data | One `fit` call, on the training split. Tests prove that changing the test data changes no fitted parameter, and that a drifted test set is *not* re-centred. |
| Random splits mixing past and future | Chronological split by purchase date; disjointness and ordering are asserted. |
| Target encoding leakage | Not used. Seller/category information enters through the as-of history features instead. |
| Small-sample noise in rates | Rates are shrunk toward the platform rate with pseudo-count 20. |

### Privacy and sensitive attributes

- **Data minimisation:** review comments (free text can contain phone numbers or names), city names and
  `review_id` are never loaded. Raw ids, zip prefixes, coordinates and second-level timestamps are dropped
  before saving. `assert_no_pii` blocks forbidden column names.
- **Pseudonymisation:** order, customer and seller ids become 16-hex-character HMAC-SHA256 keys, namespaced per
  column. Same input and salt give the same key (joins and grouped CV still work); without the salt the keys
  cannot be reproduced.
- **Sensitive proxies:** state, region and distance can act as proxies for socio-economic status. They are
  listed in `config.yaml`, kept by default for their logistics signal, and can be excluded with
  `--drop-sensitive-proxies`. **Recommended:** report model performance and error rates by customer region.
- **k-anonymity audit** (reported on every run): a strict audit on (state, product category, purchase week)
  finds 35.6% of rows in groups smaller than 5; a coarser one on (region, category, month) finds 4.0%.
  Treat the processed files as **internal-use only** and do not publish them. The audit is a warning
  signal, not a guarantee.

Details: [`docs/privacy_and_responsible_ai.md`](docs/privacy_and_responsible_ai.md).

---

## 8. Features (66 in total)

| Group | Count | Examples |
|---|---:|---|
| Time and logistics | 14 | `promised_days`, `handoff_days`, `handoff_vs_limit_days`, `days_left_after_handoff`, `seller_late_handoff` |
| Geography | 7 | `distance_km`, `same_state`, `customer_state`, `customer_region` |
| Price and payment | 16 | `total_price`, `freight_ratio`, `max_installments`, `payment_type_main` |
| Product | 8 | `product_category`, `total_weight_g`, `total_volume_cm3`, `product_info_missing` |
| Historical (as-of) | 21 | `seller_hist_dissat_rate`, `seller_hist_late_delivery_rate_90d`, `category_hist_dissat_rate`, `platform_hist_dissat_rate_30d` |

Late delivery is the strongest driver of bad reviews but is **unknown at shipment**, so it cannot be an input.
The pipeline provides the best available proxies: the promised window, dispatch speed, distance and each
seller's historical late-delivery and late-handoff rates.

---

## 9. Known limitations and honest notes

- **Modest signal.** In a quick sanity check (histogram gradient boosting, defaults), the test ROC-AUC for
  the Dissatisfied class was 0.65 (PR-AUC 0.22 vs a 0.098 base rate), and no single feature exceeds
  AUC 0.58 (best: 0.573). That is what you would expect without knowing the delivery outcome, and it is **not** a sign of
  leakage. Do not expect high accuracy.
- **Historical features add little in that quick check** (ROC-AUC 0.645 with vs 0.633 without; PR-AUC 0.213 vs 0.214). Treat their
  value as an open question for the modelling team to test properly, not as a proven gain.
- **Distribution shift:** Dissatisfied share 14.1% (train), 10.4% (val), 9.8% (test).
- **Label maturity:** 3.5% of training labels were answered after 2018-05-31, and 39.6% of validation labels
  after 2018-06-30. This is fine for evaluation. For a strict "model trained at date D" simulation, filter on
  `meta_label_date`.
- **Cohort definition:** orders whose first review was answered *before* handoff are excluded (their label
  would already be known). The cohort includes 1,025 `shipped` and 65 `canceled` orders; `order_status` is
  intentionally not a feature.
- **Raw outliers remain in the `features` view** (e.g. `shipping_limit_slack_days` up to 1,056 days). They
  are winsorised in the `model_ready` view; tree models are unaffected.
- **Multi-seller orders (1.2%)** use the seller of the highest-priced item for seller features.
- **Privacy:** see the k-anonymity note above; location columns remain unless dropped.

---

## 10. Testing, code quality and reproducibility

```bash
pytest            # 44 tests: leakage, privacy, cleaning, split, preprocessing, end-to-end
ruff check .      # lint (pycodestyle, pyflakes, isort, naming, pyupgrade, bugbear, Google docstrings)
ruff format .     # formatting
```

- Tests run on a small synthetic Olist-shaped dataset, so they work without the raw files and in CI.
- The pipeline is deterministic: same raw data and salt give identical output (also across the pandas 2.3 /
  3.0 environments tested).
- The data dictionary and the data-quality report are **generated** by the pipeline, so they cannot drift
  from the code. Add a feature by adding one entry to `registry.py` and computing it in `features.py` or
  `history.py`; a test fails if a feature is undocumented.
- Review checklist before submission: [`docs/github_quality_review.md`](docs/github_quality_review.md).
- Slide content for the final presentation: [`docs/presentation_data_methodology.md`](docs/presentation_data_methodology.md).

---

## 11. Data source and licence

Data: *Brazilian E-Commerce Public Dataset by Olist* (Kaggle). Kaggle lists it under a non-commercial
Creative Commons licence (CC BY-NC-SA 4.0 at the time of writing); confirm the current terms on the dataset
page before redistributing anything derived from it. Add a `LICENSE` file for your own code before making the
repository public.

## 12. Team

| Role | Responsibility | Owner |
|---|---|---|
| Data preparation and feature engineering | This repository: cleaning, features, privacy, leakage safeguards | _name_ |
| Baseline machine learning | Logistic regression, tree baselines on the processed data | _name_ |
| Advanced machine learning | Boosting, tuning, explainability | _name_ |
| Business risk and ROI analysis | Cost of intervention vs unhappy-customer loss | _name_ |

_Fill in the owners before submission._
