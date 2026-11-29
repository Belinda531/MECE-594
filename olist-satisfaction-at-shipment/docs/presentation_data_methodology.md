# Presentation content: "Data and Methodology"

Six slides, about 6 to 7 minutes. Each slide has the on-slide text (kept short), a suggested visual, and
speaker notes. All numbers come from `reports/data_quality_report.md` (re-run the pipeline to refresh them).

| # | Slide title (the takeaway) | Time |
|---|---|---|
| 1 | One order, one prediction moment: carrier handoff | 1:00 |
| 2 | From 1M messy rows to a clean order table | 1:15 |
| 3 | 66 features, all known at handoff | 1:15 |
| 4 | History without hindsight: as-of features | 1:15 |
| 5 | Privacy and leakage safeguards, enforced by code | 1:15 |
| 6 | What the data can and cannot tell us | 0:45 |

---

## Slide 1: One order, one prediction moment: carrier handoff

**On the slide**
- Source: Olist Brazilian e-commerce, 9 tables, Sep 2016 to Oct 2018
- Task: predict Dissatisfied / Neutral / Satisfied **when the seller hands the parcel to the carrier**
- Target from the first review score: 1-2 Dissatisfied, 3 Neutral, 4-5 Satisfied
- Cohort: **96,702 orders** with a handoff time and a review answered after it
- Chronological split: train 77,815 | validation 6,113 | test 12,503

**Visual:** a left-to-right timeline of one order's life (Purchase, Approval, **Carrier handoff = prediction
point**, Delivery, Review). Shade everything before handoff green ("we may use this") and everything after red
("we may not"). Below it, a funnel:

```
99,441 orders
  -> 97,658  have a carrier handoff date
  -> 96,927  have a review
  -> 96,702  review answered on/after handoff   (the cohort)
  -> 96,431  purchased 2017-01 to 2018-08       (modelling tables)
```

**Speaker notes**
"The question is: at the moment the parcel leaves the seller, can we tell which customers will be unhappy?
That moment is our prediction point, and it drives every decision in the data pipeline: anything that happens
later, like the delivery date or the review itself, is off limits as an input. We started from nine Olist
tables and ended with 96,702 eligible orders. We dropped orders that never shipped, orders without a review,
and orders whose review arrived before the handoff, because for those the answer was already known. The
split is by date, so the model is always tested on orders that come after the ones it learned from."

---

## Slide 2: From 1M messy rows to a clean order table

**On the slide**
- **Duplicates:** 551 orders with repeat reviews, keep the first answer; 280,009 duplicate geo points removed
- **Impossible values:** 33 coordinates outside Brazil; 4 zero weights; 166 handoffs dated before purchase
- **Missing:** 1,783 orders without carrier date; 610 products without category; 160 without approval
- **Formatting:** category names translated to English; zip codes kept as text; hidden BOM in the translation file
- **Rule:** cleaning is rule-based; nothing is learned from the data at this stage

**Visual:** a "before to after" table with one row per table (reviews, orders, products, payments,
geolocation), columns *Issue*, *Count*, *Treatment*. Optional small bar: geolocation rows 1,000,163 to
19,010 zip centroids.

**Speaker notes**
"Cleaning is deliberately boring and fully counted. The geolocation file shows why: a million rows, hundreds of
thousands of exact duplicates, and a few points in other continents. We reduced it to one median coordinate
per zip prefix so that distances are stable. Where timestamps contradict each other, for example a handoff
before purchase, we flag the order instead of deleting it, which keeps our cohort identical to the EDA
and lets models see the flag. Importantly, none of these rules learn from the data, so they cannot leak
information between train and test. Anything that learns, like medians or scalers, comes later and is fitted
on the training set only."

---

## Slide 3: 66 features, all known at handoff

**On the slide**
- **Time and logistics (14):** promised days, days to handoff, handoff vs seller's shipping limit, days left
- **Geography (7):** seller-customer distance, same state / region
- **Price and payment (16):** total price, freight ratio, installments, payment type
- **Product (8):** category, weight, volume, catalogue completeness
- **History (21):** seller, category, state and customer behaviour, computed as-of handoff
- Skewed values: log transform; outliers: clipped at training 0.5% / 99.5% quantiles

**Visual:** a five-block "feature wheel" or horizontal stacked bar (14 / 7 / 16 / 8 / 21), each block with its
two or three best examples. Add a callout: *"Late delivery drives bad reviews but is unknown at shipment, so
we model its risk: promised window, dispatch speed, distance, seller's past lateness."*

**Speaker notes**
"Every feature is documented in one registry file, so the data dictionary is generated rather than hand-written.
The design question for each feature was: do we know this at handoff? For example, we know how many days
the customer was promised, how quickly the seller dispatched, and whether they missed their own shipping
deadline. We do not know whether the parcel will arrive late, even though that is the strongest driver of bad
reviews, so we give the model proxies for it. Two views are produced: a readable one for tree models, and a
scaled, one-hot encoded one for linear models and neural networks."

---

## Slide 4: History without hindsight: as-of features

**On the slide**
- Seller / category / state / customer track records: rates, counts, 90-day trends
- **Rule:** use only events **strictly before this order's handoff**
- A past review counts from the moment it was **answered**, not from the purchase date
- Small samples shrunk toward the platform average (pseudo-count 20)
- **Proof:** delete all events after 2018-07-01, features of 84,542 earlier orders do not change

**Visual (the key one):** a timeline with three orders from the same seller.

```
time ───────────────────────────────────────────────────────────►
Order A:  bought ── handoff ───────── delivered ── review answered ●
Order B:  bought ── handoff(*) ...                                      (*) predicting B here
Order C:  bought ──────────────── handoff ──────────── review answered ●

At B's handoff:  A's review already answered  -> USED
                 C's review not yet answered  -> NOT USED  (even if C was bought earlier)
```

**Speaker notes**
"This is the part most projects get wrong. If you compute a seller's average rating over all orders bought
before this one, you may be including reviews that had not been written yet at the moment we need to make
the prediction. That is leakage, and it makes a model look better than it will ever be in real life. We stamp
every historical event with the time it became known: a review when it was answered, a delivery when it
arrived, a handoff when it happened, and only count events strictly earlier than the order's handoff.
To prove it, we delete every event after the test period starts and check that features for earlier orders are
identical. We also wrote a test that injects a look-ahead bug and confirmed our check catches it."

---

## Slide 5: Privacy and leakage safeguards, enforced by code

**On the slide**

| Privacy | Leakage |
|---|---|
| Review text, city names never loaded | Only handoff-time information used |
| Ids replaced by keyed hashes (HMAC-SHA256) | Chronological split, order asserted |
| Zip, coordinates, exact times removed | All scalers/imputers/quantiles fitted on train only |
| PII guard fails the run | As-of history, causality-checked |
| Location flagged as sensitive proxy | 44 automated tests + 4 run-time checks |

**Visual:** a two-column "shield" graphic or a checklist with green ticks, plus a small pipeline diagram showing
where each check sits:

```
load ─► clean ─► features ─► history ─► cohort+split ─► pseudonymise ─► fit on TRAIN ─► checks ─► save
                              [causality]   [disjoint]    [no-PII guard]    [train-only]   [schema]
```

**Speaker notes**
"We treat privacy and leakage as engineering problems, not promises. Free-text reviews can contain phone
numbers, so the code never reads them. Identifiers are replaced by keyed hashes, so the same order keeps the
same key across files but cannot be reversed without our secret. A guard stops the pipeline if a column
that looks like an identifier ever reaches the output. On the leakage side, the scaler, the imputer and the
clipping thresholds are fitted on the training set only, and we have tests showing that changing the test
data does not change any fitted number. We also audit re-identification risk, and we are open about the
result: a strict audit finds a third of rows in small groups, so the processed files are for internal use
only, and location columns are flagged as potential proxies for socio-economic status, with an option to
drop them."

---

## Slide 6: What the data can and cannot tell us

**On the slide**
- Dissatisfied share **falls over time**: 14.1% train, 10.4% validation, 9.8% test
- Majority-class baseline already reaches **83%** test accuracy: judge models on macro-F1 and recall
- No single feature exceeds AUC 0.58; a quick boosted model reaches test ROC-AUC **0.65** for Dissatisfied
- Historical features: only a small gain in that quick check (ROC-AUC 0.645 vs 0.633, PR-AUC unchanged), to be tested properly
- 3.5% of training labels arrive after the training window: use `meta_label_date` for strict simulations

**Visual:** a grouped bar chart of class shares by split (Dissatisfied / Neutral / Satisfied across
Train / Val / Test), with the 83% majority baseline marked on the test bar. A small side box: "Next: baselines
and boosting on `data/processed`, evaluate by region."

**Speaker notes**
"We want to be honest about what this data can do. At shipment time we cannot see whether the parcel will be
late, so the signal is modest: a quick gradient-boosting check gets about 0.65 ROC-AUC for unhappy customers,
and no single feature is strongly predictive, which is also reassuring because it means we are not leaking
the answer. The unhappy share is falling over time, so a model trained on 2017 faces an easier-to-please
2018, and a naive accuracy number would look great just by predicting 'satisfied' every time. That is why the
team will evaluate on macro-F1 and per-class recall, by region. The processed data, loaders and documentation
are ready for the modelling team."

---

## Likely questions (prepare short answers)

1. **Why not use the actual delivery date? It is the best predictor.** Because it is unknown at shipment.
   The business value is acting *before* delivery. We can report a post-delivery model as an upper bound.
2. **Why include Neutral (3) as its own class?** It matches the team EDA; it can be merged with Dissatisfied
   by changing two numbers in `config.yaml`.
3. **Why a time-based split instead of random?** The model will predict the future from the past; a random
   split would let it learn from orders that happened after the ones it is tested on.
4. **How do you know history features are not leaking?** The causality check, the perturbation test, and a
   deliberately broken version that the check rejects.
5. **Is the data anonymous?** Pseudonymised, not anonymous: see the k-anonymity audit. Internal use only.
6. **Why does the unhappy share change over time?** Not established from this data; candidate causes are
   platform maturity, seasonality and review behaviour. Flag it as a monitoring item.

## Optional backup slide: data dictionary snapshot

Show 8 to 10 rows from `docs/data_dictionary.md` (feature, group, description) to answer "what exactly is in the
model?" without opening the repository.
