[README.md](https://github.com/user-attachments/files/35838415/README.md)
# Predicting Customer Satisfaction at Carrier Handoff (Olist)

**MEC E 594 — Applied Machine Learning for Engineers | Group 3 | Fall 2026**

This project uses the Brazilian Olist e-commerce dataset to predict an order's eventual review class at the moment it is handed to the carrier. We compare conventional and gradient-boosted classifiers, investigate feature importance and customer history, and evaluate a separate fixed-budget strategy for prioritizing potentially dissatisfied customers for outreach.

- [Model Card](olist-satisfaction-at-shipment/MODEL_CARD.md): preferred classifier, evaluation, intended use and limitations.
- [Modelling and reproduction instructions](olist-satisfaction-at-shipment/person3/README.md): installation, cohort assembly, training, evaluation and interpretation.
- [Technical architecture and next steps](olist-satisfaction-at-shipment/person3/ARCHITECTURE_AND_NEXT_STEPS.md): modelling workflow and deployment considerations for the shared architecture document.
- [Final model comparison](olist-satisfaction-at-shipment/person3/results/evaluation/comparison.csv): aggregate metrics for the 14 evaluated configurations.
- [Business impact and outreach analysis](olist-satisfaction-at-shipment/person4/README.md): contact capacity, financial evaluation and operational recommendations.
- [Business impact and ROI](olist-satisfaction-at-shipment/person4/BUSINESS_IMPACT_AND_ROI.md): financial scenarios, sensitivity and break-even analysis.
- [Responsible business use](olist-satisfaction-at-shipment/person4/RESPONSIBLE_BUSINESS_USE.md): operational safeguards, human oversight and intervention limitations.
- [Integrated system architecture and next steps](olist-satisfaction-at-shipment/person4/ARCHITECTURE_AND_NEXT_STEPS.md): proposed end-to-end workflow, deployment architecture and implementation roadmap.

## 1. Project overview and final evaluation protocol

| Item | Description |
|---|---|
| Business question | Can we identify orders at risk of an unhappy review early enough to prioritize proactive customer support? |
| Prediction checkpoint | Carrier handoff (`order_delivered_carrier_date`), not delivery or review submission. |
| Target | One order, three classes: `0` Dissatisfied (1–2 stars), `1` Neutral (3 stars), `2` Satisfied (4–5 stars). Select the earliest answered review first and require its answer to occur strictly after handoff. |
| Data source | [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce). |
| Final split | Chronological by carrier handoff in São Paulo local time; inclusive starts, exclusive ends. Training and validation labels must be available before their respective freeze dates. |
| Predictors | 56 common fields; six additional customer-history features are evaluated separately on matched populations. |
| Primary objective | Multiclass classification, evaluated using macro-F1 and class-specific metrics. |
| Operational objective | Rank potentially dissatisfied orders and assess targeting precision, recall and lift under a 10% contact budget. |

### Final modelling populations

| Split (handoff period) | Orders | Dissatisfied | Neutral | Satisfied | Label availability |
|---|---:|---:|---:|---:|---|
| Training (Jan 2017–May 2018) | 75,070 | 10,527 | 6,424 | 58,119 | Before 1 June 2018 |
| Validation (June 2018) | 4,107 | 395 | 269 | 3,443 | Before 1 July 2018 |
| Historical holdout (July–Aug 2018) | 12,917 | 1,280 | 909 | 10,728 | Eventual eligible review |
| Total | 92,094 | 12,202 | 7,602 | 72,290 | Split-specific eligibility |

The final protocol uses a zero-day maturation gap. Of 6,027 otherwise eligible June handoffs, 4,107 (68.14%) had an eligible answer before the selection cutoff. Late answers were not used to select models. Earlier feasibility work had already examined July–August; the frozen historical holdout is therefore not a completely untouched independent test set. Model roles were fixed before the final historical scoring and the checkpoints were not refitted using June labels. The [frozen protocol](olist-satisfaction-at-shipment/person3/src/olist_person3/config/protocol.json) and [Model Card](olist-satisfaction-at-shipment/MODEL_CARD.md) document the population and feature definitions.

### Relationship to the original data pipeline

The upstream `olist_pipeline` package prepares the original release. Its initial EDA cohort contains 96,702 orders; its original purchase-date split comprises 77,815 training, 6,113 validation and 12,503 test orders (96,431 total), with 66 candidate predictors. The remaining 271 orders from 2016 serve as historical events. Those counts and the original reports describe the upstream release, **not the final benchmark**.

The separate `olist_person3` package consumes the authoritative team release and matching raw inputs, reconstructs corrected event ledgers, enforces the final handoff-based split and label cutoffs, excludes invalid chronology and unresolved local timestamps, and applies the common predictor registry. The original preprocessing package and reports are preserved; running `olist_pipeline` alone does not reproduce the final modelling populations.

## 2. Results at a glance

Six conventional baseline configurations were compared with balanced and unweighted CatBoost, LightGBM and XGBoost variants. Development used 30 seeded Optuna trials followed by fixed-parameter round comparisons and matched customer-history experiments. The final historical evaluation includes the 12 initial configurations and two selected refinements.

| Frozen role | Model | June macro-F1 | Historical macro-F1 | Historical dissatisfied AP | Dissatisfied identified / 1,292 flagged |
|---|---|---:|---:|---:|---:|
| Primary classifier | Balanced LightGBM, 500 rounds | 0.3990 | 0.3934 | 0.1995 | 303 |
| Risk ranking | Balanced LightGBM, 118 rounds | 0.3927 | 0.3853 | 0.2153 | 332 |
| Fixed-budget outreach | Unweighted CatBoost, 118 rounds | 0.3472 | 0.3461 | 0.2230 | 341 |
| Conventional baseline | Weighted logistic regression with customer history | 0.3842 | 0.3761 | 0.1893 | 305 |
| Outreach comparator | Unweighted depth-4 decision tree | 0.3423 | 0.3522 | 0.1800 | 310 |

![June validation and historical macro-F1 for the 14 evaluated models](olist-satisfaction-at-shipment/person3/results/evaluation/model_comparison.png)

The primary classifier improves historical macro-F1 over the strongest evaluated conventional baseline, but neutral recall remains only 12.65%. A majority-class prediction achieves 83.05% historical accuracy, so accuracy alone is misleading. The primary classifier achieves 68.65% accuracy and 0.4123 balanced accuracy. Detailed per-class results, calibration, regional support, TreeSHAP and feature ablation are in the [Model Card](olist-satisfaction-at-shipment/MODEL_CARD.md).

The separate CatBoost outreach model flags 1,292 of 12,917 historical orders and identifies 341 of the 1,280 dissatisfied orders: 26.39% contact precision, 26.64% contact recall and 2.66× lift over random targeting. These are retrospective targeting results, not evidence that outreach prevents dissatisfaction. Any ROI calculation requires separate, explicit intervention-effectiveness and cost assumptions.

### Business impact and operational evaluation

The business analysis extends the frozen CatBoost outreach results to seven contact capacities, compares model-guided outreach with random targeting, and evaluates potential financial performance under illustrative business assumptions.

| Business metric | Result |
|---|---:|
| Primary contact budget | 10% |
| Expected dissatisfied orders identified through random targeting | 128.03 |
| Additional dissatisfied orders identified through model-guided targeting | Approximately 213 |
| Assumed cost per contact | R$5 |
| Assumed intervention effectiveness | 30% |
| Assumed value per successful intervention | R$100 |
| Total variable outreach cost | R$6,460 |
| Expected financial benefit | R$10,230 |
| Expected net benefit | R$3,770 |
| Illustrative outreach-level ROI | 58.36% |
| Break-even intervention effectiveness | 18.94% |

![Potential net benefit across financial scenarios](olist-satisfaction-at-shipment/person4/figures/roi_scenario_comparison.png)

Among the seven evaluated historical contact budgets, the 10% scenario produces the highest expected total net benefit under the moderate financial assumptions, while the 1% scenario produces the highest percentage ROI.

The financial evaluation includes conservative, moderate and optimistic scenarios, 270 sensitivity calculations, marginal financial returns and fixed implementation cost analysis.

Financial assumptions are hypothetical and do not represent measured Olist operational costs or realized savings. The primary ROI excludes fixed implementation costs, which are evaluated separately.

See the [Business Impact and ROI analysis](olist-satisfaction-at-shipment/person4/BUSINESS_IMPACT_AND_ROI.md), [Python notebook](olist-satisfaction-at-shipment/person4/Outreach_and_ROI_Analysis.ipynb) and [aggregate results](olist-satisfaction-at-shipment/person4/tables/) for the complete methodology and supporting evidence.


## 3. Repository structure

The project directory is `olist-satisfaction-at-shipment/` inside the shared GitHub repository.

```text
olist-satisfaction-at-shipment/
├── README.md                      # project overview and running instructions
├── MODEL_CARD.md                  # preferred model documentation
├── pyproject.toml                 # upstream preprocessing package
├── requirements.txt              # upstream dependencies
├── Makefile                       # upstream setup and checks
├── config/config.yaml             # upstream data preparation settings
├── src/olist_pipeline/             # reusable data preparation library
├── tests/                         # upstream synthetic-data tests
├── artifacts/                     # upstream feature metadata; fitted artifacts generated locally
├── reports/                       # original data-quality reports
├── docs/                          # upstream dictionary and methodology
└── person3/                       # final modelling subproject
    ├── README.md                  # detailed reproduction instructions
    ├── ARCHITECTURE_AND_NEXT_STEPS.md
    ├── pyproject.toml             # modelling dependencies and package metadata
    ├── FEATURES.csv               # final 56 common + 6 optional predictors
    ├── INPUT_FINGERPRINTS.json    # release and input fingerprints
    ├── src/olist_person3/          # cohort, training, evaluation and interpretation modules
    │   └── config/                # frozen protocol, search settings and model inventory
    ├── tests/                     # public modelling and aggregate consistency tests
    └── results/                   # reviewed aggregate evidence and figures
        ├── development/
        ├── evaluation/
        ├── shap/
        └── ablation/
├── person4/
│   ├── README.md
│   ├── BUSINESS_IMPACT_AND_ROI.md
│   ├── RESPONSIBLE_BUSINESS_USE.md
│   ├── ARCHITECTURE_AND_NEXT_STEPS.md
│   ├── Outreach_and_ROI_Analysis.ipynb
│   ├── requirements.txt
│   ├── environment.json
│   ├── figures/
│   └── tables/
```

The repository integrates data preparation, conventional and advanced modelling, model interpretation, and business impact evaluation.

The [integrated system architecture and next steps](olist-satisfaction-at-shipment/person4/ARCHITECTURE_AND_NEXT_STEPS.md) document consolidates the data, modelling and business-analysis workflows into a proposed operational architecture and implementation roadmap.

Detailed technical modelling and deployment considerations are preserved in the [modelling architecture document](olist-satisfaction-at-shipment/person3/ARCHITECTURE_AND_NEXT_STEPS.md).

The business-analysis notebook consumes frozen model predictions without retraining or modifying the selected models.


## 4. Installation and public checks

Use **CPython 3.12** for the combined repository; the upstream package alone supports Python 3.10 or newer, while the modelling package specifies Python 3.12 and pins its runtime dependencies.

```bash
git clone https://github.com/itcnaaa/MECE-594.git
cd MECE-594/olist-satisfaction-at-shipment
python -m venv .venv
```

Activate the virtual environment (`source .venv/bin/activate` on Linux/macOS or `.venv\Scripts\Activate.ps1` in Windows PowerShell), then run:

```bash
python -m pip install -e ".[dev]"
python -m pip install "./person3[test]"
python -m pip check
python -m pytest -q tests
python -m pytest -q person3/tests
```

The two libraries are separately installable as `olist-pipeline` and `olist-person3` and import as `olist_pipeline` and `olist_person3`. The public modelling suite checks imports, feature groups, temporal boundaries, class weights, class ordering, stable ranking and aggregate results without private data or checkpoints. See [modelling dependencies](olist-satisfaction-at-shipment/person3/pyproject.toml) and [public test instructions](olist-satisfaction-at-shipment/person3/README.md#installation-and-public-smoke-test). Use `python -m ruff check src tests` and `python -m ruff format --check src tests` for the upstream package's configured code-quality checks.

## 5. Data preparation

### Original raw-data workflow

Obtain the nine CSV files from the [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) and place them in `data/raw/` in a private working copy:

```text
olist_orders_dataset.csv
olist_order_items_dataset.csv
olist_order_payments_dataset.csv
olist_order_reviews_dataset.csv
olist_customers_dataset.csv
olist_sellers_dataset.csv
olist_products_dataset.csv
product_category_name_translation.csv
olist_geolocation_dataset.csv
```

The upstream loader detects geolocation by its header and supports the gzipped representation as well. Exact final reproduction requires the matching raw files described in the modelling [input fingerprints](olist-satisfaction-at-shipment/person3/INPUT_FINGERPRINTS.json).

Configure a locally managed pseudonymization secret for a new upstream release. Keep the secret outside version control. The following Bash example generates a random secret for the current session; in PowerShell use the second command instead. Maintain the same authorized secret privately if regenerating the same release; generating a new secret changes its keys.

```bash
export OLIST_PIPELINE_SALT="$(python -c 'import secrets; print(secrets.token_hex(32))')"
```

```powershell
$env:OLIST_PIPELINE_SALT = (python -c "import secrets; print(secrets.token_hex(32))")
```

Do not use the insecure development fallback for real releases. The final modelling workflow consumes the existing authoritative release and does not require its original secret.

Run in a disposable private working copy because the upstream CLI writes data, reports and fitted artifacts:

```bash
python -m olist_pipeline --config config/config.yaml --raw-dir data/raw --out-dir private_runs/public_preprocessing
```

The upstream CLI also supports `--drop-sensitive-proxies` and custom configuration, raw-data and output paths. These options concern the upstream pipeline; they are not substitutes for the frozen final feature registry or evaluation protocol.

### Upstream pipeline stages

| Stage | Implementation and purpose |
|---|---|
| Load | `io.py`: explicit types, ZIP prefixes as text and translated categories; review text, review IDs and city names are not loaded. |
| Clean | `cleaning.py`: duplicates, impossible values, product/payment anomalies and geolocation cleaning. The original release flags certain inconsistent order sequences rather than removing all of them. |
| Static features | `features.py`: order items, product attributes, payment summaries, timing and geography. |
| History | `history.py`: seller, category, destination-state and customer history, based on events available at the prediction checkpoint. |
| Target and split | `split.py`: review selection, target construction and original purchase-date cohorts. |
| Privacy | `privacy.py`: keyed pseudonyms, PII guards and k-anonymity audit. |
| Preprocessing | `preprocessing.py`: train-only imputation and indicators, skew transforms, winsorization, standardization and categorical encoding. |
| Checks and outputs | `validation.py`, `pipeline.py`: schema, privacy, temporal and preprocessing checks, reports and artifacts. |

The original [data dictionary](olist-satisfaction-at-shipment/docs/data_dictionary.md), [data-quality report](olist-satisfaction-at-shipment/reports/data_quality_report.md), [privacy documentation](olist-satisfaction-at-shipment/docs/privacy_and_responsible_ai.md) and [upstream methodology](olist-satisfaction-at-shipment/docs/presentation_data_methodology.md) describe this stage and its original feature inventory. Their historical counts should not be used as final model evaluation populations.

For upstream outputs only, the existing loader supports readable and model-ready views:

```python
from olist_pipeline.loader import load_split

X_train, y_train, meta_train = load_split("train", view="model_ready")
X_val, y_val, meta_val = load_split("val", view="model_ready")
X_features, y_features, meta_features = load_split("train", view="features")
```

This loader uses the original default processed-data location (or a separately configured upstream release). It does not assemble the final handoff-based cohorts. Metadata and target columns are not model inputs. `load_feature_info()` and `load_preprocessor()` expose the original feature information and train-fitted transformer.

### Corrected final modelling workflow

The final cohort builder requires the authorized two-part team release, extracted with its original internal layout, and the matching raw CSVs. For exact replay, the original trusted checkpoints and paired validation exports are also required. Use the default paths below or set the environment variables to equivalent private locations before running Python:

| Variable | Default relative to the project directory |
|---|---|
| `OLIST_RELEASE_DIR` | `private_inputs/olist_person3_handoff` |
| `OLIST_RAW_DIR` | `data/raw` |
| `OLIST_RUN_DIR` | `private_runs` |
| `OLIST_CHECKPOINT_ROOT` | `private_inputs/checkpoints` |

See [exact team workflow](olist-satisfaction-at-shipment/person3/README.md#data-preparation) for the required release contents and fingerprint verification. Assemble the final cohorts:

```bash
python -m olist_person3.cohorts
```

Expected sizes are 75,070 / 4,107 / 12,917 for training, validation and historical evaluation. The final private feature cache contains the 56 common predictors and six optional customer-history fields, with labels and audit metadata kept separate from model inputs.

## 6. Training, evaluation and interpretation

From the project directory with the environment and private inputs configured as described above, reproduce the development experiments:

```bash
python -m olist_person3.training
python -m olist_person3.summarize
python -m olist_person3.refine
python -m olist_person3.compare
```

The workflow trains conventional baselines, executes the original seeded boosting search, compares boosting rounds on chronological inner partitions and runs matched customer-history experiments. Keep an empty private run directory for a new reproduction, or resume only a compatible completed run. The published primary classifier uses 500 boosting iterations and the common 56 predictors.

To replay the original frozen fits and reproduce their evaluation and interpretation, provide the trusted original checkpoints at the [model inventory](olist-satisfaction-at-shipment/person3/src/olist_person3/config/models.json) paths with their paired `validation.parquet` exports:

```bash
python -m olist_person3.evaluate
python -m olist_person3.explain
python -m olist_person3.ablate
```

These modules verify the original checkpoint fingerprints and required alignment before scoring. Explanation uses the selected classifier; ablation refits the documented feature removals on development data. Fresh fits may have different binary fingerprints. Exact original-model replay is distinct from fresh development training. See [detailed commands and prerequisites](olist-satisfaction-at-shipment/person3/README.md#frozen-evaluation-and-interpretation). Public aggregate evidence is available without restricted inputs in [evaluation](olist-satisfaction-at-shipment/person3/results/evaluation/), [development](olist-satisfaction-at-shipment/person3/results/development/), [SHAP](olist-satisfaction-at-shipment/person3/results/shap/) and [ablation](olist-satisfaction-at-shipment/person3/results/ablation/).

### Business outreach and financial evaluation

The business-analysis component uses the frozen prediction handoff supplied by the advanced modelling workflow.

The analysis was developed and executed in Google Colab and does not require additional model training.

To reproduce the analysis:

1. Obtain the authorized `person4_Outreach_Handoff.zip` file supplied by the modelling component.
2. Open the [Outreach and ROI Analysis notebook](olist-satisfaction-at-shipment/person4/Outreach_and_ROI_Analysis.ipynb) in Google Colab.
3. Upload the original handoff ZIP to the Colab working directory (`/content/`).
4. Execute all notebook cells sequentially.

The notebook performs input integrity verification, cohort and ranking validation, historical outreach reconciliation, contact capacity analysis, financial scenario evaluation, sensitivity analysis and automated financial consistency checks.

The analysis exports 18 aggregate CSV tables and eight analytical figures, together with the recorded Python software environment.

Supporting resources:

- [Business analysis instructions](olist-satisfaction-at-shipment/person4/README.md)
- - [Python dependencies](olist-satisfaction-at-shipment/person4/requirements.txt)
- [Execution environment](olist-satisfaction-at-shipment/person4/environment.json)
- [Aggregate analytical results](olist-satisfaction-at-shipment/person4/tables/)
- [Analytical and architecture figures](olist-satisfaction-at-shipment/person4/figures/)

Order-level predictions and other restricted reproduction inputs must remain in authorized private storage.

## 7. Final predictors and safeguards

| Common feature group | Count |
|---|---:|
| Order complexity and monetary fields | 9 |
| Product attributes | 8 |
| Timing, calendar and delivery-promise fields | 13 |
| Geographic fields | 6 |
| Seller, category, state and platform history | 20 |
| **Total** | **56** |

Six optional customer-history fields summarize previous purchases and answered reviews. The 62-feature extension is tested separately; the primary model retains the 56 common predictors. See the [final feature dictionary](olist-satisfaction-at-shipment/person3/FEATURES.csv).

- Exclude current-order review information, actual delivery outcomes, final order status, identifiers and future-derived flags from the predictors.
- Withhold undated payment variables and distances based on full-dataset geolocation centroids because availability at handoff cannot be established from the snapshot. Exclude the original customer-history count and invalid-handoff flag from the common predictors.
- Historical features use valid events strictly before the current handoff, exclude the current order's own events and may update as new observations become available. Approval timing must be valid; invalid deliveries cannot enter the delivery ledger.
- Fit learned preprocessing and class weights on the eligible training data only. Use June validation for model selection and do not use historical scores to select the frozen roles.
- Preserve the final cohort and schema fingerprints, class order and deterministic outreach ranking. Geography, catalogue, booked price and promise fields remain subject to the point-in-time assumptions described in the [Model Card](olist-satisfaction-at-shipment/MODEL_CARD.md).

## 8. Responsible use, privacy and limitations

- **Data minimization and privacy:** upstream raw identifiers, ZIP prefixes, coordinates and exact timestamps are removed from its released modelling views. Pseudonymous keys still permit linkage; they do not make the release anonymous. Keep release data, event caches, row-level predictions and individual explanations in authorized private storage.
- **Geographic bias:** state and region may proxy for socioeconomic or logistics conditions. The original pipeline's k-anonymity audit flags small groups; regional performance on the final cohort is reported in the [regional results](olist-satisfaction-at-shipment/person3/results/evaluation/regions.csv). Sparse regional support and absent protected-group labels limit fairness conclusions.
- **Label availability and selection:** labels arrive after handoff and only reviewed orders with eligible answers are observed. June label maturity, temporal shift and the previously explored historical period limit generalizability. There is no evidence of current production performance.
- **Model limitations:** neutral recall is low; customer history is sparse; class weighting changes score calibration. Scores are not reliable absolute risks without further calibration. SHAP and ablation describe associations and conditional predictive contributions, not causal effects.
- **Operational use:** the model is for research and decision support, not automated service denial or punitive decisions. A prospective validation and controlled outreach pilot would be needed before deployment or claims of realized ROI.
- **Security:** verify trusted checkpoints against their frozen fingerprints before loading pickle-based model files. Never commit raw or processed data, private run outputs, credentials or pseudonymization secrets. Exact reproduction inputs must be provided through authorized storage, not a public repository.

See [Model Card](olist-satisfaction-at-shipment/MODEL_CARD.md) for the full limitations, responsible-use and reproduction discussion.
The [Responsible Business Use](olist-satisfaction-at-shipment/person4/RESPONSIBLE_BUSINESS_USE.md) document provides additional operational safeguards, outreach error analysis, human oversight requirements and intervention limitations.
The [Business Impact and ROI](olist-satisfaction-at-shipment/person4/BUSINESS_IMPACT_AND_ROI.md) analysis evaluates financial uncertainty and the conditions required for potential economic viability.
The [System Architecture and Next Steps](olist-satisfaction-at-shipment/person4/ARCHITECTURE_AND_NEXT_STEPS.md) document outlines the proposed operational workflow and staged implementation roadmap.
No live customer intervention experiment or production deployment has been conducted.

## 9. Data source, licence and team

The Olist Brazilian E-Commerce Public Dataset is listed on Kaggle under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Follow its attribution, noncommercial and share-alike terms where applicable. The dataset terms do not establish a separate license for Group 3's code or fitted models. No additional redistribution rights are asserted; consult the group before redistributing restricted materials.

| Role | Responsibility | Contributor |
|---|---|---|
| Person 1 | Data preparation, feature engineering and upstream pipeline | Sina |
| Person 2 | Conventional baseline modelling | Belinda |
| Person 3 | Advanced modelling, corrected evaluation, interpretation and Model Card | Mohammadhossein |
| Person 4 | Business risk, ROI analysis, system architecture and responsible business use | Ana |

The repository is a course-project research implementation; it does not contain a deployed customer-facing service or establish a dedicated support channel.
