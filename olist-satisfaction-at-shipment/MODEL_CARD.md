# Model Card · Customer satisfaction at carrier handoff

**Balanced LightGBM with 500 boosting rounds** predicts the eventual review class of an Olist order at carrier handoff. On the historical July–August 2018 cohort its macro-F1 was **0.3934**, compared with **0.3761** for the strongest conventional baseline. Neutral recall was **12.65%**. June validation determined the model roles. The 118-round balanced LightGBM ranks dissatisfaction risk, and unweighted CatBoost prioritizes orders under a 10% contact budget. [Final comparison](person3/results/evaluation/comparison.csv) · [Frozen roles and checkpoint hashes](person3/src/olist_person3/config/models.json)

## Model details

| Field | Description |
|---|---|
| Model name | Olist carrier-handoff satisfaction classifier · balanced LightGBM |
| Model version | v1.0, final course-project release |
| Model type | Supervised three-class gradient-boosted decision-tree classifier |
| Developers | MEC E 594 Group 3 |
| Model Card last updated | 5 December 2026 |

### Architecture and fitted hyperparameters

The primary estimator is LightGBM 4.7.0, CPU multiclass gradient boosting with three raw scores and a softmax. Its 500 iterations contain 1,500 trees. Each tree allows up to 15 leaves, unlimited depth, learning rate 0.08, minimum 20 observations per leaf, minimum child weight 0.001, minimum split gain 0, row fraction 0.9 every iteration, feature fraction 1.0, L1 penalty 0, L2 penalty 3 and a bin-construction sample of 200,000. The fit used four threads, deterministic column-wise construction and seed 594. Training rows received inverse-frequency weights of 75,070 divided by three times the training count of their class. The estimator's class-weight parameter is empty because weights were supplied per row. Each categorical vocabulary was fitted on training data. Missing and unseen categories follow LightGBM’s missing-value handling. [Exact fitted estimator and booster parameters](person3/src/olist_person3/config/primary_fitted.json) · [LightGBM parameter reference](https://lightgbm.readthedocs.io/en/stable/Parameters.html)

## Intended use

**Primary use.** At carrier handoff, estimate which of three review classes an order will eventually receive. Use the model for retrospective research and customer-service decision support on comparable orders.

**Intended users.** Researchers can study how review patterns vary with order characteristics. E-commerce analysts and customer-service decision-support teams can compare classification errors and study the separate outreach queue under an explicit contact budget.

**Out of scope.** The evidence does not support automated service denial, penalties for customers or sellers, individual eligibility decisions, or claims about the success or financial return of an intervention. The model was evaluated on reviewed Brazilian marketplace orders from 2017–2018. Using it for other populations or present-day operations requires prospective validation.

## Model and data description

### Data source, labels and temporal eligibility

The unit is one order. Select its earliest answered review first, then require the answer to follow carrier handoff strictly. One or two stars map to dissatisfied (0), three to neutral (1), and four or five to satisfied (2). A review measures the experience of a respondent. Satisfaction for orders without an eligible review is unobserved. [Olist Brazilian E-Commerce Public Dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

| Population by carrier handoff, São Paulo local time | Dissatisfied | Neutral | Satisfied | Total | Review available |
|---|---:|---:|---:|---:|---|
| Training, Jan 2017–May 2018 | 10,527 | 6,424 | 58,119 | 75,070 | Before 1 June 2018 |
| Validation, June 2018 | 395 | 269 | 3,443 | 4,107 | Before 1 July 2018 |
| Historical holdout, July–Aug 2018 | 1,280 | 909 | 10,728 | 12,917 | Eventual eligible review |

The split uses the handoff instant, inclusive period starts and exclusive ends, with a zero-day maturation gap. Only 4,107 of 6,027 eligible June handoffs (68.14%) had an answer by model selection. Dissatisfaction was 9.62% among included respondents and 11.67% among the 1,920 later respondents. July–August had already been examined in feasibility work. The frozen checkpoints used no additional June labels, and their roles were set before historical scoring. These results characterize the observed 2017–2018 marketplace and its review participants. [Protocol and cohort fingerprints](person3/src/olist_person3/config/protocol.json)

### Feature groups, preprocessing and event availability

The 56 common inputs comprise nine order-complexity and monetary fields, eight product attributes, 13 timing, calendar and delivery-promise fields, six geographic fields and 20 historical fields. The latter summarize the seller, product category, destination state and platform. The five native categorical fields are customer state, seller state, customer region, seller region and principal product category. Item, catalogue, geography and promise fields are assumed to reflect values already known at handoff. The principal product and seller correspond to the highest-priced item. The source is a historical snapshot and cannot independently establish every field's revision history. [Feature definitions](person3/FEATURES.csv) · [Group membership](person3/results/ablation/groups.json)

The common feature set excludes undated payment variables. The payment table records amounts, methods and installments, but lacks event timestamps that would establish which records were available by handoff. Item prices and freight charges booked on the order remain eligible. The model also excludes the distance between seller and customer computed from full-dataset geolocation centroids. The snapshot cannot establish when each coordinate was known, so those centroids could use observations from after handoff. State and region remain in the model under the order-snapshot assumption above. [Withheld fields](person3/src/olist_person3/config/candidate.json)

Only an approval observed between purchase and handoff supplies an approval lag. Impossible purchase/handoff sequences and unresolved local timestamps are excluded. A future review or delivery can enter a later order's history only after its own valid event. History includes events strictly before the prediction instant and continues updating during validation and historical evaluation. Invalid deliveries preceding handoff cannot enter the delivery ledger. Historical dispatch statistics require a known deadline. Current-order delivery outcomes, review information, final status, identifiers and future-derived anomaly flags are excluded from predictors. The release keys identify rows for alignment and ranking. [Corrected ledgers](person3/src/olist_person3/ledgers.py) · [Cohort assembly](person3/src/olist_person3/cohorts.py)

## Training and evaluation

### Training environment and model selection

The frozen training environment used CPython 3.12.16, LightGBM 4.7.0, Optuna 5.1.0 and scikit-learn 1.9.1. Preprocessing and class weights were fitted exclusively on eligible training rows. [Environment and dependency pins](person3/pyproject.toml)

Development compared six conventional baselines and balanced and unweighted variants of CatBoost, LightGBM and XGBoost. Each advanced configuration received five seeded Optuna trials, including a reference configuration. The first search allowed up to 120 rounds with patience 15 on unweighted validation multiclass log loss. Model selection prioritized June macro-F1 and used dissatisfied average precision (AP) for exact ties. A subsequent fixed-parameter round comparison used 60,124 training orders with labels before 1 April and 11,664 April–May handoffs with labels before 1 June. LightGBM reached the 500-round cap with patience 30. Its final refit used all 75,070 training orders. Reaching the cap leaves the unconstrained optimum unknown. [Trial history](person3/results/development/trials.csv) · [Round comparison](person3/results/development/extended_round_comparison.csv) · [Optuna TPE](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.TPESampler.html)

### Validation and historical performance

![June and historical macro-F1 for all 14 configurations. The selected 500-round LightGBM scores 0.3990 and 0.3934. The strongest conventional baseline, weighted logistic regression with customer history, scores 0.3842 and 0.3761.](person3/results/evaluation/model_comparison.png)

| Primary model | June validation | Historical holdout |
|---|---:|---:|
| Macro-F1 | 0.3990 | 0.3934 |
| Accuracy / balanced accuracy | 0.7205 / 0.4039 | 0.6865 / 0.4123 |
| Dissatisfied AP / trapezoidal PR-AUC | 0.2179 / 0.2166 | 0.1995 / 0.1990 |
| Dissatisfied ROC-AUC | 0.6710 | 0.6448 |
| Log loss / multiclass Brier score | 0.8252 / 0.4736 | 0.8597 / 0.4985 |
| Top-label / dissatisfied calibration error, 10 bins | 0.1907 / 0.1299 | 0.1702 / 0.1615 |
| Dissatisfied identified / orders flagged | 109 / 411 | 303 / 1,292 |
| Contact precision / recall / lift | 26.52% / 27.59% / 2.76× | 23.45% / 23.67% / 2.37× |

Macro-F1 averages the three class F1 scores with equal weight. Balanced accuracy averages class recall. AP weights precision by increments in recall. Trapezoidal PR-AUC linearly interpolates between points on the precision–recall curve. Contact precision divides identified dissatisfied orders by all contacts. Contact recall divides the same count by all dissatisfied orders in the evaluated population. Lift divides contact precision by dissatisfaction prevalence. [All model metrics](person3/results/evaluation/comparison.csv) · [Metric definitions](person3/src/olist_person3/evaluation.py)

| Class | June precision | Recall | F1 | Historical precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Dissatisfied | 0.2650 | 0.3013 | 0.2820 | 0.1981 | 0.3344 | 0.2488 |
| Neutral | 0.0605 | 0.0929 | 0.0733 | 0.1044 | 0.1265 | 0.1144 |
| Satisfied | 0.8675 | 0.8176 | 0.8418 | 0.8622 | 0.7760 | 0.8169 |

The primary model identified 115 of 909 historical neutral reviews and classified 604 as satisfied. The majority baseline achieved 83.05% historical accuracy by assigning every order to satisfied, with macro-F1 of 0.3025. This imbalance makes overall accuracy a poor measure of minority-class service. [Per-class results and support](person3/results/evaluation/per_class.csv) · [Confusion matrices, actual class by row](person3/results/evaluation/confusion.csv)

![Historical confusion matrix with actual classes on rows and predicted classes on columns. Of 909 neutral reviews, 190 were predicted dissatisfied, 115 neutral and 604 satisfied. Every cell shows a count and percentage of its row.](person3/results/evaluation/historical_confusion_matrix.png)

![Historical precision, recall and F1 by class. Recall was 33.44% for dissatisfied reviews, 12.65% for neutral and 77.60% for satisfied.](person3/results/evaluation/historical_per_class.png)

### Frozen roles and outreach

| Frozen role | June macro-F1 | Historical macro-F1 | Historical dissatisfied AP | Identified / 1,292 |
|---|---:|---:|---:|---:|
| Primary classifier · balanced LightGBM, 500 rounds | 0.3990 | 0.3934 | 0.1995 | 303 |
| Risk ranking · balanced LightGBM, 118 rounds | 0.3927 | 0.3853 | 0.2153 | 332 |
| Fixed-budget outreach · unweighted CatBoost, 118 rounds | 0.3472 | 0.3461 | 0.2230 | 341 |
| Conventional baseline · weighted logistic regression with customer history | 0.3842 | 0.3761 | 0.1893 | 305 |
| Outreach comparator · unweighted depth-4 decision tree | 0.3423 | 0.3522 | 0.1800 | 310 |

The outreach queue sorts dissatisfied scores descending, breaks exact ties by ascending release-specific order key and takes the ceiling of 10% of orders. Historical CatBoost contact precision was 26.39%, recall 26.64% and lift 2.66×. The shallow tree's queue could identify 299–350 dissatisfied orders under different resolutions of its cutoff tie, with expectation 307.13 under uniform selection. These are observed labels among flagged orders. Intervention effectiveness and ROI require separate evidence. [Development candidates](person3/results/development/final_candidate_comparison.csv) · [Tie sensitivity](person3/results/evaluation/ties.csv)

## Interpretation and customer history

### SHAP contributions on validation

On 768 June orders sampled with seed 594, native TreeSHAP assigned the largest global mean absolute raw-margin contributions to product category (0.0989), customer state (0.0892) and handoff duration (0.0715). For dissatisfaction, customer state (0.1444), item count (0.1136) and handoff duration (0.0960) led. Each of three classes had 56 contributions plus a base term. Summing them reproduced the class margins within 6.22 × 10⁻¹⁵, and softmax reproduced probabilities within 1.67 × 10⁻¹⁵. The associations describe the fitted model on June orders. A margin contribution does not estimate the effect of changing an order. [Importance](person3/results/shap/importance.csv) · [Dependence plots](person3/results/shap/dependence.png) · [Additivity checks](person3/results/shap/verification.json) · [LightGBM contributions API](https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.Booster.html)

![Global mean absolute TreeSHAP contributions across the three classes. Product category, customer state and handoff duration have the highest values.](person3/results/shap/global.png)

![Distribution of contributions to the dissatisfied class margin on 768 June orders. Customer state, item count and handoff duration have the largest mean absolute contributions.](person3/results/shap/dissatisfied.png)

### Grouped ablation and customer history

Each grouped ablation refitted the same 500-round model on the same training orders. Removing order and monetary fields reduced June macro-F1 by 0.0198 and dissatisfied AP by 0.0333. Removing timing and promises reduced them by 0.0154 and 0.0230. Removing all 20 history fields increased macro-F1 by 0.0072 but reduced AP by 0.0109. These comparisons measure contributions conditional on the remaining predictors and the frozen fitting procedure. [All group and subgroup refits](person3/results/ablation/ablation.csv)

![Changes from the full model after refitting without each feature group. Removing order and monetary fields produces the largest loss in both macro-F1 and dissatisfied average precision.](person3/results/ablation/group_removals.png)

Six optional customer fields use previous purchases and answered reviews for the same stable customer identifier. Only 182 of 4,107 June orders had an observed prior purchase and 143 had a prior rating. The matched 62-feature comparison increased June macro-F1 for weighted logistic regression by 0.0032 and balanced CatBoost by 0.0021. Balanced 118-round LightGBM fell by 0.0028 and XGBoost by 0.0072; the shallow tree was unchanged. The 500-round primary model retains the common 56 fields. [Matched comparisons](person3/results/development/customer_history_comparison.csv) · [Coverage and missingness](person3/results/development/history_coverage.csv)

A supplementary post-selection experiment extended the customer-history comparison to the final 500-round balanced LightGBM configuration. The paired refits used the same 75,070 training and 4,107 June validation orders, fixed hyperparameters, balanced training weights and seed. The 56-feature control reproduced all reported original June aggregate metrics exactly. Adding six customer-history fields reduced macro-F1 from 0.3990 to 0.3970 and dissatisfied AP from 0.2179 to 0.2126, although balanced accuracy increased from 0.4039 to 0.4078. The differences are descriptive and statistical significance has not been established. This exploratory comparison does not change the frozen 56-feature primary model, and no further historical evaluation or model reselection was performed. [Supplementary experiment](person3/results/development/history_500_exploratory/README.md) · [Comparison](person3/results/development/history_500_exploratory/comparison.csv).

## Ethical considerations

### Fairness and bias

Geography can proxy for infrastructure, shipping access and socioeconomic conditions. The Southeast supplied 9,129 historical orders and the North supplied 209, including only 17 dissatisfied and 16 neutral reviews. Primary dissatisfied recall was approximately 32% in the Southeast and 53% in the North. The northern estimate changes substantially with a few cases. Region summaries do not establish fairness across individuals or protected groups. [Regional denominators and performance](person3/results/evaluation/regions.csv)

### Privacy and security

The team release uses pseudonymized order keys for alignment and deterministic ranking. These keys can link records within the same release. Keep them, individual scores and order-level explanations in restricted team storage. Geography remains potentially identifying in small groups. Only aggregate evaluation data and figures accompany this card.

Restrict checkpoint and release access to authorized recipients. Load joblib checkpoints only from a trusted source and verify their hashes against the frozen inventory before deserialization. A malicious pickle-based file can execute code when loaded. An individual score cannot establish wrongdoing by a customer or seller. [Checkpoint verification](person3/src/olist_person3/cohorts.py)

## Limitations and recommendations

The primary model's mean historical dissatisfaction score was 26.06%, against an observed prevalence of 9.91%. Inverse-frequency weighting changes the interpretation of its softmax output. Use the score for comparative analysis. A promised absolute risk or an expected monetary benefit requires separate calibration and intervention evidence. The historical cohort also reflects shifts in class mix and performance between periods.

Neutral reviews were both uncommon and difficult to distinguish. Delayed answers excluded nearly one-third of otherwise eligible June handoffs, and unreviewed orders have no observed target. Sparse repeat-customer history, uneven regional support and the previously examined historical period further limit generalization.

Before operational use, validate prospectively on newer handoffs, allow time for reviews to mature, evaluate calibration by period and region, and investigate neutral-class errors. A controlled outreach pilot would be needed to estimate incremental customer benefit, contact costs and harms.

## Additional information

### Reproducibility

The released aggregate tables and figures can be reviewed directly. Exact cohort assembly and checkpoint replay require the authorized private handoff, its matching raw inputs and trusted model artifacts. The scoped README gives separate public installation, private reproduction and validation commands. [Reproduction instructions](person3/README.md) · [Dependencies](person3/pyproject.toml) · [Architecture and next steps](person3/ARCHITECTURE_AND_NEXT_STEPS.md)

### References and usage rights

Olist supplied the Brazilian E-Commerce Public Dataset. Its Kaggle metadata lists **Creative Commons Attribution–NonCommercial–ShareAlike 4.0 International**. The license permits sharing and adaptation for noncommercial purposes. When sharing covered material, credit the source, link to the license and indicate changes. Distribute shared adaptations under the same license or a compatible license as provided by its terms. [Olist dataset](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) · [Publisher metadata](https://www.kaggle.com/api/v1/datasets/view/olistbr/brazilian-ecommerce) · [License terms](https://creativecommons.org/licenses/by-nc-sa/4.0/)

The supplied repository and contribution document no separate Group 3 license for the project code or fitted models. This release grants no additional redistribution rights. Access to the team's processed data and checkpoints remains restricted. LightGBM's parameter and prediction documentation and Optuna's sampler documentation are cited in the architecture, interpretation and training sections.

### Maintainer and contact

MEC E 594 Group 3 maintains this contribution. No dedicated contact or support channel has been established for this academic project.
