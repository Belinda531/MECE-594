# Supplementary 500-round customer-history comparison

This post-selection sensitivity experiment compares fresh balanced LightGBM fits with 56 common predictors and 62 predictors (six additional customer-history features). The 75,070 training orders, 4,107 June validation orders, fixed 500 boosting rounds, training class weighting, hyperparameters and seed are identical. The control reproduced all published aggregate June metrics exactly. The original frozen model and historical evaluation are unchanged.

| June metric | 56 features | 62 features |
|---|---:|---:|
| Macro-F1 | 0.399037 | 0.397001 |
| Balanced accuracy | 0.403935 | 0.407754 |
| Dissatisfied average precision | 0.217861 | 0.212626 |
| Dissatisfied recall (argmax) | 0.301266 | 0.324051 |
| Dissatisfied identified at 411 contacts | 109 | 105 |

The results do not support replacing the original model. Differences are descriptive, not statistically established; June was already used for model development and selection. The 62-feature extension was not evaluated on July–August.

## Reproduction

Open [history_500_experiment.ipynb](history_500_experiment.ipynb) in a CPU Colab runtime and run all cells with the exact trusted private `phase5b_final/local_cache/features.joblib` cache. The notebook verifies the cache fingerprint and cohort integrity and prepares the pinned Python environment. The notebook incorporates the nullable-history timestamp correction used in the completed run. Do not commit the cache, checkpoints, row-level predictions or environment files. The six original aggregate output files are preserved unchanged; see [report.json](report.json) for metrics and run settings, [comparison.csv](comparison.csv) for the comparison, [per_class.csv](per_class.csv) and [confusion.csv](confusion.csv) for class-specific outcomes, and [history_coverage.csv](history_coverage.csv) for availability.
