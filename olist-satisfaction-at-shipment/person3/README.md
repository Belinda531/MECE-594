# Olist satisfaction modelling at carrier handoff

This subproject contains the modelling contribution to the shared Olist repository. It uses the team's preprocessing package, `olist_pipeline`, and supplies a separate installable package, `olist_person3`. The primary balanced LightGBM achieved historical macro-F1 of 0.3934. The frozen outreach CatBoost identified 341 dissatisfied orders in a queue of 1,292. [Model Card](../MODEL_CARD.md) · [Comparisons for all 14 checkpoints](results/evaluation/comparison.csv) · [Architecture and next steps](ARCHITECTURE_AND_NEXT_STEPS.md)

## Installation and public smoke test

Run from the shared repository root, with a dedicated CPython 3.12 environment active. The same Person 3 commands work from the extracted contribution root. The first install below applies to the combined repo containing Sina's root `pyproject.toml`. The second also works independently. [Pinned dependencies](pyproject.toml)

```shell
python -m pip install -e .
python -m pip install "./person3[test]"
python -m pip check
python -m pytest -q person3/tests
python -c "from olist_person3.settings import COMMON; from olist_person3.integration import BASELINES, baseline; print(len(COMMON), baseline(BASELINES[3]).max_depth)"
```

The last command prints `56 4`. Public tests cover imports, the frozen registry, weights, class order, temporal boundaries and deterministic ranking. Aggregate checks independently reconcile published confusion matrices, class support and outreach counts. They run without raw data, private IDs or model files.

## Data preparation

**Public raw-data workflow.** Obtain the original nine CSVs from Olist under the applicable access terms. In a separate working copy of Sina's preprocessing repository, configure a locally managed pseudonymization secret according to the team's README and use its CLI. Use a disposable working copy because the team pipeline also writes configured reports and artifacts. The resulting order keys belong to that local release. The published experiment requires the authoritative team release to align its order IDs, metadata and frozen predictions. [Dataset source](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)

```shell
python -m olist_pipeline --config config/config.yaml --raw-dir data/raw --out-dir private_runs/public_preprocessing
```

**Exact team workflow.** Obtain the authorized, extracted two-part release and matching raw CSVs privately. Set the following paths before starting Python, or use their defaults relative to the shared repository root.

| Environment variable | Default | Required contents or purpose |
|---|---|---|
| `OLIST_RELEASE_DIR` | `private_inputs/olist_person3_handoff` | Authoritative release root including `MANIFEST.json`, `src/olist_pipeline/`, `config/`, `artifacts/`, `data/processed/` and `data/metadata/`. Preserve its internal paths. |
| `OLIST_RAW_DIR` | `data/raw` | Original nine Olist CSVs with their original filenames. |
| `OLIST_RUN_DIR` | `private_runs` | Dedicated private writable output directory for one release and one running process. Start with an empty directory for a new reproduction. |
| `OLIST_CHECKPOINT_ROOT` | `private_inputs/checkpoints` | Trusted original `phase4_development/` and `phase5a_refinement/` checkpoint paths, as listed in the model inventory. Required for original-model replay. |

The adapter verifies the release manifest fingerprint and consumed release members. It uses the release's source package and configuration to reconstruct corrected ledgers from raw events, then checks development matrix and holdout membership fingerprints. An already-imported copy of the team package must match the release source. The original private hashing secret is unnecessary for this workflow. [Protocol and fingerprints](src/olist_person3/config/protocol.json) · [Feature dictionary](FEATURES.csv) · [Fingerprints of the release and nine local raw CSVs](INPUT_FINGERPRINTS.json)

```shell
python -m olist_person3.cohorts
```

Expected row counts are 75,070 train, 4,107 validation and 12,917 historical holdout. The private cache stores 62 features, labels and audit timestamps. Training uses the 56 common features unless explicitly running the six-feature extension.

## Development reproduction

Run the following only to reproduce the original development experiments. Each module uses the private run directory above. A complete run trains six conventional baselines, runs 30 booster trials, performs the frozen round comparison and produces the matched customer-history comparisons. Completed fit directories support resumption; keep a single writer per run directory. [Search specification](src/olist_person3/config/search.json) · [Fixed refinement settings](src/olist_person3/config/phase4_selected.json) · [Trial history](results/development/trials.csv)

```shell
python -m olist_person3.training
python -m olist_person3.summarize
python -m olist_person3.refine
python -m olist_person3.compare
```

## Supplementary customer-history experiment

A post-selection paired comparison refitted the 500-round balanced LightGBM with 56 and 62 predictors. June macro-F1 was 0.3990 and 0.3970, respectively; the frozen primary model and original historical evaluation remain unchanged. This is exploratory, not independent test evidence. [Aggregate results and reproduction notebook](results/development/history_500_exploratory/README.md).

## Frozen evaluation and interpretation

Exact historical replay uses the 14 original trusted checkpoints at their inventory paths. Keep each original `validation.parquet` beside its `model.joblib`. Before historical inference, the evaluator checks model hashes, ordered features, validation IDs and labels, and all three probabilities for a seeded validation sample. It applies the shared scorer and saves regional and outreach summaries. Native LightGBM TreeSHAP uses the primary checkpoint and 768 June validation orders. Group ablation uses the full model's original validation predictions as its reference and refits the documented removals only on development data. For access limited to a single analysis, explanation requires the primary checkpoint, and ablation also requires its paired validation export. [Model inventory](src/olist_person3/config/models.json) · [Ablation groups](results/ablation/groups.json)

```shell
python -m olist_person3.evaluate
python -m olist_person3.explain
python -m olist_person3.ablate
```

The respective private output subdirectories are `evaluation/`, `interpretation/` and `ablation/`. Hash guards identify the original serialized fits. Fresh training can produce different binary fingerprints across environments. Keep a fresh run separate and retain the original trusted checkpoints for comparisons with the published evidence. Only reviewed aggregate data and figures belong in version control. Predictions, event caches, individual SHAP examples and fitted models require restricted storage.

## Reading the results

- [Model comparison](results/evaluation/comparison.csv), [per-class metrics](results/evaluation/per_class.csv), [confusion matrices](results/evaluation/confusion.csv) and [regional support](results/evaluation/regions.csv) cover validation and/or historical evaluation as indicated by the split column.
- [Development candidates](results/development/final_candidate_comparison.csv), [round sensitivity](results/development/extended_round_comparison.csv), [customer history](results/development/customer_history_comparison.csv) and [coverage](results/development/history_coverage.csv) document the selection evidence.
- [Outreach cutoff sensitivity](results/evaluation/ties.csv), [SHAP importance](results/shap/importance.csv) and [grouped ablation](results/ablation/ablation.csv) support interpretation. The Model Card links the accompanying figures.

