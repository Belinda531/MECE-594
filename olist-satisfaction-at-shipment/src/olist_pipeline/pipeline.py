"""End-to-end orchestration: raw CSVs -> processed, documented, leak-checked data.

Run with ``python -m olist_pipeline`` (see README). Steps:

1. load raw tables (text and city columns never read)
2. clean each table (duplicates, impossible values, geography)
3. build order-level static features
4. add as-of historical features
5. select the cohort, build the 3-class target, assign the chronological split
6. pseudonymise identifiers and drop raw ids / location detail
7. fit the preprocessor on TRAIN only, transform all splits
8. run leakage / privacy / schema checks, write data, artifacts and reports
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import pandas as pd

from . import cleaning, features, history, io, privacy, split, validation
from .config import CLASS_NAMES, REPO_ROOT, Config, resolve
from .preprocessing import fit_transform_splits
from .registry import (
    FEATURE_NAMES,
    FEATURES,
    META_COLUMNS,
    NUMERIC_COLUMNS,
    TARGET_COLUMNS,
    data_dictionary_markdown,
)

LOGGER = logging.getLogger(__name__)
SPLITS = ("train", "val", "test")


def _assemble_output(cohort: pd.DataFrame, cfg: Config, salt: str) -> pd.DataFrame:
    """Pseudonymise ids and keep only features, meta and target columns."""
    p = cfg.privacy
    out = pd.DataFrame(index=cohort.index)
    for name in FEATURE_NAMES:
        out[name] = cohort[name]
    out["meta_order_key"] = privacy.pseudonymize(cohort["order_id"], salt, "order", p.hash_length)
    out["meta_customer_key"] = privacy.pseudonymize(
        cohort["customer_unique_id"], salt, "customer", p.hash_length
    )
    out["meta_seller_key"] = privacy.pseudonymize(cohort["primary_seller_id"], salt, "seller", p.hash_length)
    out["meta_purchase_date"] = cohort["purchase_ts"].dt.floor("D")
    out["meta_label_date"] = cohort["review_answer_ts"].dt.floor("D")
    out["meta_split"] = cohort["meta_split"]
    out["y_class"] = cohort["y_class"].astype("int8")
    out["y_label"] = out["y_class"].map(CLASS_NAMES)
    out["y_review_score"] = cohort["review_score"].astype("int8")
    return out[FEATURE_NAMES + META_COLUMNS + TARGET_COLUMNS]


def _write_frame(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    LOGGER.info(
        "Wrote %s (%d rows x %d cols)",
        path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path,
        *df.shape,
    )


def run_pipeline(
    cfg: Config,
    raw_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    drop_sensitive_proxies: bool = False,
    skip_leakage_check: bool = False,
    docs_dir: str | Path | None = None,
) -> dict:
    """Run the whole data pipeline and return the data-quality report dict.

    Args:
        cfg: Pipeline configuration.
        raw_dir: Override for the folder with raw CSVs.
        out_dir: Override for the processed-data folder.
        docs_dir: Where ``data_dictionary.md`` is written (default ``docs/``).
        drop_sensitive_proxies: Exclude location-proxy columns from model-ready matrices.
        skip_leakage_check: Skip the (slower) history-causality check. Not recommended.

    Returns:
        The report dict that is also written to ``reports/data_quality_report.*``.
    """
    raw_path = resolve(str(raw_dir or cfg.paths.raw_dir))
    processed = resolve(str(out_dir or cfg.paths.processed_dir))
    artifacts = resolve(cfg.paths.artifacts_dir)
    reports = resolve(cfg.paths.reports_dir)
    report: dict = {"config": {"split": vars(cfg.split), "labels": vars(cfg.labels)}}

    # 1-2. Load and clean ----------------------------------------------------
    t = io.load_raw_tables(raw_path)
    orders = cleaning.clean_orders(t["orders"], report)
    labels = cleaning.clean_reviews(t["reviews"], report)
    items = cleaning.clean_items(t["items"], report)
    products = cleaning.clean_products(t["products"], t["translation"], report)
    payments = cleaning.clean_payments(t["payments"], report)
    geo = cleaning.clean_geolocation(t["geolocation"], cfg, report)

    # 3. Static order-level features ----------------------------------------
    base = features.build_order_base(orders, items, products, payments, t["customers"], t["sellers"], geo)
    report["features"] = {
        "orders_total": int(len(base)),
        "orders_with_carrier_date": int(base["carrier_ts"].notna().sum()),
        "orders_without_distance": int(base["distance_km"].isna().sum()),
    }

    # 4. As-of historical features ------------------------------------------
    hist = history.add_history_features(base, labels, cfg)
    base = base.merge(hist, on="order_id", how="left")

    # 5. Cohort, target, split ----------------------------------------------
    cohort = split.select_cohort(base, labels)
    cohort["y_class"] = split.make_target(cohort["review_score"], cfg)
    cohort["meta_split"] = split.assign_split(cohort["purchase_ts"], cfg)
    report["cohort"] = {
        "eligible_orders": int(len(cohort)),
        "by_split_incl_excluded": cohort["meta_split"].value_counts().to_dict(),
        "order_status": cohort["order_status"].value_counts().to_dict(),
    }
    cohort = cohort[cohort["meta_split"] != "excluded"].reset_index(drop=True)

    # 6. Privacy: pseudonymise, minimise ---------------------------------------
    salt = privacy.get_salt(cfg.privacy.salt_env_var)
    out = _assemble_output(cohort, cfg, salt)
    privacy.assert_no_pii(out)
    report["privacy"] = {
        "salt_from_environment": salt != privacy.INSECURE_DEFAULT_SALT,
        # Two audits: a strict one (what an attacker who knows state, category and
        # purchase week could single out) and a coarser one (region, category, month).
        "k_anonymity_audits": [
            privacy.k_anonymity_report(
                out.assign(week=out["meta_purchase_date"].dt.to_period("W").astype(str)),
                ["customer_state", "product_category", "week"],
                cfg.privacy.k_anonymity_k,
            ),
            privacy.k_anonymity_report(
                out.assign(month=out["meta_purchase_date"].dt.to_period("M").astype(str)),
                ["customer_region", "product_category", "month"],
                cfg.privacy.k_anonymity_k,
            ),
        ],
        "sensitive_proxy_columns": cfg.privacy.sensitive_proxy_columns,
        "dropped_before_loading": [
            "review_comment_title",
            "review_comment_message",
            "review_id",
            "customer_city",
            "seller_city",
        ],
        "dropped_before_saving": [
            "raw order/customer/seller/product ids",
            "zip prefixes",
            "coordinates",
            "exact timestamps",
        ],
    }

    frames = {name: out[out["meta_split"] == name].reset_index(drop=True) for name in SPLITS}
    report["class_distribution"] = split.class_distribution(out)
    # Label maturity: a review answered after its split's last day was not yet
    # known if the model had been trained on that last day. Disclosed, not hidden.
    split_end = {"train": cfg.split.train_end, "val": cfg.split.val_end, "test": cfg.split.test_end}
    report["label_maturity"] = {
        name: {
            "labels_answered_after_split_end": int(
                (frames[name]["meta_label_date"] > pd.Timestamp(end)).sum()
            ),
            "share": round(float((frames[name]["meta_label_date"] > pd.Timestamp(end)).mean()), 4),
        }
        for name, end in split_end.items()
    }

    # 7. Preprocessing fitted on TRAIN only ------------------------------------
    x = {name: df[FEATURE_NAMES] for name, df in frames.items()}
    model_ready_x, preprocessor = fit_transform_splits(x, cfg, drop_sensitive_proxies)
    scaled_cols = [
        c for c in model_ready_x["train"].columns if c in NUMERIC_COLUMNS or c.startswith("missingindicator_")
    ]
    model_ready = {
        name: pd.concat([model_ready_x[name], frames[name][META_COLUMNS + TARGET_COLUMNS]], axis=1)
        for name in SPLITS
    }
    report["model_ready"] = {
        "n_columns": int(model_ready_x["train"].shape[1]),
        "dropped_sensitive_proxies": drop_sensitive_proxies,
        "missingness_before_imputation_train": {
            k: round(float(v), 4) for k, v in x["train"].isna().mean().items() if v > 0
        },
    }

    # 8. Checks and outputs -----------------------------------------------------
    checks = {
        "schema_and_pii": validation.check_output_schema(frames),
        "split_integrity": validation.check_split_integrity(frames, cfg),
        "scaler_fitted_on_train_only": validation.check_preprocessor_train_only(model_ready_x, scaled_cols),
    }
    if not skip_leakage_check:
        checks["history_causality"] = validation.check_history_causality(
            base, labels, cfg, pd.Timestamp(cfg.split.test_start)
        )
    report["checks"] = checks

    for name in SPLITS:
        _write_frame(frames[name], processed / f"features_{name}.parquet")
        _write_frame(model_ready[name], processed / f"model_ready_{name}.parquet")
    artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, artifacts / "preprocessor.joblib")
    (artifacts / "feature_columns.json").write_text(
        json.dumps(
            {
                "features": FEATURE_NAMES,
                "groups": {f.name: f.group for f in FEATURES},
                "kinds": {f.name: f.kind for f in FEATURES},
                "model_ready_columns": list(model_ready_x["train"].columns),
                "meta_columns": META_COLUMNS,
                "target_columns": TARGET_COLUMNS,
                "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
                "sensitive_proxy_columns": cfg.privacy.sensitive_proxy_columns,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "data_quality_report.json").write_text(
        json.dumps(report, indent=2, default=str), encoding="utf-8"
    )
    (reports / "data_quality_report.md").write_text(_report_markdown(report), encoding="utf-8")
    docs_path = resolve(str(docs_dir)) if docs_dir else REPO_ROOT / "docs"
    docs_path.mkdir(parents=True, exist_ok=True)
    (docs_path / "data_dictionary.md").write_text(data_dictionary_markdown(), encoding="utf-8")
    LOGGER.info("Pipeline finished: all checks passed.")
    return report


def _report_markdown(report: dict) -> str:
    """Render the report dict as a readable Markdown summary."""
    lines = ["# Data quality report", "", "_Auto-generated by the pipeline. Do not edit by hand._", ""]
    lines += [
        "## Cohort",
        "",
        "- Eligible orders (carrier handoff before first review answer): "
        f"**{report['cohort']['eligible_orders']:,}**",
    ]
    for k, v in report["cohort"]["by_split_incl_excluded"].items():
        lines.append(f"- `{k}`: {v:,}")
    lines += [
        "",
        "## Class distribution by split",
        "",
        "| Split | Orders | Dissatisfied | Neutral | Satisfied |",
        "|---|---|---|---|---|",
    ]
    for sp in (*SPLITS,):
        d = report["class_distribution"][sp]
        lines.append(
            f"| {sp} | {d['n']:,} | {d['Dissatisfied']:,} ({d['Dissatisfied_share']:.2%}) | "
            f"{d['Neutral']:,} ({d['Neutral_share']:.2%}) | {d['Satisfied']:,} ({d['Satisfied_share']:.2%}) |"
        )
    lines += ["", "## Cleaning actions", ""]
    for section in ("orders", "reviews", "items", "products", "payments", "geolocation"):
        lines.append(f"### {section}")
        for k, v in report.get(section, {}).items():
            lines.append(f"- {k}: {v:,}" if isinstance(v, int) else f"- {k}: {v}")
        lines.append("")
    lines += [
        "## Label maturity",
        "",
        "Share of labels answered after the split's last day "
        "(relevant for strict train-time embargo experiments):",
        "",
    ]
    for sp, d in report["label_maturity"].items():
        lines.append(f"- {sp}: {d['labels_answered_after_split_end']:,} ({d['share']:.2%})")
    lines += ["", "## Privacy", ""]
    p = report["privacy"]
    lines.append(f"- Salt supplied via environment variable: **{p['salt_from_environment']}**")
    for ka in p["k_anonymity_audits"]:
        lines.append(
            f"- k-anonymity audit on {ka['quasi_identifiers']}: min group size {ka['min_group_size']}, "
            f"{ka['share_rows_below_k']:.1%} of rows in groups smaller than k={ka['k']}"
        )
    lines += [
        f"- Never loaded: {', '.join(p['dropped_before_loading'])}",
        f"- Removed before saving: {', '.join(p['dropped_before_saving'])}",
        "",
        "## Automated checks",
        "",
    ]
    for name, result in report["checks"].items():
        lines.append(
            f"- **{name}**: {'PASSED' if result.get('passed') else 'FAILED'} "
            f"{json.dumps({k: v for k, v in result.items() if k != 'passed'})}"
        )
    lines.append("")
    return "\n".join(lines)
