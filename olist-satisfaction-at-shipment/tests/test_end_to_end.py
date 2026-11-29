"""Run the full pipeline on synthetic data and verify the published contract."""

from __future__ import annotations

import pandas as pd
import pytest

from olist_pipeline import loader
from olist_pipeline.pipeline import run_pipeline
from olist_pipeline.privacy import find_forbidden_columns
from olist_pipeline.registry import (
    FEATURE_NAMES,
    FEATURES,
    LEAKY_SOURCE_COLUMNS,
    META_COLUMNS,
    TARGET_COLUMNS,
    data_dictionary_markdown,
)


@pytest.fixture()
def run(monkeypatch, cfg, raw_dir, tmp_path):
    monkeypatch.setenv(cfg.privacy.salt_env_var, "unit-test-salt")
    report = run_pipeline(cfg, docs_dir=tmp_path / "docs")
    return report, tmp_path / "processed"


def test_all_files_are_written(run, cfg, tmp_path):
    _, processed = run
    for split in ("train", "val", "test"):
        for view in ("features", "model_ready"):
            assert (processed / f"{view}_{split}.parquet").exists()
    assert (tmp_path / "artifacts" / "preprocessor.joblib").exists()
    assert (tmp_path / "artifacts" / "feature_columns.json").exists()
    assert (tmp_path / "reports" / "data_quality_report.md").exists()
    assert (tmp_path / "docs" / "data_dictionary.md").exists()


def test_feature_contract_and_no_leaky_columns(run):
    _, processed = run
    for split in ("train", "val", "test"):
        df = pd.read_parquet(processed / f"features_{split}.parquet")
        assert list(df.columns) == FEATURE_NAMES + META_COLUMNS + TARGET_COLUMNS
        assert not set(df.columns) & set(LEAKY_SOURCE_COLUMNS)
        assert find_forbidden_columns(list(df.columns)) == []
        assert set(df["y_class"]) <= {0, 1, 2}


def test_no_raw_identifier_or_text_survives_in_any_output(run):
    _, processed = run
    for path in processed.glob("*.parquet"):
        df = pd.read_parquet(path)
        text = " ".join(df.select_dtypes(exclude="number").astype(str).stack().unique())
        for needle in (
            "RAW_ORDER",
            "RAW_CUSTOMER",
            "RAW_UNIQUE",
            "RAW_SELLER",
            "RAW_PRODUCT",
            "secret",
            "555-1234",
        ):
            assert needle not in text, f"{needle} leaked into {path.name}"


def test_chronological_split_with_no_overlap(run):
    report, processed = run
    frames = {s: pd.read_parquet(processed / f"features_{s}.parquet") for s in ("train", "val", "test")}
    assert frames["train"]["meta_purchase_date"].max() < frames["val"]["meta_purchase_date"].min()
    assert frames["val"]["meta_purchase_date"].max() < frames["test"]["meta_purchase_date"].min()
    keys = [set(f["meta_order_key"]) for f in frames.values()]
    assert not (keys[0] & keys[1]) and not (keys[1] & keys[2]) and not (keys[0] & keys[2])
    assert all(report["checks"][c]["passed"] for c in report["checks"])


def test_cohort_excludes_orders_reviewed_before_handoff(run, raw_tables):
    report, _ = run
    reviewed = raw_tables["reviews"]["order_id"].nunique()
    assert report["cohort"]["eligible_orders"] < reviewed  # early reviews, canceled orders removed


def test_hashes_depend_on_salt(monkeypatch, cfg, raw_dir, tmp_path):
    monkeypatch.setenv(cfg.privacy.salt_env_var, "salt-A")
    run_pipeline(cfg, docs_dir=tmp_path / "docs")
    a = pd.read_parquet(tmp_path / "processed" / "features_train.parquet")["meta_order_key"]
    monkeypatch.setenv(cfg.privacy.salt_env_var, "salt-B")
    run_pipeline(cfg, docs_dir=tmp_path / "docs")
    b = pd.read_parquet(tmp_path / "processed" / "features_train.parquet")["meta_order_key"]
    assert not set(a) & set(b)


def test_loader_returns_x_y_meta_without_leakage_columns(run, tmp_path):
    for view in ("features", "model_ready"):
        features, y, meta = loader.load_split("train", view=view, processed_dir=tmp_path / "processed")
        assert len(features) == len(y) == len(meta)
        assert not any(c.startswith(("meta_", "y_")) for c in features.columns)
        assert "y_review_score" in meta.columns and "meta_label_date" in meta.columns
    with pytest.raises(ValueError):
        loader.load_split("holdout", processed_dir=tmp_path / "processed")


def test_every_feature_is_documented():
    dictionary = data_dictionary_markdown()
    for spec in FEATURES:
        assert f"`{spec.name}`" in dictionary and spec.description
    assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES))
