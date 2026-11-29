"""Privacy: pseudonymisation, PII guards and data minimisation."""

from __future__ import annotations

import pandas as pd
import pytest

from olist_pipeline import io, privacy
from olist_pipeline.registry import FEATURE_NAMES, META_COLUMNS, TARGET_COLUMNS


def test_pseudonymize_is_deterministic_and_salted():
    s = pd.Series(["a", "b", "a", None])
    one = privacy.pseudonymize(s, "salt-1", "order")
    two = privacy.pseudonymize(s, "salt-1", "order")
    other_salt = privacy.pseudonymize(s, "salt-2", "order")
    other_ns = privacy.pseudonymize(s, "salt-1", "seller")
    assert one.tolist()[:3] == two.tolist()[:3]
    assert one.iloc[0] == one.iloc[2] and one.iloc[0] != one.iloc[1]
    assert one.iloc[0] != other_salt.iloc[0]
    assert one.iloc[0] != other_ns.iloc[0]
    assert pd.isna(one.iloc[3])
    assert len(one.iloc[0]) == 16 and "a" != one.iloc[0]


def test_get_salt_reads_environment(monkeypatch):
    monkeypatch.setenv("MY_SALT", "secret")
    assert privacy.get_salt("MY_SALT") == "secret"
    monkeypatch.delenv("MY_SALT")
    assert privacy.get_salt("MY_SALT") == privacy.INSECURE_DEFAULT_SALT


@pytest.mark.parametrize(
    "column",
    [
        "order_id",
        "customer_unique_id",
        "seller_id",
        "customer_zip_code_prefix",
        "seller_city",
        "review_comment_message",
        "geolocation_lat",
        "review_id",
    ],
)
def test_forbidden_columns_are_flagged(column):
    assert privacy.find_forbidden_columns([column]) == [column]


def test_published_columns_are_clean():
    assert privacy.find_forbidden_columns(FEATURE_NAMES + META_COLUMNS + TARGET_COLUMNS) == []


def test_assert_no_pii_raises():
    with pytest.raises(ValueError, match="customer_unique_id"):
        privacy.assert_no_pii(pd.DataFrame({"customer_unique_id": [1]}))


def test_k_anonymity_report_counts_small_groups():
    df = pd.DataFrame({"a": ["x", "x", "x", "y", "z"], "b": [1, 1, 1, 2, 3]})
    r = privacy.k_anonymity_report(df, ["a", "b"], k=2)
    assert r["min_group_size"] == 1 and r["groups_below_k"] == 2 and r["rows_below_k"] == 2
    assert r["share_rows_below_k"] == pytest.approx(0.4)


def test_text_and_city_columns_are_never_loaded(raw_dir):
    tables = io.load_raw_tables(raw_dir)
    assert "review_comment_message" not in tables["reviews"].columns
    assert "review_comment_title" not in tables["reviews"].columns
    assert "review_id" not in tables["reviews"].columns
    assert "customer_city" not in tables["customers"].columns
    assert "seller_city" not in tables["sellers"].columns
    assert "geolocation_city" not in tables["geolocation"].columns
    assert "product_category_name" in tables["translation"].columns  # BOM stripped
