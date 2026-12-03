"""Cross-check the public aggregate evidence without accessing individual predictions."""
from pathlib import Path

import numpy as np
import pandas as pd

from olist_person3.settings import COMMON, FROZEN, INVENTORY, WIDE

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results" / "evaluation"
CLASSES = ["Dissatisfied", "Neutral", "Satisfied"]


def test_published_schema_and_roles():
    dictionary = pd.read_csv(PROJECT / "FEATURES.csv")
    assert dictionary["feature"].tolist() == WIDE
    assert dictionary.loc[dictionary["use"] == "common", "feature"].tolist() == COMMON
    assert dictionary.set_index("feature")["group"].to_dict() == {
        name: spec["group"] for name, spec in FROZEN["registry"].items()
    }
    comparison = pd.read_csv(RESULTS / "comparison.csv")
    counts = comparison.groupby("model").split.nunique()
    assert len(comparison) == 28 and len(counts) == 14 and counts.eq(2).all()
    assert set(INVENTORY["selected"].values()) <= set(counts.index)


def test_published_scores_reconcile_with_counts():
    comparison = pd.read_csv(RESULTS / "comparison.csv").set_index(["model", "split"])
    confusion = pd.read_csv(RESULTS / "confusion.csv").set_index(["model", "split"])
    classes = pd.read_csv(RESULTS / "per_class.csv").set_index(["model", "split"])
    ties = pd.read_csv(RESULTS / "ties.csv").set_index(["model", "split"])
    for key, row in comparison.iterrows():
        matrix = confusion.loc[key].set_index("actual").loc[CLASSES, CLASSES].to_numpy()
        support = matrix.sum(axis=1)
        assert matrix.sum() == row.n
        f1 = 2 * matrix.diagonal() / (support + matrix.sum(axis=0))
        np.testing.assert_allclose(f1.mean(), row.macro_f1, atol=1e-12)
        per_class = classes.loc[key].set_index("class").loc[CLASSES]
        np.testing.assert_array_equal(support, per_class.support)
        np.testing.assert_allclose(f1, per_class.f1, atol=1e-12)
        assert row.top10_contacted == (row.n + 9) // 10
        assert row.top10_identified == ties.loc[key, "queue_actual"]
        assert row.top10_dissatisfied_total == support[0]
        np.testing.assert_allclose(row.top10_precision, row.top10_identified / row.top10_contacted)
        np.testing.assert_allclose(row.top10_recall, row.top10_identified / support[0])
        np.testing.assert_allclose(row.top10_lift, row.top10_precision / (support[0] / row.n))

