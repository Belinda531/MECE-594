"""Key-aligned, version-pinned access to the authoritative two-part handoff."""
import sys
import numpy as np
import pandas as pd
from .settings import TEAM, KEY, SPLITS, sha, read, MANIFEST_SHA
META_FIELDS = ["meta_split","purchase_ts","carrier_handoff_ts","review_answer_ts","y_class","y_label",
               "flag_handoff_before_purchase","flag_approval_after_handoff","flag_delivered_before_handoff",
               "flag_any_timestamp_anomaly","flag_missing_approval","flag_review_before_delivery"]


def registry():
    return read(package_path("artifacts/feature_columns.json"))


def package_path(rel):
    if sha(TEAM/"MANIFEST.json") != MANIFEST_SHA:
        raise ValueError("Unapproved handoff version")
    p = TEAM/rel
    if sha(p) != read(TEAM/"MANIFEST.json")["files"][rel]["sha256"]:
        raise ValueError(f"Data version mismatch: {rel}")
    return p


def align(index, frame):
    if (frame.index.hasnans or not frame.index.is_unique or not index.is_unique
            or not index.sort_values().equals(frame.index.sort_values())):
        raise ValueError("Nonunique or unmatched order keys / data version")
    return frame.reindex(index)


def load_split(split, ready=False):
    if split not in SPLITS:
        raise ValueError("Unknown split")
    reg = registry()
    view = "model_ready" if ready else "features"
    path = package_path(f"data/processed/{view}_{split}.parquet")
    data = pd.read_parquet(path).set_index(KEY)
    if not data.index.to_series().str.fullmatch("[0-9a-f]{16}").fillna(False).all():
        raise ValueError("Invalid order key")
    names = reg["model_ready_columns" if ready else "features"]
    if list(data) != [*names,*[c for c in reg["meta_columns"] if c != KEY],*reg["target_columns"]]:
        raise ValueError("Unexpected predictor schema")
    meta = pd.read_parquet(package_path(f"data/metadata/metadata_{split}.parquet")).set_index(KEY)
    if list(meta) != META_FIELDS:
        raise ValueError("Unexpected temporal metadata schema")
    meta = align(data.index, meta)
    if not data.meta_split.eq(split).all() or not data.meta_split.equals(meta.meta_split):
        raise ValueError("Split mismatch")
    if not (data.y_class.equals(meta.y_class) and data.y_label.equals(meta.y_label)
            and data.y_review_score.map({1:0,2:0,3:1,4:2,5:2}).eq(data.y_class).all()
            and data.y_class.map({0:"Dissatisfied",1:"Neutral",2:"Satisfied"}).eq(data.y_label).all()
            and data.meta_purchase_date.eq(meta.purchase_ts.dt.normalize()).all()
            and data.meta_label_date.eq(meta.review_answer_ts.dt.normalize()).all()):
        raise ValueError("Target or temporal metadata mismatch")
    x = data[names]
    num = x.select_dtypes("number")
    if np.isinf(num.to_numpy(dtype=float)).any() or (ready and (x.isna().any().any() or num.shape != x.shape)):
        raise ValueError("Invalid numeric inputs")
    if not ready:
        cats = {c for c in names if reg["kinds"][c]=="categorical"}
        if set(x)-set(num) != cats:
            raise ValueError("Declared types differ")
    return data, meta


def team_source():
    source = str(TEAM/"src")
    for rel in read(TEAM/"MANIFEST.json")["files"]:
        if rel.startswith("src/") or rel=="config/config.yaml":
            package_path(rel)
    loaded = sys.modules.get("olist_pipeline")
    if loaded is not None:
        # An installed team checkout may differ in line endings from the ZIP.
        # Compare source text before reusing its already-imported implementation.
        from pathlib import Path
        installed = Path(loaded.__file__).resolve().parent
        for member in (TEAM/"src/olist_pipeline").glob("*.py"):
            actual = installed/member.name
            if not actual.is_file() or actual.read_text(encoding="utf-8-sig") != member.read_text(encoding="utf-8-sig"):
                raise ValueError("Loaded olist_pipeline differs from the verified handoff source")
    if source not in sys.path:
        sys.path.insert(0, source)
