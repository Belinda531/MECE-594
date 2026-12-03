"""Frozen public configuration and private workspace paths."""
import hashlib
import json
import os
from pathlib import Path

CONFIG=Path(__file__).parent/"config"
RUN=Path(os.environ.get("OLIST_RUN_DIR","private_runs")).resolve()
TEAM=Path(os.environ.get("OLIST_RELEASE_DIR","private_inputs/olist_person3_handoff")).resolve()
RAW=Path(os.environ.get("OLIST_RAW_DIR","data/raw")).resolve()
CHECKPOINT_ROOT=Path(os.environ.get("OLIST_CHECKPOINT_ROOT","private_inputs/checkpoints")).resolve()
SPLITS=("train","val","test")
KEY="meta_order_key"
def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str)+"\n", encoding="utf-8")


def frozen(file, obj):
    if file.exists() and read(file)!=obj:
        raise ValueError(f"Refusing to mix incompatible experiments in {file.parent}")
    if not file.exists():
        tmp=file.with_suffix(".tmp")
        dump(tmp,obj)
        tmp.replace(file)


def order_hash(index):
    return hashlib.sha256("\n".join(sorted(index)).encode("ascii")).hexdigest()
FROZEN=read(CONFIG/"protocol.json")
MANIFEST_SHA=FROZEN["handoff_manifest_sha256"]
INVENTORY=read(CONFIG/"models.json")
COMMON=FROZEN["feature_order"]
WIDE=list(FROZEN["registry"])
ROLES={**INVENTORY["selected"],"tree_comparator":"Unweighted Shallow Decision Tree"}
