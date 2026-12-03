import numpy as np
import pandas as pd
from .settings import CONFIG, read
SPEC = read(CONFIG/"candidate.json")
ZONE = SPEC["timezone"]
START, TRAIN, SELECT, STOP = (pd.Timestamp(t, tz=ZONE) for t in
    ("2017-01-01",SPEC["training_freeze"],SPEC["selection_freeze"],SPEC["benchmark_end_exclusive"]))


def instants(s):
    return s.dt.tz_localize(ZONE, ambiguous="NaT", nonexistent="NaT") if s.dt.tz is None else s.dt.tz_convert(ZONE)


def allocate(meta, gap_days=0):
    """Return proposed membership and one mutually exclusive reason for each exclusion."""
    if gap_days not in SPEC["maturation_days"]:
        raise ValueError("Unreviewed maturation setting")
    p,h,a = (instants(meta[c]) for c in ("purchase_ts","carrier_handoff_ts","review_answer_ts"))
    gap = pd.Timedelta(days=gap_days)
    tests = [p.isna()|h.isna()|a.isna(), h.lt(p),a.le(h), h.lt(START)|h.ge(STOP),
             h.lt(TRAIN-gap)&a.ge(TRAIN), h.ge(TRAIN-gap)&h.lt(TRAIN),
             h.ge(TRAIN)&h.lt(SELECT-gap)&a.ge(SELECT),h.ge(SELECT-gap)&h.lt(SELECT),
             h.lt(TRAIN),h.lt(SELECT)]
    names=["unresolved_clock","handoff_before_purchase","answer_not_strictly_later","outside_handoff_window",
           "training_label_delayed","training_maturation_gap","validation_label_delayed","validation_maturation_gap",
           "train","val"]
    return pd.Series(np.select(tests,names,default="test"),index=meta.index,name="membership")
