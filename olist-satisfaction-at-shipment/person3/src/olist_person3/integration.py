from dataclasses import dataclass
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from .settings import CONFIG,read
from .release import registry
from .ledgers import join_signature
from .data import Partition,check_development_splits
from .protocols import START,TRAIN,SELECT
from .history import prior_events

BASELINES = ("Majority Class","Unweighted Logistic Regression","Weighted Logistic Regression",
             "Unweighted Shallow Decision Tree","Weighted Shallow Decision Tree","Random Forest")


def baseline(name):
    if name==BASELINES[0]:
        return DummyClassifier(strategy="most_frequent")
    if name in BASELINES[1:3]:
        return LogisticRegression(max_iter=2000,class_weight="balanced" if name==BASELINES[2] else None)
    if name in BASELINES[3:5]:
        return DecisionTreeClassifier(max_depth=4,random_state=42,class_weight="balanced" if name==BASELINES[4] else None)
    if name==BASELINES[5]:
        return RandomForestClassifier(n_estimators=100,random_state=42,class_weight=None,n_jobs=-1)
    raise ValueError("Unknown baseline configuration")


CHECKPOINT_FIELDS = ("n_items", "n_distinct_products", "n_sellers", "seller_state", "customer_state",
    "product_category", "promised_days", "shipping_limit_slack_days", "max_item_price", "total_weight_g",
    "total_volume_cm3", "photos_mean", "name_length_mean", "description_length_mean")


def checkpoint_keys(base, meta, features):
    """Confirm exact checkpoint fields within each hash group. No target, answer time or history."""
    left=meta[["purchase_ts","carrier_handoff_ts"]].join(features[list(CHECKPOINT_FIELDS)],validate="one_to_one")
    right=base.rename(columns={"carrier_ts":"carrier_handoff_ts"}).set_index("order_id")[left.columns]
    right=right.astype(left.dtypes.to_dict())
    ls,rs=join_signature(left),join_signature(right)
    matched=rs.isin(ls)
    groups=pd.concat([left.assign(signature=ls),right.loc[matched].assign(signature=rs[matched])])
    if not ls.isin(rs).all() or groups.groupby("signature").nunique(dropna=False).gt(1).any().any():
        raise ValueError("Unmatched or colliding checkpoint signature")
    return ls,rs[matched]


def invariant_transfer(values,ls,rs):
    """For indistinguishable raw rows transfer group-constant values only."""
    if not rs.index.isin(values.index).all() or not ls.isin(rs).all():
        raise ValueError("Missing checkpoint rows")
    joined=values.loc[rs.index].assign(_signature=rs)
    duplicate=joined[joined._signature.duplicated(False)]
    if not duplicate.empty and duplicate.groupby("_signature").nunique(dropna=False).gt(1).any().any():
        raise ValueError("Ambiguous raw rows differ on candidate features; joint extension not available")
    result=joined.drop_duplicates("_signature").set_index("_signature").loc[ls].copy()
    result.index=ls.index
    return result


def customer_extension(b,l):
    query=b.dropna(subset=["carrier_ts"])[["order_id","customer_unique_id","carrier_ts"]].rename(columns={"carrier_ts":"handoff_at"})
    p=prior_events(query,b,"customer_unique_id","purchase_ts",purchases=True)
    records=b[["order_id","customer_unique_id","carrier_ts"]].merge(l,on="order_id",validate="one_to_one")
    records=records.loc[records.review_answer_ts.gt(records.carrier_ts)].assign(low=lambda d:d.review_score.le(2))
    r=prior_events(query,records,"customer_unique_id","review_answer_ts",["review_score","low"])
    return pd.DataFrame({"customer_prior_count":p.n,"customer_returning":p.n.gt(0).where(p.n.notna()).astype(float),
        "customer_recency_days":(query.set_index("order_id").handoff_at-p.last_at).dt.total_seconds()/86400,
        "customer_prior_rating_mean":r.review_score,"customer_prior_low_rate":r.low,"customer_prior_rated_count":r.n,
        "customer_purchase_known_at":p.last_at,"customer_rating_known_at":r.last_at})


@dataclass
class Development:
    training: Partition
    validation: Partition
    features: dict
    config: object
    linkage_counts: dict | None = None


def fit_baseline_transform(training,cfg):
    """Same team transformations, filtered to the shared inputs, fitted on this fold only."""
    from olist_pipeline.preprocessing import build_preprocessor
    if training.name!="train":
        raise ValueError("Fit only on training")
    transformer=build_preprocessor(cfg)
    known=set()
    blocks=[]
    for name,steps,cols in transformer.transformers:
        selected=[c for c in cols if c in training.X and c!="seller_late_handoff"]
        # Its corrected value is unknown when a dispatch deadline is missing.
        if name=="num" and "seller_late_handoff" in training.X:
            selected.append("seller_late_handoff")
        known.update(selected)
        blocks.append((name,steps,selected))
    # Optional numeric customer fields use the ordinary numeric pipeline.
    extra=[c for c in training.X if c not in known]
    if set(extra)-set(read(CONFIG/"candidate.json")["optional_customer_history"]):
        raise ValueError("Unregistered baseline input")
    for name,_,cols in blocks:
        if name=="num":
            cols.extend(extra)
    transformer.transformers=blocks
    return transformer.fit(training.X)


def check_candidate(dev):
    tr,val=dev.training,dev.validation
    check_development_splits(tr,val)
    spec=read(CONFIG/"candidate.json")
    allowed=(set(registry()["features"])-set(spec["withhold_by_default"]))|set(spec["optional_customer_history"])
    if set(dev.features)-allowed:
        raise ValueError("Forbidden or unregistered development predictor")
    for part,start,end in ((tr,START,TRAIN),(val,TRAIN,SELECT)):
        if (list(part.X)!=list(dev.features) or not part.y.index.equals(part.X.index)
                or not part.y.isin([0,1,2]).all() or part.X.empty):
            raise ValueError("Mismatched development feature or target contract")
        h,a=part.audit.handoff_at,part.audit.review_answered_at
        if not (h.ge(start)&h.lt(end)&a.gt(h)&a.lt(end)).all():
            raise ValueError("Order outside prospective development freeze")
