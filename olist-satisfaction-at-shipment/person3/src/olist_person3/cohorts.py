"""Prepare and verify the approved order-level partitions in a private run directory."""
from pathlib import Path
import tempfile,hashlib
import pandas as pd
import joblib
from .settings import CONFIG, RUN, CHECKPOINT_ROOT, FROZEN, INVENTORY, MANIFEST_SHA, read, dump, sha, order_hash, COMMON, WIDE
from .release import team_source, load_split, SPLITS, registry
from .ledgers import source_base, clean_ledgers
from .protocols import allocate, instants, SELECT, STOP
from .integration import checkpoint_keys, invariant_transfer, customer_extension, Development
from .data import Partition
CACHE=RUN/"cache"
def refine_keys(ls,rs,rows,base):
    """Resolve additional simultaneous holdout orders by booked amounts and observable approval."""
    cols=["approval_known_at_handoff","approval_lag_hours","total_price","total_freight"]
    left=rows.loc[ls.index,cols].copy()
    right=base.set_index("order_id").loc[rs.index,cols].astype(left.dtypes.to_dict())
    for frame,keys in ((left,ls),(right,rs)):
        frame[["total_price","total_freight"]]=frame[["total_price","total_freight"]].round(2)
        frame["checkpoint_group"]=keys
    codes,_=pd.MultiIndex.from_frame(pd.concat([left,right])).factorize(sort=False)
    left_key=pd.Series(codes[:len(ls)],index=ls.index)
    right_key=pd.Series(codes[len(ls):],index=rs.index)
    if not left_key.isin(right_key).all():
        raise ValueError("No checkpoint-only raw match")
    return left_key,right_key[right_key.isin(left_key)]


def build():
    """Extend the frozen development assembly to the allocated historical handoffs."""
    team_source()
    from olist_pipeline.history import add_history_features
    base,labels,cfg=source_base()
    views,metadata=zip(*(load_split(split) for split in SPLITS))
    rows,meta=pd.concat(views),pd.concat(metadata)
    if not rows.index.is_unique:
        raise ValueError("Cross-split order overlap")
    b,l=clean_ledgers(base,labels)
    membership=allocate(meta,0)
    idx=membership[membership.isin(["train","val","test"])].index
    ls,rs=checkpoint_keys(base,meta.loc[idx],rows.loc[idx])
    ls,rs=refine_keys(ls,rs,rows,base)
    reg=registry()
    proposal=read(CONFIG/"candidate.json")
    names=[c for c in reg["features"] if c not in proposal["withhold_by_default"]]
    X=rows.loc[idx,names].copy()
    hist=add_history_features(b,l,cfg).set_index("order_id").drop(columns="customer_prior_orders")
    X[hist.columns]=invariant_transfer(hist,ls,rs)
    # Future approval and pre-purchase approval cannot supply an observed lag.
    approved=instants(base.approved_ts)
    valid=approved.ge(b.purchase_ts)&approved.le(b.carrier_ts)
    day=pd.Timedelta(days=1)
    timing=pd.DataFrame({"approval_known_at_handoff":valid.astype(int),
             "approval_lag_hours":((approved-b.purchase_ts).dt.total_seconds()/3600).where(valid),
             "promised_days":(b.est_ts-b.purchase_ts)/day,
             "shipping_limit_slack_days":(b.latest_shipping_limit-b.purchase_ts)/day,
             "handoff_days":(b.carrier_ts-b.purchase_ts)/day,
             "days_left_after_handoff":(b.est_ts-b.carrier_ts)/day,
             "handoff_vs_limit_days":(b.carrier_ts-b.latest_shipping_limit)/day,
             "seller_late_handoff":b.seller_late_handoff.astype(float)},index=base.index)
    timing.index=base.order_id
    X[timing.columns]=invariant_transfer(timing,ls,rs)
    features={c:{"type":"categorical" if reg["kinds"][c]=="categorical" else "numeric","group":reg["groups"][c]} for c in X}
    for c in hist:
        features[c]["group"]=c.split("_hist_",1)[0]+"_history"
    for c in ("n_items","n_distinct_products","n_sellers","multi_seller"):
        features[c]["group"]="order_complexity"
    for c in ("purchase_hour","purchase_dow","purchase_month","is_weekend","is_black_friday_week"):
        features[c]["group"]="calendar"
    audit=pd.DataFrame({"handoff_at":instants(meta.loc[idx,"carrier_handoff_ts"]),
                        "review_answered_at":instants(meta.loc[idx,"review_answer_ts"])})
    extra=invariant_transfer(customer_extension(b,l),ls,rs)
    for c in proposal["optional_customer_history"]:
        stamp="customer_rating_known_at" if c in ("customer_prior_rating_mean","customer_prior_low_rate","customer_prior_rated_count") else "customer_purchase_known_at"
        features[c]={"type":"numeric","group":"customer_history","available_at":stamp}
        X[c],audit[stamp]=extra[c],extra[stamp]
        if (audit[stamp]>=audit.handoff_at).any():
            raise ValueError("Non-prior event in customer extension")
    def part(split,name):
        ids=audit.loc[membership.loc[idx].eq(split)].sort_values("handoff_at",kind="stable").index
        return Partition(name,X.loc[ids],meta.loc[ids,"y_class"],audit.loc[ids])
    return {key:part(split,key) for split,key in (("train","train"),("val","validation"),("test","test"))},features


def verify(parts,features):
    if list(features)!=WIDE or features!=FROZEN["registry"]:
        raise ValueError("Feature registry differs")
    seen=set()
    for key,p in parts.items():
        idx=p.X.index
        if list(p.X)!=WIDE or not idx.equals(p.y.index) or not idx.equals(p.audit.index) or not idx.is_unique or seen.intersection(idx):
            raise ValueError("Misaligned or overlapping order IDs")
        seen.update(idx)
        if key=="test":
            if (len(idx)!=12917 or order_hash(idx)!=FROZEN["reserved"]["sorted_release_order_set_sha256"] or
                not (p.audit.handoff_at.ge(SELECT)&p.audit.handoff_at.lt(STOP)&p.audit.review_answered_at.gt(p.audit.handoff_at)).all()):
                raise ValueError("Historical holdout mismatch")
        else:
            expected=FROZEN["cohorts"]["train" if key=="train" else "val"]
            values=p.X[COMMON].join(p.y.rename("target")).sort_index()
            if hashlib.sha256(pd.util.hash_pandas_object(values,index=True).values.tobytes()).hexdigest()!=expected["values_sha256"]:
                raise ValueError("Development observations differ")
        for c in ("customer_purchase_known_at","customer_rating_known_at"):
            if p.audit[c].ge(p.audit.handoff_at).any():
                raise ValueError("Non-prior customer event")


def prepared():
    team_source()
    RUN.mkdir(parents=True,exist_ok=True)
    if not CACHE.exists():
        parts,features=build()
        verify(parts,features)
        with tempfile.TemporaryDirectory(dir=RUN) as td:
            stage=Path(td)/"prepared"
            stage.mkdir()
            joblib.dump((parts,features),stage/"features.joblib",compress=2)
            dump(stage/"manifest.json",{"sha256":sha(stage/"features.joblib"),"release":MANIFEST_SHA,"adapter":sha(Path(__file__))})
            stage.rename(CACHE)
    m=read(CACHE/"manifest.json")
    if (m["release"]!=MANIFEST_SHA or m["adapter"]!=sha(Path(__file__)) or sha(CACHE/"features.joblib")!=m["sha256"]):
        raise ValueError("Feature cache differs from its manifest")
    parts,features=joblib.load(CACHE/"features.joblib")
    verify(parts,features)
    return parts,features


def model_for(name):
    rec=INVENTORY["candidates"][name]
    path=CHECKPOINT_ROOT/rec["model_path"]
    if sha(path)!=rec["sha256"]:
        raise ValueError("Frozen checkpoint mismatch")
    model=joblib.load(path)
    cols=COMMON if rec["feature_count"]==56 else WIDE
    actual=model[0].feature_names_in_ if isinstance(model,tuple) else model.inputs.names
    if list(actual)!=cols:
        raise ValueError("Checkpoint feature order differs")
    return model,cols,path.parent
def development(gap_days=0, *, customer_history=False):
    if gap_days != 0:
        raise ValueError("Frozen protocol requires zero maturation gap")
    from .settings import TEAM
    team_source()
    from olist_pipeline.config import load_config
    parts,features=prepared()
    cols=WIDE if customer_history else COMMON
    return Development(parts["train"].subset(cols),parts["validation"].subset(cols),
                       {c:features[c] for c in cols},load_config(TEAM/"config/config.yaml"))

if __name__=="__main__":
    print({k:len(p.y) for k,p in prepared()[0].items()})
