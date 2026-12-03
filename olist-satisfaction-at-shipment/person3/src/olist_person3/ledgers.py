import numpy as np
import pandas as pd
from .settings import RAW, TEAM
from .release import team_source
from .protocols import instants

def source_base():
    team_source()
    from olist_pipeline import io, cleaning, features, history
    from olist_pipeline.config import load_config
    cfg=load_config(TEAM/"config/config.yaml")
    raw=io.load_raw_tables(RAW)
    orders=cleaning.clean_orders(raw["orders"])
    labels=cleaning.clean_reviews(raw["reviews"])
    base=features.build_order_base(orders,cleaning.clean_items(raw["items"]),
        cleaning.clean_products(raw["products"],raw["translation"]),cleaning.clean_payments(raw["payments"]),
        raw["customers"],raw["sellers"],cleaning.clean_geolocation(raw["geolocation"],cfg))
    if not base.order_id.is_unique or not labels.order_id.is_unique:
        raise ValueError("Raw grain violation")
    return base,labels,cfg


def clean_ledgers(base, labels):
    """Invalidate events using only evidence available at that event. Keep queries separate."""
    b=base.copy()
    for col in ("purchase_ts","carrier_ts","delivered_ts","est_ts","latest_shipping_limit"):
        b[col]=instants(b[col])
    # A handoff preceding checkout cannot describe that order at its recorded handoff.
    b["carrier_ts"]=b.carrier_ts.where(b.carrier_ts.ge(b.purchase_ts))
    b["delivered_ts"]=b.delivered_ts.where(b.delivered_ts.ge(b.carrier_ts))
    # Handoff performance uses elapsed time at the event; missing deadlines cannot establish lateness.
    b["handoff_days"]=(b.carrier_ts-b.purchase_ts).dt.total_seconds()/86400
    b.loc[b.latest_shipping_limit.isna(),"handoff_days"]=np.nan
    b["seller_late_handoff"]=b.carrier_ts.gt(b.latest_shipping_limit).where(b.latest_shipping_limit.notna())
    l=labels.merge(b[["order_id","carrier_ts"]],on="order_id",validate="one_to_one")
    l["review_answer_ts"]=instants(l.review_answer_ts)
    l=l.loc[l.review_answer_ts.gt(l.carrier_ts),labels.columns]
    return b,l


def join_signature(frame):
    # Hash content only to find candidate groups. Exact columns are independently checked below.
    normalized=frame.copy()
    for c in normalized.select_dtypes("floating"):
        normalized[c]=normalized[c].mask(normalized[c].isna(),np.nan).replace(-0.0,0.0)
    return pd.util.hash_pandas_object(normalized,index=False)
