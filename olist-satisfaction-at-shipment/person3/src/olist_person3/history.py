import pandas as pd

def prior_events(queries, events, entity, event_time, measures=(), *, purchases=False):
    """Return prefix statistics at handoff. One source event per order and ledger."""
    source = events.dropna(subset=[entity, event_time, *measures]).copy()
    if source.order_id.duplicated().any():
        raise ValueError("History ledger has duplicate order events")
    source = source.sort_values([event_time, "order_id"])
    grouped = source.groupby(entity, sort=False)
    source["n"] = grouped.cumcount() + 1
    source["previous_time"] = grouped[event_time].shift()
    for col in measures:
        source[col] = grouped[col].cumsum()
    source = source.rename(columns={"order_id": "event_order", event_time: "last_at"})
    cols = [entity, "event_order", "last_at", "n", "previous_time", *measures]
    q = queries.dropna(subset=[entity, "handoff_at"]).sort_values(["handoff_at", "order_id"])
    out = pd.merge_asof(q, source[cols], left_on="handoff_at", right_on="last_at", by=entity,
                        allow_exact_matches=False, direction="backward").set_index("order_id")
    out["n"] = out.n.fillna(0)
    if purchases:
        if measures:
            raise ValueError("Purchase ledger only supplies counts and recency")
        # The current purchase is usually in the prefix, even if another purchase is newer.
        own = source.set_index("event_order")["last_at"].reindex(out.index)
        out["n"] -= (own < out.handoff_at).astype(int)
        latest_is_self = out.event_order.eq(out.index.to_series())
        out["last_at"] = out.last_at.mask(latest_is_self, out.previous_time)
    elif out.event_order.eq(out.index.to_series()).any():
        raise ValueError("Current outcome entered historical prefix")
    for col in measures:
        out[col] = out[col] / out.n.where(out.n > 0)
    if ((out.last_at >= out.handoff_at).any() or (out.n < 0).any()
            or not out.last_at.notna().equals(out.n.gt(0))):
        raise ValueError("Invalid historical availability or count")
    return out[["n", "last_at", *measures]].reindex(queries.order_id)
