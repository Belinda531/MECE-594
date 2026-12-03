"""Frozen historical evaluation and private outreach exports."""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from .settings import RUN, ROLES, INVENTORY,FROZEN,MANIFEST_SHA,WIDE,read,dump,sha,order_hash
from .protocols import SELECT,STOP
from .cohorts import prepared,model_for,CACHE
from .training import restored_probabilities
from .evaluation import predictions,metrics,validation_metrics,PROBS,SPLIT,sensitivity
OUT=RUN/"evaluation"
LABELS=["Dissatisfied","Neutral","Satisfied"]
MODELS=[name for name,r in INVENTORY["candidates"].items() if r["variant"]=="phase4" or name in ROLES.values()]
def historical_frame(name,part):
    if (name not in MODELS or part.name!="test" or order_hash(part.X.index)!=FROZEN["reserved"]["sorted_release_order_set_sha256"]
            or not part.X.index.equals(part.y.index) or not part.X.index.is_unique or list(part.X)!=WIDE
            or not part.audit.index.equals(part.X.index)
            or not (part.audit.handoff_at.ge(SELECT)&part.audit.handoff_at.lt(STOP)&
                    part.audit.review_answered_at.gt(part.audit.handoff_at)).all()):
        raise ValueError("Inference requires the frozen historical population and checkpoint")
    model,cols,_=model_for(name)
    return predictions(part,restored_probabilities(model,part.X[cols]),name)


def regional(frame,part):
    f=frame.join(part.X.customer_region.rename("region"),on="order_id")
    result=[]
    for region,g in f.groupby("region",dropna=False):
        y=g.target
        cm=g.predicted_class
        q=g.top_10_percent
        d=y.eq(0)
        tp=int((q&d).sum())
        result.append(dict(region=region,n=len(g),dissatisfied=int(d.sum()),neutral=int(y.eq(1).sum()),
            satisfied=int(y.eq(2).sum()),macro_f1=f1_score(y,cm,labels=[0,1,2],average="macro",zero_division=0),
            dissatisfied_recall=(d&cm.eq(0)).sum()/d.sum() if d.any() else None,
            contacted=int(q.sum()),identified=tp,contact_precision=tp/q.sum() if q.any() else None,
            small_positive_support=bool(d.sum()<30 or y.eq(1).sum()<30)))
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parts,_=prepared()
    val,test=parts["validation"],parts["test"]
    # All validation replays must pass before opening a holdout prediction checkpoint.
    replay={}
    for name in MODELS:
        model,cols,source=model_for(name)
        archive=pd.read_parquet(source/"validation.parquet").set_index("order_id")
        if not archive.index.is_unique or set(archive.index)!=set(val.y.index) or not archive.target.reindex(val.y.index).eq(val.y).all():
            raise ValueError("Archived validation population differs")
        x=val.X[cols].sample(64,random_state=594)
        err=float(np.max(np.abs(restored_probabilities(model,x).to_numpy()-archive.loc[x.index,list(PROBS)].to_numpy())))
        if err>1e-10:
            raise ValueError("Validation replay failed")
        replay[name]=err
    dump(OUT/"checkpoint_verification.json",replay)
    results=[];per_class=[];cm=[];ties=[];regions=[]
    exports=[];handoff=[]
    for i,name in enumerate(MODELS):
        model,cols,source=model_for(name)
        cached=OUT/f"checkpoint_{i:02d}"
        if not cached.exists():
            with tempfile.TemporaryDirectory(dir=OUT) as td:
                stage=Path(td)/"fit"
                stage.mkdir()
                h=historical_frame(name,test)
                h.to_parquet(stage/"predictions.parquet",index=False)
                dump(stage/"manifest.json",{"model":name,"checkpoint":INVENTORY["candidates"][name]["sha256"],
                     "cache":sha(CACHE/"manifest.json"),"output":sha(stage/"predictions.parquet")})
                stage.rename(cached)
        m=read(cached/"manifest.json")
        if m!={"model":name,"checkpoint":INVENTORY["candidates"][name]["sha256"],"cache":sha(CACHE/"manifest.json"),
               "output":sha(cached/"predictions.parquet")}:
            raise ValueError("Cached inference differs")
        for key,path in (("test",cached/"predictions.parquet"),("validation",source/"validation.parquet")):
            f=pd.read_parquet(path)
            part=parts[key]
            if not f.split.eq(key).all() or not f.model_id.eq(name).all() or not f.set_index("order_id").target.sort_index().equals(part.y.sort_index().rename_axis("order_id")):
                raise ValueError("Prediction target or partition mismatch")
            stat=metrics(f)
            if key=="validation" and stat!=validation_metrics(f):
                raise ValueError("Shared scorer parity failed")
            ident=dict(model=name,split=SPLIT[key])
            results.append({**ident,**{k:v for k,v in stat.items() if k not in ("per_class","confusion_matrix","top_10_percent")},
                            **{"top10_"+k:v for k,v in stat["top_10_percent"].items()}})
            for c,cl in enumerate(LABELS):
                per_class.append({**ident,"class":cl,**stat["per_class"][str(c)]})
                cm.append({**ident,"actual":cl,**dict(zip(LABELS,stat["confusion_matrix"][c]))})
            ties.append({**ident,**sensitivity(f)})
            if name in (ROLES["multiclass"],ROLES["outreach"]) and key=="test":
                regions.extend({**ident,**rec} for rec in regional(f,part))
            f=f.assign(split=SPLIT[key],release_id=MANIFEST_SHA,actual_label=f.target.map(dict(enumerate(LABELS))),
                       predicted_label=f.predicted_class.map(dict(enumerate(LABELS))))
            if key=="test":
                exports.append(f)
            if name in ROLES.values():
                handoff.append(f.assign(role=next(role for role,n in ROLES.items() if n==name)))
    for rows,file in ((results,"comparison"),(per_class,"per_class"),(cm,"confusion"),(ties,"ties"),(regions,"regions")):
        pd.DataFrame(rows).to_csv(OUT/(file+".csv"),index=False)
    pd.concat(exports).to_parquet(OUT/"historical_predictions.parquet",compression="zstd",index=False)
    pd.concat(handoff).to_parquet(OUT/"ana_predictions.parquet",compression="zstd",index=False)
    dump(OUT/"inventory.json",{"roles":ROLES,"models":{n:INVENTORY["candidates"][n] for n in MODELS},
                              "release_id":MANIFEST_SHA,"holdout_id_sha256":order_hash(test.y.index),"features":WIDE})
    print(len(MODELS),"models evaluated")


if __name__=="__main__":
    main()
