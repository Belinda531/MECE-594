"""Fixed-setting grouped feature removals, evaluated only on June validation."""
from time import perf_counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from .settings import RUN,ROLES
from .cohorts import COMMON,INVENTORY,prepared,model_for,read,dump
from .models import train
from .evaluation import predictions,validation_metrics
from .data import check_development_splits

OUT=RUN/"ablation"
BLOCKS={"Order and monetary":{"order_complexity","Price and payment"},"Product attributes":{"Product"},
        "Timing and promises":{"calendar","Time and logistics"},"Geography":{"Geography"},
        "All histories":{"seller_history","category_history","state_history","platform_history"}}


def groups(features):
    result={g:[c for c in COMMON if features[c]["group"] in tags] for g,tags in BLOCKS.items()}
    members=sum(result.values(),[])
    if len(members)!=56 or set(members)!=set(COMMON) or not all(result.values()):
        raise ValueError("Incomplete or overlapping ablation groups")
    return result


def row(m):
    t=m["top_10_percent"]
    return {"macro_f1":m["macro_f1"],"dissatisfied_ap":m["dissatisfied_average_precision"],
            **{k:t[k] for k in ("contacted","identified","precision","recall","lift")}}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parts,features=prepared()
    tr,val=parts["train"],parts["validation"]
    check_development_splits(tr,val)
    name=ROLES["multiclass"]
    _,_,where=model_for(name)
    base=row(validation_metrics(pd.read_parquet(where/"validation.parquet")))
    membership=groups(features)
    for entity in ("seller","category","state","platform"):
        membership[entity.title()+" history"]=[c for c in COMMON if features[c]["group"]==entity+"_history"]
    dump(OUT/"groups.json",membership)
    results=[{"removed":"None","features":56,**base}]
    for i,(g,drop) in enumerate(membership.items()):
        path=OUT/f"removal_{i}.json"
        if not path.exists():
            keep=[c for c in COMMON if c not in drop]
            tick=perf_counter()
            model=train(tr.subset(keep),features,"lightgbm","balanced",INVENTORY["candidates"][name]["params"],594,4)
            pred=predictions(val.subset(keep),model.predict_proba(val.X[keep]),"without "+g)
            result={"removed":g,"features":len(keep),"seconds":perf_counter()-tick,**row(validation_metrics(pred))}
            dump(path.with_suffix(".tmp"),result)
            path.with_suffix(".tmp").replace(path)
        results.append(read(path))
    df=pd.DataFrame(results)
    for k in base:
        df["delta_"+k]=df[k]-base[k]
    df.to_csv(OUT/"ablation.csv",index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,5.5),layout="constrained",sharey=True)
    for ax,k,title in zip(axes,("macro_f1","dissatisfied_ap","identified"),("Macro-F1","Dissatisfied AP","Identified in 411 contacts")):
        v=df["delta_"+k][1:]
        ax.barh(df.removed[1:],v,color=["#22665e" if x>=0 else "#ac533c" for x in v])
        ax.axvline(0,color="black",lw=.8); ax.set_title(title); ax.set_xlabel("Change after removal")
    fig.suptitle("June validation · change from the full 500-round model")
    fig.savefig(OUT/"group_removals.png",dpi=170);plt.close(fig)


if __name__=="__main__":
    main()
