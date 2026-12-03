"""Review frozen checkpoints on their common June validation cohort."""
from fractions import Fraction
from pathlib import Path
import numpy as np
import pandas as pd
from .settings import CONFIG,RUN, FROZEN,read,dump,sha,order_hash
from .evaluation import sensitivity,validation_metrics
from .refine import HERE,RESULT,BOOST,PAIRS,BASELINES
P4=RUN/"phase4_development"
ROOT=RUN
LABELS=("dissatisfied","neutral","satisfied")


def comparison():
    selected=read(P4/"review/selected_configurations.json")
    inv=pd.read_csv(P4/"review/model_inventory.csv").query("selected")
    items=[(m,"phase4",(ROOT/path).parent) for m,path in zip(inv.model,inv.local_path)]
    items.extend((m,variant,RESULT/variant/m) for variant,models in (("inner-rounds",BOOST),("customer-history",PAIRS)) for m in models)
    registry={}
    rows=[]; ties=[]; new=[]
    ref=None
    for m,variant,path in items:
        rec=read(path/"fit.json")
        k=rec["model"]
        if variant=="phase4" and (rec["params"]!=selected[m]["params"] or rec["model_sha256"]!=selected[m]["model_sha256"]):
            raise ValueError("Historical configuration mismatch")
        if sha(path/"model.joblib")!=rec["model_sha256"] or sha(path/"validation.parquet")!=rec["predictions_sha256"]:
            raise ValueError("Damaged checkpoint")
        f=pd.read_parquet(path/"validation.parquet")
        order=f.set_index("order_id").target.sort_index()
        if ref is None:
            ref=order
        pd.testing.assert_series_equal(order,ref)
        if order_hash(order.index)!=FROZEN["cohorts"]["val"]["ids_sha256"]:
            raise ValueError("Wrong validation population")
        metrics=validation_metrics(f)
        if metrics!=rec["metrics"] or not f.model_id.eq(k).all():
            raise ValueError("Changed metrics or prediction identity")
        if variant!="phase4":
            new.append(f)
        ncols=62 if variant=="customer-history" else 56
        rounds=rec.get("rounds",rec.get("best_rounds"))
        group="baseline" if m in BASELINES else "advanced"
        registry[k]=dict(base_model=m,variant=variant,feature_count=ncols,rounds=rounds,params=rec["params"],
                         model_path=(path/"model.joblib").relative_to(ROOT).as_posix(),sha256=rec["model_sha256"])
        row={"candidate":k,"model":m,"variant":variant,"family":group,"features":ncols,"rounds":rounds,
             "fit_seconds":rec["fit_seconds"],**{a:b for a,b in metrics.items() if a not in ("confusion_matrix","per_class","top_10_percent")}}
        row.update({"top10_"+a:b for a,b in metrics["top_10_percent"].items()})
        for i,label in enumerate(LABELS):
            row.update({label+"_"+a:b for a,b in metrics["per_class"][str(i)].items()})
        cm=np.array(metrics["confusion_matrix"])
        row.update({"neutral_to_"+label:int(cm[1,j]) for j,label in enumerate(LABELS)})
        row.update({label+"_to_neutral":int(cm[j,1]) for j,label in enumerate(LABELS)})
        tie=sensitivity(f)
        assert tie["queue_actual"]==row["top10_identified"]
        ties.append({"candidate":k,**tie})
        row["top10_guaranteed"]=tie["queue_min"]
        rows.append(row)
    table=pd.DataFrame(rows).sort_values(["macro_f1","dissatisfied_average_precision"],ascending=False,kind="stable")
    table.to_csv(HERE/"final_candidate_comparison.csv",index=False)
    pd.DataFrame(ties).to_csv(HERE/"outreach_tie_sensitivity.csv",index=False)
    pd.concat(new,ignore_index=True).to_parquet(HERE/"validation_predictions.parquet",index=False,compression="zstd")
    for variant,models,name in (("customer-history",PAIRS,"customer_history_comparison"),("inner-rounds",BOOST,"extended_round_comparison")):
        pairs=[]
        for m in models:
            base=table.loc[table.candidate.eq(m)].iloc[0]
            other=table.loc[table.candidate.eq(m+" / "+variant)].iloc[0]
            pair={"model":m,"control_features":56,"alternative_features":other.features,"control_rounds":base.rounds,
                  "alternative_rounds":other.rounds}
            if variant=="inner-rounds":
                stop=read(HERE/(m+"_inner.json"))
                pair.update(inner_best_log_loss=stop["minimum_log_loss"],inner_rounds_evaluated=stop["observed_rounds"])
            for col in ["macro_f1","dissatisfied_average_precision","log_loss","top10_identified","top10_contacted","top10_precision","top10_recall","top10_lift",
                        *[c+"_"+s for c in LABELS for s in ("precision","recall","f1","support")]]:
                pair["control_"+col]=base[col]
                pair["alternative_"+col]=other[col]
                pair["delta_"+col]=other[col]-base[col]
            pairs.append(pair)
        pd.DataFrame(pairs).to_csv(HERE/(name+".csv"),index=False)
    winners={"multiclass":table.iloc[0].candidate,"conventional_baseline":table.query("family=='baseline'").iloc[0].candidate,
             "risk":table.sort_values(["dissatisfied_average_precision","top10_precision"],ascending=False,kind="stable").iloc[0].candidate,
             "outreach":table.sort_values(["top10_guaranteed","dissatisfied_average_precision"],ascending=False,kind="stable").iloc[0].candidate}
    dump(HERE/"frozen_candidates.json",{"selected":winners,"candidates":registry,"protocol_sha256":sha(CONFIG/"protocol.json")})


if __name__=="__main__":
    comparison()
