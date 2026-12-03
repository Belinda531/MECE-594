"""Validate every fit checkpoint and summarize the fixed initial five-trial studies."""
from pathlib import Path
import json
import os
import tempfile
import zipfile

import pandas as pd
from sklearn.metrics import log_loss
from .training import BACKENDS,BASELINES,CFG,OUT,validation_metrics
from .settings import RUN, FROZEN, dump, order_hash, read, sha
ROOT=RUN
HERE=OUT.parent

EXPORT=HERE/"review"
LABELS=["Dissatisfied","Neutral","Satisfied"]


def priority(record):
    m=record["metrics"]
    return (m["macro_f1"],m["dissatisfied_average_precision"],-record.get("trial",0))


def collect():
    groups=[[(OUT/"baselines"/str(i))] for i in range(len(BASELINES))]
    groups.extend([OUT/"studies"/f"{b}-{w}"/f"{n:03d}" for n in range(CFG["trials_per_variant"])]
                  for b in BACKENDS for w in ("unweighted","balanced"))
    freeze=FROZEN
    key_digest=freeze["cohorts"]["val"]["ids_sha256"]
    metrics_rows,classes,confusion,trials,inventory=[],[],[],[],[]
    frames,configs=[],{}
    common=None
    for paths in groups:
        records=[]
        for path in paths:
            rec=read(path/"fit.json")
            for name,key in (("model.joblib","model_sha256"),("validation.parquet","predictions_sha256")):
                if sha(path/name)!=rec[key]:
                    raise ValueError(f"Damaged checkpoint {path.name}/{name}")
            records.append(rec)
        best=max(range(len(records)),key=lambda i:priority(records[i]))
        r=records[best]
        model=r["model"]
        p=pd.read_parquet(paths[best]/"validation.parquet")
        if order_hash(p.order_id)!=key_digest or validation_metrics(p)!=r["metrics"]:
            raise ValueError("Export or cohort mismatch")
        labels=p.set_index("order_id").target.sort_index()
        if common is not None:
            pd.testing.assert_series_equal(labels,common)
        common=labels
        p["true_label"]=p.target.map(dict(enumerate(LABELS)))
        p["predicted_label"]=p.predicted_class.map(dict(enumerate(LABELS)))
        frames.append(p)
        m=r["metrics"]
        probabilities=p[["p_dissatisfied","p_neutral","p_satisfied"]]
        sums=probabilities.sum(axis=1)
        normalized_loss=log_loss(p.target,probabilities.div(sums,axis=0),labels=[0,1,2])
        row={"model":model,"family":r["family"],**{k:v for k,v in m.items() if k not in ("per_class","confusion_matrix","top_10_percent")},
             **{"top10_"+k:v for k,v in m["top_10_percent"].items()},
             "dissatisfied_precision":m["per_class"]["0"]["precision"],"dissatisfied_recall":m["per_class"]["0"]["recall"],
             "selected_fit_seconds":r["fit_seconds"],"total_fit_seconds":sum(t["fit_seconds"] for t in records),
             "shared_preprocessing_seconds":r.get("shared_preprocessing_seconds"),"best_rounds":r.get("best_rounds"),
             "max_probability_sum_error":(sums-1).abs().max(),
             "abs_log_loss_change_if_normalized":abs(normalized_loss-m["log_loss"]),
             "selected_trial":r.get("trial")}
        metrics_rows.append(row)
        for i,label in enumerate(LABELS):
            classes.append({"model":model,"class":i,"label":label,**m["per_class"][str(i)]})
            for j,count in enumerate(m["confusion_matrix"][i]):
                confusion.append({"model":model,"actual":label,"predicted":LABELS[j],"orders":count})
        configs[model]={k:v for k,v in r.items() if k not in ("metrics","distributions","suggested")}
        for i,(rec,path) in enumerate(zip(records,paths)):
            inventory.append({"model":model,"trial":rec.get("trial"),"selected":i==best,"local_path":(path/"model.joblib").relative_to(ROOT).as_posix(),
                              "bytes":(path/"model.joblib").stat().st_size,"sha256":rec["model_sha256"]})
            if "trial" in rec:
                trials.append({"model":model,"trial":rec["trial"],"state":"COMPLETE","selected":i==best,
                        "macro_f1":rec["metrics"]["macro_f1"],"dissatisfied_ap":rec["metrics"]["dissatisfied_average_precision"],
                        **{k:v for k,v in rec.items() if k in ("best_rounds","fit_seconds","sampler_seed")},
                        "params_json":json.dumps(rec["params"],sort_keys=True)})
    EXPORT.mkdir(exist_ok=True)
    result=pd.DataFrame(metrics_rows).sort_values(["macro_f1","dissatisfied_average_precision"],ascending=False,kind="stable")
    result.insert(0,"rank",range(1,len(result)+1))
    result.to_csv(EXPORT/"comparison.csv",index=False)
    for table,name in ((classes,"per_class"),(confusion,"confusion"),(trials,"trials"),(inventory,"model_inventory")):
        pd.DataFrame(table).to_csv(EXPORT/(name+".csv"),index=False)
    dump(EXPORT/"selected_configurations.json",configs)
    pd.concat(frames,ignore_index=True).to_parquet(EXPORT/"validation_predictions.parquet",index=False,compression="zstd")
    return result



if __name__=="__main__":
    collect()
