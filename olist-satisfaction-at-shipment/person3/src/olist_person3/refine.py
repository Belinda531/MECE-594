"""Frozen inner-period round selection and paired customer-history experiments."""
from time import perf_counter
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from .settings import RUN, CONFIG, COMMON, read, frozen
from .integration import BASELINES, Development, baseline, check_candidate, fit_baseline_transform
from .cohorts import development
from .training import train,checkpoint,predictions,restored_probabilities
from .data import Partition,check_development_splits
HERE=RUN/"phase5a_refinement"
BOOST=("xgboost-balanced","lightgbm-balanced","catboost-balanced")
PAIRS=(*BOOST,BASELINES[2],BASELINES[3])
APRIL=pd.Timestamp("2018-04-01",tz="America/Sao_Paulo")
JUNE=pd.Timestamp("2018-06-01",tz="America/Sao_Paulo")
RESULT=HERE/"fits"


def inner_split(outer):
    if outer.name!="train" or not outer.X.index.equals(outer.y.index) or not outer.X.index.equals(outer.audit.index):
        raise ValueError("Expected aligned outer training orders")
    h,a=outer.audit.handoff_at,outer.audit.review_answered_at
    if not (h.lt(JUNE)&a.lt(JUNE)&a.gt(h)).all():
        raise ValueError("Outside frozen outer training window")
    def select(mask,name):
        out=Partition(name,outer.X.loc[mask],outer.y.loc[mask],outer.audit.loc[mask])
        if set(out.y)!={0,1,2}:
            raise ValueError("Inner partition lacks class support")
        return out
    tr=select(h.lt(APRIL)&a.lt(APRIL),"train")
    val=select(h.ge(APRIL),"validation")
    check_development_splits(tr,val)
    return tr,val


def rounds_key(name):
    return "iterations" if name.startswith("catboost") else "n_estimators"


def choose(model,tr,val,config,features):
    backend=model.split("-")[0]
    params={**config["params"],rounds_key(model):500}
    tick=perf_counter()
    est=train(tr,features,backend,"balanced",params,594,4,validation=val,patience=30).estimator
    if backend=="catboost":
        history=est.get_evals_result()["validation"]["MultiClass"]
        rounds=est.get_best_iteration()+1
    elif backend=="lightgbm":
        history=est.evals_result_["valid_0"]["multi_logloss"]
        rounds=est.best_iteration_
    else:
        history=est.evals_result()["validation_0"]["mlogloss"]
        rounds=est.best_iteration+1
    if not 1<=rounds<=len(history)<=500 or not np.isclose(history[rounds-1],min(history)):
        raise ValueError("Inner best iteration disagrees with loss trajectory")
    return dict(model=model,selected_rounds=int(rounds),observed_rounds=len(history),loss_history=list(map(float,history)),
                minimum_log_loss=float(min(history)),fit_seconds=perf_counter()-tick,params=params)


def fit(dev,name,variant,source,rounds=None):
    folder=RESULT/variant/name
    if (folder/"fit.json").exists():
        return
    params=dict(source["params"])
    tick=perf_counter()
    if name in BOOST:
        params[rounds_key(name)]=rounds
        model=train(dev.training,dev.features,name.split("-")[0],"balanced",params,594,4)
    else:
        transform=fit_baseline_transform(dev.training,dev.config)
        est=baseline(name)
        if est.get_params()!=params:
            raise ValueError("Baseline settings changed")
        model=(transform,est.fit(transform.transform(dev.training.X).astype("float32"),dev.training.y))
    seconds=perf_counter()-tick
    label=name+" / "+variant
    frame=predictions(dev.validation,restored_probabilities(model,dev.validation.X),label)
    checkpoint(folder,model,frame,dict(model=label,base_model=name,variant=variant,params=params,rounds=rounds,
               fit_seconds=seconds,feature_count=len(dev.features)),dev)


def main():
    HERE.mkdir(parents=True,exist_ok=True)
    full = development(customer_history=True)
    base = Development(full.training.subset(COMMON), full.validation.subset(COMMON),
                       {c: full.features[c] for c in COMMON}, full.config)
    for view in (base, full):
        check_candidate(view)
    coverage = []
    for split, part in (("train", full.training), ("val", full.validation)):
        for feature in read(CONFIG/"candidate.json")["optional_customer_history"]:
            values = part.X[feature]
            coverage.append(dict(split=split, feature=feature, n=len(values),
                                 observed=int(values.notna().sum()), missing=int(values.isna().sum()),
                                 zero=int(values.eq(0).sum()), positive=int(values.gt(0).sum())))
    pd.DataFrame(coverage).to_csv(HERE/"history_coverage.csv", index=False)
    tr,val=inner_split(base.training)
    conf=read(CONFIG/"phase4_selected.json")
    print("Inner train and validation",len(tr.y),len(val.y),flush=True)
    # Resolve all three inner decisions before any new outer-validation scoring.
    for name in BOOST:
        file=HERE/(name+"_inner.json")
        if not file.exists():
            frozen(file,choose(name,tr,val,conf[name],base.features))
    with threadpool_limits(limits=4,user_api="blas"):
        for name in BOOST:
            fit(base,name,"inner-rounds",conf[name],read(HERE/(name+"_inner.json"))["selected_rounds"])
        for name in PAIRS:
            fit(full,name,"customer-history",conf[name],conf[name].get("best_rounds"))


if __name__=="__main__":
    main()
