"""Five validation-only Optuna trials per booster variant and six conventional baselines."""
import json
import tempfile
from pathlib import Path
from time import perf_counter
import joblib
import numpy as np
import optuna
import pandas as pd
from threadpoolctl import threadpool_limits
from .settings import CONFIG, RUN, read, dump, frozen, sha
from .integration import BASELINES, baseline, check_candidate, fit_baseline_transform
from .evaluation import aligned_probabilities, predictions, validation_metrics, PROBS
from .cohorts import development
from .models import train
from .tuning import suggested_params
CFG=read(CONFIG/"search.json")
OUT=RUN/"phase4_development/results"
BACKENDS=("catboost","lightgbm","xgboost")
def restored_probabilities(model, X):
    if isinstance(model,tuple):
        transform,est=model
        p=est.predict_proba(transform.transform(X).astype("float32"))
        return pd.DataFrame(aligned_probabilities(p,est.classes_,len(X)),index=X.index,columns=[0,1,2])
    return model.predict_proba(X)

def checkpoint(path,model,frame,record,dev):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temporary:
        stage=Path(temporary)/"fit"
        stage.mkdir()
        joblib.dump(model,stage/"model.joblib",compress=2)
        replay=predictions(dev.validation,restored_probabilities(joblib.load(stage/"model.joblib"),dev.validation.X),record["model"])
        np.testing.assert_allclose(replay[list(PROBS)],frame[list(PROBS)],rtol=0,atol=1e-12)
        frame.to_parquet(stage/"validation.parquet",index=False)
        metrics=validation_metrics(pd.read_parquet(stage/"validation.parquet"))
        record.update(metrics=metrics,model_sha256=sha(stage/"model.joblib"),predictions_sha256=sha(stage/"validation.parquet"))
        dump(stage/"fit.json",record)
        stage.rename(path)
    print(record["model"],path.name,round(metrics["macro_f1"],5),flush=True)


def run_baselines(dev):
    missing=[(i,name) for i,name in enumerate(BASELINES) if not (OUT/"baselines"/str(i)/"fit.json").exists()]
    if not missing:
        return
    start=perf_counter()
    transformer=fit_baseline_transform(dev.training,dev.config)
    tr=transformer.transform(dev.training.X).astype("float32")
    val=transformer.transform(dev.validation.X).astype("float32")
    prep=perf_counter()-start
    for i,name in missing:
        tick=perf_counter()
        est=baseline(name).fit(tr,dev.training.y)
        seconds=perf_counter()-tick
        p=aligned_probabilities(est.predict_proba(val),est.classes_,len(val))
        frame=predictions(dev.validation,pd.DataFrame(p,index=val.index,columns=[0,1,2]),name)
        checkpoint(OUT/"baselines"/str(i),(transformer,est),frame,{"model":name,"family":"baseline",
                   "fit_seconds":seconds,"shared_preprocessing_seconds":prep,"params":est.get_params()},dev)


def proposal(backend, previous):
    seed=CFG["seed"]+len(previous)
    study=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(
        seed=seed,n_startup_trials=CFG["tpe_startup_trials"]))
    for rec in previous:
        study.add_trial(optuna.trial.create_trial(params=rec["suggested"],
            distributions={k:optuna.distributions.json_to_distribution(v) for k,v in rec["distributions"].items()},
            value=rec["metrics"]["macro_f1"]))
    if not previous:
        r=CFG["reference"]
        shape={"catboost":("depth",r["depth"]),"lightgbm":("num_leaves",r["leaves"]),"xgboost":("max_depth",r["depth"])}[backend]
        study.enqueue_trial({"learning_rate":r["learning_rate"],"subsample":r["subsample"],shape[0]:shape[1],
            ("l2_leaf_reg" if backend=="catboost" else "reg_lambda"):r["regularization"]})
    trial=study.ask()
    params=suggested_params(trial,backend)
    return params,{k:optuna.distributions.distribution_to_json(v) for k,v in trial.distributions.items()}


def advanced(dev,backend,weight,budget):
    name=backend+"-"+weight
    previous=[]
    for number in range(budget):
        path=OUT/"studies"/name/f"{number:03d}"
        if (path/"fit.json").exists():
            previous.append(read(path/"fit.json"))
            continue
        sample,distributions=proposal(backend,previous)
        params={**sample,("iterations" if backend=="catboost" else "n_estimators"):CFG["max_rounds"]}
        tick=perf_counter()
        model=train(dev.training,dev.features,backend,weight,params,CFG["seed"],CFG["threads"],
                    validation=dev.validation,patience=CFG["patience"])
        seconds=perf_counter()-tick
        est=model.estimator
        if backend=="catboost":
            rounds=int(est.tree_count_)
        elif backend=="lightgbm":
            rounds=int(est.best_iteration_)
        else:
            rounds=int(est.best_iteration)+1
        frame=predictions(dev.validation,model.predict_proba(dev.validation.X),name)
        rec={"model":name,"family":"advanced","trial":number,"suggested":sample,"distributions":distributions,
            "params":params,"fit_seconds":seconds,"best_rounds":rounds,"weighting":weight,"sampler_seed":CFG["seed"]+number}
        checkpoint(path,model,frame,rec,dev)
        previous.append(rec)



def main():
    OUT.mkdir(parents=True,exist_ok=True)
    dev=development()
    check_candidate(dev)
    frozen(OUT/"run_config.json",CFG)
    with threadpool_limits(limits=CFG["threads"],user_api="blas"):
        run_baselines(dev)
        for backend in BACKENDS:
            for weight in ("unweighted","balanced"):
                advanced(dev,backend,weight,CFG["trials_per_variant"])

if __name__=="__main__":
    main()
