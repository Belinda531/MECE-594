"""Native LightGBM TreeSHAP on a fixed development validation sample."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .settings import RUN,ROLES
from .cohorts import COMMON,prepared,model_for,order_hash,dump

OUT=RUN/"interpretation"
NAMES=["Dissatisfied","Neutral","Satisfied"]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    parts,_=prepared()
    val=parts["validation"]
    model,cols,_=model_for(ROLES["multiclass"])
    raw=val.X[cols].sample(768,random_state=594)
    encoded=model.inputs.transform(raw,"lightgbm")
    booster=model.estimator.booster_
    classes=list(model.estimator.classes_)
    if sorted(classes)!=[0,1,2]:
        raise ValueError("Class domain mismatch")
    order=[classes.index(c) for c in (0,1,2)]
    cache=OUT/"native_contributions.npz"
    if not cache.exists():
        v=booster.predict(encoded,pred_contrib=True,num_threads=4).reshape(len(raw),3,len(cols)+1)[:,order,:]
        tmp=OUT/"pending.npz"
        np.savez_compressed(tmp,values=v,ids=raw.index.to_numpy(dtype=str))
        tmp.replace(cache)
    with np.load(cache) as data:
        np.testing.assert_array_equal(data["ids"],raw.index)
        v=data["values"]
    if v.shape!=(768,3,57) or not np.isfinite(v).all():
        raise ValueError("Invalid SHAP tensor")
    margins=v.sum(axis=2)
    scores=booster.predict(encoded,raw_score=True,num_threads=4)[:,order]
    probs=model.predict_proba(raw).to_numpy()
    soft=np.exp(margins-margins.max(axis=1,keepdims=True))
    err=float(np.abs(scores-margins).max())
    perr=float(np.abs(probs-soft/soft.sum(axis=1,keepdims=True)).max())
    if max(err,perr)>1e-8:
        raise ValueError("Additivity or class alignment failed")
    dump(OUT/"verification.json",dict(n=len(raw),seed=594,shape=list(v.shape),native_classes=[int(c) for c in classes],
         max_raw_score_error=err,max_probability_error=perr,sample_id_sha256=order_hash(raw.index)))
    importance=pd.DataFrame(np.abs(v[:,:,:-1]).mean(axis=0).T,index=cols,columns=NAMES)
    importance["global_mean_abs"]=importance.mean(axis=1)
    importance.index.name="feature"
    importance.sort_values("global_mean_abs",ascending=False).to_csv(OUT/"importance.csv")
    top=importance.nlargest(14,"global_mean_abs").iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,6),layout="constrained")
    top[NAMES].div(3).plot.barh(stacked=True,ax=ax,color=["#a64933","#e7bb66","#327476"],width=.75)
    ax.set(xlabel="Mean absolute contribution averaged over three classes (raw margin)",ylabel="",title="Global TreeSHAP importance · June validation")
    ax.legend(title="Class contribution to mean");fig.savefig(OUT/"global.png",dpi=160);plt.close(fig)
    top=importance.nlargest(14,"Dissatisfied").iloc[::-1]
    fig,ax=plt.subplots(figsize=(9,6),layout="constrained")
    rng=np.random.default_rng(594)
    for j,c in enumerate(top.index):
        value=raw[c]
        numeric=pd.api.types.is_numeric_dtype(value)
        colors=plt.cm.viridis(value.rank(pct=True).fillna(.5)) if numeric else "#808080"
        ax.scatter(v[:,0,cols.index(c)],j+rng.uniform(-.25,.25,len(raw)),s=6,alpha=.5,c=colors,linewidths=0)
    ax.set(yticks=range(len(top)),yticklabels=top.index,xlabel="Contribution to dissatisfied raw margin",title="Dissatisfied-class TreeSHAP · 768 June orders")
    ax.axvline(0,color="#444",lw=.7)
    fig.colorbar(plt.cm.ScalarMappable(cmap="viridis"),ax=ax,label="Within-feature value percentile (numeric fields)")
    fig.savefig(OUT/"dissatisfied.png",dpi=160);plt.close(fig)
    dep=[c for c in importance.sort_values("Dissatisfied",ascending=False).index if pd.api.types.is_numeric_dtype(raw[c]) and raw[c].nunique()>1][:3]
    fig,axes=plt.subplots(1,3,figsize=(13,4.2),layout="constrained")
    for ax,c in zip(axes,dep):
        ax.scatter(raw[c],v[:,0,cols.index(c)],alpha=.4,s=13,color="#286967",linewidths=0)
        ax.axhline(0,color="#555",lw=.6);ax.set_xlabel(c);ax.set_ylabel("Dissatisfied margin contribution")
    fig.suptitle("Dependence on observed feature values · June validation")
    fig.savefig(OUT/"dependence.png",dpi=160);plt.close(fig)
    examples=[]
    labels=val.y.loc[raw.index].to_numpy()
    for actual in (0,1,2):
        positions=np.flatnonzero(labels==actual)
        i=positions[np.argmin(np.abs(probs[positions,0]-np.median(probs[positions,0])))]
        for c in sorted({0,int(probs[i].argmax())}):
            for j in np.argsort(-np.abs(v[i,c,:-1]))[:5]:
                examples.append(dict(order_id=raw.index[i],actual=NAMES[actual],predicted=NAMES[probs[i].argmax()],
                      explained_class=NAMES[c],p_explained=probs[i,c],feature=cols[j],feature_value=raw.iloc[i,j],
                      contribution=v[i,c,j],base_margin=v[i,c,-1],final_margin=margins[i,c],all_feature_sum=margins[i,c]-v[i,c,-1]))
    pd.DataFrame(examples).to_csv(OUT/"individual.csv",index=False)


if __name__=="__main__":
    main()
