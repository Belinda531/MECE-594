"""Shared prediction contract and replaceable Phase 1 scoring conventions."""

from fractions import Fraction
from sklearn.metrics import log_loss, roc_auc_score

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, auc, average_precision_score, confusion_matrix,
    precision_recall_curve, precision_recall_fscore_support,
)

from .data import CLASSES, Partition

PROBS = ("p_dissatisfied", "p_neutral", "p_satisfied")


def aligned_probabilities(values, classes, n):
    classes = tuple(classes)
    if len(classes) != 3 or set(classes) != set(CLASSES):
        raise ValueError(f"Invalid model class mapping: {classes}")
    p = np.asarray(values, dtype=float)
    if (p.shape != (n, 3) or not np.isfinite(p).all() or (p < 0).any()
            or (p > 1).any() or not np.allclose(p.sum(axis=1), 1., rtol=0, atol=1e-6)):
        raise ValueError("Invalid probability shape, values or row sums")
    return p[:, [classes.index(i) for i in CLASSES]]


def predictions(part: Partition, probabilities: pd.DataFrame, model_id: str):
    if part.name not in ("validation", "test") or part.X.empty:
        raise ValueError("Predictions require a nonempty held-out split")
    ids = part.X.index
    if (not ids.is_unique or not ids.equals(part.y.index) or not probabilities.index.is_unique
            or not ids.sort_values().equals(probabilities.index.sort_values())
            or set(probabilities.columns) != set(CLASSES) or len(probabilities.columns) != 3):
        raise ValueError("Prediction ID or class mismatch")
    p = aligned_probabilities(probabilities.loc[ids], probabilities.columns, len(ids))
    out = pd.DataFrame(p, index=ids, columns=PROBS).rename_axis("order_id").reset_index()
    out["target"] = part.y.to_numpy()
    out["predicted_class"] = p.argmax(axis=1)
    out = out.sort_values(["p_dissatisfied", "order_id"], ascending=[False, True])
    out["risk_rank"] = np.arange(1, len(ids) + 1)
    out["top_10_percent"] = out.risk_rank <= (len(ids) + 9) // 10
    out["model_id"] = model_id
    out["split"] = part.name
    return out.sort_values("order_id", ignore_index=True).loc[:, [
        "order_id", "target", "predicted_class", *PROBS, "risk_rank", "top_10_percent", "model_id", "split"]]


def reference_metrics(frame):
    """AP and trapezoidal PR-AUC are distinct one-vs-rest summaries for class 0."""
    if frame.empty:
        raise ValueError("Empty evaluation cohort")
    y, guess = frame.target, frame.predicted_class
    prec, rec, f1, support = precision_recall_fscore_support(y, guess, labels=CLASSES, zero_division=0)
    positive = y == 0
    count = int(positive.sum())
    top = frame.top_10_percent
    contacted, found = int(top.sum()), int((positive & top).sum())
    prevalence = count / len(y)
    p_top = found / contacted
    per_class = {}
    for k in CLASSES:
        ap = pr_auc = None
        if support[k]:
            truth, risk = y.eq(k), frame[PROBS[k]]
            curve_p, curve_r, _ = precision_recall_curve(truth, risk)
            ap = float(average_precision_score(truth, risk))
            pr_auc = float(auc(curve_r, curve_p))
        per_class[str(k)] = {"precision": float(prec[k]), "recall": float(rec[k]), "f1": float(f1[k]),
                             "support": int(support[k]), "prevalence": float(support[k]/len(y)),
                             "average_precision": ap, "pr_auc_trapezoidal": pr_auc}
    return {
        "n": len(y), "macro_f1": float(f1.mean()),
        "accuracy": float(accuracy_score(y, guess)), "balanced_accuracy": float(rec[support > 0].mean()),
        "per_class": per_class,
        "confusion_matrix": confusion_matrix(y, guess, labels=CLASSES).tolist(),
        "dissatisfied_average_precision": per_class["0"]["average_precision"],
        "dissatisfied_pr_auc_trapezoidal": per_class["0"]["pr_auc_trapezoidal"],
        "top_10_percent": {"cohort_size": len(y), "contacted": contacted, "identified": found,
                           "dissatisfied_total": count, "precision": p_top,
                           "recall": found / count if count else None, "prevalence": prevalence,
                           "lift": p_top / prevalence if count else None},
    }



def calibration_error(confidence,correct,bins=10):
    """Equal-width ECE, weighted by bin occupancy. Includes probability one in the last bin."""
    bucket=np.minimum(np.floor(confidence*bins).astype(int),bins-1)
    return float(sum(abs((confidence[mask]-correct[mask]).sum()) for i in range(bins)
                     if (mask:=bucket==i).any())/len(confidence))

SPLIT = {"test":"historical_holdout","validation":"development_validation"}

def metrics(frame):
    if frame.empty or frame.split.nunique()!=1 or frame.split.iloc[0] not in SPLIT:
        raise ValueError("Unknown or mixed evaluation population")
    p=aligned_probabilities(frame[list(PROBS)],(0,1,2),len(frame))
    if (frame.order_id.isna().any() or not frame.order_id.is_unique or frame.model_id.nunique()!=1
            or not frame.target.isin([0,1,2]).all() or not np.array_equal(p.argmax(axis=1),frame.predicted_class)):
        raise ValueError("Invalid scoring identifiers, target or class prediction")
    ranked=frame.sort_values(["p_dissatisfied","order_id"],ascending=[False,True])
    ranks=np.arange(1,len(frame)+1)
    if not (np.array_equal(ranked.risk_rank,ranks) and np.array_equal(ranked.top_10_percent,ranks<=(len(frame)+9)//10)):
        raise ValueError("Risk ranking differs from the shared contract")
    out=reference_metrics(frame)
    y=frame.target.to_numpy(dtype=int)
    low=y==0
    out.update(dissatisfied_roc_auc=float(roc_auc_score(low,p[:,0])) if np.unique(low).size==2 else None,
        log_loss=float(log_loss(y,p,labels=[0,1,2])),
        multiclass_brier=float(np.square(p-np.eye(3)[y]).sum(axis=1).mean()),
        top_label_ece_10=calibration_error(p.max(axis=1),p.argmax(axis=1)==y),
        dissatisfied_ece_10=calibration_error(p[:,0],low))
    return out

def validation_metrics(frame):
    if not frame.split.eq("validation").all():
        raise ValueError("Validation only")
    return metrics(frame)

def sensitivity(frame):
    k=(len(frame)+9)//10
    threshold=frame.p_dissatisfied.nlargest(k).iloc[-1]
    above=frame.p_dissatisfied.gt(threshold)
    tied=frame.p_dissatisfied.eq(threshold)
    positive=frame.target.eq(0)
    n=int(tied.sum())
    d=int((tied&positive).sum())
    slots=k-int(above.sum())
    fixed=int((above&positive).sum())
    low=max(0,slots-(n-d))
    high=min(slots,d)
    mean=Fraction(slots*d,n)
    # Every subset of the tied block of this size has equal probability in the expectation.
    chosen=int((tied&positive&frame.top_10_percent).sum())
    return {"contacted":k,"score_at_cutoff":threshold,"strictly_higher":int(above.sum()),"higher_dissatisfied":fixed,
            "tied_orders":n,"tied_dissatisfied":d,"tied_slots":slots,"tied_min":low,"tied_max":high,
            "tied_expected_exact":str(mean),"tied_expected":float(mean),"tied_selected_dissatisfied":chosen,
            "queue_min":fixed+low,"queue_max":fixed+high,"queue_expected":fixed+float(mean),"queue_actual":fixed+chosen,
            "precision_lower":(fixed+low)/k,"precision_upper":(fixed+high)/k}
